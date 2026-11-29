#!/usr/bin/env python3
"""Multi-Turn Agentic Coding Gradient-Fidelity Benchmark (CDWB & Nested Cones vs Residual-Norm Proxies).

Evaluates selective token-graph backpropagation on multi-turn Python repository
debugging trajectories where ~80-95% of tokens are masked environment observations (repo
files, failing pytest tracebacks, grep/tool outputs) and ~5-20% are assistant reasoning
and patch tokens (`S` = assistant tokens, naturally sparse without entropy filtering).

Methods compared at matched average active ratio `rho` (default `0.20`):
  1. `cdwb_2hop`          : Shared U, 2-hop reverse-depth-weighted attention anchors + windows
  2. `cdwb_1hop`          : Shared U, 1-hop reverse-depth-weighted attention anchors + windows
  3. `cdwb_nested_cone`   : Top-down nested causal cones (`S ⊆ U_{L-1} ⊆ ... ⊆ U_0`, mean `rho`)
                            preserving exact `dL/dh_l[U_l^c] == 0` through residual connections
  4. `tokendrop_global`   : Local global residual-update-norm proxy (`||h_{l+1} - h_l||_2`,
                            inspired by TokenDrop; shared U, matched `rho`)
  5. `tokendrop_bottom_up`: Local bottom-up cumulative per-layer residual-norm proxy
                            (`U_0 ⊆ U_1 ⊆ ... ⊆ U_{L-1}`, matched mean `rho`)
  6. `no_anchor`          : Local causal windows around S only (matched `rho`)
  7. `random`             : S + deterministic uniform random causal predecessors (matched `rho`)

Non-circularity & statistical rigor:
  - Nothing is planted in attention weights; buried bugs are stylistically identical to
    distractor Python modules.
  - Every real-model example is checked for (a) behavioural dependence (corrupting the buried
    bug expression reduces Turn 5 diagnosis+patch log-prob by `>= min_logprob_drop` nats) and
    (b) exact-gradient dependence (the buried bug span carries non-trivial input-embedding
    gradient share & enrichment over distractor code).
  - Reports per-example metrics with 95% bootstrap/t CIs (`cdwb.gate_stats`), paired diffs,
    exact inactive-gradient isolation (`max_inactive_hidden_grad == 0.0` vs residual-skip leaks
    in bottom-up TokenDrop), strict JSON (`agentic_coding_results.json`), and a 3-panel
    publication figure (`agentic_coding_vs_tokendrop.png`).

Usage:
    # Fast CPU smoke test (plumbing only on tiny random Qwen3; always exits 0)
    python scripts/eval_agentic_coding.py --tiny-debug --output-dir outputs/debug_coding

    # Real GPU evaluation on Modal A100-80GB (~$1–$5 for 24–40 examples at 4K–8K)
    python scripts/eval_agentic_coding.py --model Qwen/Qwen3-4B --context-len 4096 \
        --num-examples 32 --target-ratio 0.20 --grad-checkpointing \
        --output-dir outputs/agentic_coding_qwen3_4b_4k
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cdwb.gate_stats import (
    FAIL,
    INCONCLUSIVE,
    PASS,
    GateVerdict,
    mean_ci,
    paired_diff_ci,
)
from cdwb.gradstats import grad_fidelity_on_device, snapshot_grads_on_device
from cdwb.hooks import (
    CDWBContext,
    extract_layer_attentions_for_queries,
    get_decoder_layers,
    verify_inactive_grad_zero,
)
from cdwb.longrange_bench import (
    DecisionForward,
    WordStubTokenizer,
    make_tiny_random_lm,
)
from cdwb.selection import _reverse_depth_weights, build_nested_causal_cone, select_active_set
from scripts.analyze_cdwb_ablations import (
    PerLayerKVDetachContext,
    _verify_per_layer_isolation,
    select_tokendrop_resnorm,
)

GATE_NAME = "RQ1: Zero-Policy-Bias Multi-Turn Agentic Coding (CDWB vs TokenDrop)"
RESULTS_FILENAME = "agentic_coding_results.json"
PLOT_FILENAME = "agentic_coding_vs_tokendrop.png"
SCHEMA_VERSION = 1

ALL_METHODS = (
    "cdwb_2hop",
    "cdwb_1hop",
    "cdwb_nested_cone",
    "tokendrop_global",
    "tokendrop_bottom_up",
    "no_anchor",
    "random",
)
BUG_TEMPLATES = ("pricing_tax", "retry_backoff", "cache_ttl", "parser_slice")


# ======================================================================================
# Strict JSON helper & model preparation
# ======================================================================================


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_json_safe(payload), f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def _prepare_model(model: nn.Module, grad_checkpointing: bool) -> nn.Module:
    """Configure eval/train mode and non-reentrant activation checkpointing safely."""
    if not grad_checkpointing:
        model.eval()
        return model
    for name, module in model.named_modules():
        if isinstance(module, nn.Dropout) and module.p > 0:
            raise ValueError(
                f"grad_checkpointing needs train() mode, but dropout module {name!r} has p={module.p}."
            )
    cfg = getattr(model, "config", None)
    for attr in ("attention_dropout", "hidden_dropout", "resid_pdrop", "attn_pdrop", "embd_pdrop"):
        p = getattr(cfg, attr, 0.0) if cfg is not None else 0.0
        if isinstance(p, (int, float)) and p > 0:
            raise ValueError(f"grad_checkpointing needs train() mode, but config.{attr}={p} > 0.")
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    elif hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        raise ValueError("Model does not support activation/gradient checkpointing.")
    model.train()
    return model


# ======================================================================================
# Realistic Multi-File Python Debugging Trajectory Generator
# ======================================================================================

_PKG_NAMES = (
    "ledgerflow", "meridian", "quorum", "velox", "stratum", "cobalt", "northstar", "helix",
)

_DISTRACTOR_MODULES: tuple[tuple[str, str], ...] = (
    (
        "src/{pkg}/models_{idx}.py",
        '''"""Domain record definitions for subsystem {idx}."""
from dataclasses import dataclass
from typing import Optional

@dataclass(frozen=True)
class Record{idx}:
    record_id: str
    tenant: str
    amount_cents: int
    currency: str = "USD"
    note: Optional[str] = None

    def normalized_key(self) -> str:
        return f"{{self.tenant.strip().lower()}}:{{self.record_id.strip()}}"

def summarize_records_{idx}(items: list[Record{idx}]) -> dict[str, int]:
    totals: dict[str, int] = {{}}
    for item in items:
        totals[item.currency] = totals.get(item.currency, 0) + item.amount_cents
    return totals
''',
    ),
    (
        "src/{pkg}/validators_{idx}.py",
        '''"""Input validation helpers for pipeline stage {idx}."""
import re

_ID_RE_{idx} = re.compile(r"^[a-z0-9][a-z0-9_-]{{2,63}}$")

def validate_identifier_{idx}(raw: str) -> str:
    cleaned = raw.strip().lower()
    if not _ID_RE_{idx}.match(cleaned):
        raise ValueError(f"invalid identifier in stage {idx}: {{raw!r}}")
    return cleaned

def clamp_window_{idx}(value: int, low: int = 1, high: int = 3600) -> int:
    if low > high:
        raise ValueError("low must not exceed high")
    return max(low, min(high, int(value)))
''',
    ),
    (
        "src/{pkg}/formatters_{idx}.py",
        '''"""Structured telemetry and CSV formatting utilities ({idx})."""
from typing import Iterable, Mapping

def format_kv_line_{idx}(fields: Mapping[str, object]) -> str:
    parts = [f"{{k}}={{v}}" for k, v in sorted(fields.items())]
    return " ".join(parts)

def render_table_{idx}(headers: list[str], rows: Iterable[list[object]]) -> str:
    lines = [" | ".join(headers), "-" * (len(headers) * 12)]
    for row in rows:
        lines.append(" | ".join(str(cell) for cell in row))
    return "\\n".join(lines)
''',
    ),
    (
        "src/{pkg}/metrics_{idx}.py",
        '''"""Rolling counter and histogram helpers for worker {idx}."""
import math

class CounterBucket{idx}:
    def __init__(self, label: str) -> None:
        self.label = label
        self.count = 0
        self.total = 0.0

    def observe(self, value: float) -> None:
        if math.isfinite(value):
            self.count += 1
            self.total += float(value)

    def mean(self) -> float:
        return self.total / self.count if self.count > 0 else 0.0
''',
    ),
    (
        "src/{pkg}/router_{idx}.py",
        '''"""Static route matching utilities for handler group {idx}."""
from typing import Callable, Optional

class RouteTable{idx}:
    def __init__(self) -> None:
        self._routes: dict[str, Callable[..., object]] = {{}}

    def register(self, path: str, fn: Callable[..., object]) -> None:
        key = "/" + path.strip("/")
        self._routes[key] = fn

    def resolve(self, path: str) -> Optional[Callable[..., object]]:
        return self._routes.get("/" + path.strip("/"))
''',
    ),
    (
        "src/{pkg}/storage_{idx}.py",
        '''"""In-memory snapshot store used by integration tests ({idx})."""
import json
from typing import Any

class MemoryStore{idx}:
    def __init__(self) -> None:
        self._blobs: dict[str, str] = {{}}

    def put(self, key: str, payload: dict[str, Any]) -> None:
        self._blobs[key] = json.dumps(payload, sort_keys=True)

    def get(self, key: str) -> dict[str, Any] | None:
        raw = self._blobs.get(key)
        return json.loads(raw) if raw is not None else None
''',
    ),
)


@dataclass
class CodingScenario:
    template: str
    pkg: str
    user_issue: str
    turn1_assistant: str
    turn2_pytest_obs: str
    turn3_assistant: str
    bug_file_header: str
    bug_file_before: str
    bug_line: str
    corrupted_bug_line: str
    bug_file_after: str
    turn5_assistant_diagnosis: str
    turn5_assistant_patch: str
    meta: dict[str, Any] = field(default_factory=dict)


def _build_scenario(rng: random.Random, template: str, compact: bool = False) -> CodingScenario:
    pkg = rng.choice(_PKG_NAMES)

    if template == "pricing_tax":
        base_price = rng.choice([80, 100, 120, 150, 200])
        discount_pct = rng.choice([10, 15, 20, 25])
        tax_pct = rng.choice([8, 10, 12])
        expected = round(base_price * (1.0 - discount_pct / 100.0) * (1.0 + tax_pct / 100.0), 2)
        buggy_val = round(base_price * (1.0 + discount_pct / 100.0) * (1.0 + tax_pct / 100.0), 2)
        fn_name = rng.choice(["compute_invoice_total", "calculate_checkout_amount", "compute_order_total"])
        var_name = rng.choice(["net_subtotal", "adjusted_base", "billable_amt", "discounted_sum"])
        alt_var = rng.choice(["gross_charge", "raw_ledger", "pretax_val", "base_fee"])

        bug_line = f"    {var_name} = subtotal * (1.0 + discount_rate)"
        alt_line = f"    {alt_var} = subtotal * (1.0 - discount_rate * 2.0)"
        fixed_line = f"    {var_name} = subtotal * (1.0 - discount_rate)"
        return CodingScenario(
            template=template,
            pkg=pkg,
            user_issue=f"Fix failing test `tests/test_pricing.py::test_discounted_tax` in `{pkg}`.",
            turn1_assistant=f"I will run pytest to inspect the failure.\n```tool\npytest tests/test_pricing.py -q\n```",
            turn2_pytest_obs=(
                f"FAILED tests/test_pricing.py::test_discounted_tax\n"
                f"E   assert {fn_name}({base_price}, {discount_pct / 100.0:.2f}, {tax_pct / 100.0:.2f}) == {expected:.2f}\n"
                f"E   actual={buggy_val:.2f}, expected={expected:.2f}\n"
                f"1 failed in 0.14s"
            ),
            turn3_assistant=f"The total is higher than expected. Let me inspect the repository modules.\n```tool\nread_repo src/{pkg}/\n```",
            bug_file_header=f"# FILE: src/{pkg}/pricing.py\n",
            bug_file_before=(
                f"def {fn_name}(subtotal: float, discount_rate: float, tax_rate: float) -> float:\n"
                f'    """Apply percentage discount then sales tax and round to cents."""\n'
                f"    if subtotal < 0:\n"
                f'        raise ValueError("subtotal must be non-negative")\n'
            ),
            bug_line=bug_line + "\n",
            corrupted_bug_line=alt_line + "\n",
            bug_file_after=f"    taxed = {var_name} * (1.0 + tax_rate)\n    return round(taxed, 2)\n",
            turn5_assistant_diagnosis=(
                f"Root cause in `src/{pkg}/pricing.py` inside `{fn_name}`: `{var_name}` adds "
                f"`discount_rate` (`1.0 + discount_rate`) instead of subtracting it (`1.0 - discount_rate`).\n"
            ),
            turn5_assistant_patch=(
                f"```diff\n--- a/src/{pkg}/pricing.py\n+++ b/src/{pkg}/pricing.py\n"
                f"-{bug_line}\n+{fixed_line}\n```"
            ),
            meta={"fn_name": fn_name, "var_name": var_name, "expected": expected, "buggy": buggy_val, "fixed_line": fixed_line},
        )

    if template == "retry_backoff":
        base_ms = rng.choice([50, 100, 200])
        cap_ms = rng.choice([500, 800, 1000])
        attempt = rng.choice([4, 5])
        raw_delay = base_ms * (2 ** attempt)
        fn_name = rng.choice(["compute_retry_delay_ms", "next_backoff_ms", "schedule_backoff_ms"])
        var_name = rng.choice(["raw_wait_ms", "scaled_backoff", "exp_interval", "candidate_ms"])
        alt_var = rng.choice(["step_delay", "wait_window", "retry_span", "jitter_ms"])

        bug_line = f"    return max({var_name}, max_delay_ms)"
        alt_line = f"    return {alt_var} + max_delay_ms"
        fixed_line = f"    return min({var_name}, max_delay_ms)"
        return CodingScenario(
            template=template,
            pkg=pkg,
            user_issue=f"Fix failing test `tests/test_retry.py::test_backoff_cap` in `{pkg}`.",
            turn1_assistant="Let me run the retry test suite to reproduce the failure.\n```tool\npytest tests/test_retry.py -q\n```",
            turn2_pytest_obs=(
                f"FAILED tests/test_retry.py::test_backoff_cap\n"
                f"E   assert {fn_name}(base_ms={base_ms}, attempt={attempt}, max_delay_ms={cap_ms}) == {cap_ms}\n"
                f"E   actual={raw_delay}, expected={cap_ms}\n"
                f"1 failed in 0.11s"
            ),
            turn3_assistant=f"The backoff delay is not capped at `max_delay_ms`. Reading `src/{pkg}/`.\n```tool\nread_repo src/{pkg}/\n```",
            bug_file_header=f"# FILE: src/{pkg}/retry.py\n",
            bug_file_before=(
                f"def {fn_name}(base_ms: int, attempt: int, max_delay_ms: int) -> int:\n"
                f'    """Return exponential backoff delay in ms clamped to max_delay_ms."""\n'
                f"    if attempt < 0:\n"
                f'        raise ValueError("attempt must be non-negative")\n'
                f"    {var_name} = base_ms * (2 ** attempt)\n"
            ),
            bug_line=bug_line + "\n",
            corrupted_bug_line=alt_line + "\n",
            bug_file_after="",
            turn5_assistant_diagnosis=(
                f"Root cause in `src/{pkg}/retry.py` inside `{fn_name}`: it calls `max({var_name}, max_delay_ms)` "
                f"instead of `min({var_name}, max_delay_ms)`, returning the uncapped delay.\n"
            ),
            turn5_assistant_patch=(
                f"```diff\n--- a/src/{pkg}/retry.py\n+++ b/src/{pkg}/retry.py\n"
                f"-{bug_line}\n+{fixed_line}\n```"
            ),
            meta={"fn_name": fn_name, "var_name": var_name, "expected": cap_ms, "buggy": raw_delay, "fixed_line": fixed_line},
        )

    if template == "cache_ttl":
        ttl_sec = rng.choice([30, 60, 120])
        now_ts = rng.choice([1000, 2000, 5000])
        created_ts = now_ts - ttl_sec - 15
        fn_name = rng.choice(["is_entry_expired", "check_ttl_expired", "entry_has_expired"])
        var_name = rng.choice(["elapsed_sec", "entry_age", "delta_seconds", "age_sec"])
        alt_var = rng.choice(["clock_skew", "ttl_delta", "stale_gap", "span_sec"])

        bug_line = f"    return {var_name} < ttl_seconds"
        alt_line = f"    return {alt_var} == ttl_seconds"
        fixed_line = f"    return {var_name} >= ttl_seconds"
        return CodingScenario(
            template=template,
            pkg=pkg,
            user_issue=f"Fix failing test `tests/test_cache.py::test_expired_entry` in `{pkg}`.",
            turn1_assistant="Running the cache test to see what failed.\n```tool\npytest tests/test_cache.py -q\n```",
            turn2_pytest_obs=(
                f"FAILED tests/test_cache.py::test_expired_entry\n"
                f"E   assert {fn_name}(created_ts={created_ts}, now_ts={now_ts}, ttl_seconds={ttl_sec}) is True\n"
                f"E   actual=False, expected=True\n"
                f"1 failed in 0.09s"
            ),
            turn3_assistant=f"The TTL expiration condition appears inverted. Inspecting `src/{pkg}/`.\n```tool\nread_repo src/{pkg}/\n```",
            bug_file_header=f"# FILE: src/{pkg}/cache.py\n",
            bug_file_before=(
                f"def {fn_name}(created_ts: float, now_ts: float, ttl_seconds: float) -> bool:\n"
                f'    """Return True when the cache entry age has reached or exceeded ttl_seconds."""\n'
                f"    if ttl_seconds < 0:\n"
                f'        raise ValueError("ttl_seconds must be non-negative")\n'
                f"    {var_name} = now_ts - created_ts\n"
            ),
            bug_line=bug_line + "\n",
            corrupted_bug_line=alt_line + "\n",
            bug_file_after="",
            turn5_assistant_diagnosis=(
                f"Root cause in `src/{pkg}/cache.py` inside `{fn_name}`: `{var_name} < ttl_seconds` "
                f"is inverted and should be `{var_name} >= ttl_seconds`.\n"
            ),
            turn5_assistant_patch=(
                f"```diff\n--- a/src/{pkg}/cache.py\n+++ b/src/{pkg}/cache.py\n"
                f"-{bug_line}\n+{fixed_line}\n```"
            ),
            meta={"fn_name": fn_name, "var_name": var_name, "ttl_sec": ttl_sec, "fixed_line": fixed_line},
        )

    # template == "parser_slice"
    fn_name = rng.choice(["extract_payload_after_colon", "split_header_value", "parse_tag_payload"])
    tag = rng.choice(["token", "region", "shard", "owner"])
    val = rng.choice(["us-east-4", "eu-west-2", "ap-south-1", "ca-central-3"])
    var_name = rng.choice(["sep_pos", "colon_idx", "delim_offset", "split_at"])
    alt_var = rng.choice(["marker_ix", "pivot_pos", "tok_idx", "cut_at"])

    bug_line = f"    return raw[{var_name} + 2:].strip()"
    alt_line = f"    return raw[:{alt_var}].strip()"
    fixed_line = f"    return raw[{var_name} + 1:].strip()"
    return CodingScenario(
        template=template,
        pkg=pkg,
        user_issue=f"Fix failing test `tests/test_parser.py::test_extract_value` in `{pkg}`.",
        turn1_assistant="Let me run the parser tests first.\n```tool\npytest tests/test_parser.py -q\n```",
        turn2_pytest_obs=(
            f"FAILED tests/test_parser.py::test_extract_value\n"
            f"E   assert {fn_name}('{tag}:{val}') == '{val}'\n"
            f"E   actual='{val[1:]}', expected='{val}'\n"
            f"1 failed in 0.10s"
        ),
        turn3_assistant=f"The first character after the colon is dropped. Inspecting `src/{pkg}/`.\n```tool\nread_repo src/{pkg}/\n```",
        bug_file_header=f"# FILE: src/{pkg}/parser.py\n",
        bug_file_before=(
            f"def {fn_name}(raw: str) -> str:\n"
            f'    """Return the trimmed substring strictly after the first colon."""\n'
            f'    {var_name} = raw.find(":")\n'
            f"    if {var_name} < 0:\n"
            f'        raise ValueError("missing colon delimiter")\n'
        ),
        bug_line=bug_line + "\n",
        corrupted_bug_line=alt_line + "\n",
        bug_file_after="",
        turn5_assistant_diagnosis=(
            f"Root cause in `src/{pkg}/parser.py` inside `{fn_name}`: slicing at `{var_name} + 2` skips "
            f"the first character after the colon; it should slice at `{var_name} + 1`.\n"
        ),
        turn5_assistant_patch=(
            f"```diff\n--- a/src/{pkg}/parser.py\n+++ b/src/{pkg}/parser.py\n"
            f"-{bug_line}\n+{fixed_line}\n```"
        ),
        meta={"fn_name": fn_name, "var_name": var_name, "tag": tag, "val": val, "fixed_line": fixed_line},
    )


@dataclass
class AgenticCodingExample:
    """One tokenized multi-turn coding trajectory with exact span coordinates in `input_ids`."""

    example_id: str
    template: str
    seed: int
    full_ids: list[int]                    # Length T + 1
    corrupted_full_ids: list[int]          # Same trajectory with ONLY buried bug_line replaced
    assistant_decision_indices: list[int]  # Loss positions S in [0, T) (predicting all assistant tokens)
    patch_decision_indices: list[int]      # Subset of S predicting Turn 5 diagnosis + patch
    bug_span_indices: list[int]            # Positions in input_ids [0, T) of the buried buggy line
    distractor_code_indices: list[int]     # Positions in input_ids [0, T) of distractor Python files
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def seq_len(self) -> int:
        return len(self.full_ids) - 1

    @property
    def assistant_loss_fraction(self) -> float:
        return len(self.assistant_decision_indices) / float(max(1, self.seq_len))


def build_agentic_coding_example(
    tokenizer: Any,
    *,
    context_len: int = 4096,
    template: Optional[str] = None,
    seed: int = 0,
    bug_position_frac: float = 0.25,
    compact_tiny: bool = False,
) -> AgenticCodingExample:
    """Construct a deterministic multi-turn Python debugging trajectory near `context_len` tokens.

    Sequence layout:
      [User issue]
      [Assistant turn 1: pytest call]          <- in S (loss mask = 1)
      [Tool obs: failing pytest traceback]     <- masked (loss mask = 0)
      [Assistant turn 3: read_repo call]       <- in S (loss mask = 1)
      [Tool obs: distractor files | BURIED BUG FILE | distractor files]  <- masked (loss mask = 0)
      [Assistant turn 5: diagnosis + diff]     <- in S (loss mask = 1)
    """
    rng = random.Random(int(seed))
    chosen_template = template or rng.choice(BUG_TEMPLATES)
    sc = _build_scenario(rng, chosen_template, compact=compact_tiny)

    def _enc(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))

    if compact_tiny:
        # Compact version for T ~ 256 CPU smoke test so |S|/T stays ~8-11% (well below rho=0.20).
        t0_u = f"User: fix {sc.meta.get('fn_name', 'fn')}\n"
        t1_a_hdr = "Assistant:\n"
        t1_a_body = "pytest\n"
        t1_a_end = "\n"
        t2_obs = f"Tool: {sc.turn2_pytest_obs}\n"
        t3_a_hdr = "Assistant:\n"
        t3_a_body = "read\n"
        t3_a_end = "\n"
        t5_a_hdr = "Assistant:\n"
        t5_a_body = f"Fix {sc.meta.get('var_name', 'x')}:\n{sc.meta.get('fixed_line', '').strip()}\n"
        t5_a_end = "\n"
        obs_hdr = "Tool:\n"
        obs_end = "\n"
    else:
        t0_u = f"<|im_start|>user\n{sc.user_issue}<|im_end|>\n"
        t1_a_hdr = "<|im_start|>assistant\n"
        t1_a_body = sc.turn1_assistant + "\n"
        t1_a_end = "<|im_end|>\n"
        t2_obs = f"<|im_start|>tool\n{sc.turn2_pytest_obs}<|im_end|>\n"
        t3_a_hdr = "<|im_start|>assistant\n"
        t3_a_body = sc.turn3_assistant + "\n"
        t3_a_end = "<|im_end|>\n"
        t5_a_hdr = "<|im_start|>assistant\n"
        t5_a_body = sc.turn5_assistant_diagnosis + sc.turn5_assistant_patch + "\n"
        t5_a_end = "<|im_end|>\n"
        obs_hdr = "<|im_start|>tool\n"
        obs_end = "<|im_end|>\n"

    # Tokenize fixed skeleton pieces first to compute exact distractor token budget.
    tok_t0 = _enc(t0_u)
    tok_t1_hdr, tok_t1_body, tok_t1_end = _enc(t1_a_hdr), _enc(t1_a_body), _enc(t1_a_end)
    tok_t2 = _enc(t2_obs)
    tok_t3_hdr, tok_t3_body, tok_t3_end = _enc(t3_a_hdr), _enc(t3_a_body), _enc(t3_a_end)
    tok_obs_hdr, tok_obs_end = _enc(obs_hdr), _enc(obs_end)
    tok_bug_hdr = _enc(sc.bug_file_header)
    tok_bug_before = _enc(sc.bug_file_before)
    tok_bug_line = _enc(sc.bug_line)
    tok_corr_line = _enc(sc.corrupted_bug_line)
    tok_bug_after = _enc(sc.bug_file_after)
    tok_t5_hdr, tok_t5_body, tok_t5_end = _enc(t5_a_hdr), _enc(t5_a_body), _enc(t5_a_end)

    num_asst_est = len(tok_t1_body) + len(tok_t3_body) + len(tok_t5_body)
    fixed_len = (
        len(tok_t0)
        + len(tok_t1_hdr) + len(tok_t1_body) + len(tok_t1_end)
        + len(tok_t2)
        + len(tok_t3_hdr) + len(tok_t3_body) + len(tok_t3_end)
        + len(tok_obs_hdr) + len(tok_bug_hdr) + len(tok_bug_before) + len(tok_bug_line) + len(tok_bug_after) + len(tok_obs_end)
        + len(tok_t5_hdr) + len(tok_t5_body) + len(tok_t5_end)
    )
    # Guarantee |S|/T <= 0.12 so every selector at rho=0.20 has ample budget outside S.
    min_total_for_sparsity = int(math.ceil(num_asst_est / 0.115)) + 1
    target_total = max(fixed_len + 16, int(context_len) + 1, min_total_for_sparsity)
    distractor_budget = target_total - fixed_len

    # Place buried bug file around `bug_position_frac` into the repo observation (early-mid context).
    pre_budget = max(0, int(round(distractor_budget * float(bug_position_frac))))
    post_budget = max(0, distractor_budget - pre_budget)

    def _gen_distractor_tokens(budget: int, start_idx: int) -> tuple[list[int], int]:
        out: list[int] = []
        idx = start_idx
        while len(out) < budget:
            fname_tpl, body_tpl = _DISTRACTOR_MODULES[idx % len(_DISTRACTOR_MODULES)]
            chunk_txt = f"# FILE: {fname_tpl.format(pkg=sc.pkg, idx=idx)}\n" + body_tpl.format(pkg=sc.pkg, idx=idx) + "\n"
            chunk_toks = _enc(chunk_txt)
            rem = budget - len(out)
            if len(chunk_toks) <= rem:
                out.extend(chunk_toks)
            else:
                out.extend(chunk_toks[:rem])
                break
            idx += 1
        return out, idx

    pre_dist, next_idx = _gen_distractor_tokens(pre_budget, start_idx=1)
    post_dist, _ = _gen_distractor_tokens(post_budget, start_idx=next_idx)

    # Assemble clean & corrupted full_ids while tracking exact span coordinates.
    full_ids: list[int] = []
    corrupted_ids: list[int] = []
    assistant_pos: list[int] = []
    patch_pos: list[int] = []
    bug_span: list[int] = []
    distractor_pos: list[int] = []

    def _append(toks: list[int], *, corr_toks: Optional[list[int]] = None, is_asst: bool = False,
                is_patch: bool = False, is_bug: bool = False, is_dist: bool = False) -> None:
        start = len(full_ids)
        full_ids.extend(toks)
        corrupted_ids.extend(toks if corr_toks is None else corr_toks)
        end = len(full_ids)
        if is_asst:
            # Position `p = tok_pos - 1` predicts `full_ids[tok_pos]`.
            dec = [p - 1 for p in range(max(1, start), end)]
            assistant_pos.extend(dec)
            if is_patch:
                patch_pos.extend(dec)
        if is_bug:
            bug_span.extend(range(start, end))
        if is_dist:
            distractor_pos.extend(range(start, end))

    _append(tok_t0)
    _append(tok_t1_hdr)
    _append(tok_t1_body, is_asst=True)
    _append(tok_t1_end)
    _append(tok_t2)
    _append(tok_t3_hdr)
    _append(tok_t3_body, is_asst=True)
    _append(tok_t3_end)

    _append(tok_obs_hdr)
    _append(pre_dist, is_dist=True)
    _append(tok_bug_hdr)
    _append(tok_bug_before)
    _append(tok_bug_line, corr_toks=tok_corr_line, is_bug=True)
    _append(tok_bug_after)
    _append(post_dist, is_dist=True)
    _append(tok_obs_end)

    _append(tok_t5_hdr)
    _append(tok_t5_body, is_asst=True, is_patch=True)
    _append(tok_t5_end)

    seq_len = len(full_ids) - 1
    assistant_pos = sorted({p for p in assistant_pos if 0 <= p < seq_len})
    patch_pos = sorted({p for p in patch_pos if 0 <= p < seq_len})
    bug_span = sorted({p for p in bug_span if 0 <= p < seq_len})
    distractor_pos = sorted({p for p in distractor_pos if 0 <= p < seq_len})

    return AgenticCodingExample(
        example_id=f"coding_{chosen_template}_{seed}",
        template=chosen_template,
        seed=int(seed),
        full_ids=full_ids,
        corrupted_full_ids=corrupted_ids,
        assistant_decision_indices=assistant_pos,
        patch_decision_indices=patch_pos,
        bug_span_indices=bug_span,
        distractor_code_indices=distractor_pos,
        meta={
            **sc.meta,
            "pkg": sc.pkg,
            "seq_len": seq_len,
            "num_assistant_tokens": len(assistant_pos),
            "num_bug_tokens": len(bug_span),
            "bug_start_frac": round(bug_span[0] / float(max(1, seq_len)), 4) if bug_span else None,
        },
    )


# ======================================================================================
# Gradient measurement, validity checks & 7-selector evaluation
# ======================================================================================


def _span_grad_cosine(exact_emb_grad: torch.Tensor, approx_emb_grad: torch.Tensor, span: Sequence[int]) -> float:
    """Cosine similarity on `inputs_embeds.grad[0, span]` in float64 (0.0 if approx is all zero)."""
    if not span:
        return float("nan")
    idx = torch.tensor(span, dtype=torch.long, device=exact_emb_grad.device)
    g_ex = exact_emb_grad.index_select(0, idx).detach().to(dtype=torch.float64).reshape(-1)
    g_ap = approx_emb_grad.index_select(0, idx).detach().to(dtype=torch.float64).reshape(-1)
    ex_n = float(g_ex.norm().item())
    ap_n = float(g_ap.norm().item())
    if ex_n == 0.0:
        return float("nan")
    if ap_n == 0.0:
        return 0.0
    dot = float((g_ex * g_ap).sum().item())
    return max(-1.0, min(1.0, dot / (ex_n * ap_n)))


def _chunked_ce_loss(
    fwd: DecisionForward,
    inputs_embeds: torch.Tensor,
    decision_indices: torch.Tensor,
    targets: torch.Tensor,
    head_chunk: int = 256,
) -> torch.Tensor:
    """Compute mean next-token cross-entropy strictly on `decision_indices` in float32."""
    n = int(decision_indices.numel())
    if n == 0:
        raise ValueError("decision_indices must be non-empty.")
    if fwd._body is not None and fwd._head is not None:
        out = fwd._body(inputs_embeds=inputs_embeds, use_cache=False)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        h_s = hidden[0].index_select(0, decision_indices)  # [|S|, d]
        total_loss = torch.zeros((), dtype=torch.float32, device=inputs_embeds.device)
        chunk = max(1, int(head_chunk))
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            logits_c = fwd._head(h_s[a:b]).float()
            total_loss = total_loss + F.cross_entropy(logits_c, targets[a:b], reduction="sum")
        return total_loss / float(n)
    logits = fwd.logits_at(decision_indices, inputs_embeds=inputs_embeds).float()
    return F.cross_entropy(logits, targets)


@torch.no_grad()
def _patch_logprob_sum(
    fwd: DecisionForward,
    full_ids: Sequence[int],
    patch_positions: Sequence[int],
    device: torch.device,
    head_chunk: int = 256,
) -> float:
    ids = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    pos = torch.tensor(patch_positions, dtype=torch.long, device=device)
    tgts = torch.tensor([full_ids[p + 1] for p in patch_positions], dtype=torch.long, device=device)
    # Use chunked logits to keep peak memory small at large vocab.
    total = 0.0
    if fwd._body is not None and fwd._head is not None:
        out = fwd._body(input_ids=ids, use_cache=False)
        hidden = (out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0])[0]
        for a in range(0, int(pos.numel()), max(1, head_chunk)):
            b = min(a + max(1, head_chunk), int(pos.numel()))
            logits = fwd._head(hidden.index_select(0, pos[a:b])).float()
            lp = F.log_softmax(logits, dim=-1).gather(-1, tgts[a:b, None]).squeeze(-1)
            total += float(lp.sum().item())
        return total
    logits = fwd.logits_at(pos, input_ids=ids).float()
    lp = F.log_softmax(logits, dim=-1).gather(-1, tgts[:, None]).squeeze(-1)
    return float(lp.sum().item())


def _backward_once(
    fwd: DecisionForward,
    input_ids: torch.Tensor,
    decision_indices: torch.Tensor,
    targets: torch.Tensor,
    *,
    shared_mask: Optional[torch.Tensor] = None,
    layer_masks: Optional[torch.Tensor] = None,
    head_chunk: int = 256,
) -> tuple[float, torch.Tensor, Optional[float], Optional[float]]:
    """Run one forward + backward pass (exact, shared-U CDWBContext, or per-layer PerLayerKVDetachContext).

    Returns `(loss_val, emb_grad [T, d], max_inactive_hidden_grad, max_inactive_embed_grad)`.
    Leaves parameter gradients in `model.parameters()[*].grad`.
    """
    fwd.model.zero_grad(set_to_none=True)
    embeds = fwd.embed(input_ids).detach().requires_grad_(True)

    max_inact_h: Optional[float] = None
    max_inact_e: Optional[float] = None

    if shared_mask is None and layer_masks is None:
        loss = _chunked_ce_loss(fwd, embeds, decision_indices, targets, head_chunk=head_chunk)
        loss_val = float(loss.item())
        loss.backward()
    elif shared_mask is not None:
        with CDWBContext(
            fwd.hook_module,
            shared_mask,
            record_hidden_grads=True,
            hidden_grad_reduce="token_norm",
        ) as ctx:
            loss = _chunked_ce_loss(fwd, embeds, decision_indices, targets, head_chunk=head_chunk)
            loss_val = float(loss.item())
            loss.backward()
        _, max_inact_h = verify_inactive_grad_zero(ctx.hidden_grads, shared_mask, atol=0.0)
        inact_e = ~shared_mask.to(device=embeds.device)
        max_inact_e = float(embeds.grad[0, inact_e].detach().float().abs().max().item()) if bool(inact_e.any().item()) else 0.0
    else:
        assert layer_masks is not None
        with PerLayerKVDetachContext(fwd.hook_module, layer_masks, record_hidden_grads=True) as ctx:
            loss = _chunked_ce_loss(fwd, embeds, decision_indices, targets, head_chunk=head_chunk)
            loss_val = float(loss.item())
            loss.backward()
        max_inact_h = _verify_per_layer_isolation(ctx.hidden_grads, layer_masks)
        inact_e = ~layer_masks[0].to(device=embeds.device)
        max_inact_e = float(embeds.grad[0, inact_e].detach().float().abs().max().item()) if bool(inact_e.any().item()) else 0.0

    assert embeds.grad is not None
    return loss_val, embeds.grad[0].detach().clone(), max_inact_h, max_inact_e


def build_selector_masks(
    fwd: DecisionForward,
    input_ids: torch.Tensor,
    example: AgenticCodingExample,
    *,
    methods: Sequence[str],
    target_ratio: float,
    window_size: int,
    depth_power: float,
    query_chunk_size: int,
) -> dict[str, dict[str, Any]]:
    """Build active-set masks (`shared_mask [T]` or `layer_masks [L, T]`) for every requested method."""
    seq_len = int(input_ids.shape[1])
    num_layers = fwd.num_layers
    s_cpu = torch.tensor(example.assistant_decision_indices, dtype=torch.long)

    needs_attn = any(m in ("cdwb_2hop", "cdwb_1hop", "cdwb_nested_cone") for m in methods)
    needs_td = any(m in ("tokendrop_global", "tokendrop_bottom_up") for m in methods)

    def _attn_fn(queries: torch.Tensor) -> list[torch.Tensor]:
        with torch.no_grad():
            return extract_layer_attentions_for_queries(
                fwd.hook_module,
                input_ids,
                query_indices=queries.to(device=input_ids.device, dtype=torch.long),
                head_reduce="mean",
                query_chunk_size=query_chunk_size,
                output_device="cpu",
            )

    attn_s: Optional[list[torch.Tensor]] = _attn_fn(s_cpu) if needs_attn else None
    td_res = (
        select_tokendrop_resnorm(
            fwd.model,
            input_ids,
            s_cpu.to(device=input_ids.device),
            target_ratio=target_ratio,
            causal_only=True,
        )
        if needs_td
        else None
    )

    out: dict[str, dict[str, Any]] = {}
    for m in methods:
        if m == "cdwb_2hop":
            assert attn_s is not None
            res = select_active_set(
                seq_len=seq_len,
                decision_indices=s_cpu,
                attn_weights=attn_s,
                window_size=window_size,
                target_ratio=target_ratio,
                num_hops=2,
                depth_power=depth_power,
                mode="cdwb",
                seed=example.seed,
                query_indices=s_cpu,
                attn_query_fn=_attn_fn,
            )
            out[m] = {"shared_mask": res.active_mask, "layer_masks": None, "active_ratio": res.active_ratio}
        elif m == "cdwb_1hop":
            assert attn_s is not None
            res = select_active_set(
                seq_len=seq_len,
                decision_indices=s_cpu,
                attn_weights=attn_s,
                window_size=window_size,
                target_ratio=target_ratio,
                num_hops=1,
                depth_power=depth_power,
                mode="cdwb",
                seed=example.seed,
                query_indices=s_cpu,
            )
            out[m] = {"shared_mask": res.active_mask, "layer_masks": None, "active_ratio": res.active_ratio}
        elif m == "cdwb_nested_cone":
            assert attn_s is not None
            # Per-layer incoming mass from S: attn_s[l] has shape [1, 1, |S|, T] or [1, |S|, T].
            pl_mass = torch.zeros((num_layers, seq_len), dtype=torch.float32)
            for ell, a in enumerate(attn_s):
                a3 = a.squeeze(0) if a.ndim == 4 else a  # [1, |S|, T]
                pl_mass[ell] = a3.mean(dim=0).sum(dim=0).float()
            pl_prob = pl_mass / pl_mass.sum(dim=1, keepdim=True).clamp(min=1e-12)
            lw = _reverse_depth_weights(num_layers, depth_power, torch.device("cpu"))
            cone_masks = build_nested_causal_cone(pl_prob, s_cpu, target_ratio=target_ratio, layer_weights=lw)
            out[m] = {
                "shared_mask": None,
                "layer_masks": cone_masks,
                "active_ratio": float(cone_masks.float().mean().item()),
                "per_layer_rho": [round(float(cone_masks[l].float().mean().item()), 4) for l in range(num_layers)],
            }
        elif m == "tokendrop_global":
            assert td_res is not None
            g_mask = td_res.global_active_set.active_mask.detach().to("cpu")
            out[m] = {
                "shared_mask": g_mask,
                "layer_masks": None,
                "active_ratio": float(td_res.global_active_set.active_ratio),
            }
        elif m == "tokendrop_bottom_up":
            assert td_res is not None
            bu = td_res.bottom_up_layer_masks.detach().to("cpu")
            out[m] = {
                "shared_mask": None,
                "layer_masks": bu,
                "active_ratio": float(td_res.mean_layer_ratio),
                "per_layer_rho": [round(float(bu[l].float().mean().item()), 4) for l in range(num_layers)],
            }
        elif m == "no_anchor":
            res = select_active_set(
                seq_len=seq_len,
                decision_indices=s_cpu,
                attn_weights=None,
                window_size=window_size,
                target_ratio=target_ratio,
                num_hops=1,
                mode="no_anchor",
                seed=example.seed,
            )
            out[m] = {"shared_mask": res.active_mask, "layer_masks": None, "active_ratio": res.active_ratio}
        elif m == "random":
            res = select_active_set(
                seq_len=seq_len,
                decision_indices=s_cpu,
                attn_weights=None,
                window_size=window_size,
                target_ratio=target_ratio,
                num_hops=1,
                mode="random",
                seed=example.seed,
            )
            out[m] = {"shared_mask": res.active_mask, "layer_masks": None, "active_ratio": res.active_ratio}
        else:
            raise ValueError(f"Unknown method {m!r}; expected subset of {ALL_METHODS}")
    return out


def evaluate_example(
    fwd: DecisionForward,
    example: AgenticCodingExample,
    *,
    methods: Sequence[str],
    target_ratio: float,
    window_size: int,
    depth_power: float,
    query_chunk_size: int,
    head_chunk: int,
    min_logprob_drop: float,
    min_bug_grad_share: float,
    min_bug_grad_enrichment: float,
    measure_invalid: bool = False,
) -> dict[str, Any]:
    """Evaluate validity + all selectors on one multi-turn agentic coding trajectory."""
    device = fwd.device
    input_ids = torch.tensor([example.full_ids[:-1]], dtype=torch.long, device=device)
    decision_idx = torch.tensor(example.assistant_decision_indices, dtype=torch.long, device=device)
    targets = torch.tensor([example.full_ids[p + 1] for p in example.assistant_decision_indices], dtype=torch.long, device=device)

    # 1. Behavioural dependence: does corrupting the buried bug line hurt Turn 5 diagnosis+patch?
    clean_lp = _patch_logprob_sum(fwd, example.full_ids, example.patch_decision_indices, device, head_chunk=head_chunk)
    delta_len = len(example.corrupted_full_ids) - len(example.full_ids)
    corr_patch_pos = [p + delta_len for p in example.patch_decision_indices]
    corr_lp = _patch_logprob_sum(fwd, example.corrupted_full_ids, corr_patch_pos, device, head_chunk=head_chunk)
    logprob_drop = clean_lp - corr_lp

    # 2. Exact backward pass -> reference parameter grads + exact input-embedding grad on bug span.
    exact_loss, exact_emb_grad, _, _ = _backward_once(
        fwd, input_ids, decision_idx, targets, head_chunk=head_chunk
    )
    exact_param_snap = snapshot_grads_on_device(fwd.model)
    fwd.model.zero_grad(set_to_none=True)

    # Gradient dependence validity on buried bug span vs distractor code.
    emb_energy = (exact_emb_grad.detach().float() ** 2).sum(dim=-1)  # [T]
    total_energy = float(emb_energy.sum().item())
    bug_idx_t = torch.tensor(example.bug_span_indices, dtype=torch.long, device=device)
    dist_idx_t = torch.tensor(example.distractor_code_indices, dtype=torch.long, device=device)
    bug_energy = float(emb_energy.index_select(0, bug_idx_t).sum().item()) if bug_idx_t.numel() else 0.0
    dist_energy = float(emb_energy.index_select(0, dist_idx_t).sum().item()) if dist_idx_t.numel() else 0.0

    bug_grad_share = math.sqrt(bug_energy / total_energy) if total_energy > 0.0 else 0.0
    mean_bug_e = bug_energy / max(1, int(bug_idx_t.numel()))
    mean_dist_e = dist_energy / max(1, int(dist_idx_t.numel()))
    bug_grad_enrichment = (mean_bug_e / mean_dist_e) if mean_dist_e > 0.0 else (float("inf") if mean_bug_e > 0 else 0.0)

    valid_behav = bool(logprob_drop >= float(min_logprob_drop))
    valid_grad = bool(bug_grad_share >= float(min_bug_grad_share) and bug_grad_enrichment >= float(min_bug_grad_enrichment))
    is_valid = bool(valid_behav and valid_grad)

    record: dict[str, Any] = {
        "example_id": example.example_id,
        "template": example.template,
        "seq_len": example.seq_len,
        "assistant_loss_fraction": round(example.assistant_loss_fraction, 4),
        "num_assistant_tokens": len(example.assistant_decision_indices),
        "num_bug_tokens": len(example.bug_span_indices),
        "exact_loss": round(exact_loss, 6),
        "validity": {
            "valid": is_valid,
            "valid_behavioural": valid_behav,
            "valid_gradient": valid_grad,
            "clean_patch_logprob": round(clean_lp, 4),
            "corrupted_patch_logprob": round(corr_lp, 4),
            "logprob_drop": round(logprob_drop, 4),
            "bug_grad_share": round(bug_grad_share, 6),
            "bug_grad_enrichment": round(bug_grad_enrichment, 3) if math.isfinite(bug_grad_enrichment) else None,
        },
        "methods": {},
    }

    if (not is_valid) and (not measure_invalid):
        del exact_param_snap, exact_emb_grad
        return record

    selector_masks = build_selector_masks(
        fwd,
        input_ids,
        example,
        methods=methods,
        target_ratio=target_ratio,
        window_size=window_size,
        depth_power=depth_power,
        query_chunk_size=query_chunk_size,
    )

    bug_idx_cpu = torch.tensor(example.bug_span_indices, dtype=torch.long)
    for m_name, spec in selector_masks.items():
        s_mask = spec["shared_mask"]
        l_masks = spec["layer_masks"]

        loss_m, emb_grad_m, max_inact_h, max_inact_e = _backward_once(
            fwd,
            input_ids,
            decision_idx,
            targets,
            shared_mask=s_mask,
            layer_masks=l_masks,
            head_chunk=head_chunk,
        )
        param_fid = grad_fidelity_on_device(exact_param_snap, fwd.model)
        fwd.model.zero_grad(set_to_none=True)

        bug_cos = _span_grad_cosine(exact_emb_grad, emb_grad_m, example.bug_span_indices)
        if s_mask is not None:
            bug_rec_mean = float(s_mask[bug_idx_cpu].float().mean().item()) if bug_idx_cpu.numel() else 0.0
            bug_rec_l0 = bug_rec_mean
            top_down_nested = True
        else:
            assert l_masks is not None
            bug_rec_mean = float(l_masks[:, bug_idx_cpu].float().mean().item()) if bug_idx_cpu.numel() else 0.0
            bug_rec_l0 = float(l_masks[0, bug_idx_cpu].float().mean().item()) if bug_idx_cpu.numel() else 0.0
            top_down_nested = all(
                bool((l_masks[l] | ~l_masks[l + 1]).all().item()) for l in range(l_masks.shape[0] - 1)
            )

        record["methods"][m_name] = {
            "active_ratio": round(float(spec["active_ratio"]), 4),
            "per_layer_rho": spec.get("per_layer_rho"),
            "top_down_nested": top_down_nested,
            "global_grad_cosine": round(float(param_fid["cosine"]), 6),
            "global_grad_rel_l2": round(float(param_fid["rel_l2"]), 6),
            "bug_grad_cosine": round(float(bug_cos), 6) if math.isfinite(bug_cos) else None,
            "bug_recall": round(bug_rec_mean, 4),
            "bug_recall_layer0": round(bug_rec_l0, 4),
            "forward_loss_diff": abs(loss_m - exact_loss),
            "max_inactive_hidden_grad": float(max_inact_h) if max_inact_h is not None else None,
            "max_inactive_embed_grad": float(max_inact_e) if max_inact_e is not None else None,
        }
        del emb_grad_m

    del exact_param_snap, exact_emb_grad
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return record


# ======================================================================================
# Aggregation, Verdict & 3-Panel Publication Plotter
# ======================================================================================


def _ci_block(values: Sequence[float], confidence: float, n_boot: int, seed: int) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"mean": None, "ci": [None, None], "n": 0, "se": None}
    ci = mean_ci(clean, confidence=confidence, n_boot=n_boot, seed=seed)
    return {
        "mean": round(float(ci.estimate), 6),
        "ci": [round(float(ci.lo), 6) if math.isfinite(ci.lo) else None, round(float(ci.hi), 6) if math.isfinite(ci.hi) else None],
        "n": int(ci.n),
        "se": round(float(ci.se), 6) if (ci.se is not None and math.isfinite(ci.se)) else None,
        "method": ci.method,
    }


def _paired_block(a_vals: Sequence[float], b_vals: Sequence[float], confidence: float, n_boot: int, seed: int) -> dict[str, Any]:
    pairs = [
        (float(a), float(b))
        for a, b in zip(a_vals, b_vals)
        if a is not None and b is not None and math.isfinite(float(a)) and math.isfinite(float(b))
    ]
    if not pairs:
        return {"diff_mean": None, "ci": [None, None], "n": 0}
    ci = paired_diff_ci([p[0] for p in pairs], [p[1] for p in pairs], confidence=confidence, n_boot=n_boot, seed=seed)
    return {
        "diff_mean": round(float(ci.estimate), 6),
        "ci": [round(float(ci.lo), 6) if math.isfinite(ci.lo) else None, round(float(ci.hi), 6) if math.isfinite(ci.hi) else None],
        "n": int(ci.n),
        "method": ci.method,
    }


def summarize_and_verdict(
    records: list[dict[str, Any]],
    methods: Sequence[str],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], GateVerdict]:
    valid_recs = [r for r in records if r["validity"]["valid"] and r["methods"]]
    measured_recs = [r for r in records if r["methods"]]
    # Use valid examples for real runs; fall back to measured examples in tiny-debug (plumbing only).
    eval_recs = valid_recs if (valid_recs or not args.tiny_debug) else measured_recs
    using_invalid_for_plumbing = bool(args.tiny_debug and not valid_recs and measured_recs)

    agg: dict[str, dict[str, Any]] = {}
    for m in methods:
        m_recs = [r["methods"][m] for r in eval_recs if m in r["methods"]]
        per_l_rhos = [x["per_layer_rho"] for x in m_recs if x.get("per_layer_rho")]
        mean_per_layer_rho = (
            [round(float(v), 4) for v in np.mean(np.asarray(per_l_rhos, dtype=np.float64), axis=0).tolist()]
            if per_l_rhos
            else None
        )
        max_h = max((x["max_inactive_hidden_grad"] for x in m_recs if x["max_inactive_hidden_grad"] is not None), default=None)
        max_e = max((x["max_inactive_embed_grad"] for x in m_recs if x["max_inactive_embed_grad"] is not None), default=None)
        max_loss_diff = max((x["forward_loss_diff"] for x in m_recs), default=None)
        agg[m] = {
            "n": len(m_recs),
            "active_ratio_mean": round(float(np.mean([x["active_ratio"] for x in m_recs])), 4) if m_recs else None,
            "per_layer_rho_mean": mean_per_layer_rho,
            "top_down_nested": all(x["top_down_nested"] for x in m_recs) if m_recs else None,
            "global_grad_cosine": _ci_block([x["global_grad_cosine"] for x in m_recs], args.confidence, args.n_boot, args.seed),
            "global_grad_rel_l2": _ci_block([x["global_grad_rel_l2"] for x in m_recs], args.confidence, args.n_boot, args.seed),
            "bug_grad_cosine": _ci_block([x["bug_grad_cosine"] for x in m_recs], args.confidence, args.n_boot, args.seed),
            "bug_recall": _ci_block([x["bug_recall"] for x in m_recs], args.confidence, args.n_boot, args.seed),
            "bug_recall_layer0": _ci_block([x["bug_recall_layer0"] for x in m_recs], args.confidence, args.n_boot, args.seed),
            "max_inactive_hidden_grad": max_h,
            "max_inactive_embed_grad": max_e,
            "all_inactive_zero": bool(max_h is not None and max_h <= args.isolation_atol) if m_recs else None,
            "max_forward_loss_diff": max_loss_diff,
        }

    # Paired comparisons
    comparisons: dict[str, dict[str, Any]] = {}
    pair_specs = [
        ("cdwb_2hop", "tokendrop_global"),
        ("cdwb_2hop", "tokendrop_bottom_up"),
        ("cdwb_2hop", "no_anchor"),
        ("cdwb_2hop", "random"),
        ("cdwb_2hop", "cdwb_1hop"),
        ("cdwb_nested_cone", "cdwb_1hop"),
        ("cdwb_nested_cone", "cdwb_2hop"),
        ("cdwb_nested_cone", "tokendrop_global"),
        ("cdwb_nested_cone", "tokendrop_bottom_up"),
    ]
    for a, b in pair_specs:
        if a not in methods or b not in methods:
            continue
        common = [r for r in eval_recs if a in r["methods"] and b in r["methods"]]
        if not common:
            continue
        comparisons[f"{a}_minus_{b}"] = {
            "bug_grad_cosine": _paired_block(
                [r["methods"][a]["bug_grad_cosine"] for r in common],
                [r["methods"][b]["bug_grad_cosine"] for r in common],
                args.confidence,
                args.n_boot,
                args.seed,
            ),
            "global_grad_cosine": _paired_block(
                [r["methods"][a]["global_grad_cosine"] for r in common],
                [r["methods"][b]["global_grad_cosine"] for r in common],
                args.confidence,
                args.n_boot,
                args.seed,
            ),
            "bug_recall": _paired_block(
                [r["methods"][a]["bug_recall"] for r in common],
                [r["methods"][b]["bug_recall"] for r in common],
                args.confidence,
                args.n_boot,
                args.seed,
            ),
        }

    # Gate verdict
    v = GateVerdict(GATE_NAME)
    v.add_precondition(
        "real pretrained model (not --tiny-debug)",
        not bool(args.tiny_debug),
        "tiny random model on stub tokenizer: plumbing check only" if args.tiny_debug else str(args.model),
    )
    v.add_precondition(
        f"enough valid coding trajectories (>= {args.min_valid_examples})",
        len(valid_recs) >= int(args.min_valid_examples),
        f"{len(valid_recs)}/{len(records)} examples passed behavioural (drop >= {args.min_logprob_drop}) & gradient validity",
    )

    nested_exact_methods = [m for m in ("cdwb_2hop", "cdwb_1hop", "cdwb_nested_cone", "no_anchor", "random") if m in agg and agg[m]["n"] > 0]
    iso_ok = bool(nested_exact_methods) and all(bool(agg[m]["all_inactive_zero"]) for m in nested_exact_methods)
    iso_max = max((agg[m]["max_inactive_hidden_grad"] or 0.0 for m in nested_exact_methods), default=0.0)
    v.add_precondition(
        "exact detach isolation on CDWB & nested-cone methods (max_inactive_grad == 0.0)",
        iso_ok,
        f"max inactive |dL/dh| across {nested_exact_methods} = {iso_max:g} (atol={args.isolation_atol:g})",
    )

    ratios_ok = bool(eval_recs) and all(
        agg[m]["active_ratio_mean"] is not None and abs(agg[m]["active_ratio_mean"] - args.target_ratio) <= args.ratio_tol
        for m in methods
        if agg[m]["n"] > 0
    )
    v.add_precondition(
        f"all selectors matched to target mean rho={args.target_ratio:g} (tol={args.ratio_tol:g})",
        ratios_ok,
        ", ".join(f"{m}={agg[m]['active_ratio_mean']}" for m in methods if agg[m]["n"] > 0),
    )

    fwd_max = max((agg[m]["max_forward_loss_diff"] or 0.0 for m in methods if agg[m]["n"] > 0), default=0.0)
    v.add_precondition(
        f"forward loss invariance (max |loss_diff| <= {args.forward_tol:g})",
        bool(eval_recs) and fwd_max <= args.forward_tol,
        f"max |loss_diff| = {fwd_max:.3e}",
    )

    # Criteria: CDWB beats TokenDrop, no_anchor, and random on buried-bug-span grad cosine.
    for other in ("tokendrop_global", "no_anchor", "random"):
        key = f"cdwb_2hop_minus_{other}"
        cname = f"cdwb_2hop beats {other} on buried-bug-span grad cosine"
        if key not in comparisons or comparisons[key]["bug_grad_cosine"]["diff_mean"] is None:
            v.add_criterion(cname, INCONCLUSIVE, detail="comparison unavailable")
            continue
        blk = comparisons[key]["bug_grad_cosine"]
        lo, hi = blk["ci"]
        if lo is None or hi is None:
            status = INCONCLUSIVE
        elif lo > 0.0:
            status = PASS
        elif hi < 0.0:
            status = FAIL
        else:
            status = INCONCLUSIVE
        v.add_criterion(
            cname,
            status,
            value=blk["diff_mean"],
            ci=(lo if lo is not None else float("nan"), hi if hi is not None else float("nan")),
            threshold=0.0,
            confidence=args.confidence,
            detail=f"paired diff {blk['diff_mean']:+.4f} [{lo}, {hi}] over n={blk['n']} examples",
        )

    if "tokendrop_bottom_up" in agg and agg["tokendrop_bottom_up"]["n"] > 0:
        td_leak = agg["tokendrop_bottom_up"]["max_inactive_hidden_grad"]
        v.add_note(
            f"Residual-stream isolation diagnostic: tokendrop_bottom_up max inactive |dL/dh| = {td_leak:.3e} "
            "(non-zero leak expected because bottom-up U_0 ⊆ ... ⊆ U_{L-1} opposes backward residual flow), "
            f"vs cdwb_nested_cone = {agg.get('cdwb_nested_cone', {}).get('max_inactive_hidden_grad', 0.0):.3e}. "
            "Note: evaluating tokendrop_bottom_up via KV-detach leaves residual-leaked MLP/Norm/Q/O gradients "
            "intact on U_l^c, which is strictly generous to TokenDrop relative to a packed token-skipping kernel."
        )
    if using_invalid_for_plumbing:
        v.add_note("Plumbing mode (--tiny-debug): metrics summarize random-model trajectories that failed validity.")

    summary = {
        "schema_version": SCHEMA_VERSION,
        "gate": GATE_NAME,
        "n_examples_generated": len(records),
        "n_examples_valid": len(valid_recs),
        "n_examples_summarized": len(eval_recs),
        "using_invalid_for_plumbing": using_invalid_for_plumbing,
        "mean_seq_len": round(float(np.mean([r["seq_len"] for r in eval_recs])), 1) if eval_recs else None,
        "mean_assistant_loss_fraction": (
            round(float(np.mean([r["assistant_loss_fraction"] for r in eval_recs])), 4) if eval_recs else None
        ),
        "methods": list(methods),
        "agg": agg,
        "comparisons": comparisons,
        "verdict": v.to_dict(),
    }
    return summary, v


def plot_agentic_coding(summary: dict[str, Any], out_path: Path) -> Path:
    """Render 3-panel publication figure (`agentic_coding_vs_tokendrop.png`)."""
    methods = [m for m in summary["methods"] if summary["agg"].get(m, {}).get("n", 0) > 0]
    agg = summary["agg"]
    if not methods:
        raise ValueError("No measured methods available to plot.")

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, (ax_bug, ax_glob, ax_lay) = plt.subplots(1, 3, figsize=(17.0, 5.0))
    short_names = {
        "cdwb_2hop": "CDWB\n2-hop",
        "cdwb_1hop": "CDWB\n1-hop",
        "cdwb_nested_cone": "CDWB\nNested Cone",
        "tokendrop_global": "TokenDrop\nGlobal",
        "tokendrop_bottom_up": "TokenDrop\nBottom-Up",
        "no_anchor": "No-Anchor\nWindow",
        "random": "Random-U",
    }
    colors = {
        "cdwb_2hop": "#0072B2",
        "cdwb_1hop": "#56B4E9",
        "cdwb_nested_cone": "#009E73",
        "tokendrop_global": "#E69F00",
        "tokendrop_bottom_up": "#D55E00",
        "no_anchor": "#7F7F7F",
        "random": "#CC79A7",
    }

    x = np.arange(len(methods))
    w = 0.36

    # Panel (a): Buried-Bug-Span Grad Cosine & Bug-Span Recall
    bug_cos = [agg[m]["bug_grad_cosine"]["mean"] or 0.0 for m in methods]
    bug_cos_lo = [max(0.0, (agg[m]["bug_grad_cosine"]["mean"] or 0.0) - (agg[m]["bug_grad_cosine"]["ci"][0] or 0.0)) for m in methods]
    bug_cos_hi = [max(0.0, (agg[m]["bug_grad_cosine"]["ci"][1] or 0.0) - (agg[m]["bug_grad_cosine"]["mean"] or 0.0)) for m in methods]

    bug_rec = [agg[m]["bug_recall"]["mean"] or 0.0 for m in methods]
    bug_rec_lo = [max(0.0, (agg[m]["bug_recall"]["mean"] or 0.0) - (agg[m]["bug_recall"]["ci"][0] or 0.0)) for m in methods]
    bug_rec_hi = [max(0.0, (agg[m]["bug_recall"]["ci"][1] or 0.0) - (agg[m]["bug_recall"]["mean"] or 0.0)) for m in methods]

    ax_bug.bar(x - w / 2, bug_cos, width=w, yerr=[bug_cos_lo, bug_cos_hi], capsize=3,
               color=[colors.get(m, "#444") for m in methods], edgecolor="#222", linewidth=0.6, label="Bug-Span Grad Cos")
    ax_bug.bar(x + w / 2, bug_rec, width=w, yerr=[bug_rec_lo, bug_rec_hi], capsize=3,
               color=[colors.get(m, "#444") for m in methods], alpha=0.42, hatch="//", edgecolor="#222", linewidth=0.6, label="Bug-Span Recall")
    ax_bug.set_xticks(x)
    ax_bug.set_xticklabels([short_names.get(m, m) for m in methods], fontsize=8.2)
    ax_bug.set_ylim(0.0, 1.12)
    ax_bug.set_ylabel("Score (0–1)")
    ax_bug.set_title("(a) Buried-Bug-Span Grad Cosine & Recall\n(Zero-Policy-Bias Sparse Coding Loss)")
    ax_bug.grid(True, axis="y", alpha=0.25)
    ax_bug.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel (b): All-Parameter Global Grad Cosine + Exact Isolation Badge
    g_cos = [agg[m]["global_grad_cosine"]["mean"] or 0.0 for m in methods]
    g_lo = [max(0.0, (agg[m]["global_grad_cosine"]["mean"] or 0.0) - (agg[m]["global_grad_cosine"]["ci"][0] or 0.0)) for m in methods]
    g_hi = [max(0.0, (agg[m]["global_grad_cosine"]["ci"][1] or 0.0) - (agg[m]["global_grad_cosine"]["mean"] or 0.0)) for m in methods]

    bars = ax_glob.bar(x, g_cos, width=0.58, yerr=[g_lo, g_hi], capsize=3,
                       color=[colors.get(m, "#444") for m in methods], edgecolor="#222", linewidth=0.6)
    for bar, m in zip(bars, methods):
        inact = agg[m]["max_inactive_hidden_grad"]
        badge = "inact=0" if (inact is not None and inact == 0.0) else (f"LEAK\n{inact:.1e}" if inact is not None else "")
        bcol = "#006400" if (inact is not None and inact == 0.0) else "#B2182B"
        ax_glob.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(1.06, bar.get_height() + 0.04),
            badge,
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color=bcol,
        )
    ax_glob.set_xticks(x)
    ax_glob.set_xticklabels([short_names.get(m, m) for m in methods], fontsize=8.2)
    ax_glob.set_ylim(0.0, 1.16)
    ax_glob.set_ylabel("All-Parameter Gradient Cosine")
    ax_glob.set_title("(b) All-Param Grad Cosine & Exact Isolation")
    ax_glob.grid(True, axis="y", alpha=0.25)

    # Panel (c): Per-Layer Active Budget Profile (Nested Cone vs TokenDrop Bottom-Up vs Shared)
    plotted_layer = False
    for m_key, label, style in (
        ("cdwb_nested_cone", "CDWB Nested Cone (U_0 ⊇ ... ⊇ U_{L-1}, exact 0 leak)", "-o"),
        ("tokendrop_bottom_up", "TokenDrop Bottom-Up (U_0 ⊆ ... ⊆ U_{L-1}, leaks)", "--D"),
    ):
        prof = agg.get(m_key, {}).get("per_layer_rho_mean")
        if prof:
            ax_lay.plot(range(len(prof)), prof, style, linewidth=2.1, markersize=5.0, color=colors[m_key], label=label)
            plotted_layer = True
    target_rho = next((agg[m]["active_ratio_mean"] for m in methods if agg[m]["active_ratio_mean"] is not None), 0.20)
    ax_lay.axhline(target_rho, color="#333333", linestyle=":", linewidth=1.3, label=f"Shared U mean ρ = {target_rho:.2f}")
    if summary.get("mean_assistant_loss_fraction") is not None:
        ax_lay.axhline(
            summary["mean_assistant_loss_fraction"],
            color="#666666",
            linestyle="-.",
            linewidth=1.1,
            label=f"Assistant loss |S|/T = {summary['mean_assistant_loss_fraction']:.2f}",
        )
    ax_lay.set_xlabel("Transformer Layer Index ℓ")
    ax_lay.set_ylabel("Per-Layer Active Ratio ρ_ℓ = |U_ℓ| / T")
    ax_lay.set_title("(c) Per-Layer Budget Profile (Matched Mean ρ)")
    ax_lay.grid(True, alpha=0.25)
    if plotted_layer:
        ax_lay.legend(loc="best", fontsize=7.6, frameon=True, framealpha=0.9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def print_console_summary(summary: dict[str, Any], verdict: GateVerdict) -> None:
    print(
        f"\n=== {GATE_NAME} ===\n"
        f"Examples: {summary['n_examples_valid']}/{summary['n_examples_generated']} valid "
        f"(summarized={summary['n_examples_summarized']}), mean T={summary['mean_seq_len']}, "
        f"mean |S|/T={summary['mean_assistant_loss_fraction']}",
        flush=True,
    )
    print(
        f"{'Method':<20} {'|U|/T':>6} {'GlobCos':>9} {'GlobRelL2':>10} {'BugCos':>9} {'BugRec':>8} {'BugRecL0':>9} {'MaxInactG':>10}",
        flush=True,
    )
    for m in summary["methods"]:
        a = summary["agg"][m]
        if a["n"] == 0:
            continue
        def _f(v: Any, d: int = 4) -> str:
            return f"{float(v):.{d}f}" if v is not None else "n/a"
        inact = f"{a['max_inactive_hidden_grad']:.2e}" if a["max_inactive_hidden_grad"] is not None else "n/a"
        print(
            f"{m:<20} {_f(a['active_ratio_mean'], 3):>6} {_f(a['global_grad_cosine']['mean']):>9} "
            f"{_f(a['global_grad_rel_l2']['mean']):>10} {_f(a['bug_grad_cosine']['mean']):>9} "
            f"{_f(a['bug_recall']['mean']):>8} {_f(a['bug_recall_layer0']['mean']):>9} {inact:>10}",
            flush=True,
        )
    if summary.get("comparisons"):
        print("\nPaired comparisons (95% CI):", flush=True)
        for cname, blk in summary["comparisons"].items():
            bg = blk["bug_grad_cosine"]
            gg = blk["global_grad_cosine"]
            if bg["diff_mean"] is None and gg["diff_mean"] is None:
                continue
            print(
                f"  {cname:<38} | BugCos {bg['diff_mean']:+.4f} {bg['ci']} | GlobCos {gg['diff_mean']:+.4f} {gg['ci']}",
                flush=True,
            )
    print("\n" + verdict.format(), flush=True)


# ======================================================================================
# CLI & Orchestration
# ======================================================================================


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="RQ1: Zero-Policy-Bias Multi-Turn Agentic Coding Benchmark (CDWB & Nested Cones vs TokenDrop).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--tiny-debug", action="store_true", help="Fast CPU smoke test (tiny random Qwen3, T=256).")
    p.add_argument("--model", type=str, default=None, help="HF CausalLM ID (e.g. Qwen/Qwen3-4B).")
    p.add_argument("--tokenizer", type=str, default=None, help="Tokenizer ID (default: --model).")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--attn-implementation", type=str, default="sdpa")
    p.add_argument("--grad-checkpointing", action="store_true", help="Enable non-reentrant activation checkpointing.")
    p.add_argument("--context-len", type=int, default=4096, help="Target trajectory length T in tokens.")
    p.add_argument("--num-examples", type=int, default=32, help="Number of coding trajectories to generate.")
    p.add_argument("--target-valid", type=int, default=24, help="Stop early once this many valid examples exist (0=off).")
    p.add_argument("--methods", type=str, default=",".join(ALL_METHODS), help="Comma-separated selectors.")
    p.add_argument("--target-ratio", type=float, default=0.20, help="Matched mean active ratio |U|/T.")
    p.add_argument("--window-size", type=int, default=32, help="Local causal window radius W.")
    p.add_argument("--depth-power", type=float, default=1.0, help="Reverse-depth exponent p.")
    p.add_argument("--query-chunk-size", type=int, default=256, help="Query chunk for attention extraction.")
    p.add_argument("--head-chunk", type=int, default=256, help="Chunk size for float32 lm_head CE.")
    p.add_argument("--min-logprob-drop", type=float, default=0.5, help="Validity (a): patch logprob drop on bug corruption.")
    p.add_argument("--min-bug-grad-share", type=float, default=0.005, help="Validity (b): bug-span share of embed grad norm.")
    p.add_argument("--min-bug-grad-enrichment", type=float, default=3.0, help="Validity (b): bug vs distractor energy ratio.")
    p.add_argument("--min-valid-examples", type=int, default=16)
    p.add_argument("--isolation-atol", type=float, default=0.0)
    p.add_argument("--forward-tol", type=float, default=1e-4)
    p.add_argument("--ratio-tol", type=float, default=0.015)
    p.add_argument("--confidence", type=float, default=0.95)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--measure-invalid", action="store_true", help="Also run selectors on invalid examples (excluded from real verdict).")
    p.add_argument("--exit-code-from-verdict", action="store_true", help="Exit 0/1/2 from verdict (ignored in --tiny-debug).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/agentic_coding")
    return p


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    methods = [m.strip() for m in str(args.methods).split(",") if m.strip()]
    unknown = [m for m in methods if m not in ALL_METHODS]
    if unknown or not methods:
        raise ValueError(f"Unknown methods {unknown}; valid: {ALL_METHODS}")

    t_start = time.perf_counter()
    if args.tiny_debug:
        device = torch.device("cpu")
        args.context_len = min(int(args.context_len), 256)
        args.num_examples = min(int(args.num_examples), 4)
        args.window_size = min(int(args.window_size), 4)
        args.n_boot = min(int(args.n_boot), 300)
        args.measure_invalid = True

        tokenizer: Any = WordStubTokenizer()
        # Generate examples first so WordStubTokenizer knows its full vocabulary size.
        examples = [
            build_agentic_coding_example(
                tokenizer,
                context_len=args.context_len,
                template=BUG_TEMPLATES[i % len(BUG_TEMPLATES)],
                seed=int(args.seed) + i * 31,
                bug_position_frac=0.20 + 0.05 * (i % 3),
                compact_tiny=True,
            )
            for i in range(args.num_examples)
        ]
        model = make_tiny_random_lm(
            vocab_size=tokenizer.vocab_size + 16,
            arch="qwen3",
            hidden_size=48,
            num_layers=4,
            num_heads=4,
            num_kv_heads=2,
            seed=int(args.seed),
            attn_implementation="eager",
        ).to(device)
        model_info = {"model": "tiny_random_qwen3", "pretrained": False, "device": str(device), "dtype": "float32"}
    else:
        if not args.model:
            raise ValueError("Pass --model <HF model ID> or --tiny-debug.")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device(
            "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (args.device if args.device != "auto" else "cpu")
        )
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
        if device.type == "cpu" and dtype != torch.float32:
            dtype = torch.float32
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                args.model, dtype=dtype, attn_implementation=args.attn_implementation
            ).to(device)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                args.model, torch_dtype=dtype, attn_implementation=args.attn_implementation
            ).to(device)
        examples = [
            build_agentic_coding_example(
                tokenizer,
                context_len=args.context_len,
                template=BUG_TEMPLATES[i % len(BUG_TEMPLATES)],
                seed=int(args.seed) + i * 31,
                bug_position_frac=0.18 + 0.06 * (i % 4),
                compact_tiny=False,
            )
            for i in range(args.num_examples)
        ]
        model_info = {
            "model": args.model,
            "pretrained": True,
            "device": str(device),
            "dtype": str(dtype),
            "attn_implementation": args.attn_implementation,
            "num_parameters": int(sum(p.numel() for p in model.parameters())),
        }

    _prepare_model(model, grad_checkpointing=bool(args.grad_checkpointing))
    fwd = DecisionForward(model, mode="auto")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    n_valid = 0

    for idx, ex in enumerate(examples):
        rec = evaluate_example(
            fwd,
            ex,
            methods=methods,
            target_ratio=args.target_ratio,
            window_size=args.window_size,
            depth_power=args.depth_power,
            query_chunk_size=args.query_chunk_size,
            head_chunk=args.head_chunk,
            min_logprob_drop=args.min_logprob_drop,
            min_bug_grad_share=args.min_bug_grad_share,
            min_bug_grad_enrichment=args.min_bug_grad_enrichment,
            measure_invalid=bool(args.measure_invalid),
        )
        records.append(rec)
        if rec["validity"]["valid"]:
            n_valid += 1
        print(
            f"  [{idx + 1}/{len(examples)}] {ex.example_id} T={ex.seq_len} |S|/T={ex.assistant_loss_fraction:.3f} "
            f"valid={rec['validity']['valid']} (drop={rec['validity']['logprob_drop']:+.2f}, "
            f"bug_share={rec['validity']['bug_grad_share']:.4f})",
            flush=True,
        )
        if (not args.tiny_debug) and args.target_valid > 0 and n_valid >= int(args.target_valid):
            break

    summary, verdict = summarize_and_verdict(records, methods, args)
    payload = {
        "model_info": model_info,
        "config": {k: v for k, v in vars(args).items()},
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        **summary,
        "records": records,
    }
    json_path = out_dir / RESULTS_FILENAME
    _write_json_atomic(json_path, payload)
    plot_path = plot_agentic_coding(summary, out_dir / PLOT_FILENAME)
    print_console_summary(summary, verdict)
    print(f"\nSaved JSON -> {json_path}\nSaved Plot -> {plot_path}", flush=True)
    gc.collect()
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    payload = run_benchmark(args)
    if args.exit_code_from_verdict and not args.tiny_debug:
        status = payload.get("verdict", {}).get("status", INCONCLUSIVE)
        return 0 if status == PASS else (1 if status == FAIL else 2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
