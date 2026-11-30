#!/usr/bin/env python3
"""SWE-bench Gold-Patch SFT Training Harness (<=12K Context, Parallel H100 Benchmark).

Trains a CausalLM (e.g. `Qwen/Qwen3-8B` BF16 base + float32 LoRA adapters) on real multi-file
GitHub PRs from `princeton-nlp/SWE-bench_bm25_13K` (`split="train"`) and evaluates held-out
Patch NLL / Perplexity / Top-1 Token Accuracy AND Edit-Line (`+`/`-`) NLL / Top-1 Accuracy on
repo-disjoint PRs from `princeton-nlp/SWE-bench_Lite_bm25_13K` (`split="test"`).

Arms (`--arm <single>` for parallel H100 containers, or `--arms <comma-list>`):
  1. `dense_full_ckpt`         : HF activation checkpointing (`use_reentrant=False`), `|U|/T = 1.0`.
  2. `cdwb_nested_u_ckpt`      : Streaming zero-cache 1-hop attention harvest (`0 B` QK cache) ->
                                 Top-Down Nested Causal Cone (`S <= U_{L-1} <= ... <= U_0`) ->
                                 `CDWBPackedContext(u_checkpointing=True, kv_storage="resident_fp8")`.
  3. `tokendrop_global_u_ckpt` : Local global residual-update-norm proxy (inspired by TokenDrop)
                                 selecting layer-normalized `||h_{l+1} - h_l||_2` union `S`
                                 (causal-only `t <= max(S)`, matched `rho`) on CDWB's
                                 `CDWBPackedContext(u_checkpointing=True)` runtime.
  4. `random_u_u_ckpt`         : Deterministic seeded random causal `U >= S` (matched `rho`) ->
                                 `CDWBPackedContext(u_checkpointing=True)`.
  5. `cdwb_1hop_u_ckpt` (opt.) : Flat 1-hop CDWB shared `U` -> `CDWBPackedContext(u_checkpointing=True)`.

Shared pre-eval reuse across parallel containers:
  1. Run once with `--pre-eval-only --output-dir <dir>` -> writes `<dir>/pre_eval.json`.
  2. Launch parallel arm containers with `--arm <arm> --pre-eval-json <dir>/pre_eval.json`;
     each container verifies exact `initial_signature` (SHA-256 over trainable LoRA weights)
     and `eval_instance_ids` before skipping pre-training evaluation.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
import weakref
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cdwb.hf_patch import (
    CDWBPackedContext,
    _CDWB_SCORING_HARVEST_ATTN_NAME,
    _cdwb_scoring_harvest_attn_forward,
    _get_scoring_ctx_stacks,
)
from cdwb.hooks import get_decoder_layers, verify_inactive_grad_zero
from cdwb.longrange_bench import WordStubTokenizer
from cdwb.lora import DEFAULT_LORA_TARGETS, attach_lora, count_lora_parameters, reset_lora
from cdwb.packed_ops import KVStorageMode, cdwb_selective_ce_loss
from cdwb.selection import _reverse_depth_weights, build_nested_causal_cone, select_active_set
from scripts.eval_swebench_real import _drop_trailing_prompt_files, _tokenize_with_offsets

SCHEMA_VERSION = 1
ARMS: tuple[str, ...] = (
    "dense_full_ckpt",
    "cdwb_nested_u_ckpt",
    "tokendrop_global_u_ckpt",
    "random_u_u_ckpt",
)
OPTIONAL_ARMS: tuple[str, ...] = (
    "cdwb_1hop_u_ckpt",
    "dense_nockpt",
    "dense_partial_ckpt_50",
    "dense_partial_ckpt_33",
    "prefix_stopgrad_u_ckpt",
    "local_window_u_ckpt",
    "head_tail_window_u_ckpt",
    "resnorm_nested_u_ckpt",
    "cdwb_nested_cached_u_ckpt",
    "random_u_3ep_u_ckpt",
)
ALL_ARMS: tuple[str, ...] = ARMS + OPTIONAL_ARMS
DENSE_ARM = "dense_full_ckpt"
DENSE_ARMS: tuple[str, ...] = (
    "dense_full_ckpt",
    "dense_nockpt",
    "dense_partial_ckpt_50",
    "dense_partial_ckpt_33",
)
PARTIAL_CKPT_FRAC: dict[str, float] = {
    "dense_partial_ckpt_50": 0.50,
    "dense_partial_ckpt_33": 1.0 / 3.0,
}
PRE_EVAL_FILENAME = "pre_eval.json"


# ======================================================================================
# CLI
# ======================================================================================


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Real 8K-12K SWE-bench coding RFT/SFT training harness (4-arm CDWB comparison).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_argument_group("model & precision")
    g.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    g.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp32"])
    g.add_argument("--device", type=str, default=None)
    g.add_argument("--trust-remote-code", action="store_true")
    g.add_argument("--tiny-debug", action="store_true", help="Fast CPU synthetic SWE-bench fixture (no downloads).")
    g.add_argument("--tiny-arch", type=str, default="qwen3", choices=["qwen2", "qwen3"])

    g = p.add_argument_group("data")
    g.add_argument("--train-dataset", type=str, default="princeton-nlp/SWE-bench_bm25_13K")
    g.add_argument("--train-split", type=str, default="train")
    g.add_argument("--eval-dataset", type=str, default="princeton-nlp/SWE-bench_Lite_bm25_13K")
    g.add_argument("--eval-split", type=str, default="test")
    g.add_argument("--num-train", type=int, default=None, help="Number of training PRs (default 240; 8 in --tiny-debug).")
    g.add_argument("--num-eval", type=int, default=None, help="Number of held-out PRs (default 100; 6 in --tiny-debug).")
    g.add_argument("--max-seq-len", type=int, default=None, help="Max token length T (default 12288; 192 in --tiny-debug).")
    g.add_argument("--min-seq-len", type=int, default=None, help="Min token length T (default 512; 32 in --tiny-debug).")
    g.add_argument("--max-patch-frac", type=float, default=None, help="Max |S|/T (default 0.15; 0.35 in --tiny-debug).")
    g.add_argument("--eval-seed", type=int, default=1234, help="Deterministic shuffle seed for held-out eval PRs.")

    g = p.add_argument_group("training & LoRA")
    g.add_argument("--arm", type=str, default=None, choices=list(ALL_ARMS), help="Single arm to run (for parallel containers).")
    g.add_argument("--arms", type=str, default=None, help=f"Comma-separated arms (default: {','.join(ARMS)}).")
    g.add_argument("--epochs", type=int, default=2)
    g.add_argument("--grad-accum", type=int, default=None, help="Micro-steps per optimizer step (default 4; 2 in --tiny-debug).")
    g.add_argument("--lora-rank", type=int, default=None, help="LoRA rank (default 32; 4 in --tiny-debug).")
    g.add_argument("--lora-alpha", type=float, default=None, help="LoRA alpha (default 64.0; 8.0 in --tiny-debug).")
    g.add_argument("--lora-targets", type=str, default=",".join(DEFAULT_LORA_TARGETS))
    g.add_argument("--lr", type=float, default=None, help="AdamW peak LR (default 1e-4; 2e-3 in --tiny-debug).")
    g.add_argument("--weight-decay", type=float, default=0.0)
    g.add_argument("--warmup-ratio", type=float, default=0.10)
    g.add_argument("--max-grad-norm", type=float, default=1.0)
    g.add_argument("--seed", type=int, default=42, help="Training/LoRA/order RNG seed.")
    g.add_argument(
        "--data-seed",
        type=int,
        default=None,
        help="Train-PR sampling seed (defaults to --seed; set separately to freeze the train manifest across training seeds).",
    )
    g.add_argument("--head-chunk", type=int, default=256, help="Positions per eval lm_head chunk.")
    g.add_argument("--min-weight-change-frac", type=float, default=0.5)

    g = p.add_argument_group("CDWB / sparse selection")
    g.add_argument("--target-ratio", type=float, default=None, help="Target |U|/T rho (default 0.20; 0.30 in --tiny-debug).")
    g.add_argument("--depth-power", type=float, default=1.0)
    g.add_argument("--window-size", type=int, default=None, help="Local causal window for cdwb_1hop_u_ckpt (default 32; 4 tiny).")
    g.add_argument("--kv-storage", type=str, default="resident_fp8", choices=["exact", "resident_fp8", "stream_cpu"])
    g.add_argument("--packed-backend", type=str, default="auto", choices=["auto", "triton", "ref"])
    g.add_argument(
        "--cache-masks-after-epoch-0",
        action="store_true",
        help="Reuse epoch-0 active masks on subsequent epochs (measures staleness vs wall-clock tradeoff).",
    )

    g = p.add_argument_group("pre-eval & output")
    g.add_argument("--pre-eval-only", action="store_true", help="Run pre-eval once, save pre_eval.json, and exit 0.")
    g.add_argument("--pre-eval-json", type=str, default=None, help="Reuse verified pre_eval.json from --pre-eval-only.")
    g.add_argument(
        "--save-adapter",
        action="store_true",
        help="Save final trained LoRA adapter state_dict (`lora_adapter_<arm>.pt`) for downstream execution eval.",
    )
    g.add_argument("--output-dir", type=str, default="outputs/swebench_rft")
    g.add_argument("--log-every", type=int, default=10, help="Print progress every N optimizer steps (0 disables).")
    return p


def resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    tiny = bool(args.tiny_debug)

    def _default(name: str, real: Any, debug: Any) -> None:
        if getattr(args, name) is None:
            setattr(args, name, debug if tiny else real)

    _default("num_train", 240, 8)
    _default("num_eval", 100, 6)
    _default("max_seq_len", 12288, 320)
    _default("min_seq_len", 512, 32)
    _default("max_patch_frac", 0.15, 0.45)
    _default("grad_accum", 4, 2)
    _default("lora_rank", 32, 4)
    _default("lora_alpha", 64.0, 8.0)
    _default("lr", 1e-4, 2e-3)
    _default("target_ratio", 0.20, 0.45)
    _default("window_size", 32, 4)

    if args.arm is not None and args.arms is not None:
        raise ValueError("Pass at most one of --arm or --arms, not both.")
    if args.arm is not None:
        arm_list = [args.arm]
    elif args.arms is not None:
        arm_list = [a.strip() for a in str(args.arms).split(",") if a.strip()]
    else:
        arm_list = list(ARMS)
    unknown = [a for a in arm_list if a not in ALL_ARMS]
    if unknown or not arm_list:
        raise ValueError(f"Unknown arm(s) {unknown!r}; expected subset of {ALL_ARMS}")
    args.arm_list = list(dict.fromkeys(arm_list))

    if args.pre_eval_only and args.pre_eval_json:
        raise ValueError("--pre-eval-only and --pre-eval-json are mutually exclusive.")
    args.lora_target_list = [t.strip() for t in str(args.lora_targets).split(",") if t.strip()]
    if not args.lora_target_list:
        raise ValueError("--lora-targets must not be empty.")
    for name in ("num_train", "num_eval", "epochs", "grad_accum", "max_seq_len", "lora_rank", "head_chunk"):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive.")
    if not 0.0 < float(args.target_ratio) <= 1.0:
        raise ValueError("--target-ratio must be in (0, 1].")
    if not 0.0 < float(args.max_patch_frac) <= 1.0:
        raise ValueError("--max-patch-frac must be in (0, 1].")
    if float(args.lr) <= 0.0:
        raise ValueError("--lr must be positive.")
    if args.data_seed is None:
        args.data_seed = int(args.seed)
    return args


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return resolve_args(build_parser().parse_args(argv))


# ======================================================================================
# Unified Diff Edit-Line Parsing & SWE-bench RFT Example Builder
# ======================================================================================


def find_edit_line_char_spans(patch_text: str) -> list[tuple[int, int]]:
    """Return `(char_start, char_end)` spans (excluding trailing newlines) for added/removed code lines.

    An edit line is any unified-diff line starting with `+` or `-` while excluding file header
    lines (`+++` / `---`). Context lines (` `), hunk headers (`@@ ...`), `diff --git`, `index`,
    and `\\ No newline at end of file` are excluded.
    """
    spans: list[tuple[int, int]] = []
    pos = 0
    for raw_line in patch_text.splitlines(keepends=True):
        c_start = pos
        pos += len(raw_line)
        body = raw_line.rstrip("\r\n")
        if not body:
            continue
        is_add = body.startswith("+") and not body.startswith("+++")
        is_rem = body.startswith("-") and not body.startswith("---")
        if is_add or is_rem:
            spans.append((c_start, c_start + len(body)))
    return spans


def compute_edit_line_mask(
    patch_text: str,
    patch_offsets: Sequence[tuple[int, int]],
) -> list[bool]:
    """Map unified-diff edit-line character spans onto patch tokens (`len == len(patch_offsets)`)."""
    edit_spans = find_edit_line_char_spans(patch_text)
    if not edit_spans:
        return [False] * len(patch_offsets)

    mask: list[bool] = []
    span_idx = 0
    n_spans = len(edit_spans)
    for ts, te in patch_offsets:
        if te <= ts:
            mask.append(False)
            continue
        while span_idx < n_spans and edit_spans[span_idx][1] <= ts:
            span_idx += 1
        hit = False
        j = span_idx
        while j < n_spans and edit_spans[j][0] < te:
            if ts < edit_spans[j][1] and te > edit_spans[j][0]:
                hit = True
                break
            j += 1
        mask.append(hit)
    return mask


@dataclass
class SWEBenchRFTExample:
    instance_id: str
    repo: str
    full_ids: list[int]         # Length T + 1 (prompt_ids + patch_ids)
    pos_s: list[int]            # Loss support S in [0, T), predicting ONLY gold patch tokens
    edit_line_mask: list[bool]  # Aligned with pos_s: True iff target token is on a +/- edit line
    dropped_prompt_files: int

    @property
    def seq_len(self) -> int:
        return len(self.full_ids) - 1

    @property
    def n_patch_tokens(self) -> int:
        return len(self.pos_s)

    @property
    def n_edit_tokens(self) -> int:
        return sum(1 for x in self.edit_line_mask if x)

    @property
    def loss_fraction(self) -> float:
        return len(self.pos_s) / float(max(1, self.seq_len))


def prepare_swebench_rft_example(
    row: dict[str, Any],
    tokenizer: Any,
    *,
    max_seq_len: int = 12288,
    min_seq_len: int = 512,
    max_patch_frac: float = 0.15,
) -> tuple[Optional[SWEBenchRFTExample], str]:
    """Build one leak-free `SWEBenchRFTExample` from a SWE-bench BM25-13K row.

    Prompt truncation uses `_drop_trailing_prompt_files` (drops README* blocks first, then
    trailing code files in reverse prompt order, keeping >= 1 code block, zero patch peeking).
    """
    instance_id = str(row.get("instance_id", "")).strip()
    if not instance_id:
        return None, "missing_instance_id"
    repo = str(row.get("repo", "")).strip()
    if not repo:
        repo = instance_id.split("__")[0] if "__" in instance_id else "unknown"

    raw_prompt = str(row.get("text", ""))
    raw_patch = str(row.get("patch", ""))
    if not raw_prompt.strip() or not raw_patch.strip():
        return None, "empty_prompt_or_patch"

    prompt_text = raw_prompt if raw_prompt.endswith("\n") else (raw_prompt + "\n")
    patch_text = raw_patch if raw_patch.endswith("\n") else (raw_patch + "\n")

    patch_ids, patch_offsets = _tokenize_with_offsets(tokenizer, patch_text)
    if len(patch_ids) < 4:
        return None, "patch_too_short"

    edit_mask = compute_edit_line_mask(patch_text, patch_offsets)
    if not any(edit_mask):
        return None, "no_edit_line_tokens"

    max_prompt_tokens = int(max_seq_len) + 1 - len(patch_ids)
    if max_prompt_tokens < 16:
        return None, "patch_exceeds_max_seq_len"

    prompt_ids = [int(x) for x in tokenizer.encode(prompt_text, add_special_tokens=False)]
    dropped_files = 0
    if len(prompt_ids) > max_prompt_tokens:
        trimmed, dropped_files = _drop_trailing_prompt_files(prompt_text, tokenizer, max_prompt_tokens)
        if trimmed is None:
            return None, "exceeds_max_seq_len_after_tail_drop"
        prompt_text = trimmed
        prompt_ids = [int(x) for x in tokenizer.encode(prompt_text, add_special_tokens=False)]
        if len(prompt_ids) > max_prompt_tokens:
            return None, "exceeds_max_seq_len_after_tail_drop"

    if len(prompt_ids) < 2:
        return None, "prompt_too_short"

    full_ids = prompt_ids + patch_ids
    seq_len = len(full_ids) - 1
    if seq_len < int(min_seq_len):
        return None, "below_min_seq_len"
    if seq_len > int(max_seq_len):
        return None, "exceeds_max_seq_len"

    # Loss support S predicts EVERY gold patch token: `full_ids[p + 1]` for p in [len(prompt_ids)-1, seq_len).
    p_start = len(prompt_ids) - 1
    pos_s = list(range(p_start, seq_len))
    assert len(pos_s) == len(patch_ids) == len(edit_mask)

    patch_frac = len(pos_s) / float(max(1, seq_len))
    if patch_frac > float(max_patch_frac):
        return None, "patch_fraction_too_large"

    return (
        SWEBenchRFTExample(
            instance_id=instance_id,
            repo=repo,
            full_ids=full_ids,
            pos_s=pos_s,
            edit_line_mask=edit_mask,
            dropped_prompt_files=dropped_files,
        ),
        "ok",
    )


def assert_zero_contamination(
    train_examples: Sequence[SWEBenchRFTExample],
    eval_examples: Sequence[SWEBenchRFTExample],
) -> None:
    """Strictly assert zero instance_id overlap AND zero repo overlap between train and eval."""
    train_ids = {ex.instance_id for ex in train_examples}
    eval_ids = {ex.instance_id for ex in eval_examples}
    overlap_ids = train_ids & eval_ids
    if overlap_ids:
        raise ValueError(
            f"Data contamination: {len(overlap_ids)} overlapping instance_id(s) between train and eval "
            f"(examples: {sorted(overlap_ids)[:5]})"
        )
    train_repos = {ex.repo for ex in train_examples}
    eval_repos = {ex.repo for ex in eval_examples}
    overlap_repos = train_repos & eval_repos
    if overlap_repos:
        raise ValueError(
            f"Data contamination: {len(overlap_repos)} overlapping repo(s) between train and eval "
            f"(examples: {sorted(overlap_repos)[:5]})"
        )


def _make_synthetic_swebench_rows(
    split_tag: str,
    n_rows: int,
    seed: int,
    repos: Sequence[str],
) -> list[dict[str, Any]]:
    """Build realistic multi-file synthetic SWE-bench BM25-13K rows for CPU `--tiny-debug`."""
    rng = random.Random(f"swebench-rft-synth:{split_tag}:{int(seed)}")
    rows: list[dict[str, Any]] = []
    for i in range(int(n_rows)):
        repo = repos[i % len(repos)]
        fn_name = f"compute_{split_tag}_{i}"
        var_name = f"delta_{i % 5}"
        old_val = 10 + (i % 7)
        new_val = old_val + 1
        filler_lines = "\n".join(
            f"{ln} a = a + {rng.randint(1, 9)}"
            for ln in range(10, 16)
        )
        readme = (
            "[start of README.md]\n"
            f"1 {repo} docs\n"
            "[end of README.md]\n"
        )
        file_a = (
            f"[start of pkg/m{i % 3}.py]\n"
            f"1 def {fn_name}(x):\n"
            f"2  v = {old_val}\n"
            f"3  return x + v\n"
            f"[end of pkg/m{i % 3}.py]\n"
        )
        file_b = (
            f"[start of pkg/h{i % 4}.py]\n"
            f"1 def h{i}():\n"
            f"{filler_lines}\n"
            f"16 return a\n"
            f"[end of pkg/h{i % 4}.py]\n"
        )
        prompt = (
            f"Issue: Fix {fn_name} in {repo}.\n"
            f"{readme}{file_a}{file_b}"
            "Patch:\n"
        )
        patch = (
            f"--- a/pkg/m{i % 3}.py\n"
            f"+++ b/pkg/m{i % 3}.py\n"
            f"@@ -1,3 +1,3 @@\n"
            f" def {fn_name}(x):\n"
            f"- v = {old_val}\n"
            f"+ v = {new_val}\n"
            f"  return x + v\n"
        )
        rows.append({
            "instance_id": f"{repo.replace('/', '__')}-{split_tag}-{i}",
            "repo": repo,
            "text": prompt,
            "patch": patch,
        })
    return rows


def load_swebench_rft_datasets(
    args: argparse.Namespace,
    tokenizer: Any,
    *,
    load_dataset_fn: Optional[Callable[..., Any]] = None,
) -> tuple[list[SWEBenchRFTExample], list[SWEBenchRFTExample], dict[str, Any]]:
    """Load, filter, format, and contamination-check train & eval SWE-bench RFT examples."""
    if args.tiny_debug and load_dataset_fn is None:
        train_raw = _make_synthetic_swebench_rows(
            "train", max(args.num_train * 2, 16), seed=args.seed, repos=("org/train-repo-a", "org/train-repo-b")
        )
        eval_raw = _make_synthetic_swebench_rows(
            "eval", max(args.num_eval * 2, 12), seed=args.eval_seed, repos=("org/eval-repo-x", "org/eval-repo-y")
        )
    else:
        loader = load_dataset_fn
        if loader is None:
            from datasets import load_dataset as hf_load_dataset  # type: ignore[import-untyped]

            loader = hf_load_dataset
        train_raw = loader(args.train_dataset, split=args.train_split)
        eval_raw = loader(args.eval_dataset, split=args.eval_split)

    def _collect(rows: Any, limit: int, shuffle_seed: int) -> tuple[list[SWEBenchRFTExample], dict[str, int]]:
        n_rows = len(rows)
        indices = list(range(n_rows))
        random.Random(int(shuffle_seed)).shuffle(indices)
        kept: list[SWEBenchRFTExample] = []
        skip_counts: dict[str, int] = {}
        seen_ids: set[str] = set()
        for idx in indices:
            row = rows[idx]
            if not isinstance(row, dict):
                row = dict(row)
            ex, reason = prepare_swebench_rft_example(
                row,
                tokenizer,
                max_seq_len=int(args.max_seq_len),
                min_seq_len=int(args.min_seq_len),
                max_patch_frac=float(args.max_patch_frac),
            )
            if ex is None:
                skip_counts[reason] = skip_counts.get(reason, 0) + 1
                continue
            if ex.instance_id in seen_ids:
                skip_counts["duplicate_instance_id"] = skip_counts.get("duplicate_instance_id", 0) + 1
                continue
            seen_ids.add(ex.instance_id)
            kept.append(ex)
            if len(kept) >= int(limit):
                break
        return kept, skip_counts

    data_seed = int(getattr(args, "data_seed", None) if getattr(args, "data_seed", None) is not None else args.seed)
    train_examples, train_skips = _collect(train_raw, int(args.num_train), shuffle_seed=data_seed)
    eval_examples, eval_skips = _collect(eval_raw, int(args.num_eval), shuffle_seed=int(args.eval_seed))

    if not train_examples:
        raise RuntimeError(f"No valid training examples prepared (skips: {train_skips})")
    if not eval_examples:
        raise RuntimeError(f"No valid evaluation examples prepared (skips: {eval_skips})")

    assert_zero_contamination(train_examples, eval_examples)

    def _manifest_sha256(examples: Sequence[SWEBenchRFTExample]) -> str:
        h = hashlib.sha256()
        for ex in examples:
            h.update(f"{ex.instance_id}|{ex.repo}|{ex.seq_len}|{ex.n_patch_tokens}|{ex.n_edit_tokens}|".encode("utf-8"))
            h.update(np.asarray(ex.full_ids, dtype=np.int64).tobytes())
        return h.hexdigest()

    info = {
        "n_train_loaded": len(train_examples),
        "n_eval_loaded": len(eval_examples),
        "n_train_repos": len({ex.repo for ex in train_examples}),
        "n_eval_repos": len({ex.repo for ex in eval_examples}),
        "train_skips": train_skips,
        "eval_skips": eval_skips,
        "repo_disjoint_verified": True,
        "id_disjoint_verified": True,
        "data_seed": data_seed,
        "train_manifest_sha256": _manifest_sha256(train_examples),
        "eval_manifest_sha256": _manifest_sha256(eval_examples),
    }
    return train_examples, eval_examples, info


# ======================================================================================
# Model, LoRA, Signatures & Diagnostics
# ======================================================================================


def _resolve_device_and_dtype(args: argparse.Namespace) -> tuple[torch.device, str]:
    if args.device is not None:
        device = torch.device(args.device)
    elif args.tiny_debug or not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda")

    if args.dtype == "auto":
        dtype_str = "bf16" if device.type == "cuda" else "fp32"
    else:
        dtype_str = str(args.dtype)
    return device, dtype_str


def _build_tiny_model(arch: str, vocab_size: int, seed: int, device: torch.device) -> nn.Module:
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(int(seed))
    cfg_kwargs = dict(
        vocab_size=int(vocab_size),
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        attention_dropout=0.0,
    )
    if arch == "qwen3":
        model: nn.Module = Qwen3ForCausalLM(Qwen3Config(**cfg_kwargs))
    else:
        model = Qwen2ForCausalLM(Qwen2Config(**cfg_kwargs))
    model.config.use_cache = False
    return model.to(device=device, dtype=torch.float32)


def _get_body_and_head(model: nn.Module) -> tuple[nn.Module, nn.Module]:
    body = getattr(model, "model", None)
    if body is None:
        body = getattr(model, "base_model", None)
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else getattr(model, "lm_head", None)
    if body is None or head is None or not hasattr(head, "weight"):
        raise NotImplementedError(f"{type(model).__name__}: expected CausalLM with backbone `model` and linear `lm_head`.")
    return body, head


def _assert_no_active_dropout(model: nn.Module) -> None:
    bad = [
        f"{name} (p={mod.p})"
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Dropout) and float(mod.p) > 0.0
    ]
    if bad:
        raise RuntimeError(f"Active dropout modules found (would break eval/train parity): {bad[:5]}")


def trainable_named_parameters(model: nn.Module) -> list[tuple[str, torch.Tensor]]:
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def assert_trainable_float32(model: nn.Module) -> bool:
    named = trainable_named_parameters(model)
    if not named:
        raise RuntimeError("Model has zero trainable parameters.")
    bad = [(n, str(p.dtype)) for n, p in named if p.dtype != torch.float32]
    if bad:
        raise RuntimeError(f"Non-float32 trainable parameters detected: {bad[:5]}")
    return True


def compute_trainable_signature_sha256(model: nn.Module) -> str:
    """Exact 64-char SHA-256 hex digest over all trainable parameter names, shapes, dtypes, and bytes."""
    h = hashlib.sha256()
    for name, p in trainable_named_parameters(model):
        t_cpu = p.detach().to("cpu").contiguous()
        h.update(str(name).encode("utf-8"))
        h.update(b"\0")
        h.update(str(tuple(t_cpu.shape)).encode("utf-8"))
        h.update(str(t_cpu.dtype).encode("utf-8"))
        h.update(t_cpu.numpy().tobytes())
    return h.hexdigest()


def _autocast_ctx(device: torch.device, dtype_str: str):
    if dtype_str == "bf16":
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return nullcontext()


def _sync_time(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _triton_available() -> bool:
    try:
        import triton  # noqa: F401

        return True
    except Exception:
        return False


# ======================================================================================
# Sparse Active-Set Selectors (Streaming Zero-Cache Harvest, TokenDrop, Random-U)
# ======================================================================================


@torch.no_grad()
def harvest_sft_hop1_mass(
    model: nn.Module,
    input_ids: torch.Tensor,
    pos_s: torch.Tensor,
    *,
    backend: str = "auto",
) -> torch.Tensor:
    """Streaming zero-cache 1-hop attention harvest (`0 B` QK cache, 1 backbone pass, no unused lm_head).

    Mathematically and bit-for-bit identical to
    `harvest_during_scoring_pass(model, input_ids, decision_indices=pos_s, num_hops=1).per_layer_hop1_mass`,
    while skipping the unused `[T-1, V]` vocabulary projection since `S` is already known before layer 0.
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"harvest_sft_hop1_mass expects input_ids [1, T], got {tuple(input_ids.shape)}")
    seq_len = int(input_ids.shape[1])
    device = input_ids.device
    body, _ = _get_body_and_head(model)
    layers = get_decoder_layers(model)
    num_layers = len(layers)

    s_clean_cpu = torch.unique(
        pos_s.detach().to(device="cpu", dtype=torch.long)[
            (pos_s.detach().to("cpu") >= 0) & (pos_s.detach().to("cpu") < seq_len)
        ],
        sorted=True,
    )
    s_max_pos = int(s_clean_cpu[-1].item()) if s_clean_cpu.numel() > 0 else None
    s_provided = s_clean_cpu.to(device=device, dtype=torch.long)

    layer_weights = _reverse_depth_weights(num_layers, 1.0, device)
    layer_weights_list = [float(x) for x in layer_weights.detach().cpu().tolist()]
    per_layer_unweighted = torch.zeros((num_layers, seq_len), dtype=torch.float32, device=device)
    per_layer_weighted = torch.zeros((num_layers, seq_len), dtype=torch.float32, device=device)
    cached_qk: list[Any] = [None] * num_layers
    qk_cache_bytes_box = [0]

    if _CDWB_SCORING_HARVEST_ATTN_NAME not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS[_CDWB_SCORING_HARVEST_ATTN_NAME] = _cdwb_scoring_harvest_attn_forward

    saved_cfgs: list[tuple[Any, Any]] = []
    pushed_ids: list[int] = []
    scoring_stacks = _get_scoring_ctx_stacks()
    shared_mask_cache: dict[tuple[int, int, int, int], tuple[weakref.ref[torch.Tensor], bool]] = {}

    try:
        orig_body_cfg = getattr(body, "config", None)
        if orig_body_cfg is not None:
            body_clone = copy.copy(orig_body_cfg)
            if getattr(orig_body_cfg, "_attn_implementation", None) not in ("sdpa", "flash_attention_2"):
                body_clone._attn_implementation = "sdpa"
            saved_cfgs.append((body, orig_body_cfg))
            body.config = body_clone

        for l_idx, layer in enumerate(layers):
            attn = layer.self_attn
            orig_attn_cfg = getattr(attn, "config", None)
            if orig_attn_cfg is not None:
                attn_clone = copy.copy(orig_attn_cfg)
                attn_clone._attn_implementation = _CDWB_SCORING_HARVEST_ATTN_NAME
                saved_cfgs.append((attn, orig_attn_cfg))
                attn.config = attn_clone

            l_state: dict[str, Any] = {
                "layer_idx": l_idx,
                "streaming": True,
                "s_provided": s_provided,
                "s_max_pos": s_max_pos,
                "q_offset": 0,
                "target_cache_dev": device,
                "backend": backend,
                "layer_weights": layer_weights,
                "layer_weights_list": layer_weights_list,
                "per_layer_unweighted": per_layer_unweighted,
                "per_layer_weighted": per_layer_weighted,
                "cached_qk": cached_qk,
                "qk_cache_bytes": qk_cache_bytes_box,
                "mask_cache": shared_mask_cache,
            }
            aid = id(attn)
            scoring_stacks.setdefault(aid, []).append(l_state)
            pushed_ids.append(aid)

        body(input_ids=input_ids, use_cache=False)
    finally:
        for aid in reversed(pushed_ids):
            st = scoring_stacks.get(aid)
            if st:
                st.pop()
                if not st:
                    scoring_stacks.pop(aid, None)
        for owner, orig_cfg in reversed(saved_cfgs):
            owner.config = orig_cfg

    assert qk_cache_bytes_box[0] == 0
    return per_layer_unweighted


@torch.no_grad()
def harvest_resnorm_scores(
    model: nn.Module,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    """Compute per-layer residual-update L2 norm `||h_{l+1} - h_l||_2` of shape `[L, T]`."""
    seq_len = int(input_ids.shape[1])
    device = input_ids.device
    body, _ = _get_body_and_head(model)
    layers = get_decoder_layers(model)
    num_layers = len(layers)

    resnorms = torch.zeros((num_layers, seq_len), dtype=torch.float32, device=device)
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(layer_idx: int):
        def _fwd_hook(_mod: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            h_in = inputs[0]
            h_out = output[0] if isinstance(output, tuple) else output
            resnorms[layer_idx] = (h_out.detach().float() - h_in.detach().float()).norm(dim=-1).squeeze(0)

        return _fwd_hook

    try:
        for idx, layer in enumerate(layers):
            handles.append(layer.register_forward_hook(_make_hook(idx)))
        body(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return resnorms


@torch.no_grad()
def select_tokendrop_global_mask(
    model: nn.Module,
    input_ids: torch.Tensor,
    pos_s: torch.Tensor,
    *,
    target_ratio: float,
    causal_only: bool = True,
) -> torch.Tensor:
    """Global layer-normalized residual-update L2 norm `||h_{l+1} - h_l||_2` top-k union `S`."""
    seq_len = int(input_ids.shape[1])
    device = input_ids.device

    s_clean = torch.unique(
        pos_s.to(device=device, dtype=torch.long)[(pos_s >= 0) & (pos_s < seq_len)],
        sorted=True,
    )
    target_budget = max(int(s_clean.numel()), min(seq_len, int(round(float(target_ratio) * seq_len))))
    resnorms = harvest_resnorm_scores(model, input_ids)

    layer_means = resnorms.mean(dim=1, keepdim=True).clamp(min=1e-8)
    agg_score = (resnorms / layer_means).mean(dim=0)

    eligible = torch.ones(seq_len, dtype=torch.bool, device=device)
    eligible[s_clean] = False
    if causal_only and s_clean.numel() > 0:
        max_s = int(s_clean.max().item())
        if max_s + 1 < seq_len:
            eligible[max_s + 1 :] = False

    rem_budget = max(0, target_budget - int(s_clean.numel()))
    num_elig = int(eligible.sum().item())
    mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
    mask[s_clean] = True
    if rem_budget > 0 and num_elig > 0:
        k_pick = min(rem_budget, num_elig)
        masked = torch.where(eligible, agg_score, torch.full_like(agg_score, -1.0))
        picked = torch.topk(masked, k=k_pick, largest=True, sorted=False).indices
        mask[picked] = True
    return mask


def select_random_causal_mask(
    seq_len: int,
    pos_s: torch.Tensor,
    *,
    target_ratio: float,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Deterministic seeded random causal active mask `U >= S` with `|U| = round(target_ratio * T)`."""
    s_cpu = torch.unique(
        pos_s.detach().to(device="cpu", dtype=torch.long)[
            (pos_s.detach().to("cpu") >= 0) & (pos_s.detach().to("cpu") < seq_len)
        ],
        sorted=True,
    )
    target_budget = max(int(s_cpu.numel()), min(seq_len, int(round(float(target_ratio) * seq_len))))
    mask = torch.zeros(seq_len, dtype=torch.bool)
    mask[s_cpu] = True

    eligible = torch.ones(seq_len, dtype=torch.bool)
    eligible[s_cpu] = False
    if s_cpu.numel() > 0:
        max_s = int(s_cpu[-1].item())
        if max_s + 1 < seq_len:
            eligible[max_s + 1 :] = False

    cand = eligible.nonzero(as_tuple=False).squeeze(-1)
    rem_budget = max(0, target_budget - int(s_cpu.numel()))
    if rem_budget > 0 and cand.numel() > 0:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) & 0x7FFFFFFF)
        perm = torch.randperm(int(cand.numel()), generator=gen)[: min(rem_budget, int(cand.numel()))]
        mask[cand[perm]] = True
    return mask.to(device=device)


def select_local_window_mask(
    seq_len: int,
    pos_s: torch.Tensor,
    *,
    target_ratio: float,
    device: torch.device,
) -> torch.Tensor:
    """Deterministic causal recency/local-window active mask `U >= S` with `|U| = round(target_ratio * T)`.

    Keeps all supervised positions `S` plus the most recent causal non-`S` context positions
    (`t <= max(S)`) immediately preceding the supervised region.
    """
    s_raw = pos_s.detach().to(device="cpu", dtype=torch.long)
    s_cpu = torch.unique(s_raw[(s_raw >= 0) & (s_raw < seq_len)], sorted=True)
    target_budget = max(int(s_cpu.numel()), min(seq_len, int(round(float(target_ratio) * seq_len))))
    mask = torch.zeros(seq_len, dtype=torch.bool)
    mask[s_cpu] = True

    eligible = torch.ones(seq_len, dtype=torch.bool)
    eligible[s_cpu] = False
    if s_cpu.numel() > 0:
        max_s = int(s_cpu[-1].item())
        if max_s + 1 < seq_len:
            eligible[max_s + 1 :] = False

    cand = eligible.nonzero(as_tuple=False).reshape(-1)
    rem_budget = max(0, target_budget - int(s_cpu.numel()))
    if rem_budget > 0 and cand.numel() > 0:
        k_pick = min(rem_budget, int(cand.numel()))
        mask[cand[-k_pick:]] = True
    return mask.to(device=device)


def select_head_tail_window_mask(
    seq_len: int,
    pos_s: torch.Tensor,
    *,
    target_ratio: float,
    device: torch.device,
) -> torch.Tensor:
    """Deterministic head+tail causal window active mask `U >= S` with `|U| = round(target_ratio * T)`.

    Keeps all supervised positions `S` plus an even split of the earliest causal context positions
    (prompt head / issue description) and most recent causal context positions (recency tail).
    """
    s_raw = pos_s.detach().to(device="cpu", dtype=torch.long)
    s_cpu = torch.unique(s_raw[(s_raw >= 0) & (s_raw < seq_len)], sorted=True)
    target_budget = max(int(s_cpu.numel()), min(seq_len, int(round(float(target_ratio) * seq_len))))
    mask = torch.zeros(seq_len, dtype=torch.bool)
    mask[s_cpu] = True

    eligible = torch.ones(seq_len, dtype=torch.bool)
    eligible[s_cpu] = False
    if s_cpu.numel() > 0:
        max_s = int(s_cpu[-1].item())
        if max_s + 1 < seq_len:
            eligible[max_s + 1 :] = False

    cand = eligible.nonzero(as_tuple=False).reshape(-1)
    rem_budget = max(0, target_budget - int(s_cpu.numel()))
    n_cand = int(cand.numel())
    if rem_budget > 0 and n_cand > 0:
        if rem_budget >= n_cand:
            mask[cand] = True
        else:
            k_head = rem_budget // 2
            k_tail = rem_budget - k_head
            if k_head > 0:
                mask[cand[:k_head]] = True
            if k_tail > 0:
                mask[cand[-k_tail:]] = True
    return mask.to(device=device)


# ======================================================================================
# Held-Out Evaluation (Patch NLL / Acc & Edit-Line NLL / Acc)
# ======================================================================================


@torch.no_grad()
def evaluate_swebench(
    model: nn.Module,
    examples: Sequence[SWEBenchRFTExample],
    *,
    device: torch.device,
    dtype_str: str,
    head_chunk: int = 256,
) -> dict[str, Any]:
    """Compute exact held-out Patch & Edit-Line NLL and Top-1 accuracy without `[1, T, V]` logits."""
    was_training = model.training
    model.eval()
    body, head = _get_body_and_head(model)
    head_w = head.weight
    head_b = getattr(head, "bias", None)
    chunk = max(1, int(head_chunk))

    records: list[dict[str, Any]] = []
    try:
        for ex in examples:
            full = torch.tensor(ex.full_ids, dtype=torch.long, device=device)
            ids_in = full[:-1].unsqueeze(0)  # [1, T]
            pos_s = torch.tensor(ex.pos_s, dtype=torch.long, device=device)
            targets_s = full[1:].index_select(0, pos_s)  # [|S|]
            edit_mask = torch.tensor(ex.edit_line_mask, dtype=torch.bool, device=device)

            with _autocast_ctx(device, dtype_str):
                hidden = body(input_ids=ids_in, use_cache=False).last_hidden_state[0]  # [T, D]
            h_s = hidden.index_select(0, pos_s)  # [|S|, D]
            del hidden

            n_s = int(pos_s.numel())
            nll = torch.empty(n_s, dtype=torch.float32, device=device)
            correct = torch.empty(n_s, dtype=torch.bool, device=device)

            w_cast = head_w.to(dtype=h_s.dtype)
            b_cast = head_b.to(dtype=h_s.dtype) if head_b is not None else None
            for start in range(0, n_s, chunk):
                end = min(n_s, start + chunk)
                logits_c = F.linear(h_s[start:end], w_cast, b_cast).float()
                t_c = targets_s[start:end]
                nll[start:end] = F.cross_entropy(logits_c, t_c, reduction="none")
                correct[start:end] = logits_c.argmax(dim=-1) == t_c

            patch_nll = float(nll.mean().item())
            patch_acc = float(correct.float().mean().item())
            n_edit = int(edit_mask.sum().item())
            if n_edit > 0:
                edit_nll = float(nll[edit_mask].mean().item())
                edit_acc = float(correct[edit_mask].float().mean().item())
            else:
                edit_nll = patch_nll
                edit_acc = patch_acc

            records.append({
                "instance_id": ex.instance_id,
                "repo": ex.repo,
                "seq_len": int(ex.seq_len),
                "n_patch_tokens": int(n_s),
                "n_edit_tokens": int(n_edit),
                "patch_nll": patch_nll,
                "edit_line_nll": edit_nll,
                "patch_tok_acc": patch_acc,
                "edit_line_tok_acc": edit_acc,
            })
    finally:
        if was_training:
            model.train()

    mean_patch_nll = float(np.mean([r["patch_nll"] for r in records])) if records else 0.0
    mean_edit_nll = float(np.mean([r["edit_line_nll"] for r in records])) if records else 0.0
    mean_patch_acc = float(np.mean([r["patch_tok_acc"] for r in records])) if records else 0.0
    mean_edit_acc = float(np.mean([r["edit_line_tok_acc"] for r in records])) if records else 0.0
    return {
        "mean_patch_nll": mean_patch_nll,
        "patch_ppl": float(math.exp(min(mean_patch_nll, 80.0))),
        "mean_edit_line_nll": mean_edit_nll,
        "mean_patch_tok_acc": mean_patch_acc,
        "mean_edit_line_tok_acc": mean_edit_acc,
        "records": records,
    }


# ======================================================================================
# JSON Utilities & Shared Pre-Eval Provenance
# ======================================================================================


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, torch.Tensor):
        return _json_safe(obj.detach().cpu().tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_json_safe(payload), f, indent=2, allow_nan=False)
    os.replace(tmp, path)
    return path


def load_and_verify_pre_eval(
    path: Path,
    *,
    eval_examples: Sequence[SWEBenchRFTExample],
    initial_signature: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Load `pre_eval.json` and assert exact `initial_signature`, `eval_instance_ids`, and config match."""
    if not path.is_file():
        raise FileNotFoundError(f"--pre-eval-json not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"--pre-eval-json must contain a JSON object: {path}")
    for req in ("eval_instance_ids", "initial_signature", "pre_eval"):
        if req not in data:
            raise ValueError(f"--pre-eval-json missing required field {req!r}: {path}")
    expected_ids = [ex.instance_id for ex in eval_examples]
    loaded_ids = list(data["eval_instance_ids"])
    if loaded_ids != expected_ids:
        raise ValueError(
            f"--pre-eval-json eval_instance_ids mismatch: loaded {len(loaded_ids)} items "
            f"(first 3: {loaded_ids[:3]}) vs current {len(expected_ids)} items (first 3: {expected_ids[:3]})"
        )
    if str(data["initial_signature"]) != str(initial_signature):
        raise ValueError(
            f"--pre-eval-json initial_signature mismatch: loaded {data['initial_signature']!r} "
            f"vs current {initial_signature!r}"
        )
    loaded_cfg = data.get("config", {})
    if isinstance(loaded_cfg, dict):
        for key in ("model", "eval_dataset", "num_eval", "max_seq_len", "lora_rank", "lora_alpha", "seed", "dtype"):
            if key in loaded_cfg and key in config and loaded_cfg[key] != config[key]:
                raise ValueError(
                    f"--pre-eval-json config mismatch for {key!r}: loaded {loaded_cfg[key]!r} vs current {config[key]!r}"
                )
    return data


# ======================================================================================
# Training Loop (One Arm)
# ======================================================================================


def _cosine_warmup_lr_lambda(total_steps: int, warmup_steps: int) -> Callable[[int], float]:
    def _lr_mult(step: int) -> float:
        if total_steps <= 1:
            return 1.0
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return _lr_mult


def _compute_moved_frac(
    pre_vals: Sequence[torch.Tensor],
    params: Sequence[torch.Tensor],
    grad_nz: Sequence[torch.Tensor],
    fwd_dtype: torch.dtype,
) -> float:
    n_grad = 0
    n_moved = 0
    for a, p, g in zip(pre_vals, params, grad_nz):
        b = p.detach()
        n_g = int(g.sum().item())
        n_grad += n_g
        if n_g > 0:
            moved = (a.to(fwd_dtype) != b.to(fwd_dtype)) & g
            n_moved += int(moved.sum().item())
    return (float(n_moved) / float(n_grad)) if n_grad > 0 else 0.0


def train_one_arm(
    *,
    arm: str,
    model: nn.Module,
    train_examples: Sequence[SWEBenchRFTExample],
    eval_examples: Sequence[SWEBenchRFTExample],
    pre_eval: dict[str, Any],
    initial_signature: str,
    config: dict[str, Any],
    environment: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    dtype_str: str,
    out_dir: Path,
) -> dict[str, Any]:
    """Reset LoRA weights to exact initial state, train one arm, evaluate post-training, and save JSON."""
    reset_lora(model, seed=int(args.seed))
    cur_sig = compute_trainable_signature_sha256(model)
    if cur_sig != initial_signature:
        raise RuntimeError(
            f"[{arm}] initial_signature after reset_lora ({cur_sig}) != expected ({initial_signature})"
        )
    trainable_f32 = assert_trainable_float32(model)
    trainable_params = [p for _, p in trainable_named_parameters(model)]
    body, head = _get_body_and_head(model)
    num_layers = len(get_decoder_layers(model))

    # Configure HF activation checkpointing for dense full/partial checkpointing arms
    # (disabled for `dense_nockpt` and sparse U-checkpointing arms).
    layers = get_decoder_layers(model)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    n_ckpt_layers = 0
    if arm == DENSE_ARM:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        n_ckpt_layers = num_layers
    elif arm in PARTIAL_CKPT_FRAC:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # Checkpoint the earliest k layers (0..k-1) so upper uncheckpointed layers (k..L-1)
        # are already freed during backward before recomputation begins (lowest peak VRAM
        # for a given layer-recompute fraction).
        n_ckpt_layers = max(1, min(num_layers, int(round(PARTIAL_CKPT_FRAC[arm] * num_layers))))
        for idx, layer in enumerate(layers):
            layer.gradient_checkpointing = bool(idx < n_ckpt_layers)
        actual_ckpt = sum(1 for layer in layers if bool(getattr(layer, "gradient_checkpointing", False)))
        if actual_ckpt != n_ckpt_layers:
            raise RuntimeError(
                f"[{arm}] expected {n_ckpt_layers} checkpointed layers, got {actual_ckpt}"
            )

    arm_epochs = 3 if arm == "random_u_3ep_u_ckpt" else int(args.epochs)
    optimizer = torch.optim.AdamW(
        trainable_params, lr=float(args.lr), weight_decay=float(args.weight_decay)
    )
    total_examples = len(train_examples) * arm_epochs
    total_opt_steps = arm_epochs * math.ceil(len(train_examples) / float(args.grad_accum))
    warmup_steps = max(1, int(round(float(args.warmup_ratio) * total_opt_steps))) if total_opt_steps > 1 else 0
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=_cosine_warmup_lr_lambda(total_opt_steps, warmup_steps)
    )
    fwd_dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float32

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    step_history: list[dict[str, Any]] = []
    active_ratios: list[float] = []
    seq_lens: list[int] = []
    loss_fracs: list[float] = []

    select_sec_total = 0.0
    select_backbone_sec_total = 0.0
    select_alloc_sec_total = 0.0
    fwd_bwd_opt_sec_total = 0.0
    cached_masks: dict[int, tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = {}
    cache_after_ep0 = bool(getattr(args, "cache_masks_after_epoch_0", False)) or (arm == "cdwb_nested_cached_u_ckpt")
    is_dense = arm in DENSE_ARMS
    max_inactive_grad: Optional[float] = None
    first_step_moved_frac: Optional[float] = None
    n_examples_seen = 0
    opt_step = 0

    train_wall_start = _sync_time(device)
    optimizer.zero_grad(set_to_none=True)

    oom_info: Optional[dict[str, Any]] = None
    for epoch in range(arm_epochs):
        if oom_info is not None:
            break
        order = list(range(len(train_examples)))
        random.Random(f"swebench-rft-order:{int(args.seed)}:{epoch}").shuffle(order)

        for batch_start in range(0, len(order), int(args.grad_accum)):
            if oom_info is not None:
                break
            batch_indices = order[batch_start : batch_start + int(args.grad_accum)]
            micro_k = len(batch_indices)
            step_losses: list[float] = []

            for micro_i, ex_idx in enumerate(batch_indices):
                ex = train_examples[ex_idx]
                full = torch.tensor(ex.full_ids, dtype=torch.long, device=device)
                ids_in = full[:-1].unsqueeze(0)   # [1, T]
                targets = full[1:].unsqueeze(0)   # [1, T]
                pos_s = torch.tensor(ex.pos_s, dtype=torch.long, device=device)
                seq_len = int(ex.seq_len)
                seq_lens.append(seq_len)
                loss_fracs.append(float(ex.loss_fraction))

                # ---- 1. Active-set selection (timed separately, with backbone vs alloc split) -
                cone_masks: Optional[torch.Tensor] = None
                shared_mask: Optional[torch.Tensor] = None

                if is_dense:
                    active_ratios.append(1.0)
                elif cache_after_ep0 and epoch > 0 and ex_idx in cached_masks:
                    t_sel0 = _sync_time(device)
                    c_cpu, s_cpu = cached_masks[ex_idx]
                    if c_cpu is not None:
                        cone_masks = c_cpu.to(device=device, dtype=torch.bool)
                        active_ratios.append(float(cone_masks.float().mean().item()))
                    else:
                        assert s_cpu is not None
                        shared_mask = s_cpu.to(device=device, dtype=torch.bool)
                        active_ratios.append(float(shared_mask.float().mean().item()))
                    dt_alloc = _sync_time(device) - t_sel0
                    select_alloc_sec_total += dt_alloc
                    select_sec_total += dt_alloc
                else:
                    t_sel0 = _sync_time(device)
                    model.eval()
                    if arm in ("cdwb_nested_u_ckpt", "cdwb_nested_cached_u_ckpt"):
                        with _autocast_ctx(device, dtype_str):
                            pl_mass = harvest_sft_hop1_mass(
                                model, ids_in, pos_s, backend=str(args.packed_backend)
                            )
                        t_bb = _sync_time(device)
                        select_backbone_sec_total += t_bb - t_sel0
                        pl_prob = pl_mass / pl_mass.sum(dim=1, keepdim=True).clamp(min=1e-12)
                        lw = _reverse_depth_weights(num_layers, float(args.depth_power), device)
                        cone_masks = build_nested_causal_cone(
                            pl_prob, pos_s, target_ratio=float(args.target_ratio), layer_weights=lw
                        )
                        select_alloc_sec_total += _sync_time(device) - t_bb
                        active_ratios.append(float(cone_masks.float().mean().item()))
                    elif arm == "resnorm_nested_u_ckpt":
                        with _autocast_ctx(device, dtype_str):
                            resnorms = harvest_resnorm_scores(model, ids_in)
                        t_bb = _sync_time(device)
                        select_backbone_sec_total += t_bb - t_sel0
                        pl_prob = resnorms / resnorms.sum(dim=1, keepdim=True).clamp(min=1e-12)
                        lw = _reverse_depth_weights(num_layers, float(args.depth_power), device)
                        cone_masks = build_nested_causal_cone(
                            pl_prob, pos_s, target_ratio=float(args.target_ratio), layer_weights=lw
                        )
                        select_alloc_sec_total += _sync_time(device) - t_bb
                        active_ratios.append(float(cone_masks.float().mean().item()))
                    elif arm == "cdwb_1hop_u_ckpt":
                        with _autocast_ctx(device, dtype_str):
                            pl_mass = harvest_sft_hop1_mass(
                                model, ids_in, pos_s, backend=str(args.packed_backend)
                            )
                        t_bb = _sync_time(device)
                        select_backbone_sec_total += t_bb - t_sel0
                        lw = _reverse_depth_weights(num_layers, float(args.depth_power), device).view(num_layers, 1)
                        pl_weighted = pl_mass * lw
                        total_w = pl_weighted.sum(dim=0)

                        def _mass_fn(_q: torch.Tensor, _qw: Optional[torch.Tensor], _pl_qw: Optional[torch.Tensor]):
                            return total_w, pl_weighted

                        sel_res = select_active_set(
                            seq_len=seq_len,
                            decision_indices=pos_s,
                            attn_weights=None,
                            window_size=int(args.window_size),
                            target_ratio=float(args.target_ratio),
                            num_hops=1,
                            depth_power=float(args.depth_power),
                            mode="cdwb",
                            mass_query_fn=_mass_fn,
                        )
                        shared_mask = sel_res.active_mask.to(device=device, dtype=torch.bool)
                        select_alloc_sec_total += _sync_time(device) - t_bb
                        active_ratios.append(float(shared_mask.float().mean().item()))
                    elif arm == "tokendrop_global_u_ckpt":
                        with _autocast_ctx(device, dtype_str):
                            shared_mask = select_tokendrop_global_mask(
                                model, ids_in, pos_s, target_ratio=float(args.target_ratio), causal_only=True
                            )
                        select_backbone_sec_total += _sync_time(device) - t_sel0
                        active_ratios.append(float(shared_mask.float().mean().item()))
                    elif arm in ("random_u_u_ckpt", "random_u_3ep_u_ckpt"):
                        shared_mask = select_random_causal_mask(
                            seq_len,
                            pos_s,
                            target_ratio=float(args.target_ratio),
                            seed=int(args.seed) * 1_000_003 + epoch * 100_003 + ex_idx,
                            device=device,
                        )
                        select_alloc_sec_total += _sync_time(device) - t_sel0
                        active_ratios.append(float(shared_mask.float().mean().item()))
                    elif arm == "prefix_stopgrad_u_ckpt":
                        # Direct-path-only baseline: U = S strictly (all unsupervised prefix tokens
                        # detached from backward; zero backbone selection pass).
                        shared_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
                        shared_mask[pos_s] = True
                        select_alloc_sec_total += _sync_time(device) - t_sel0
                        active_ratios.append(float(shared_mask.float().mean().item()))
                    elif arm == "local_window_u_ckpt":
                        # Contiguous recency/local-window baseline: S union the most recent causal
                        # context positions up to target_ratio (zero backbone selection pass).
                        shared_mask = select_local_window_mask(
                            seq_len,
                            pos_s,
                            target_ratio=float(args.target_ratio),
                            device=device,
                        )
                        select_alloc_sec_total += _sync_time(device) - t_sel0
                        active_ratios.append(float(shared_mask.float().mean().item()))
                    elif arm == "head_tail_window_u_ckpt":
                        # Head+tail window baseline: S union 50% prompt head (issue description) +
                        # 50% trailing recency context up to target_ratio (zero selection pass).
                        shared_mask = select_head_tail_window_mask(
                            seq_len,
                            pos_s,
                            target_ratio=float(args.target_ratio),
                            device=device,
                        )
                        select_alloc_sec_total += _sync_time(device) - t_sel0
                        active_ratios.append(float(shared_mask.float().mean().item()))
                    else:
                        raise ValueError(f"Unsupported arm: {arm!r}")
                    if cache_after_ep0 and epoch == 0:
                        cached_masks[ex_idx] = (
                            cone_masks.detach().cpu() if cone_masks is not None else None,
                            shared_mask.detach().cpu() if shared_mask is not None else None,
                        )
                    select_sec_total += _sync_time(device) - t_sel0

                # ---- 2. Forward + Backward (timed separately) --------------------------------
                t_fb0 = _sync_time(device)
                check_iso = (not is_dense) and (opt_step == 0) and (micro_i == 0)

                if is_dense:
                    model.train()
                    try:
                        with _autocast_ctx(device, dtype_str):
                            hidden = body(input_ids=ids_in, use_cache=False).last_hidden_state
                            loss = cdwb_selective_ce_loss(
                                hidden, head.weight, targets, pos_s, lm_head_bias=getattr(head, "bias", None)
                            )
                        if loss.dtype != torch.float32:
                            raise RuntimeError(f"Expected float32 loss, got {loss.dtype}")
                        (loss / float(micro_k)).backward()
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower() and arm in (
                            "dense_nockpt",
                            "dense_partial_ckpt_50",
                            "dense_partial_ckpt_33",
                        ):
                            peak_oom_mb = (
                                float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 2)
                                if device.type == "cuda"
                                else None
                            )
                            oom_info = {
                                "oom": True,
                                "oom_step": int(opt_step),
                                "oom_epoch": int(epoch),
                                "oom_micro_i": int(micro_i),
                                "oom_instance_id": ex.instance_id,
                                "oom_seq_len": int(seq_len),
                                "peak_cuda_mb": round(peak_oom_mb, 2) if peak_oom_mb is not None else None,
                                "error": str(exc),
                            }
                            optimizer.zero_grad(set_to_none=True)
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
                            print(
                                f"[SWE-bench RFT | {arm:23s}] OOM at step {opt_step} "
                                f"(instance={ex.instance_id}, seq_len={seq_len}, peak_mb={oom_info['peak_cuda_mb']})",
                                flush=True,
                            )
                            break
                        raise
                else:
                    model.eval()
                    ctx_kwargs: dict[str, Any] = dict(
                        pos_s=pos_s,
                        kv_storage=str(args.kv_storage),
                        backend=str(args.packed_backend),
                        u_checkpointing=True,
                        record_hidden_grads=check_iso,
                        hidden_grad_reduce="token_norm" if check_iso else None,
                    )
                    if cone_masks is not None:
                        ctx_kwargs["active_mask_per_layer"] = cone_masks
                    else:
                        assert shared_mask is not None
                        ctx_kwargs["active_mask"] = shared_mask

                    with CDWBPackedContext(model, **ctx_kwargs) as ctx:
                        with _autocast_ctx(device, dtype_str):
                            hidden = body(input_ids=ids_in, use_cache=False).last_hidden_state
                            loss = cdwb_selective_ce_loss(
                                hidden, head.weight, targets, pos_s, lm_head_bias=getattr(head, "bias", None)
                            )
                        if loss.dtype != torch.float32:
                            raise RuntimeError(f"Expected float32 loss, got {loss.dtype}")
                        (loss / float(micro_k)).backward()

                    if check_iso:
                        if cone_masks is not None:
                            is_zero, max_g = verify_inactive_grad_zero(
                                ctx.hidden_grads, active_mask_per_layer=cone_masks, atol=0.0
                            )
                        else:
                            assert shared_mask is not None
                            is_zero, max_g = verify_inactive_grad_zero(
                                ctx.hidden_grads, active_mask=shared_mask, atol=0.0
                            )
                        max_inactive_grad = float(max_g)
                        if not is_zero:
                            raise RuntimeError(
                                f"[{arm}] CDWB detach isolation violated on step 0: max_inactive_hidden_grad={max_g:.3e}"
                            )

                step_losses.append(float(loss.detach().item()))
                n_examples_seen += 1
                fwd_bwd_opt_sec_total += _sync_time(device) - t_fb0

            if oom_info is not None:
                break

            # ---- 3. Optimizer Step ----------------------------------------------------------
            t_opt0 = _sync_time(device)
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(args.max_grad_norm)).item()
            )
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"[{arm}] non-finite grad_norm={grad_norm} at step {opt_step}")

            is_first = opt_step == 0
            if is_first:
                pre_vals = [p.detach().clone() for p in trainable_params]
                grad_nz = [
                    (p.grad != 0) if p.grad is not None else torch.zeros_like(p, dtype=torch.bool)
                    for p in trainable_params
                ]
            cur_lr = float(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
            if is_first:
                first_step_moved_frac = _compute_moved_frac(pre_vals, trainable_params, grad_nz, fwd_dtype)
                del pre_vals, grad_nz
                if first_step_moved_frac < float(args.min_weight_change_frac):
                    raise RuntimeError(
                        f"[{arm}] first optimizer step moved only {first_step_moved_frac:.3f} of non-zero-grad "
                        f"elements at forward precision ({fwd_dtype}), below threshold {args.min_weight_change_frac:.3f}."
                    )
            optimizer.zero_grad(set_to_none=True)
            t_now = _sync_time(device)
            fwd_bwd_opt_sec_total += t_now - t_opt0

            mean_step_loss = float(np.mean(step_losses))
            opt_step += 1
            step_history.append({
                "step": int(opt_step),
                "epoch": float(epoch + float(batch_start + micro_k) / float(len(order))),
                "wall_sec": round(t_now - train_wall_start, 4),
                "loss": mean_step_loss,
                "lr": cur_lr,
                "grad_norm": grad_norm,
            })

            if args.log_every and (opt_step % int(args.log_every) == 0 or opt_step == total_opt_steps):
                print(
                    f"[SWE-bench RFT | {arm:23s}] step {opt_step:3d}/{total_opt_steps} "
                    f"loss={mean_step_loss:.4f} lr={cur_lr:.2e} gnorm={grad_norm:.3f} "
                    f"wall={t_now - train_wall_start:.1f}s (sel={select_sec_total:.1f}s, "
                    f"fbo={fwd_bwd_opt_sec_total:.1f}s)",
                    flush=True,
                )

    total_train_wall_sec = _sync_time(device) - train_wall_start
    peak_cuda_mb: Optional[float] = (
        float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 2)
        if device.type == "cuda"
        else None
    )

    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    del optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    config_arm = dict(config)
    config_arm["epochs"] = int(arm_epochs)
    config_arm["cache_masks_after_epoch_0"] = bool(cache_after_ep0)
    if is_dense:
        config_arm["ckpt_layers"] = int(n_ckpt_layers)
        config_arm["num_layers"] = int(num_layers)

    if oom_info is not None:
        payload_oom: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "arm": arm,
            "complete": False,
            "oom": True,
            "oom_info": oom_info,
            "error": oom_info["error"],
            "config": config_arm,
            "environment": dict(environment),
            "initial_signature": initial_signature,
            "train_manifest_sha256": config.get("train_manifest_sha256"),
            "eval_manifest_sha256": config.get("eval_manifest_sha256"),
            "trainable_float32": bool(trainable_f32),
            "first_step_moved_frac": float(first_step_moved_frac if first_step_moved_frac is not None else 0.0),
            "max_inactive_hidden_grad": None,
            "mean_active_ratio": 1.0,
            "train_stats": {
                "n_examples_seen": int(n_examples_seen),
                "n_opt_steps": int(opt_step),
                "mean_seq_len": float(np.mean(seq_lens)) if seq_lens else 0.0,
                "mean_loss_frac": float(np.mean(loss_fracs)) if loss_fracs else 0.0,
                "total_train_wall_sec": round(total_train_wall_sec, 4),
                "select_sec": round(select_sec_total, 4),
                "select_backbone_sec": round(select_backbone_sec_total, 4),
                "select_alloc_sec": round(select_alloc_sec_total, 4),
                "fwd_bwd_opt_sec": round(fwd_bwd_opt_sec_total, 4),
                "peak_cuda_mb": oom_info["peak_cuda_mb"],
            },
            "step_history": step_history,
            "eval_instance_ids": [ex.instance_id for ex in eval_examples],
            "pre_eval": pre_eval,
            "post_eval": None,
        }
        arm_path = _write_json_atomic(out_dir / f"swebench_rft_arm_{arm}.json", payload_oom)
        print(
            f"[SWE-bench RFT | {arm:23s}] OOM SAVED -> {arm_path} | "
            f"oom_step={oom_info['oom_step']} seq_len={oom_info['oom_seq_len']} peak_mb={oom_info['peak_cuda_mb']}",
            flush=True,
        )
        return payload_oom

    post_eval = evaluate_swebench(
        model, eval_examples, device=device, dtype_str=dtype_str, head_chunk=int(args.head_chunk)
    )

    adapter_path_str: Optional[str] = None
    if bool(getattr(args, "save_adapter", False)):
        lora_state = {
            k: v.detach().cpu()
            for k, v in model.named_parameters()
            if v.requires_grad
        }
        adapter_path = out_dir / f"lora_adapter_{arm}.pt"
        torch.save(
            {
                "arm": arm,
                "config": config_arm,
                "initial_signature": initial_signature,
                "lora_state_dict": lora_state,
            },
            adapter_path,
        )
        adapter_path_str = str(adapter_path)

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "arm": arm,
        "complete": True,
        "config": config_arm,
        "environment": dict(environment),
        "initial_signature": initial_signature,
        "train_manifest_sha256": config.get("train_manifest_sha256"),
        "eval_manifest_sha256": config.get("eval_manifest_sha256"),
        "adapter_path": adapter_path_str,
        "trainable_float32": bool(trainable_f32),
        "first_step_moved_frac": float(first_step_moved_frac if first_step_moved_frac is not None else 0.0),
        "max_inactive_hidden_grad": max_inactive_grad,
        "mean_active_ratio": float(np.mean(active_ratios)) if active_ratios else 1.0,
        "train_stats": {
            "n_examples_seen": int(n_examples_seen),
            "n_opt_steps": int(opt_step),
            "mean_seq_len": float(np.mean(seq_lens)) if seq_lens else 0.0,
            "mean_loss_frac": float(np.mean(loss_fracs)) if loss_fracs else 0.0,
            "total_train_wall_sec": round(total_train_wall_sec, 4),
            "select_sec": round(select_sec_total, 4),
            "select_backbone_sec": round(select_backbone_sec_total, 4),
            "select_alloc_sec": round(select_alloc_sec_total, 4),
            "fwd_bwd_opt_sec": round(fwd_bwd_opt_sec_total, 4),
            "peak_cuda_mb": round(peak_cuda_mb, 2) if peak_cuda_mb is not None else None,
        },
        "step_history": step_history,
        "eval_instance_ids": [ex.instance_id for ex in eval_examples],
        "pre_eval": pre_eval,
        "post_eval": post_eval,
    }
    arm_path = _write_json_atomic(out_dir / f"swebench_rft_arm_{arm}.json", payload)
    print(
        f"[SWE-bench RFT | {arm:23s}] DONE -> {arm_path} | "
        f"patch_nll {pre_eval['mean_patch_nll']:.4f} -> {post_eval['mean_patch_nll']:.4f} | "
        f"edit_nll {pre_eval['mean_edit_line_nll']:.4f} -> {post_eval['mean_edit_line_nll']:.4f} | "
        f"wall {total_train_wall_sec:.1f}s (sel {select_sec_total:.1f}s [bb={select_backbone_sec_total:.1f}s, alloc={select_alloc_sec_total:.1f}s], fbo {fwd_bwd_opt_sec_total:.1f}s) | "
        f"peak_mb={peak_cuda_mb if peak_cuda_mb is not None else 'n/a'} | "
        f"rho={payload['mean_active_ratio']:.4f} | iso={max_inactive_grad}",
        flush=True,
    )
    return payload


# ======================================================================================
# Orchestration
# ======================================================================================


def run(
    args: argparse.Namespace,
    *,
    load_dataset_fn: Optional[Callable[..., Any]] = None,
) -> dict[str, Any]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device, dtype_str = _resolve_device_and_dtype(args)

    # 1. Load tokenizer & data (zero contamination enforced)
    if args.tiny_debug:
        tokenizer: Any = WordStubTokenizer()
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)

    train_examples, eval_examples, data_info = load_swebench_rft_datasets(
        args, tokenizer, load_dataset_fn=load_dataset_fn
    )

    # 2. Build / load model + attach float32 LoRA adapters
    if args.tiny_debug:
        vocab_size = max(int(getattr(tokenizer, "vocab_size", 64)), 64)
        model = _build_tiny_model(args.tiny_arch, vocab_size, seed=int(args.seed), device=device)
    else:
        from transformers import AutoModelForCausalLM

        base_dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=base_dtype,
            attn_implementation="sdpa",
            trust_remote_code=args.trust_remote_code,
        ).to(device)
        model.config.use_cache = False

    _assert_no_active_dropout(model)
    adapted_names = attach_lora(
        model,
        rank=int(args.lora_rank),
        alpha=float(args.lora_alpha),
        targets=args.lora_target_list,
        seed=int(args.seed),
    )
    assert_trainable_float32(model)
    initial_signature = compute_trainable_signature_sha256(model)

    config: dict[str, Any] = {
        "model": args.model,
        "train_dataset": "synthetic-swebench-train" if (args.tiny_debug and load_dataset_fn is None) else args.train_dataset,
        "eval_dataset": "synthetic-swebench-eval" if (args.tiny_debug and load_dataset_fn is None) else args.eval_dataset,
        "num_train": int(len(train_examples)),
        "num_eval": int(len(eval_examples)),
        "epochs": int(args.epochs),
        "grad_accum": int(args.grad_accum),
        "max_seq_len": int(args.max_seq_len),
        "target_ratio": float(args.target_ratio),
        "lora_rank": int(args.lora_rank),
        "lora_alpha": float(args.lora_alpha),
        "lr": float(args.lr),
        "seed": int(args.seed),
        "data_seed": int(data_info["data_seed"]),
        "train_manifest_sha256": data_info["train_manifest_sha256"],
        "eval_manifest_sha256": data_info["eval_manifest_sha256"],
        "kv_storage": str(args.kv_storage),
        "dtype": dtype_str,
    }
    environment: dict[str, Any] = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": str(torch.__version__),
        "triton_available": _triton_available(),
    }

    print(
        f"[SWE-bench RFT] model={args.model} ({dtype_str} on {device}) | "
        f"LoRA r={args.lora_rank} alpha={args.lora_alpha} ({len(adapted_names)} modules, "
        f"{count_lora_parameters(model):,} float32 params) | "
        f"train={len(train_examples)} PRs ({data_info['n_train_repos']} repos) | "
        f"eval={len(eval_examples)} PRs ({data_info['n_eval_repos']} repos) | "
        f"sig={initial_signature[:12]}...",
        flush=True,
    )

    # 3. Shared Pre-Eval (--pre-eval-only / --pre-eval-json / inline)
    if args.pre_eval_only:
        t0 = _sync_time(device)
        pre_eval = evaluate_swebench(
            model, eval_examples, device=device, dtype_str=dtype_str, head_chunk=int(args.head_chunk)
        )
        eval_sec = _sync_time(device) - t0
        pre_payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "eval_instance_ids": [ex.instance_id for ex in eval_examples],
            "initial_signature": initial_signature,
            "config": config,
            "environment": environment,
            "eval_sec": round(eval_sec, 3),
            "pre_eval": pre_eval,
        }
        pre_path = _write_json_atomic(out_dir / PRE_EVAL_FILENAME, pre_payload)
        print(
            f"[SWE-bench RFT] pre-eval ONLY saved -> {pre_path} | "
            f"patch_nll={pre_eval['mean_patch_nll']:.4f} (ppl={pre_eval['patch_ppl']:.2f}) | "
            f"edit_nll={pre_eval['mean_edit_line_nll']:.4f} | "
            f"patch_acc={pre_eval['mean_patch_tok_acc']:.4f} | "
            f"edit_acc={pre_eval['mean_edit_line_tok_acc']:.4f} | {eval_sec:.1f}s",
            flush=True,
        )
        return pre_payload

    if args.pre_eval_json:
        loaded = load_and_verify_pre_eval(
            Path(args.pre_eval_json),
            eval_examples=eval_examples,
            initial_signature=initial_signature,
            config=config,
        )
        pre_eval = loaded["pre_eval"]
        print(
            f"[SWE-bench RFT] reused pre_eval from {args.pre_eval_json} "
            f"(patch_nll={pre_eval['mean_patch_nll']:.4f}, sig={initial_signature[:12]}...)",
            flush=True,
        )
    else:
        t0 = _sync_time(device)
        pre_eval = evaluate_swebench(
            model, eval_examples, device=device, dtype_str=dtype_str, head_chunk=int(args.head_chunk)
        )
        eval_sec = _sync_time(device) - t0
        print(
            f"[SWE-bench RFT] pre-eval: patch_nll={pre_eval['mean_patch_nll']:.4f} "
            f"edit_nll={pre_eval['mean_edit_line_nll']:.4f} ({eval_sec:.1f}s)",
            flush=True,
        )

    # 4. Run requested arm(s)
    arm_results: dict[str, dict[str, Any]] = {}
    for arm in args.arm_list:
        arm_results[arm] = train_one_arm(
            arm=arm,
            model=model,
            train_examples=train_examples,
            eval_examples=eval_examples,
            pre_eval=pre_eval,
            initial_signature=initial_signature,
            config=config,
            environment=environment,
            args=args,
            device=device,
            dtype_str=dtype_str,
            out_dir=out_dir,
        )

    if len(args.arm_list) == 1:
        return arm_results[args.arm_list[0]]
    return {"schema_version": SCHEMA_VERSION, "arms": arm_results, "pre_eval": pre_eval}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
