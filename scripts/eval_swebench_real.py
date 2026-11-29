#!/usr/bin/env python3
"""Real SWE-bench Lite Gradient-Fidelity Benchmark (CDWB & Nested Cones vs Residual-Norm Proxies).

Evaluates selective token-graph backpropagation on real GitHub repository debugging tasks
from `princeton-nlp/SWE-bench_Lite_bm25_13K` (split="test": 300 Django, SymPy,
Scikit-learn, Pytest, Astropy, etc. issues with BM25-retrieved multi-file Python
contexts in `row["text"]` and human gold unified diffs in `row["patch"]`).

Design notes:
  - No synthetic templates, planted attention circuits, or entropy-filtering bias:
    the loss support `S` is the gold unified diff `row["patch"]`, while the multi-file
    BM25 repository prompt `row["text"]` (~85-97% of tokens) is masked.
  - Leak-free context sizing (`--truncation-policy`):
      * `filter`: evaluates only unmodified verbatim instances where `len(prompt) + len(patch) <= context_len`.
      * `drop_tail_files` (default `auto`: tries verbatim first, then applies a leak-free
        trailing-file drop in SWE-bench `style-3` prompt order — dropping `README*` blocks first,
        then trailing code blocks while keeping >= 1 code block — purely from `text` without
        inspecting `patch`).
  - Exact ground-truth hunk locator: parses the unified diff (`--- a/<path>`, `@@ ... @@`,
    pre-edit context & `-` removed lines), handles both line-numbered (`123 def foo():`,
    SWE-bench style-2/3) and unnumbered `[start of <path>]` blocks, maps character spans
    to token indices via tokenizer offset mappings, and measures:
      1. All-Parameter Global Grad Cosine & Rel-L2, and
      2. Patched-Hunk-Span Grad Cosine & Recall.
  - Compares all 7 matched-budget (`mean rho = 0.20`) selectors:
      `cdwb_nested_cone`, `cdwb_1hop`, `cdwb_2hop`, `tokendrop_global` (local global
      residual-norm proxy), `tokendrop_bottom_up` (local bottom-up proxy), `no_anchor`, `random`.

Usage:
    # Offline CPU smoke test on realistic miniature SWE-bench-formatted rows
    python scripts/eval_swebench_real.py --tiny-debug --output-dir outputs/debug_swebench

    # Real Modal A100-80GB run on Qwen/Qwen3-4B (~$0.60 for 24 real repos at 8K)
    python scripts/eval_swebench_real.py --model Qwen/Qwen3-4B --context-len 8192 \
        --num-examples 24 --target-ratio 0.20 --grad-checkpointing \
        --output-dir outputs/swebench_real_qwen3_4b_8k
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from cdwb.gate_stats import (
    FAIL,
    INCONCLUSIVE,
    PASS,
    GateVerdict,
    mean_ci,
    paired_diff_ci,
)
from cdwb.gradstats import grad_fidelity_on_device, snapshot_grads_on_device
from cdwb.hooks import extract_layer_attentions_for_queries
from cdwb.longrange_bench import (
    DecisionForward,
    WordStubTokenizer,
    make_tiny_random_lm,
)
from cdwb.selection import _reverse_depth_weights, build_nested_causal_cone, select_active_set
from scripts.analyze_cdwb_ablations import select_tokendrop_resnorm
from scripts.eval_agentic_coding import (
    ALL_METHODS,
    _backward_once,
    _ci_block,
    _json_safe,
    _paired_block,
    _prepare_model,
    _span_grad_cosine,
    _write_json_atomic,
)

GATE_NAME = "RQ1-Real: SWE-bench_Lite_bm25_13K (CDWB & Nested Cones vs TokenDrop)"
DEFAULT_DATASET = "princeton-nlp/SWE-bench_Lite_bm25_13K"
RESULTS_FILENAME = "swebench_real_results.json"
PLOT_FILENAME = "swebench_real_vs_tokendrop.png"
SCHEMA_VERSION = 1

_FILE_BLOCK_RE = re.compile(
    r"\[start of ([^\]]+)\]\r?\n(.*?)\r?\n\[end of [^\]]+\]",
    re.DOTALL,
)
_HUNK_HDR_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
# Matches both `"123 def foo():"` and blank numbered lines `"123"` / `"123 "`.
_LINENO_PREFIX_RE = re.compile(r"^\s*(\d+)(?: (.*)|)$")


# ======================================================================================
# Unified Diff Parser & Prompt File-Block / Hunk Locator
# ======================================================================================


@dataclass
class DiffHunk:
    filepath: str
    old_start: int
    pre_edit_lines: list[str]      # Both ' ' context and '-' removed lines in order
    removed_lines: list[str]       # Strictly '-' removed lines
    removed_rel_indices: list[int] # Indices into pre_edit_lines that are '-' lines


@dataclass
class PromptFileBlock:
    filepath: str
    block_start: int  # Char start of `[start of ...]` in prompt text
    block_end: int    # Char end of `[end of ...]` in prompt text
    body_start: int   # Char start of body inside prompt text
    body_end: int     # Char end of body inside prompt text


def _norm_repo_path(path: str) -> str:
    p = path.strip()
    if p.startswith("a/") or p.startswith("b/"):
        p = p[2:]
    return p.lstrip("/")


def parse_unified_diff_hunks(patch: str) -> list[DiffHunk]:
    """Parse a standard git unified diff into per-hunk pre-edit & removed line lists."""
    hunks: list[DiffHunk] = []
    cur_file: Optional[str] = None
    lines = patch.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("--- "):
            raw_path = line[4:].split("\t")[0].strip()
            cur_file = None if raw_path == "/dev/null" else _norm_repo_path(raw_path)
            i += 1
            continue
        if line.startswith("+++ "):
            if cur_file is None:
                raw_path = line[4:].split("\t")[0].strip()
                if raw_path != "/dev/null":
                    cur_file = _norm_repo_path(raw_path)
            i += 1
            continue
        m = _HUNK_HDR_RE.match(line)
        if m and cur_file is not None:
            old_start = int(m.group(1))
            pre_lines: list[str] = []
            rem_lines: list[str] = []
            rem_rel: list[int] = []
            i += 1
            while i < len(lines):
                hl = lines[i]
                if hl.startswith("diff --git ") or hl.startswith("--- ") or hl.startswith("+++ ") or _HUNK_HDR_RE.match(hl):
                    break
                if hl.startswith("\\"):
                    i += 1
                    continue
                if hl.startswith(" "):
                    pre_lines.append(hl[1:])
                elif hl.startswith("-"):
                    rem_rel.append(len(pre_lines))
                    pre_lines.append(hl[1:])
                    rem_lines.append(hl[1:])
                elif hl.startswith("+"):
                    pass
                elif hl == "":
                    # Empty context line in some stripped diffs
                    pre_lines.append("")
                else:
                    break
                i += 1
            if pre_lines:
                hunks.append(
                    DiffHunk(
                        filepath=cur_file,
                        old_start=old_start,
                        pre_edit_lines=pre_lines,
                        removed_lines=rem_lines,
                        removed_rel_indices=rem_rel,
                    )
                )
            continue
        i += 1
    return hunks


def parse_prompt_file_blocks(prompt_text: str) -> list[PromptFileBlock]:
    """Extract `[start of <path>] ... [end of <path>]` blocks in exact prompt order."""
    blocks: list[PromptFileBlock] = []
    for m in _FILE_BLOCK_RE.finditer(prompt_text):
        blocks.append(
            PromptFileBlock(
                filepath=_norm_repo_path(m.group(1)),
                block_start=m.start(),
                block_end=m.end(),
                body_start=m.start(2),
                body_end=m.end(2),
            )
        )
    return blocks


def _split_lines_with_offsets(text: str, base_offset: int) -> list[tuple[int, int, Optional[int], str]]:
    """Split `text` into `(char_start, char_end, opt_lineno, stripped_code)` per line.

    Handles both SWE-bench line-numbered blocks (`123 def foo():`) and unnumbered code blocks.
    """
    raw_lines = text.splitlines(keepends=True)
    # Detect whether this file block uses SWE-bench line numbers (majority of non-empty lines match `^\s*\d+ `).
    non_empty = [ln.rstrip("\r\n") for ln in raw_lines if ln.strip()]
    numbered_count = sum(1 for ln in non_empty if _LINENO_PREFIX_RE.match(ln))
    is_numbered = bool(non_empty) and (numbered_count / float(len(non_empty)) >= 0.6)

    out: list[tuple[int, int, Optional[int], str]] = []
    pos = base_offset
    for raw in raw_lines:
        ln_no_nl = raw.rstrip("\r\n")
        c_start = pos
        c_end = pos + len(raw)
        pos = c_end
        if is_numbered:
            m = _LINENO_PREFIX_RE.match(ln_no_nl)
            if m:
                out.append((c_start, c_end, int(m.group(1)), m.group(2) if m.group(2) is not None else ""))
                continue
        out.append((c_start, c_end, None, ln_no_nl))
    return out


def _paths_match(block_path: str, diff_path: str) -> bool:
    bp = _norm_repo_path(block_path)
    dp = _norm_repo_path(diff_path)
    return bp == dp or bp.endswith("/" + dp) or dp.endswith("/" + bp)


def _find_contiguous_line_match(
    file_lines: list[tuple[int, int, Optional[int], str]],
    needle_lines: list[str],
    preferred_lineno: int,
) -> Optional[tuple[int, int]]:
    """Find best matching `(line_start_idx, line_end_idx_excl)` for `needle_lines` in `file_lines`."""
    m = len(needle_lines)
    n = len(file_lines)
    if m == 0 or m > n:
        return None
    target_r = [s.rstrip() for s in needle_lines]
    hay_r = [entry[3].rstrip() for entry in file_lines]

    matches: list[tuple[int, int]] = []
    for idx in range(0, n - m + 1):
        if hay_r[idx : idx + m] == target_r:
            matches.append((idx, idx + m))

    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]

    # Prefer match closest to the unified diff's `old_start` line number when available.
    def _dist(pair: tuple[int, int]) -> int:
        ln = file_lines[pair[0]][2]
        return abs(ln - preferred_lineno) if ln is not None else abs((pair[0] + 1) - preferred_lineno)

    return min(matches, key=_dist)


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def locate_patched_hunks_in_prompt(
    prompt_text: str,
    patch: str,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], int, int]:
    """Locate pre-edit hunk character spans inside `prompt_text` for every hunk in `patch`.

    Returns:
      `(hunk_char_spans, code_char_spans, num_hunks_matched, num_hunks_total)`
    where `code_char_spans` are all `[start of ...] ... [end of ...]` file bodies in `prompt_text`.
    """
    hunks = parse_unified_diff_hunks(patch)
    blocks = parse_prompt_file_blocks(prompt_text)
    code_spans = [(b.body_start, b.body_end) for b in blocks]

    if not hunks or not blocks:
        return [], code_spans, 0, len(hunks)

    parsed_blocks = [
        (b, _split_lines_with_offsets(prompt_text[b.body_start : b.body_end], b.body_start))
        for b in blocks
    ]

    found_spans: list[tuple[int, int]] = []
    matched = 0
    for hk in hunks:
        cand_blocks = [(b, fl) for b, fl in parsed_blocks if _paths_match(b.filepath, hk.filepath)]
        hit: Optional[tuple[int, int]] = None
        for _b, fl in cand_blocks:
            # 1. Exact full pre-edit hunk match (context + removed lines).
            pos = _find_contiguous_line_match(fl, hk.pre_edit_lines, hk.old_start)
            if pos is not None:
                hit = (fl[pos[0]][0], fl[pos[1] - 1][1])
                break
            # 2. Fallback: match contiguous removed '-' lines (for partial BM25 file snippets).
            if hk.removed_lines:
                non_blank_rem = [x for x in hk.removed_lines if x.strip()]
                if non_blank_rem:
                    pos2 = _find_contiguous_line_match(fl, hk.removed_lines, hk.old_start)
                    if pos2 is not None:
                        hit = (fl[pos2[0]][0], fl[pos2[1] - 1][1])
                        break
        if hit is not None:
            found_spans.append(hit)
            matched += 1

    return _merge_spans(found_spans), _merge_spans(code_spans), matched, len(hunks)


def _tokenize_with_offsets(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Tokenize `text` and return `(ids, [(char_start, char_end), ...])`."""
    if isinstance(tokenizer, WordStubTokenizer):
        ids = tokenizer.encode(text, add_special_tokens=False)
        offsets: list[tuple[int, int]] = []
        pos = 0
        for tid in ids:
            piece = tokenizer._id_to_piece[int(tid)]
            offsets.append((pos, pos + len(piece)))
            pos += len(piece)
        return ids, offsets

    # Fast HuggingFace tokenizer path (`return_offsets_mapping=True`).
    try:
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if "offset_mapping" in enc and enc["offset_mapping"] is not None:
            ids = [int(x) for x in enc["input_ids"]]
            offsets = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
            return ids, offsets
    except (TypeError, NotImplementedError, ValueError):
        pass

    # Generic slow-tokenizer fallback via incremental decode lengths.
    ids = [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
    offsets = []
    pos = 0
    for tid in ids:
        piece = tokenizer.decode([tid], skip_special_tokens=False)
        end = pos + len(piece)
        offsets.append((pos, end))
        pos = end
    return ids, offsets


def _char_spans_to_token_indices(
    offsets: Sequence[tuple[int, int]],
    spans: Sequence[tuple[int, int]],
    seq_len_limit: int,
) -> list[int]:
    if not offsets or not spans:
        return []
    out: list[int] = []
    for tok_idx, (ts, te) in enumerate(offsets):
        if tok_idx >= seq_len_limit:
            break
        if te <= ts:
            continue
        for hs, he in spans:
            if ts < he and te > hs:
                out.append(tok_idx)
                break
    return out


def _is_readme_block(filepath: str) -> bool:
    """Return True if a prompt file block path is a repository README file."""
    base = Path(_norm_repo_path(filepath)).name.lower()
    return base == "readme" or base.startswith(("readme.", "readme_", "readme-"))


def _remove_blocks_from_text(
    prompt_text: str,
    blocks: Sequence[PromptFileBlock],
    drop_indices: set[int],
) -> str:
    """Remove the selected `[start of ...]` blocks cleanly from `prompt_text`."""
    cur = prompt_text
    for idx in sorted(drop_indices, reverse=True):
        b = blocks[idx]
        cut_start = b.block_start
        cut_end = b.block_end
        while cut_end < len(cur) and cur[cut_end] in "\r\n":
            cut_end += 1
        cur = cur[:cut_start] + cur[cut_end:]
    return cur


def _drop_trailing_prompt_files(
    prompt_text: str,
    tokenizer: Any,
    max_prompt_tokens: int,
) -> tuple[Optional[str], int]:
    """Leak-free trailing-file drop (`style-3` prompt order: README blocks first, then trailing code files).

    In Princeton SWE-bench `style-3` prompts, `README*` blocks appear first followed by code files
    in alphabetical order. Never inspects `patch`: drops `README*` blocks first, then trailing code
    blocks in reverse prompt order while keeping at least one code block (or at least one block if
    all blocks are READMEs). Returns `(new_prompt_text, num_dropped_files)`, or `(None, dropped)`
    if the prompt still exceeds `max_prompt_tokens`.
    """
    blocks = parse_prompt_file_blocks(prompt_text)
    if not blocks:
        return None, 0

    readme_idxs = [i for i, b in enumerate(blocks) if _is_readme_block(b.filepath)]
    code_idxs = [i for i, b in enumerate(blocks) if not _is_readme_block(b.filepath)]
    if code_idxs:
        # Drop README blocks first, then trailing code blocks in reverse prompt order, keeping >= 1 code block.
        drop_order = list(reversed(readme_idxs)) + list(reversed(code_idxs[1:]))
    else:
        drop_order = list(reversed(readme_idxs[1:]))

    dropped_set: set[int] = set()
    for idx in drop_order:
        dropped_set.add(idx)
        cur_text = _remove_blocks_from_text(prompt_text, blocks, dropped_set)
        cur_len = len(tokenizer.encode(cur_text, add_special_tokens=False))
        if cur_len <= max_prompt_tokens:
            return cur_text, len(dropped_set)
    return None, len(dropped_set)


# ======================================================================================
# Example Builder (Verbatim + Optional Leak-Free Trailing-File Drop)
# ======================================================================================


@dataclass
class SWEBenchExample:
    instance_id: str
    repo: str
    full_ids: list[int]                  # Length T + 1 (prompt_ids + patch_ids)
    patch_decision_indices: list[int]    # Loss support S in [0, T) predicting ONLY gold patch tokens
    hunk_span_indices: list[int]         # Pre-edit patched hunk token positions in prompt [0, T)
    non_hunk_code_indices: list[int]     # Other repo code token positions in prompt [0, T)
    was_truncated: bool
    dropped_prompt_files: int
    hunks_matched: int
    hunks_total: int
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def seq_len(self) -> int:
        return len(self.full_ids) - 1

    @property
    def patch_loss_fraction(self) -> float:
        return len(self.patch_decision_indices) / float(max(1, self.seq_len))


def prepare_swebench_example(
    row: dict[str, Any],
    tokenizer: Any,
    *,
    context_len: int = 8192,
    min_seq_len: int = 1024,
    max_patch_frac: float = 0.15,
    truncation_policy: str = "auto",
) -> tuple[Optional[SWEBenchExample], str]:
    """Convert one `SWE-bench_Lite_bm25_13K` row into a `SWEBenchExample`, or `(None, skip_reason)`."""
    if truncation_policy not in ("filter", "drop_tail_files", "auto"):
        raise ValueError(f"Unknown truncation_policy={truncation_policy!r}")

    instance_id = str(row.get("instance_id", "unknown"))
    repo = str(row.get("repo", instance_id.split("__")[0] if "__" in instance_id else "unknown"))
    raw_prompt = str(row.get("text", ""))
    raw_patch = str(row.get("patch", ""))
    if not raw_prompt.strip() or not raw_patch.strip():
        return None, "empty_prompt_or_patch"

    # Format transition cleanly so patch tokens begin on a newline after the prompt.
    prompt_text = raw_prompt if raw_prompt.endswith("\n") else (raw_prompt + "\n")
    patch_text = raw_patch if raw_patch.endswith("\n") else (raw_patch + "\n")

    patch_ids = [int(x) for x in tokenizer.encode(patch_text, add_special_tokens=False)]
    if len(patch_ids) < 4:
        return None, "patch_too_short"

    max_prompt_tokens = int(context_len) + 1 - len(patch_ids)
    if max_prompt_tokens < 64:
        return None, "patch_exceeds_context_len"

    prompt_ids, offsets = _tokenize_with_offsets(tokenizer, prompt_text)
    was_truncated = False
    dropped_files = 0

    if len(prompt_ids) > max_prompt_tokens:
        if truncation_policy == "filter":
            return None, "exceeds_context_len_verbatim"
        trimmed, dropped_files = _drop_trailing_prompt_files(prompt_text, tokenizer, max_prompt_tokens)
        if trimmed is None:
            return None, "exceeds_context_len_after_tail_drop"
        prompt_text = trimmed
        prompt_ids, offsets = _tokenize_with_offsets(tokenizer, prompt_text)
        was_truncated = True

    full_ids = prompt_ids + patch_ids
    seq_len = len(full_ids) - 1
    if seq_len < int(min_seq_len):
        return None, "below_min_seq_len"

    # Loss support S predicts EVERY gold patch token: `full_ids[p + 1]` for p in [len(prompt_ids)-1, seq_len).
    p_start = max(0, len(prompt_ids) - 1)
    patch_decision_indices = list(range(p_start, seq_len))
    patch_frac = len(patch_decision_indices) / float(max(1, seq_len))
    if patch_frac > float(max_patch_frac):
        return None, "patch_fraction_too_large"

    hunk_char_spans, code_char_spans, hunks_matched, hunks_total = locate_patched_hunks_in_prompt(
        prompt_text, raw_patch
    )
    if hunks_matched == 0 or not hunk_char_spans:
        return None, "patched_hunk_not_in_prompt"

    hunk_tok_idx = _char_spans_to_token_indices(offsets, hunk_char_spans, seq_len_limit=len(prompt_ids))
    if not hunk_tok_idx:
        return None, "empty_hunk_token_span"

    code_tok_idx = _char_spans_to_token_indices(offsets, code_char_spans, seq_len_limit=len(prompt_ids))
    hunk_set = set(hunk_tok_idx)
    non_hunk_code_idx = [idx for idx in code_tok_idx if idx not in hunk_set]

    return (
        SWEBenchExample(
            instance_id=instance_id,
            repo=repo,
            full_ids=full_ids,
            patch_decision_indices=patch_decision_indices,
            hunk_span_indices=hunk_tok_idx,
            non_hunk_code_indices=non_hunk_code_idx,
            was_truncated=was_truncated,
            dropped_prompt_files=dropped_files,
            hunks_matched=hunks_matched,
            hunks_total=hunks_total,
            meta={
                "prompt_tokens": len(prompt_ids),
                "patch_tokens": len(patch_ids),
                "hunk_start_frac": round(hunk_tok_idx[0] / float(max(1, seq_len)), 4),
                "hunk_end_frac": round(hunk_tok_idx[-1] / float(max(1, seq_len)), 4),
                "hunk_dist_to_patch_tokens": int(patch_decision_indices[0] - hunk_tok_idx[-1]),
            },
        ),
        "ok",
    )


# ======================================================================================
# Selector Evaluation on Real SWE-bench Instances
# ======================================================================================


def build_swebench_selector_masks(
    fwd: DecisionForward,
    input_ids: torch.Tensor,
    example: SWEBenchExample,
    *,
    methods: Sequence[str],
    target_ratio: float,
    window_size: int,
    depth_power: float,
    query_chunk_size: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Construct all 7 matched-budget selectors on one SWE-bench example."""
    seq_len = int(input_ids.shape[1])
    num_layers = fwd.num_layers
    s_cpu = torch.tensor(example.patch_decision_indices, dtype=torch.long)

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
                seed=seed,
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
                seed=seed,
                query_indices=s_cpu,
            )
            out[m] = {"shared_mask": res.active_mask, "layer_masks": None, "active_ratio": res.active_ratio}
        elif m == "cdwb_nested_cone":
            assert attn_s is not None
            pl_mass = torch.zeros((num_layers, seq_len), dtype=torch.float32)
            for ell, a in enumerate(attn_s):
                a3 = a.squeeze(0) if a.ndim == 4 else a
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
            out[m] = {
                "shared_mask": td_res.global_active_set.active_mask.detach().to("cpu"),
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
                seed=seed,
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
                seed=seed,
            )
            out[m] = {"shared_mask": res.active_mask, "layer_masks": None, "active_ratio": res.active_ratio}
        else:
            raise ValueError(f"Unknown method {m!r}; expected subset of {ALL_METHODS}")
    return out


def evaluate_swebench_example(
    fwd: DecisionForward,
    example: SWEBenchExample,
    *,
    methods: Sequence[str],
    target_ratio: float,
    window_size: int,
    depth_power: float,
    query_chunk_size: int,
    head_chunk: int,
    seed: int,
) -> dict[str, Any]:
    """Run exact reference + all 7 selectors on one real SWE-bench GitHub issue."""
    device = fwd.device
    input_ids = torch.tensor([example.full_ids[:-1]], dtype=torch.long, device=device)
    decision_idx = torch.tensor(example.patch_decision_indices, dtype=torch.long, device=device)
    targets = torch.tensor([example.full_ids[p + 1] for p in example.patch_decision_indices], dtype=torch.long, device=device)

    exact_loss, exact_emb_grad, _, _ = _backward_once(
        fwd, input_ids, decision_idx, targets, head_chunk=head_chunk
    )
    exact_param_snap = snapshot_grads_on_device(fwd.model)
    fwd.model.zero_grad(set_to_none=True)

    # Measure exact gradient concentration on the real pre-edit patched hunk vs other repo code.
    emb_energy = (exact_emb_grad.detach().float() ** 2).sum(dim=-1)
    total_energy = float(emb_energy.sum().item())
    hunk_idx_t = torch.tensor(example.hunk_span_indices, dtype=torch.long, device=device)
    other_idx_t = torch.tensor(example.non_hunk_code_indices, dtype=torch.long, device=device)
    hunk_energy = float(emb_energy.index_select(0, hunk_idx_t).sum().item()) if hunk_idx_t.numel() else 0.0
    other_energy = float(emb_energy.index_select(0, other_idx_t).sum().item()) if other_idx_t.numel() else 0.0

    hunk_grad_share = math.sqrt(hunk_energy / total_energy) if total_energy > 0.0 else 0.0
    mean_hunk_e = hunk_energy / max(1, int(hunk_idx_t.numel()))
    mean_other_e = other_energy / max(1, int(other_idx_t.numel()))
    hunk_grad_enrichment = (mean_hunk_e / mean_other_e) if mean_other_e > 0.0 else (float("inf") if mean_hunk_e > 0 else 0.0)

    selector_masks = build_swebench_selector_masks(
        fwd,
        input_ids,
        example,
        methods=methods,
        target_ratio=target_ratio,
        window_size=window_size,
        depth_power=depth_power,
        query_chunk_size=query_chunk_size,
        seed=seed,
    )

    hunk_idx_cpu = torch.tensor(example.hunk_span_indices, dtype=torch.long)
    method_results: dict[str, dict[str, Any]] = {}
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

        hunk_cos = _span_grad_cosine(exact_emb_grad, emb_grad_m, example.hunk_span_indices)
        if s_mask is not None:
            hunk_rec_mean = float(s_mask[hunk_idx_cpu].float().mean().item()) if hunk_idx_cpu.numel() else 0.0
            hunk_rec_l0 = hunk_rec_mean
            top_down_nested = True
        else:
            assert l_masks is not None
            hunk_rec_mean = float(l_masks[:, hunk_idx_cpu].float().mean().item()) if hunk_idx_cpu.numel() else 0.0
            hunk_rec_l0 = float(l_masks[0, hunk_idx_cpu].float().mean().item()) if hunk_idx_cpu.numel() else 0.0
            top_down_nested = all(
                bool((l_masks[l] | ~l_masks[l + 1]).all().item()) for l in range(l_masks.shape[0] - 1)
            )

        method_results[m_name] = {
            "active_ratio": round(float(spec["active_ratio"]), 4),
            "per_layer_rho": spec.get("per_layer_rho"),
            "top_down_nested": top_down_nested,
            "global_grad_cosine": round(float(param_fid["cosine"]), 6),
            "global_grad_rel_l2": round(float(param_fid["rel_l2"]), 6),
            "hunk_grad_cosine": round(float(hunk_cos), 6) if math.isfinite(hunk_cos) else None,
            "hunk_recall": round(hunk_rec_mean, 4),
            "hunk_recall_layer0": round(hunk_rec_l0, 4),
            "forward_loss_diff": abs(loss_m - exact_loss),
            "max_inactive_hidden_grad": float(max_inact_h) if max_inact_h is not None else None,
            "max_inactive_embed_grad": float(max_inact_e) if max_inact_e is not None else None,
        }
        del emb_grad_m

    del exact_param_snap, exact_emb_grad
    if device.type == "cuda":
        torch.cuda.empty_cache()

    hunk_start_frac = round(example.hunk_span_indices[0] / float(max(1, example.seq_len)), 4)
    hunk_end_frac = round(example.hunk_span_indices[-1] / float(max(1, example.seq_len)), 4)
    hunk_dist_to_patch = int(example.patch_decision_indices[0] - example.hunk_span_indices[-1])

    return {
        "instance_id": example.instance_id,
        "repo": example.repo,
        "seq_len": example.seq_len,
        "prompt_tokens": int(example.meta.get("prompt_tokens", example.seq_len - len(example.patch_decision_indices) + 1)),
        "patch_tokens": int(example.meta.get("patch_tokens", len(example.patch_decision_indices))),
        "patch_loss_fraction": round(example.patch_loss_fraction, 4),
        "num_patch_tokens": len(example.patch_decision_indices),
        "num_hunk_tokens": len(example.hunk_span_indices),
        "hunk_start_frac": hunk_start_frac,
        "hunk_end_frac": hunk_end_frac,
        "hunk_dist_to_patch_tokens": hunk_dist_to_patch,
        "hunks_matched": example.hunks_matched,
        "hunks_total": example.hunks_total,
        "was_truncated": example.was_truncated,
        "dropped_prompt_files": example.dropped_prompt_files,
        "exact_loss": round(exact_loss, 6),
        "hunk_grad_share": round(hunk_grad_share, 6),
        "hunk_grad_enrichment": round(hunk_grad_enrichment, 3) if math.isfinite(hunk_grad_enrichment) else None,
        "methods": method_results,
    }


# ======================================================================================
# Aggregation, GateVerdict & 3-Panel Publication Plotter
# ======================================================================================


def summarize_swebench_and_verdict(
    records: list[dict[str, Any]],
    methods: Sequence[str],
    skip_counts: dict[str, int],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], GateVerdict]:
    agg: dict[str, dict[str, Any]] = {}
    for m in methods:
        m_recs = [r["methods"][m] for r in records if m in r["methods"]]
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
            "hunk_grad_cosine": _ci_block([x["hunk_grad_cosine"] for x in m_recs], args.confidence, args.n_boot, args.seed),
            "hunk_recall": _ci_block([x["hunk_recall"] for x in m_recs], args.confidence, args.n_boot, args.seed),
            "hunk_recall_layer0": _ci_block([x["hunk_recall_layer0"] for x in m_recs], args.confidence, args.n_boot, args.seed),
            "max_inactive_hidden_grad": max_h,
            "max_inactive_embed_grad": max_e,
            "all_inactive_zero": bool(max_h is not None and max_h <= args.isolation_atol) if m_recs else None,
            "max_forward_loss_diff": max_loss_diff,
        }

    comparisons: dict[str, dict[str, Any]] = {}
    pair_specs = [
        ("cdwb_nested_cone", "tokendrop_global"),
        ("cdwb_nested_cone", "tokendrop_bottom_up"),
        ("cdwb_nested_cone", "cdwb_1hop"),
        ("cdwb_nested_cone", "cdwb_2hop"),
        ("cdwb_nested_cone", "no_anchor"),
        ("cdwb_nested_cone", "random"),
        ("cdwb_2hop", "tokendrop_global"),
        ("cdwb_2hop", "tokendrop_bottom_up"),
        ("cdwb_2hop", "no_anchor"),
        ("cdwb_2hop", "random"),
        ("cdwb_1hop", "tokendrop_global"),
    ]
    for a, b in pair_specs:
        if a not in methods or b not in methods:
            continue
        common = [r for r in records if a in r["methods"] and b in r["methods"]]
        if not common:
            continue
        comparisons[f"{a}_minus_{b}"] = {
            "hunk_grad_cosine": _paired_block(
                [r["methods"][a]["hunk_grad_cosine"] for r in common],
                [r["methods"][b]["hunk_grad_cosine"] for r in common],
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
            "hunk_recall": _paired_block(
                [r["methods"][a]["hunk_recall"] for r in common],
                [r["methods"][b]["hunk_recall"] for r in common],
                args.confidence,
                args.n_boot,
                args.seed,
            ),
        }

    v = GateVerdict(GATE_NAME)
    v.add_precondition(
        "real pretrained model & real SWE-bench dataset (not --tiny-debug)",
        not bool(args.tiny_debug),
        "tiny random model on offline fixture: plumbing check only" if args.tiny_debug else f"{args.model} on {args.dataset}",
    )
    v.add_precondition(
        f"enough real SWE-bench instances evaluated (>= {args.min_examples})",
        len(records) >= int(args.min_examples),
        f"{len(records)} instances across {len({r['repo'] for r in records})} repos "
        f"({sum(1 for r in records if not r['was_truncated'])} verbatim, "
        f"{sum(1 for r in records if r['was_truncated'])} trailing-file dropped)",
    )

    exact_iso_methods = [
        m for m in ("cdwb_nested_cone", "cdwb_2hop", "cdwb_1hop", "tokendrop_global", "no_anchor", "random")
        if m in agg and agg[m]["n"] > 0
    ]
    iso_ok = bool(exact_iso_methods) and all(bool(agg[m]["all_inactive_zero"]) for m in exact_iso_methods)
    iso_max = max((agg[m]["max_inactive_hidden_grad"] or 0.0 for m in exact_iso_methods), default=0.0)
    v.add_precondition(
        "exact detach isolation on shared & top-down nested methods (max_inactive_grad == 0.0)",
        iso_ok,
        f"max inactive |dL/dh| across {exact_iso_methods} = {iso_max:g} (atol={args.isolation_atol:g})",
    )

    ratios_ok = bool(records) and all(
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
        bool(records) and fwd_max <= args.forward_tol,
        f"max |loss_diff| = {fwd_max:.3e}",
    )

    # Primary criteria: cdwb_nested_cone & cdwb_2hop beat TokenDrop / no_anchor / random on real GitHub repos.
    for cand, other, metric_key, metric_label in (
        ("cdwb_nested_cone", "tokendrop_global", "hunk_grad_cosine", "patched-hunk grad cosine"),
        ("cdwb_nested_cone", "tokendrop_global", "global_grad_cosine", "all-param global grad cosine"),
        ("cdwb_2hop", "tokendrop_global", "hunk_grad_cosine", "patched-hunk grad cosine"),
        ("cdwb_nested_cone", "no_anchor", "hunk_grad_cosine", "patched-hunk grad cosine"),
        ("cdwb_nested_cone", "random", "hunk_grad_cosine", "patched-hunk grad cosine"),
    ):
        ckey = f"{cand}_minus_{other}"
        cname = f"{cand} beats {other} on {metric_label}"
        blk = comparisons.get(ckey, {}).get(metric_key)
        if not blk or blk["diff_mean"] is None:
            v.add_criterion(cname, INCONCLUSIVE, detail="comparison unavailable")
            continue
        lo, hi = blk["ci"]
        status = PASS if (lo is not None and lo > 0.0) else (FAIL if (hi is not None and hi < 0.0) else INCONCLUSIVE)
        v.add_criterion(
            cname,
            status,
            value=blk["diff_mean"],
            ci=(lo if lo is not None else float("nan"), hi if hi is not None else float("nan")),
            threshold=0.0,
            confidence=args.confidence,
            detail=f"paired diff {blk['diff_mean']:+.4f} [{lo}, {hi}] over n={blk['n']} real repos",
        )

    if "tokendrop_bottom_up" in agg and agg["tokendrop_bottom_up"]["n"] > 0:
        td_leak = agg["tokendrop_bottom_up"]["max_inactive_hidden_grad"]
        v.add_note(
            f"Residual-stream isolation diagnostic: tokendrop_bottom_up max inactive |dL/dh| = {td_leak:.3e} "
            f"vs cdwb_nested_cone = {agg.get('cdwb_nested_cone', {}).get('max_inactive_hidden_grad', 0.0):.3e}. "
            "Evaluating tokendrop_bottom_up via KV-detach leaves residual-leaked MLP/Norm/Q/O gradients intact "
            "on U_l^c (strictly generous to TokenDrop vs a packed token-skipping kernel)."
        )
    v.add_note(
        "Truncation fairness: leak-free trailing-file drop (`style-3` prompt order) removes `README*` "
        "blocks first and then trailing code blocks purely from `row['text']` while keeping >=1 code "
        "block, without inspecting `row['patch']` (zero oracle file leakage)."
    )

    repos = sorted({r["repo"] for r in records})
    enrich_vals = [r["hunk_grad_enrichment"] for r in records if r.get("hunk_grad_enrichment") is not None]
    start_fracs = [r["hunk_start_frac"] for r in records if r.get("hunk_start_frac") is not None]
    end_fracs = [r["hunk_end_frac"] for r in records if r.get("hunk_end_frac") is not None]
    dist_toks = [r["hunk_dist_to_patch_tokens"] for r in records if r.get("hunk_dist_to_patch_tokens") is not None]
    summary = {
        "schema_version": SCHEMA_VERSION,
        "gate": GATE_NAME,
        "dataset": args.dataset if not args.tiny_debug else "offline_swebench_fixture",
        "n_examples": len(records),
        "n_verbatim": sum(1 for r in records if not r["was_truncated"]),
        "n_tail_dropped": sum(1 for r in records if r["was_truncated"]),
        "repos": repos,
        "skip_counts": skip_counts,
        "mean_seq_len": round(float(np.mean([r["seq_len"] for r in records])), 1) if records else None,
        "mean_patch_loss_fraction": (
            round(float(np.mean([r["patch_loss_fraction"] for r in records])), 4) if records else None
        ),
        "median_hunk_start_frac": round(float(np.median(start_fracs)), 4) if start_fracs else None,
        "median_hunk_end_frac": round(float(np.median(end_fracs)), 4) if end_fracs else None,
        "median_hunk_dist_to_patch_tokens": round(float(np.median(dist_toks)), 1) if dist_toks else None,
        "mean_hunk_dist_to_patch_tokens": round(float(np.mean(dist_toks)), 1) if dist_toks else None,
        "mean_hunk_grad_share": (
            round(float(np.mean([r["hunk_grad_share"] for r in records])), 4) if records else None
        ),
        "median_hunk_grad_enrichment": (
            round(float(np.median(enrich_vals)), 2) if enrich_vals else None
        ),
        "methods": list(methods),
        "agg": agg,
        "comparisons": comparisons,
        "verdict": v.to_dict(),
    }
    return summary, v


def plot_swebench_real(summary: dict[str, Any], out_path: Path) -> Path:
    """Render 3-panel publication figure (`swebench_real_vs_tokendrop.png`)."""
    methods = [m for m in summary["methods"] if summary["agg"].get(m, {}).get("n", 0) > 0]
    agg = summary["agg"]
    if not methods:
        raise ValueError("No measured methods to plot.")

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

    fig, (ax_hunk, ax_glob, ax_lay) = plt.subplots(1, 3, figsize=(17.2, 5.1))
    short_names = {
        "cdwb_nested_cone": "CDWB\nNested Cone",
        "cdwb_2hop": "CDWB\n2-hop",
        "cdwb_1hop": "CDWB\n1-hop",
        "tokendrop_global": "TokenDrop\nGlobal",
        "tokendrop_bottom_up": "TokenDrop\nBottom-Up",
        "no_anchor": "No-Anchor\nWindow",
        "random": "Random-U",
    }
    colors = {
        "cdwb_nested_cone": "#009E73",
        "cdwb_2hop": "#0072B2",
        "cdwb_1hop": "#56B4E9",
        "tokendrop_global": "#E69F00",
        "tokendrop_bottom_up": "#D55E00",
        "no_anchor": "#7F7F7F",
        "random": "#CC79A7",
    }

    x = np.arange(len(methods))
    w = 0.36

    # Panel (a): Real Patched-Hunk Grad Cosine & Recall
    h_cos = [agg[m]["hunk_grad_cosine"]["mean"] or 0.0 for m in methods]
    h_cos_lo = [max(0.0, (agg[m]["hunk_grad_cosine"]["mean"] or 0.0) - (agg[m]["hunk_grad_cosine"]["ci"][0] or 0.0)) for m in methods]
    h_cos_hi = [max(0.0, (agg[m]["hunk_grad_cosine"]["ci"][1] or 0.0) - (agg[m]["hunk_grad_cosine"]["mean"] or 0.0)) for m in methods]

    h_rec = [agg[m]["hunk_recall"]["mean"] or 0.0 for m in methods]
    h_rec_lo = [max(0.0, (agg[m]["hunk_recall"]["mean"] or 0.0) - (agg[m]["hunk_recall"]["ci"][0] or 0.0)) for m in methods]
    h_rec_hi = [max(0.0, (agg[m]["hunk_recall"]["ci"][1] or 0.0) - (agg[m]["hunk_recall"]["mean"] or 0.0)) for m in methods]

    ax_hunk.bar(x - w / 2, h_cos, width=w, yerr=[h_cos_lo, h_cos_hi], capsize=3,
                color=[colors.get(m, "#444") for m in methods], edgecolor="#222", linewidth=0.6, label="Patched-Hunk Grad Cos")
    ax_hunk.bar(x + w / 2, h_rec, width=w, yerr=[h_rec_lo, h_rec_hi], capsize=3,
                color=[colors.get(m, "#444") for m in methods], alpha=0.42, hatch="//", edgecolor="#222", linewidth=0.6, label="Patched-Hunk Recall")
    ax_hunk.set_xticks(x)
    ax_hunk.set_xticklabels([short_names.get(m, m) for m in methods], fontsize=8.2)
    ax_hunk.set_ylim(0.0, 1.14)
    ax_hunk.set_ylabel("Score (0–1)")
    ax_hunk.set_title(f"(a) Real SWE-bench Patched-Hunk Fidelity\n(n={summary['n_examples']} GitHub PRs, |S|/T={summary['mean_patch_loss_fraction']:.3f})")
    ax_hunk.grid(True, axis="y", alpha=0.25)
    ax_hunk.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel (b): All-Parameter Global Grad Cosine + Isolation Badge (placed above CI bar)
    g_cos = [agg[m]["global_grad_cosine"]["mean"] or 0.0 for m in methods]
    g_lo = [max(0.0, (agg[m]["global_grad_cosine"]["mean"] or 0.0) - (agg[m]["global_grad_cosine"]["ci"][0] or 0.0)) for m in methods]
    g_hi = [max(0.0, (agg[m]["global_grad_cosine"]["ci"][1] or 0.0) - (agg[m]["global_grad_cosine"]["mean"] or 0.0)) for m in methods]

    bars = ax_glob.bar(x, g_cos, width=0.58, yerr=[g_lo, g_hi], capsize=3,
                       color=[colors.get(m, "#444") for m in methods], edgecolor="#222", linewidth=0.6)
    for bar, hi_err, m in zip(bars, g_hi, methods):
        inact = agg[m]["max_inactive_hidden_grad"]
        badge = "inact=0" if (inact is not None and inact == 0.0) else (f"LEAK\n{inact:.1e}" if inact is not None else "")
        bcol = "#006400" if (inact is not None and inact == 0.0) else "#B2182B"
        y_pos = min(1.08, bar.get_height() + hi_err + 0.025)
        ax_glob.text(bar.get_x() + bar.get_width() / 2.0, y_pos, badge, ha="center", va="bottom",
                     fontsize=7.0, fontweight="bold", color=bcol)
    ax_glob.set_xticks(x)
    ax_glob.set_xticklabels([short_names.get(m, m) for m in methods], fontsize=8.2)
    ax_glob.set_ylim(0.0, 1.20)
    ax_glob.set_ylabel("All-Parameter Gradient Cosine")
    ax_glob.set_title("(b) All-Param Grad Cosine & Exact Isolation")
    ax_glob.grid(True, axis="y", alpha=0.25)

    # Panel (c): Per-Layer Active Ratio Profile
    plotted = False
    for m_key, label, style in (
        ("cdwb_nested_cone", "CDWB Nested Cone (U_0 ⊇ ... ⊇ U_{L-1}, exact 0 leak)", "-o"),
        ("tokendrop_bottom_up", "TokenDrop Bottom-Up (U_0 ⊆ ... ⊆ U_{L-1}, leaks)", "--D"),
    ):
        prof = agg.get(m_key, {}).get("per_layer_rho_mean")
        if prof:
            ax_lay.plot(range(len(prof)), prof, style, linewidth=2.1, markersize=4.8, color=colors[m_key], label=label)
            plotted = True
    target_rho = next((agg[m]["active_ratio_mean"] for m in methods if agg[m]["active_ratio_mean"] is not None), 0.20)
    ax_lay.axhline(target_rho, color="#333333", linestyle=":", linewidth=1.3, label=f"Shared U mean ρ = {target_rho:.2f}")
    if summary.get("mean_patch_loss_fraction") is not None:
        ax_lay.axhline(summary["mean_patch_loss_fraction"], color="#666666", linestyle="-.", linewidth=1.1,
                       label=f"Gold patch |S|/T = {summary['mean_patch_loss_fraction']:.3f}")
    ax_lay.set_xlabel("Transformer Layer Index ℓ")
    ax_lay.set_ylabel("Per-Layer Active Ratio ρ_ℓ = |U_ℓ| / T")
    ax_lay.set_title("(c) Per-Layer Budget Profile (Matched Mean ρ)")
    ax_lay.grid(True, alpha=0.25)
    if plotted:
        ax_lay.legend(loc="best", fontsize=7.5, frameon=True, framealpha=0.9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def print_swebench_summary(summary: dict[str, Any], verdict: GateVerdict) -> None:
    print(
        f"\n=== {GATE_NAME} ===\n"
        f"Dataset: {summary['dataset']} | n={summary['n_examples']} "
        f"(verbatim={summary['n_verbatim']}, tail_dropped={summary['n_tail_dropped']}) | "
        f"repos={len(summary['repos'])} | mean T={summary['mean_seq_len']} | "
        f"mean |S|/T={summary['mean_patch_loss_fraction']} | "
        f"median hunk_pos={summary['median_hunk_start_frac']}..{summary['median_hunk_end_frac']} "
        f"(dist={summary['median_hunk_dist_to_patch_tokens']} tok) | "
        f"hunk_grad_share={summary['mean_hunk_grad_share']} (median enrich={summary['median_hunk_grad_enrichment']}x)",
        flush=True,
    )
    print(
        f"{'Method':<20} {'|U|/T':>6} {'GlobCos':>9} {'GlobRelL2':>10} {'HunkCos':>9} {'HunkRec':>8} {'HunkRecL0':>9} {'MaxInactG':>10}",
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
            f"{_f(a['global_grad_rel_l2']['mean']):>10} {_f(a['hunk_grad_cosine']['mean']):>9} "
            f"{_f(a['hunk_recall']['mean']):>8} {_f(a['hunk_recall_layer0']['mean']):>9} {inact:>10}",
            flush=True,
        )
    if summary.get("comparisons"):
        print("\nPaired comparisons (95% CI):", flush=True)
        for cname, blk in summary["comparisons"].items():
            hc = blk["hunk_grad_cosine"]
            gc_b = blk["global_grad_cosine"]
            if hc["diff_mean"] is None and gc_b["diff_mean"] is None:
                continue
            print(
                f"  {cname:<40} | HunkCos {hc['diff_mean']:+.4f} {hc['ci']} | GlobCos {gc_b['diff_mean']:+.4f} {gc_b['ci']}",
                flush=True,
            )
    print("\n" + verdict.format(), flush=True)


# ======================================================================================
# Offline Fixture for --tiny-debug & Unit Tests (Exact SWE-bench_Lite_bm25_13K Format)
# ======================================================================================


def make_offline_swebench_fixture_rows() -> list[dict[str, Any]]:
    """Realistic offline SWE-bench_Lite_bm25_13K-formatted rows (numbered `[start of ...]` + real git diffs)."""
    pad_a = "\n".join(f"{i} def helper_a_{i}(val):\n{i + 1}     return val + {i}" for i in range(1, 14, 2))
    pad_b = "\n".join(f"{i} def helper_b_{i}(val):\n{i + 1}     return val * {i}" for i in range(1, 14, 2))
    return [
        {
            "instance_id": "django__django-11001",
            "repo": "django/django",
            "text": (
                "You will be provided with a partial code base and an issue statement.\n"
                "<issue>\nSQLCompiler.get_order_by drops multiline RawSQL clauses.\n</issue>\n"
                "<code>\n"
                "[start of django/db/models/sql/compiler.py]\n"
                "1 class SQLCompiler:\n"
                "2     def get_order_by(self):\n"
                "3         seen = set()\n"
                "4         without_ordering = self.ordering_parts.search(sql).group(1)\n"
                "5         return without_ordering\n"
                "[end of django/db/models/sql/compiler.py]\n"
                "[start of django/db/models/sql/query.py]\n"
                f"{pad_a}\n"
                "[end of django/db/models/sql/query.py]\n"
                "[start of django/db/models/sql/subqueries.py]\n"
                f"{pad_b}\n"
                "[end of django/db/models/sql/subqueries.py]\n"
                "</code>\n"
                "Respond with a unified diff patch.\n"
            ),
            "patch": (
                "diff --git a/django/db/models/sql/compiler.py b/django/db/models/sql/compiler.py\n"
                "--- a/django/db/models/sql/compiler.py\n"
                "+++ b/django/db/models/sql/compiler.py\n"
                "@@ -3,3 +3,4 @@ class SQLCompiler:\n"
                "         seen = set()\n"
                "-        without_ordering = self.ordering_parts.search(sql).group(1)\n"
                "+        sql_oneline = ' '.join(sql.split('\\n'))\n"
                "+        without_ordering = self.ordering_parts.search(sql_oneline).group(1)\n"
                "         return without_ordering\n"
            ),
        },
        {
            "instance_id": "sympy__sympy-13146",
            "repo": "sympy/sympy",
            "text": (
                "You will be provided with a partial code base and an issue statement.\n"
                "<issue>\nsimplify does not combine Float and Rational exponents.\n</issue>\n"
                "<code>\n"
                "[start of sympy/core/numbers.py]\n"
                f"{pad_a}\n"
                "[end of sympy/core/numbers.py]\n"
                "[start of sympy/simplify/simplify.py]\n"
                "10 def simplify(expr):\n"
                "11     expr = expr.expand()\n"
                "12     return expr\n"
                "[end of sympy/simplify/simplify.py]\n"
                "[start of sympy/core/power.py]\n"
                f"{pad_b}\n"
                "[end of sympy/core/power.py]\n"
                "</code>\n"
                "Respond with a unified diff patch.\n"
            ),
            "patch": (
                "diff --git a/sympy/simplify/simplify.py b/sympy/simplify/simplify.py\n"
                "--- a/sympy/simplify/simplify.py\n"
                "+++ b/sympy/simplify/simplify.py\n"
                "@@ -10,3 +10,3 @@ def simplify(expr):\n"
                " def simplify(expr):\n"
                "-    expr = expr.expand()\n"
                "+    expr = expr.nsimplify().expand()\n"
                "     return expr\n"
            ),
        },
        {
            "instance_id": "pytest-dev__pytest-5227",
            "repo": "pytest-dev/pytest",
            "text": (
                "You will be provided with a partial code base and an issue statement.\n"
                "<issue>\nImprove default logging format to include module name.\n</issue>\n"
                "<code>\n"
                "[start of src/_pytest/logging.py]\n"
                "1 DEFAULT_LOG_FORMAT = '%(filename)-25s %(lineno)4d %(levelname)-8s %(message)s'\n"
                "2 DEFAULT_LOG_DATE_FORMAT = '%H:%M:%S'\n"
                "[end of src/_pytest/logging.py]\n"
                "[start of src/_pytest/config.py]\n"
                f"{pad_a}\n"
                "[end of src/_pytest/config.py]\n"
                "[start of src/_pytest/terminal.py]\n"
                f"{pad_b}\n"
                "[end of src/_pytest/terminal.py]\n"
                "</code>\n"
                "Respond with a unified diff patch.\n"
            ),
            "patch": (
                "diff --git a/src/_pytest/logging.py b/src/_pytest/logging.py\n"
                "--- a/src/_pytest/logging.py\n"
                "+++ b/src/_pytest/logging.py\n"
                "@@ -1,2 +1,2 @@\n"
                "-DEFAULT_LOG_FORMAT = '%(filename)-25s %(lineno)4d %(levelname)-8s %(message)s'\n"
                "+DEFAULT_LOG_FORMAT = '%(levelname)-8s %(name)s:%(filename)s:%(lineno)d %(message)s'\n"
                " DEFAULT_LOG_DATE_FORMAT = '%H:%M:%S'\n"
            ),
        },
    ]


# ======================================================================================
# CLI & Orchestration
# ======================================================================================


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="RQ1-Real: SWE-bench_Lite_bm25_13K benchmark (CDWB & Nested Cones vs TokenDrop).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--tiny-debug", action="store_true", help="Offline CPU smoke test on SWE-bench-formatted fixture.")
    p.add_argument("--model", type=str, default=None, help="HF CausalLM ID (e.g. Qwen/Qwen3-4B).")
    p.add_argument("--tokenizer", type=str, default=None, help="Tokenizer ID (default: --model).")
    p.add_argument("--dataset", type=str, default=DEFAULT_DATASET, help="HF dataset repo ID.")
    p.add_argument("--split", type=str, default="test", help="HF dataset split.")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--attn-implementation", type=str, default="sdpa")
    p.add_argument("--grad-checkpointing", action="store_true", help="Enable non-reentrant activation checkpointing.")
    p.add_argument("--context-len", type=int, default=8192, help="Max total tokens (prompt + gold patch).")
    p.add_argument("--min-seq-len", type=int, default=1024, help="Minimum total sequence length T.")
    p.add_argument("--max-patch-frac", type=float, default=0.15, help="Max |S|/T fraction (strictly < target_ratio).")
    p.add_argument(
        "--truncation-policy",
        type=str,
        default="auto",
        choices=["auto", "filter", "drop_tail_files"],
        help="'filter' = verbatim only; 'drop_tail_files' = leak-free trailing-file drop (style-3 order, README first); 'auto' = verbatim first, then tail drop.",
    )
    p.add_argument("--num-examples", type=int, default=24, help="Target number of real SWE-bench instances to evaluate.")
    p.add_argument("--min-examples", type=int, default=12, help="Precondition: minimum evaluated instances.")
    p.add_argument("--methods", type=str, default=",".join(ALL_METHODS), help="Comma-separated selectors.")
    p.add_argument("--target-ratio", type=float, default=0.20, help="Matched mean active ratio |U|/T.")
    p.add_argument("--window-size", type=int, default=32)
    p.add_argument("--depth-power", type=float, default=1.0)
    p.add_argument("--query-chunk-size", type=int, default=256)
    p.add_argument("--head-chunk", type=int, default=256)
    p.add_argument("--isolation-atol", type=float, default=0.0)
    p.add_argument("--forward-tol", type=float, default=1e-4)
    p.add_argument("--ratio-tol", type=float, default=0.015)
    p.add_argument("--confidence", type=float, default=0.95)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--exit-code-from-verdict", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/swebench_real")
    return p


def run_swebench_benchmark(
    args: argparse.Namespace,
    *,
    load_dataset_fn: Optional[Callable[[str, str], Sequence[dict[str, Any]]]] = None,
) -> dict[str, Any]:
    methods = [m.strip() for m in str(args.methods).split(",") if m.strip()]
    unknown = [m for m in methods if m not in ALL_METHODS]
    if unknown or not methods:
        raise ValueError(f"Unknown methods {unknown}; valid: {ALL_METHODS}")

    t_start = time.perf_counter()

    if args.tiny_debug:
        device = torch.device("cpu")
        args.context_len = min(int(args.context_len), 896)
        args.min_seq_len = 64
        args.max_patch_frac = max(float(args.max_patch_frac), 0.28)
        args.target_ratio = max(float(args.target_ratio), 0.32)
        args.num_examples = min(int(args.num_examples), 3)
        args.window_size = min(int(args.window_size), 4)
        args.n_boot = min(int(args.n_boot), 300)

        rows: list[dict[str, Any]] = (
            list(load_dataset_fn(args.dataset, args.split))
            if load_dataset_fn is not None
            else make_offline_swebench_fixture_rows()
        )
        tokenizer: Any = WordStubTokenizer()
        examples, skip_counts = _select_examples(rows, tokenizer, args)
        if not examples:
            raise RuntimeError(f"No SWE-bench examples prepared in --tiny-debug; skip_counts={skip_counts}")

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
        if load_dataset_fn is not None:
            raw_rows = list(load_dataset_fn(args.dataset, args.split))
        else:
            from datasets import load_dataset

            ds = load_dataset(args.dataset, split=args.split)
            raw_rows = [dict(r) for r in ds]

        examples, skip_counts = _select_examples(raw_rows, tokenizer, args)
        if not examples:
            raise RuntimeError(f"No valid SWE-bench examples found; skip_counts={skip_counts}")

        try:
            model = AutoModelForCausalLM.from_pretrained(
                args.model, dtype=dtype, attn_implementation=args.attn_implementation
            ).to(device)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                args.model, torch_dtype=dtype, attn_implementation=args.attn_implementation
            ).to(device)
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

    for idx, ex in enumerate(examples):
        rec = evaluate_swebench_example(
            fwd,
            ex,
            methods=methods,
            target_ratio=args.target_ratio,
            window_size=args.window_size,
            depth_power=args.depth_power,
            query_chunk_size=args.query_chunk_size,
            head_chunk=args.head_chunk,
            seed=int(args.seed) + idx * 17,
        )
        records.append(rec)
        nc = rec["methods"].get("cdwb_nested_cone", {})
        td = rec["methods"].get("tokendrop_global", {})
        print(
            f"  [{idx + 1}/{len(examples)}] {ex.instance_id} T={ex.seq_len} |S|/T={ex.patch_loss_fraction:.3f} "
            f"trunc={ex.was_truncated} hunks={ex.hunks_matched}/{ex.hunks_total} "
            f"cone(G={nc.get('global_grad_cosine')},H={nc.get('hunk_grad_cosine')}) "
            f"td(G={td.get('global_grad_cosine')},H={td.get('hunk_grad_cosine')})",
            flush=True,
        )

    summary, verdict = summarize_swebench_and_verdict(records, methods, skip_counts, args)
    payload = {
        "model_info": model_info,
        "config": {k: v for k, v in vars(args).items()},
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        **summary,
        "records": records,
    }
    json_path = out_dir / RESULTS_FILENAME
    _write_json_atomic(json_path, payload)
    plot_path = plot_swebench_real(summary, out_dir / PLOT_FILENAME)
    print_swebench_summary(summary, verdict)
    print(f"\nSaved JSON -> {json_path}\nSaved Plot -> {plot_path}", flush=True)
    gc.collect()
    return payload


def _select_examples(
    rows: Sequence[dict[str, Any]],
    tokenizer: Any,
    args: argparse.Namespace,
) -> tuple[list[SWEBenchExample], dict[str, int]]:
    """Select up to `args.num_examples` SWE-bench instances across diverse repos (seeded shuffle),
    preferring verbatim unmodified instances over leak-free trailing-file dropped ones (`style-3` order).
    """
    ordered_rows = list(rows)
    if len(ordered_rows) > 1:
        random.Random(int(args.seed)).shuffle(ordered_rows)

    skip_counts: dict[str, int] = {}
    if args.truncation_policy == "auto":
        verbatim: list[SWEBenchExample] = []
        truncated_cands: list[dict[str, Any]] = []
        for row in ordered_rows:
            ex, reason = prepare_swebench_example(
                row,
                tokenizer,
                context_len=args.context_len,
                min_seq_len=args.min_seq_len,
                max_patch_frac=args.max_patch_frac,
                truncation_policy="filter",
            )
            if ex is not None:
                verbatim.append(ex)
                if len(verbatim) >= int(args.num_examples):
                    return verbatim, skip_counts
            elif reason == "exceeds_context_len_verbatim":
                truncated_cands.append(row)
            else:
                skip_counts[reason] = skip_counts.get(reason, 0) + 1

        # Top up with leak-free trailing-file dropped instances (`style-3` order, README first) if needed.
        selected = list(verbatim)
        for row in truncated_cands:
            if len(selected) >= int(args.num_examples):
                break
            ex, reason = prepare_swebench_example(
                row,
                tokenizer,
                context_len=args.context_len,
                min_seq_len=args.min_seq_len,
                max_patch_frac=args.max_patch_frac,
                truncation_policy="drop_tail_files",
            )
            if ex is not None:
                selected.append(ex)
            else:
                skip_counts[reason] = skip_counts.get(reason, 0) + 1
        return selected, skip_counts

    selected = []
    for row in ordered_rows:
        if len(selected) >= int(args.num_examples):
            break
        ex, reason = prepare_swebench_example(
            row,
            tokenizer,
            context_len=args.context_len,
            min_seq_len=args.min_seq_len,
            max_patch_frac=args.max_patch_frac,
            truncation_policy=args.truncation_policy,
        )
        if ex is not None:
            selected.append(ex)
        else:
            skip_counts[reason] = skip_counts.get(reason, 0) + 1
    return selected, skip_counts


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    payload = run_swebench_benchmark(args)
    if args.exit_code_from_verdict and not args.tiny_debug:
        status = payload.get("verdict", {}).get("status", INCONCLUSIVE)
        return 0 if status == PASS else (1 if status == FAIL else 2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
