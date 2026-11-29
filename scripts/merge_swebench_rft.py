#!/usr/bin/env python3
"""Merge parallel SWE-bench Gold-Patch SFT arm JSONs into unified statistics, summary, and 3-panel plot.

Validates cross-container integrity across parallel H100 containers (`dense_full_ckpt`,
`cdwb_nested_u_ckpt`, `tokendrop_global_u_ckpt`, `random_u_u_ckpt`, and optional extra arms
such as `cdwb_1hop_u_ckpt`), computes paired 95% conservative CIs (`cdwb.gate_stats.paired_diff_ci`)
over held-out SWE-bench Lite PRs, evaluates pre-registered pass/fail criteria, and saves:
  - `swebench_rft_merged.json` (strict JSON, `allow_nan=False`)
  - `swebench_rft_summary.md`  (Markdown results and paired CI tables)
  - `swebench_rft_results.png` (3-panel figure: loss vs wall-clock, held-out NLLs, speedup & VRAM)

Usage:
    python scripts/merge_swebench_rft.py \
        --arm-jsons out/swebench_rft_arm_dense_full_ckpt.json,out/swebench_rft_arm_cdwb_nested_u_ckpt.json,out/swebench_rft_arm_tokendrop_global_u_ckpt.json,out/swebench_rft_arm_random_u_u_ckpt.json \
        --output-dir outputs/swebench_rft_merged
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cdwb.gate_stats import (
    FAIL,
    INCONCLUSIVE,
    PASS,
    GateVerdict,
    mean_ci,
    paired_diff_ci,
)

GATE_NAME = "SWE-bench Gold-Patch SFT (<=12K LoRA: CDWB Nested Cone vs Dense / Global ResNorm Proxy / Random-U)"
SCHEMA_VERSION = 1
MERGED_JSON_FILENAME = "swebench_rft_merged.json"
SUMMARY_MD_FILENAME = "swebench_rft_summary.md"
PLOT_FILENAME = "swebench_rft_results.png"

DENSE_ARM = "dense_full_ckpt"
CDWB_ARM = "cdwb_nested_u_ckpt"
TOKENDROP_ARM = "tokendrop_global_u_ckpt"
RANDOM_ARM = "random_u_u_ckpt"
CANONICAL_ARM_ORDER = (
    DENSE_ARM,
    CDWB_ARM,
    "cdwb_1hop_u_ckpt",
    TOKENDROP_ARM,
    RANDOM_ARM,
)

# Shared training/eval config keys that MUST match identically across parallel containers.
# Deliberately excludes `kv_storage` (since `dense_full_ckpt` does not use sparse KV storage).
STRICT_CONFIG_KEYS = (
    "model",
    "train_dataset",
    "eval_dataset",
    "num_train",
    "num_eval",
    "epochs",
    "grad_accum",
    "max_seq_len",
    "target_ratio",
    "lora_rank",
    "lora_alpha",
    "lr",
    "seed",
    "dtype",
)

METRICS = (
    ("patch_nll", "Patch NLL", "lower"),
    ("edit_line_nll", "Edit-Line NLL", "lower"),
    ("patch_tok_acc", "Patch Top-1 Acc", "higher"),
    ("edit_line_tok_acc", "Edit-Line Top-1 Acc", "higher"),
)


class MergeIntegrityError(ValueError):
    """Raised when parallel SWE-bench RFT arm JSONs violate cross-container invariants."""


# ======================================================================================
# Helpers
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
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _strict_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            fa, fb = float(a), float(b)
            return math.isfinite(fa) and math.isfinite(fb) and fa == fb
        return False
    if isinstance(a, float):
        return math.isfinite(a) and math.isfinite(b) and a == b
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(_strict_equal(a[k], b[k]) for k in a)
    return bool(a == b)


def _float_close(a: Any, b: Any, atol: float) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    fa, fb = float(a), float(b)
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return False
    return abs(fa - fb) <= atol


def _sort_arms(arms: Sequence[str]) -> list[str]:
    rank = {a: i for i, a in enumerate(CANONICAL_ARM_ORDER)}
    return sorted(arms, key=lambda a: (rank.get(a, len(CANONICAL_ARM_ORDER)), a))


def _extract_metric_series(records: Sequence[dict[str, Any]], key: str) -> list[float]:
    out: list[float] = []
    for r in records:
        v = r.get(key)
        out.append(float(v) if v is not None else float("nan"))
    return out


def _ci_mean_block(
    values: Sequence[float],
    *,
    confidence: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    ci = mean_ci(values, confidence=confidence, method="conservative", n_boot=n_boot, seed=seed, nan_policy="omit")
    return {
        "mean": round(float(ci.estimate), 6) if math.isfinite(ci.estimate) else None,
        "ci": [
            round(float(ci.lo), 6) if math.isfinite(ci.lo) else None,
            round(float(ci.hi), 6) if math.isfinite(ci.hi) else None,
        ],
        "se": round(float(ci.se), 6) if (ci.se is not None and math.isfinite(ci.se)) else None,
        "n": int(ci.n),
        "n_dropped": int(ci.n_dropped),
        "confidence": float(confidence),
    }


def _ci_paired_block(
    cand: Sequence[float],
    base: Sequence[float],
    *,
    direction: str,
    confidence: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    ci = paired_diff_ci(
        cand, base, confidence=confidence, method="conservative", n_boot=n_boot, seed=seed, nan_policy="omit"
    )
    a = np.asarray(cand, dtype=np.float64)
    b = np.asarray(base, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    n_valid = int(valid.sum())
    if n_valid > 0:
        diff = a[valid] - b[valid]
        n_cand_better = int((diff < 0.0).sum()) if direction == "lower" else int((diff > 0.0).sum())
        n_base_better = int((diff > 0.0).sum()) if direction == "lower" else int((diff < 0.0).sum())
        cand_mean = round(float(a[valid].mean()), 6)
        base_mean = round(float(b[valid].mean()), 6)
    else:
        n_cand_better = n_base_better = 0
        cand_mean = base_mean = None

    return {
        "diff_mean": round(float(ci.estimate), 6) if math.isfinite(ci.estimate) else None,
        "ci": [
            round(float(ci.lo), 6) if math.isfinite(ci.lo) else None,
            round(float(ci.hi), 6) if math.isfinite(ci.hi) else None,
        ],
        "se": round(float(ci.se), 6) if (ci.se is not None and math.isfinite(ci.se)) else None,
        "n": int(ci.n),
        "n_dropped": int(ci.n_dropped),
        "cand_mean": cand_mean,
        "base_mean": base_mean,
        "n_cand_better": n_cand_better,
        "n_base_better": n_base_better,
        "better_direction": direction,
        "confidence": float(confidence),
    }


def _validate_eval_block(
    eval_block: Any,
    expected_ids: Sequence[str],
    label: str,
    block_name: str,
) -> list[dict[str, Any]]:
    if not isinstance(eval_block, dict):
        raise MergeIntegrityError(f"{label}: missing '{block_name}' dict")
    records = eval_block.get("records")
    if not isinstance(records, list) or not records:
        raise MergeIntegrityError(f"{label}: '{block_name}.records' must be a non-empty list")
    rec_ids = [str(r.get("instance_id")) for r in records]
    if rec_ids != list(expected_ids):
        raise MergeIntegrityError(
            f"{label}: '{block_name}.records' instance_id order/values disagree with 'eval_instance_ids'"
        )
    return records


# ======================================================================================
# Core Validation, Paired Statistics & GateVerdict
# ======================================================================================


def validate_and_merge_swebench_rft(
    docs: Sequence[dict[str, Any]],
    *,
    source_labels: Optional[Sequence[str]] = None,
    require_core_arms: bool = True,
    pre_eval_atol: float = 1e-6,
    min_moved_frac: float = 0.5,
    isolation_atol: float = 0.0,
    ratio_tol: float = 0.015,
    confidence: float = 0.95,
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[dict[str, Any], GateVerdict]:
    """Validate strict cross-container integrity and merge SWE-bench RFT arm JSONs."""
    if len(docs) < 2:
        raise MergeIntegrityError(f"Expected at least 2 arm JSONs to merge; got {len(docs)}")

    labels = list(source_labels) if source_labels is not None else [f"arm_json[{i}]" for i in range(len(docs))]
    if len(labels) != len(docs):
        raise ValueError("source_labels length must match docs length")

    # 1. Validate completeness, schema, arm disjointness, and required fields.
    by_arm: dict[str, dict[str, Any]] = {}
    arm_sources: dict[str, str] = {}
    for doc, label in zip(docs, labels):
        if not isinstance(doc, dict):
            raise MergeIntegrityError(f"{label}: top-level JSON must be an object")
        if doc.get("error") is not None:
            raise MergeIntegrityError(f"{label}: contains recorded error: {doc['error']!r}")
        if doc.get("complete") is not True:
            raise MergeIntegrityError(f"{label}: incomplete run (complete={doc.get('complete')!r})")
        sv = doc.get("schema_version")
        if sv is not None and int(sv) != SCHEMA_VERSION:
            raise MergeIntegrityError(f"{label}: unsupported schema_version={sv!r} (expected {SCHEMA_VERSION})")
        arm = str(doc.get("arm", "")).strip()
        if not arm:
            raise MergeIntegrityError(f"{label}: missing non-empty 'arm' name")
        if arm in by_arm:
            raise MergeIntegrityError(
                f"Duplicate arm {arm!r} in {label} (already provided by {arm_sources[arm]})"
            )
        by_arm[arm] = doc
        arm_sources[arm] = label

    arms = _sort_arms(list(by_arm.keys()))
    if require_core_arms:
        required_arms = (DENSE_ARM, CDWB_ARM, TOKENDROP_ARM, RANDOM_ARM)
        missing = [a for a in required_arms if a not in by_arm]
        if missing:
            raise MergeIntegrityError(
                f"Missing required core arm(s): {missing}; present: {arms} "
                "(pass require_core_arms=False / --allow-partial-arms only for exploratory subsets)"
            )

    # 2. Validate shared config, initial_signature, eval_instance_ids, and pre_eval records.
    ref_arm = arms[0]
    ref_doc = by_arm[ref_arm]
    ref_label = arm_sources[ref_arm]
    ref_cfg = ref_doc.get("config")
    if not isinstance(ref_cfg, dict):
        raise MergeIntegrityError(f"{ref_label}: missing 'config' dict")

    ref_sig = ref_doc.get("initial_signature")
    if not isinstance(ref_sig, str) or not ref_sig.strip():
        raise MergeIntegrityError(f"{ref_label}: missing non-empty SHA-256 'initial_signature'")

    ref_eval_ids = ref_doc.get("eval_instance_ids")
    if not isinstance(ref_eval_ids, list) or not ref_eval_ids:
        raise MergeIntegrityError(f"{ref_label}: missing non-empty 'eval_instance_ids'")
    ref_eval_ids = [str(x) for x in ref_eval_ids]
    if len(set(ref_eval_ids)) != len(ref_eval_ids):
        raise MergeIntegrityError(f"{ref_label}: duplicate IDs found in 'eval_instance_ids'")

    ref_pre_records = _validate_eval_block(ref_doc.get("pre_eval"), ref_eval_ids, ref_label, "pre_eval")
    ref_post_records = _validate_eval_block(ref_doc.get("post_eval"), ref_eval_ids, ref_label, "post_eval")

    def _validate_post_matches_pre_meta(
        pre_recs: Sequence[dict[str, Any]],
        post_recs: Sequence[dict[str, Any]],
        lbl: str,
        arm_tag: str,
    ) -> None:
        for idx, (r_pre, r_post) in enumerate(zip(pre_recs, post_recs)):
            for exact_k in ("instance_id", "repo", "seq_len", "n_patch_tokens", "n_edit_tokens"):
                if exact_k in r_pre or exact_k in r_post:
                    if not _strict_equal(r_pre.get(exact_k), r_post.get(exact_k)):
                        raise MergeIntegrityError(
                            f"{lbl} ({arm_tag}): post_eval.records[{idx}]['{exact_k}'] mismatch vs pre_eval "
                            f"({r_post.get(exact_k)!r} vs {r_pre.get(exact_k)!r})"
                        )
            for num_k in ("patch_nll", "edit_line_nll", "patch_tok_acc", "edit_line_tok_acc"):
                is_edit_metric = num_k.startswith("edit_line_")
                for blk_tag, rec in (("pre_eval", r_pre), ("post_eval", r_post)):
                    v_num = rec.get(num_k)
                    if v_num is None:
                        if is_edit_metric and int(rec.get("n_edit_tokens", 0) or 0) == 0:
                            continue
                        raise MergeIntegrityError(
                            f"{lbl} ({arm_tag}): missing {blk_tag}.records[{idx}]['{num_k}']=None"
                        )
                    if not math.isfinite(float(v_num)):
                        raise MergeIntegrityError(
                            f"{lbl} ({arm_tag}): non-finite {blk_tag}.records[{idx}]['{num_k}']={v_num!r}"
                        )

    _validate_post_matches_pre_meta(ref_pre_records, ref_post_records, ref_label, ref_arm)
    ref_train_manifest = ref_doc.get("train_manifest_sha256") or ref_cfg.get("train_manifest_sha256")
    ref_eval_manifest = ref_doc.get("eval_manifest_sha256") or ref_cfg.get("eval_manifest_sha256")

    for arm in arms[1:]:
        doc = by_arm[arm]
        label = arm_sources[arm]

        cfg = doc.get("config")
        if not isinstance(cfg, dict):
            raise MergeIntegrityError(f"{label}: missing 'config' dict")
        for key in STRICT_CONFIG_KEYS:
            if key in ref_cfg or key in cfg:
                va, vb = ref_cfg.get(key), cfg.get(key)
                if not _strict_equal(va, vb):
                    raise MergeIntegrityError(
                        f"{label} ({arm}): config['{key}'] mismatch ({vb!r} vs {va!r} in {ref_label})"
                    )

        tm = doc.get("train_manifest_sha256") or cfg.get("train_manifest_sha256")
        if ref_train_manifest is not None or tm is not None:
            if tm != ref_train_manifest:
                raise MergeIntegrityError(
                    f"{label} ({arm}): train_manifest_sha256 mismatch ({tm!r} vs {ref_train_manifest!r})"
                )
        em = doc.get("eval_manifest_sha256") or cfg.get("eval_manifest_sha256")
        if ref_eval_manifest is not None or em is not None:
            if em != ref_eval_manifest:
                raise MergeIntegrityError(
                    f"{label} ({arm}): eval_manifest_sha256 mismatch ({em!r} vs {ref_eval_manifest!r})"
                )

        sig = doc.get("initial_signature")
        if not isinstance(sig, str) or not sig.strip():
            raise MergeIntegrityError(f"{label} ({arm}): missing non-empty 'initial_signature'")
        if sig != ref_sig:
            raise MergeIntegrityError(
                f"{label} ({arm}): initial_signature mismatch ({sig!r} vs {ref_sig!r} in {ref_label})"
            )

        eids = doc.get("eval_instance_ids")
        if not isinstance(eids, list) or [str(x) for x in eids] != ref_eval_ids:
            raise MergeIntegrityError(
                f"{label} ({arm}): eval_instance_ids mismatch vs {ref_label}"
            )

        pre_recs = _validate_eval_block(doc.get("pre_eval"), ref_eval_ids, label, "pre_eval")
        post_recs = _validate_eval_block(doc.get("post_eval"), ref_eval_ids, label, "post_eval")
        _validate_post_matches_pre_meta(pre_recs, post_recs, label, arm)

        # Cross-check pre_eval records match within pre_eval_atol (1e-6).
        for idx, (r_ref, r_cur) in enumerate(zip(ref_pre_records, pre_recs)):
            for exact_k in ("instance_id", "repo", "seq_len", "n_patch_tokens", "n_edit_tokens"):
                if exact_k in r_ref or exact_k in r_cur:
                    if not _strict_equal(r_ref.get(exact_k), r_cur.get(exact_k)):
                        raise MergeIntegrityError(
                            f"{label} ({arm}): pre_eval.records[{idx}]['{exact_k}'] mismatch "
                            f"({r_cur.get(exact_k)!r} vs {r_ref.get(exact_k)!r})"
                        )
            for num_k in ("patch_nll", "edit_line_nll", "patch_tok_acc", "edit_line_tok_acc"):
                if not _float_close(r_ref.get(num_k), r_cur.get(num_k), pre_eval_atol):
                    raise MergeIntegrityError(
                        f"{label} ({arm}): pre_eval.records[{idx}]['{num_k}'] mismatch "
                        f"({r_cur.get(num_k)!r} vs {r_ref.get(num_k)!r}, atol={pre_eval_atol:g})"
                    )

    # 3. Extract per-PR metric vectors for pre_eval and every arm's post_eval.
    pre_series: dict[str, list[float]] = {
        m_key: _extract_metric_series(ref_pre_records, m_key) for m_key, _, _ in METRICS
    }
    pre_summary: dict[str, Any] = {
        m_key: _ci_mean_block(pre_series[m_key], confidence=confidence, n_boot=n_boot, seed=seed)
        for m_key, _, _ in METRICS
    }
    pre_mean_nll = pre_summary["patch_nll"]["mean"]
    pre_summary["patch_ppl"] = round(math.exp(pre_mean_nll), 4) if (pre_mean_nll is not None and pre_mean_nll < 50.0) else None

    post_series: dict[str, dict[str, list[float]]] = {}
    arm_summaries: dict[str, dict[str, Any]] = {}
    post_minus_pre: dict[str, dict[str, Any]] = {}

    for arm_idx, arm in enumerate(arms):
        doc = by_arm[arm]
        recs = doc["post_eval"]["records"]
        post_series[arm] = {m_key: _extract_metric_series(recs, m_key) for m_key, _, _ in METRICS}

        m_blocks: dict[str, Any] = {}
        imp_blocks: dict[str, Any] = {}
        for m_idx, (m_key, _, direction) in enumerate(METRICS):
            s_seed = int(seed) + arm_idx * 31 + m_idx
            m_blocks[m_key] = _ci_mean_block(
                post_series[arm][m_key], confidence=confidence, n_boot=n_boot, seed=s_seed
            )
            imp_blocks[m_key] = _ci_paired_block(
                post_series[arm][m_key],
                pre_series[m_key],
                direction=direction,
                confidence=confidence,
                n_boot=n_boot,
                seed=s_seed + 1000,
            )

        mean_nll = m_blocks["patch_nll"]["mean"]
        m_blocks["patch_ppl"] = round(math.exp(mean_nll), 4) if (mean_nll is not None and mean_nll < 50.0) else None
        post_minus_pre[arm] = imp_blocks

        ts = doc.get("train_stats", {})
        arm_summaries[arm] = {
            "source_file": arm_sources[arm],
            "trainable_float32": bool(doc.get("trainable_float32")),
            "first_step_moved_frac": doc.get("first_step_moved_frac"),
            "max_inactive_hidden_grad": doc.get("max_inactive_hidden_grad"),
            "mean_active_ratio": doc.get("mean_active_ratio"),
            "kv_storage": doc.get("config", {}).get("kv_storage"),
            "environment": copy.deepcopy(doc.get("environment")),
            "train_stats": copy.deepcopy(ts),
            "post_eval": m_blocks,
            "post_minus_pre": imp_blocks,
            "step_history": copy.deepcopy(doc.get("step_history", [])),
        }

    # 4. Efficiency summary relative to dense_full_ckpt.
    dense_ts = by_arm[DENSE_ARM].get("train_stats", {}) if DENSE_ARM in by_arm else None
    dense_wall = float(dense_ts["total_train_wall_sec"]) if (dense_ts and dense_ts.get("total_train_wall_sec")) else None
    dense_fbo = float(dense_ts["fwd_bwd_opt_sec"]) if (dense_ts and dense_ts.get("fwd_bwd_opt_sec")) else None
    dense_vram = float(dense_ts["peak_cuda_mb"]) if (dense_ts and dense_ts.get("peak_cuda_mb") is not None) else None

    efficiency: dict[str, dict[str, Any]] = {}
    for arm in arms:
        ts = by_arm[arm].get("train_stats", {})
        wall = float(ts["total_train_wall_sec"]) if ts.get("total_train_wall_sec") is not None else None
        sel = float(ts["select_sec"]) if ts.get("select_sec") is not None else None
        fbo = float(ts["fwd_bwd_opt_sec"]) if ts.get("fwd_bwd_opt_sec") is not None else None
        vram = float(ts["peak_cuda_mb"]) if ts.get("peak_cuda_mb") is not None else None

        e2e_sp = (dense_wall / wall) if (dense_wall and wall and wall > 0.0) else None
        fbo_sp = (dense_fbo / fbo) if (dense_fbo and fbo and fbo > 0.0) else None
        sel_frac = (sel / wall) if (sel is not None and wall and wall > 0.0) else None
        vram_save_mb = (dense_vram - vram) if (dense_vram is not None and vram is not None) else None
        vram_save_pct = (
            (100.0 * vram_save_mb / dense_vram)
            if (vram_save_mb is not None and dense_vram is not None and dense_vram > 0.0)
            else None
        )
        efficiency[arm] = {
            "total_train_wall_sec": round(wall, 3) if wall is not None else None,
            "select_sec": round(sel, 3) if sel is not None else None,
            "fwd_bwd_opt_sec": round(fbo, 3) if fbo is not None else None,
            "selection_overhead_frac": round(sel_frac, 4) if sel_frac is not None else None,
            "end_to_end_speedup": round(e2e_sp, 4) if e2e_sp is not None else None,
            "fwd_bwd_opt_speedup": round(fbo_sp, 4) if fbo_sp is not None else None,
            "peak_cuda_mb": round(vram, 2) if vram is not None else None,
            "vram_savings_mb": round(vram_save_mb, 2) if vram_save_mb is not None else None,
            "vram_savings_pct": round(vram_save_pct, 2) if vram_save_pct is not None else None,
        }

    # 5. Paired arm-vs-arm comparisons across all held-out PRs.
    pair_specs = [
        (CDWB_ARM, DENSE_ARM),
        (CDWB_ARM, TOKENDROP_ARM),
        (CDWB_ARM, RANDOM_ARM),
        (TOKENDROP_ARM, DENSE_ARM),
        (RANDOM_ARM, DENSE_ARM),
        (TOKENDROP_ARM, RANDOM_ARM),
        (CDWB_ARM, "cdwb_1hop_u_ckpt"),
        ("cdwb_1hop_u_ckpt", DENSE_ARM),
        ("cdwb_1hop_u_ckpt", TOKENDROP_ARM),
        ("cdwb_1hop_u_ckpt", RANDOM_ARM),
    ]
    comparisons: dict[str, dict[str, Any]] = {}
    for p_idx, (cand, base) in enumerate(pair_specs):
        if cand not in by_arm or base not in by_arm:
            continue
        key = f"{cand}_minus_{base}"
        comparisons[key] = {}
        for m_idx, (m_key, _, direction) in enumerate(METRICS):
            comparisons[key][m_key] = _ci_paired_block(
                post_series[cand][m_key],
                post_series[base][m_key],
                direction=direction,
                confidence=confidence,
                n_boot=n_boot,
                seed=int(seed) + 5000 + p_idx * 37 + m_idx,
            )

    # Compute fraction of dense's Patch NLL / Edit-Line NLL gain recovered by each sparse arm.
    gain_recovery: dict[str, dict[str, Optional[float]]] = {}
    if DENSE_ARM in by_arm:
        dense_patch_gain = -(post_minus_pre[DENSE_ARM]["patch_nll"]["diff_mean"] or 0.0)
        dense_edit_gain = -(post_minus_pre[DENSE_ARM]["edit_line_nll"]["diff_mean"] or 0.0)
        for arm in arms:
            arm_patch_gain = -(post_minus_pre[arm]["patch_nll"]["diff_mean"] or 0.0)
            arm_edit_gain = -(post_minus_pre[arm]["edit_line_nll"]["diff_mean"] or 0.0)
            gain_recovery[arm] = {
                "patch_nll_gain_recovery_pct": (
                    round(100.0 * arm_patch_gain / dense_patch_gain, 2) if dense_patch_gain > 1e-9 else None
                ),
                "edit_line_nll_gain_recovery_pct": (
                    round(100.0 * arm_edit_gain / dense_edit_gain, 2) if dense_edit_gain > 1e-9 else None
                ),
            }

    # 6. Formal GateVerdict.
    v = GateVerdict(GATE_NAME)
    sparse_arms = [a for a in arms if a != DENSE_ARM]
    target_ratio = float(ref_cfg.get("target_ratio", 0.20))

    # Precondition 1: float32 trainable parameters
    all_f32 = all(bool(by_arm[a].get("trainable_float32")) for a in arms)
    v.add_precondition(
        "all trainable parameters are float32",
        all_f32,
        ", ".join(f"{a}={by_arm[a].get('trainable_float32')}" for a in arms),
    )

    # Precondition 2: identical initial weights
    v.add_precondition(
        "all arms started from identical weights (SHA-256 initial_signature)",
        True,
        f"verified identical SHA-256 signature ({ref_sig[:16]}...) across {len(arms)} arm(s)",
    )

    # Precondition 3: weights moved on step 1
    moved_vals = {a: by_arm[a].get("first_step_moved_frac") for a in arms}
    moved_ok = all(val is not None and float(val) >= float(min_moved_frac) for val in moved_vals.values())
    v.add_precondition(
        f"optimizer moved trainable weights on step 1 (>= {min_moved_frac:g})",
        moved_ok,
        ", ".join(
            f"{a}={'n/a' if val is None else f'{float(val):.3f}'}" for a, val in moved_vals.items()
        ),
    )

    # Precondition 4: exact detach isolation on sparse arms
    if sparse_arms:
        iso_vals = {a: by_arm[a].get("max_inactive_hidden_grad") for a in sparse_arms}
        iso_ok = all(
            val is not None and math.isfinite(float(val)) and float(val) <= float(isolation_atol)
            for val in iso_vals.values()
        )
        v.add_precondition(
            f"exact detach isolation on all sparse arms (max_inactive_hidden_grad <= {isolation_atol:g})",
            iso_ok,
            ", ".join(
                f"{a}={'None' if val is None else f'{float(val):.2e}'}" for a, val in iso_vals.items()
            ),
        )
    else:
        v.add_precondition(
            f"exact detach isolation on all sparse arms (max_inactive_hidden_grad <= {isolation_atol:g})",
            None,
            "no sparse arms present",
        )

    # Precondition 5: matched active ratio rho across sparse arms
    if sparse_arms:
        rho_vals = {a: by_arm[a].get("mean_active_ratio") for a in sparse_arms}
        rho_ok = all(
            val is not None and abs(float(val) - target_ratio) <= float(ratio_tol)
            for val in rho_vals.values()
        )
        v.add_precondition(
            f"all sparse arms matched to target active ratio rho={target_ratio:g} (tol={ratio_tol:g})",
            rho_ok,
            ", ".join(
                f"{a}={'n/a' if val is None else f'{float(val):.4f}'}" for a, val in rho_vals.items()
            ),
        )
    else:
        v.add_precondition(
            f"all sparse arms matched to target active ratio rho={target_ratio:g} (tol={ratio_tol:g})",
            None,
            "no sparse arms present",
        )

    # Precondition 6: dense_full_ckpt significantly improved held-out Patch NLL over pre_eval (95% CI < 0)
    if DENSE_ARM in by_arm:
        d_imp = post_minus_pre[DENSE_ARM]["patch_nll"]
        d_lo, d_hi = d_imp["ci"]
        dense_learned = bool(d_hi is not None and float(d_hi) < 0.0)
        v.add_precondition(
            f"{DENSE_ARM} significantly improved held-out Patch NLL over pre_eval ({int(round(confidence * 100))}% CI < 0)",
            dense_learned,
            f"paired diff {d_imp['diff_mean']:+.4f} [{d_lo:+.4f}, {d_hi:+.4f}] "
            f"(pre {d_imp['base_mean']:.4f} -> dense {d_imp['cand_mean']:.4f}, n={d_imp['n']})"
            if (d_imp["diff_mean"] is not None and d_lo is not None and d_hi is not None)
            else f"insufficient finite pairs (n={d_imp['n']})",
        )
    else:
        v.add_precondition(
            f"{DENSE_ARM} significantly improved held-out Patch NLL over pre_eval ({int(round(confidence * 100))}% CI < 0)",
            None,
            f"{DENSE_ARM} arm not present",
        )

    # Criteria: cdwb_nested_u_ckpt significantly beats tokendrop_global_u_ckpt and random_u_u_ckpt
    # on held-out Patch NLL and Edit-Line NLL (lower NLL is better -> PASS iff CI upper bound < 0).
    for baseline_arm in (TOKENDROP_ARM, RANDOM_ARM):
        ckey = f"{CDWB_ARM}_minus_{baseline_arm}"
        if ckey not in comparisons:
            continue
        for m_key, m_label in (("patch_nll", "Patch NLL"), ("edit_line_nll", "Edit-Line NLL")):
            blk = comparisons[ckey][m_key]
            cname = f"{CDWB_ARM} beats {baseline_arm} on held-out {m_label} (lower is better)"
            dm = blk["diff_mean"]
            lo, hi = blk["ci"]
            if dm is None or lo is None or hi is None:
                v.add_criterion(cname, INCONCLUSIVE, detail=f"insufficient finite pairs (n={blk['n']})")
                continue
            status = PASS if hi < 0.0 else (FAIL if lo > 0.0 else INCONCLUSIVE)
            v.add_criterion(
                cname,
                status,
                value=dm,
                ci=(lo, hi),
                threshold=0.0,
                confidence=confidence,
                detail=(
                    f"paired diff {dm:+.4f} [{lo:+.4f}, {hi:+.4f}] "
                    f"(cdwb {blk['cand_mean']:.4f} vs {baseline_arm} {blk['base_mean']:.4f}, "
                    f"wins {blk['n_cand_better']}/{blk['n']})"
                ),
            )

    # Informative notes: exact paired gap vs dense_full_ckpt, efficiency/VRAM, and repo diversity.
    if f"{CDWB_ARM}_minus_{DENSE_ARM}" in comparisons:
        cd_patch = comparisons[f"{CDWB_ARM}_minus_{DENSE_ARM}"]["patch_nll"]
        cd_edit = comparisons[f"{CDWB_ARM}_minus_{DENSE_ARM}"]["edit_line_nll"]
        cd_pacc = comparisons[f"{CDWB_ARM}_minus_{DENSE_ARM}"]["patch_tok_acc"]
        cd_acc = comparisons[f"{CDWB_ARM}_minus_{DENSE_ARM}"]["edit_line_tok_acc"]
        rec_p = gain_recovery.get(CDWB_ARM, {}).get("patch_nll_gain_recovery_pct")
        rec_e = gain_recovery.get(CDWB_ARM, {}).get("edit_line_nll_gain_recovery_pct")
        if cd_patch["diff_mean"] is not None and cd_patch["ci"][0] is not None:
            v.add_note(
                f"Comparison vs {DENSE_ARM} ({CDWB_ARM} - {DENSE_ARM}): "
                f"Patch NLL {cd_patch['diff_mean']:+.4f} [{cd_patch['ci'][0]:+.4f}, {cd_patch['ci'][1]:+.4f}]"
                + (f" ({rec_p:.1f}% of dense gain recovered)" if rec_p is not None else "")
                + (
                    f"; Edit-Line NLL {cd_edit['diff_mean']:+.4f} [{cd_edit['ci'][0]:+.4f}, {cd_edit['ci'][1]:+.4f}]"
                    + (f" ({rec_e:.1f}% recovered)" if rec_e is not None else "")
                    if (cd_edit["diff_mean"] is not None and cd_edit["ci"][0] is not None)
                    else ""
                )
                + (
                    f"; Patch Acc {100.0 * cd_pacc['diff_mean']:+.3f}pp "
                    f"[{100.0 * cd_pacc['ci'][0]:+.3f}, {100.0 * cd_pacc['ci'][1]:+.3f}]"
                    if (cd_pacc["diff_mean"] is not None and cd_pacc["ci"][0] is not None)
                    else ""
                )
                + (
                    f"; Edit-Line Acc {100.0 * cd_acc['diff_mean']:+.2f}pp "
                    f"[{100.0 * cd_acc['ci'][0]:+.2f}, {100.0 * cd_acc['ci'][1]:+.2f}]"
                    if (cd_acc["diff_mean"] is not None and cd_acc["ci"][0] is not None)
                    else ""
                )
                + "."
            )
    if CDWB_ARM in efficiency and efficiency[CDWB_ARM]["end_to_end_speedup"] is not None:
        ef = efficiency[CDWB_ARM]
        vram_txt = (
            f", VRAM {ef['peak_cuda_mb'] / 1024.0:.2f} GiB ({ef['vram_savings_mb']:+.0f} MiB saved vs dense)"
            if (ef["peak_cuda_mb"] is not None and ef["peak_cuda_mb"] > 0.0 and ef["vram_savings_mb"] is not None)
            else ""
        )
        v.add_note(
            f"End-to-end efficiency ({CDWB_ARM} vs {DENSE_ARM}): "
            f"{ef['end_to_end_speedup']:.2f}x wall-clock speedup "
            f"({ef['fwd_bwd_opt_speedup']:.2f}x fwd+bwd+opt, "
            f"selection={100.0 * (ef['selection_overhead_frac'] or 0.0):.1f}% of wall time{vram_txt})."
        )

    eval_repos = sorted({str(r.get("repo", "unknown")) for r in ref_pre_records})
    v.add_note(f"Held-out evaluation covers {len(ref_eval_ids)} real SWE-bench PRs across {len(eval_repos)} repo(s).")

    merged = {
        "schema_version": SCHEMA_VERSION,
        "gate": GATE_NAME,
        "complete": True,
        "config": copy.deepcopy(ref_cfg),
        "initial_signature": ref_sig,
        "arms": arms,
        "eval_instance_ids": ref_eval_ids,
        "eval_repos": eval_repos,
        "n_eval": len(ref_eval_ids),
        "pre_eval": pre_summary,
        "arms_summary": arm_summaries,
        "efficiency": efficiency,
        "gain_recovery": gain_recovery,
        "comparisons": comparisons,
        "verdict": v.to_dict(),
        "merge_integrity": {
            "n_source_files": len(docs),
            "source_files": {arm: arm_sources[arm] for arm in arms},
            "verified_complete": True,
            "verified_config": True,
            "verified_initial_signature": True,
            "verified_eval_instance_ids": True,
            "verified_pre_eval_records": True,
            "pre_eval_atol": float(pre_eval_atol),
        },
    }
    return merged, v


# ======================================================================================
# Markdown Report Generator
# ======================================================================================


def _fmt_num(val: Any, digits: int = 4, suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "n/a"
    return f"{float(val):.{digits}f}{suffix}"


def _fmt_ci(blk: dict[str, Any], *, scale: float = 1.0, digits: int = 4, unit: str = "") -> str:
    dm = blk.get("diff_mean")
    lo, hi = blk.get("ci", [None, None])
    if dm is None:
        return "n/a"
    if lo is None or hi is None:
        return f"{scale * dm:+.{digits}f}{unit}"
    return f"{scale * dm:+.{digits}f}{unit} [{scale * lo:+.{digits}f}, {scale * hi:+.{digits}f}]"


def format_markdown_summary(merged: dict[str, Any], verdict: GateVerdict) -> str:
    cfg = merged["config"]
    lines: list[str] = [
        f"# {GATE_NAME}",
        "",
        f"- **Verdict:** `{verdict.status}` ({verdict.reason})",
        f"- **Model:** `{cfg.get('model')}` (LoRA r={cfg.get('lora_rank')}, alpha={cfg.get('lora_alpha')}, lr={cfg.get('lr')}, epochs={cfg.get('epochs')}, grad_accum={cfg.get('grad_accum')}, max_seq_len={cfg.get('max_seq_len')}, target_ratio={cfg.get('target_ratio')})",
        f"- **Datasets:** train=`{cfg.get('train_dataset')}` (n={cfg.get('num_train')}) -> held-out eval=`{cfg.get('eval_dataset')}` (n={merged['n_eval']} PRs across {len(merged['eval_repos'])} repos)",
        f"- **Provenance:** identical SHA-256 `initial_signature` (`{merged['initial_signature'][:16]}...`), identical `eval_instance_ids` & `pre_eval` verified across {len(merged['arms'])} containers.",
        "",
        "## Held-Out Performance & End-to-End Efficiency",
        "",
        "| Arm | Active Ratio | Patch NLL ↓ | Patch PPL ↓ | Edit-Line NLL ↓ | Patch Acc ↑ | Edit Acc ↑ | Wall (min) | E2E Speedup | Fwd/Bwd Speedup | Peak VRAM (GiB) | MaxInactG |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    pe = merged["pre_eval"]
    lines.append(
        f"| `pre_eval` | — | {_fmt_num(pe['patch_nll']['mean'])} | {_fmt_num(pe['patch_ppl'], 2)} | "
        f"{_fmt_num(pe['edit_line_nll']['mean'])} | {_fmt_num(100.0 * pe['patch_tok_acc']['mean'] if pe['patch_tok_acc']['mean'] is not None else None, 2, '%')} | "
        f"{_fmt_num(100.0 * pe['edit_line_tok_acc']['mean'] if pe['edit_line_tok_acc']['mean'] is not None else None, 2, '%')} | "
        f"— | — | — | — | — |"
    )

    for arm in merged["arms"]:
        asum = merged["arms_summary"][arm]
        ev = asum["post_eval"]
        ef = merged["efficiency"][arm]
        wall_min = (ef["total_train_wall_sec"] / 60.0) if ef["total_train_wall_sec"] is not None else None
        vram_gb = (ef["peak_cuda_mb"] / 1024.0) if (ef["peak_cuda_mb"] is not None and ef["peak_cuda_mb"] > 0.0) else None
        inact = asum["max_inactive_hidden_grad"]
        inact_s = "—" if inact is None else f"{float(inact):.1e}"
        lines.append(
            f"| `{arm}` | {_fmt_num(asum['mean_active_ratio'], 3)} | "
            f"{_fmt_num(ev['patch_nll']['mean'])} | {_fmt_num(ev['patch_ppl'], 2)} | "
            f"{_fmt_num(ev['edit_line_nll']['mean'])} | "
            f"{_fmt_num(100.0 * ev['patch_tok_acc']['mean'] if ev['patch_tok_acc']['mean'] is not None else None, 2, '%')} | "
            f"{_fmt_num(100.0 * ev['edit_line_tok_acc']['mean'] if ev['edit_line_tok_acc']['mean'] is not None else None, 2, '%')} | "
            f"{_fmt_num(wall_min, 2)} | {_fmt_num(ef['end_to_end_speedup'], 2, 'x')} | "
            f"{_fmt_num(ef['fwd_bwd_opt_speedup'], 2, 'x')} | {_fmt_num(vram_gb, 2)} | {inact_s} |"
        )

    lines.extend([
        "",
        "## Paired Arm Comparisons (95% Conservative Bootstrap/t Envelope CIs over Held-Out PRs)",
        "",
        "| Comparison (A - B) | Patch NLL Δ (↓ better) | Edit-Line NLL Δ (↓ better) | Patch Acc Δ (↑ better) | Edit-Line Acc Δ (↑ better) | Patch NLL Wins |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for cname, blk in merged["comparisons"].items():
        pn = blk["patch_nll"]
        en = blk["edit_line_nll"]
        pa = blk["patch_tok_acc"]
        ea = blk["edit_line_tok_acc"]
        wins = f"{pn['n_cand_better']}/{pn['n']}" if pn["n"] > 0 else "n/a"
        lines.append(
            f"| `{cname}` | {_fmt_ci(pn, digits=4)} | {_fmt_ci(en, digits=4)} | "
            f"{_fmt_ci(pa, scale=100.0, digits=3, unit='pp')} | "
            f"{_fmt_ci(ea, scale=100.0, digits=2, unit='pp')} | {wins} |"
        )

    lines.extend([
        "",
        "## Gate Verdict",
        "",
        "```text",
        verdict.format(),
        "```",
        "",
    ])
    return "\n".join(lines)


# ======================================================================================
# 3-Panel Plotter
# ======================================================================================


_ARM_STYLES: dict[str, tuple[str, str, str]] = {
    DENSE_ARM: ("Dense Full-Ckpt", "#1F4E79", "o"),
    CDWB_ARM: ("CDWB Nested U-Ckpt", "#009E73", "s"),
    "cdwb_1hop_u_ckpt": ("CDWB 1-Hop U-Ckpt", "#56B4E9", "P"),
    TOKENDROP_ARM: ("Global ResNorm Proxy", "#E69F00", "D"),
    RANDOM_ARM: ("Random-U", "#CC79A7", "^"),
}


def _arm_style(arm: str) -> tuple[str, str, str]:
    return _ARM_STYLES.get(arm, (arm, "#888888", "v"))


def plot_swebench_rft(merged: dict[str, Any], out_path: Path) -> Path:
    """Render 3-panel summary figure (`swebench_rft_results.png`).

    Panel (a): Training loss vs true elapsed wall-clock time (minutes) across all arms.
    Panel (b): Held-out SWE-bench Lite Patch NLL & Edit-Line NLL (`Pre-Eval` + all arms) with 95% CIs.
    Panel (c): End-to-End Wall-Clock Time (Selection vs Fwd/Bwd/Opt) + Speedup & Peak CUDA VRAM.
    """
    arms = list(merged["arms"])
    if not arms:
        raise ValueError("No arms available to plot.")

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, (ax_loss, ax_nll, ax_eff) = plt.subplots(1, 3, figsize=(17.6, 5.3))

    # ---- Panel (a): Training loss vs elapsed wall-clock time (minutes) ----
    plotted_loss = False
    for arm in arms:
        label, color, marker = _arm_style(arm)
        hist = merged["arms_summary"][arm].get("step_history", [])
        if not hist:
            continue
        ts_min = [float(h["wall_sec"]) / 60.0 for h in hist if h.get("wall_sec") is not None and h.get("loss") is not None]
        losses = [float(h["loss"]) for h in hist if h.get("wall_sec") is not None and h.get("loss") is not None]
        if not ts_min:
            continue
        # Smooth with a centered/causal 9-step rolling mean when long enough so curves are readable.
        if len(losses) >= 12:
            win = 9
            smooth = [
                float(np.mean(losses[max(0, i - win + 1) : i + 1]))
                for i in range(len(losses))
            ]
            ax_loss.plot(ts_min, losses, color=color, linewidth=0.7, alpha=0.18)
            y_plot = smooth
        else:
            y_plot = losses
        mark_every = max(1, len(ts_min) // 10)
        ax_loss.plot(
            ts_min,
            y_plot,
            label=label,
            color=color,
            marker=marker,
            markevery=mark_every,
            markersize=4.5,
            linewidth=2.1,
        )
        plotted_loss = True

    ax_loss.set_xlabel("Elapsed Training Wall-Clock Time (min)")
    ax_loss.set_ylabel("Training Patch Loss (9-step MA NLL)")
    ax_loss.set_title("(a) Training Loss vs True Wall-Clock Time")
    ax_loss.grid(True, alpha=0.25)
    if plotted_loss:
        ax_loss.legend(loc="upper right", frameon=True, framealpha=0.92)

    # ---- Panel (b): Held-out Patch NLL & Edit-Line NLL (`Pre-Eval` + all arms) with 95% CIs ----
    x_labels = ["Pre-Eval"] + [_arm_style(a)[0].replace(" ", "\n", 1) for a in arms]
    blocks = [merged["pre_eval"]] + [merged["arms_summary"][a]["post_eval"] for a in arms]
    p_means, p_lo, p_hi = [], [], []
    e_means, e_lo, e_hi = [], [], []
    for blk in blocks:
        pm = blk["patch_nll"]["mean"] or 0.0
        pl, ph = blk["patch_nll"]["ci"]
        p_means.append(pm)
        p_lo.append(max(0.0, pm - (pl if pl is not None else pm)))
        p_hi.append(max(0.0, (ph if ph is not None else pm) - pm))

        em = blk["edit_line_nll"]["mean"] if blk["edit_line_nll"]["mean"] is not None else 0.0
        el, eh = blk["edit_line_nll"]["ci"]
        e_means.append(em)
        e_lo.append(max(0.0, em - (el if el is not None else em)))
        e_hi.append(max(0.0, (eh if eh is not None else em) - em))

    x = np.arange(len(x_labels))
    w = 0.36
    bar_cols = ["#7F7F7F"] + [_arm_style(a)[1] for a in arms]
    bars_p = ax_nll.bar(
        x - w / 2, p_means, width=w, yerr=[p_lo, p_hi], capsize=3.5,
        color=bar_cols, alpha=0.92, label="Patch NLL (solid)", error_kw={"elinewidth": 1.1},
    )
    bars_e = ax_nll.bar(
        x + w / 2, e_means, width=w, yerr=[e_lo, e_hi], capsize=3.5,
        color=bar_cols, alpha=0.45, edgecolor=bar_cols, linewidth=1.2, hatch="//",
        label="Edit-Line NLL (hatched)", error_kw={"elinewidth": 1.1},
    )
    ax_nll.axhline(p_means[0], color="#7F7F7F", linestyle="--", linewidth=0.9, alpha=0.6)
    if DENSE_ARM in arms:
        d_idx = 1 + arms.index(DENSE_ARM)
        ax_nll.axhline(p_means[d_idx], color=_arm_style(DENSE_ARM)[1], linestyle=":", linewidth=1.0, alpha=0.7)

    for bar, m_v, hi_v in zip(bars_p, p_means, p_hi):
        ax_nll.text(
            bar.get_x() + bar.get_width() / 2.0,
            m_v + hi_v + 0.015 * max(max(p_means + e_means, default=1.0), 1e-3),
            f"{m_v:.3f}",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold",
        )

    # Paired delta callout box (exact 95% paired CIs, lower is better).
    comps = merged.get("comparisons", {})
    delta_lines: list[str] = []
    for ckey, short in (
        (f"{CDWB_ARM}_minus_{DENSE_ARM}", "CDWB-Dense"),
        (f"{CDWB_ARM}_minus_{TOKENDROP_ARM}", "CDWB-ResNorm"),
        (f"{CDWB_ARM}_minus_{RANDOM_ARM}", "CDWB-RandU"),
    ):
        if ckey in comps:
            pn = comps[ckey]["patch_nll"]
            en = comps[ckey]["edit_line_nll"]
            if pn["diff_mean"] is not None:
                p_txt = _fmt_ci(pn, digits=3)
                e_txt = _fmt_ci(en, digits=3) if en["diff_mean"] is not None else "n/a"
                delta_lines.append(f"{short}: P {p_txt} | E {e_txt}")

    max_nll_top = max(
        [m + h for m, h in zip(p_means + e_means, p_hi + e_hi)],
        default=1.0,
    )
    ax_nll.set_xticks(x)
    ax_nll.set_xticklabels(x_labels, fontsize=8.0)
    ax_nll.set_ylabel("Held-Out Cross-Entropy NLL (↓ better)")
    ax_nll.set_title(f"(b) Held-Out SWE-bench Lite NLL (n={merged['n_eval']} PRs)")
    ax_nll.set_ylim(0.0, max_nll_top * (1.38 + 0.08 * len(delta_lines)))
    ax_nll.grid(True, axis="y", alpha=0.25)
    ax_nll.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.94)
    if delta_lines:
        ax_nll.text(
            0.02, 0.98,
            "Paired 95% CIs (↓ better):\n" + "\n".join(delta_lines),
            transform=ax_nll.transAxes, ha="left", va="top", fontsize=6.9, family="monospace",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F7F9FB", "edgecolor": "#CCCCCC", "alpha": 0.95},
        )

    # ---- Panel (c): End-to-End Wall-Clock Time (Selection vs Fwd/Bwd/Opt) & Peak CUDA VRAM ----
    eff = merged["efficiency"]
    raw_walls = [eff[a]["total_train_wall_sec"] or 0.0 for a in arms]
    use_minutes = max(raw_walls, default=0.0) >= 120.0
    t_div = 60.0 if use_minutes else 1.0
    t_unit = "min" if use_minutes else "s"

    sel_vals = [(eff[a]["select_sec"] or 0.0) / t_div for a in arms]
    fbo_vals = [
        (
            eff[a]["fwd_bwd_opt_sec"]
            if eff[a]["fwd_bwd_opt_sec"] is not None
            else max(0.0, (eff[a]["total_train_wall_sec"] or 0.0) - (eff[a]["select_sec"] or 0.0))
        ) / t_div
        for a in arms
    ]
    other_vals = [
        max(0.0, ((eff[a]["total_train_wall_sec"] or 0.0) / t_div) - (s + f))
        for a, s, f in zip(arms, sel_vals, fbo_vals)
    ]
    tot_vals = [f + s + o for f, s, o in zip(fbo_vals, sel_vals, other_vals)]

    xc = np.arange(len(arms))
    c_cols = [_arm_style(a)[1] for a in arms]
    ax_eff.bar(xc, fbo_vals, width=0.52, color=c_cols, alpha=0.90, label="Fwd + Bwd + Opt")
    ax_eff.bar(
        xc, sel_vals, width=0.52, bottom=fbo_vals, color="#D55E00", alpha=0.80, hatch="///",
        label="Active-Set Selection",
    )
    if any(o > 0.01 * max(tot_vals, default=1.0) for o in other_vals):
        ax_eff.bar(
            xc, other_vals, width=0.52, bottom=[f + s for f, s in zip(fbo_vals, sel_vals)],
            color="#BBBBBB", alpha=0.75, label="Other Overhead",
        )
    max_tot = max(tot_vals, default=1.0)
    for xi, tot_v, arm in zip(xc, tot_vals, arms):
        sp = eff[arm]["end_to_end_speedup"]
        sp_txt = f"\n({sp:.2f}x)" if sp is not None else ""
        ax_eff.text(
            xi, tot_v + 0.025 * max(max_tot, 1e-3),
            f"{tot_v:.1f}{t_unit}{sp_txt}",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold",
        )

    ax_eff.set_xticks(xc)
    ax_eff.set_xticklabels([_arm_style(a)[0].replace(" ", "\n", 1) for a in arms], fontsize=8.0)
    ax_eff.set_ylabel(f"Total Training Wall-Clock Time ({t_unit})")
    ax_eff.set_ylim(0.0, max(max_tot * 1.55, 1e-3))
    ax_eff.grid(True, axis="y", alpha=0.25)

    vram_gbs = [
        (eff[a]["peak_cuda_mb"] / 1024.0) if (eff[a]["peak_cuda_mb"] is not None and eff[a]["peak_cuda_mb"] > 0.0) else None
        for a in arms
    ]
    if any(v is not None for v in vram_gbs):
        ax_vram = ax_eff.twinx()
        ax_vram.spines["top"].set_visible(False)
        vx = [xi for xi, v in zip(xc, vram_gbs) if v is not None]
        vy = [v for v in vram_gbs if v is not None]
        ax_vram.plot(vx, vy, color="#222222", marker="D", markersize=6.0, linewidth=1.6, linestyle="--", label="Peak CUDA VRAM (GiB)")
        for xi, v in zip(vx, vy):
            ax_vram.annotate(
                f"{v:.1f} GiB",
                (xi, v),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=7.6,
                color="#222222",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.90},
            )
        ax_vram.set_ylabel("Peak CUDA VRAM (GiB)", color="#222222")
        ax_vram.set_ylim(0.0, max(vy) * 1.32)
        h1, l1 = ax_eff.get_legend_handles_labels()
        h2, l2 = ax_vram.get_legend_handles_labels()
        ax_eff.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.4, frameon=True, framealpha=0.94)
        ax_eff.set_title("(c) End-to-End Speedup & Peak CUDA VRAM")
    else:
        ax_eff.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)
        ax_eff.set_title("(c) End-to-End Wall-Clock Time & Speedup")

    cfg = merged["config"]
    fig.suptitle(
        f"SWE-bench Gold-Patch SFT, <=12K Context ({cfg.get('model')}, LoRA r={cfg.get('lora_rank')}, "
        f"ρ={cfg.get('target_ratio')})",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ======================================================================================
# File I/O & CLI
# ======================================================================================


def _parse_arm_json_paths(raw_args: Sequence[str]) -> list[Path]:
    paths: list[Path] = []
    for item in raw_args:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok:
                paths.append(Path(tok))
    if not paths:
        raise ValueError("--arm-jsons must provide at least two JSON paths")
    return paths


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_json_safe(payload), f, indent=2, allow_nan=False)
    os.replace(tmp, path)
    return path


def _write_text_atomic(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)
    return path


def merge_swebench_rft_files(
    arm_json_paths: Sequence[Path | str],
    output_dir: Path | str,
    *,
    require_core_arms: bool = True,
    pre_eval_atol: float = 1e-6,
    min_moved_frac: float = 0.5,
    isolation_atol: float = 0.0,
    ratio_tol: float = 0.015,
    confidence: float = 0.95,
    n_boot: int = 5000,
    seed: int = 42,
    make_plot: bool = True,
) -> tuple[dict[str, Any], GateVerdict, Path, Path, Optional[Path]]:
    paths = [Path(p) for p in arm_json_paths]
    docs: list[dict[str, Any]] = []
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Arm JSON not found: {p}")
        with open(p, "r", encoding="utf-8") as f:
            docs.append(json.load(f))

    merged, verdict = validate_and_merge_swebench_rft(
        docs,
        source_labels=[str(p) for p in paths],
        require_core_arms=require_core_arms,
        pre_eval_atol=pre_eval_atol,
        min_moved_frac=min_moved_frac,
        isolation_atol=isolation_atol,
        ratio_tol=ratio_tol,
        confidence=confidence,
        n_boot=n_boot,
        seed=seed,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = _write_json_atomic(out_dir / MERGED_JSON_FILENAME, merged)
    md_path = _write_text_atomic(out_dir / SUMMARY_MD_FILENAME, format_markdown_summary(merged, verdict))
    plot_path = plot_swebench_rft(merged, out_dir / PLOT_FILENAME) if make_plot else None
    return merged, verdict, json_path, md_path, plot_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Merge parallel SWE-bench RFT arm JSONs into paired CIs, GateVerdict, Markdown & 3-panel plot.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--arm-jsons",
        nargs="+",
        required=True,
        help="Paths to 2+ single-arm `swebench_rft_arm_<arm>.json` files (comma- or space-separated).",
    )
    p.add_argument("--output-dir", type=str, required=True, help="Output directory for merged JSON, MD & PNG.")
    p.add_argument("--allow-partial-arms", action="store_true", help="Allow merging without dense_full_ckpt + cdwb_nested_u_ckpt.")
    p.add_argument("--pre-eval-atol", type=float, default=1e-6, help="Tolerance for matching pre_eval record floats across arms.")
    p.add_argument("--min-moved-frac", type=float, default=0.5, help="Precondition: minimum first_step_moved_frac.")
    p.add_argument("--isolation-atol", type=float, default=0.0, help="Precondition: max inactive hidden grad on sparse arms.")
    p.add_argument("--ratio-tol", type=float, default=0.015, help="Precondition: max |mean_active_ratio - target_ratio|.")
    p.add_argument("--confidence", type=float, default=0.95)
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-plot", action="store_true", help="Skip rendering `swebench_rft_results.png`.")
    p.add_argument("--exit-code-from-verdict", action="store_true", help="Exit with 0/1/2 for PASS/FAIL/INCONCLUSIVE.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    paths = _parse_arm_json_paths(args.arm_jsons)
    merged, verdict, json_path, md_path, plot_path = merge_swebench_rft_files(
        paths,
        args.output_dir,
        require_core_arms=not bool(args.allow_partial_arms),
        pre_eval_atol=args.pre_eval_atol,
        min_moved_frac=args.min_moved_frac,
        isolation_atol=args.isolation_atol,
        ratio_tol=args.ratio_tol,
        confidence=args.confidence,
        n_boot=args.n_boot,
        seed=args.seed,
        make_plot=not bool(args.no_plot),
    )

    print(
        f"[merge_swebench_rft] Merged {len(merged['arms'])} arms={merged['arms']} "
        f"over n={merged['n_eval']} PRs ({len(merged['eval_repos'])} repos)",
        flush=True,
    )
    print(verdict.format(), flush=True)
    print(f"Saved JSON -> {json_path}\nSaved MD   -> {md_path}", flush=True)
    if plot_path is not None:
        print(f"Saved Plot -> {plot_path}", flush=True)

    if args.exit_code_from_verdict:
        return int(verdict.exit_code)
    return 0


if __name__ == "__main__":
    sys.exit(main())
