#!/usr/bin/env python3
"""Merge parallel single-arm GRPO pilot JSONs into one unified verdict and figure.

Enables running the GRPO pilot arms (`grpo_80_20`, `cdwb`, `random_u`, and optional
`tokendrop_global`) concurrently across separate H100/A100 containers while preserving
exact cross-container statistical pairing and integrity verification:

  1. Validates strict cross-container identity:
     - `complete == True` and zero errors on every source file
     - identical `eval_item_ids` and `pre_correct` (and every arm's `post_eval.task_ids`)
     - identical `initial_signature` across all arms per seed (raises on mismatch or partial
       presence; marks `identical_start=None` if absent from all legacy JSONs)
     - identical training/evaluation config (`model`, `dataset`, `eval_dataset`, `eval_size`,
       `num_steps`, `group_size`, `seeds`, `lr`, `kl_coef`, `ppo_epochs`, `top_frac`,
       `target_ratio`, LoRA/AMP/verdict parameters, etc.)
     - strictly disjoint arms across input files, identical seed sets, and presence of the
       core pilot arms (`grpo_80_20`, `cdwb`, `random_u`) unless `--allow-partial-arms`
  2. Reconstructs the unified `grpo_pilot_results.json` and calls
     `scripts.run_grpo_pilot.build_verdict(...)` to produce the combined verdict.
  3. Gracefully handles extra arms (e.g., `tokendrop_global`) with paired accuracy
     comparisons (`cdwb_vs_tokendrop_global`, `tokendrop_global_vs_grpo_80_20`,
     `tokendrop_global_vs_pretraining`), MDD power stats, and budget/isolation checks.
  4. Renders a 2-panel figure `grpo_pilot_plot.png`:
       (a) Training reward trajectories & per-step learner timing across arms
       (b) Held-out paired accuracy (`pre_eval` + all arms) with 95% CIs and paired deltas

Usage:
    python scripts/merge_pilot_arms.py \
        --arm-jsons outputs/arm_dense/grpo_pilot_results.json,outputs/arm_cdwb/grpo_pilot_results.json,outputs/arm_rand/grpo_pilot_results.json \
        --output-dir outputs/grpo_pilot_merged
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
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from cdwb.gate_stats import (
    GateVerdict,
    mdd_paired_binary,
    wilson_interval,
)
from scripts.run_grpo_pilot import (
    ARMS,
    DENSE_ARM,
    RESULTS_FILENAME,
    _json_safe,
    build_verdict,
    pooled_paired_ci,
    regime_summary,
)

PLOT_FILENAME = "grpo_pilot_plot.png"
CANONICAL_ARM_ORDER = ("grpo_80_20", "cdwb", "random_u", "tokendrop_global")

# Config fields that MUST match exactly across parallel containers for a valid paired Gate C comparison.
# Deliberately excludes container-local execution knobs like `modes`, `output_dir`, `device`,
# `fast_decode`, `pre_eval_json`, `log_every`, `eval_batch_size`, `rollout_batch_size`, `save_rollouts`,
# and `packed_kernels` (since `grpo_80_20` runs dense while `cdwb`/`random_u`/`tokendrop_global` may use packed).
STRICT_CONFIG_KEYS = (
    "model",
    "model_kind",
    "enable_thinking",
    "tiny_debug",
    "tiny_arch",
    "tiny_vocab_size",
    "tiny_num_targets",
    "synthetic_parity_shaping",
    "train_mode",
    "lora_rank",
    "lora_alpha",
    "lora_targets",
    "lora_compute_float32",
    "amp",
    "grad_checkpointing",
    "dataset",
    "train_jsonl",
    "eval_dataset",
    "eval_jsonl",
    "eval_size",
    "eval_seed",
    "eval_max_new_tokens",
    "num_train_tasks",
    "num_steps",
    "group_size",
    "groups_per_step",
    "max_new_tokens",
    "temperature",
    "top_p",
    "top_k",
    "eos_token_ids",
    "stop_impl",
    "lr",
    "weight_decay",
    "max_grad_norm",
    "kl_coef",
    "clip_eps",
    "ppo_epochs",
    "seed_list",
    "top_frac",
    "target_ratio",
    "window_size",
    "num_hops",
    "depth_power",
    "min_weight_change_frac",
    "isolation_atol",
    "ni_margin",
    "superiority_gap",
    "min_baseline_gain",
    "min_signal_group_frac",
    "active_ratio_tol",
    "min_median_response_len",
    "allow_short_regime",
    "confidence",
    "n_boot",
)


class MergeIntegrityError(ValueError):
    """Raised when parallel arm JSONs violate cross-container pairing or identity invariants."""


# ======================================================================================
# Helpers: Strict Equality, Extraction & Quantile Pooling
# ======================================================================================


def _strict_equal(a: Any, b: Any) -> bool:
    """Exact recursive structural & numeric equality (rejects bool/int confusion and NaNs)."""
    if type(a) is not type(b):
        # Allow int vs float equality ONLY if neither is bool and both are finite numbers.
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


def _mean(xs: Sequence[float]) -> Optional[float]:
    return float(np.mean(xs)) if xs else None


def _extract_eval_identity(doc: dict[str, Any], label: str) -> tuple[list[str], list[bool]]:
    """Extract & internally cross-check `(eval_item_ids, pre_correct)` from one arm JSON."""
    pre_eval = doc.get("pre_eval")
    if not isinstance(pre_eval, dict):
        raise MergeIntegrityError(f"{label}: missing 'pre_eval' dict")

    top_ids = doc.get("eval_item_ids")
    pre_ids = pre_eval.get("task_ids")
    if top_ids is None and pre_ids is None:
        raise MergeIntegrityError(f"{label}: missing both 'eval_item_ids' and 'pre_eval.task_ids'")
    if top_ids is not None and pre_ids is not None:
        if [str(x) for x in top_ids] != [str(x) for x in pre_ids]:
            raise MergeIntegrityError(f"{label}: 'eval_item_ids' disagrees with 'pre_eval.task_ids'")
    item_ids = [str(x) for x in (top_ids if top_ids is not None else pre_ids)]

    top_corr = doc.get("pre_correct")
    pre_corr = pre_eval.get("correct")
    if top_corr is None and pre_corr is None:
        raise MergeIntegrityError(f"{label}: missing both 'pre_correct' and 'pre_eval.correct'")
    if top_corr is not None and pre_corr is not None:
        if [bool(x) for x in top_corr] != [bool(x) for x in pre_corr]:
            raise MergeIntegrityError(f"{label}: 'pre_correct' disagrees with 'pre_eval.correct'")
    pre_correct = [bool(x) for x in (top_corr if top_corr is not None else pre_corr)]

    if len(pre_correct) != len(item_ids):
        raise MergeIntegrityError(
            f"{label}: len(pre_correct)={len(pre_correct)} != len(eval_item_ids)={len(item_ids)}"
        )
    return item_ids, pre_correct


def _extract_runs_by_seed(doc: dict[str, Any], label: str) -> dict[int, dict[str, dict[str, Any]]]:
    """Return `seed_int -> arm_name -> run_dict` from a pilot JSON."""
    out: dict[int, dict[str, dict[str, Any]]] = {}
    seeds_block = doc.get("seeds")
    if isinstance(seeds_block, dict) and seeds_block:
        for s_key, s_val in seeds_block.items():
            try:
                seed_int = int(s_key)
            except (TypeError, ValueError) as exc:
                raise MergeIntegrityError(f"{label}: non-integer seed key {s_key!r}") from exc
            runs = s_val.get("runs") if isinstance(s_val, dict) else None
            if not isinstance(runs, dict) or not runs:
                raise MergeIntegrityError(f"{label}: seed {seed_int} has no arm runs")
            out[seed_int] = {str(arm): run for arm, run in runs.items()}
        return out

    # Fallback for minimal/legacy dicts that only populate top-level `runs`.
    runs_top = doc.get("runs")
    if isinstance(runs_top, dict) and runs_top:
        cfg_seeds = doc.get("config", {}).get("seed_list") or [doc.get("config", {}).get("seed", 42)]
        seed_int = int(cfg_seeds[0])
        out[seed_int] = {str(arm): run for arm, run in runs_top.items()}
        return out

    raise MergeIntegrityError(f"{label}: contains no 'seeds' or 'runs' arm data")


def _extract_signature_for_arm(
    doc: dict[str, Any],
    seed: int,
    arm: str,
    run: dict[str, Any],
) -> Any:
    """Locate `initial_signature` (run-level > seed-level > top-level), or None if absent."""
    if run.get("initial_signature") is not None:
        return run["initial_signature"]
    seeds_block = doc.get("seeds", {})
    seed_entry = seeds_block.get(str(seed), {}) if isinstance(seeds_block, dict) else {}
    if isinstance(seed_entry, dict) and seed_entry.get("initial_signature") is not None:
        return seed_entry["initial_signature"]
    top_sig = doc.get("initial_signature")
    if top_sig is not None:
        if isinstance(top_sig, dict) and str(seed) in top_sig:
            return top_sig[str(seed)]
        return top_sig
    return None


def _weighted_median(values: Sequence[float], weights: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    pairs = sorted(zip(values, weights), key=lambda x: x[0])
    total_w = float(sum(w for _, w in pairs))
    if total_w <= 0.0:
        return float(np.median(values))
    half = 0.5 * total_w
    acc = 0.0
    for idx, (val, w) in enumerate(pairs):
        acc += float(w)
        if abs(acc - half) <= 1e-12 and idx + 1 < len(pairs):
            return 0.5 * (float(val) + float(pairs[idx + 1][0]))
        if acc > half:
            return float(val)
    return float(pairs[-1][0])


def _reconstruct_pooled_regime(
    arm_runs: dict[str, dict[int, dict[str, Any]]],
    args: argparse.Namespace,
    pre_eval_response_len: dict[str, Any],
) -> dict[str, Any]:
    """Reconstruct pooled training-rollout `regime` summary across merged arms & seeds."""
    raw_lens: list[float] = []
    all_have_raw = True
    per_run_q: list[dict[str, Any]] = []
    n_roll = 0
    n_trunc = 0

    for arm in arm_runs:
        for _seed, run in arm_runs[arm].items():
            ro = run.get("rollouts", {})
            nr = int(ro.get("n_rollouts", 0))
            n_roll += nr
            n_trunc += int(round(float(ro.get("frac_truncated", 0.0)) * nr))

            rl_raw = run.get("response_lens")
            if isinstance(rl_raw, list) and len(rl_raw) > 0:
                raw_lens.extend(float(x) for x in rl_raw)
            else:
                all_have_raw = False

            q = ro.get("response_len")
            if isinstance(q, dict) and int(q.get("n", q.get("count", 0))) > 0:
                per_run_q.append(q)

    frac_trunc = (n_trunc / n_roll) if n_roll else None

    if all_have_raw and raw_lens:
        regime = regime_summary(raw_lens, frac_trunc, args)
    else:
        if per_run_q:
            counts = [int(q.get("n", q.get("count", 0))) for q in per_run_q]
            total_c = int(sum(counts))

            def _wmed_key(key: str) -> Optional[float]:
                pairs = [(float(q[key]), float(c)) for q, c in zip(per_run_q, counts) if q.get(key) is not None]
                return _weighted_median([v for v, _ in pairs], [w for _, w in pairs]) if pairs else None

            med = _wmed_key("median")
            p10 = _wmed_key("p10")
            p25 = _wmed_key("p25")
            p75 = _wmed_key("p75")
            p90 = _wmed_key("p90")
            mean_val = float(
                sum(float(q["mean"]) * float(c) for q, c in zip(per_run_q, counts)) / max(1, total_c)
            )
            q_pooled: dict[str, Any] = {
                "n": total_c,
                "min": float(min(float(q["min"]) for q in per_run_q)),
                "p10": p10,
                "p25": p25,
                "median": med,
                "p75": p75,
                "p90": p90,
                "max": float(max(float(q["max"]) for q in per_run_q)),
                "mean": mean_val,
            }
        else:
            med = None
            q_pooled = {"n": 0}
        long_enough = bool(med is not None and med >= args.min_median_response_len)
        regime = {
            "median_response_len": med,
            "min_median_response_len": int(args.min_median_response_len),
            "long_rollout_regime": long_enough,
            "waived": bool((not long_enough) and args.allow_short_regime),
            "response_len": q_pooled,
            "frac_truncated_train": frac_trunc,
            "max_new_tokens": int(args.max_new_tokens),
        }

    regime["eval_response_len_pre"] = copy.deepcopy(pre_eval_response_len)
    regime["selection_by_arm"] = {
        arm: {
            k: _mean([run["selection"][k] for run in runs.values() if run.get("selection", {}).get(k) is not None])
            for k in ("active_ratio", "decision_frac", "frac_u_decision", "frac_u_window", "frac_u_anchor", "frac_u_random")
        }
        for arm, runs in arm_runs.items()
        if runs
    }
    return regime


def _namespace_from_merged_config(
    base_config: dict[str, Any],
    merged_arms: Sequence[str],
    seed_list: Sequence[int],
    train_mode: str,
) -> argparse.Namespace:
    cfg = copy.deepcopy(base_config)
    cfg["arm_list"] = list(merged_arms)
    cfg["modes"] = ",".join(merged_arms)
    cfg["seed_list"] = list(seed_list)
    cfg["train_mode_resolved"] = str(train_mode)
    return argparse.Namespace(**cfg)


def _sort_arms(arms: Sequence[str]) -> list[str]:
    rank = {a: i for i, a in enumerate(CANONICAL_ARM_ORDER)}
    return sorted(arms, key=lambda a: (rank.get(a, len(CANONICAL_ARM_ORDER)), a))


# ======================================================================================
# Core Validation & Merging Engine
# ======================================================================================


def validate_and_merge_arm_jsons(
    docs: Sequence[dict[str, Any]],
    *,
    source_labels: Optional[Sequence[str]] = None,
    require_core_arms: bool = True,
) -> tuple[dict[str, Any], GateVerdict]:
    """Validate strict cross-container integrity and merge parallel arm JSONs.

    Returns `(unified_results_dict, gate_verdict)`.
    """
    if len(docs) < 2:
        raise MergeIntegrityError(f"Expected at least 2 arm JSONs to merge; got {len(docs)}")

    labels = list(source_labels) if source_labels is not None else [f"arm_json[{i}]" for i in range(len(docs))]
    if len(labels) != len(docs):
        raise ValueError("source_labels length must match docs length")

    # 1. Check completeness & errors on every source file.
    for doc, label in zip(docs, labels):
        if not isinstance(doc, dict):
            raise MergeIntegrityError(f"{label}: top-level JSON must be an object")
        if doc.get("error") is not None:
            raise MergeIntegrityError(f"{label}: contains recorded error: {doc['error']!r}")
        if doc.get("complete") is False:
            raise MergeIntegrityError(f"{label}: incomplete run (complete=False)")

    # 2. Validate shared configuration & precision across all containers.
    ref_doc = docs[0]
    ref_label = labels[0]
    ref_cfg = ref_doc.get("config")
    if not isinstance(ref_cfg, dict):
        raise MergeIntegrityError(f"{ref_label}: missing 'config' dict")
    ref_train_mode = str(ref_doc.get("train_mode", ref_cfg.get("train_mode_resolved", ref_cfg.get("train_mode", ""))))

    for doc, label in zip(docs[1:], labels[1:]):
        cfg = doc.get("config")
        if not isinstance(cfg, dict):
            raise MergeIntegrityError(f"{label}: missing 'config' dict")
        tm = str(doc.get("train_mode", cfg.get("train_mode_resolved", cfg.get("train_mode", ""))))
        if tm != ref_train_mode:
            raise MergeIntegrityError(f"{label}: train_mode mismatch ({tm!r} vs {ref_train_mode!r} in {ref_label})")
        for key in STRICT_CONFIG_KEYS:
            if key in ref_cfg or key in cfg:
                va, vb = ref_cfg.get(key), cfg.get(key)
                if not _strict_equal(va, vb):
                    raise MergeIntegrityError(
                        f"{label}: config['{key}'] mismatch ({vb!r} vs {va!r} in {ref_label})"
                    )

    trainable_float32: Optional[bool] = True
    for doc in docs:
        td = doc.get("precision", {}).get("trainable_dtype")
        if td is None:
            trainable_float32 = None
        elif str(td) != "float32":
            trainable_float32 = False
            break

    # 3. Validate identical eval_item_ids and pre_correct across all containers.
    ref_item_ids, ref_pre_correct = _extract_eval_identity(ref_doc, ref_label)
    for doc, label in zip(docs[1:], labels[1:]):
        ids_i, pre_i = _extract_eval_identity(doc, label)
        if ids_i != ref_item_ids:
            raise MergeIntegrityError(
                f"{label}: eval_item_ids mismatch vs {ref_label} "
                f"(len {len(ids_i)} vs {len(ref_item_ids)})"
            )
        if pre_i != ref_pre_correct:
            n_diff = sum(1 for a, b in zip(pre_i, ref_pre_correct) if a != b)
            raise MergeIntegrityError(
                f"{label}: pre_correct mismatch vs {ref_label} ({n_diff}/{len(pre_i)} items differ)"
            )

    # 4. Extract runs per (seed, arm), verify disjoint arms & identical seed sets.
    arm_runs_raw: dict[str, dict[int, dict[str, Any]]] = {}
    post_correct: dict[str, dict[int, list[bool]]] = {}
    arm_source: dict[str, str] = {}
    seed_sets: list[tuple[str, set[int]]] = []
    sigs_by_seed: dict[int, list[tuple[str, Any]]] = {}
    top_sigs: list[tuple[str, Any]] = []

    for doc, label in zip(docs, labels):
        if doc.get("initial_signature") is not None:
            top_sigs.append((label, doc["initial_signature"]))
        by_seed = _extract_runs_by_seed(doc, label)
        seed_sets.append((label, set(by_seed.keys())))
        arms_in_doc: set[str] = set()
        for seed, runs in by_seed.items():
            for arm, run in runs.items():
                arms_in_doc.add(arm)
                if arm in arm_runs_raw and seed in arm_runs_raw[arm]:
                    raise MergeIntegrityError(
                        f"Duplicate (arm={arm!r}, seed={seed}) in {label} (already provided by {arm_source[arm]})"
                    )
                # Validate post_eval task alignment & post_correct consistency.
                pe = run.get("post_eval")
                if not isinstance(pe, dict):
                    raise MergeIntegrityError(f"{label} [{arm}/seed{seed}]: missing 'post_eval'")
                pe_ids = [str(x) for x in pe.get("task_ids", [])]
                if pe_ids != ref_item_ids:
                    raise MergeIntegrityError(
                        f"{label} [{arm}/seed{seed}]: post_eval.task_ids mismatch vs eval_item_ids"
                    )
                pe_corr = [bool(x) for x in pe.get("correct", [])]
                if len(pe_corr) != len(ref_item_ids):
                    raise MergeIntegrityError(
                        f"{label} [{arm}/seed{seed}]: len(post_eval.correct) != len(eval_item_ids)"
                    )
                if run.get("post_correct") is not None:
                    if [bool(x) for x in run["post_correct"]] != pe_corr:
                        raise MergeIntegrityError(
                            f"{label} [{arm}/seed{seed}]: post_correct disagrees with post_eval.correct"
                        )

                arm_runs_raw.setdefault(arm, {})[seed] = copy.deepcopy(run)
                post_correct.setdefault(arm, {})[seed] = pe_corr
                arm_source.setdefault(arm, label)

                sig = _extract_signature_for_arm(doc, seed, arm, run)
                sigs_by_seed.setdefault(seed, []).append((f"{label}:{arm}", sig))

        # Check all seeds inside this doc have the same arms.
        for seed, runs in by_seed.items():
            if set(runs.keys()) != arms_in_doc:
                raise MergeIntegrityError(
                    f"{label}: seed {seed} has arms {sorted(runs.keys())}, expected {sorted(arms_in_doc)}"
                )

    # All containers must cover identical seed sets.
    ref_seeds = seed_sets[0][1]
    for label, s_set in seed_sets[1:]:
        if s_set != ref_seeds:
            raise MergeIntegrityError(
                f"{label}: seed set {sorted(s_set)} disagrees with {seed_sets[0][0]} ({sorted(ref_seeds)})"
            )
    seed_list = sorted(ref_seeds)

    # Verify core arms present unless explicitly waived.
    merged_arms = _sort_arms(list(arm_runs_raw.keys()))
    if require_core_arms:
        missing_core = [a for a in ARMS if a not in arm_runs_raw]
        if missing_core:
            raise MergeIntegrityError(
                f"Missing required Gate C core arm(s): {missing_core}; present: {merged_arms}"
            )

    # 5. Verify initial_signature across all arms per seed (and top-level if present).
    if 0 < len(top_sigs) < len(docs):
        raise MergeIntegrityError(
            f"Inconsistent top-level 'initial_signature' presence: present in {[l for l, _ in top_sigs]} "
            f"out of {len(docs)} files"
        )
    if top_sigs:
        ref_top_label, ref_top_sig = top_sigs[0]
        for label, sig in top_sigs[1:]:
            if not _strict_equal(ref_top_sig, sig):
                raise MergeIntegrityError(
                    f"{label}: top-level 'initial_signature' disagrees with {ref_top_label}"
                )

    has_any_sig = False
    all_have_sig = True
    for seed, entries in sigs_by_seed.items():
        present = [(who, s) for who, s in entries if s is not None]
        if present:
            has_any_sig = True
        if len(present) != len(entries):
            all_have_sig = False
            if present:
                raise MergeIntegrityError(
                    f"Seed {seed}: 'initial_signature' present for {[w for w, _ in present]} "
                    f"but missing for {[w for w, s in entries if s is None]}"
                )
        else:
            ref_who, ref_sig = present[0]
            for who, sig in present[1:]:
                if not _strict_equal(ref_sig, sig):
                    raise MergeIntegrityError(
                        f"Seed {seed}: 'initial_signature' mismatch between {who} and {ref_who} "
                        "(arms did NOT start from identical weights!)"
                    )

    if all_have_sig and has_any_sig:
        identical_start: Optional[bool] = True
    else:
        identical_start = None

    # Reorder arm_runs canonically.
    arm_runs: dict[str, dict[int, dict[str, Any]]] = {a: arm_runs_raw[a] for a in merged_arms}
    post_correct = {a: post_correct[a] for a in merged_arms}

    # 6. Build merged args, pooled regime, and invoke canonical `build_verdict(...)`.
    args = _namespace_from_merged_config(ref_cfg, merged_arms, seed_list, ref_train_mode)
    regime = _reconstruct_pooled_regime(arm_runs, args, ref_doc["pre_eval"].get("response_len", {}))

    verdict, extras = build_verdict(
        item_ids=ref_item_ids,
        pre_correct=ref_pre_correct,
        post_correct=post_correct,
        arm_runs=arm_runs,
        regime=regime,
        args=args,
        trainable_float32=trainable_float32,
        identical_start=identical_start,
    )

    # Deduplicated warnings from all containers (matches `run_grpo_pilot.py` ordering).
    merged_warnings: list[str] = []
    for doc in docs:
        for w in doc.get("warnings", []):
            if w not in merged_warnings:
                merged_warnings.append(str(w))
    if not args.tiny_debug and regime["frac_truncated_train"] is not None and regime["frac_truncated_train"] > 0.5:
        trunc_warn = (
            f"{regime['frac_truncated_train']:.0%} of training rollouts hit --max-new-tokens without EOS / stop: "
            "the prompt format may not be working or the budget is too small; rewards are then mostly 0"
        )
        if trunc_warn not in merged_warnings:
            merged_warnings.append(trunc_warn)
    for w in merged_warnings:
        verdict.add_note("Warning: " + w)

    if identical_start is None:
        verdict.add_note(
            "Cross-container weight signature note: 'initial_signature' was absent in all merged arm JSONs, "
            "so 'all arms started from identical weights' is honestly marked unchecked (re-run with updated "
            "run_grpo_pilot.py --pre-eval-json to record watched initial parameter signatures)."
        )

    # 7. Handle any extra arms beyond canonical `ARMS` (e.g., `tokendrop_global`).
    extra_arms = [a for a in merged_arms if a not in ARMS]
    conf = float(args.confidence)
    n_boot = int(args.n_boot)
    n_items = len(ref_item_ids)
    extra_arm_diagnostics: dict[str, Any] = {}

    for extra in extra_arms:
        extra_runs = arm_runs[extra]
        iso_max = max(
            (float((r.get("isolation_check") or {}).get("max_inactive_grad") or 0.0) for r in extra_runs.values()),
            default=0.0,
        )
        iso_checked = all(bool((r.get("isolation_check") or {}).get("checked")) for r in extra_runs.values())
        ratios_e = [r.get("mean_active_ratio") for r in extra_runs.values() if r.get("mean_active_ratio") is not None]
        mean_ratio_e = float(np.mean(ratios_e)) if ratios_e else None
        extra_arm_diagnostics[extra] = {
            "isolation_checked": iso_checked,
            "max_inactive_grad": iso_max,
            "mean_active_ratio": mean_ratio_e,
        }

        if n_items > 0:
            if "cdwb" in post_correct and f"cdwb_vs_{extra}" not in extras["comparisons"]:
                ci_ce, info_ce = pooled_paired_ci(
                    [post_correct["cdwb"][s] for s in seed_list],
                    [post_correct[extra][s] for s in seed_list],
                    ref_item_ids,
                    confidence=conf,
                    n_boot=n_boot,
                )
                extras["comparisons"][f"cdwb_vs_{extra}"] = info_ce
                disc_ce = info_ce["discordant_rate_upper"]
                extras["power"][f"cdwb_vs_{extra}"] = {
                    "n_eval_items": n_items,
                    "discordant_rate_upper": disc_ce,
                    "min_detectable_difference": mdd_paired_binary(n_items, disc_ce),
                }
                verdict.add_note(
                    f"Extra arm ({extra}): cdwb vs {extra} paired accuracy diff {info_ce['estimate']:+.4f}, "
                    f"{conf:.0%} CI [{ci_ce.lo:+.4f}, {ci_ce.hi:+.4f}] "
                    f"(cdwb {info_ce['acc_candidate']:.4f} vs {extra} {info_ce['acc_baseline']:.4f}; "
                    f"|U|/T={mean_ratio_e if mean_ratio_e is not None else float('nan'):.3f}, "
                    f"max_inactive_grad={iso_max:g})."
                )
            if DENSE_ARM in post_correct and f"{extra}_vs_{DENSE_ARM}" not in extras["comparisons"]:
                _ci_ed, info_ed = pooled_paired_ci(
                    [post_correct[extra][s] for s in seed_list],
                    [post_correct[DENSE_ARM][s] for s in seed_list],
                    ref_item_ids,
                    confidence=conf,
                    n_boot=n_boot,
                )
                extras["comparisons"][f"{extra}_vs_{DENSE_ARM}"] = info_ed
            if f"{extra}_vs_pretraining" not in extras["comparisons"]:
                _ci_ep, info_ep = pooled_paired_ci(
                    [post_correct[extra][s] for s in seed_list],
                    [list(ref_pre_correct)] * len(seed_list),
                    ref_item_ids,
                    confidence=conf,
                    n_boot=n_boot,
                )
                extras["comparisons"][f"{extra}_vs_pretraining"] = info_ep

    # 8. Assemble unified `grpo_pilot_results.json` matching `run_grpo_pilot.py` schema.
    merged_seeds: dict[str, Any] = {}
    for seed in seed_list:
        s_entry: dict[str, Any] = {"runs": {arm: arm_runs[arm][seed] for arm in merged_arms}}
        if identical_start is True and sigs_by_seed.get(seed):
            s_entry["initial_signature"] = copy.deepcopy(sigs_by_seed[seed][0][1])
        merged_seeds[str(seed)] = s_entry

    merged_config = copy.deepcopy(ref_cfg)
    merged_config["modes"] = ",".join(merged_arms)
    merged_config["arm_list"] = list(merged_arms)
    merged_config["seed_list"] = list(seed_list)
    merged_config["train_mode_resolved"] = ref_train_mode

    unified: dict[str, Any] = {
        "complete": True,
        "config": merged_config,
        "device": ref_doc.get("device"),
        "environment": copy.deepcopy(ref_doc.get("environment")),
        "train_mode": ref_train_mode,
        "precision": copy.deepcopy(ref_doc.get("precision")),
        "memory_estimate": copy.deepcopy(ref_doc.get("memory_estimate")),
        "data": copy.deepcopy(ref_doc.get("data")),
        "packed_kernels_by_arm": {
            arm: copy.deepcopy(next(d.get("packed_kernels") for d, l in zip(docs, labels) if l == arm_source[arm]))
            for arm in merged_arms
        },
        "ppo": copy.deepcopy(ref_doc.get("ppo")),
        "sampling": copy.deepcopy(ref_doc.get("sampling")),
        "warnings": merged_warnings,
        "eval_item_ids": ref_item_ids,
        "pre_correct": ref_pre_correct,
        "pre_eval": copy.deepcopy(ref_doc["pre_eval"]),
        "seeds": merged_seeds,
        "runs": {arm: arm_runs[arm][seed_list[0]] for arm in merged_arms},
        "regime": regime,
        "verdict": verdict.to_dict(),
        "verdict_scope": extras.get("scope"),
        "comparisons": extras["comparisons"],
        "power": extras["power"],
        "extra_arm_diagnostics": extra_arm_diagnostics,
        "merge_integrity": {
            "n_source_files": len(docs),
            "source_files": [{"label": l, "arms": sorted(a for a, src in arm_source.items() if src == l)} for l in labels],
            "arms": merged_arms,
            "extra_arms": extra_arms,
            "seeds": seed_list,
            "n_eval_items": n_items,
            "verified_eval_item_ids": True,
            "verified_pre_correct": True,
            "verified_initial_signature": bool(identical_start is True),
            "trainable_float32": trainable_float32,
        },
    }
    if top_sigs:
        unified["initial_signature"] = copy.deepcopy(top_sigs[0][1])

    return unified, verdict


# ======================================================================================
# 2-Panel Plotter
# ======================================================================================


_ARM_STYLES: dict[str, tuple[str, str, str]] = {
    "grpo_80_20": ("GRPO 80/20 (Dense)", "#1F4E79", "o"),
    "cdwb": ("CDWB (Ours)", "#009E73", "s"),
    "random_u": ("Random-U", "#CC79A7", "^"),
    "tokendrop_global": ("Global ResNorm Proxy", "#E69F00", "D"),
}


def _arm_style(arm: str) -> tuple[str, str, str]:
    return _ARM_STYLES.get(arm, (arm, "#56B4E9", "v"))


def plot_grpo_pilot(results: dict[str, Any], out_path: Path) -> Path:
    """Render 2-panel summary figure (`grpo_pilot_plot.png`).

    Panel (a): Training reward curves (top) & per-step learner time / speedup (bottom).
    Panel (b): Held-out paired accuracy (`pre_eval` + all arms) with 95% CIs & paired deltas.
    """
    arms = list(results.get("merge_integrity", {}).get("arms") or results.get("runs", {}).keys())
    if not arms:
        raise ValueError("No arms available to plot.")

    seeds_dict = results.get("seeds", {})
    seed_keys = sorted(seeds_dict.keys(), key=lambda s: int(s))
    conf = float(results.get("config", {}).get("confidence", 0.95))

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(14.4, 5.6))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.26, figure=fig)
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, height_ratios=[2.1, 1.0], hspace=0.40, subplot_spec=outer[0])

    ax_rew = fig.add_subplot(left_gs[0])
    ax_time = fig.add_subplot(left_gs[1])
    ax_acc = fig.add_subplot(outer[1])

    # ---- Panel (a1): Training reward across steps ----
    for arm in arms:
        label, color, marker = _arm_style(arm)
        curves = []
        for sk in seed_keys:
            run = seeds_dict[sk]["runs"].get(arm)
            if not run:
                continue
            steps = run.get("steps", [])
            if steps:
                curves.append([float(st["mean_reward"]) for st in steps])
        if not curves:
            continue
        min_len = min(len(c) for c in curves)
        arr = np.asarray([c[:min_len] for c in curves], dtype=np.float64)
        xs = np.arange(1, min_len + 1)
        mean_y = arr.mean(axis=0)
        mark_every = max(1, min_len // 10)
        ax_rew.plot(
            xs,
            mean_y,
            label=label,
            color=color,
            marker=marker,
            markevery=mark_every,
            markersize=4.5,
            linewidth=2.0,
        )
        if arr.shape[0] > 1:
            std_y = arr.std(axis=0, ddof=0)
            ax_rew.fill_between(xs, mean_y - std_y, mean_y + std_y, color=color, alpha=0.14)

    ax_rew.set_xlabel("GRPO Optimizer Batch")
    ax_rew.set_ylabel("Mean Training Reward")
    ax_rew.set_title("(a) Training Reward & Learner Step Time")
    ax_rew.grid(True, alpha=0.25)
    ax_rew.legend(loc="best", frameon=True, framealpha=0.9)

    # ---- Panel (a2): Learner step time (s/step) & speedup vs grpo_80_20 ----
    learner_s_per_step: dict[str, float] = {}
    for arm in arms:
        vals = []
        for sk in seed_keys:
            run = seeds_dict[sk]["runs"].get(arm)
            if not run:
                continue
            n_st = max(1, len(run.get("steps", [])))
            lt = float(run.get("timing", {}).get("learner_total_sec", 0.0))
            vals.append(lt / n_st)
        learner_s_per_step[arm] = float(np.mean(vals)) if vals else 0.0

    dense_t = learner_s_per_step.get(DENSE_ARM, 0.0)
    y_pos = np.arange(len(arms))
    bar_vals = [learner_s_per_step[a] for a in arms]
    bar_cols = [_arm_style(a)[1] for a in arms]
    bar_labs = [_arm_style(a)[0] for a in arms]
    bars_t = ax_time.barh(y_pos, bar_vals, color=bar_cols, alpha=0.88, height=0.62)
    ax_time.set_yticks(y_pos)
    ax_time.set_yticklabels(bar_labs, fontsize=8.5)
    ax_time.invert_yaxis()
    ax_time.set_xlabel("Learner Time per Batch (s/step)")
    ax_time.grid(True, axis="x", alpha=0.25)
    max_t = max(bar_vals) if bar_vals else 1.0
    ax_time.set_xlim(0.0, max(max_t * 1.38, 1e-3))
    for bar, arm, val in zip(bars_t, arms, bar_vals):
        sp_txt = f" ({dense_t / val:.2f}x)" if (dense_t > 0.0 and val > 0.0 and arm != DENSE_ARM) else ""
        ax_time.text(
            val + max_t * 0.025,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}s{sp_txt}",
            va="center",
            ha="left",
            fontsize=8.0,
        )

    # ---- Panel (b): Held-Out Paired Accuracy (Pre-Eval + All Arms) with 95% CIs ----
    pre_corr = [bool(x) for x in results.get("pre_correct", results["pre_eval"].get("correct", []))]
    n_eval = len(pre_corr)
    pre_ci = wilson_interval(sum(pre_corr), n_eval, confidence=conf)

    x_labels = ["Pre-Eval"]
    acc_means = [100.0 * float(pre_ci.estimate if math.isfinite(pre_ci.estimate) else 0.0)]
    err_lo = [100.0 * max(0.0, float(pre_ci.estimate - pre_ci.lo)) if math.isfinite(pre_ci.lo) else 0.0]
    err_hi = [100.0 * max(0.0, float(pre_ci.hi - pre_ci.estimate)) if math.isfinite(pre_ci.hi) else 0.0]
    bar_colors = ["#7F7F7F"]

    for arm in arms:
        label, color, _ = _arm_style(arm)
        # Compute Wilson CI per seed and take conservative hull of per-seed half-widths so
        # multi-seed pooling on the SAME held-out items never artificially shrinks error bars.
        seed_cis = []
        for sk in seed_keys:
            run = seeds_dict[sk]["runs"].get(arm)
            if run:
                c_s = [bool(x) for x in run["post_eval"]["correct"]]
                seed_cis.append(wilson_interval(sum(c_s), len(c_s), confidence=conf))
        finite_cis = [c for c in seed_cis if math.isfinite(c.estimate) and math.isfinite(c.lo) and math.isfinite(c.hi)]
        if finite_cis:
            est = float(np.mean([c.estimate for c in finite_cis]))
            lo_w = max(float(c.estimate - c.lo) for c in finite_cis)
            hi_w = max(float(c.hi - c.estimate) for c in finite_cis)
            lo = max(0.0, est - lo_w)
            hi = min(1.0, est + hi_w)
        else:
            est = lo = hi = 0.0
        x_labels.append(label.replace(" (", "\n("))
        acc_means.append(100.0 * est)
        err_lo.append(100.0 * max(0.0, est - lo))
        err_hi.append(100.0 * max(0.0, hi - est))
        bar_colors.append(color)

    x_idx = np.arange(len(x_labels))
    bars_acc = ax_acc.bar(
        x_idx,
        acc_means,
        yerr=[err_lo, err_hi],
        capsize=4,
        color=bar_colors,
        alpha=0.90,
        width=0.58,
        error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
    )
    ax_acc.axhline(acc_means[0], color="#7F7F7F", linestyle="--", linewidth=1.0, alpha=0.65)
    if DENSE_ARM in arms:
        dense_idx = 1 + arms.index(DENSE_ARM)
        ax_acc.axhline(acc_means[dense_idx], color=_arm_style(DENSE_ARM)[1], linestyle=":", linewidth=1.0, alpha=0.65)

    for bar, mean_v, hi_v in zip(bars_acc, acc_means, err_hi):
        ax_acc.text(
            bar.get_x() + bar.get_width() / 2.0,
            mean_v + hi_v + 1.4,
            f"{mean_v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Paired delta callout box (exact paired CIs from Gate C comparisons).
    comps = results.get("comparisons", {})
    delta_lines: list[str] = []
    for key, title in (
        ("grpo_80_20_vs_pretraining", "Dense - Pre"),
        ("cdwb_vs_grpo_80_20", "CDWB - Dense"),
        ("cdwb_vs_random_u", "CDWB - RandU"),
        ("cdwb_vs_tokendrop_global", "CDWB - TokenDrop"),
    ):
        blk = comps.get(key)
        if blk and blk.get("estimate") is not None:
            est = 100.0 * float(blk["estimate"])
            lo_c, hi_c = blk.get("ci", [None, None])
            if lo_c is not None and hi_c is not None:
                delta_lines.append(f"{title}: {est:+.2f}pp [{100.0 * lo_c:+.2f}, {100.0 * hi_c:+.2f}]")
            else:
                delta_lines.append(f"{title}: {est:+.2f}pp")

    eval_ds = results.get("config", {}).get("eval_dataset", "same")
    if eval_ds == "same":
        eval_ds = results.get("config", {}).get("dataset", "held-out")
    verdict_status = results.get("verdict", {}).get("status", "UNKNOWN")
    ax_acc.set_xticks(x_idx)
    ax_acc.set_xticklabels(x_labels, fontsize=8.5)
    ax_acc.set_ylabel("Held-Out Greedy Accuracy (%)")
    ax_acc.set_title(f"(b) Held-Out Accuracy ({eval_ds}, n={n_eval}) | Verdict: {verdict_status}")
    max_y = max((m + h for m, h in zip(acc_means, err_hi)), default=50.0)
    top_pad = 16.0 + 4.8 * len(delta_lines)
    ax_acc.set_ylim(0.0, min(115.0, max(max_y + top_pad, 25.0)))
    ax_acc.grid(True, axis="y", alpha=0.25)

    if delta_lines:
        ax_acc.text(
            0.02,
            0.98,
            f"Paired {int(round(conf * 100))}% CIs:\n" + "\n".join(delta_lines),
            transform=ax_acc.transAxes,
            ha="left",
            va="top",
            fontsize=7.8,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7F9FB", "edgecolor": "#CCCCCC", "alpha": 0.94},
        )

    model_name = results.get("config", {}).get("model", "model")
    if results.get("config", {}).get("tiny_debug"):
        model_name = "tiny-debug"
    fig.suptitle(
        f"CDWB GRPO Pilot ({model_name}, {len(seed_keys)} seed(s), "
        f"{results.get('config', {}).get('num_steps')} steps)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.subplots_adjust(top=0.88, bottom=0.13, left=0.07, right=0.98)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ======================================================================================
# CLI & File I/O
# ======================================================================================


def _parse_arm_json_paths(raw_args: Sequence[str]) -> list[Path]:
    paths: list[Path] = []
    for item in raw_args:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok:
                paths.append(Path(tok))
    if not paths:
        raise ValueError("--arm-jsons must provide at least two JSON file paths")
    return paths


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_json_safe(payload), f, indent=2, allow_nan=False)
    os.replace(tmp, path)
    return path


def merge_arm_json_files(
    arm_json_paths: Sequence[Path | str],
    output_dir: Path | str,
    *,
    require_core_arms: bool = True,
    make_plot: bool = True,
) -> tuple[dict[str, Any], GateVerdict, Path, Optional[Path]]:
    paths = [Path(p) for p in arm_json_paths]
    docs: list[dict[str, Any]] = []
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Arm JSON not found: {p}")
        with open(p, "r", encoding="utf-8") as f:
            docs.append(json.load(f))

    unified, verdict = validate_and_merge_arm_jsons(
        docs,
        source_labels=[str(p) for p in paths],
        require_core_arms=require_core_arms,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = _write_json_atomic(out_dir / RESULTS_FILENAME, unified)
    plot_path = plot_grpo_pilot(unified, out_dir / PLOT_FILENAME) if make_plot else None
    return unified, verdict, json_path, plot_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Merge parallel single-arm GRPO pilot JSONs into a unified Gate C verdict & figure.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--arm-jsons",
        nargs="+",
        required=True,
        help="Paths to 2-4 single-arm `grpo_pilot_results.json` files (comma- or space-separated).",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory for merged `grpo_pilot_results.json` and `grpo_pilot_plot.png`.",
    )
    p.add_argument(
        "--allow-partial-arms",
        action="store_true",
        help="Allow merging without all 3 core Gate C arms (grpo_80_20, cdwb, random_u).",
    )
    p.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip rendering `grpo_pilot_plot.png`.",
    )
    p.add_argument(
        "--exit-code-from-verdict",
        action="store_true",
        help="Exit with 0 / 1 / 2 for PASS / FAIL / INCONCLUSIVE.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    paths = _parse_arm_json_paths(args.arm_jsons)
    unified, verdict, json_path, plot_path = merge_arm_json_files(
        paths,
        args.output_dir,
        require_core_arms=not bool(args.allow_partial_arms),
        make_plot=not bool(args.no_plot),
    )

    mi = unified["merge_integrity"]
    print(
        f"[merge_pilot_arms] Merged {mi['n_source_files']} files -> arms={mi['arms']}, "
        f"seeds={mi['seeds']}, n_eval={mi['n_eval_items']}, "
        f"initial_signature_verified={mi['verified_initial_signature']}",
        flush=True,
    )
    print(verdict.format(), flush=True)
    print(f"Saved JSON -> {json_path}", flush=True)
    if plot_path is not None:
        print(f"Saved Plot -> {plot_path}", flush=True)

    if args.exit_code_from_verdict:
        return int(verdict.exit_code)
    return 0


if __name__ == "__main__":
    sys.exit(main())
