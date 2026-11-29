#!/usr/bin/env python3
"""Gradient fidelity evaluation: CDWB against the exact loss-on-S gradient.

What is measured
----------------
For every rollout with a non-zero GRPO advantage the script computes the EXACT parameter
gradient of the RLVR surrogate loss supported on the decision tokens S (position s predicts
token s+1), and then, for each mode in {cdwb, no_anchor, window_zero, random} and each target
active ratio |U|/T, the gradient under `cdwb.hooks.CDWBContext` (K/V of tokens outside U
detached at every layer). Two levels are reported and kept strictly apart:

(a) PER-ROLLOUT fidelity: cosine and relative L2 error between the two gradients of the same
    rollout, with confidence intervals over rollouts that respect GRPO groups (cluster
    bootstrap / cluster-robust t from `cdwb.gate_stats`). Per-rollout cosine and relative error
    do not depend on the advantage (it is a common scalar factor).
(b) MEAN-GRADIENT level (what an optimizer step sees): ||mean(g - ghat)|| / ||mean g||, the
    cosine between the mean gradients, the Monte-Carlo variance of the mean and the
    noise-to-signal ratio, from `cdwb.gradstats.GradStatsAccumulator` (bias-corrected
    U-statistics with jackknife standard errors; unit = GRPO group). Systematic per-rollout
    errors do not average out while the signal does shrink, so (b) can be far worse than (a).
    The compute-normalised MSE comparison uses (b) only.

The run ends with a `cdwb.gate_stats.GateVerdict` (PASS / FAIL / INCONCLUSIVE) on the console
and in the JSON. It cannot pass vacuously: preconditions cover the number of rollouts/groups,
verified advantages, the precision noise floor, exact detach isolation on every run, and the
approximation actually being active.

Where rollouts come from
------------------------
* `--rollouts-jsonl FILE`: rollouts in the `cdwb.rollouts` JSONL format (e.g. saved by the GRPO
  pilot); group ids, rewards and advantages are taken from the file.
* otherwise they are generated through `cdwb.rollouts.collect_groups` as GRPO groups from a
  TRAIN split (`--dataset gsm8k` or `--tasks-jsonl`), with verified rewards and group-normalised
  advantages, and written to `<output-dir>/rollouts.jsonl` for reuse.
* `--tiny-debug`: a tiny random model and the tokenizer-free synthetic task of `cdwb.rollouts`.
Zero-advantage rollouts (degenerate groups) have an exactly zero gradient under every
estimator: they are not back-propagated, they are counted, and they enter the mean-level
statistics as zero units (a training batch samples them too). Random +1/-1 advantages exist only
behind `--synthetic-advantages`; they (and `--tiny-debug`) set `advantages_synthetic=true` and
make every advantage-dependent statistic and the verdict INCONCLUSIVE.

Memory budget (ESTIMATES derived from tensor shapes; nothing here was measured on a GPU)
---------------------------------------------------------------------------------------
Model: Qwen3-4B as assumed by `QWEN3_4B_DIMS` (36 layers, hidden 2560, 32 heads x head_dim
128, 8 KV heads, MLP 9728, vocab 151936, 4.02e9 parameters). All numbers in GB (1e9 bytes),
printed by `--print-memory-budget` (function `estimate_memory`); peaks include a 15%
allowance on the non-static parts. Activation numbers assume PyTorch's SDPA runs its O(T)
flash kernel (no T x T tensor is kept); the last row is what an O(T^2) kernel would add.

    component (GB)                           T=4096 bf16     T=4096 fp32     T=8192 bf16     T=8192 fp32
    weights                                          8.0            16.1             8.0            16.1
    reference (exact) gradient                       8.0            16.1             8.0            16.1
    live gradient                                    8.0            16.1             8.0            16.1
    activations, no checkpointing                   29.3            52.6            58.6           105.1
    activations, checkpointing                       2.4             4.4             4.8             8.9
    loss head on S                                   0.5             0.6             1.0             1.2
    attention-extraction transients                  1.3             1.9             2.6             3.9
    sketch + fidelity temporaries                    0.3             0.3             0.3             0.3
    PEAK main loop, no checkpointing                58.4           109.4            92.7           170.6
    PEAK main loop, checkpointing                   27.4            54.1            30.8            59.9
    PEAK noise-floor pass (fp32 ref)                46.3             n/a            52.2             n/a
    math-attention extra, no ckpt/ckpt          46.9/3.7        91.4/4.9      187.7/14.8      365.5/19.8

Rows: the reference gradient is the exact gradient of the current rollout, kept on the device
in the run precision while its 12 approximate gradients are compared against it; "live
gradient" is the `.grad` of the backward in progress; "activations" is what autograd keeps
between forward and backward (with checkpointing: the layer inputs plus one layer at a time);
"attention-extraction transients" are the chunked `[H, chunk, T]` score/probability tensors
(chunk 256) plus the dense no-grad forward underneath; the noise-floor pass holds float32
weights, their float32 gradient and the stored bf16 gradient, and is always checkpointed when
the model supports it.

Which settings fit one 80 GB GPU (78 GB assumed usable), by this estimate:
  * bf16 + gradient checkpointing: T = 4096 and T = 8192 both fit; the peak is the noise-floor
    pass (46 GB / 52 GB), the main loop needs 27 GB / 31 GB. Still fits if attention falls back
    to an O(T^2) kernel (+4 GB / +15 GB). This is the recommended setting.
  * bf16 without checkpointing: T = 4096 fits (58 GB) ONLY with the O(T) flash kernel; a
    fallback to the math kernel adds 47 GB and does not fit. T = 8192 does not fit (93 GB).
  * fp32 with checkpointing: fits (54 GB at 4K, 60 GB at 8K). fp32 without: never at >= 4K.
`--grad-checkpointing auto` (default) switches checkpointing on when the un-checkpointed
estimate exceeds the device memory. Because the estimate cannot know which attention kernel
PyTorch picks, a MEMORY PROBE then runs two real backward passes on the LONGEST rollout (with
the reference gradient held, i.e. the true peak configuration) before anything else: if that
runs out of memory without checkpointing, `auto` turns checkpointing on and probes again; if
it still fails, the run stops there with an explanation instead of dying hours in. Rollouts
are processed longest first for the same reason.
Nothing on the GPU grows with the number of rollouts. On the host, the streaming accumulator
keeps one float64 sketch per (configuration, GRPO group): 8 * sketch_dim bytes each, i.e.
13 configurations x 64 groups x 2**16 = 0.44 GB (degenerate groups count: they are zero
units); head-averaged attention for anchor selection is 1.5-3 GB of host RAM at T = 8192.
Per-(rollout, configuration) records hold only scalars and per-layer lists.
Flags that control the budget: `--precision`, `--grad-checkpointing`, `--seq-len`,
`--query-chunk-size`, `--logit-chunk-size`, `--sketch-dim`, `--gen-batch-size`,
`--noise-floor-rollouts` / `--noise-floor-max-seq-len`, `--memory-budget-gb`; `--modes` and
`--ratios` change run time, not memory. A configuration whose estimate does not fit is refused
before any gradient is computed, with the reason and the flags to change.

Usage
-----
    # CPU smoke test (a few seconds; the verdict is INCONCLUSIVE by construction)
    python scripts/eval_grad_fidelity.py --tiny-debug --output-dir outputs/debug_fidelity

    # Real run, reusing rollouts saved by the GRPO pilot
    python scripts/eval_grad_fidelity.py --model Qwen/Qwen3-4B-Base \
        --rollouts-jsonl outputs/qwen3_4b_grpo/rollouts.jsonl --num-rollouts 256 \
        --seq-len 4096 --ratios 0.10,0.20,0.30 --output-dir outputs/qwen3_4b_fidelity

    # A long run that was interrupted (state is saved every --save-every rollouts)
    python scripts/eval_grad_fidelity.py <same flags> \
        --rollouts-jsonl outputs/qwen3_4b_fidelity/rollouts.jsonl --resume

Output (`<output-dir>/grad_fidelity_results.json`, strict JSON): `verdict` (status, reason,
preconditions, criteria, notes), `agg[mode][ratio]` (per-rollout level with cluster CIs and the
achieved |U|/T), `comparisons[ratio]` (paired cdwb-vs-other), `ratio_matching`, `mean_level`
(signal, noise-to-signal, bias and cosine of the mean gradient per configuration, MSE table and
critical batch size per end-to-end throughput gain M), `theory_alignment` (Spearman of per-layer
leak vs per-layer error), `noise_floor`, `isolation`, `rollouts` (provenance, counts, lengths,
`advantages_synthetic`), `memory_plan`, `rollout_info` and `records` (one entry per rollout /
per (rollout, mode, ratio)). `grad_fidelity_plot.png` is written next to it.

Exit code: 0 for `--tiny-debug`; otherwise PASS -> 0, FAIL -> 1, INCONCLUSIVE -> 2
(`--exit-code zero` always returns 0 after a completed run). Configuration errors exit with 3.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

# Allow running directly as `python scripts/eval_grad_fidelity.py` without an editable install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from cdwb.gate_stats import (
    INCONCLUSIVE,
    PASS,
    ConfidenceInterval,
    GateVerdict,
    mdd_from_se,
    mean_ci,
    paired_diff_ci,
    spearman_ci,
    spearman_rho,
    superiority_decision,
    threshold_decision,
)
from cdwb.gradstats import (
    GradientSketcher,
    GradStatsAccumulator,
    grad_fidelity_on_device,
    snapshot_grads_on_device,
)
from cdwb.hooks import (
    CDWBContext,
    extract_inactive_attention_mass,
    extract_layer_attentions_for_queries,
    get_decoder_layers,
    verify_inactive_grad_zero,
)
from cdwb.metrics import (
    compute_adjoint_weighted_leak_from_tail_mass,
    compute_max_attention_leak_from_tail_mass,
    compute_mean_level_mse_ratio,
    end_to_end_throughput_gain,
    head_sensitivity_weight_norm_proxy,
)
from cdwb.rollouts import (
    Rollout,
    RolloutGroup,
    assert_train_split,
    collect_groups,
    length_stats,
    load_gsm8k,
    load_jsonl_tasks,
    make_synthetic_tasks,
    read_rollouts_jsonl,
    read_rollouts_meta,
    regroup_rollouts,
    signal_rollouts,
    summarize_groups,
    write_rollouts_jsonl,
)
from cdwb.selection import VALID_MODES, ActiveSetResult, safe_categorical_entropy, select_active_set

GATE_NAME = "Gate A: gradient fidelity"
RESULTS_FILENAME = "grad_fidelity_results.json"
PLOT_FILENAME = "grad_fidelity_plot.png"
STATE_FILENAME = "grad_fidelity_state.pt"
ROLLOUTS_FILENAME = "rollouts.jsonl"
SCHEMA_VERSION = 2
EXACT_NAME = "exact"
DEFAULT_MODES = ("cdwb", "no_anchor", "window_zero", "random")
#: Sequence-length regime (tokens) that CDWB targets; shorter rollouts get a warning.
TARGET_REGIME_TOKENS = (8192, 32768)
#: Median sequence length below which rollouts count as "far shorter" than the target regime.
SHORT_ROLLOUT_WARN_TOKENS = 4096
#: Fractional allowance added to the non-static parts of the memory estimate.
MEMORY_SAFETY_FACTOR = 1.15
#: GPU memory assumed unavailable to tensors (CUDA context, allocator slack), in bytes.
GPU_RESERVED_BYTES = 2.0e9
CONFIG_ERROR_EXIT_CODE = 3

_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp64": torch.float64}
_DTYPE_BYTES = {"bf16": 2, "fp32": 4, "fp64": 8}


class ConfigError(SystemExit):
    """Raised for configurations that cannot run (bad flags, no rollouts, does not fit in memory).

    Subclass of `SystemExit` so that the command line exits with a readable message instead of a
    traceback; `code` is the message, the process exit status is 1 (Python's rule for string codes)
    unless `main` catches it and returns `CONFIG_ERROR_EXIT_CODE`.
    """


# ============================================================================================
# Command line
# ============================================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse the command line (`argv=None` -> `sys.argv[1:]`) and resolve derived settings."""
    p = argparse.ArgumentParser(
        description="CDWB gradient fidelity evaluation (per-rollout and mean-gradient level).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_argument_group("model and precision")
    g.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Base")
    g.add_argument("--device", type=str, default=None, help="Default: cuda if available, else cpu.")
    g.add_argument("--precision", choices=("auto", "fp32", "bf16"), default="auto",
                   help="Run precision of weights, activations and gradients. auto = bf16 on CUDA, fp32 on CPU.")
    g.add_argument("--attn-implementation", type=str, default="auto",
                   help="Passed to from_pretrained (auto = transformers default, normally sdpa). "
                        "'eager' keeps O(T^2) attention probabilities per layer for backward.")
    g.add_argument("--grad-checkpointing", choices=("auto", "on", "off"), default="auto",
                   help="Gradient (activation) checkpointing for the backward passes. auto = on only if "
                        "the un-checkpointed memory estimate does not fit.")
    g.add_argument("--tiny-debug", action="store_true",
                   help="CPU smoke test on a tiny random Qwen2 model with synthetic tasks (verdict INCONCLUSIVE).")

    g = p.add_argument_group("rollouts")
    g.add_argument("--rollouts-jsonl", type=str, default=None,
                   help="Rollouts in cdwb.rollouts JSONL format (e.g. from the GRPO pilot). If absent, "
                        "rollouts are generated as GRPO groups.")
    g.add_argument("--allow-model-mismatch", action="store_true",
                   help="Do not fail when the JSONL meta line names a different model than --model.")
    g.add_argument("--num-rollouts", type=int, default=None,
                   help="Number of NON-ZERO-advantage rollouts to analyse (whole groups are kept, so the "
                        "actual number can be slightly larger). Default 256 (tiny-debug: 6). 0 = all in the JSONL.")
    g.add_argument("--seq-len", "--max-seq-len", dest="seq_len", type=int, default=4096,
                   help="Maximum total tokens (prompt + response) per rollout fed to the model.")
    g.add_argument("--overlength", choices=("truncate", "drop"), default="truncate",
                   help="Rollouts longer than --seq-len: truncate (loss only on the kept prefix) or drop.")
    g.add_argument("--pad-token-id", type=int, default=None,
                   help="If given, trailing tokens with this id are stripped from JSONL rollouts (one is "
                        "kept when it is the only terminator). cdwb.rollouts never writes padding.")
    g.add_argument("--synthetic-advantages", action="store_true",
                   help="Replace advantages by seeded random +1/-1 (debugging only). Marks "
                        "advantages_synthetic=true and forces an INCONCLUSIVE verdict.")
    g.add_argument("--mean-level-units", choices=("all-groups", "signal-groups"), default="all-groups",
                   help="Units of the mean-gradient statistics: all sampled GRPO groups (degenerate ones "
                        "are zero-gradient units, as in a training batch) or only groups with signal.")

    g = p.add_argument_group("rollout generation (used when --rollouts-jsonl is not given)")
    g.add_argument("--dataset", choices=("gsm8k", "jsonl"), default="gsm8k",
                   help="TRAIN-split task source. 'jsonl' needs --tasks-jsonl.")
    g.add_argument("--tasks-jsonl", type=str, default=None,
                   help="JSONL of training tasks (fields prompt|question, answer). You assert it is a train split.")
    g.add_argument("--model-kind", choices=("base", "chat"), default="base",
                   help="Prompt format: few-shot completion prompt (base) or chat template (chat). No auto-detection.")
    g.add_argument("--enable-thinking", choices=("default", "true", "false"), default="default",
                   help="Chat template `enable_thinking` variable (Qwen3 convention).")
    g.add_argument("--group-size", type=int, default=8, help="Rollouts per GRPO group (prompt).")
    g.add_argument("--max-groups", type=int, default=2000, help="Maximum number of tasks to sample groups for.")
    g.add_argument("--max-new-tokens", type=int, default=None,
                   help="Generation budget per rollout. Default: seq_len - 512 (at least 32).")
    g.add_argument("--temperature", type=float, default=1.0)
    g.add_argument("--top-p", type=float, default=1.0)
    g.add_argument("--top-k", type=int, default=0, help="0 disables top-k (on-policy sampling).")
    g.add_argument("--gen-batch-size", type=int, default=None,
                   help="Generate each group in chunks of this many rollouts (default: the whole group).")
    g.add_argument("--eos-token-id", type=int, action="append", default=None,
                   help="Extra EOS token id for generation (repeatable).")

    g = p.add_argument_group("selection")
    g.add_argument("--ratios", type=str, default="0.10,0.20,0.30", help="Target active ratios |U|/T.")
    g.add_argument("--modes", type=str, default=",".join(DEFAULT_MODES),
                   help=f"Comma-separated subset of {VALID_MODES}. The verdict needs cdwb, random and no_anchor.")
    g.add_argument("--window-size", type=int, default=32)
    g.add_argument("--num-hops", type=int, default=2)
    g.add_argument("--top-frac", type=float, default=0.05, help="Fraction of response tokens used as decision tokens S.")
    g.add_argument("--depth-power", type=float, default=1.0)

    g = p.add_argument_group("memory and speed")
    g.add_argument("--query-chunk-size", type=int, default=256,
                   help="Queries per transient [H, chunk, T] attention tensor during extraction.")
    g.add_argument("--logit-chunk-size", type=int, default=256,
                   help="Positions per chunk when computing token entropies through the LM head.")
    g.add_argument("--sketch-dim", type=int, default=1 << 16, help="Count-sketch buckets k for mean-level statistics.")
    g.add_argument("--sketch-mode", choices=("auto", "countsketch", "exact"), default="auto",
                   help="auto = exact (full gradients) for models with <= 5e6 parameters, count-sketch otherwise.")
    g.add_argument("--sketch-seed", type=int, default=0)
    g.add_argument("--no-leak", action="store_true",
                   help="Skip the attention-leak diagnostics (saves one forward per configuration; the theory "
                        "criterion becomes INCONCLUSIVE).")
    g.add_argument("--memory-budget-gb", type=float, default=None,
                   help="Device memory budget for the preflight check (default: the CUDA device's total "
                        "memory; no check on CPU).")
    g.add_argument("--skip-memory-check", action="store_true", help="Print the estimate but never refuse to run.")
    g.add_argument("--no-memory-probe", action="store_true",
                   help="Skip the two real backward passes on the longest rollout that test for out-of-memory "
                        "before the run starts (the probe runs on CUDA only).")
    g.add_argument("--print-memory-budget", action="store_true",
                   help="Print the Qwen3-4B memory table of the module docstring and exit.")
    g.add_argument("--save-every", type=int, default=8,
                   help="Save resumable state every N rollouts (0 = never).")
    g.add_argument("--resume", action="store_true", help=f"Continue from <output-dir>/{STATE_FILENAME} (fails if absent).")
    g.add_argument(
        "--resume-if-exists",
        action="store_true",
        help=f"Continue from <output-dir>/{STATE_FILENAME} if present, otherwise start a fresh run.",
    )

    g = p.add_argument_group("precision noise floor")
    g.add_argument("--noise-floor-rollouts", type=int, default=-1,
                   help="Rollouts on which the exact gradient is recomputed in a higher precision "
                        "(bf16 run -> float32, fp32 run -> float64). -1 = auto: 2 for bf16, 0 for fp32, "
                        "1 in --tiny-debug.")
    g.add_argument("--noise-floor-max-seq-len", type=int, default=None,
                   help="Only rollouts up to this length are used for the noise floor (default: any).")
    g.add_argument("--noise-floor-margin", type=float, default=0.05,
                   help="The noise-floor cosine must exceed cosine-threshold + margin (capped below 1).")

    g = p.add_argument_group("verdict")
    g.add_argument("--cosine-threshold", type=float, default=0.90)
    g.add_argument("--gate-max-ratio", type=float, default=0.25, help="The cosine bar applies at |U|/T <= this.")
    g.add_argument("--gate-ratio", type=float, default=None,
                   help="Target ratio the verdict is evaluated at (default: largest of --ratios <= --gate-max-ratio).")
    g.add_argument("--min-superiority-gap", type=float, default=0.0,
                   help="cdwb must beat random / no_anchor by more than this mean paired cosine gap.")
    g.add_argument("--min-leak-spearman", type=float, default=0.0,
                   help="Theory criterion: Spearman(per-layer leak, per-layer gradient error) must exceed this.")
    g.add_argument("--ratio-match-tol", type=float, default=0.01,
                   help="Achieved |U|/T mismatches above this (absolute) are flagged.")
    g.add_argument("--min-rollouts", type=int, default=64, help="Precondition: analysed signal rollouts.")
    g.add_argument("--min-groups", type=int, default=20, help="Precondition: GRPO groups with signal.")
    g.add_argument("--min-median-seq-len", type=int, default=0,
                   help="If > 0, a precondition on the median analysed sequence length (0 = warn only).")
    g.add_argument("--inactive-grad-atol", type=float, default=1e-7)
    g.add_argument("--logit-atol", type=float, default=0.0,
                   help="Max allowed |difference| of forward outputs between the exact and the CDWB pass.")
    g.add_argument("--confidence", type=float, default=0.95)
    g.add_argument("--bootstrap-samples", type=int, default=2000)
    g.add_argument("--throughput-gains", type=str, default="1.1,1.25,1.5,2.0",
                   help="END-TO-END sample-throughput gains M for the compute-normalised MSE comparison "
                        "(NOT learner-step speedups).")
    g.add_argument("--train-groups-per-step", type=int, default=None,
                   help="GRPO groups per optimizer step in training; the MSE ratio is also reported at this batch size.")
    g.add_argument("--exit-code", choices=("auto", "verdict", "zero"), default="auto",
                   help="auto = verdict-based for real runs, 0 for --tiny-debug.")

    g = p.add_argument_group("output")
    g.add_argument("--output-dir", type=str, default="outputs/grad_fidelity")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--quiet", action="store_true", help="Less per-rollout console output.")

    args = p.parse_args(argv)
    resolve_settings(args)
    return args


def _parse_float_list(text: str, name: str) -> list[float]:
    try:
        vals = [float(x.strip()) for x in str(text).split(",") if x.strip()]
    except ValueError as exc:
        raise ConfigError(f"--{name}: cannot parse {text!r} as comma-separated numbers ({exc}).") from exc
    if not vals:
        raise ConfigError(f"--{name} must list at least one value.")
    return vals


def resolve_settings(args: argparse.Namespace) -> None:
    """Validate flags and add derived, JSON-friendly attributes (fail fast on nonsense).

    Adds `ratio_list`, `mode_list`, `throughput_gain_list`, `explicit_num_rollouts` and applies the
    `--tiny-debug` overrides (short sequences, small groups, cheap bootstrap).
    """
    args.ratio_list = _parse_float_list(args.ratios, "ratios")
    for r in args.ratio_list:
        if not 0.0 < r < 1.0:
            raise ConfigError(f"--ratios: every target ratio must be in (0, 1); got {r}.")
    if len(set(args.ratio_list)) != len(args.ratio_list):
        raise ConfigError("--ratios contains duplicates.")
    args.mode_list = [m.strip() for m in str(args.modes).split(",") if m.strip()]
    bad = [m for m in args.mode_list if m not in VALID_MODES]
    if bad or not args.mode_list:
        raise ConfigError(f"--modes: unknown mode(s) {bad}; valid: {VALID_MODES}.")
    if len(set(args.mode_list)) != len(args.mode_list):
        raise ConfigError("--modes contains duplicates.")
    args.throughput_gain_list = _parse_float_list(args.throughput_gains, "throughput-gains")
    if any(not m > 0.0 for m in args.throughput_gain_list):
        raise ConfigError("--throughput-gains must be positive.")
    if not 0.0 < args.top_frac <= 1.0:
        raise ConfigError("--top-frac must be in (0, 1].")
    if not 0.0 < args.confidence < 1.0:
        raise ConfigError("--confidence must be in (0, 1).")
    if args.seq_len < 8:
        raise ConfigError("--seq-len must be at least 8 tokens.")
    if args.group_size < 2:
        raise ConfigError("--group-size must be >= 2 (a single-rollout group has no advantage).")
    if args.query_chunk_size <= 0 or args.logit_chunk_size <= 0 or args.sketch_dim <= 0:
        raise ConfigError("--query-chunk-size, --logit-chunk-size and --sketch-dim must be positive.")
    if args.dataset == "jsonl" and not args.tasks_jsonl and not args.rollouts_jsonl and not args.tiny_debug:
        raise ConfigError("--dataset jsonl needs --tasks-jsonl.")
    if args.gate_ratio is not None and args.gate_ratio not in args.ratio_list:
        raise ConfigError(f"--gate-ratio {args.gate_ratio} is not one of --ratios {args.ratio_list}.")

    args.explicit_num_rollouts = args.num_rollouts is not None
    if args.tiny_debug:
        args.seq_len = min(args.seq_len, 96)
        args.window_size = min(args.window_size, 8)
        args.group_size = min(args.group_size, 2) if args.group_size == 8 else args.group_size
        if args.num_rollouts is None:
            args.num_rollouts = 3 * args.group_size
        args.bootstrap_samples = min(args.bootstrap_samples, 300)
        args.save_every = 0
    elif args.num_rollouts is None:
        args.num_rollouts = 256
    if args.max_new_tokens is None:
        args.max_new_tokens = max(32, args.seq_len - 512) if not args.tiny_debug else max(8, args.seq_len - 8)


# ============================================================================================
# Memory budget
# ============================================================================================


@dataclass(frozen=True)
class ModelDims:
    """Shape parameters of a decoder-only Transformer that determine memory.

    `head_dim * num_heads` may differ from `hidden_size` (Qwen3-4B: 128 * 32 = 4096 vs 2560).
    `qk_norm` is True for architectures with a per-head RMSNorm on Q and K (Qwen3).
    """

    num_params: int
    num_layers: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    qk_norm: bool = True


#: Reference Qwen/Qwen3-4B dimensions (https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json)
#: used for dry-run memory estimates; live runs read dimensions from the loaded model.
QWEN3_4B_DIMS = ModelDims(
    num_params=4_022_468_096,
    num_layers=36,
    hidden_size=2560,
    num_heads=32,
    num_kv_heads=8,
    head_dim=128,
    intermediate_size=9728,
    vocab_size=151_936,
    qk_norm=True,
)


def model_dims(model: torch.nn.Module) -> ModelDims:
    """Read `ModelDims` from a loaded HuggingFace causal LM (config + actual parameter count)."""
    cfg = model.config
    layers = get_decoder_layers(model)
    attn = getattr(layers[0], "self_attn", None)
    num_heads = int(getattr(cfg, "num_attention_heads"))
    head_dim = getattr(attn, "head_dim", None) or getattr(cfg, "head_dim", None) or cfg.hidden_size // num_heads
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return ModelDims(
        num_params=int(num_params),
        num_layers=len(layers),
        hidden_size=int(cfg.hidden_size),
        num_heads=num_heads,
        num_kv_heads=int(getattr(cfg, "num_key_value_heads", None) or num_heads),
        head_dim=int(head_dim),
        intermediate_size=int(getattr(cfg, "intermediate_size", 4 * cfg.hidden_size)),
        vocab_size=int(cfg.vocab_size),
        qk_norm=hasattr(attn, "k_norm"),
    )


def activation_bytes_per_token_layer(dims: ModelDims, dtype_bytes: int) -> float:
    """Bytes autograd keeps alive per token and per decoder layer between forward and backward.

    Counted from the Qwen2/Qwen3 layer code (pre-norm, SwiGLU MLP, RoPE, SDPA with the O(T)
    flash kernel, no T x T tensor): each RMSNorm keeps its float32 input copy and its output
    before and after the gain; the Q and K paths keep the rotated copies; attention keeps its
    inputs and output; the MLP keeps gate, activation, up and their product. An ESTIMATE
    (plus/minus ~30%: allocator behaviour and kernel choice are not modelled), not a measurement.
    """
    b = float(dtype_bytes)
    q_dim = dims.num_heads * dims.head_dim
    kv_dim = dims.num_kv_heads * dims.head_dim

    def norm(dim: int) -> float:
        return (4.0 + 2.0 * b) * dim  # float32 input copy + normalised copy + output

    total = 2.0 * norm(dims.hidden_size)
    total += (norm(q_dim) + norm(kv_dim)) if dims.qk_norm else b * (q_dim + kv_dim)
    total += 2.0 * b * (q_dim + kv_dim)  # RoPE: rotate_half copy and rotated result, for Q and K
    total += b * kv_dim  # V after the detach hook
    total += 2.0 * b * q_dim + 4.0 * dims.num_heads  # attention output (+ contiguous copy), logsumexp
    total += 4.0 * b * dims.intermediate_size  # gate, act(gate), up, product
    return total


def estimate_memory(
    dims: ModelDims,
    seq_len: int,
    precision: str,
    grad_checkpointing: bool,
    *,
    top_frac: float = 0.05,
    query_chunk_size: int = 256,
    logit_chunk_size: int = 256,
    noise_floor_precision: Optional[str] = None,
    noise_floor_checkpointing: bool = True,
    generation_group: int = 0,
    sketch_chunk_elems: int = 1 << 22,
) -> dict[str, float]:
    """Device-memory ESTIMATE in GB (1e9 bytes) for one rollout of `seq_len` tokens.

    Args:
        dims: model shape.
        seq_len: total tokens T of the longest rollout.
        precision: run precision, "bf16" or "fp32" (weights, activations, gradients).
        grad_checkpointing: whether backward passes of the main loop use activation checkpointing.
        top_frac: decision-token fraction (|S| <= top_frac * T rows go through the LM head).
        query_chunk_size, logit_chunk_size: chunk sizes of attention extraction / entropy scoring.
        noise_floor_precision: precision of the noise-floor reference pass ("fp32"/"fp64") or None.
        noise_floor_checkpointing: whether that pass is checkpointed (it is whenever the model
            supports checkpointing).
        generation_group: rollouts generated in one batch (KV cache), 0 if nothing is generated.

    Returns:
        Dict with the components and `peak_main_gb`, `peak_noise_floor_gb`, `peak_generation_gb`,
        `peak_gb` (their maximum) and `math_attention_extra_gb` (additional memory if attention
        materialises T x T probabilities, e.g. `attn_implementation="eager"` or an SDPA fallback
        to the math kernel). Peaks include `MEMORY_SAFETY_FACTOR` on the non-static parts.
        Everything is derived from shapes; nothing was measured on a GPU.
    """
    if precision not in ("bf16", "fp32"):
        raise ValueError(f"precision must be 'bf16' or 'fp32', got {precision!r}.")
    b = _DTYPE_BYTES[precision]
    t = int(seq_len)
    gb = 1e-9
    static_one = dims.num_params * b * gb

    def activations(byts: int, ckpt: bool) -> float:
        per_layer = activation_bytes_per_token_layer(dims, byts) * t
        if ckpt:
            # layer inputs kept for the recompute + one layer's full activations during its backward
            return (dims.num_layers * t * dims.hidden_size * byts + 2.0 * per_layer) * gb
        return dims.num_layers * per_layer * gb

    def quadratic(byts: int, ckpt: bool) -> float:
        # saved attention probabilities per layer (+ one float32 softmax transient)
        per_layer = dims.num_heads * t * t * byts
        return ((1 if ckpt else dims.num_layers) * per_layer + dims.num_heads * t * t * 4.0) * gb

    n_s = max(1, int(math.ceil(top_frac * t)))

    def loss_head(byts: int) -> float:
        return n_s * dims.vocab_size * (12.0 + 2.0 * byts) * gb  # logits, float32 copy, log-probs, 2 grads

    entropy_scoring = logit_chunk_size * dims.vocab_size * (12.0 + b) * gb
    extraction = (
        3.0 * dims.num_heads * query_chunk_size * t * 4.0
        + dims.num_heads * dims.head_dim * t * 4.0
        + activation_bytes_per_token_layer(dims, b) * t  # the dense no-grad forward underneath
    ) * gb
    sketch_tmp = 64.0 * sketch_chunk_elems * gb

    act_main = activations(b, grad_checkpointing)
    # Backward activations, extraction transients, entropy scoring and sketching never coexist.
    dyn_main = max(act_main + loss_head(b), extraction, entropy_scoring, sketch_tmp)
    peak_main = 3.0 * static_one + MEMORY_SAFETY_FACTOR * dyn_main

    peak_nf = 0.0
    act_nf = 0.0
    if noise_floor_precision is not None:
        br = _DTYPE_BYTES[noise_floor_precision]
        act_nf = activations(br, noise_floor_checkpointing)
        # reference-precision weights + their live gradient + the stored run-precision gradient
        peak_nf = dims.num_params * (2.0 * br + b) * gb + MEMORY_SAFETY_FACTOR * (act_nf + loss_head(br) + sketch_tmp)

    peak_gen = 0.0
    if generation_group > 0:
        kv_cache = generation_group * t * dims.num_layers * 2.0 * dims.num_kv_heads * dims.head_dim * b
        peak_gen = static_one + MEMORY_SAFETY_FACTOR * (kv_cache + generation_group * dims.vocab_size * 12.0) * gb

    return {
        "seq_len": float(t),
        "weights_gb": static_one,
        "reference_grad_gb": static_one,
        "live_grad_gb": static_one,
        "activations_gb": act_main,
        "activations_no_checkpoint_gb": activations(b, False),
        "activations_checkpoint_gb": activations(b, True),
        "loss_head_gb": loss_head(b),
        "entropy_scoring_gb": entropy_scoring,
        "attention_extraction_gb": extraction,
        "sketch_fidelity_tmp_gb": sketch_tmp,
        "noise_floor_activations_gb": act_nf,
        "peak_main_gb": peak_main,
        "peak_noise_floor_gb": peak_nf,
        "peak_generation_gb": peak_gen,
        "peak_gb": max(peak_main, peak_nf, peak_gen),
        "math_attention_extra_gb": MEMORY_SAFETY_FACTOR * quadratic(b, grad_checkpointing),
        "math_attention_extra_no_checkpoint_gb": MEMORY_SAFETY_FACTOR * quadratic(b, False),
        "math_attention_extra_checkpoint_gb": MEMORY_SAFETY_FACTOR * quadratic(b, True),
    }


def host_memory_estimate_gb(
    dims: ModelDims, seq_len: int, sketch_dim: int, num_configs: int, num_groups: int,
    top_frac: float, max_ratio: float,
) -> dict[str, float]:
    """Host-RAM estimate: accumulator sketches and head-averaged attention used for selection."""
    acc = 8.0 * sketch_dim * (num_configs + 1) * max(1, num_groups) * 1e-9
    n_q = max(top_frac * seq_len, 0.5 * max_ratio * seq_len)
    attn = dims.num_layers * n_q * seq_len * 4.0 * 2.0 * 1e-9  # hop-1 and hop-2 tensors alive together
    return {"accumulator_gb": acc, "selection_attention_gb": attn}


def format_memory_table(dims: ModelDims = QWEN3_4B_DIMS, seq_lens: Sequence[int] = (4096, 8192)) -> str:
    """The memory table of the module docstring, recomputed from `estimate_memory`."""
    cols = [(t, p) for t in seq_lens for p in ("bf16", "fp32")]
    est = {
        (t, p, ck): estimate_memory(dims, t, p, ck, noise_floor_precision="fp32" if p == "bf16" else None)
        for (t, p) in cols for ck in (False, True)
    }
    rows: list[tuple[str, Callable[[int, str], str]]] = [
        ("weights", lambda t, p: f"{est[(t, p, False)]['weights_gb']:.1f}"),
        ("reference (exact) gradient", lambda t, p: f"{est[(t, p, False)]['reference_grad_gb']:.1f}"),
        ("live gradient", lambda t, p: f"{est[(t, p, False)]['live_grad_gb']:.1f}"),
        ("activations, no checkpointing", lambda t, p: f"{est[(t, p, False)]['activations_no_checkpoint_gb']:.1f}"),
        ("activations, checkpointing", lambda t, p: f"{est[(t, p, False)]['activations_checkpoint_gb']:.1f}"),
        ("loss head on S", lambda t, p: f"{est[(t, p, False)]['loss_head_gb']:.1f}"),
        ("attention-extraction transients", lambda t, p: f"{est[(t, p, False)]['attention_extraction_gb']:.1f}"),
        ("sketch + fidelity temporaries", lambda t, p: f"{est[(t, p, False)]['sketch_fidelity_tmp_gb']:.1f}"),
        ("PEAK main loop, no checkpointing", lambda t, p: f"{est[(t, p, False)]['peak_main_gb']:.1f}"),
        ("PEAK main loop, checkpointing", lambda t, p: f"{est[(t, p, True)]['peak_main_gb']:.1f}"),
        ("PEAK noise-floor pass (fp32 ref)",
         lambda t, p: f"{est[(t, p, True)]['peak_noise_floor_gb']:.1f}" if p == "bf16" else "n/a"),
        ("math-attention extra, no ckpt/ckpt",
         lambda t, p: f"{est[(t, p, False)]['math_attention_extra_no_checkpoint_gb']:.1f}/"
                      f"{est[(t, p, False)]['math_attention_extra_checkpoint_gb']:.1f}"),
    ]
    head = f"{'component (GB)':36s}" + "".join(f"{f'T={t} {p}':>16s}" for t, p in cols)
    lines = [head]
    for name, fn in rows:
        lines.append(f"{name:36s}" + "".join(f"{fn(t, p):>16s}" for t, p in cols))
    return "\n".join(lines)


def decide_memory_plan(
    dims: ModelDims,
    max_seq_len: int,
    precision: str,
    args: argparse.Namespace,
    budget_gb: Optional[float],
    *,
    supports_checkpointing: bool,
    noise_floor_precision: Optional[str],
    quadratic_attention: bool,
    generation_group: int = 0,
) -> dict[str, Any]:
    """Choose gradient checkpointing and fail fast if the configuration cannot fit.

    Args:
        budget_gb: usable device memory in GB, or None for "unknown" (CPU): then nothing is
            refused and `--grad-checkpointing auto` means off.
        quadratic_attention: True if the attention implementation is known to keep T x T
            probabilities (`eager`); the quadratic term is then part of the estimate. For SDPA it
            is only reported as a risk.

    Returns:
        `{"grad_checkpointing": bool, "estimate": {...}, "budget_gb": ..., "fits": bool | None,
        "warnings": [...]}`.

    Raises:
        ConfigError: the estimate exceeds the budget (unless `--skip-memory-check`).
    """
    def est(ckpt: bool) -> dict[str, float]:
        e = estimate_memory(
            dims, max_seq_len, precision, ckpt,
            top_frac=args.top_frac,
            query_chunk_size=args.query_chunk_size,
            logit_chunk_size=args.logit_chunk_size,
            noise_floor_precision=noise_floor_precision,
            noise_floor_checkpointing=supports_checkpointing,
            generation_group=generation_group,
        )
        if quadratic_attention:
            e["peak_main_gb"] += e["math_attention_extra_gb"]
            e["peak_gb"] = max(e["peak_main_gb"], e["peak_noise_floor_gb"], e["peak_generation_gb"])
        return e

    choice = args.grad_checkpointing
    if choice == "on" and not supports_checkpointing:
        raise ConfigError("--grad-checkpointing on: this model class does not support gradient checkpointing.")
    plan_warnings: list[str] = []
    e_off = est(False)
    e_on = est(True) if supports_checkpointing else None
    if choice == "on":
        use_ckpt = True
    elif choice == "off" or budget_gb is None or e_on is None:
        use_ckpt = False
    else:  # auto with a known budget
        use_ckpt = e_off["peak_gb"] > budget_gb
    chosen = e_on if (use_ckpt and e_on is not None) else e_off
    fits: Optional[bool] = None if budget_gb is None else bool(chosen["peak_gb"] <= budget_gb)

    if budget_gb is not None and not quadratic_attention:
        worst = chosen["peak_main_gb"] + chosen["math_attention_extra_gb"]
        if worst > budget_gb:
            plan_warnings.append(
                f"If attention falls back to an O(T^2) kernel the main loop needs about {worst:.0f} GB "
                f"(> {budget_gb:.0f} GB budget). This cannot be checked before running; "
                + ("gradient checkpointing is already on." if use_ckpt else "use --grad-checkpointing on to be safe.")
            )
    if fits is False and not args.skip_memory_check:
        hints = []
        if not use_ckpt and e_on is not None and e_on["peak_gb"] <= budget_gb:
            hints.append("--grad-checkpointing on")
        if precision == "fp32":
            hints.append("--precision bf16")
        hints.append(f"a smaller --seq-len (now {max_seq_len})")
        if chosen["peak_gb"] == chosen["peak_noise_floor_gb"] and chosen["peak_noise_floor_gb"] > chosen["peak_main_gb"]:
            hints.append("--noise-floor-max-seq-len or --noise-floor-rollouts 0 (the verdict is then INCONCLUSIVE)")
        if chosen["peak_gb"] == chosen["peak_generation_gb"] and chosen["peak_generation_gb"] > chosen["peak_main_gb"]:
            hints.append("--gen-batch-size")
        if quadratic_attention:
            hints.append("--attn-implementation sdpa")
        raise ConfigError(
            "This configuration is estimated NOT to fit in device memory, so the run was not started.\n"
            f"  longest rollout T = {max_seq_len}, precision = {precision}, "
            f"gradient checkpointing = {'on' if use_ckpt else 'off'}\n"
            f"  estimated peak = {chosen['peak_gb']:.1f} GB (main loop {chosen['peak_main_gb']:.1f}, "
            f"noise-floor pass {chosen['peak_noise_floor_gb']:.1f}, generation {chosen['peak_generation_gb']:.1f}); "
            f"budget = {budget_gb:.1f} GB\n"
            f"  components: weights {chosen['weights_gb']:.1f} + reference gradient {chosen['reference_grad_gb']:.1f} "
            f"+ live gradient {chosen['live_grad_gb']:.1f} + activations {chosen['activations_gb']:.1f} GB\n"
            f"  options: {'; '.join(hints)}. The estimate is derived from tensor shapes (not measured); "
            "--skip-memory-check runs anyway, --memory-budget-gb overrides the budget."
        )
    return {
        "grad_checkpointing": bool(use_ckpt),
        "estimate": chosen,
        "budget_gb": budget_gb,
        "fits": fits,
        "warnings": plan_warnings,
        "quadratic_attention_assumed": bool(quadratic_attention),
    }


# ============================================================================================
# Model access
# ============================================================================================


def build_tiny_model(
    seed: int,
    device: torch.device,
    arch: str = "qwen2",
    dtype: torch.dtype = torch.float32,
) -> torch.nn.Module:
    """Tiny randomly initialised causal LM for smoke tests (4 layers, 8 heads, GQA 4:1, vocab 256).

    Args:
        arch: "qwen2" (default, as in the original smoke test) or "qwen3" (QK-norm).
    """
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    common = dict(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,  # GQA 4:1 like Qwen3-4B
        max_position_embeddings=512,
        tie_word_embeddings=True,
    )
    if arch == "qwen2":
        model: torch.nn.Module = Qwen2ForCausalLM(Qwen2Config(**common))
    elif arch == "qwen3":
        model = Qwen3ForCausalLM(Qwen3Config(head_dim=16, **common))
    else:
        raise ValueError(f"arch must be 'qwen2' or 'qwen3', got {arch!r}.")
    cast_parameters(model, dtype)
    model.to(device)
    model.eval()
    return model


def cast_parameters(model: torch.nn.Module, dtype: torch.dtype) -> None:
    """Cast every PARAMETER of `model` to `dtype` in place, leaving buffers untouched.

    `model.to(dtype)` would also cast buffers (e.g. RoPE inverse frequencies), and a
    bf16 -> fp32 -> bf16 round trip of the whole module would then silently round those
    buffers. Parameter values that came from bf16 are exactly representable in float32, so
    bf16 -> fp32 -> bf16 on parameters is lossless. Gradients must be cleared first.
    """
    for param in model.parameters():
        if param.grad is not None:
            raise RuntimeError("cast_parameters: clear gradients (zero_grad(set_to_none=True)) first.")
        if param.dtype != dtype and param.is_floating_point():
            param.data = param.data.to(dtype)


def neutralise_dropout(model: torch.nn.Module) -> int:
    """Set every dropout probability to 0 so that train mode (needed for checkpointing) is deterministic.

    Returns the number of modules/attributes changed (0 for stock Qwen checkpoints).
    """
    changed = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout) and module.p > 0:
            module.p = 0.0
            changed += 1
        for attr in ("attention_dropout", "hidden_dropout", "resid_dropout", "embd_dropout"):
            val = getattr(module, attr, None)
            if isinstance(val, float) and val > 0.0:
                setattr(module, attr, 0.0)
                changed += 1
    return changed


def arm_grad_checkpointing(model: torch.nn.Module) -> bool:
    """Enable activation checkpointing on the model object (it is only ACTIVE in `model.train()`).

    Uses `activation_checkpointing_enable()` (transformers >= 5; `use_reentrant=False`), falling
    back to the older `gradient_checkpointing_enable()`. Returns False if unsupported.
    """
    if not getattr(model, "supports_gradient_checkpointing", False):
        return False
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable()
    elif hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    else:
        return False
    return True


class LMSplit:
    """Access to final hidden states and to logits on a SUBSET of positions.

    The loss lives on |S| ~ 5% of the positions, so projecting all T hidden states through the
    LM head (T x vocab logits: 2.5 GB in bf16 at T = 8192 for a 152k vocabulary, plus the same
    again for its gradient) is wasted memory. When the model is `lm_head(body(ids))` -- verified
    numerically at construction on a short input -- `hidden` returns the body's
    `last_hidden_state` `[1, T, d]` and `logits_at` applies the head to the requested rows only.
    Otherwise (`split == False`) `hidden` returns the full logits `[1, T, V]` and `logits_at`
    indexes them (correct, but not memory-bounded).

    `body` is the module to hand to `CDWBContext` and to the attention-extraction functions
    (the decoder stack when split, the full model otherwise).
    """

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.base: Optional[torch.nn.Module] = None
        self.head: Optional[torch.nn.Module] = None
        self.split = False
        base = getattr(model, "base_model", None)
        head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        if isinstance(base, torch.nn.Module) and base is not model and isinstance(head, torch.nn.Module):
            try:
                get_decoder_layers(base)
                self.split = self._validate(base, head)
            except Exception:  # noqa: BLE001 - any failure simply selects the safe fallback
                self.split = False
            if self.split:
                self.base, self.head = base, head

    def _validate(self, base: torch.nn.Module, head: torch.nn.Module) -> bool:
        device = next(self.model.parameters()).device
        vocab = int(self.model.config.vocab_size)
        ids = (torch.arange(6, device=device, dtype=torch.long) * 7 + 3) % vocab
        ids = ids.unsqueeze(0)
        with torch.no_grad():
            full = self.model(input_ids=ids, use_cache=False).logits
            alt = head(base(input_ids=ids, use_cache=False).last_hidden_state)
        if full.shape != alt.shape:
            return False
        scale = float(full.float().abs().max().item()) + 1e-12
        return float((full.float() - alt.float()).abs().max().item()) <= 1e-5 * scale

    @property
    def body(self) -> torch.nn.Module:
        return self.base if self.split and self.base is not None else self.model

    def hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        """`[1, T, d]` final hidden states (split) or `[1, T, V]` logits (fallback)."""
        if self.split:
            return self.base(input_ids=input_ids, use_cache=False).last_hidden_state  # type: ignore[misc]
        return self.model(input_ids=input_ids, use_cache=False).logits

    def logits_at(self, hidden: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Logits `[len(positions), V]` (model dtype) at the given 1-D positions of batch row 0."""
        rows = hidden[0].index_select(0, positions.to(hidden.device))
        return self.head(rows) if self.split else rows  # type: ignore[misc]


def load_model(args: argparse.Namespace, device: torch.device, precision: str) -> tuple[torch.nn.Module, Any]:
    """Load the model (and, when rollouts must be generated, the tokenizer).

    Uses `from_pretrained(name, dtype=...)` (transformers 5 spelling; `torch_dtype` is deprecated
    there) and the optional `attn_implementation` keyword.
    """
    if args.tiny_debug:
        return build_tiny_model(args.seed, device, dtype=_DTYPES[precision]), None
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs: dict[str, Any] = {"dtype": _DTYPES[precision]}
    if args.attn_implementation != "auto":
        kwargs["attn_implementation"] = args.attn_implementation
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs).to(device)
    model.eval()
    tokenizer = None
    if not args.rollouts_jsonl:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
    return model, tokenizer


# ============================================================================================
# Loss on S and decision-token selection
# ============================================================================================


def rlvr_loss_on_S(logits_s: torch.Tensor, targets: torch.Tensor, advantage: float) -> torch.Tensor:
    """Policy-gradient surrogate on the decision tokens: `-A * mean_s log pi(y_{s+1} | y_{<=s})`.

    Args:
        logits_s: `[|S|, V]` logits at the decision positions (any float dtype; the log-softmax
            is evaluated in float32, or float64 for float64 inputs).
        targets: `[|S|]` long, the token following each decision position.
        advantage: scalar GRPO advantage of the rollout.
    """
    work = logits_s if logits_s.dtype == torch.float64 else logits_s.float()
    log_probs = F.log_softmax(work, dim=-1)
    token_lp = log_probs.gather(-1, targets.to(log_probs.device).unsqueeze(-1)).squeeze(-1)
    return -float(advantage) * token_lp.mean()


def compute_rlvr_loss_on_S(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    decision_indices: torch.Tensor,
    advantage: float,
) -> torch.Tensor:
    """Same loss from FULL logits `[1, T, V]` (kept for backward compatibility and as a reference).

    Position s in `decision_indices` predicts `input_ids[:, s + 1]`; positions `>= T - 1` have no
    target and must not be passed (they raise).
    """
    seq_len = input_ids.shape[1]
    if decision_indices.numel() == 0 or int(decision_indices.max()) >= seq_len - 1:
        raise ValueError("decision_indices must be non-empty and < T - 1 (each needs a next-token target).")
    return rlvr_loss_on_S(logits[0, decision_indices, :], input_ids[0, decision_indices + 1], advantage)


@torch.no_grad()
def token_entropies(lm: LMSplit, hidden: torch.Tensor, end: int, chunk_size: int) -> torch.Tensor:
    """Shannon entropy (nats, float32, CPU) of the next-token distribution at positions `[0, end)`.

    The LM head is applied to `chunk_size` positions at a time, so at most
    `chunk_size x vocab` logits exist at once (instead of `T x vocab`).
    """
    out = torch.empty(end, dtype=torch.float32)
    for start in range(0, end, chunk_size):
        stop = min(end, start + chunk_size)
        pos = torch.arange(start, stop, device=hidden.device)
        out[start:stop] = safe_categorical_entropy(lm.logits_at(hidden, pos)).cpu()
    return out


def select_decision_positions(
    scores: torch.Tensor,
    response_start: int,
    top_frac: float,
    loss_end: Optional[int] = None,
) -> torch.Tensor:
    """Decision tokens S: the `top_frac` highest-score positions predicting response tokens.

    In causal LM next-token prediction, position `p` predicts token `p + 1`, so the first
    response token (index `P = response_start`) is predicted at position `max(P - 1, 0)` and
    the last response token (index `T - 1`) is predicted at position `T - 2`. Candidate
    positions are therefore `[max(P - 1, 0), loss_end)` with `loss_end <= T - 1`, matching
    `run_grpo_pilot.py` identically.

    Returns:
        Sorted 1-D LongTensor (CPU). Empty if no valid response-predicting position exists.
    """
    end = int(scores.shape[0]) if loss_end is None else min(int(loss_end), int(scores.shape[0]))
    if end <= 0 or float(top_frac) <= 0.0:
        return torch.empty(0, dtype=torch.long)
    start = max(0, int(response_start) - 1)
    if start >= end:
        return torch.empty(0, dtype=torch.long)
    cand = scores[start:end].detach().float().cpu()
    n = int(cand.numel())
    if n <= 0:
        return torch.empty(0, dtype=torch.long)
    k = max(1, min(n, int(math.ceil(float(top_frac) * n))))
    top = torch.topk(cand, k=k, largest=True, sorted=False).indices
    return torch.sort(top + start).values.to(dtype=torch.long)


def strip_trailing_padding(
    input_ids: torch.Tensor, response_start: int, pad_token_id: Optional[int]
) -> tuple[torch.Tensor, int]:
    """Remove a trailing run of `pad_token_id` from a `[1, T]` rollout.

    If the run is longer than one token, the first token of the run is kept (it is the EOS when
    pad == eos); a single trailing token is never removed (it is a legitimate terminator).
    Returns `(ids, number_of_tokens_removed)`. `pad_token_id=None` is a no-op.
    """
    if pad_token_id is None:
        return input_ids, 0
    row = input_ids[0].tolist()
    run = 0
    while run < len(row) - response_start and row[len(row) - 1 - run] == int(pad_token_id):
        run += 1
    if run <= 1:
        return input_ids, 0
    keep = len(row) - (run - 1)
    return input_ids[:, :keep], run - 1


def build_active_set(
    lm: LMSplit,
    input_ids: torch.Tensor,
    decision_cpu: torch.Tensor,
    attn_sel: Sequence[torch.Tensor],
    mode: str,
    ratio: float,
    args: argparse.Namespace,
    response_start: int,
    seed: int,
) -> ActiveSetResult:
    """`select_active_set` with head-averaged compact attention and a memory-bounded hop-2 callback.

    `attn_sel` is `extract_layer_attentions_for_queries(..., query_indices=S, head_reduce="mean")`
    (`[1, |S|, T]` per layer, on CPU); hop-2 queries are scored through the same call.
    """
    device = input_ids.device

    def _attn_query_fn(queries: torch.Tensor) -> list[torch.Tensor]:
        return extract_layer_attentions_for_queries(
            lm.body,
            input_ids,
            query_indices=queries.to(device=device, dtype=torch.long),
            squeeze_batch=True,
            output_device="cpu",
            head_reduce="mean",
            query_chunk_size=args.query_chunk_size,
        )

    return select_active_set(
        seq_len=int(input_ids.shape[1]),
        decision_indices=decision_cpu,
        attn_weights=attn_sel,
        window_size=args.window_size,
        target_ratio=ratio,
        num_hops=args.num_hops,
        depth_power=args.depth_power,
        mode=mode,
        prompt_end=response_start,
        seed=seed,
        query_indices=decision_cpu,
        attn_query_fn=_attn_query_fn,
    )


# ============================================================================================
# Rollouts
# ============================================================================================


@dataclass
class GateRollout:
    """One rollout to analyse (non-zero advantage). `input_ids` is `[1, T]` on the CPU."""

    rollout_id: str
    group: str
    input_ids: torch.Tensor
    response_start: int
    advantage: float
    orig_seq_len: int
    truncated_by_gate: bool = False

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[1])


@dataclass
class RolloutBatch:
    """Everything the gate needs to know about its rollouts.

    Attributes:
        rollouts: signal rollouts in processing order (the longest one first, so that an
            out-of-memory condition shows up at the start of the run, not hours into it).
        zero_units: `(rollout_id, group, group_is_degenerate)` for zero-advantage rollouts; their
            gradient is exactly zero under every estimator, so they are never back-propagated.
        info: provenance, counts, length statistics and warnings (goes to the JSON).
    """

    rollouts: list[GateRollout]
    zero_units: list[tuple[str, str, bool]]
    info: dict[str, Any]


def assign_synthetic_advantages(groups: Sequence[RolloutGroup], seed: int) -> None:
    """Overwrite all advantages with seeded random +1/-1 (in place). NOT a learning signal."""
    rng = np.random.default_rng(int(seed))
    for g in groups:
        for r in g.rollouts:
            r.advantage = float(rng.choice([-1.0, 1.0]))
        g.advantages = [float(r.advantage) for r in g.rollouts]
        g.degenerate = False


def prepare_rollouts(
    groups: Sequence[RolloutGroup],
    args: argparse.Namespace,
    source: dict[str, Any],
    vocab_size: Optional[int] = None,
) -> RolloutBatch:
    """Turn GRPO groups into the gate's work list, keeping group ids and counting what is dropped.

    Whole groups are taken in order until `--num-rollouts` non-zero-advantage rollouts are
    collected (0 = all). Rollouts longer than `--seq-len` are truncated (or dropped); a truncated
    rollout keeps its advantage and the loss is later placed only on decision tokens of the kept
    prefix. Rollouts with too little response left to hold a decision token are dropped. A group
    that loses any member this way is left out entirely (counted in
    `n_groups_dropped_incomplete`), so every analysed group is complete.

    Raises:
        ConfigError: non-finite advantages, token ids outside the vocabulary, or no usable rollout.
    """
    target = int(args.num_rollouts or 0)
    items: list[GateRollout] = []
    zero_units: list[tuple[str, str, bool]] = []
    kept_originals: list[Rollout] = []
    seen_groups: set[str] = set()
    counts = {
        "n_groups_seen": 0, "n_groups_degenerate": 0, "n_groups_signal": 0, "n_rollouts_seen": 0,
        "n_zero_advantage": 0, "n_truncated_to_seq_len": 0, "n_dropped_overlength": 0,
        "n_dropped_no_response_room": 0, "n_padding_tokens_stripped": 0, "n_groups_dropped_incomplete": 0,
    }
    for g in groups:
        if target > 0 and len(items) >= target:
            break
        gkey = f"g{g.group_id}:{g.task_id}"
        suffix = 1
        while gkey in seen_groups:
            suffix += 1
            gkey = f"g{g.group_id}:{g.task_id}~{suffix}"
        seen_groups.add(gkey)
        counts["n_groups_seen"] += 1
        members: list[GateRollout] = []
        member_originals: list[Rollout] = []
        zeros: list[str] = []
        dropped_any = False
        for j, r in enumerate(g.rollouts):
            counts["n_rollouts_seen"] += 1
            rid = f"{gkey}#{j}"
            adv = float(r.advantage)
            if not math.isfinite(adv):
                raise ConfigError(f"Rollout {rid}: non-finite advantage {adv!r}.")
            if adv == 0.0:
                zeros.append(rid)
                continue
            ids = r.input_ids.detach().to("cpu", dtype=torch.long)
            if ids.ndim != 2 or ids.shape[0] != 1:
                raise ConfigError(f"Rollout {rid}: input_ids must have shape [1, T], got {tuple(ids.shape)}.")
            start = int(r.response_start)
            ids, n_pad = strip_trailing_padding(ids, start, args.pad_token_id)
            counts["n_padding_tokens_stripped"] += n_pad
            orig_len = int(ids.shape[1])
            if vocab_size is not None and int(ids.max()) >= vocab_size:
                raise ConfigError(
                    f"Rollout {rid} contains token id {int(ids.max())} >= model vocabulary {vocab_size}: "
                    "the JSONL was produced with a different tokenizer/model."
                )
            truncated = False
            if orig_len > args.seq_len:
                if args.overlength == "drop":
                    counts["n_dropped_overlength"] += 1
                    dropped_any = True
                    continue
                ids = ids[:, : args.seq_len].contiguous()
                truncated = True
            # Causal position max(P - 1, 0) predicts response token P; require at least 1 response
            # token and sequence length >= 2 (matching run_grpo_pilot.py).
            if int(ids.shape[1]) < 2 or int(ids.shape[1]) - start < 1:
                counts["n_dropped_no_response_room"] += 1
                dropped_any = True
                continue
            if truncated:
                counts["n_truncated_to_seq_len"] += 1
            members.append(GateRollout(rid, gkey, ids, start, adv, orig_len, truncated))
            member_originals.append(r)
        if dropped_any:
            # A group with a missing member no longer has the group gradient it had in training
            # (and is certainly not a zero-gradient unit): leave the whole group out, and say so.
            counts["n_groups_dropped_incomplete"] += 1
            continue
        degenerate = len(members) == 0
        counts["n_groups_degenerate" if degenerate else "n_groups_signal"] += 1
        counts["n_zero_advantage"] += len(zeros)
        zero_units.extend((rid, gkey, degenerate) for rid in zeros)
        items.extend(members)
        kept_originals.extend(member_originals)

    if not items:
        raise ConfigError(
            "No usable rollout with a non-zero advantage "
            f"({counts['n_groups_seen']} groups seen, {counts['n_groups_degenerate']} degenerate, "
            f"{counts['n_dropped_overlength']} rollouts dropped as over-length, "
            f"{counts['n_dropped_no_response_room']} without room for a decision token). "
            "All groups having identical rewards means the policy never (or always) solves the tasks: "
            "use other tasks, more samples per group, or --synthetic-advantages for a plumbing test only."
        )

    # Longest rollout first (fail fast on memory); the rest keep their order.
    longest = max(range(len(items)), key=lambda i: items[i].seq_len)
    items.insert(0, items.pop(longest))

    seq_lens = np.array([it.seq_len for it in items], dtype=np.float64)
    resp_lens = np.array([it.seq_len - it.response_start for it in items], dtype=np.float64)
    info: dict[str, Any] = dict(source)
    info.update(counts)
    info["n_rollouts_used"] = len(items)
    info["n_groups_used"] = len({it.group for it in items})
    info["frac_groups_degenerate"] = (
        counts["n_groups_degenerate"] / counts["n_groups_seen"] if counts["n_groups_seen"] else 0.0
    )
    info["length_stats_original"] = length_stats(kept_originals)
    info["analysed_seq_len"] = {
        "mean": float(seq_lens.mean()), "median": float(np.median(seq_lens)),
        "min": float(seq_lens.min()), "max": float(seq_lens.max()),
    }
    info["analysed_response_len"] = {
        "mean": float(resp_lens.mean()), "median": float(np.median(resp_lens)),
        "min": float(resp_lens.min()), "max": float(resp_lens.max()),
    }
    info["target_regime_tokens"] = list(TARGET_REGIME_TOKENS)
    warn: list[str] = list(source.get("warnings", []))
    med = float(np.median(seq_lens))
    if med < SHORT_ROLLOUT_WARN_TOKENS:
        warn.append(
            f"Rollouts are far shorter than the {TARGET_REGIME_TOKENS[0]}-{TARGET_REGIME_TOKENS[1]} token regime "
            f"CDWB targets: median analysed sequence length {med:.0f} tokens (max {seq_lens.max():.0f}). "
            "Fidelity at |U|/T = 0.2 on short sequences says little about long chain-of-thought rollouts."
        )
    if counts["n_groups_dropped_incomplete"]:
        warn.append(
            f"{counts['n_groups_dropped_incomplete']} group(s) were left out because a member was over-length "
            f"({counts['n_dropped_overlength']}) or had no response left after truncation "
            f"({counts['n_dropped_no_response_room']}); the analysed sample is biased towards shorter rollouts."
        )
    if counts["n_truncated_to_seq_len"]:
        warn.append(
            f"{counts['n_truncated_to_seq_len']} rollout(s) were truncated to --seq-len {args.seq_len}; their loss "
            "covers only decision tokens of the kept prefix."
        )
    if info["length_stats_original"].get("frac_truncated", 0.0) > 0.5:
        warn.append(
            f"{100 * info['length_stats_original']['frac_truncated']:.0f}% of the rollouts hit the generation "
            "budget without EOS/stop string (possibly degenerate text)."
        )
    info["warnings"] = warn
    return RolloutBatch(rollouts=items, zero_units=zero_units, info=info)


def load_groups_from_jsonl(args: argparse.Namespace) -> tuple[list[RolloutGroup], dict[str, Any]]:
    """Read GRPO groups from a `cdwb.rollouts` JSONL file (group ids, rewards, advantages as stored)."""
    path = Path(args.rollouts_jsonl)
    if not path.exists():
        raise ConfigError(f"--rollouts-jsonl {path} does not exist.")
    meta = read_rollouts_meta(path)
    try:
        rollouts = read_rollouts_jsonl(path, device="cpu")
    except ValueError as exc:
        raise ConfigError(
            f"{exc}\n--rollouts-jsonl must be in the cdwb.rollouts format (keys task_id, group_id, prompt_ids, "
            "response_ids, reward, advantage, truncated), e.g. written by cdwb.rollouts.write_rollouts_jsonl."
        ) from exc
    groups = regroup_rollouts(rollouts)
    file_model = meta.get("model", meta.get("model_name"))
    warn: list[str] = []
    if file_model is None:
        warn.append("The rollout JSONL has no model name in its meta line; token ids are assumed to match --model.")
    elif not args.tiny_debug and str(file_model) != str(args.model):
        msg = f"The rollout JSONL was produced by {file_model!r} but --model is {args.model!r}."
        if not args.allow_model_mismatch:
            raise ConfigError(msg + " Token ids and advantages would not match (use --allow-model-mismatch to override).")
        warn.append(msg)
    source = {
        "source": "jsonl",
        "path": str(path),
        "meta": meta,
        "advantages_synthetic": bool(meta.get("advantages_synthetic", False)),
        "advantage_source": "stored in the rollout JSONL (group-normalised rewards computed by its producer)",
        "summary_all_groups": summarize_groups(groups),
        "warnings": warn,
    }
    return groups, source


def generate_groups(
    model: torch.nn.Module, tokenizer: Any, args: argparse.Namespace, out_dir: Path
) -> tuple[list[RolloutGroup], dict[str, Any]]:
    """Sample GRPO groups from a TRAIN split through `cdwb.rollouts` and save them for reuse."""
    if args.dataset == "gsm8k":
        tasks = load_gsm8k("train", limit=args.max_groups, shuffle_seed=args.seed)
    else:
        tasks = load_jsonl_tasks(args.tasks_jsonl, "train", limit=args.max_groups, shuffle_seed=args.seed)
    assert_train_split(tasks)
    enable_thinking = {"default": None, "true": True, "false": False}[args.enable_thinking]
    t0 = time.time()

    def _progress(group: RolloutGroup) -> None:
        if not args.quiet:
            print(
                f"  [generate] group {group.group_id}: pass_rate={group.pass_rate:.2f} "
                f"degenerate={group.degenerate} ({time.time() - t0:.0f}s)",
                flush=True,
            )

    groups = collect_groups(
        model,
        tokenizer,
        tasks,
        group_size=args.group_size,
        max_new_tokens=args.max_new_tokens,
        min_signal_rollouts=args.num_rollouts if args.num_rollouts else None,
        seed=args.seed,
        on_group=_progress,
        kind=args.model_kind,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        enable_thinking=enable_thinking,
        eos_token_ids=args.eos_token_id,
        batch_size=args.gen_batch_size,
    )
    sampling = {
        "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
        "max_new_tokens": args.max_new_tokens, "group_size": args.group_size, "seed": args.seed,
        "model_kind": args.model_kind, "enable_thinking": args.enable_thinking,
    }
    path = out_dir / ROLLOUTS_FILENAME
    write_rollouts_jsonl(
        path, groups,
        meta={"model": args.model, "dataset": args.dataset, "split": "train", "sampling": sampling,
              "advantages_synthetic": False, "producer": "eval_grad_fidelity.py"},
    )
    warn: list[str] = []
    n_signal = len(signal_rollouts(groups))
    if args.num_rollouts and n_signal < args.num_rollouts:
        warn.append(
            f"Only {n_signal} non-zero-advantage rollouts were obtained from {len(groups)} groups "
            f"(requested {args.num_rollouts}; --max-groups {args.max_groups} tasks exhausted)."
        )
    if (args.temperature, args.top_p, args.top_k) != (1.0, 1.0, 0):
        warn.append(
            f"Sampling used temperature={args.temperature}, top_p={args.top_p}, top_k={args.top_k}: rollouts are "
            "off-policy with respect to a loss built from full-softmax log-probabilities."
        )
    source = {
        "source": "generated",
        "dataset": args.dataset,
        "split": "train",
        "saved_to": str(path),
        "sampling": sampling,
        "advantages_synthetic": False,
        "advantage_source": "verified rewards, GRPO group-normalised (cdwb.rollouts.sample_group)",
        "summary_all_groups": summarize_groups(groups),
        "generation_seconds": round(time.time() - t0, 1),
        "warnings": warn,
    }
    return groups, source


def tiny_debug_groups(model: torch.nn.Module, args: argparse.Namespace) -> tuple[list[RolloutGroup], dict[str, Any]]:
    """Synthetic token-level GRPO groups for the smoke test (same structures as the real path)."""
    n_groups = max(1, int(math.ceil(args.num_rollouts / args.group_size)))
    tasks = make_synthetic_tasks(n_groups, "train", seed=args.seed)
    prompt_len = len(tasks[0].prompt_ids or ())
    groups = collect_groups(
        model,
        None,
        tasks,
        group_size=args.group_size,
        max_new_tokens=max(4, min(args.max_new_tokens, args.seq_len - prompt_len)),
        num_groups=n_groups,
        seed=args.seed,
    )
    source = {
        "source": "tiny_debug_synthetic_task",
        "advantages_synthetic": True,
        "advantage_source": (
            "toy token-level task of cdwb.rollouts with parity-shaped reward on a random tiny model "
            "(group-normalised, but not a real task reward)"
        ),
        "summary_all_groups": summarize_groups(groups),
        "warnings": [],
    }
    return groups, source


# ============================================================================================
# Streaming state
# ============================================================================================


class GateState:
    """Everything that persists across rollouts. Nothing in here scales with the parameter count.

    * `acc`: `GradStatsAccumulator` holding one sketch vector per (configuration, GRPO group).
    * `records`: one dict of scalars / per-layer lists per (rollout, mode, ratio).
    * `rollout_info`: one dict of scalars per rollout.
    * `noise_floor`: one dict per noise-floor rollout.
    Full gradients are never stored here: the exact gradient of the CURRENT rollout lives on the
    device only while that rollout is processed.
    """

    def __init__(self, sketcher: GradientSketcher) -> None:
        self.sketcher = sketcher
        self.acc = GradStatsAccumulator(exact_name=EXACT_NAME, sketcher=sketcher)
        self.records: list[dict[str, Any]] = []
        self.rollout_info: list[dict[str, Any]] = []
        self.noise_floor: list[dict[str, Any]] = []
        self.sketch_dim: Optional[int] = None

    @property
    def done_ids(self) -> set[str]:
        return {r["rollout_id"] for r in self.rollout_info}

    def add_sketch(self, config: str, sketch: torch.Tensor, rollout_id: str, group: str) -> None:
        if self.sketch_dim is None:
            self.sketch_dim = int(sketch.shape[0])
        self.acc.add(config, sketch, rollout_id, group)

    def to_payload(self, fingerprint: dict[str, Any]) -> dict[str, Any]:
        return {
            "fingerprint": fingerprint,
            "records": self.records,
            "rollout_info": self.rollout_info,
            "noise_floor": self.noise_floor,
            "sketch_dim": self.sketch_dim,
            "acc": self.acc.state_dict(),
        }

    def load_payload(self, payload: dict[str, Any]) -> None:
        self.records = list(payload["records"])
        self.rollout_info = list(payload["rollout_info"])
        self.noise_floor = list(payload["noise_floor"])
        self.sketch_dim = payload["sketch_dim"]
        self.acc.load_state_dict(payload["acc"])

    def commit_rollout(
        self,
        sketches: Sequence[tuple[str, torch.Tensor]],
        records: Sequence[dict[str, Any]],
        info: dict[str, Any],
        rollout_id: str,
        group: str,
    ) -> None:
        """Atomically commit a completed rollout's sketches, records, and metadata.

        Snapshots accumulator state and rolls back completely on any `BaseException` so an
        interruption mid-commit can never leave partial sketches in `self.acc`.
        """
        import copy

        acc_snapshot = copy.deepcopy(self.acc.state_dict())
        prev_sketch_dim = self.sketch_dim
        prev_rec_len = len(self.records)
        prev_info_len = len(self.rollout_info)
        try:
            for name, sketch in sketches:
                self.add_sketch(name, sketch, rollout_id, group)
            self.records.extend(records)
            self.rollout_info.append(info)
        except BaseException:
            self.acc.load_state_dict(acc_snapshot)
            self.sketch_dim = prev_sketch_dim
            del self.records[prev_rec_len:]
            del self.rollout_info[prev_info_len:]
            raise


def config_name(mode: str, ratio: float) -> str:
    """Accumulator configuration name, e.g. `cdwb@0.2`."""
    return f"{mode}@{ratio:g}"


def _canonical_batch_digest(batch: "RolloutBatch") -> str:
    """BLAKE2b digest binding rollout IDs, groups, tokens, response boundaries, and advantages."""
    import hashlib

    h = hashlib.blake2b(digest_size=16)
    for it in sorted(batch.rollouts, key=lambda r: r.rollout_id):
        meta = (
            f"{it.rollout_id}\x00{it.group}\x00{int(it.response_start)}\x00"
            f"{int(it.orig_seq_len)}\x00{int(it.truncated_by_gate)}\x00{float(it.advantage):.17g}\x00"
        )
        h.update(meta.encode("utf-8"))
        h.update(it.input_ids.detach().to("cpu", dtype=torch.int64).contiguous().numpy().tobytes())
    for rid, gkey, degen in sorted(batch.zero_units):
        h.update(f"Z\x00{rid}\x00{gkey}\x00{int(degen)}\x00".encode("utf-8"))
    return h.hexdigest()


def state_fingerprint(
    args: argparse.Namespace,
    precision: str,
    sketcher: GradientSketcher,
    batch: Optional["RolloutBatch"] = None,
    attn_impl: Optional[str] = None,
) -> dict[str, Any]:
    """Settings that must match for `--resume` (anything that changes data, objective, or sketches)."""
    resolved_jsonl = str(Path(args.rollouts_jsonl).resolve()) if getattr(args, "rollouts_jsonl", None) else None
    return {
        "model": "tiny-debug" if args.tiny_debug else args.model,
        "precision": precision,
        "attn_implementation": attn_impl if attn_impl is not None else getattr(args, "attn_implementation", None),
        "ratios": list(args.ratio_list),
        "modes": list(args.mode_list),
        "window_size": args.window_size,
        "num_hops": args.num_hops,
        "top_frac": args.top_frac,
        "depth_power": args.depth_power,
        "seq_len": args.seq_len,
        "overlength": getattr(args, "overlength", None),
        "pad_token_id": getattr(args, "pad_token_id", None),
        "rollouts_jsonl": resolved_jsonl,
        "synthetic_advantages": bool(getattr(args, "synthetic_advantages", False)),
        "batch_digest": _canonical_batch_digest(batch) if batch is not None else None,
        "seed": args.seed,
        "sketch": sketcher.describe(),
        "no_leak": bool(args.no_leak),
    }


def save_state(state: GateState, path: Path, fingerprint: dict[str, Any]) -> None:
    """Atomically write the resumable state (records + sketches; a few MB to a few hundred MB)."""
    tmp = path.with_suffix(".tmp")
    torch.save(state.to_payload(fingerprint), tmp)
    os.replace(tmp, path)


def load_state(state: GateState, path: Path, fingerprint: dict[str, Any]) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("fingerprint") != fingerprint:
        raise ConfigError(
            f"--resume: {path} was written with different settings.\n  saved:   {payload.get('fingerprint')}\n"
            f"  current: {fingerprint}"
        )
    state.load_payload(payload)


# ============================================================================================
# Gradient passes
# ============================================================================================


def _rollout_seed(base_seed: int, rollout_id: str) -> int:
    return (int(base_seed) + zlib.crc32(rollout_id.encode("utf-8"))) % (2**31 - 1)


def _loss_backward(
    model: torch.nn.Module,
    lm: LMSplit,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    targets: torch.Tensor,
    advantage: float,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """One forward + backward of the loss on S. Returns (final output, logits on S, loss), detached.

    The caller is responsible for `zero_grad` and for being inside `CDWBContext` if desired.
    """
    hidden = lm.hidden(input_ids)
    logits_s = lm.logits_at(hidden, positions)
    loss = rlvr_loss_on_S(logits_s, targets, advantage)
    loss.backward()
    return hidden.detach(), logits_s.detach(), float(loss.detach().item())


def prepare_decision_tokens(
    lm: LMSplit, input_ids: torch.Tensor, response_start: int, args: argparse.Namespace
) -> torch.Tensor:
    """Scoring forward (no grad) + entropy-based decision-token selection. Returns sorted S on CPU.

    S is a subset of `[response_start, T - 1)`: prompt positions and the last position (which
    has no next-token target) are excluded; because rollouts are unpadded and truncation removes
    the tail, no position of S is padding or beyond a truncated response.
    """
    seq_len = int(input_ids.shape[1])
    with torch.no_grad():
        hidden = lm.hidden(input_ids)
        entropy = token_entropies(lm, hidden, seq_len - 1, args.logit_chunk_size)
    del hidden
    return select_decision_positions(entropy, response_start, args.top_frac, loss_end=seq_len - 1)


def stream_exact_gradient(
    state: GateState, model: torch.nn.Module, rollout_id: str, group: str
) -> dict[str, torch.Tensor]:
    """Consume the model's live EXACT gradient: sketch it into the accumulator and return it as the
    on-device reference (`.grad` tensors are taken zero-copy; `param.grad` becomes None).

    The returned dict is the only gradient-sized object the gate keeps, and only until the
    caller drops it at the end of the rollout.
    """
    state.add_sketch(EXACT_NAME, state.sketcher.sketch_grads(model), rollout_id, group)
    return snapshot_grads_on_device(model, steal=True)


def stream_approx_gradient(
    state: GateState,
    model: torch.nn.Module,
    reference: dict[str, torch.Tensor],
    rollout_id: str,
    group: str,
    mode: str,
    ratio: float,
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    """Consume the model's live APPROXIMATE gradient of one (rollout, mode, ratio).

    Computes the exact per-rollout fidelity against `reference` on the device, sketches the
    gradient into the accumulator under `config_name(mode, ratio)` and appends one record of
    scalars / per-layer lists (`diagnostics` is merged in). The gradient itself is not kept.
    """
    fid = grad_fidelity_on_device(reference, model)
    state.add_sketch(config_name(mode, ratio), state.sketcher.sketch_grads(model), rollout_id, group)
    per_layer = fid["per_layer"]
    record = {
        "rollout_id": rollout_id,
        "group": group,
        "mode": mode,
        "ratio": float(ratio),
        "cosine": float(fid["cosine"]),
        "rel_l2": float(fid["rel_l2"]),
        "exact_norm": float(fid["exact_norm"]),
        "approx_norm": float(fid["approx_norm"]),
        "per_layer_rel_l2": [float(per_layer[i]["rel_l2"]) for i in sorted(per_layer)],
        "per_layer_cosine": [float(per_layer[i]["cosine"]) for i in sorted(per_layer)],
    }
    record.update(diagnostics)
    state.records.append(record)
    return record


def process_rollout(
    model: torch.nn.Module,
    lm: LMSplit,
    item: GateRollout,
    args: argparse.Namespace,
    state: GateState,
    head_sens: Optional[list[torch.Tensor]],
    device: torch.device,
) -> dict[str, Any]:
    """Exact gradient + every (mode, ratio) CDWB gradient of ONE rollout, streamed into `state`.

    Device memory while this runs: weights, the stolen exact gradient (one gradient-sized copy,
    freed on return), the live gradient of the current backward and its activations. Returns the
    per-rollout info dict (also appended to `state.rollout_info`).
    """
    t_start = time.time()
    ids = item.input_ids.to(device)
    seq_len = int(ids.shape[1])
    num_layers = len(get_decoder_layers(lm.body))

    decision_cpu = prepare_decision_tokens(lm, ids, item.response_start, args)
    if decision_cpu.numel() == 0:
        raise RuntimeError(f"Rollout {item.rollout_id}: no decision token could be selected.")
    positions = decision_cpu.to(device)
    targets = ids[0, positions + 1]

    attn_sel = extract_layer_attentions_for_queries(
        lm.body, ids, query_indices=positions, squeeze_batch=True, output_device="cpu",
        head_reduce="mean", query_chunk_size=args.query_chunk_size,
    )

    # ---- exact gradient of the loss on S ---------------------------------------------------
    # Stage sketches and records locally and commit atomically once every config of this rollout
    # succeeds, so an interruption never leaves partial sketches in `state.acc`.
    pending_sketches: list[tuple[str, torch.Tensor]] = []
    pending_records: list[dict[str, Any]] = []

    model.zero_grad(set_to_none=True)
    ref_out, ref_logits, loss_val = _loss_backward(model, lm, ids, positions, targets, item.advantage)
    if not math.isfinite(loss_val):
        raise RuntimeError(f"Rollout {item.rollout_id}: non-finite loss {loss_val}.")
    pending_sketches.append((EXACT_NAME, state.sketcher.sketch_grads(model)))
    reference = snapshot_grads_on_device(model, steal=True)  # param.grad is now None
    exact_norm: Optional[float] = None

    seed = _rollout_seed(args.seed, item.rollout_id)
    for mode in args.mode_list:
        for ratio in args.ratio_list:
            active = build_active_set(lm, ids, decision_cpu, attn_sel, mode, ratio, args, item.response_start, seed)
            mask = active.active_mask.to(device)

            model.zero_grad(set_to_none=True)
            with CDWBContext(lm.body, mask, record_hidden_grads=True, hidden_grad_reduce="token_norm") as ctx:
                out, logits_s, _ = _loss_backward(model, lm, ids, positions, targets, item.advantage)
                hidden_grads = ctx.hidden_grads  # read after backward (a new dict per forward)
            max_out_diff = float((out.float() - ref_out.float()).abs().max().item())
            max_logit_diff = float((logits_s.float() - ref_logits.float()).abs().max().item())
            del out, logits_s

            zero_ok, max_inactive = verify_inactive_grad_zero(hidden_grads, mask, atol=args.inactive_grad_atol)
            max_active = max(float(g[0][mask].max().item()) for g in hidden_grads.values())

            leak_u: Optional[list[float]] = None
            leak_p: Optional[list[float]] = None
            leak_max: Optional[list[float]] = None
            if not args.no_leak:
                tail = extract_inactive_attention_mass(
                    lm.body, ids, mask, query_chunk_size=args.query_chunk_size
                )
                leak_u = [float(x) for x in compute_adjoint_weighted_leak_from_tail_mass(tail, hidden_grads, mask)]
                leak_max = [float(x) for x in compute_max_attention_leak_from_tail_mass(tail, mask)]
                if head_sens is not None:
                    leak_p = [
                        float(x)
                        for x in compute_adjoint_weighted_leak_from_tail_mass(
                            tail, hidden_grads, mask, head_sensitivities=head_sens
                        )
                    ]
                del tail

            fid = grad_fidelity_on_device(reference, model)
            pending_sketches.append((config_name(mode, ratio), state.sketcher.sketch_grads(model)))
            per_layer = fid["per_layer"]
            record: dict[str, Any] = {
                "rollout_id": item.rollout_id,
                "group": item.group,
                "mode": mode,
                "ratio": float(ratio),
                "cosine": float(fid["cosine"]),
                "rel_l2": float(fid["rel_l2"]),
                "exact_norm": float(fid["exact_norm"]),
                "approx_norm": float(fid["approx_norm"]),
                "per_layer_rel_l2": [float(per_layer[i]["rel_l2"]) for i in sorted(per_layer)],
                "per_layer_cosine": [float(per_layer[i]["cosine"]) for i in sorted(per_layer)],
                "seq_len": seq_len,
                "num_active": int(active.active_indices.numel()),
                "active_ratio": float(active.active_ratio),
                "num_window": int(active.window_indices.numel()),
                "num_anchor": int(active.anchor_indices.numel()),
                "leak_uniform_heads": leak_u,
                "leak_weight_norm_proxy": leak_p,
                "max_attention_leak": leak_max,
                "inactive_grad_zero": bool(zero_ok),
                "max_inactive_grad": float(max_inactive),
                "max_active_grad": float(max_active),
                "num_layers_recorded": int(len(hidden_grads)),
                "num_layers": int(num_layers),
                "max_output_diff": max_out_diff,
                "max_logit_diff": max_logit_diff,
            }
            pending_records.append(record)
            if exact_norm is None:
                exact_norm = float(record["exact_norm"])
            del hidden_grads, mask
            model.zero_grad(set_to_none=True)

    del reference, ref_out, ref_logits, attn_sel
    info = {
        "rollout_id": item.rollout_id,
        "group": item.group,
        "seq_len": seq_len,
        "response_start": int(item.response_start),
        "orig_seq_len": int(item.orig_seq_len),
        "truncated_by_gate": bool(item.truncated_by_gate),
        "advantage": float(item.advantage),
        "num_decision_tokens": int(decision_cpu.numel()),
        "loss": loss_val,
        "exact_norm": exact_norm,
        "seconds": round(time.time() - t_start, 3),
    }
    state.commit_rollout(pending_sketches, pending_records, info, item.rollout_id, item.group)
    return info


def measure_noise_floor(
    model: torch.nn.Module,
    lm: LMSplit,
    item: GateRollout,
    args: argparse.Namespace,
    device: torch.device,
    run_precision: str,
    ref_precision: str,
    checkpointing_armed: bool,
) -> dict[str, Any]:
    """Cosine between the exact gradient in the run precision and in a higher precision.

    Same rollout, same decision tokens, same weights (the run-precision values, which are exactly
    representable in the higher precision); only the arithmetic precision of the forward/backward
    differs. The cosine is the CEILING against which approximate-gradient cosines must be read:
    part of any measured "error" below it is rounding, not CDWB.

    The higher-precision pass runs with gradient checkpointing whenever the model supports it
    (checkpointing does not change the gradient), so that it fits where the run precision fits.
    Parameters are cast with `cast_parameters` (buffers untouched) and cast back afterwards; the
    round trip is lossless for bf16 <-> fp32 and fp32 <-> fp64.
    """
    was_training = model.training
    ids = item.input_ids.to(device)
    decision_cpu = prepare_decision_tokens(lm, ids, item.response_start, args)
    positions = decision_cpu.to(device)
    targets = ids[0, positions + 1]

    model.zero_grad(set_to_none=True)
    _loss_backward(model, lm, ids, positions, targets, item.advantage)
    run_grads = snapshot_grads_on_device(model, steal=True)
    try:
        cast_parameters(model, _DTYPES[ref_precision])
        if checkpointing_armed:
            model.train()
        _loss_backward(model, lm, ids, positions, targets, item.advantage)
        fid = grad_fidelity_on_device(run_grads, model)
    finally:
        model.zero_grad(set_to_none=True)
        del run_grads
        cast_parameters(model, _DTYPES[run_precision])
        model.train(was_training)
    hi_norm = float(fid["approx_norm"])
    return {
        "rollout_id": item.rollout_id,
        "seq_len": int(ids.shape[1]),
        "run_precision": run_precision,
        "reference_precision": ref_precision,
        "cosine": float(fid["cosine"]),
        "rel_l2_vs_reference": float(fid["diff_norm"] / hi_norm) if hi_norm > 0 else float("nan"),
        "run_precision_norm": float(fid["exact_norm"]),
        "reference_precision_norm": hi_norm,
        "checkpointed": bool(checkpointing_armed),
    }


#: Out-of-memory exception class of the installed torch (`torch.OutOfMemoryError` since 2.5).
OutOfMemoryError = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError


def _free_device_memory(model: torch.nn.Module, device: torch.device) -> None:
    model.zero_grad(set_to_none=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def probe_memory(
    model: torch.nn.Module, lm: LMSplit, item: GateRollout, args: argparse.Namespace, device: torch.device
) -> dict[str, Any]:
    """Run the peak-memory configuration of the main loop once, on one (the longest) rollout.

    Exact backward -> keep its gradient on the device -> a second backward under `CDWBContext`
    (largest target ratio, random active set) -> on-device fidelity. Nothing is recorded. Lets
    an out-of-memory condition surface before any result is accumulated; the caller decides
    what to do with `OutOfMemoryError`.

    Returns `{"seq_len", "peak_gpu_memory_gb" (None on CPU), "seconds"}`.
    """
    t0 = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    ids = item.input_ids.to(device)
    decision_cpu = prepare_decision_tokens(lm, ids, item.response_start, args)
    positions = decision_cpu.to(device)
    targets = ids[0, positions + 1]
    model.zero_grad(set_to_none=True)
    _loss_backward(model, lm, ids, positions, targets, item.advantage)
    reference = snapshot_grads_on_device(model, steal=True)
    active = select_active_set(
        seq_len=int(ids.shape[1]), decision_indices=decision_cpu, attn_weights=None,
        target_ratio=max(args.ratio_list), mode="random", seed=0,
    )
    mask = active.active_mask.to(device)
    with CDWBContext(lm.body, mask, record_hidden_grads=True, hidden_grad_reduce="token_norm"):
        _loss_backward(model, lm, ids, positions, targets, item.advantage)
    grad_fidelity_on_device(reference, model)
    del reference
    model.zero_grad(set_to_none=True)
    peak = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None
    return {"seq_len": int(ids.shape[1]), "peak_gpu_memory_gb": peak, "seconds": round(time.time() - t0, 2)}


def run_fidelity(
    model: torch.nn.Module,
    lm: LMSplit,
    batch: RolloutBatch,
    args: argparse.Namespace,
    state: GateState,
    device: torch.device,
    *,
    on_rollout_end: Optional[Callable[[int, GateRollout, GateState], None]] = None,
    save_fn: Optional[Callable[[], None]] = None,
) -> None:
    """Main loop: process every rollout not already in `state` (streaming; resumable).

    Args:
        on_rollout_end: optional callback `(index, rollout, state)` after each rollout (tests use
            it to check that no gradient-sized tensor survives a rollout).
        save_fn: optional callable that persists `state` (called every `--save-every` rollouts and
            when the loop is interrupted by an exception, before re-raising).
    """
    head_sens: Optional[list[torch.Tensor]] = None
    if not args.no_leak:
        try:
            head_sens = head_sensitivity_weight_norm_proxy(lm.body)
        except (ValueError, AttributeError, RuntimeError):
            head_sens = None  # architecture without o_proj / v_proj: proxy-weighted leak not reported

    done = state.done_ids
    todo = [it for it in batch.rollouts if it.rollout_id not in done]
    n_total = len(batch.rollouts)
    t0 = time.time()
    try:
        for k, item in enumerate(todo):
            info = process_rollout(model, lm, item, args, state, head_sens, device)
            idx = n_total - len(todo) + k + 1
            if not args.quiet:
                elapsed = time.time() - t0
                eta = elapsed / (k + 1) * (len(todo) - k - 1)
                recs = [r for r in state.records[-len(args.mode_list) * len(args.ratio_list):] if r["mode"] == "cdwb"]
                cdwb_txt = " ".join(f"cdwb@{r['ratio']:g}:cos={r['cosine']:.4f}" for r in recs)
                peak = ""
                if device.type == "cuda":
                    peak = f" peak_mem={torch.cuda.max_memory_allocated(device) / 1e9:.1f}GB"
                print(
                    f"  [{idx}/{n_total}] {item.rollout_id} T={info['seq_len']} |S|={info['num_decision_tokens']} "
                    f"{cdwb_txt} {info['seconds']:.1f}s eta={eta / 60:.1f}min{peak}",
                    flush=True,
                )
            if on_rollout_end is not None:
                on_rollout_end(idx - 1, item, state)
            if save_fn is not None and args.save_every > 0 and (k + 1) % args.save_every == 0:
                save_fn()
    except BaseException:
        model.zero_grad(set_to_none=True)
        if save_fn is not None and state.rollout_info:
            # drop partial records of the interrupted rollout so that the saved state is consistent
            finished = state.done_ids
            state.records = [r for r in state.records if r["rollout_id"] in finished]
            try:
                save_fn()
                print(f"[interrupted] state of {len(finished)} finished rollout(s) saved; rerun with --resume.",
                      file=sys.stderr, flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[interrupted] could not save state: {exc}", file=sys.stderr, flush=True)
        raise


# ============================================================================================
# Aggregation
# ============================================================================================


def _ci_dict(ci: ConfidenceInterval) -> dict[str, Any]:
    d = ci.to_dict()
    d["ci"] = [d.get("lo"), d.get("hi")]
    return d


def _fmt(x: Any, digits: int = 4) -> str:
    if x is None:
        return "n/a"
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not math.isfinite(xf):
        return "n/a" if math.isnan(xf) else ("inf" if xf > 0 else "-inf")
    return f"{xf:.{digits}g}"


def _pct(x: Any) -> str:
    return "n/a" if x is None else f"{100.0 * float(x):.0f}%"


def to_jsonable(obj: Any) -> Any:
    """Recursively convert to strict JSON types (non-finite floats -> None, keys -> str)."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (bool, str)) or obj is None:
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, torch.Tensor):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def choose_gate_ratio(args: argparse.Namespace) -> Optional[float]:
    """The target ratio the verdict is evaluated at (None if no ratio is within the gate)."""
    if args.gate_ratio is not None:
        return float(args.gate_ratio)
    ok = [r for r in args.ratio_list if r <= args.gate_max_ratio + 1e-12]
    return max(ok) if ok else None


def _records_by_config(records: Sequence[dict[str, Any]]) -> dict[tuple[str, float], dict[str, dict[str, Any]]]:
    out: dict[tuple[str, float], dict[str, dict[str, Any]]] = {}
    for r in records:
        out.setdefault((r["mode"], float(r["ratio"])), {})[r["rollout_id"]] = r
    return out


def _paired_comparison(
    cand: dict[str, dict[str, Any]],
    base: dict[str, dict[str, Any]],
    args: argparse.Namespace,
    min_gap: float,
) -> dict[str, Any]:
    """Paired per-rollout cosine difference (candidate - baseline) with a cluster CI."""
    ids = [rid for rid in cand if rid in base]
    cos_c = [cand[r]["cosine"] for r in ids]
    cos_b = [base[r]["cosine"] for r in ids]
    groups = [cand[r]["group"] for r in ids]
    ci = paired_diff_ci(
        cos_c, cos_b, groups=groups, confidence=args.confidence, n_boot=args.bootstrap_samples, seed=args.seed
    )
    ratio_diff = float(np.mean([cand[r]["active_ratio"] - base[r]["active_ratio"] for r in ids])) if ids else float("nan")
    rel_ci = paired_diff_ci(
        [cand[r]["rel_l2"] for r in ids], [base[r]["rel_l2"] for r in ids], groups=groups,
        confidence=args.confidence, n_boot=args.bootstrap_samples, seed=args.seed,
    )
    return {
        "n": len(ids),
        "n_groups": len(set(groups)),
        "cosine_diff": _ci_dict(ci),
        "rel_l2_diff": _ci_dict(rel_ci),
        "active_ratio_diff_mean": ratio_diff,
        "ratio_matched": bool(math.isfinite(ratio_diff) and abs(ratio_diff) <= args.ratio_match_tol),
        "candidate_has_larger_active_set": bool(math.isfinite(ratio_diff) and ratio_diff > args.ratio_match_tol),
        "decision": superiority_decision(ci, min_gap),
        "min_detectable_diff": mdd_from_se(ci.se) if ci.se is not None else None,
    }


def _spearman_block(
    xs: Sequence[float], ys: Sequence[float], groups: Sequence[str], args: argparse.Namespace
) -> dict[str, Any]:
    if len(xs) < 3:
        return {"rho": None, "ci": [None, None], "n": len(xs), "n_groups": len(set(groups)), "n_dropped": 0}
    ci = spearman_ci(
        xs, ys, groups=groups, confidence=args.confidence,
        n_boot=min(args.bootstrap_samples, 1000), seed=args.seed, nan_policy="omit",
    )
    d = _ci_dict(ci)
    return {"rho": d["estimate"], "ci": d["ci"], "n": d["n"], "n_groups": d["n_units"],
            "n_dropped": d["n_dropped"], "method": d["method"], "confidence": d["confidence"]}


def _theory_alignment(
    records: Sequence[dict[str, Any]], args: argparse.Namespace, gate_ratio: Optional[float]
) -> dict[str, Any]:
    """Rank correlation between per-layer leak and per-layer relative gradient error.

    Points are (rollout, mode, layer) triples at a FIXED target ratio (so that the trivial
    "both shrink as the active set grows" effect cannot produce the correlation), pooled over
    rollouts, modes and layers; the CI is a cluster bootstrap over GRPO groups. Additionally:
    the same pooled over all ratios, the per-layer correlations (which remove the depth trend),
    and the correlation with the mean leak of layers >= l (errors at layer l are caused by cuts
    at layer l and above).
    """
    note = (
        "leak_uniform_heads is the adjoint-norm-weighted attention mass on inactive keys with ALL heads "
        "weighted equally (C_{l,h} = 1). That is a descriptive uniform-head leak statistic rather than "
        "an exact Lipschitz head sensitivity constant. leak_weight_norm_proxy uses ||W_O,h|| * ||W_V,g(h)|| "
        "as a weight-norm proxy for C_{l,h}."
    )
    out: dict[str, Any] = {"note": note, "available": False}
    recs = [r for r in records if r.get("leak_uniform_heads") is not None]
    if not recs:
        out["reason"] = "leak diagnostics were not computed (--no-leak)"
        return out
    out["available"] = True

    def points(rs: Sequence[dict[str, Any]], key: str, suffix_mean: bool = False):
        xs: list[float] = []
        ys: list[float] = []
        gs: list[str] = []
        ls: list[int] = []
        for r in rs:
            leak = r.get(key)
            if leak is None:
                continue
            leak_arr = np.asarray(leak, dtype=np.float64)
            if suffix_mean:
                leak_arr = np.cumsum(leak_arr[::-1])[::-1] / np.arange(len(leak_arr), 0, -1)
            err = r["per_layer_rel_l2"]
            for layer in range(min(len(leak_arr), len(err))):
                xs.append(float(leak_arr[layer]))
                ys.append(float(err[layer]))
                gs.append(r["group"])
                ls.append(layer)
        return xs, ys, gs, ls

    def block(rs: Sequence[dict[str, Any]], key: str, suffix_mean: bool = False, with_layers: bool = False):
        xs, ys, gs, ls = points(rs, key, suffix_mean)
        res = _spearman_block(xs, ys, gs, args)
        if with_layers and xs:
            per_layer: list[Optional[float]] = []
            x_arr, y_arr, l_arr = np.asarray(xs), np.asarray(ys), np.asarray(ls)
            for layer in sorted(set(ls)):
                sel = (l_arr == layer) & np.isfinite(x_arr) & np.isfinite(y_arr)
                rho = spearman_rho(x_arr[sel], y_arr[sel]) if int(sel.sum()) >= 3 else float("nan")
                per_layer.append(rho if math.isfinite(rho) else None)
            finite = [v for v in per_layer if v is not None]
            res["within_layer"] = {
                "per_layer_rho": per_layer,
                "median_rho": float(np.median(finite)) if finite else None,
                "frac_layers_positive": float(np.mean([v > 0 for v in finite])) if finite else None,
                "n_layers": len(finite),
            }
        return res

    if gate_ratio is not None:
        gate_recs = [r for r in recs if float(r["ratio"]) == float(gate_ratio)]
        out["gate_ratio"] = float(gate_ratio)
        out["at_gate_ratio"] = block(gate_recs, "leak_uniform_heads", with_layers=True)
        out["at_gate_ratio_upper_layer_mean_leak"] = block(gate_recs, "leak_uniform_heads", suffix_mean=True)
        out["at_gate_ratio_weight_norm_proxy"] = block(gate_recs, "leak_weight_norm_proxy")
        out["at_gate_ratio_cdwb_only"] = block([r for r in gate_recs if r["mode"] == "cdwb"], "leak_uniform_heads")
    out["per_ratio"] = {
        str(ratio): block([r for r in recs if float(r["ratio"]) == float(ratio)], "leak_uniform_heads")
        for ratio in args.ratio_list
    }
    out["all_ratios_pooled"] = block(recs, "leak_uniform_heads")
    out["all_ratios_pooled"]["caveat"] = (
        "pooled over ratios: partly reflects the trivial fact that leak and error both shrink as |U| grows"
    )
    leak_means = [float(np.mean(r["leak_uniform_heads"])) for r in recs]
    max_means = [float(np.mean(r["max_attention_leak"])) for r in recs if r.get("max_attention_leak") is not None]
    out["mean_adjoint_weighted_leak"] = float(np.mean(leak_means))
    out["mean_max_attention_leak"] = float(np.mean(max_means)) if max_means else None
    return out


def _mean_level_mse(
    bias: dict[str, Any], signal: dict[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    """Compute-normalised MSE comparison from MEAN-LEVEL bias and variance.

    For each end-to-end throughput gain M: the MSE ratio at the measured number of units (and at
    `--train-groups-per-step` if given), for the bias-corrected bias and its lower/upper limits,
    and the CRITICAL BATCH SIZE `N*(M) = (1 - (var_approx/var_exact)/M) * per_unit_var / bias_sq`:
    the approximation lowers MSE per unit of compute only while a training step averages fewer
    than `N*` groups (a larger batch shrinks the variance, a bias does not shrink). `N*` is
    reported for the bias-corrected bias ("point"), its upper limit ("conservative") and its lower
    limit ("optimistic"); a non-positive bias estimate gives an unbounded `N*` (JSON null, listed
    under "unbounded"), i.e. this run found no batch size at which the approximation loses.
    """
    v = signal.get("mc_var_of_mean")
    g = int(signal.get("num_units") or 0)
    per_unit_var = signal.get("per_unit_var")
    if v is None or not v > 0.0 or per_unit_var is None:
        return {"available": False, "reason": "the Monte-Carlo variance needs at least two units with different gradients"}
    approx_var = bias.get("approx_mc_var_of_mean")
    var_rel = (approx_var / v) if approx_var is not None else 1.0
    levels = {"point": bias.get("bias_sq_unbiased"), "lower": bias.get("bias_sq_lower"), "upper": bias.get("bias_sq_upper")}
    batch_sizes: dict[str, int] = {"measured_units": g}
    if args.train_groups_per_step:
        batch_sizes["train_groups_per_step"] = int(args.train_groups_per_step)

    at_batch: dict[str, Any] = {}
    for label, n_train in batch_sizes.items():
        per_gain: dict[str, Any] = {}
        for m in args.throughput_gain_list:
            entry: dict[str, Any] = {}
            for lvl, b in levels.items():
                if b is None:
                    entry[f"mse_ratio_{lvl}"] = None
                    continue
                res = compute_mean_level_mse_ratio(
                    b, v, throughput_gains=[m], approx_mc_var=approx_var, num_units_measured=g, num_units_train=n_train
                )
                entry[f"mse_ratio_{lvl}"] = res["per_gain"][float(m)]["mse_ratio"]
            up, lo = entry.get("mse_ratio_upper"), entry.get("mse_ratio_lower")
            if up is not None and up < 1.0:
                entry["decision"] = "approximation lowers MSE per compute (even at the upper bias limit)"
            elif lo is not None and lo >= 1.0:
                entry["decision"] = "approximation raises MSE per compute (even at the lower bias limit)"
            else:
                entry["decision"] = "unresolved by this run"
            per_gain[f"{m:g}"] = entry
        at_batch[label] = {"num_units": n_train, "per_gain": per_gain}

    critical: dict[str, Any] = {}
    for m in args.throughput_gain_list:
        headroom = 1.0 - var_rel / m
        entry = {"headroom": headroom}
        for lvl, b in levels.items():
            if headroom <= 0.0:
                entry[f"groups_per_step_{lvl}"] = 0.0
            elif b is None:
                entry[f"groups_per_step_{lvl}"] = None
            elif b <= 0.0:
                entry[f"groups_per_step_{lvl}"] = float("inf")
            else:
                entry[f"groups_per_step_{lvl}"] = headroom * per_unit_var / b
        # conservative = from the upper bias limit; optimistic = from the lower one
        entry["groups_per_step_conservative"] = entry.pop("groups_per_step_upper")
        entry["groups_per_step_optimistic"] = entry.pop("groups_per_step_lower")
        # JSON has no infinity: an unbounded value is written as null plus this flag.
        entry["unbounded"] = [
            key for key in ("groups_per_step_point", "groups_per_step_conservative", "groups_per_step_optimistic")
            if entry[key] is not None and math.isinf(entry[key])
        ]
        critical[f"{m:g}"] = entry
    return {
        "available": True,
        "approx_to_exact_variance_ratio": var_rel,
        "at_batch_size": at_batch,
        "critical_batch_size": critical,
        "note": (
            "M is the END-TO-END sample-throughput gain of the whole RLVR loop (rollout generation, reward "
            "verification and learner), not the learner-step speedup. Variances scale as 1/batch, the bias does not."
        ),
    }


def _mean_level(
    state: GateState,
    batch_info: dict[str, Any],
    zero_units: Sequence[tuple[str, str, bool]],
    agg: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Mean-gradient-level statistics from the streaming accumulator (plus zero units)."""
    synthetic = bool(batch_info.get("advantages_synthetic", False))
    out: dict[str, Any] = {
        "interpretable": not synthetic,
        "status": INCONCLUSIVE if synthetic else "OK",
        "status_reason": (
            "advantages are synthetic: noise-to-signal, mean-gradient bias and the compute-normalised MSE comparison "
            "depend on the advantages and are NOT interpretable (numbers kept for plumbing checks only)"
            if synthetic else "advantages come from verified rewards"
        ),
        "unit": (
            "GRPO group (mean of its rollouts' gradients); "
            + ("degenerate groups are included as zero-gradient units"
               if args.mean_level_units == "all-groups" else "only groups with signal")
        ),
        "available": False,
    }
    if state.sketch_dim is None or EXACT_NAME not in state.acc.configs():
        out["reason"] = "no gradients were accumulated"
        return out

    # Work on a copy so that summarising twice (or after a resume) never double-counts zero units.
    acc = GradStatsAccumulator(exact_name=EXACT_NAME, sketcher=state.sketcher)
    acc.load_state_dict(state.acc.state_dict())
    present = set()
    for r in state.rollout_info:
        present.add(r["rollout_id"])
    n_zero_added = 0
    zero = torch.zeros(state.sketch_dim, dtype=torch.float64)
    for rid, group, degenerate in zero_units:
        if degenerate and args.mean_level_units != "all-groups":
            continue
        if rid in present:
            continue
        for cfg_name in acc.configs():
            acc.add(cfg_name, zero, rid, group)
        n_zero_added += 1
    out["n_zero_gradient_rollouts_included"] = n_zero_added

    report = acc.report(z=2.0)
    out["available"] = True
    out["sketch"] = report["sketch"]
    out["signal"] = report["signal"]
    out["configs"] = {}
    for mode in args.mode_list:
        for ratio in args.ratio_list:
            name = config_name(mode, ratio)
            stats = report["configs"].get(name)
            if stats is None:
                continue
            entry: dict[str, Any] = dict(stats)
            if "error" not in stats:
                per_rollout = agg.get(mode, {}).get(str(ratio), {})
                rel_mean = per_rollout.get("rel_l2_mean")
                entry["per_rollout_rel_l2_mean"] = rel_mean
                for key in ("rel_bias_unbiased", "rel_bias_naive", "rel_bias_upper"):
                    val = stats.get(key)
                    entry[f"{key}_over_per_rollout_rel_l2"] = (
                        val / rel_mean if (val is not None and rel_mean is not None and rel_mean > 0) else None
                    )
                entry["mse"] = _mean_level_mse(stats, report["signal"], args)
            out["configs"][name] = entry
    return out


def _noise_floor_summary(state: GateState, args: argparse.Namespace, run_precision: str,
                         ref_precision: Optional[str]) -> dict[str, Any]:
    """Noise-floor block of the summary, including the precondition outcome (True/False/None)."""
    required = min(args.cosine_threshold + args.noise_floor_margin, 1.0 - (1.0 - args.cosine_threshold) / 4.0)
    cos = [float(r["cosine"]) for r in state.noise_floor]
    out: dict[str, Any] = {
        "run_precision": run_precision,
        "reference_precision": ref_precision,
        "n": len(cos),
        "required_min_cosine": required,
        "rollouts": list(state.noise_floor),
    }
    if cos:
        out["min_cosine"] = min(cos)
        out["mean_cosine"] = float(np.mean(cos))
        out["max_rel_l2_vs_reference"] = max(float(r["rel_l2_vs_reference"]) for r in state.noise_floor)
        ok = all(math.isfinite(c) for c in cos) and min(cos) >= required
        out["passed"] = bool(ok)
        out["detail"] = (
            f"exact gradient in {run_precision} vs {ref_precision} on {len(cos)} rollout(s): min cosine "
            f"{min(cos):.6f} (required >= {required:.4f}); this is the ceiling for every cosine in this run"
        )
    elif run_precision == "fp32":
        out["passed"] = True
        out["detail"] = (
            "run precision is float32, which is the reference precision of this gate; float32 round-off itself "
            "was not measured (--noise-floor-rollouts 0)"
        )
    else:
        out["passed"] = None
        out["detail"] = (
            f"run precision is {run_precision} and no noise-floor rollout was measured "
            "(--noise-floor-rollouts 0, or no rollout within --noise-floor-max-seq-len)"
        )
    return out


def summarize(
    state: GateState,
    batch: RolloutBatch,
    args: argparse.Namespace,
    *,
    run_precision: str = "fp32",
    noise_floor_ref: Optional[str] = None,
) -> dict[str, Any]:
    """Aggregate records and sketches into the JSON summary (no model access).

    Sections: `agg` (per mode and ratio, per-rollout level, cluster CIs), `comparisons` (paired,
    per ratio), `ratio_matching`, `mean_level` (accumulator), `theory_alignment`, `noise_floor`,
    `isolation`.
    """
    by_cfg = _records_by_config(state.records)
    gate_ratio = choose_gate_ratio(args)
    n_boot = args.bootstrap_samples

    agg: dict[str, dict[str, dict[str, Any]]] = {}
    for mode in args.mode_list:
        agg[mode] = {}
        for ratio in args.ratio_list:
            recs = list(by_cfg.get((mode, float(ratio)), {}).values())
            entry: dict[str, Any] = {"n": len(recs), "target_ratio": float(ratio)}
            if recs:
                groups = [r["group"] for r in recs]
                cos = [r["cosine"] for r in recs]
                rel = [r["rel_l2"] for r in recs]
                ci_cos = mean_ci(cos, groups=groups, confidence=args.confidence, n_boot=n_boot, seed=args.seed)
                ci_rel = mean_ci(rel, groups=groups, confidence=args.confidence, n_boot=n_boot, seed=args.seed)
                act = np.array([r["active_ratio"] for r in recs], dtype=np.float64)
                leaks = [float(np.mean(r["leak_uniform_heads"])) for r in recs if r.get("leak_uniform_heads") is not None]
                leaks_p = [float(np.mean(r["leak_weight_norm_proxy"])) for r in recs
                           if r.get("leak_weight_norm_proxy") is not None]
                leaks_m = [float(np.mean(r["max_attention_leak"])) for r in recs if r.get("max_attention_leak") is not None]
                entry.update(
                    {
                        "n_groups": len(set(groups)),
                        "cosine_mean": float(np.mean(cos)),
                        "cosine_std": float(np.std(cos)),
                        "cosine_min": float(np.min(cos)),
                        "cosine": _ci_dict(ci_cos),
                        "rel_l2_mean": float(np.mean(rel)),
                        "rel_l2": _ci_dict(ci_rel),
                        "active_ratio_mean": float(act.mean()),
                        "active_ratio_min": float(act.min()),
                        "active_ratio_max": float(act.max()),
                        "ratio_matched_to_target": bool(abs(float(act.mean()) - float(ratio)) <= args.ratio_match_tol),
                        "leak_mean": float(np.mean(leaks)) if leaks else None,
                        "leak_weight_norm_proxy_mean": float(np.mean(leaks_p)) if leaks_p else None,
                        "max_attention_leak_mean": float(np.mean(leaks_m)) if leaks_m else None,
                        "all_inactive_zero": bool(all(r["inactive_grad_zero"] for r in recs)),
                        "max_inactive_grad": float(max(r["max_inactive_grad"] for r in recs)),
                        "max_output_diff": float(max(r["max_output_diff"] for r in recs)),
                        "max_logit_diff": float(max(r["max_logit_diff"] for r in recs)),
                        "cosine_min_detectable_shortfall": mdd_from_se(ci_cos.se) if ci_cos.se is not None else None,
                    }
                )
            agg[mode][str(ratio)] = entry

    # ---- matched |U|/T across modes ----------------------------------------------------------
    ratio_matching: dict[str, Any] = {}
    for ratio in args.ratio_list:
        per_mode = {m: by_cfg.get((m, float(ratio)), {}) for m in args.mode_list}
        common = None
        for recs in per_mode.values():
            ids = set(recs)
            common = ids if common is None else (common & ids)
        spreads = []
        for rid in sorted(common or ()):
            vals = [per_mode[m][rid]["active_ratio"] for m in args.mode_list]
            spreads.append(max(vals) - min(vals))
        means = {m: (float(np.mean([r["active_ratio"] for r in recs.values()])) if recs else None)
                 for m, recs in per_mode.items()}
        finite_means = [v for v in means.values() if v is not None]
        mean_spread = (max(finite_means) - min(finite_means)) if finite_means else None
        ratio_matching[str(ratio)] = {
            "achieved_mean_by_mode": means,
            "spread_of_means": mean_spread,
            "max_per_rollout_spread": float(max(spreads)) if spreads else None,
            "frac_rollouts_spread_above_tol": float(np.mean([s > args.ratio_match_tol for s in spreads])) if spreads else None,
            "matched": bool(mean_spread is not None and mean_spread <= args.ratio_match_tol),
            "tolerance": args.ratio_match_tol,
        }

    # ---- paired comparisons (per rollout) ------------------------------------------------------
    comparisons: dict[str, Any] = {}
    for ratio in args.ratio_list:
        block: dict[str, Any] = {}
        cdwb = by_cfg.get(("cdwb", float(ratio)))
        if cdwb:
            for other in args.mode_list:
                if other == "cdwb" or not by_cfg.get((other, float(ratio))):
                    continue
                gap = args.min_superiority_gap if other in ("random", "no_anchor") else 0.0
                block[f"cdwb_minus_{other}"] = _paired_comparison(cdwb, by_cfg[(other, float(ratio))], args, gap)
            wz = block.get("cdwb_minus_window_zero")
            if wz is not None:
                lo, hi = wz["cosine_diff"]["ci"]
                if lo is not None and lo > 0:
                    verdict_txt = "local windows HELP (cdwb beats window_zero)"
                elif hi is not None and hi < 0:
                    verdict_txt = "local windows HURT (window_zero beats cdwb)"
                else:
                    verdict_txt = "not resolved whether local windows help or hurt"
                wz["windows_help_or_hurt"] = verdict_txt
        comparisons[str(ratio)] = block

    # ---- isolation / vacuity ---------------------------------------------------------------------
    recs_all = state.records
    partial = [r for r in recs_all if r["active_ratio"] < 1.0]
    isolation = {
        "n_runs": len(recs_all),
        "all_inactive_grad_zero": bool(recs_all) and all(r["inactive_grad_zero"] for r in recs_all),
        "max_inactive_grad": max((r["max_inactive_grad"] for r in recs_all), default=None),
        "all_layers_recorded": bool(recs_all) and all(r["num_layers_recorded"] == r["num_layers"] for r in recs_all),
        "active_grad_nonzero": bool(recs_all) and all(r["max_active_grad"] > 0.0 for r in recs_all),
        "max_output_diff": max((r["max_output_diff"] for r in recs_all), default=None),
        "max_logit_diff": max((r["max_logit_diff"] for r in recs_all), default=None),
        "forward_identical": bool(recs_all) and all(
            r["max_output_diff"] <= args.logit_atol and r["max_logit_diff"] <= args.logit_atol for r in recs_all
        ),
        "n_runs_with_inactive_tokens": len(partial),
        "approximation_active": bool(partial) and all(r["rel_l2"] > 0.0 for r in partial),
        "exact_gradient_nonzero": bool(state.rollout_info) and all(
            (r.get("exact_norm") or 0.0) > 0.0 and math.isfinite(r.get("exact_norm") or 0.0) for r in state.rollout_info
        ),
    }

    mean_level = _mean_level(state, batch.info, batch.zero_units, agg, args)
    theory = _theory_alignment(state.records, args, gate_ratio)
    noise = _noise_floor_summary(state, args, run_precision, noise_floor_ref)

    groups_used = sorted({r["group"] for r in state.rollout_info})
    seq = [r["seq_len"] for r in state.rollout_info]
    return {
        "gate_ratio": gate_ratio,
        "ratios": list(args.ratio_list),
        "modes": list(args.mode_list),
        "n_rollouts_analysed": len(state.rollout_info),
        "n_groups_analysed": len(groups_used),
        "median_seq_len_analysed": float(np.median(seq)) if seq else None,
        "agg": agg,
        "ratio_matching": ratio_matching,
        "comparisons": comparisons,
        "isolation": isolation,
        "mean_level": mean_level,
        "theory_alignment": theory,
        "noise_floor": noise,
        "rollouts": batch.info,
    }


# ============================================================================================
# Verdict
# ============================================================================================


def build_verdict(summary: dict[str, Any], args: argparse.Namespace) -> GateVerdict:
    """Derive the PASS / FAIL / INCONCLUSIVE verdict from a `summarize` result.

    Preconditions (any not satisfied -> INCONCLUSIVE): real model; enough signal rollouts and
    groups; advantages from verified rewards; precision noise floor; exact detach isolation on
    every run; the approximation actually changed the gradient; a ratio within the gate was run.
    Criteria (evaluated at the gate ratio): lower confidence bound of the mean per-rollout cosine
    of cdwb above the threshold; cdwb better than random and than no_anchor (paired, cluster
    CIs, matched |U|/T); Spearman(leak, layer error) above its bar. Mean-gradient-level numbers
    and the window_zero comparison are reported as notes, not criteria.
    """
    v = GateVerdict(GATE_NAME)
    info = summary["rollouts"]
    gate_ratio = summary["gate_ratio"]
    iso = summary["isolation"]
    noise = summary["noise_floor"]
    n_roll, n_groups = summary["n_rollouts_analysed"], summary["n_groups_analysed"]

    v.add_precondition(
        "real model and task rewards (not --tiny-debug)",
        not bool(args.tiny_debug),
        "tiny random model on a toy task: plumbing check only" if args.tiny_debug else f"model {args.model}",
    )
    v.add_precondition(
        "enough rollouts and GRPO groups with signal",
        bool(n_roll >= args.min_rollouts and n_groups >= args.min_groups),
        f"{n_roll} rollouts in {n_groups} groups analysed (required >= {args.min_rollouts} rollouts, "
        f">= {args.min_groups} groups); {info.get('n_groups_degenerate', 0)} of {info.get('n_groups_seen', 0)} "
        "sampled groups were degenerate (no reward variance)",
    )
    v.add_precondition(
        "advantages come from verified rewards",
        not bool(info.get("advantages_synthetic", False)),
        str(info.get("advantage_source", "")),
    )
    v.add_precondition("precision noise floor comfortably above the cosine threshold", noise.get("passed"),
                       str(noise.get("detail", "")))
    iso_ok = bool(
        iso["all_inactive_grad_zero"] and iso["all_layers_recorded"] and iso["active_grad_nonzero"]
        and iso["forward_identical"]
    )
    v.add_precondition(
        "exact detach isolation held on every run",
        iso_ok,
        f"{iso['n_runs']} runs: max inactive hidden-gradient norm {_fmt(iso['max_inactive_grad'])} "
        f"(atol {args.inactive_grad_atol:g}), hidden gradients recorded at every layer: {iso['all_layers_recorded']}, "
        f"max forward-output difference {_fmt(iso['max_output_diff'])} / logits on S {_fmt(iso['max_logit_diff'])} "
        f"(atol {args.logit_atol:g})",
    )
    v.add_precondition(
        "the approximation is active and the exact gradient is non-zero",
        bool(iso["approximation_active"] and iso["exact_gradient_nonzero"]),
        f"{iso['n_runs_with_inactive_tokens']} runs with inactive tokens; every one must have a gradient that differs "
        "from the exact one (a detach hook that did nothing would give cosine 1 and pass vacuously)",
    )
    gate_entry = summary["agg"].get("cdwb", {}).get(str(gate_ratio), {}) if gate_ratio is not None else {}
    v.add_precondition(
        f"cdwb was run at a target ratio within the gate (|U|/T <= {args.gate_max_ratio:g})",
        bool(gate_ratio is not None and gate_ratio <= args.gate_max_ratio + 1e-12 and gate_entry.get("n", 0) > 0),
        f"gate ratio = {gate_ratio}" if gate_ratio is not None else f"no ratio in {summary['ratios']} is within the gate",
    )
    if args.min_median_seq_len > 0:
        med = summary.get("median_seq_len_analysed")
        v.add_precondition(
            f"median analysed sequence length >= {args.min_median_seq_len}",
            bool(med is not None and med >= args.min_median_seq_len),
            f"median = {_fmt(med)} tokens",
        )

    # ---- criteria --------------------------------------------------------------------------------
    crit_cos = f"cdwb mean per-rollout cosine >= {args.cosine_threshold:g} at target ratio {gate_ratio}"
    if gate_entry.get("n", 0) > 0:
        ci = gate_entry["cosine"]
        lo, hi = ci["ci"]
        achieved = gate_entry["active_ratio_mean"]
        detail = (
            f"{gate_entry['n']} rollouts / {gate_entry['n_groups']} groups; achieved |U|/T mean {achieved:.4f} "
            f"(max {gate_entry['active_ratio_max']:.4f}); noise-floor ceiling "
            f"{_fmt(noise.get('min_cosine'), 6)}; smallest shortfall this sample could resolve ~ "
            f"{_fmt(gate_entry.get('cosine_min_detectable_shortfall'))}"
        )
        bounds = (float("nan") if lo is None else lo, float("nan") if hi is None else hi)
        if achieved > args.gate_max_ratio + args.ratio_match_tol:
            v.add_criterion(
                crit_cos, INCONCLUSIVE, value=ci["estimate"], ci=bounds, threshold=args.cosine_threshold,
                confidence=args.confidence,
                detail=f"achieved active ratio {achieved:.4f} exceeds the gate limit {args.gate_max_ratio:g}. {detail}",
            )
        else:
            status = threshold_decision(bounds, args.cosine_threshold, "above")
            v.add_criterion(
                crit_cos, status, value=ci["estimate"], ci=bounds, threshold=args.cosine_threshold,
                confidence=args.confidence,
                detail=f"PASS iff CI lower bound > {args.cosine_threshold:g} ({ci['method']}). {detail}",
            )
    else:
        v.add_criterion(crit_cos, INCONCLUSIVE, detail="cdwb was not run at a ratio within the gate")

    comps = summary["comparisons"].get(str(gate_ratio), {}) if gate_ratio is not None else {}
    for other in ("random", "no_anchor"):
        name = f"cdwb beats {other} (paired per-rollout cosine, gap > {args.min_superiority_gap:g})"
        comp = comps.get(f"cdwb_minus_{other}")
        if comp is None:
            v.add_criterion(name, INCONCLUSIVE, detail=f"mode '{other}' (or cdwb) was not run at the gate ratio")
            continue
        ci = comp["cosine_diff"]
        lo, hi = ci["ci"]
        bounds = (float("nan") if lo is None else lo, float("nan") if hi is None else hi)
        detail = (
            f"{comp['n']} paired rollouts / {comp['n_groups']} groups; mean achieved-ratio difference "
            f"(cdwb - {other}) = {comp['active_ratio_diff_mean']:+.4f}; smallest gap this sample could resolve ~ "
            f"{_fmt(comp.get('min_detectable_diff'))}"
        )
        status = comp["decision"]
        if comp["candidate_has_larger_active_set"] and status == PASS:
            status = INCONCLUSIVE
            detail = (
                f"cdwb used a larger active set than {other} by more than {args.ratio_match_tol:g} "
                "(unmatched |U|/T, comparison not fair). " + detail
            )
        v.add_criterion(name, status, value=ci["estimate"], ci=bounds, threshold=args.min_superiority_gap,
                        confidence=args.confidence, detail=detail)

    theory = summary["theory_alignment"]
    name = f"theory alignment: Spearman(per-layer leak, per-layer gradient error) > {args.min_leak_spearman:g}"
    blk = theory.get("at_gate_ratio") if theory.get("available") else None
    if blk is None or blk.get("rho") is None:
        v.add_criterion(name, INCONCLUSIVE, detail=theory.get("reason", "not enough leak data at the gate ratio"))
    else:
        lo, hi = blk["ci"]
        bounds = (float("nan") if lo is None else lo, float("nan") if hi is None else hi)
        within = blk.get("within_layer", {})
        v.add_criterion(
            name, threshold_decision(bounds, args.min_leak_spearman, "above"), value=blk["rho"], ci=bounds,
            threshold=args.min_leak_spearman, confidence=args.confidence,
            detail=(
                f"{blk['n']} (rollout, mode, layer) points at fixed target ratio {gate_ratio}, cluster bootstrap over "
                f"{blk['n_groups']} groups ({blk.get('n_dropped', 0)} non-finite points dropped); within-layer median "
                f"rho {_fmt(within.get('median_rho'))}, positive in "
                f"{_pct(within.get('frac_layers_positive'))} of layers; leak uses uniform head weights (not an "
                "exact Lipschitz sensitivity constant)"
            ),
        )

    # ---- notes -----------------------------------------------------------------------------------
    for w in info.get("warnings", []):
        v.add_note("WARNING: " + w)
    v.add_note(
        f"Rollout lengths: median analysed sequence {_fmt(summary.get('median_seq_len_analysed'))} tokens; the method "
        f"targets {TARGET_REGIME_TOKENS[0]}-{TARGET_REGIME_TOKENS[1]} tokens. The verdict applies to the measured "
        "length regime only."
    )
    for ratio in summary["ratios"]:
        wz = summary["comparisons"].get(str(ratio), {}).get("cdwb_minus_window_zero")
        if wz is not None:
            ci = wz["cosine_diff"]
            v.add_note(
                f"window_zero vs cdwb at target ratio {ratio:g}: mean paired cosine difference (cdwb - window_zero) = "
                f"{_fmt(ci['estimate'])} [{_fmt(ci['ci'][0])}, {_fmt(ci['ci'][1])}] -> {wz['windows_help_or_hurt']}."
            )
    ml = summary["mean_level"]
    if ml.get("available"):
        sig = ml["signal"]
        prefix = "" if ml["interpretable"] else "INCONCLUSIVE (synthetic advantages; numbers not interpretable): "
        v.add_note(
            prefix + f"Mean-gradient level, {sig['num_units']} units ({ml['unit']}): signal norm^2 (bias-corrected) "
            f"{_fmt(sig['signal_sq_unbiased'])} +/- {_fmt(sig['signal_sq_se'])} (SE); "
            + ("signal IS distinguishable from zero" if sig["signal_distinguishable_from_zero"]
               else "signal is NOT distinguishable from zero, so relative bias and noise-to-signal are not resolved")
            + f"; noise-to-signal of the mean {_fmt(sig['nsr_of_mean'])} (lower bound {_fmt(sig['nsr_of_mean_lower'])})."
        )
        if gate_ratio is not None:
            cfg = ml["configs"].get(config_name("cdwb", gate_ratio))
            if cfg is not None and "error" not in cfg:
                v.add_note(
                    prefix + f"cdwb@{gate_ratio:g} mean-gradient bias: ||mean(g - ghat)|| / ||mean g|| = "
                    f"{_fmt(cfg['rel_bias_unbiased'])} bias-corrected (naive {_fmt(cfg['rel_bias_naive'])}, upper "
                    f"{_fmt(cfg['rel_bias_upper'])}); mean per-rollout relative error {_fmt(cfg['per_rollout_rel_l2_mean'])}"
                    f" -> ratio {_fmt(cfg.get('rel_bias_unbiased_over_per_rollout_rel_l2'))}; cosine of mean gradients "
                    f"{_fmt(cfg['cosine_of_means_unbiased'])} (naive {_fmt(cfg['cosine_of_means_naive'])}); bias "
                    + ("IS" if cfg["bias_distinguishable_from_zero"] else "is NOT")
                    + f" distinguishable from zero; smallest bias^2/variance this run could detect "
                    f"{_fmt(cfg['min_detectable_bias_to_var'])}. Information only, not a pass criterion: a per-rollout "
                    "cosine above the bar does not bound the bias of the mean gradient."
                )
                mse = cfg.get("mse", {})
                if mse.get("available"):
                    parts = []
                    for m_key, entry in mse["critical_batch_size"].items():
                        parts.append(
                            f"M={m_key}: wins below {_fmt(entry['groups_per_step_conservative'], 3)} groups/step "
                            f"(conservative; point {_fmt(entry['groups_per_step_point'], 3)})"
                        )
                    v.add_note(prefix + "Compute-normalised MSE (mean-level bias): " + "; ".join(parts) + ".")
    ex = end_to_end_throughput_gain(2.5, 0.3)
    v.add_note(
        "M in the MSE comparison is the END-TO-END sample-throughput gain. A learner-step speedup is NOT M: with the "
        f"learner at 30% of wall-clock, a 2.5x learner speedup gives M = {ex:.2f} "
        "(cdwb.metrics.end_to_end_throughput_gain)."
    )
    v.add_note(
        f"All intervals are two-sided {100 * args.confidence:g}% cluster intervals over GRPO groups (union of a cluster "
        "bootstrap and a cluster-robust t interval). Four criteria are tested without a multiple-comparison "
        "correction; below about 10 groups the intervals are indicative only."
    )
    if noise.get("n", 0) > 0:
        v.add_note(
            f"Precision: gradients in {noise['run_precision']}; exact-vs-{noise['reference_precision']} cosine min "
            f"{_fmt(noise.get('min_cosine'), 6)} on {noise['n']} rollout(s). Cosines of approximate gradients cannot "
            "meaningfully exceed this ceiling."
        )
    return v


# ============================================================================================
# Output
# ============================================================================================


def plot_results(summary: dict[str, Any], out_path: Path, cosine_threshold: float = 0.90) -> None:
    """Three panels: per-rollout cosine vs achieved ratio (CI bars, gate line, precision noise
    floor), leak vs ratio, and relative error at the mean-gradient level vs the per-rollout level."""
    modes = summary["modes"]
    ratios = summary["ratios"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for mode in modes:
        xs, ys, lo, hi, leaks, lx = [], [], [], [], [], []
        for r in ratios:
            e = summary["agg"][mode][str(r)]
            if e.get("n", 0) == 0:
                continue
            xs.append(e["active_ratio_mean"])
            ys.append(e["cosine_mean"])
            c_lo, c_hi = e["cosine"]["ci"]
            lo.append(e["cosine_mean"] - c_lo if c_lo is not None else 0.0)
            hi.append(c_hi - e["cosine_mean"] if c_hi is not None else 0.0)
            if e.get("leak_mean") is not None:
                leaks.append(e["leak_mean"])
                lx.append(e["active_ratio_mean"])
        if xs:
            axes[0].errorbar(xs, ys, yerr=[np.maximum(lo, 0.0), np.maximum(hi, 0.0)], marker="o", linewidth=2,
                             capsize=3, label=mode)
        if lx:
            axes[1].plot(lx, leaks, marker="s", linewidth=2, label=mode)
    axes[0].axhline(cosine_threshold, color="gray", linestyle="--", linewidth=1, label=f"gate ({cosine_threshold:g})")
    ceiling = summary["noise_floor"].get("min_cosine")
    if ceiling is not None:
        axes[0].axhline(ceiling, color="black", linestyle=":", linewidth=1, label="precision noise floor")
    axes[0].set_title("Per-rollout gradient cosine vs exact (mean, CI over groups)")
    axes[0].set_xlabel("achieved active ratio |U| / T")
    axes[0].set_ylabel("cosine")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Adjoint-weighted leak (uniform head weights)")
    axes[1].set_xlabel("achieved active ratio |U| / T")
    axes[1].set_ylabel("mean leak over layers")
    axes[1].grid(True, alpha=0.3)
    if axes[1].has_data():
        axes[1].legend(fontsize=8)

    ml = summary["mean_level"]
    drew = False
    if ml.get("available"):
        for mode in modes:
            xs, per_rollout, mean_level = [], [], []
            for r in ratios:
                cfg = ml["configs"].get(config_name(mode, r))
                e = summary["agg"][mode][str(r)]
                if cfg is None or "error" in cfg or e.get("n", 0) == 0 or cfg.get("rel_bias_naive") is None:
                    continue
                xs.append(e["active_ratio_mean"])
                per_rollout.append(e["rel_l2_mean"])
                mean_level.append(cfg["rel_bias_naive"])
            if xs:
                line = axes[2].plot(xs, per_rollout, marker="o", linewidth=1.5, linestyle="--")[0]
                axes[2].plot(xs, mean_level, marker="^", linewidth=2, color=line.get_color(), label=mode)
                drew = True
    title = "Relative error: mean-gradient level (solid) vs per-rollout (dashed)"
    if not ml.get("interpretable", True):
        title += "\n[synthetic advantages: mean level not interpretable]"
    axes[2].set_title(title, fontsize=9)
    axes[2].set_xlabel("achieved active ratio |U| / T")
    axes[2].set_ylabel("relative L2 error (naive estimates)")
    axes[2].grid(True, alpha=0.3)
    if drew:
        axes[2].set_yscale("log")
        axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def print_console_report(summary: dict[str, Any], verdict: GateVerdict, args: argparse.Namespace) -> None:
    """Human-readable tables: per-rollout level, ratio matching, mean-gradient level, verdict."""
    ratios, modes = summary["ratios"], summary["modes"]
    print("\n(a) PER-ROLLOUT fidelity (mean over rollouts, CI over GRPO groups)")
    for mode in modes:
        cells = []
        for r in ratios:
            e = summary["agg"][mode][str(r)]
            if e.get("n", 0) == 0:
                continue
            lo, hi = e["cosine"]["ci"]
            cells.append(
                f"rho={r:g} (achieved {e['active_ratio_mean']:.3f}): cos={e['cosine_mean']:.4f} "
                f"[{_fmt(lo)}, {_fmt(hi)}] relL2={e['rel_l2_mean']:.4f} leak={_fmt(e.get('leak_mean'))}"
            )
        print(f"  {mode:11s} :: " + " | ".join(cells))
    mism = [r for r in ratios if not summary["ratio_matching"][str(r)]["matched"]]
    if mism:
        for r in mism:
            rm = summary["ratio_matching"][str(r)]
            print(f"  WARNING: achieved |U|/T differs between modes by more than {args.ratio_match_tol:g} at target "
                  f"{r:g}: {rm['achieved_mean_by_mode']}")
    ml = summary["mean_level"]
    print("\n(b) MEAN-GRADIENT level (what an optimizer step sees; unit = " + str(ml.get("unit")) + ")")
    if not ml.get("available"):
        print("  not available: " + str(ml.get("reason")))
    else:
        if not ml["interpretable"]:
            print("  INCONCLUSIVE: " + ml["status_reason"])
        sig = ml["signal"]
        print(
            f"  exact: units={sig['num_units']} ||mean g||^2 naive={_fmt(sig['signal_sq_naive'])} "
            f"bias-corrected={_fmt(sig['signal_sq_unbiased'])} (SE {_fmt(sig['signal_sq_se'])}) "
            f"MC var of mean={_fmt(sig['mc_var_of_mean'])} NSR={_fmt(sig['nsr_of_mean'])} "
            f"signal distinguishable from zero: {sig['signal_distinguishable_from_zero']}"
        )
        for mode in modes:
            for r in ratios:
                cfg = ml["configs"].get(config_name(mode, r))
                if cfg is None:
                    continue
                if "error" in cfg:
                    print(f"  {config_name(mode, r):16s} :: {cfg['error']}")
                    continue
                print(
                    f"  {config_name(mode, r):16s} :: rel bias of mean={_fmt(cfg['rel_bias_unbiased'])} "
                    f"(naive {_fmt(cfg['rel_bias_naive'])}, upper {_fmt(cfg['rel_bias_upper'])}) vs per-rollout relL2 "
                    f"{_fmt(cfg['per_rollout_rel_l2_mean'])}; cos of means={_fmt(cfg['cosine_of_means_unbiased'])} "
                    f"(naive {_fmt(cfg['cosine_of_means_naive'])}); bias^2/var={_fmt(cfg['bias_to_var_ratio'])} "
                    f"(upper {_fmt(cfg['bias_to_var_ratio_upper'])}); bias resolved from zero: "
                    f"{cfg['bias_distinguishable_from_zero']}"
                )
        print("  NOTE: throughput gains M in the MSE comparison are END-TO-END sample-throughput gains; "
              "a learner-step speedup is not M.")
    print()
    print(verdict.format())


# ============================================================================================
# Main
# ============================================================================================


def resolve_precision(args: argparse.Namespace, device: torch.device) -> str:
    if args.precision != "auto":
        return args.precision
    return "bf16" if (device.type == "cuda" and not args.tiny_debug) else "fp32"


def resolve_noise_floor(args: argparse.Namespace, precision: str) -> tuple[int, Optional[str]]:
    """Number of noise-floor rollouts and the reference precision (None if none are measured)."""
    n = args.noise_floor_rollouts
    if n < 0:
        n = 1 if args.tiny_debug else (2 if precision == "bf16" else 0)
    if n == 0:
        return 0, None
    return n, ("fp32" if precision == "bf16" else "fp64")


def make_sketcher(args: argparse.Namespace, num_params: int) -> GradientSketcher:
    mode = args.sketch_mode
    if mode == "auto":
        mode = "exact" if num_params <= 5_000_000 else "countsketch"
    return GradientSketcher(k=args.sketch_dim, seed=args.sketch_seed, mode=mode)


def run_gate(
    model: torch.nn.Module,
    batch: RolloutBatch,
    args: argparse.Namespace,
    *,
    device: Optional[torch.device] = None,
    run_precision: str = "fp32",
    noise_floor: tuple[int, Optional[str]] = (0, None),
    grad_checkpointing: bool = False,
    state: Optional[GateState] = None,
    on_rollout_end: Optional[Callable[[int, GateRollout, GateState], None]] = None,
    save_fn: Optional[Callable[[], None]] = None,
    memory_probe: bool = False,
    checkpoint_fallback: bool = False,
) -> tuple[dict[str, Any], GateVerdict, GateState]:
    """Run the whole gate on an already loaded model and prepared rollouts.

    This is the function `main` calls after loading; tests call it directly with tiny models.

    Args:
        model: causal LM whose parameters are in `run_precision`, on `device`.
        batch: output of `prepare_rollouts`.
        noise_floor: `(number of rollouts, reference precision or None)`.
        grad_checkpointing: use activation checkpointing in the main loop (the model is put in
            train mode with dropout neutralised; otherwise eval mode).
        state: existing state to continue (resume); a fresh one is created otherwise.
        memory_probe: run `probe_memory` on the first (longest) rollout before anything else.
        checkpoint_fallback: if the probe runs out of memory without checkpointing, switch
            checkpointing on and probe again (`--grad-checkpointing auto`); otherwise, or if it
            fails again, raise `ConfigError`.

    Returns:
        `(summary, verdict, state)`.
    """
    device = device or next(model.parameters()).device
    n_dropout = neutralise_dropout(model)
    n_nf, nf_ref = noise_floor
    armed = False
    if grad_checkpointing or n_nf > 0:
        armed = arm_grad_checkpointing(model)
        if grad_checkpointing and not armed:
            raise ConfigError("Gradient checkpointing was requested but the model does not support it.")
    ckpt_active = bool(grad_checkpointing and armed)
    model.train(ckpt_active)
    for layer in get_decoder_layers(model):
        if getattr(getattr(layer, "self_attn", None), "sliding_window", None) is not None:
            raise ConfigError("The model uses sliding-window attention layers, which the attention extraction "
                              "(cdwb.hooks) does not support.")
    lm = LMSplit(model)
    if state is None:
        state = GateState(make_sketcher(args, sum(p.numel() for p in model.parameters() if p.requires_grad)))

    probe: Optional[dict[str, Any]] = None
    if memory_probe:
        fell_back = False
        while True:
            oom = False
            try:
                probe = probe_memory(model, lm, batch.rollouts[0], args, device)
            except OutOfMemoryError:
                oom = True  # handled below, outside the except block, so that no frame pins tensors
            if not oom:
                break
            _free_device_memory(model, device)
            longest = batch.rollouts[0].seq_len
            if ckpt_active or not checkpoint_fallback:
                raise ConfigError(
                    f"Out of device memory in the memory probe (longest rollout T = {longest}, gradient checkpointing "
                    f"{'on' if ckpt_active else 'off'}). Nothing was accumulated. Options: "
                    + ("" if ckpt_active else "--grad-checkpointing on (or auto); ")
                    + "a smaller --seq-len; --precision bf16; a smaller --query-chunk-size / --logit-chunk-size."
                )
            if not armed:
                armed = arm_grad_checkpointing(model)
            if not armed:
                raise ConfigError(
                    f"Out of device memory in the memory probe (T = {longest}) and the model does not support "
                    "gradient checkpointing. Use a smaller --seq-len."
                )
            ckpt_active, fell_back = True, True
            model.train(True)
            print("[memory probe] out of memory without gradient checkpointing -> switching it ON and retrying.",
                  flush=True)
        probe["fell_back_to_checkpointing"] = fell_back
        if not args.quiet:
            print(f"[memory probe] longest rollout T={probe['seq_len']} ok; measured peak "
                  f"{_fmt(probe['peak_gpu_memory_gb'])} GB; gradient checkpointing {'ON' if ckpt_active else 'off'}",
                  flush=True)

    if n_nf > 0 and nf_ref is not None and not state.noise_floor:
        limit = args.noise_floor_max_seq_len
        cands = [it for it in batch.rollouts if limit is None or it.seq_len <= limit][:n_nf]
        for it in cands:
            res = measure_noise_floor(model, lm, it, args, device, run_precision, nf_ref, armed)
            state.noise_floor.append(res)
            if not args.quiet:
                print(f"  [noise floor] {it.rollout_id} T={res['seq_len']}: cos({run_precision}, {nf_ref}) = "
                      f"{res['cosine']:.6f}", flush=True)

    run_fidelity(model, lm, batch, args, state, device, on_rollout_end=on_rollout_end, save_fn=save_fn)
    summary = summarize(state, batch, args, run_precision=run_precision, noise_floor_ref=nf_ref)
    summary["environment"] = {
        "lm_head_on_decision_tokens_only": bool(lm.split),
        "grad_checkpointing": bool(ckpt_active),
        "noise_floor_checkpointed": bool(armed and n_nf > 0),
        "memory_probe": probe,
        "dropout_modules_neutralised": int(n_dropout),
        "sketch": state.sketcher.describe(),
    }
    verdict = build_verdict(summary, args)
    return summary, verdict, state


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point. Returns the process exit code."""
    try:
        return _main(argv)
    except ConfigError as err:
        print(f"[{GATE_NAME}] configuration error:\n{err.code}", file=sys.stderr)
        return CONFIG_ERROR_EXIT_CODE


def _main(argv: Optional[Sequence[str]]) -> int:
    args = parse_args(argv)
    if args.print_memory_budget:
        print(format_memory_table())
        return 0
    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device is not None:
        device = torch.device(args.device)
    elif args.tiny_debug or not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda")
    precision = resolve_precision(args, device)
    n_nf, nf_ref = resolve_noise_floor(args, precision)

    budget_gb: Optional[float] = args.memory_budget_gb
    if budget_gb is None and device.type == "cuda":
        budget_gb = (torch.cuda.get_device_properties(device).total_memory - GPU_RESERVED_BYTES) / 1e9

    print(f"[{GATE_NAME}] device={device} precision={precision} modes={args.mode_list} ratios={args.ratio_list}",
          flush=True)
    groups: Optional[list[RolloutGroup]] = None
    source: dict[str, Any] = {}
    if args.rollouts_jsonl:
        # Before the model is loaded: a missing / malformed file or a model mismatch fails in seconds.
        groups, source = load_groups_from_jsonl(args)
    model, tokenizer = load_model(args, device, precision)
    dims = model_dims(model)
    supports_ckpt = bool(getattr(model, "supports_gradient_checkpointing", False))
    attn_impl = str(getattr(model.config, "_attn_implementation", "unknown"))
    quadratic = attn_impl == "eager"

    # Preflight on the upper bound before spending time on generation, then on the real lengths.
    generating = not args.rollouts_jsonl and not args.tiny_debug
    if generating:
        decide_memory_plan(
            dims, args.seq_len, precision, args, budget_gb, supports_checkpointing=supports_ckpt,
            noise_floor_precision=nf_ref, quadratic_attention=quadratic,
            generation_group=args.gen_batch_size or args.group_size,
        )

    if groups is None:
        if args.tiny_debug:
            groups, source = tiny_debug_groups(model, args)
        else:
            groups, source = generate_groups(model, tokenizer, args, out_dir)
    if args.synthetic_advantages:
        assign_synthetic_advantages(groups, args.seed)
        source["advantages_synthetic"] = True
        source["advantage_source"] = "random +1/-1 (--synthetic-advantages); not a learning signal"
    batch = prepare_rollouts(groups, args, source, vocab_size=dims.vocab_size)
    del groups

    max_len = max(it.seq_len for it in batch.rollouts)
    nf_len = max_len if args.noise_floor_max_seq_len is None else min(max_len, args.noise_floor_max_seq_len)
    plan = decide_memory_plan(
        dims, max_len, precision, args, budget_gb, supports_checkpointing=supports_ckpt,
        noise_floor_precision=nf_ref if nf_len == max_len else None, quadratic_attention=quadratic,
    )
    if nf_ref is not None and nf_len != max_len and budget_gb is not None and not args.skip_memory_check:
        # The noise-floor pass runs on shorter rollouts than the main loop: check it at its own length.
        nf_peak = estimate_memory(
            dims, nf_len, precision, True, top_frac=args.top_frac, noise_floor_precision=nf_ref,
            noise_floor_checkpointing=supports_ckpt,
        )["peak_noise_floor_gb"]
        if nf_peak > budget_gb:
            raise ConfigError(
                f"The noise-floor pass ({nf_ref} reference at T = {nf_len}) is estimated at {nf_peak:.1f} GB, above "
                f"the {budget_gb:.1f} GB budget. Lower --noise-floor-max-seq-len, or use --noise-floor-rollouts 0 "
                "(the verdict is then INCONCLUSIVE for a bf16 run)."
            )
    host = host_memory_estimate_gb(
        dims, max_len, args.sketch_dim, len(args.mode_list) * len(args.ratio_list),
        batch.info["n_groups_seen"], args.top_frac, max(args.ratio_list),
    )
    est = plan["estimate"]
    print(
        f"[memory estimate, not measured] longest T={max_len}: peak {est['peak_gb']:.1f} GB (main loop "
        f"{est['peak_main_gb']:.1f}, noise floor {est['peak_noise_floor_gb']:.1f}); budget "
        f"{'unknown (no check)' if budget_gb is None else f'{budget_gb:.1f} GB'}; gradient checkpointing "
        f"{'ON' if plan['grad_checkpointing'] else 'off'}; attention implementation {attn_impl}; host RAM "
        f"~{host['accumulator_gb'] + host['selection_attention_gb']:.2f} GB",
        flush=True,
    )
    for w in plan["warnings"]:
        print("WARNING: " + w, flush=True)
    for w in batch.info.get("warnings", []):
        print("WARNING: " + w, flush=True)
    ls = batch.info["analysed_seq_len"]
    print(
        f"[rollouts] source={batch.info['source']} analysed={batch.info['n_rollouts_used']} rollouts in "
        f"{batch.info['n_groups_used']} groups ({batch.info['n_groups_degenerate']}/{batch.info['n_groups_seen']} groups "
        f"degenerate, {batch.info['n_zero_advantage']} zero-advantage rollouts); sequence length median {ls['median']:.0f} "
        f"max {ls['max']:.0f}; response length median {batch.info['analysed_response_len']['median']:.0f}; "
        f"advantages_synthetic={batch.info['advantages_synthetic']}",
        flush=True,
    )

    sketcher = make_sketcher(args, dims.num_params)
    state = GateState(sketcher)
    fingerprint = state_fingerprint(args, precision, sketcher, batch=batch, attn_impl=attn_impl)
    state_path = out_dir / STATE_FILENAME
    if args.resume:
        if not state_path.exists():
            raise ConfigError(f"--resume: {state_path} does not exist.")
        load_state(state, state_path, fingerprint)
        print(f"[resume] {len(state.rollout_info)} rollout(s) already done.", flush=True)
    elif args.resume_if_exists and state_path.exists():
        load_state(state, state_path, fingerprint)
        print(f"[resume-if-exists] {len(state.rollout_info)} rollout(s) already done.", flush=True)

    def _save() -> None:
        save_state(state, state_path, fingerprint)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    summary, verdict, state = run_gate(
        model, batch, args, device=device, run_precision=precision, noise_floor=(n_nf, nf_ref),
        grad_checkpointing=plan["grad_checkpointing"], state=state,
        save_fn=_save if args.save_every > 0 else None,
        memory_probe=(device.type == "cuda" and not args.no_memory_probe),
        checkpoint_fallback=(args.grad_checkpointing == "auto"),
    )
    if args.save_every > 0:
        _save()

    summary["environment"].update(
        {
            "device": str(device),
            "precision": precision,
            "attn_implementation": attn_impl,
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "peak_gpu_memory_gb_measured": (
                torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None
            ),
        }
    )
    result = {
        "schema_version": SCHEMA_VERSION,
        "gate": GATE_NAME,
        "status": verdict.status,
        "advantages_synthetic": bool(batch.info["advantages_synthetic"]),
        "config": {k: v for k, v in vars(args).items()},
        "device": str(device),
        "model": {"name": "tiny-debug" if args.tiny_debug else args.model, "dims": asdict(dims)},
        "memory_plan": {**plan, "host": host, "note": "estimates derived from tensor shapes, not measured"},
        "elapsed_sec": round(time.time() - t0, 2),
        **summary,
        "verdict": verdict.to_dict(),
        "rollout_info": state.rollout_info,
        "records": state.records,
    }
    json_path = out_dir / RESULTS_FILENAME
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(result), f, indent=2, allow_nan=False)
    plot_results(summary, out_dir / PLOT_FILENAME, cosine_threshold=args.cosine_threshold)

    print(f"\n[{GATE_NAME}] done in {result['elapsed_sec']}s -> {json_path}")
    print_console_report(summary, verdict, args)

    mode = args.exit_code
    if mode == "auto":
        mode = "zero" if args.tiny_debug else "verdict"
    return 0 if mode == "zero" else int(verdict.exit_code)


if __name__ == "__main__":
    sys.exit(main())
