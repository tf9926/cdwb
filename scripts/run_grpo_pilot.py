#!/usr/bin/env python3
"""Standalone 3-arm GRPO pilot (dense 80/20 vs CDWB vs random-U).

Three training arms are started from IDENTICAL weights and trained on identical task sequences:
  1. `grpo_80_20`: dense backward pass, policy loss restricted to the high-entropy tokens S
  2. `cdwb`:       `CDWBContext` KV-detach outside U (S + causal windows + multi-hop anchors)
  3. `random_u`:   `CDWBContext` KV-detach outside S + random tokens at the same target ratio

Each arm is evaluated on a fixed held-out set (greedy decoding, disjoint from the training tasks)
and the script ends with a PASS / FAIL / INCONCLUSIVE verdict built with `cdwb.gate_stats`.

WHAT THIS GATE DOES AND DOES NOT TEST (read before trusting a verdict)
----------------------------------------------------------------------
* Training precision. Every TRAINABLE parameter is float32 (asserted). A bf16 weight of magnitude
  ~0.02 cannot represent an AdamW update of 1e-5, so "training" bf16 weights is mostly a no-op and
  all arms would look alike. `--train-mode`:
    - `lora`: frozen base (bf16 on CUDA) + hand-written float32 low-rank adapters
      (`cdwb/lora.py`) on the attention q/k/v/o and MLP projections. LIMITATION: in this mode the
      gate tests CDWB's truncated gradient THROUGH ADAPTER PARAMETERS, not full fine-tuning. The
      KL reference policy is the same model with the adapters switched off (no second copy).
    - `full`: float32 master weights for every parameter, plus a frozen reference copy (bf16 on
      CUDA) that doubles as the store of the initial weights. Needs about 16 bytes per parameter
      for weights + gradient + two AdamW moments, i.e. it does not fit a 4B model on 80 GB.
    - `auto` (default): `full` only if a (crude, printed) memory estimate fits the device with
      headroom, otherwise `lora`.
  Forward precision (`--amp`, default `auto`): in `lora` mode on CUDA the forward runs in bf16
  (bf16 base weights, `torch.autocast(bfloat16)`); the float32 adapter matrices are cast to bf16
  for the forward and receive float32 gradients (`--lora-compute-float32` evaluates the adapter
  path in float32 instead, at the cost of float32 copies of the activations). In `full` mode
  `auto` means NO autocast (float32 forward): under autocast every float32 master weight is
  rounded to bf16 inside the forward, so an update smaller than half a bf16 ulp changes the stored
  weight but not the function the model computes until enough updates have accumulated. That is
  ordinary mixed-precision training over many steps, but in a short pilot at lr 1e-5 it brings
  the original problem back (measured on the tiny CPU model: every stored weight changes, about a
  quarter change at bf16 precision), so it is not the default and the guard below flags it.
  The final vocabulary projection, the log-softmax and all loss arithmetic are always float32
  (autocast disabled locally). Consequence in bf16 forwards: the training log-probs come from
  float32 logits of bf16 hidden states, while sampling uses the model's own bf16-rounded logits.
  Runtime guard: after the first optimizer step (and again at the end of each arm) the script
  measures which fraction of the trainable elements that received a non-zero gradient changed
  value AT THE PRECISION THE FORWARD PASS USES, and the relative update norm; both are stored.
  Below `--min-weight-change-frac` (default 0.5) after the first step the run aborts.
* Rollouts and rewards come from `cdwb/rollouts.py`: explicit stop conditions, sequences cut at
  EOS / stop string (never padded, so no loss or decision-token selection on padding), verified
  rewards, group-normalised advantages; groups without reward variance are counted and skipped.
  Training tasks must come from a train split; the evaluation set is checked to be disjoint.
* The policy update ("PPO details"). Old log-probs are computed ONCE per batch from the pre-update
  policy, before any gradient step. With `--ppo-epochs 1` (default) the importance ratio is
  identically 1 in the only step, so the clipping is inert and the update is plain REINFORCE with
  group-normalised advantages on S (plus the KL term). With `--ppo-epochs K > 1` the batch is
  re-used for K optimizer steps and the ratio / clipping become real from the second step on.
  Decision tokens S and the active set U are always selected with the pre-update policy and are
  kept fixed across epochs. The scoring pass and the training pass run in the same module mode
  (eval; train only with `--grad-checkpointing`, which is refused if the model has active dropout).
* Statistics. "Held-out accuracy" is greedy accuracy on `--eval-size` items, evaluated once before
  training (shared by all arms) and once after training per arm, with per-item correctness stored
  so that all comparisons are paired. Preconditions (weights moved, reward signal present, the
  dense baseline actually learned, regime check, ...) must hold or the verdict is INCONCLUSIVE.
  Criteria: non-inferiority of `cdwb` vs `grpo_80_20` (`--ni-margin`, default = the spec's 0.5
  points) and superiority of `cdwb` over `random_u` (`--superiority-gap`, default 2.5 points).
  A pilot-sized evaluation set cannot resolve half a point; the script prints the minimum
  detectable difference and the evaluation size that the spec's bar would need. Confidence
  intervals cover evaluation-item sampling noise only, NOT run-to-run training variance
  (`--seeds` gives per-seed results; seeds are treated as fixed).
* Regime. CDWB targets 8K-32K-token rollouts. The script logs response-length distributions and
  marks the verdict as not informative about that regime when the median training response is
  shorter than `--min-median-response-len` (default 1024): the regime precondition then fails
  (INCONCLUSIVE) unless `--allow-short-regime` is given, which records an explicit waiver and
  limits the stated scope of the verdict to short rollouts.
* Speed. Rollout time and learner time are recorded separately, but this pure-PyTorch harness
  realises NO speedup for CDWB: the detach hooks still run a dense forward and backward.

Usage:
    python scripts/run_grpo_pilot.py --tiny-debug --output-dir outputs/debug_grpo
    python scripts/run_grpo_pilot.py --model Qwen/Qwen3-4B-Base --model-kind base \
        --dataset gsm8k --train-mode lora --num-steps 150 --group-size 8 --max-new-tokens 1024 \
        --eval-size 1319 --allow-short-regime --output-dir outputs/qwen3_4b_grpo

`--tiny-debug` runs a CPU smoke configuration on a tiny random Qwen2 model with a synthetic,
verifiable token-level task (no downloads); it implies `--allow-short-regime`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

# Allow running directly as `python scripts/run_grpo_pilot.py` without editable install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cdwb.gate_stats import (
    ConfidenceInterval,
    GateVerdict,
    PASS,
    binary_resolution_note,
    mdd_paired_binary,
    n_required_paired_binary,
    paired_binary_comparison,
    superiority_decision,
)
from cdwb.hf_patch import CDWBPackedContext, select_active_set_fast
from cdwb.hooks import (
    CDWBContext,
    extract_layer_attentions_for_queries,
    get_decoder_layers,
    verify_inactive_grad_zero,
)
from cdwb.lora import (
    DEFAULT_LORA_TARGETS,
    attach_lora,
    count_lora_parameters,
    lora_disabled,
    lora_modules,
    planned_lora_parameter_count,
    reset_lora,
)
from cdwb.rollouts import (
    EvalResult,
    Rollout,
    RolloutGroup,
    Task,
    assert_disjoint_tasks,
    assert_train_split,
    build_prompt,
    evaluate,
    load_gsm8k,
    load_jsonl_tasks,
    load_math500,
    sample_group,
    write_rollouts_jsonl,
)
from cdwb.selection import ActiveSetResult, safe_categorical_entropy, select_active_set

ARMS = ("grpo_80_20", "cdwb", "random_u")
OPTIONAL_ARMS = ("tokendrop_global",)
ALL_ARMS = ARMS + OPTIONAL_ARMS
DENSE_ARM = "grpo_80_20"
DEFAULT_NI_MARGIN = 0.005  # within 0.5 points of 80/20 GRPO
SPEC_NI_MARGIN = DEFAULT_NI_MARGIN  # compatibility alias
DEFAULT_SUPERIORITY_GAP = 0.025  # at least 2.5 points above random-U
SPEC_SUPERIORITY_GAP = DEFAULT_SUPERIORITY_GAP  # compatibility alias
RESULTS_FILENAME = "grpo_pilot_results.json"
PRE_EVAL_FILENAME = "pre_eval.json"


class WeightsDidNotMoveError(RuntimeError):
    """The optimizer step left (most of) the trainable weights unchanged."""


# ======================================================================================
# CLI
# ======================================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="CDWB 3-arm GRPO pilot with held-out evaluation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_argument_group("model")
    g.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Base")
    g.add_argument("--model-kind", type=str, default="base", choices=["base", "chat"],
                   help="Prompt format: few-shot completion ('base') or chat template ('chat'). No auto-detection.")
    g.add_argument("--enable-thinking", type=str, default="default", choices=["default", "on", "off"],
                   help="Chat models only: value of the chat template's enable_thinking variable.")
    g.add_argument("--trust-remote-code", action="store_true", help="Forwarded to from_pretrained (off by default).")
    g.add_argument("--device", type=str, default=None)
    g.add_argument("--tiny-debug", action="store_true",
                   help="CPU smoke run: tiny random model, synthetic verifiable task, implies --allow-short-regime.")
    g.add_argument("--tiny-arch", type=str, default="qwen2", choices=["qwen2", "qwen3"])
    g.add_argument("--tiny-vocab-size", type=int, default=128)
    g.add_argument("--tiny-num-targets", type=int, default=4,
                   help="Tiny task: number of distinct target token ids (the response must contain the prompt's target).")
    g.add_argument("--synthetic-parity-shaping", type=float, default=0.25,
                   help="Tiny task only: reward shaping weight (0 = pure binary verified reward).")

    g = p.add_argument_group("training precision / memory")
    g.add_argument("--train-mode", type=str, default="auto", choices=["auto", "full", "lora"])
    g.add_argument("--lora-rank", type=int, default=16)
    g.add_argument("--lora-alpha", type=float, default=32.0)
    g.add_argument("--lora-targets", type=str, default=",".join(DEFAULT_LORA_TARGETS))
    g.add_argument("--lora-compute-float32", action="store_true",
                   help="Evaluate the adapter path in float32 on up-cast activations (more memory, exact adapter math).")
    g.add_argument("--amp", type=str, default="auto", choices=["auto", "bf16", "off"],
                   help="Autocast for forward passes. 'auto' = bf16 autocast for lora mode on CUDA, off otherwise "
                        "(full mode runs a float32 forward; see the module docstring). 'bf16' also works on CPU.")
    g.add_argument("--grad-checkpointing", action="store_true",
                   help="Activation checkpointing for the training pass (needs module train mode; refused with dropout).")
    g.add_argument("--memory-headroom", type=float, default=0.8,
                   help="'full' is chosen/allowed only if its estimate is below this fraction of device memory.")
    g.add_argument("--skip-memory-check", action="store_true",
                   help="Allow --train-mode full even if the estimate does not fit.")
    g.add_argument("--min-weight-change-frac", type=float, default=0.5,
                   help="Abort if, after the first optimizer step, fewer than this fraction of the trainable elements "
                        "with a non-zero gradient changed value.")
    g.add_argument("--head-chunk", type=int, default=256, help="Positions per float32 vocabulary-projection chunk.")
    g.add_argument("--attn-query-chunk", type=int, default=256, help="Queries per attention-extraction chunk.")

    g = p.add_argument_group("data")
    g.add_argument("--dataset", type=str, default="gsm8k", choices=["gsm8k", "jsonl", "math500"],
                   help="TRAINING data (train split). 'math500' is refused: it is an evaluation-only test set.")
    g.add_argument("--train-jsonl", type=str, default=None, help="Path for --dataset jsonl (declared split: train).")
    g.add_argument("--eval-dataset", type=str, default="same", choices=["same", "gsm8k", "math500", "jsonl"],
                   help="Held-out evaluation data: 'same' = the test split of --dataset.")
    g.add_argument("--eval-jsonl", type=str, default=None, help="Path for a JSONL evaluation set (declared split: test).")
    g.add_argument("--eval-size", type=int, default=None, help="Held-out items (default 500; 16 with --tiny-debug).")
    g.add_argument("--eval-batch-size", type=int, default=8)
    g.add_argument("--eval-max-new-tokens", type=int, default=None, help="Default: --max-new-tokens.")
    g.add_argument("--eval-seed", type=int, default=1234, help="Seed selecting the fixed held-out subset.")
    g.add_argument("--num-train-tasks", type=int, default=None,
                   help="Training tasks to load (default: num_steps * groups_per_step; fewer tasks are cycled).")

    g = p.add_argument_group("GRPO")
    g.add_argument("--num-steps", type=int, default=None, help="Optimizer batches per arm (default 50; 4 with --tiny-debug).")
    g.add_argument("--group-size", type=int, default=None, help="Rollouts per prompt (default 4).")
    g.add_argument("--groups-per-step", type=int, default=1, help="Prompts (groups) per batch.")
    g.add_argument("--max-new-tokens", type=int, default=None, help="Rollout token budget (default 256; 12 with --tiny-debug).")
    g.add_argument("--rollout-batch-size", type=int, default=None, help="Generate a group in chunks of this size.")
    g.add_argument("--temperature", type=float, default=1.0)
    g.add_argument("--top-p", type=float, default=1.0)
    g.add_argument("--top-k", type=int, default=0, help="0 disables top-k. Non-default sampling is off-policy for the loss.")
    g.add_argument("--eos-token-ids", type=str, default=None, help="Extra EOS ids, comma separated.")
    g.add_argument("--stop-impl", type=str, default="auto", choices=["auto", "hf", "decode"])
    g.add_argument("--fast-decode", action="store_true",
                   help="Use static KV cache (+ HF decode compile) on CUDA for rollouts and held-out eval, "
                        "with automatic fallback to dynamic cache on incompatibility.")
    g.add_argument("--lr", type=float, default=None,
                   help="AdamW learning rate (default: 1e-5 full, 1e-4 lora, 3e-3 with --tiny-debug).")
    g.add_argument("--weight-decay", type=float, default=0.0)
    g.add_argument("--max-grad-norm", type=float, default=1.0)
    g.add_argument("--kl-coef", type=float, default=0.01, help="Weight of the KL-to-reference term (0 disables it).")
    g.add_argument("--clip-eps", type=float, default=0.2, help="PPO ratio clip (inert when --ppo-epochs 1).")
    g.add_argument("--ppo-epochs", type=int, default=1,
                   help="Optimizer steps per batch. 1 = ratio identically 1 (REINFORCE); >1 makes ratio/clipping real.")
    g.add_argument("--modes", type=str, default=",".join(ARMS),
                   help=f"Comma separated arms to run (valid: {', '.join(ALL_ARMS)}).")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--seeds", type=str, default=None, help="Comma separated seeds (overrides --seed).")

    g = p.add_argument_group("decision tokens S / active set U")
    g.add_argument("--top-frac", type=float, default=0.10, help="Fraction of response tokens in S (highest entropy).")
    g.add_argument("--target-ratio", type=float, default=0.25, help="Target |U| / T for cdwb and random_u.")
    g.add_argument("--window-size", type=int, default=None, help="Causal window before each decision token (default 32).")
    g.add_argument("--num-hops", type=int, default=2)
    g.add_argument("--depth-power", type=float, default=1.0)
    g.add_argument("--isolation-atol", type=float, default=0.0,
                   help="Max allowed |dL/dh| on inactive tokens in the per-arm isolation check.")
    g.add_argument("--packed-kernels", action="store_true",
                   help="Use CDWBPackedContext (packed-U autograd ops + sparse-KV attention backward) and "
                        "select_active_set_fast for cdwb / random_u arms.")
    g.add_argument("--packed-kv-storage", type=str, default="exact", choices=["exact", "resident_fp8", "stream_cpu"],
                   help="Inactive KV storage mode when --packed-kernels is enabled.")
    g.add_argument("--packed-u-checkpointing", action="store_true",
                   help="Enable layer-level U-checkpointing inside CDWBPackedContext (implies --packed-kernels).")
    g.add_argument("--packed-backend", type=str, default="auto", choices=["auto", "triton", "ref"],
                   help="Kernel backend for CDWBPackedContext and select_active_set_fast.")

    g = p.add_argument_group("verdict")
    g.add_argument("--ni-margin", type=float, default=SPEC_NI_MARGIN,
                   help="Non-inferiority margin for cdwb vs grpo_80_20, as an accuracy fraction (0.005 = 0.5 points).")
    g.add_argument("--superiority-gap", type=float, default=SPEC_SUPERIORITY_GAP,
                   help="Required accuracy gap of cdwb over random_u (fraction).")
    g.add_argument("--min-baseline-gain", type=float, default=0.0,
                   help="The dense arm's held-out gain over the pre-training model must have a CI above this.")
    g.add_argument("--min-signal-group-frac", type=float, default=0.25,
                   help="Minimum fraction of training groups with reward variance (per arm and seed).")
    g.add_argument("--active-ratio-tol", type=float, default=0.03,
                   help="Max |mean active ratio(cdwb) - mean active ratio(random_u)| for a matched comparison.")
    g.add_argument("--min-median-response-len", type=int, default=1024,
                   help="Regime check: minimum median training response length in tokens.")
    g.add_argument("--allow-short-regime", action="store_true",
                   help="Record a waiver instead of failing the regime precondition when rollouts are short. "
                        "The verdict is then explicitly limited to short rollouts.")
    g.add_argument("--confidence", type=float, default=0.95)
    g.add_argument("--n-boot", type=int, default=10_000)
    g.add_argument("--exit-code-from-verdict", action="store_true",
                   help="Exit with 0 / 1 / 2 for PASS / FAIL / INCONCLUSIVE instead of 0 for a completed run.")

    g = p.add_argument_group("output")
    g.add_argument("--output-dir", type=str, default="outputs/grpo_pilot")
    g.add_argument("--pre-eval-only", action="store_true",
                   help="Run pre-training held-out evaluation once, save pre_eval.json in --output-dir, and exit 0.")
    g.add_argument("--pre-eval-json", type=str, default=None,
                   help="Path to a saved pre_eval.json from --pre-eval-only; skips pre-training evaluation after "
                        "verifying eval_item_ids, initial_signature, and eval settings match.")
    g.add_argument("--save-rollouts", action="store_true", help="Write training rollouts to JSONL per seed and arm.")
    g.add_argument("--log-every", type=int, default=10, help="Print a progress line every N batches (0 = never).")
    g.add_argument("--log-sample-responses", type=int, default=2,
                   help="Store this many decoded responses (first batch, pre-training eval) in the results JSON.")
    return p


def resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    """Fill defaults that depend on `--tiny-debug` and validate value ranges (in place)."""
    tiny = bool(args.tiny_debug)

    def _default(name: str, real: Any, debug: Any) -> None:
        if getattr(args, name) is None:
            setattr(args, name, debug if tiny else real)

    _default("num_steps", 50, 4)
    _default("group_size", 4, 4)
    _default("max_new_tokens", 256, 12)
    _default("window_size", 32, 4)
    _default("eval_size", 500, 16)
    if args.eval_max_new_tokens is None:
        args.eval_max_new_tokens = args.max_new_tokens
    if tiny:
        args.allow_short_regime = True
    arms = [m.strip() for m in str(args.modes).split(",") if m.strip()]
    unknown = [m for m in arms if m not in ALL_ARMS]
    if unknown or not arms:
        raise ValueError(f"--modes must be a comma separated subset of {ALL_ARMS}; got {args.modes!r}")
    args.arm_list = list(dict.fromkeys(arms))
    if args.pre_eval_only and args.pre_eval_json:
        raise ValueError("--pre-eval-only and --pre-eval-json are mutually exclusive")
    seeds_src = args.seeds if args.seeds else str(args.seed)
    args.seed_list = list(dict.fromkeys(int(s) for s in str(seeds_src).split(",") if s.strip()))
    if not args.seed_list:
        raise ValueError("no seeds given")
    args.lora_target_list = [t.strip() for t in str(args.lora_targets).split(",") if t.strip()]
    args.eos_token_id_list = (
        [int(t) for t in str(args.eos_token_ids).split(",") if t.strip()] if args.eos_token_ids else None
    )
    if tiny and args.eos_token_id_list is None:
        args.eos_token_id_list = [1]  # exercise early termination / variable-length rollouts
    for name in ("num_steps", "group_size", "groups_per_step", "max_new_tokens", "ppo_epochs", "eval_batch_size"):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.group_size < 2:
        raise ValueError("--group-size must be >= 2 (group-normalised advantages need reward variance)")
    if args.eval_size < 0:
        raise ValueError("--eval-size must be >= 0")
    if not 0.0 < args.top_frac <= 1.0 or not 0.0 < args.target_ratio <= 1.0:
        raise ValueError("--top-frac and --target-ratio must be in (0, 1]")
    if args.packed_u_checkpointing:
        args.packed_kernels = True
    if args.grad_checkpointing and args.packed_kernels and not args.packed_u_checkpointing:
        # Avoid HF activation checkpointing wrapping non-U-ckpt packed ops (which would recompute
        # dense O(T^2) attention and double-offload stream_cpu buffers); dense arm still uses HF ckpt.
        args.packed_u_checkpointing = True
    if args.packed_kv_storage != "exact" and not args.packed_kernels:
        raise ValueError("--packed-kv-storage requires --packed-kernels")
    if args.ni_margin < 0 or not 0.0 < args.confidence < 1.0:
        raise ValueError("--ni-margin must be >= 0 and --confidence in (0, 1)")
    return args


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return resolve_args(build_parser().parse_args(argv))


# ======================================================================================
# Models, precision and training modes
# ======================================================================================

def build_tiny_model(
    seed: int,
    device: torch.device,
    vocab_size: int = 128,
    arch: str = "qwen2",
) -> nn.Module:
    """Tiny randomly initialised causal LM (float32) for CPU smoke runs and tests."""
    torch.manual_seed(seed)
    kwargs = dict(
        vocab_size=int(vocab_size),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    if arch == "qwen3":
        from transformers import Qwen3Config, Qwen3ForCausalLM

        model: nn.Module = Qwen3ForCausalLM(Qwen3Config(**kwargs))
    elif arch == "qwen2":
        from transformers import Qwen2Config, Qwen2ForCausalLM

        model = Qwen2ForCausalLM(Qwen2Config(**kwargs))
    else:
        raise ValueError(f"unknown tiny arch {arch!r}")
    return model.to(device=device, dtype=torch.float32).eval()


def load_real_model(args: argparse.Namespace, device: torch.device) -> tuple[nn.Module, Any]:
    """Load checkpoint + tokenizer. bf16 on CUDA (frozen-base dtype), float32 elsewhere."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    load_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=bool(args.trust_remote_code))
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=load_dtype, trust_remote_code=bool(args.trust_remote_code)
    )
    return model.to(device).eval(), tokenizer


def split_body_head(model: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Return `(body, head)` with `logits = head(body(input_ids).last_hidden_state)`.

    Using the body directly lets the script apply the vocabulary projection only where it is
    needed (decision tokens) and in float32, instead of materialising `[T, V]` logits.
    """
    body = getattr(model, "base_model", None)
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if body is None or body is model or head is None or not hasattr(head, "weight"):
        raise NotImplementedError(
            f"{type(model).__name__}: need a causal LM with a separate base model and a linear lm_head."
        )
    return body, head


def trainable_named_parameters(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def assert_trainable_float32(model: nn.Module) -> int:
    """Raise if any trainable parameter is not float32; return the number of trainable elements."""
    named = trainable_named_parameters(model)
    if not named:
        raise RuntimeError("the model has no trainable parameters")
    bad = [(n, str(p.dtype)) for n, p in named if p.dtype != torch.float32]
    if bad:
        raise RuntimeError(
            f"{len(bad)} trainable parameter tensor(s) are not float32 (e.g. {bad[0][0]}: {bad[0][1]}). "
            "Low-precision trainable weights silently swallow small optimizer updates."
        )
    return sum(int(p.numel()) for _, p in named)


def active_dropout_sources(model: nn.Module) -> list[str]:
    """Names of dropout modules / config entries with a non-zero rate."""
    found = [
        f"module:{name}" for name, m in model.named_modules()
        if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.AlphaDropout)) and m.p > 0
    ]
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "to_dict"):
        for key, value in cfg.to_dict().items():
            if ("dropout" in key or "pdrop" in key) and isinstance(value, (int, float)) and not isinstance(value, bool):
                if float(value) > 0.0:
                    found.append(f"config:{key}={value}")
    return found


@dataclass
class PolicyBundle:
    """The trainable policy, how to run it, and how to get the frozen reference policy.

    Attributes:
        model / body / head: causal LM, its base model and its `lm_head`.
        train_mode: `"full"` or `"lora"`.
        amp_dtype: autocast dtype for forward passes (None = no autocast).
        ref_model / ref_body / ref_head: `full` mode only: frozen copy of the initial weights (KL
            reference AND the store every arm is reset from).
        module_train_mode: `nn.Module.training` flag used for BOTH the scoring pass and the
            training pass (True only with activation checkpointing).
        lora_names: names of the adapted modules (`lora` mode).
        head_chunk: positions per float32 vocabulary-projection chunk in the scoring pass.
    """

    model: nn.Module
    body: nn.Module
    head: nn.Module
    tokenizer: Any
    device: torch.device
    train_mode: str
    amp_dtype: Optional[torch.dtype] = None
    ref_model: Optional[nn.Module] = None
    ref_body: Optional[nn.Module] = None
    ref_head: Optional[nn.Module] = None
    module_train_mode: bool = False
    lora_names: list[str] = field(default_factory=list)
    head_chunk: int = 256
    _head_cache: dict[int, torch.Tensor] = field(default_factory=dict)

    def autocast(self) -> Any:
        """Autocast context for forward passes (a disabled context when AMP is off)."""
        if self.amp_dtype is None:
            return torch.autocast(device_type=self.device.type, enabled=False)
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    def head_logits(self, head: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
        """Float32 logits `[N, V]` from hidden states `[N, d]` of any dtype.

        The projection is evaluated in float32 with autocast disabled. A non-float32 head weight
        (frozen bf16 base / reference) is converted once and cached (`V * d * 4` bytes).
        """
        weight = head.weight
        if weight.dtype != torch.float32:
            key = id(head)
            if key not in self._head_cache:
                if weight.requires_grad:
                    raise RuntimeError("a trainable lm_head must be float32")
                self._head_cache[key] = weight.detach().float()
            weight = self._head_cache[key]
        bias = getattr(head, "bias", None)
        with torch.autocast(device_type=self.device.type, enabled=False):
            return F.linear(hidden.float(), weight, None if bias is None else bias.float())

    def reset(self, seed: int) -> None:
        """Put the trainable parameters back to the common initial state for `seed`.

        `lora`: deterministic re-initialisation of the adapters (`A` from `(seed, name)`, `B = 0`),
        the base is frozen and untouched. `full`: copy of the reference weights (cast to float32).
        """
        if self.train_mode == "lora":
            reset_lora(self.model, seed)
            return
        assert self.ref_model is not None
        ref_params = dict(self.ref_model.named_parameters())
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                param.copy_(ref_params[name])

    @contextmanager
    def reference(self) -> Iterator[tuple[nn.Module, nn.Module]]:
        """Yield `(body, head)` of the frozen reference policy (the initial policy of every arm)."""
        if self.train_mode == "lora":
            with lora_disabled(self.model):
                yield self.body, self.head
        else:
            assert self.ref_body is not None and self.ref_head is not None
            yield self.ref_body, self.ref_head

    def forward_param_dtype(self) -> Optional[torch.dtype]:
        """Dtype the trainable parameters are rounded to inside the forward pass (None = float32).

        Under autocast every weight of an autocast-eligible op is cast to the autocast dtype; LoRA
        adapters on a non-float32 base are cast to the activation dtype. An update that vanishes
        after this rounding does not change the function the model computes.
        """
        if self._lora_float32_compute():
            return None  # adapter path evaluated in float32 with autocast disabled
        if self.amp_dtype is not None:
            return self.amp_dtype
        if self.train_mode == "lora":
            base_dtype = next((p.dtype for p in self.model.parameters() if not p.requires_grad), torch.float32)
            return None if base_dtype == torch.float32 else base_dtype
        return None

    def _lora_float32_compute(self) -> bool:
        mods = lora_modules(self.model) if self.train_mode == "lora" else []
        return bool(mods) and all(m.compute_in_float32 for _, m in mods)

    def set_mode(self) -> None:
        self.model.train(self.module_train_mode)
        if self.ref_model is not None:
            self.ref_model.eval()


def _unique_param_count(model: nn.Module) -> tuple[int, int]:
    """(number of parameter elements, bytes as currently stored), shared tensors counted once."""
    seen: set[int] = set()
    n = nbytes = 0
    for p in model.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        n += int(p.numel())
        nbytes += int(p.numel()) * int(p.element_size())
    return n, nbytes


def _device_total_bytes(device: torch.device) -> Optional[int]:
    if device.type == "cuda":
        return int(torch.cuda.get_device_properties(device).total_memory)
    try:
        return int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return None


def estimate_memory(
    model: nn.Module,
    *,
    device: torch.device,
    seq_len: int,
    group_size: int,
    rollout_batch_size: Optional[int],
    top_frac: float,
    lora_rank: int,
    lora_targets: Sequence[str],
    amp: str,
    grad_checkpointing: bool,
    headroom: float,
    device_total_bytes: Optional[int] = None,
) -> dict[str, Any]:
    """CRUDE peak-memory estimate (GiB) for the two training modes. Nothing here is measured.

    Model state:
      full: 16 bytes per parameter (float32 weight + gradient + two AdamW moments) plus the frozen
            reference copy (2 bytes per parameter on CUDA, 4 elsewhere).
      lora: the frozen base as loaded plus 16 bytes per adapter parameter.
      Both: one float32 copy of a non-float32 `lm_head` weight (`V * d * 4` bytes).
    Activations of ONE training sequence of `seq_len` tokens (batch size 1), assumed constants:
      `seq_len * L * (15 * d + 4 * d_ff)` elements kept for backward (attention projections, norms,
      rotary, MLP gate/act/up/product, CDWB `torch.where` copies), times 1.25 slack. Bytes per
      element: 2 when the forward is bf16 (lora mode with a bf16 base or bf16 autocast; full mode
      only with `--amp bf16`), else 4. With activation checkpointing: one layer of that plus the
      `L * seq_len * d` layer boundaries. Assumes the attention kernel keeps no `[H, T, T]` tensor
      (true for flash / memory-efficient SDPA, false for the math fallback).
      Plus `3 * |S| * V * 4` bytes for the float32 logits on the decision tokens.
    Rollout phase: KV cache `batch * seq_len * L * 2 * kv_dim` elements.
    The peak is model state + max(training activations, rollout cache).
    """
    cfg = getattr(model, "config", None)
    n_params, loaded_bytes = _unique_param_count(model)
    n_layers = int(getattr(cfg, "num_hidden_layers", 0) or 0)
    d = int(getattr(cfg, "hidden_size", 0) or 0)
    d_ff = int(getattr(cfg, "intermediate_size", 4 * d) or 4 * d)
    vocab = int(getattr(cfg, "vocab_size", 0) or 0)
    n_heads = int(getattr(cfg, "num_attention_heads", 1) or 1)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_heads) or n_heads)
    head_dim = int(getattr(cfg, "head_dim", None) or (d // max(1, n_heads)))
    n_lora = planned_lora_parameter_count(model, rank=lora_rank, targets=lora_targets)
    base_is_low_precision = loaded_bytes < 4 * n_params
    act_bytes_full = 2 if resolve_amp(amp, device, "full") else 4
    act_bytes_lora = 2 if (resolve_amp(amp, device, "lora") or base_is_low_precision) else 4

    per_layer_elems = seq_len * (15 * d + 4 * d_ff)
    if grad_checkpointing:
        act_elems = (per_layer_elems + n_layers * seq_len * d) * 1.25
    else:
        act_elems = n_layers * per_layer_elems * 1.25
    n_decision = max(1, int(math.ceil(top_frac * seq_len)))
    logits_bytes = 3 * n_decision * vocab * 4
    batch = group_size if rollout_batch_size is None else min(group_size, rollout_batch_size)
    cache_elems = batch * seq_len * n_layers * 2 * n_kv * head_dim
    head_copy = vocab * d * 4 if base_is_low_precision else 0

    ref_bytes_per_param = 2 if device.type == "cuda" else 4
    full_state = 16 * n_params + ref_bytes_per_param * n_params + (head_copy if ref_bytes_per_param < 4 else 0)
    lora_state = loaded_bytes + 16 * n_lora + head_copy
    total = device_total_bytes if device_total_bytes is not None else _device_total_bytes(device)
    gib = float(1024 ** 3)
    full_act = act_elems * act_bytes_full + logits_bytes
    lora_act = act_elems * act_bytes_lora + logits_bytes
    full_cache = cache_elems * act_bytes_full
    lora_cache = cache_elems * act_bytes_lora
    full_peak = full_state + max(full_act, full_cache)
    lora_peak = lora_state + max(lora_act, lora_cache)
    return {
        "measured": False,
        "n_params": n_params,
        "n_lora_params": n_lora,
        "assumed_seq_len": int(seq_len),
        "assumed_activation_bytes": {"full": act_bytes_full, "lora": act_bytes_lora},
        "grad_checkpointing": bool(grad_checkpointing),
        "device_total_gib": None if total is None else total / gib,
        "headroom_fraction": float(headroom),
        "full": {
            "model_state_gib": full_state / gib,
            "training_activations_gib": full_act / gib,
            "rollout_cache_gib": full_cache / gib,
            "peak_gib": full_peak / gib,
        },
        "lora": {
            "model_state_gib": lora_state / gib,
            "training_activations_gib": lora_act / gib,
            "rollout_cache_gib": lora_cache / gib,
            "peak_gib": lora_peak / gib,
        },
        "full_fits": None if total is None else bool(full_peak <= headroom * total),
        "lora_fits": None if total is None else bool(lora_peak <= headroom * total),
    }


def choose_train_mode(requested: str, estimate: dict[str, Any], skip_memory_check: bool = False) -> str:
    """Resolve `--train-mode`. `auto`: full only if the estimate fits with headroom, else lora.

    An explicit `full` that does not fit raises unless `skip_memory_check` is set.
    """
    if requested == "lora":
        return "lora"
    fits = estimate.get("full_fits")
    if requested == "auto":
        return "full" if fits is True else "lora"
    if requested == "full":
        if fits is True or skip_memory_check:
            return "full"
        raise RuntimeError(
            "--train-mode full does not fit by the memory estimate "
            f"(estimated peak {estimate['full']['peak_gib']:.1f} GiB, device {estimate.get('device_total_gib')} GiB, "
            f"headroom {estimate['headroom_fraction']}). Use --train-mode lora, or --skip-memory-check to try anyway."
        )
    raise ValueError(f"unknown train mode {requested!r}")


def resolve_amp(requested: str, device: torch.device, train_mode: str) -> bool:
    """Whether forward passes run under bf16 autocast.

    `auto`: only for `lora` mode on CUDA. `full` mode defaults to a float32 forward because
    autocast would round the float32 master weights to bf16 in every forward (see module docstring).
    """
    if requested == "bf16":
        return True
    if requested == "off":
        return False
    if requested == "auto":
        return bool(device.type == "cuda" and train_mode == "lora")
    raise ValueError(f"unknown --amp value {requested!r}")


def setup_policy(
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    train_mode: str,
    args: argparse.Namespace,
) -> PolicyBundle:
    """Turn a loaded model into a `PolicyBundle` for `train_mode` (modifies / wraps `model`)."""
    amp_dtype = torch.bfloat16 if resolve_amp(args.amp, device, train_mode) else None
    ref_model = None
    lora_names: list[str] = []
    if train_mode == "lora":
        lora_names = attach_lora(
            model, rank=args.lora_rank, alpha=args.lora_alpha, targets=args.lora_target_list, seed=args.seed_list[0],
            compute_in_float32=bool(args.lora_compute_float32),
        )
        policy = model
    elif train_mode == "full":
        # `model` (as loaded: bf16 on CUDA) becomes the frozen reference / initial-weight store;
        # the trainable policy is a float32 copy. Two copies in total, not three.
        ref_model = model
        policy = copy.deepcopy(model).float()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        for p in policy.parameters():
            p.requires_grad_(True)
        ref_model.eval()
    else:
        raise ValueError(f"unknown train mode {train_mode!r}")

    module_train_mode = False
    if args.grad_checkpointing:
        sources = active_dropout_sources(policy)
        if sources:
            raise ValueError(
                "--grad-checkpointing needs module train mode, but the model has active dropout "
                f"({sources[:3]}); the scoring pass and the training pass would disagree."
            )
        if hasattr(policy, "activation_checkpointing_enable"):
            policy.activation_checkpointing_enable()
        else:
            policy.gradient_checkpointing_enable()
        module_train_mode = True

    body, head = split_body_head(policy)
    bundle = PolicyBundle(
        model=policy, body=body, head=head, tokenizer=tokenizer, device=device, train_mode=train_mode,
        amp_dtype=amp_dtype, ref_model=ref_model, module_train_mode=module_train_mode, lora_names=lora_names,
        head_chunk=max(1, int(args.head_chunk)),
    )
    if ref_model is not None:
        bundle.ref_body, bundle.ref_head = split_body_head(ref_model)
    bundle.set_mode()
    assert_trainable_float32(policy)
    return bundle


@torch.no_grad()
def verify_head_split(bundle: PolicyBundle, input_ids: torch.Tensor) -> float:
    """Check `head(body(x))` reproduces `model(x).logits`; return the max abs difference.

    Guards the body/head shortcut against architectures that post-process logits.
    """
    with bundle.autocast():
        full = bundle.model(input_ids=input_ids, use_cache=False).logits.float()
        hidden = bundle.body(input_ids=input_ids, use_cache=False).last_hidden_state
        split = bundle.head(hidden).float()
    diff = float((full - split).abs().max().item())
    scale = max(1.0, float(full.abs().max().item()))
    if not math.isfinite(diff) or diff > 1e-2 * scale:
        raise NotImplementedError(
            f"lm_head(base_model(x)) differs from model(x).logits by {diff:.3g}; this architecture is not supported."
        )
    return diff


# ======================================================================================
# Weight-change monitor ("did the optimizer actually move the weights?")
# ======================================================================================

class WeightChangeMonitor:
    """Tracks whether optimizer steps change the trainable parameters.

    For every parameter tensor a fixed set of at most `max_elems_per_tensor` flat positions is
    watched (all positions for small tensors, a seeded random sample with replacement otherwise),
    so the cost is negligible even for billions of parameters.

    `forward_dtype` (e.g. `torch.bfloat16`): the precision the forward pass rounds these parameters
    to (autocast, or LoRA adapters on a bf16 base). When given, "changed" is ALSO evaluated after
    rounding old and new values to that dtype (`frac_changed_given_grad_forward`), because an
    update that disappears in that rounding does not change what the model computes.

    Usage per optimizer step: `observe_grads()` (optional, any step), and around the FIRST step
    `before_step()` ... `optimizer.step()` ... `after_step()`. `summary()` compares the current
    values with those at construction time.
    """

    def __init__(
        self,
        named_params: Sequence[tuple[str, torch.Tensor]],
        max_elems_per_tensor: int = 65_536,
        seed: int = 0,
        forward_dtype: Optional[torch.dtype] = None,
    ) -> None:
        self.forward_dtype = forward_dtype
        self.names = [n for n, _ in named_params]
        self.params = [p for _, p in named_params]
        self.total_elements = sum(int(p.numel()) for p in self.params)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        self.index: list[Optional[torch.Tensor]] = []
        for p in self.params:
            n = int(p.numel())
            if n <= max_elems_per_tensor:
                self.index.append(None)
            else:
                self.index.append(torch.randint(0, n, (max_elems_per_tensor,), generator=gen).to(p.device))
        self.initial = self._values()
        self.ever_grad = [torch.zeros(v.shape, dtype=torch.bool, device=v.device) for v in self.initial]
        self._pre: Optional[list[torch.Tensor]] = None
        self._pre_grad_nz: Optional[list[torch.Tensor]] = None
        self.num_watched = sum(int(v.numel()) for v in self.initial)

    def _pick(self, tensor: torch.Tensor, idx: Optional[torch.Tensor]) -> torch.Tensor:
        flat = tensor.detach().reshape(-1)
        return flat.clone() if idx is None else flat[idx]

    def _values(self) -> list[torch.Tensor]:
        return [self._pick(p, idx) for p, idx in zip(self.params, self.index)]

    def _grad_nonzero(self) -> list[torch.Tensor]:
        out = []
        for p, idx, init in zip(self.params, self.index, self.initial):
            if p.grad is None:
                out.append(torch.zeros(init.shape, dtype=torch.bool, device=init.device))
            else:
                out.append(self._pick(p.grad, idx) != 0)
        return out

    def observe_grads(self) -> None:
        """Remember which watched elements have a non-zero gradient right now."""
        for ever, now in zip(self.ever_grad, self._grad_nonzero()):
            ever |= now

    def before_step(self) -> None:
        self._pre = self._values()
        self._pre_grad_nz = self._grad_nonzero()

    def _stats(self, pre: list[torch.Tensor], post: list[torch.Tensor], grad_nz: list[torch.Tensor]) -> dict[str, Any]:
        n = n_changed = n_grad = n_changed_grad = n_changed_grad_fwd = 0
        fwd = self.forward_dtype
        diff_sq = pre_sq = 0.0
        max_abs = 0.0
        tensors_with_grad = tensors_unchanged_with_grad = 0
        for a, b, g in zip(pre, post, grad_nz):
            changed = a != b
            n += int(a.numel())
            n_changed += int(changed.sum().item())
            n_grad += int(g.sum().item())
            cg = int((changed & g).sum().item())
            n_changed_grad += cg
            if fwd is not None:
                n_changed_grad_fwd += int(((a.to(fwd) != b.to(fwd)) & g).sum().item())
            if bool(g.any().item()):
                tensors_with_grad += 1
                if cg == 0:
                    tensors_unchanged_with_grad += 1
            delta = b.double() - a.double()
            diff_sq += float((delta * delta).sum().item())
            pre_sq += float((a.double() * a.double()).sum().item())
            if delta.numel():
                max_abs = max(max_abs, float(delta.abs().max().item()))
        return {
            "num_watched_elements": n,
            "frac_with_grad": (n_grad / n) if n else 0.0,
            "frac_changed": (n_changed / n) if n else 0.0,
            "frac_changed_given_grad": (n_changed_grad / n_grad) if n_grad else None,
            "forward_dtype": None if fwd is None else str(fwd),
            "frac_changed_given_grad_forward": (
                None if not n_grad else ((n_changed_grad_fwd if fwd is not None else n_changed_grad) / n_grad)
            ),
            "rel_update_norm": (math.sqrt(diff_sq) / math.sqrt(pre_sq)) if pre_sq > 0 else None,
            "update_norm": math.sqrt(diff_sq),
            "max_abs_update": max_abs,
            "num_tensors_with_grad": tensors_with_grad,
            "num_tensors_with_grad_unchanged": tensors_unchanged_with_grad,
        }

    def after_step(self) -> dict[str, Any]:
        """Statistics of the step bracketed by `before_step()`; see `check_weights_moved`."""
        if self._pre is None or self._pre_grad_nz is None:
            raise RuntimeError("after_step() called without before_step()")
        stats = self._stats(self._pre, self._values(), self._pre_grad_nz)
        self._pre = self._pre_grad_nz = None
        return stats

    def summary(self) -> dict[str, Any]:
        """Current values vs the values at construction; the gradient mask is 'ever non-zero'."""
        return self._stats(self.initial, self._values(), self.ever_grad)

    def initial_signature(self) -> list[torch.Tensor]:
        """CPU copies of the watched initial values (to compare the starting point of two arms)."""
        return [v.detach().to("cpu") for v in self.initial]


def check_weights_moved(stats: Optional[dict[str, Any]], min_frac: float) -> tuple[bool, str]:
    """Decide whether a step (or a run) moved the weights.

    The decisive number is `frac_changed_given_grad_forward`: of the watched elements that had a
    non-zero gradient, the fraction whose value changed at the precision the forward pass uses
    (equal to `frac_changed_given_grad` for a float32 forward). Elements with a zero gradient are
    not expected to move (e.g. LoRA `A` matrices on the very first step, because `B = 0`).
    """
    if not stats:
        return False, "no optimizer step was taken"
    frac = stats.get("frac_changed_given_grad_forward", stats.get("frac_changed_given_grad"))
    if frac is None:
        return False, "no trainable element received a non-zero gradient"
    rel = stats.get("rel_update_norm")
    rel_txt = "n/a" if rel is None else f"{rel:.3g}"
    raw = stats.get("frac_changed_given_grad")
    precision = stats.get("forward_dtype") or "float32"
    detail = (
        f"{100.0 * frac:.1f}% of elements with gradient changed at forward precision ({precision}; "
        f"threshold {100.0 * min_frac:.0f}%), {100.0 * (raw if raw is not None else frac):.1f}% changed as stored, "
        f"relative update norm {rel_txt}"
    )
    return bool(frac >= min_frac), detail


def signatures_equal(a: Sequence[torch.Tensor], b: Sequence[torch.Tensor]) -> bool:
    return len(a) == len(b) and all(x.shape == y.shape and bool(torch.equal(x, y)) for x, y in zip(a, b))


def serialize_initial_signature(
    names: Sequence[str], tensors: Sequence[torch.Tensor]
) -> dict[str, Any]:
    """Build a compact, exact SHA-256 digest of watched initial parameter values for JSON storage."""
    if len(names) != len(tensors):
        raise ValueError(f"signature names ({len(names)}) and tensors ({len(tensors)}) length mismatch")
    h_all = hashlib.sha256()
    per_param: list[dict[str, Any]] = []
    total_elems = 0
    for name, t in zip(names, tensors):
        t_cpu = t.detach().to("cpu").contiguous()
        raw_bytes = t_cpu.numpy().tobytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        h_all.update(str(name).encode("utf-8"))
        h_all.update(b"\0")
        h_all.update(str(tuple(t_cpu.shape)).encode("utf-8"))
        h_all.update(str(t_cpu.dtype).encode("utf-8"))
        h_all.update(raw_bytes)
        total_elems += int(t_cpu.numel())
        per_param.append({
            "name": str(name),
            "shape": [int(d) for d in t_cpu.shape],
            "dtype": str(t_cpu.dtype),
            "sha256": digest,
        })
    return {
        "version": 1,
        "num_tensors": len(per_param),
        "num_watched_elements": total_elems,
        "sha256": h_all.hexdigest(),
        "tensors": per_param,
    }


def serialized_signatures_equal(a: Any, b: Any) -> bool:
    """Exact comparison of two serialized initial signatures."""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    return (
        a.get("version") == b.get("version")
        and a.get("num_tensors") == b.get("num_tensors")
        and a.get("num_watched_elements") == b.get("num_watched_elements")
        and isinstance(a.get("sha256"), str)
        and a.get("sha256") == b.get("sha256")
        and a.get("tensors") == b.get("tensors")
    )


def compute_initial_signature(bundle: PolicyBundle) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Compute watched initial parameter tensors and their compact JSON digest."""
    named = trainable_named_parameters(bundle.model)
    monitor = WeightChangeMonitor(named, seed=0, forward_dtype=bundle.forward_param_dtype())
    raw = monitor.initial_signature()
    return raw, serialize_initial_signature([n for n, _ in named], raw)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_json_safe(payload), f, indent=2, allow_nan=False)
    os.replace(tmp, path)
    return path


def load_and_verify_pre_eval(
    path: Path,
    *,
    eval_tasks: Sequence[Task],
    init_signature: dict[str, Any],
    args: argparse.Namespace,
    eval_source: str,
) -> dict[str, Any]:
    """Load a saved `pre_eval.json` and assert exact identity with current model & eval tasks."""
    if not path.is_file():
        raise FileNotFoundError(f"--pre-eval-json not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"--pre-eval-json must contain a JSON object: {path}")
    for req in ("eval_item_ids", "pre_correct", "pre_eval", "initial_signature"):
        if req not in data:
            raise ValueError(f"--pre-eval-json missing required field {req!r}: {path}")
    expected_ids = [t.task_id for t in eval_tasks]
    loaded_ids = list(data["eval_item_ids"])
    if loaded_ids != expected_ids:
        raise ValueError(
            f"--pre-eval-json eval_item_ids mismatch: loaded {len(loaded_ids)} items "
            f"(first 3: {loaded_ids[:3]}) vs current {len(expected_ids)} items (first 3: {expected_ids[:3]})"
        )
    loaded_correct = [bool(x) for x in data["pre_correct"]]
    if len(loaded_correct) != len(expected_ids):
        raise ValueError(
            f"--pre-eval-json pre_correct length ({len(loaded_correct)}) != eval_item_ids ({len(expected_ids)})"
        )
    if not serialized_signatures_equal(data["initial_signature"], init_signature):
        raise ValueError(
            "--pre-eval-json initial_signature mismatch: the current model's initial trainable weights do not "
            f"match {path} (loaded sha256={data['initial_signature'].get('sha256') if isinstance(data['initial_signature'], dict) else None!r} "
            f"vs current sha256={init_signature.get('sha256')!r})"
        )
    checks = [
        ("model", args.model),
        ("eval_dataset", eval_source),
        ("eval_size", int(args.eval_size)),
        ("eval_seed", int(args.eval_seed)),
        ("eval_max_new_tokens", int(args.eval_max_new_tokens)),
        ("enable_thinking", args.enable_thinking),
        ("model_kind", args.model_kind),
    ]
    for key, expected in checks:
        if key in data and data[key] != expected:
            raise ValueError(
                f"--pre-eval-json setting mismatch for {key!r}: loaded {data[key]!r} vs current {expected!r}"
            )
    return data


# ======================================================================================
# Scoring (pre-update policy), decision tokens S and active set U
# ======================================================================================

@torch.no_grad()
def score_positions(
    bundle: PolicyBundle,
    body: nn.Module,
    head: nn.Module,
    input_ids: torch.Tensor,
    positions: Optional[torch.Tensor] = None,
    want_entropy: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Next-token log-probs (and entropies) at `positions` without materialising `[T, V]` logits.

    Args:
        input_ids: `[1, T]`, unpadded.
        positions: 1-D long tensor of positions `p` in `[0, T - 2]`; position `p` predicts token
            `p + 1`. Default: all `T - 1` such positions.

    Returns:
        `(token_logprob [N] float32, entropy [N] float32 or None)`, where `token_logprob[i]` is
        `log pi(input_ids[positions[i] + 1] | input_ids[: positions[i] + 1])` in nats.
    """
    seq_len = int(input_ids.shape[1])
    device = input_ids.device
    if positions is None:
        positions = torch.arange(seq_len - 1, device=device, dtype=torch.long)
    with bundle.autocast():
        hidden = body(input_ids=input_ids, use_cache=False).last_hidden_state[0]  # [T, d]
    targets = input_ids[0, positions + 1]
    n = int(positions.numel())
    tok_lp = torch.empty(n, dtype=torch.float32, device=device)
    entropy = torch.empty(n, dtype=torch.float32, device=device) if want_entropy else None
    chunk = max(1, int(bundle.head_chunk))
    for a in range(0, n, chunk):
        sl = positions[a : a + chunk]
        logits_chunk = bundle.head_logits(head, hidden.index_select(0, sl))
        log_probs = F.log_softmax(logits_chunk, dim=-1)
        tok_lp[a : a + chunk] = log_probs.gather(-1, targets[a : a + chunk, None]).squeeze(-1)
        if entropy is not None:
            entropy[a : a + chunk] = safe_categorical_entropy(logits_chunk)
    return tok_lp, entropy


def select_decision_positions(scores: torch.Tensor, top_frac: float, start: int) -> torch.Tensor:
    """Top-`top_frac` positions of `scores[start:]` by score (sorted ascending positions).

    Same rule as `cdwb.selection.select_decision_tokens` (`k = max(1, ceil(top_frac * n))`), but
    takes per-position scores (entropies) instead of logits, so no `[T, V]` tensor is needed.
    """
    n_total = int(scores.shape[0])
    start = max(0, min(int(start), n_total))
    n = n_total - start
    if n <= 0 or top_frac <= 0.0:
        return torch.empty(0, dtype=torch.long, device=scores.device)
    k = max(1, min(n, int(math.ceil(top_frac * n))))
    top = torch.topk(scores[start:], k=k, largest=True, sorted=False).indices
    return torch.sort(top + start).values.to(dtype=torch.long)


@dataclass
class PreparedRollout:
    """Everything fixed BEFORE the update for one rollout with a non-zero advantage.

    Attributes:
        input_ids: `[1, T]` unpadded sequence (prompt + response).
        advantage: group-normalised advantage (float).
        s_idx: `[|S|]` decision positions in `[P - 1, T - 2]` (position `p` predicts token `p+1`).
        targets: `[|S|]` the sampled tokens `input_ids[0, s_idx + 1]`, all inside the response.
        old_lp: `[|S|]` float32 log-probs of `targets` under the pre-update policy.
        ref_lp: `[|S|]` float32 log-probs under the frozen reference policy (None if KL is off).
        active_mask: `[T]` bool U (None for the dense arm); always contains `s_idx`.
        selection: sizes / fractions describing S and U.
    """

    input_ids: torch.Tensor
    advantage: float
    s_idx: torch.Tensor
    targets: torch.Tensor
    old_lp: torch.Tensor
    ref_lp: Optional[torch.Tensor]
    active_mask: Optional[torch.Tensor]
    selection: dict[str, float]
    score_sec: float = 0.0
    select_sec: float = 0.0


def _sync_time(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


@torch.no_grad()
def _select_tokendrop_global(
    bundle: PolicyBundle,
    input_ids: torch.Tensor,
    decision_indices: torch.Tensor,
    *,
    target_ratio: float,
    causal_only: bool = True,
) -> ActiveSetResult:
    """TokenDrop (ICML 2026) global residual-update norm active-set selector.

    Measures layer-normalized forward residual-update L2 norm `||h_{l+1}[t] - h_l[t]||_2` across
    all decoder layers, averages across layers, restricts candidates to causal positions
    `t <= max(S)` (when `causal_only=True`), and unions `S` with the highest-scoring remaining
    tokens to match `target_ratio`. Produces a single shared `U` compatible with both
    `CDWBContext` and `CDWBPackedContext`.
    """
    seq_len = int(input_ids.shape[1])
    device = input_ids.device
    layers = get_decoder_layers(bundle.model)
    num_layers = len(layers)

    s_clean = torch.unique(
        decision_indices.to(device=device, dtype=torch.long)[
            (decision_indices >= 0) & (decision_indices < seq_len)
        ],
        sorted=True,
    )
    target_budget = max(int(s_clean.numel()), min(seq_len, int(round(float(target_ratio) * seq_len))))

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
        with bundle.autocast():
            bundle.body(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    layer_means = resnorms.mean(dim=1, keepdim=True).clamp(min=1e-8)
    agg_score = (resnorms / layer_means).mean(dim=0)  # [T]

    eligible = torch.ones(seq_len, dtype=torch.bool, device=device)
    eligible[s_clean] = False
    if causal_only and s_clean.numel() > 0:
        max_s = int(s_clean.max().item())
        if max_s + 1 < seq_len:
            eligible[max_s + 1 :] = False

    rem_budget = max(0, target_budget - int(s_clean.numel()))
    num_elig = int(eligible.sum().item())
    if rem_budget > 0 and num_elig > 0:
        k_pick = min(rem_budget, num_elig)
        masked = torch.where(eligible, agg_score, torch.full_like(agg_score, -1.0))
        picked = torch.topk(masked, k=k_pick, largest=True, sorted=False).indices
        active_idx = torch.sort(torch.cat([s_clean, picked])).values
    else:
        picked = torch.empty(0, dtype=torch.long, device=device)
        active_idx = s_clean.clone()

    active_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
    active_mask[active_idx] = True
    return ActiveSetResult(
        decision_indices=s_clean.to("cpu"),
        window_indices=torch.empty(0, dtype=torch.long),
        anchor_indices=torch.sort(picked).values.to("cpu"),
        active_indices=active_idx.to("cpu"),
        active_mask=active_mask.to("cpu"),
        active_ratio=float(active_idx.numel()) / float(seq_len),
    )


def select_active_for_arm(
    bundle: PolicyBundle,
    arm: str,
    input_ids: torch.Tensor,
    s_idx: torch.Tensor,
    prompt_len: int,
    args: argparse.Namespace,
    sel_seed: int,
) -> Optional[ActiveSetResult]:
    """Active set U for one rollout, from the pre-update policy. None for the dense arm.

    `cdwb` uses head-averaged attention rows of the decision tokens only (and of the hop-1 anchors
    for the second hop), extracted in query chunks, so memory is `L * |Q| * T` floats on the CPU.
    `tokendrop_global` selects top-`target_ratio` causal tokens by layer-normalized residual-update
    L2 norm `||h_{l+1} - h_l||_2` union `S`.
    """
    if arm == DENSE_ARM:
        return None
    seq_len = int(input_ids.shape[1])
    s_cpu = s_idx.detach().to("cpu")
    if arm == "random_u":
        return select_active_set(
            seq_len=seq_len, decision_indices=s_cpu, attn_weights=None, window_size=args.window_size,
            target_ratio=args.target_ratio, num_hops=args.num_hops, depth_power=args.depth_power,
            mode="random", prompt_end=prompt_len, seed=sel_seed,
        )
    if arm == "tokendrop_global":
        return _select_tokendrop_global(
            bundle=bundle,
            input_ids=input_ids,
            decision_indices=s_idx,
            target_ratio=args.target_ratio,
            causal_only=True,
        )

    if bool(getattr(args, "packed_kernels", False)):
        with bundle.autocast():
            return select_active_set_fast(
                model=bundle.model,
                input_ids=input_ids,
                decision_indices=s_idx.to(device=input_ids.device, dtype=torch.long),
                window_size=args.window_size,
                target_ratio=args.target_ratio,
                num_hops=args.num_hops,
                depth_power=args.depth_power,
                mode="cdwb",
                prompt_end=prompt_len,
                seed=sel_seed,
                backend=str(getattr(args, "packed_backend", "auto")),
            )

    def _attn(queries: torch.Tensor) -> list[torch.Tensor]:
        with bundle.autocast():
            return extract_layer_attentions_for_queries(
                bundle.body, input_ids, query_indices=queries.to(device=input_ids.device, dtype=torch.long),
                squeeze_batch=True, output_device="cpu", head_reduce="mean",
                query_chunk_size=int(args.attn_query_chunk),
            )

    return select_active_set(
        seq_len=seq_len, decision_indices=s_cpu, attn_weights=_attn(s_cpu), window_size=args.window_size,
        target_ratio=args.target_ratio, num_hops=args.num_hops, depth_power=args.depth_power,
        mode="cdwb", prompt_end=prompt_len, seed=sel_seed, query_indices=s_cpu, attn_query_fn=_attn,
    )


def _selection_stats(seq_len: int, s_idx: torch.Tensor, res: Optional[ActiveSetResult]) -> dict[str, float]:
    n_s = int(s_idx.numel())
    if res is None:
        return {"active_ratio": 1.0, "decision_frac": n_s / seq_len, "frac_u_decision": n_s / seq_len,
                "frac_u_window": 0.0, "frac_u_anchor": 0.0, "frac_u_random": 0.0, "num_active": float(seq_len)}
    n_u = max(1, int(res.active_indices.numel()))
    n_anchor = int(res.anchor_indices.numel())
    n_window_only = 0
    if int(res.window_indices.numel()) > 0:
        union = torch.unique(torch.cat([res.window_indices, res.decision_indices]))
        n_window_only = int(union.numel()) - int(res.decision_indices.numel())
    n_other = n_u - int(res.decision_indices.numel()) - n_window_only - n_anchor
    return {
        "active_ratio": float(res.active_ratio),
        "decision_frac": n_s / seq_len,
        "frac_u_decision": int(res.decision_indices.numel()) / n_u,
        "frac_u_window": n_window_only / n_u,
        "frac_u_anchor": n_anchor / n_u,
        "frac_u_random": max(0, n_other) / n_u,
        "num_active": float(n_u),
    }


def prepare_rollout(
    bundle: PolicyBundle,
    rollout: Rollout,
    arm: str,
    args: argparse.Namespace,
    sel_seed: int,
) -> Optional[PreparedRollout]:
    """Score one rollout with the PRE-UPDATE policy and fix S, old/reference log-probs and U.

    Returns None for a rollout with an empty response. No padding is involved anywhere: the
    rollout tensor is `[1, T]` and ends with its last generated token (EOS / stop token included).
    """
    ids = rollout.input_ids
    seq_len = int(ids.shape[1])
    prompt_len = int(rollout.response_start)
    if seq_len < 2 or seq_len - prompt_len < 1:
        return None
    t0 = _sync_time(bundle.device)
    _lp_all, entropy = score_positions(bundle, bundle.body, bundle.head, ids, want_entropy=True)
    assert entropy is not None
    s_idx = select_decision_positions(entropy, args.top_frac, start=max(prompt_len - 1, 0))
    targets = ids[0, s_idx + 1]
    old_lp = _lp_all[s_idx].clone()
    ref_lp = None
    if args.kl_coef > 0:
        with bundle.reference() as (ref_body, ref_head):
            ref_lp, _ = score_positions(bundle, ref_body, ref_head, ids, positions=s_idx)
    t1 = _sync_time(bundle.device)
    res = select_active_for_arm(bundle, arm, ids, s_idx, prompt_len, args, sel_seed)
    active_mask = None
    if res is not None:
        active_mask = res.active_mask.to(device=ids.device, dtype=torch.bool)
        if not bool(active_mask[s_idx].all().item()):
            raise RuntimeError("active set U does not contain all decision tokens S")
    t2 = _sync_time(bundle.device)
    return PreparedRollout(
        input_ids=ids, advantage=float(rollout.advantage), s_idx=s_idx, targets=targets, old_lp=old_lp,
        ref_lp=ref_lp, active_mask=active_mask, selection=_selection_stats(seq_len, s_idx, res),
        score_sec=t1 - t0, select_sec=t2 - t1,
    )


def rollout_loss_backward(
    bundle: PolicyBundle,
    item: PreparedRollout,
    args: argparse.Namespace,
    scale: float,
    check_isolation: bool = False,
) -> dict[str, Any]:
    """One forward + backward for one rollout; gradients are ACCUMULATED into `.grad`.

    Loss (float32) = `scale * mean_{t in S} [ -min(r_t A, clip(r_t, 1-eps, 1+eps) A) + kl_coef * KL_t ]`
    with `r_t = exp(logp_t - old_lp_t)` and `KL_t = exp(ref - logp) - (ref - logp) - 1`.
    For CDWB arms the forward and the backward both run inside `CDWBContext`.
    """
    ids = item.input_ids

    def _forward_backward() -> dict[str, Any]:
        with bundle.autocast():
            hidden = bundle.body(input_ids=ids, use_cache=False).last_hidden_state  # [1, T, d]
        logits = bundle.head_logits(bundle.head, hidden[0].index_select(0, item.s_idx))  # [|S|, V] float32
        cur_lp = F.log_softmax(logits, dim=-1).gather(-1, item.targets[:, None]).squeeze(-1)
        log_ratio = cur_lp - item.old_lp
        ratio = torch.exp(log_ratio)
        adv = float(item.advantage)
        clipped = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
        pg_loss = -torch.minimum(ratio * adv, clipped * adv).mean()
        if item.ref_lp is not None and args.kl_coef > 0:
            d_ref = item.ref_lp - cur_lp
            kl = (torch.exp(d_ref) - d_ref - 1.0).mean()
        else:
            kl = torch.zeros((), dtype=torch.float32, device=ids.device)
        loss = (pg_loss + args.kl_coef * kl) * scale
        if loss.dtype != torch.float32:
            raise RuntimeError(f"loss dtype is {loss.dtype}, expected float32")
        loss.backward()
        with torch.no_grad():
            outside = (ratio < 1.0 - args.clip_eps) | (ratio > 1.0 + args.clip_eps)
            return {
                "loss": float(loss.item()),
                "kl": float(kl.item()),
                "max_abs_log_ratio": float(log_ratio.abs().max().item()),
                "clip_frac": float(outside.float().mean().item()),
            }

    if item.active_mask is None:
        return _forward_backward()
    if bool(getattr(args, "packed_kernels", False)):
        ctx_mgr: Any = CDWBPackedContext(
            bundle.body,
            item.active_mask,
            kv_storage=str(getattr(args, "packed_kv_storage", "exact")),  # type: ignore[arg-type]
            backend=str(getattr(args, "packed_backend", "auto")),
            u_checkpointing=bool(getattr(args, "packed_u_checkpointing", False)),
            record_hidden_grads=check_isolation,
            hidden_grad_reduce="token_norm" if check_isolation else None,
        )
    else:
        ctx_mgr = CDWBContext(
            bundle.body, item.active_mask, record_hidden_grads=check_isolation,
            hidden_grad_reduce="token_norm" if check_isolation else None,
        )
    with ctx_mgr as ctx:
        stats = _forward_backward()  # backward INSIDE the context (required with checkpointing)
    if check_isolation:
        is_zero, max_inactive = verify_inactive_grad_zero(ctx.hidden_grads, item.active_mask, atol=args.isolation_atol)
        stats["max_inactive_grad"] = float(max_inactive)
        stats["isolation_layers_checked"] = len(ctx.hidden_grads)
        if not is_zero:
            raise RuntimeError(
                f"CDWB detach isolation violated: max inactive hidden-state gradient {max_inactive:.3e} "
                f"> atol {args.isolation_atol:g}."
            )
    return stats


# ======================================================================================
# Data
# ======================================================================================

def make_tiny_tasks(
    n_train: int, n_eval: int, seed: int, vocab_size: int = 128, num_targets: int = 4
) -> tuple[list[Task], list[Task]]:
    """Synthetic token-level tasks with DISJOINT train / eval prompts (no tokenizer).

    Prompt ids: `(2, 3, target, f1, f2, f3, 7, 8)` with `target` in `[10, 10 + num_targets)` and
    filler ids `f*` drawn from the remaining vocabulary. A rollout is correct iff its response
    contains the prompt's target id (`cdwb.rollouts.synthetic_reward`). Every (target, fillers)
    combination is used at most once, so no evaluation prompt occurs in training.
    """
    reserved = {0, 1, 2, 3, 7, 8}
    targets = list(range(10, 10 + int(num_targets)))
    if num_targets < 1 or targets[-1] >= vocab_size:
        raise ValueError(f"need 1 <= num_targets and 10 + num_targets <= vocab_size ({vocab_size})")
    fillers = [t for t in range(vocab_size) if t not in reserved and t not in targets]
    n_total = int(n_train) + int(n_eval)
    if len(fillers) < 1 or len(targets) * len(fillers) ** 3 < 2 * n_total:
        raise ValueError("vocabulary too small for the requested number of distinct tiny tasks")
    rng = random.Random(f"cdwb-tiny-tasks:{int(seed)}")
    seen: set[tuple[int, ...]] = set()
    prompts: list[tuple[int, tuple[int, ...]]] = []
    while len(prompts) < n_total:
        target = rng.choice(targets)
        ids = (2, 3, target, rng.choice(fillers), rng.choice(fillers), rng.choice(fillers), 7, 8)
        if ids in seen:
            continue
        seen.add(ids)
        prompts.append((target, ids))

    def _task(i: int, split: str, target: int, ids: tuple[int, ...]) -> Task:
        return Task(task_id=f"tiny-{split}-{i}", question="", answer=str(target), source="synthetic",
                    split=split, prompt_ids=ids, target_token=target)

    train = [_task(i, "train", t, ids) for i, (t, ids) in enumerate(prompts[:n_train])]
    evals = [_task(i, "test", t, ids) for i, (t, ids) in enumerate(prompts[n_train:])]
    return train, evals


def load_data(args: argparse.Namespace) -> tuple[list[Task], list[Task], dict[str, Any]]:
    """Training tasks (train split only) and a fixed, disjoint held-out evaluation set."""
    n_train = int(args.num_train_tasks or (args.num_steps * args.groups_per_step))
    if args.tiny_debug:
        train, evals = make_tiny_tasks(
            max(n_train, 8), args.eval_size, seed=args.seed_list[0],
            vocab_size=args.tiny_vocab_size, num_targets=args.tiny_num_targets,
        )
        info = {"train_source": "synthetic-tiny", "eval_source": "synthetic-tiny"}
    else:
        if args.dataset == "math500":
            raise ValueError(
                "MATH-500 is an evaluation-only test set and must not be trained on. Use e.g. "
                "--dataset gsm8k --eval-dataset math500."
            )
        if args.dataset == "gsm8k":
            train = load_gsm8k("train", limit=n_train, shuffle_seed=args.seed_list[0])
        else:
            if not args.train_jsonl:
                raise ValueError("--dataset jsonl needs --train-jsonl")
            train = load_jsonl_tasks(args.train_jsonl, "train", limit=n_train, shuffle_seed=args.seed_list[0])
        eval_kind = args.dataset if args.eval_dataset == "same" else args.eval_dataset
        if eval_kind == "gsm8k":
            evals = load_gsm8k("test", limit=args.eval_size, shuffle_seed=args.eval_seed)
        elif eval_kind == "math500":
            evals = load_math500("test", limit=args.eval_size, shuffle_seed=args.eval_seed)
        else:
            if not args.eval_jsonl:
                raise ValueError("a JSONL evaluation set needs --eval-jsonl")
            evals = load_jsonl_tasks(args.eval_jsonl, "test", limit=args.eval_size, shuffle_seed=args.eval_seed)
        info = {"train_source": args.dataset, "eval_source": eval_kind}
    if not train:
        raise ValueError("no training tasks")
    assert_train_split(train)
    assert_disjoint_tasks(train, evals)
    if any(t.is_train for t in evals):
        raise ValueError("evaluation tasks must not come from a train split")
    info.update({
        "n_train_tasks": len(train),
        "n_eval_tasks": len(evals),
        "train_split": "train",
        "eval_split": evals[0].split if evals else None,
        "disjoint_checked": True,
        "train_tasks_cycled": bool(len(train) < args.num_steps * args.groups_per_step),
    })
    return train, evals, info


# ======================================================================================
# One training arm
# ======================================================================================

def _quantiles(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    arr = np.asarray(values, dtype=np.float64)
    q = np.quantile(arr, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {"n": int(arr.size), "min": float(arr.min()), "p10": float(q[0]), "p25": float(q[1]),
            "median": float(q[2]), "p75": float(q[3]), "p90": float(q[4]), "max": float(arr.max()),
            "mean": float(arr.mean())}


def _mean(values: Sequence[float]) -> Optional[float]:
    return float(np.mean(values)) if len(values) else None


def _sample_seed(seed: int, step: int, group_idx: int) -> int:
    """Sampling seed shared by all arms for (seed, step, group): common random numbers."""
    return (int(seed) * 1_000_003 + int(step) * 1_009 + int(group_idx)) % (2 ** 31 - 1)


def _peak_reset(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_gib(device: torch.device) -> Optional[float]:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 3)
    return None


def _eval_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    thinking = {"default": None, "on": True, "off": False}[args.enable_thinking]
    return {
        "kind": args.model_kind,
        "enable_thinking": thinking,
        "eos_token_ids": args.eos_token_id_list,
        "stop_impl": args.stop_impl,
        "fast_decode": bool(getattr(args, "fast_decode", False)),
    }


def run_evaluation(bundle: PolicyBundle, tasks: Sequence[Task], args: argparse.Namespace) -> tuple[EvalResult, float]:
    """Greedy held-out evaluation of the current policy; returns `(result, seconds)`."""
    t0 = _sync_time(bundle.device)
    with bundle.autocast():
        result = evaluate(
            bundle.model, bundle.tokenizer, list(tasks), max_new_tokens=args.eval_max_new_tokens,
            batch_size=args.eval_batch_size, **_eval_kwargs(args),
        )
    bundle.set_mode()
    return result, _sync_time(bundle.device) - t0


def run_arm(
    bundle: PolicyBundle,
    arm: str,
    seed: int,
    train_tasks: Sequence[Task],
    eval_tasks: Sequence[Task],
    args: argparse.Namespace,
    out_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Train one arm from the common initial weights for `seed`, then evaluate it held-out.

    Per batch: (1) sample `groups_per_step` groups with the current policy; (2) with that same
    (pre-update) policy compute old log-probs, reference log-probs, S and U for every rollout with
    a non-zero advantage (rollouts of degenerate groups are skipped entirely); (3) run
    `ppo_epochs` optimizer steps on the batch. The per-rollout loss is divided by the number of
    rollouts SAMPLED in the batch (degenerate ones included), gradients are clipped to
    `max_grad_norm`. A batch without any signal rollout takes no optimizer step.
    """
    device = bundle.device
    bundle.reset(seed)
    bundle.set_mode()
    n_trainable = assert_trainable_float32(bundle.model)
    named = trainable_named_parameters(bundle.model)
    params = [p for _, p in named]
    monitor = WeightChangeMonitor(named, seed=0, forward_dtype=bundle.forward_param_dtype())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    order = list(range(len(train_tasks)))
    random.Random(f"task-order:{seed}").shuffle(order)
    kwargs = _eval_kwargs(args)
    sample_kwargs = dict(
        max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
        batch_size=args.rollout_batch_size, synthetic_parity_shaping=args.synthetic_parity_shaping, **kwargs,
    )
    rollouts_path = None
    if args.save_rollouts and out_dir is not None:
        rollouts_path = out_dir / f"rollouts_seed{seed}_{arm}.jsonl"

    steps: list[dict[str, Any]] = []
    resp_lens: list[float] = []
    seq_lens: list[float] = []
    n_truncated = n_rollouts = n_groups = n_degenerate = n_correct = n_no_answer = 0
    finish_counts: dict[str, int] = {}
    sel_acc: dict[str, list[float]] = {}
    first_step_stats: Optional[dict[str, Any]] = None
    isolation: dict[str, Any] = {"checked": False}
    n_optimizer_steps = 0
    sample_responses: list[str] = []
    peak_rollout = peak_learner = None

    for step in range(args.num_steps):
        # ---- 1. rollouts from the current policy (rollout time) -------------------------
        _peak_reset(device)
        t0 = _sync_time(device)
        groups: list[RolloutGroup] = []
        for j in range(args.groups_per_step):
            task = train_tasks[order[(step * args.groups_per_step + j) % len(order)]]
            with bundle.autocast():
                groups.append(sample_group(
                    bundle.model, bundle.tokenizer, task, args.group_size,
                    group_id=step * args.groups_per_step + j, seed=_sample_seed(seed, step, j), **sample_kwargs,
                ))
        bundle.set_mode()
        t1 = _sync_time(device)
        pk = _peak_gib(device)
        if pk is not None:
            peak_rollout = pk if peak_rollout is None else max(peak_rollout, pk)

        flat = [r for g in groups for r in g.rollouts]
        for r in flat:
            resp_lens.append(float(r.response_len))
            seq_lens.append(float(r.seq_len))
            n_truncated += int(r.truncated)
            n_correct += int(r.correct)
            n_no_answer += int(r.prediction is None)
            finish_counts[r.finish_reason] = finish_counts.get(r.finish_reason, 0) + 1
        n_rollouts += len(flat)
        n_groups += len(groups)
        step_degenerate = sum(1 for g in groups if g.degenerate)
        n_degenerate += step_degenerate
        if step == 0 and args.log_sample_responses > 0:
            sample_responses = [r.response_text[:2000] for r in flat[: args.log_sample_responses]]
        if rollouts_path is not None:
            meta = {"model": args.model, "arm": arm, "seed": seed, "model_kind": args.model_kind} if step == 0 else None
            write_rollouts_jsonl(rollouts_path, groups, meta=meta, append=step > 0)

        # ---- 2. scoring + selection with the PRE-UPDATE policy, once per batch ------------
        # Whenever KL regularization is enabled and the batch will perform at least one update
        # (or the policy has already diverged from the reference), prepare all rollouts so
        # zero-advantage / degenerate-group rollouts contribute their exact KL gradient once
        # pi != pi_ref (including later PPO epochs on the very first batch).
        _peak_reset(device)
        nonzero_adv = [r for g in groups if not g.degenerate for r in g.rollouts if r.advantage != 0.0]
        if args.kl_coef > 0.0 and (n_optimizer_steps > 0 or len(nonzero_adv) > 0):
            signal = list(flat)
        else:
            signal = nonzero_adv
        prepared: list[PreparedRollout] = []
        for idx, r in enumerate(signal):
            item = prepare_rollout(bundle, r, arm, args, sel_seed=int(seed) * 7919 + step * 1000 + idx)
            if item is not None:
                prepared.append(item)
        score_sec = sum(p.score_sec for p in prepared)
        select_sec = sum(p.select_sec for p in prepared)
        for item in prepared:
            for key, value in item.selection.items():
                sel_acc.setdefault(key, []).append(float(value))
        t2 = _sync_time(device)

        # ---- 3. optimizer step(s) on the batch (learner time) -----------------------------
        epoch_stats: list[dict[str, Any]] = []
        grad_norm_first = None
        if prepared:
            scale = 1.0 / float(len(flat))
            for epoch in range(args.ppo_epochs):
                optimizer.zero_grad(set_to_none=True)
                per_rollout = []
                for item in prepared:
                    if item.advantage == 0.0 and n_optimizer_steps == 0:
                        # Before the first optimizer step pi == pi_ref, so both PG and KL gradients are 0.
                        continue
                    check = (not isolation["checked"]) and item.active_mask is not None
                    st = rollout_loss_backward(bundle, item, args, scale, check_isolation=check)
                    if check:
                        isolation = {"checked": True, "max_inactive_grad": st["max_inactive_grad"],
                                     "layers_checked": st["isolation_layers_checked"], "atol": args.isolation_atol}
                    per_rollout.append(st)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, max_norm=args.max_grad_norm).item())
                if not math.isfinite(grad_norm):
                    raise RuntimeError(f"[{arm}] non-finite gradient norm at step {step}, epoch {epoch}")
                if epoch == 0:
                    grad_norm_first = grad_norm
                monitor.observe_grads()
                is_first = n_optimizer_steps == 0
                if is_first:
                    monitor.before_step()
                optimizer.step()
                n_optimizer_steps += 1
                if is_first:
                    first_step_stats = monitor.after_step()
                    ok, detail = check_weights_moved(first_step_stats, args.min_weight_change_frac)
                    first_step_stats["ok"] = ok
                    first_step_stats["detail"] = detail
                    if not ok:
                        raise WeightsDidNotMoveError(
                            f"[{arm}, seed {seed}] the first optimizer step did not move the weights: {detail}. "
                            "Check the learning rate, the dtype of the trainable parameters and the forward "
                            "precision (full mode: use --amp off; or use --train-mode lora)."
                        )
                epoch_stats.append({
                    "loss": float(sum(s["loss"] for s in per_rollout)),
                    "kl": float(np.mean([s["kl"] for s in per_rollout])),
                    "max_abs_log_ratio": float(max(s["max_abs_log_ratio"] for s in per_rollout)),
                    "clip_frac": float(np.mean([s["clip_frac"] for s in per_rollout])),
                    "grad_norm": grad_norm,
                })
            optimizer.zero_grad(set_to_none=True)
        t3 = _sync_time(device)
        pk = _peak_gib(device)
        if pk is not None:
            peak_learner = pk if peak_learner is None else max(peak_learner, pk)

        rewards = [float(r.reward) for r in flat]
        steps.append({
            "step": step,
            "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
            "pass_at_1": float(np.mean([float(r.correct) for r in flat])) if flat else 0.0,
            "n_groups": len(groups),
            "n_degenerate_groups": step_degenerate,
            "n_signal_rollouts": len(prepared),
            "updated": bool(prepared),
            "loss": epoch_stats[0]["loss"] if epoch_stats else 0.0,
            "grad_norm": grad_norm_first if grad_norm_first is not None else 0.0,
            "kl": epoch_stats[-1]["kl"] if epoch_stats else 0.0,
            "max_abs_log_ratio_first_epoch": epoch_stats[0]["max_abs_log_ratio"] if epoch_stats else None,
            "max_abs_log_ratio_last_epoch": epoch_stats[-1]["max_abs_log_ratio"] if epoch_stats else None,
            "clip_frac_last_epoch": epoch_stats[-1]["clip_frac"] if epoch_stats else None,
            "active_ratio": _mean([p.selection["active_ratio"] for p in prepared]) or 0.0,
            "mean_response_len": float(np.mean([r.response_len for r in flat])) if flat else 0.0,
            "frac_truncated": float(np.mean([float(r.truncated) for r in flat])) if flat else 0.0,
            "rollout_sec": round(t1 - t0, 4),
            "score_sec": round(score_sec, 4),
            "select_sec": round(select_sec, 4),
            "learn_sec": round(t3 - t2, 4),
            "step_sec": round(t3 - t0, 4),
        })
        if args.log_every and ((step + 1) % int(args.log_every) == 0 or step + 1 == args.num_steps):
            st = steps[-1]
            print(
                f"[GRPO pilot | seed {seed} | {arm:10s}] batch {step + 1}/{args.num_steps} "
                f"reward {st['mean_reward']:.3f} pass {st['pass_at_1']:.3f} signal rollouts {st['n_signal_rollouts']} "
                f"degenerate groups so far {n_degenerate}/{n_groups} resp len {st['mean_response_len']:.0f} "
                f"rollout {st['rollout_sec']:.1f}s score {st['score_sec']:.1f}s select {st['select_sec']:.1f}s "
                f"learn {st['learn_sec']:.1f}s",
                flush=True,
            )
        del prepared, groups, flat, signal

    del optimizer
    final_stats = monitor.summary() if n_optimizer_steps > 0 else None
    if final_stats is not None:
        ok, detail = check_weights_moved(final_stats, args.min_weight_change_frac)
        final_stats["ok"] = ok
        final_stats["detail"] = detail
    init_signature = monitor.initial_signature()
    init_signature_json = serialize_initial_signature(monitor.names, init_signature)
    del monitor

    post_eval, eval_sec = run_evaluation(bundle, eval_tasks, args)

    last = steps[-min(10, len(steps)):]
    rollout_sec = float(sum(s["rollout_sec"] for s in steps))
    score_sec_total = float(sum(s["score_sec"] for s in steps))
    select_sec_total = float(sum(s["select_sec"] for s in steps))
    learn_sec_total = float(sum(s["learn_sec"] for s in steps))
    train_sec = float(sum(s["step_sec"] for s in steps))
    max_ratio_dev = [s["max_abs_log_ratio_first_epoch"] for s in steps if s["max_abs_log_ratio_first_epoch"] is not None]
    n_signal_groups = n_groups - n_degenerate
    result = {
        "mode": arm,
        "seed": int(seed),
        "train_mode": bundle.train_mode,
        "initial_signature": init_signature_json,
        "num_trainable_elements": int(n_trainable),
        "num_optimizer_steps": int(n_optimizer_steps),
        "post_eval": post_eval.to_dict(),
        "post_correct": [bool(x) for x in post_eval.correct],
        "post_eval_accuracy": float(post_eval.accuracy),
        # Training-reward summaries (NOT the gate metric; kept for continuity with the old script).
        "mean_reward_final": float(np.mean([s["mean_reward"] for s in last])),
        "pass_at_1_final": float(np.mean([s["pass_at_1"] for s in last])),
        "train_reward_note": "mean_reward_final / pass_at_1_final are sampled TRAINING rewards of the last "
                             "<=10 batches; the gate uses held-out greedy accuracy (post_eval).",
        "mean_active_ratio": _mean(sel_acc.get("active_ratio", [])),
        "selection": {k: _mean(v) for k, v in sel_acc.items()},
        "rollouts": {
            "n_groups": n_groups,
            "n_degenerate_groups": n_degenerate,
            "n_signal_groups": n_signal_groups,
            "frac_signal_groups": (n_signal_groups / n_groups) if n_groups else 0.0,
            "n_rollouts": n_rollouts,
            "pass_rate": (n_correct / n_rollouts) if n_rollouts else 0.0,
            "frac_no_answer": (n_no_answer / n_rollouts) if n_rollouts else 0.0,
            "frac_truncated": (n_truncated / n_rollouts) if n_rollouts else 0.0,
            "finish_reasons": finish_counts,
            "response_len": _quantiles(resp_lens),
            "seq_len": _quantiles(seq_lens),
            "sample_responses": sample_responses,
        },
        "response_lens": [int(x) for x in resp_lens],
        "weight_change_first_step": first_step_stats,
        "weight_change_final": final_stats,
        "isolation_check": isolation,
        "ppo": {
            "epochs": int(args.ppo_epochs),
            "max_abs_log_ratio_first_epoch": max(max_ratio_dev) if max_ratio_dev else None,
            "note": "first-epoch ratio is 1 by construction (old log-probs come from the same weights); "
                    "a non-zero value here measures scoring-pass / training-pass inconsistency.",
        },
        "timing": {
            "rollout_sec": round(rollout_sec, 3),
            "score_sec": round(score_sec_total, 3),
            "select_sec": round(select_sec_total, 3),
            "learn_sec": round(learn_sec_total, 3),
            "learner_total_sec": round(train_sec - rollout_sec, 3),
            "train_sec": round(train_sec, 3),
            "eval_sec": round(eval_sec, 3),
            "learner_fraction": ((train_sec - rollout_sec) / train_sec) if train_sec > 0 else None,
            "note": (
                "learner_total = scoring + selection + forward/backward/optimizer "
                "(CDWBPackedContext enabled for cdwb/random_u arms)."
                if bool(getattr(args, "packed_kernels", False))
                else "learner_total = scoring + selection + forward/backward/optimizer. This harness realises no "
                     "CDWB speedup (dense forward and backward still run)."
            ),
        },
        "total_sec": round(train_sec, 2),
        "peak_memory_gib": {"rollout_phase": peak_rollout, "learner_phase": peak_learner},
        "steps": steps,
        "_init_signature": init_signature,
    }
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


# ======================================================================================
# Statistics and verdict
# ======================================================================================

def pooled_paired_ci(
    cand_by_seed: Sequence[Sequence[bool]],
    base_by_seed: Sequence[Sequence[bool]],
    item_ids: Sequence[str],
    confidence: float = 0.95,
    n_boot: int = 10_000,
) -> tuple[ConfidenceInterval, dict[str, Any]]:
    """Paired accuracy difference (candidate - baseline) pooled over seeds, conservatively.

    Each seed gives one paired comparison on the same `len(item_ids)` items. The pooled estimate is
    the mean difference over all (seed, item) pairs. The interval is the hull of
      (a) the item-cluster bootstrap / analytic interval of the pooled data, and
      (b) the pooled estimate -/+ the LARGEST per-seed half-widths of `diff_conservative`.
    So more seeds never shrink the interval below what a single seed supports (the items are the
    same in every seed), and identical outcomes never collapse it to zero width. With one seed this
    is exactly `paired_binary_comparison(...).diff_conservative`. Seeds are treated as fixed: the
    interval covers evaluation-item sampling noise, not training-run variance.
    """
    n_items = len(item_ids)
    n_seeds = len(cand_by_seed)
    nan_ci = ConfidenceInterval(float("nan"), float("nan"), float("nan"), confidence, "pooled-paired", 0, 0)
    if n_seeds == 0 or n_seeds != len(base_by_seed) or n_items == 0:
        return nan_ci, {"n_items": n_items, "n_seeds": n_seeds}
    for c, b in zip(cand_by_seed, base_by_seed):
        if len(c) != n_items or len(b) != n_items:
            raise ValueError("per-seed correctness lists must be aligned with item_ids")
    per_seed = [
        paired_binary_comparison(list(c), list(b), confidence=confidence, n_boot=n_boot, seed=0)
        for c, b in zip(cand_by_seed, base_by_seed)
    ]
    cand = [bool(x) for c in cand_by_seed for x in c]
    base = [bool(x) for b in base_by_seed for x in b]
    groups = [i for _ in range(n_seeds) for i in item_ids] if n_seeds > 1 else None
    pooled = paired_binary_comparison(cand, base, groups=groups, confidence=confidence, n_boot=n_boot, seed=0)
    est = float(pooled.diff_conservative.estimate)
    lo_w = max(float(r.diff_conservative.estimate - r.diff_conservative.lo) for r in per_seed)
    hi_w = max(float(r.diff_conservative.hi - r.diff_conservative.estimate) for r in per_seed)
    lo = min(float(pooled.diff_conservative.lo), est - lo_w)
    hi = max(float(pooled.diff_conservative.hi), est + hi_w)
    if not all(math.isfinite(x) for x in (est, lo, hi)):
        lo = hi = float("nan")
    ci = ConfidenceInterval(est, lo, hi, confidence, "pooled paired (hull of item-cluster bootstrap, "
                            "Bonett-Price and widest per-seed interval)", n_items * n_seeds, n_items)
    disc_upper = max(float(r.discordant_rate_upper) for r in per_seed)
    info = {
        "n_items": n_items,
        "n_seeds": n_seeds,
        "estimate": est,
        "ci": [lo, hi],
        "confidence": confidence,
        "acc_candidate": float(np.mean(cand)),
        "acc_baseline": float(np.mean(base)),
        "per_seed_diff": [float(r.diff_conservative.estimate) for r in per_seed],
        "per_seed_ci": [[float(r.diff_conservative.lo), float(r.diff_conservative.hi)] for r in per_seed],
        "per_seed_mcnemar_p": [float(r.mcnemar_p) for r in per_seed],
        "n_candidate_only": int(pooled.n_candidate_only),
        "n_baseline_only": int(pooled.n_baseline_only),
        "discordant_rate": float(pooled.discordant_rate),
        "discordant_rate_upper": disc_upper,
    }
    return ci, info


def _degenerate_power_hint(mdd: float) -> str:
    if math.isfinite(mdd):
        return ""
    return (" (The observed disagreement rate between the two arms is so low that the power formula is "
            "degenerate; read the confidence interval instead.)")


def regime_summary(response_lens: Sequence[float], frac_truncated: Optional[float], args: argparse.Namespace) -> dict[str, Any]:
    """Regime check: are the TRAINING rollouts long enough to say anything about 8K-32K tokens?"""
    median = float(np.median(response_lens)) if len(response_lens) else None
    long_enough = bool(median is not None and median >= args.min_median_response_len)
    return {
        "median_response_len": median,
        "min_median_response_len": int(args.min_median_response_len),
        "long_rollout_regime": long_enough,
        "waived": bool((not long_enough) and args.allow_short_regime),
        "response_len": _quantiles(list(response_lens)),
        "frac_truncated_train": frac_truncated,
        "max_new_tokens": int(args.max_new_tokens),
    }


def build_verdict(
    *,
    item_ids: Sequence[str],
    pre_correct: Sequence[bool],
    post_correct: dict[str, dict[int, Sequence[bool]]],
    arm_runs: dict[str, dict[int, dict[str, Any]]],
    regime: dict[str, Any],
    args: argparse.Namespace,
    trainable_float32: Optional[bool] = True,
    identical_start: Optional[bool] = None,
) -> tuple[GateVerdict, dict[str, Any]]:
    """Assemble the Gate C verdict. Pure function of per-item correctness and run summaries.

    Args:
        item_ids: held-out task ids (length n), the pairing key.
        pre_correct: `[n]` correctness of the common initial policy.
        post_correct: `arm -> seed -> [n]` correctness after training.
        arm_runs: `arm -> seed -> run summary` (needs `weight_change_first_step`,
            `weight_change_final`, `rollouts.frac_signal_groups`, `rollouts.n_groups`,
            `rollouts.n_degenerate_groups`, `mean_active_ratio`, `isolation_check`).
        regime: output of `regime_summary`.
        trainable_float32 / identical_start: preconditions measured by the caller (None = not checked).

    Returns:
        `(verdict, extras)`; `extras` holds the pooled comparisons, power statements and scope.
    """
    v = GateVerdict("Gate C: GRPO pilot (dense 80/20 vs CDWB vs random-U)")
    extras: dict[str, Any] = {"comparisons": {}, "power": {}}
    arms = [a for a in ALL_ARMS if a in post_correct and post_correct[a]]
    n_items = len(item_ids)
    conf = float(args.confidence)

    # ---- preconditions -------------------------------------------------------------------
    v.add_precondition("all trainable parameters are float32", trainable_float32)
    v.add_precondition(
        "all arms started from identical weights", identical_start,
        "watched initial parameter values compared across arms (per seed)",
    )

    moved_ok: Optional[bool] = True if arms else None
    moved_fracs: list[float] = []
    moved_bad: list[str] = []
    n_runs = 0
    for arm in arms:
        for seed, run in arm_runs.get(arm, {}).items():
            n_runs += 1
            for label, key in (("first step", "weight_change_first_step"), ("end of run", "weight_change_final")):
                stats = run.get(key)
                ok, detail = check_weights_moved(stats, args.min_weight_change_frac)
                if stats:
                    frac = stats.get("frac_changed_given_grad_forward", stats.get("frac_changed_given_grad"))
                    if frac is not None:
                        moved_fracs.append(float(frac))
                if not ok:
                    moved_ok = False
                    moved_bad.append(f"{arm}/seed{seed} {label}: {detail}")
    moved_detail = (
        f"{n_runs} run(s); smallest fraction of elements with gradient that changed at forward precision: "
        f"{min(moved_fracs):.3f}" if moved_fracs else f"{n_runs} run(s); no optimizer step measured"
    ) + f" (threshold {args.min_weight_change_frac}; checked after the first step and at the end of each run)"
    if moved_bad:
        moved_detail += " | FAILED: " + " | ".join(moved_bad)
    v.add_precondition("optimizer actually moved the weights", moved_ok, moved_detail)

    signal_ok: Optional[bool] = True if arms else None
    signal_bad: list[str] = []
    signal_fracs: list[float] = []
    total_groups = total_degenerate = 0
    for arm in arms:
        for seed, run in arm_runs.get(arm, {}).items():
            ro = run.get("rollouts", {})
            frac = float(ro.get("frac_signal_groups", 0.0))
            signal_fracs.append(frac)
            total_groups += int(ro.get("n_groups", 0))
            total_degenerate += int(ro.get("n_degenerate_groups", 0))
            if frac < args.min_signal_group_frac or int(ro.get("n_signal_groups", 0)) < 1:
                signal_ok = False
                signal_bad.append(
                    f"{arm}/seed{seed}: {ro.get('n_degenerate_groups')} of {ro.get('n_groups')} groups degenerate "
                    f"(usable fraction {frac:.2f})"
                )
    signal_detail = (
        f"{total_degenerate} of {total_groups} training groups had no reward variance and were skipped "
        f"({len(signal_fracs)} run(s)); smallest usable fraction "
        + (f"{min(signal_fracs):.2f}" if signal_fracs else "n/a")
    )
    if signal_bad:
        signal_detail += " | FAILED: " + " | ".join(signal_bad)
    v.add_precondition(
        f"training rollouts had reward variance in >= {args.min_signal_group_frac:.0%} of groups",
        signal_ok, signal_detail,
    )

    detach_arms = [a for a in arms if a != DENSE_ARM]
    if detach_arms:
        iso_ok: Optional[bool] = True
        iso_bad: list[str] = []
        iso_max = 0.0
        n_iso = 0
        for arm in detach_arms:
            for seed, run in arm_runs.get(arm, {}).items():
                iso = run.get("isolation_check", {})
                n_iso += 1
                if not iso.get("checked"):
                    iso_ok = False
                    iso_bad.append(f"{arm}/seed{seed}: not checked (no rollout was trained)")
                else:
                    iso_max = max(iso_max, float(iso.get("max_inactive_grad") or 0.0))
        iso_detail = f"{n_iso} run(s), first trained rollout of each; largest inactive |dL/dh| = {iso_max:g}"
        if iso_bad:
            iso_detail += " | FAILED: " + " | ".join(iso_bad)
        v.add_precondition("CDWB detach isolation verified (inactive hidden-state gradients are zero)",
                           iso_ok, iso_detail)

    if "cdwb" in arms and "random_u" in arms:
        r_c = [run.get("mean_active_ratio") for run in arm_runs.get("cdwb", {}).values()]
        r_r = [run.get("mean_active_ratio") for run in arm_runs.get("random_u", {}).values()]
        if any(x is None for x in r_c + r_r) or not r_c or not r_r:
            v.add_precondition("random_u active ratio matched to cdwb", None, "no active-ratio measurements")
        else:
            gap = abs(float(np.mean(r_c)) - float(np.mean(r_r)))
            v.add_precondition(
                "random_u active ratio matched to cdwb", bool(gap <= args.active_ratio_tol),
                f"mean |U|/T cdwb {np.mean(r_c):.3f} vs random_u {np.mean(r_r):.3f} (tolerance {args.active_ratio_tol})",
            )

    if "cdwb" in arms and "tokendrop_global" in arms:
        r_c = [run.get("mean_active_ratio") for run in arm_runs.get("cdwb", {}).values()]
        r_td = [run.get("mean_active_ratio") for run in arm_runs.get("tokendrop_global", {}).values()]
        if any(x is None for x in r_c + r_td) or not r_c or not r_td:
            v.add_precondition("tokendrop_global active ratio matched to cdwb", None, "no active-ratio measurements")
        else:
            gap = abs(float(np.mean(r_c)) - float(np.mean(r_td)))
            v.add_precondition(
                "tokendrop_global active ratio matched to cdwb", bool(gap <= args.active_ratio_tol),
                f"mean |U|/T cdwb {np.mean(r_c):.3f} vs tokendrop_global {np.mean(r_td):.3f} "
                f"(tolerance {args.active_ratio_tol})",
            )

    # dense baseline must have learned (otherwise comparing arms is vacuous)
    if DENSE_ARM in arms and n_items > 0:
        seeds = sorted(post_correct[DENSE_ARM])
        ci, info = pooled_paired_ci(
            [post_correct[DENSE_ARM][s] for s in seeds], [list(pre_correct)] * len(seeds), item_ids, conf, args.n_boot
        )
        extras["comparisons"]["grpo_80_20_vs_pretraining"] = info
        learned = superiority_decision(ci, args.min_baseline_gain) == PASS
        v.add_precondition(
            "dense baseline improved over its pre-training held-out accuracy (CI above the required gain)",
            bool(learned),
            f"gain {info['estimate']:+.4f}, {conf:.0%} CI [{ci.lo:+.4f}, {ci.hi:+.4f}], required > {args.min_baseline_gain:+.4f}; "
            f"accuracy {info['acc_baseline']:.4f} -> {info['acc_candidate']:.4f} on {n_items} items",
        )
    else:
        v.add_precondition(
            "dense baseline improved over its pre-training held-out accuracy (CI above the required gain)",
            None, "the dense arm was not run or there are no evaluation items",
        )

    long_enough = bool(regime.get("long_rollout_regime"))
    waived = bool(regime.get("waived"))
    med = regime.get("median_response_len")
    med_txt = "n/a" if med is None else f"{med:.0f}"
    if long_enough:
        v.add_precondition(
            "rollouts are in the long-rollout regime", True,
            f"median training response {med_txt} tokens >= {regime.get('min_median_response_len')}",
        )
        extras["scope"] = "long-rollout regime (by the configured median-length threshold)"
    elif waived:
        v.add_precondition(
            "rollouts are in the long-rollout regime (WAIVED by --allow-short-regime)", True,
            f"median training response {med_txt} tokens < {regime.get('min_median_response_len')}: the verdict is "
            "limited to SHORT rollouts and says nothing about the 8K-32K-token regime CDWB targets",
        )
        extras["scope"] = "SHORT ROLLOUTS ONLY (regime check waived); not informative about 8K-32K-token rollouts"
        v.add_note("Regime warning: " + extras["scope"] + ".")
    else:
        v.add_precondition(
            "rollouts are in the long-rollout regime", False,
            f"median training response {med_txt} tokens < {regime.get('min_median_response_len')}; pass "
            "--allow-short-regime to record a waiver for a short smoke experiment",
        )
        extras["scope"] = "not in the long-rollout regime and not waived"

    # ---- criteria -----------------------------------------------------------------------
    def _compare(cand_arm: str, base_arm: str) -> Optional[tuple[ConfidenceInterval, dict[str, Any]]]:
        if cand_arm not in arms or base_arm not in arms or n_items == 0:
            return None
        seeds = sorted(set(post_correct[cand_arm]) & set(post_correct[base_arm]))
        if not seeds:
            return None
        return pooled_paired_ci(
            [post_correct[cand_arm][s] for s in seeds], [post_correct[base_arm][s] for s in seeds],
            item_ids, conf, args.n_boot,
        )

    cmp_dense = _compare("cdwb", DENSE_ARM)
    if cmp_dense is not None:
        ci, info = cmp_dense
        extras["comparisons"]["cdwb_vs_grpo_80_20"] = info
        v.add_noninferiority(
            f"cdwb vs grpo_80_20 held-out accuracy: non-inferior within {100 * args.ni_margin:.2f} points",
            ci, args.ni_margin,
            f"difference {info['estimate']:+.4f}, paired {conf:.0%} CI [{ci.lo:+.4f}, {ci.hi:+.4f}], "
            f"{info['n_items']} items x {info['n_seeds']} seed(s)",
        )
        disc = info["discordant_rate_upper"]
        mdd = mdd_paired_binary(n_items, disc)
        need_spec = n_required_paired_binary(SPEC_NI_MARGIN, disc)
        need_used = n_required_paired_binary(args.ni_margin, disc) if args.ni_margin > 0 else float("nan")
        supported = (-ci.lo) if math.isfinite(ci.lo) else None
        extras["power"]["cdwb_vs_grpo_80_20"] = {
            "n_eval_items": n_items,
            "discordant_rate_upper": disc,
            "min_detectable_difference": mdd,
            "eval_items_needed_for_spec_bar": need_spec,
            "eval_items_needed_for_used_margin": need_used,
            "spec_ni_margin": SPEC_NI_MARGIN,
            "used_ni_margin": float(args.ni_margin),
            "smallest_supported_ni_margin": supported,
        }
        v.add_note("Resolution (cdwb vs grpo_80_20): " + binary_resolution_note(n_items, SPEC_NI_MARGIN, discordant_rate=disc)
                   + _degenerate_power_hint(mdd))
        if supported is not None:
            v.add_note(
                f"What the data do support: cdwb is at most {100 * max(supported, 0.0):.2f} points worse than "
                f"grpo_80_20 on held-out accuracy ({conf:.0%} one-sided reading of the lower CI bound)."
            )
        if abs(args.ni_margin - DEFAULT_NI_MARGIN) > 1e-12:
            v.add_note(
                f"The non-inferiority margin used ({100 * args.ni_margin:.2f} points) differs from the default "
                f"{100 * DEFAULT_NI_MARGIN:.2f}-point bar."
            )
    cmp_rand = _compare("cdwb", "random_u")
    if cmp_rand is not None:
        ci, info = cmp_rand
        extras["comparisons"]["cdwb_vs_random_u"] = info
        v.add_superiority(
            f"cdwb vs random_u held-out accuracy: better by more than {100 * args.superiority_gap:.2f} points",
            ci, args.superiority_gap,
            f"difference {info['estimate']:+.4f}, paired {conf:.0%} CI [{ci.lo:+.4f}, {ci.hi:+.4f}], "
            f"{info['n_items']} items x {info['n_seeds']} seed(s)",
        )
        disc = info["discordant_rate_upper"]
        extras["power"]["cdwb_vs_random_u"] = {
            "n_eval_items": n_items,
            "discordant_rate_upper": disc,
            "min_detectable_difference": mdd_paired_binary(n_items, disc),
            "eval_items_needed_for_gap": n_required_paired_binary(args.superiority_gap, disc)
            if args.superiority_gap > 0 else float("nan"),
        }
        v.add_note("Resolution (cdwb vs random_u): " + binary_resolution_note(
            n_items, max(args.superiority_gap, 1e-9), discordant_rate=disc)
            + _degenerate_power_hint(extras["power"]["cdwb_vs_random_u"]["min_detectable_difference"]))
    cmp_rand_dense = _compare("random_u", DENSE_ARM)
    if cmp_rand_dense is not None:
        ci, info = cmp_rand_dense
        extras["comparisons"]["random_u_vs_grpo_80_20"] = info  # informational, not a criterion
        if math.isfinite(ci.lo) and ci.lo > -max(args.ni_margin, SPEC_SUPERIORITY_GAP):
            v.add_note(
                f"Informational: random_u is itself within {100 * max(args.ni_margin, SPEC_SUPERIORITY_GAP):.2f} points "
                f"of grpo_80_20 (difference {info['estimate']:+.4f}, CI [{ci.lo:+.4f}, {ci.hi:+.4f}]). On this task and "
                "active ratio a random active set is not measurably worse than dense training, so the task does "
                "not discriminate active-set quality; a failed or inconclusive superiority criterion then reflects "
                "an insensitive benchmark as much as CDWB."
            )
    cmp_td = _compare("cdwb", "tokendrop_global")
    if cmp_td is not None:
        ci, info = cmp_td
        extras["comparisons"]["cdwb_vs_tokendrop_global"] = info  # informational baseline comparison
        disc_td = info["discordant_rate_upper"]
        extras["power"]["cdwb_vs_tokendrop_global"] = {
            "n_eval_items": n_items,
            "discordant_rate_upper": disc_td,
            "min_detectable_difference": mdd_paired_binary(n_items, disc_td),
        }
        v.add_note(
            f"Informational (cdwb vs tokendrop_global): difference {info['estimate']:+.4f}, "
            f"paired {conf:.0%} CI [{ci.lo:+.4f}, {ci.hi:+.4f}], "
            f"{info['n_items']} items x {info['n_seeds']} seed(s)."
        )
    cmp_td_dense = _compare("tokendrop_global", DENSE_ARM)
    if cmp_td_dense is not None:
        ci, info = cmp_td_dense
        extras["comparisons"]["tokendrop_global_vs_grpo_80_20"] = info  # informational
    missing = [a for a in ARMS if a not in arms]
    if missing:
        v.add_note(f"Arms not run: {', '.join(missing)}; the corresponding criteria are absent "
                   "(a verdict without criteria is INCONCLUSIVE).")

    n_seeds = max((len(post_correct[a]) for a in arms), default=0)
    v.add_note(
        f"Confidence intervals cover evaluation-item sampling noise for the {n_seeds} trained model(s) per arm; "
        "run-to-run training variance is NOT covered (seeds are treated as fixed)."
    )
    v.add_note("No multiple-comparison correction is applied across preconditions and criteria.")
    if bool(getattr(args, "train_mode_resolved", "") == "lora"):
        v.add_note("LoRA mode: the gate tests CDWB's truncated gradient through adapter parameters, not full fine-tuning.")
    return v, extras


# ======================================================================================
# Orchestration
# ======================================================================================

def _json_safe(obj: Any) -> Any:
    """Recursively convert to strict JSON (non-finite floats -> None, tensors / numpy -> python)."""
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


def _write_results(out_dir: Path, results: dict[str, Any]) -> Path:
    path = out_dir / RESULTS_FILENAME
    tmp = out_dir / (RESULTS_FILENAME + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_json_safe(results), f, indent=2, allow_nan=False)
    os.replace(tmp, path)
    return path


def _estimate_seq_len(args: argparse.Namespace, tokenizer: Any, task: Task) -> int:
    if task.is_synthetic:
        prompt_len = len(task.prompt_ids or ())
    else:
        thinking = {"default": None, "on": True, "off": False}[args.enable_thinking]
        prompt_len = len(build_prompt(task, tokenizer, args.model_kind, enable_thinking=thinking).encode(tokenizer))
    return int(prompt_len + args.max_new_tokens)


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run the whole gate; returns the results dict that is also written to the output directory."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.device is not None:
        device = torch.device(args.device)
    elif args.tiny_debug or not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda")

    train_tasks, eval_tasks, data_info = load_data(args)

    if args.tiny_debug:
        model: nn.Module = build_tiny_model(args.seed_list[0], device, args.tiny_vocab_size, args.tiny_arch)
        tokenizer = None
    else:
        model, tokenizer = load_real_model(args, device)

    seq_len_est = _estimate_seq_len(args, tokenizer, train_tasks[0])
    mem = estimate_memory(
        model, device=device, seq_len=seq_len_est, group_size=args.group_size,
        rollout_batch_size=args.rollout_batch_size, top_frac=args.top_frac, lora_rank=args.lora_rank,
        lora_targets=args.lora_target_list, amp=args.amp, grad_checkpointing=args.grad_checkpointing,
        headroom=args.memory_headroom,
    )
    train_mode = choose_train_mode(args.train_mode, mem, args.skip_memory_check)
    args.train_mode_resolved = train_mode
    if args.lr is None:
        args.lr = 3e-3 if args.tiny_debug else (1e-4 if train_mode == "lora" else 1e-5)
    total_txt = "unknown" if mem["device_total_gib"] is None else f"{mem['device_total_gib']:.1f}"
    print(
        f"[GRPO pilot] memory estimate (crude, unmeasured) at T~{seq_len_est}: full {mem['full']['peak_gib']:.2f} GiB, "
        f"lora {mem['lora']['peak_gib']:.2f} GiB, device {total_txt} GiB -> train mode '{train_mode}' "
        f"(requested '{args.train_mode}')"
    )
    if mem.get("lora_fits") is False and train_mode == "lora":
        print("[GRPO pilot] WARNING: even the LoRA estimate does not fit; consider --grad-checkpointing, "
              "a smaller --max-new-tokens or --rollout-batch-size.")

    bundle = setup_policy(model, tokenizer, device, train_mode, args)
    del model
    n_trainable = assert_trainable_float32(bundle.model)
    n_total, _ = _unique_param_count(bundle.model)
    probe = (
        torch.tensor([list(train_tasks[0].prompt_ids or ())], dtype=torch.long, device=device)
        if train_tasks[0].is_synthetic
        else torch.tensor([build_prompt(train_tasks[0], tokenizer, args.model_kind).encode(tokenizer)[:64]],
                          dtype=torch.long, device=device)
    )
    head_split_diff = verify_head_split(bundle, probe)

    config = {k: v for k, v in vars(args).items()}
    results: dict[str, Any] = {
        "complete": False,
        "config": config,
        "device": str(device),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "cuda": torch.version.cuda if device.type == "cuda" else None,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
        "train_mode": train_mode,
        "precision": {
            "trainable_dtype": "float32",
            "num_trainable_elements": int(n_trainable),
            "num_parameters_total": int(n_total),
            "base_dtype": str(next(bundle.model.parameters()).dtype) if train_mode == "full" else str(
                next(p for p in bundle.model.parameters() if not p.requires_grad).dtype),
            "autocast": None if bundle.amp_dtype is None else str(bundle.amp_dtype),
            "forward_param_dtype": str(bundle.forward_param_dtype() or torch.float32),
            "loss_dtype": "float32",
            "module_train_mode": bundle.module_train_mode,
            "lora": {"rank": args.lora_rank, "alpha": args.lora_alpha, "targets": args.lora_target_list,
                     "num_adapted_modules": len(bundle.lora_names),
                     "num_adapter_parameters": count_lora_parameters(bundle.model)} if train_mode == "lora" else None,
            "head_split_max_abs_diff": head_split_diff,
            "limitation": "lora mode tests CDWB's truncated gradient through adapter parameters, not full "
                          "fine-tuning" if train_mode == "lora" else None,
        },
        "memory_estimate": mem,
        "data": data_info,
        "packed_kernels": {
            "enabled": bool(args.packed_kernels),
            "kv_storage": str(args.packed_kv_storage),
            "u_checkpointing": bool(args.packed_u_checkpointing),
            "backend": str(args.packed_backend),
        },
        "fast_decode": bool(args.fast_decode),
        "ppo": {
            "epochs": int(args.ppo_epochs),
            "behaviour": "old log-probs are computed once per batch from the pre-update policy; with 1 epoch the "
                         "ratio is identically 1 and clipping is inert (REINFORCE with group-normalised advantages); "
                         "with K > 1 epochs the ratio and clipping are real from the second step on.",
        },
        "sampling": {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
                     "on_policy": bool(args.temperature == 1.0 and args.top_p == 1.0 and args.top_k == 0)},
        "warnings": [],
        "seeds": {},
        "runs": {},
    }
    if not results["sampling"]["on_policy"]:
        results["warnings"].append("sampling is not pure ancestral sampling: rollouts are off-policy for the loss")
    if data_info.get("train_tasks_cycled"):
        results["warnings"].append("fewer training tasks than batches: tasks are re-used")

    # ---- pre-training evaluation: once, shared by all arms and seeds ----------------------
    bundle.reset(args.seed_list[0])
    _raw_init_sig, init_sig_json = compute_initial_signature(bundle)
    if args.pre_eval_only:
        pre_eval, pre_sec = run_evaluation(bundle, eval_tasks, args)
        pre_eval_dict = pre_eval.to_dict()
        pre_eval_dict["eval_sec"] = round(pre_sec, 3)
        pre_eval_dict["response_len"] = _quantiles([float(x) for x in pre_eval.response_lens])
        pre_eval_dict["sample_responses"] = [
            t[:2000] for t in pre_eval.response_texts[: max(0, args.log_sample_responses)]
        ]
        pre_eval_payload: dict[str, Any] = {
            "eval_item_ids": list(pre_eval.task_ids),
            "pre_correct": [bool(x) for x in pre_eval.correct],
            "pre_eval": pre_eval_dict,
            "initial_signature": init_sig_json,
            "model": args.model,
            "eval_dataset": data_info["eval_source"],
            "eval_size": int(args.eval_size),
            "eval_seed": int(args.eval_seed),
            "eval_max_new_tokens": int(args.eval_max_new_tokens),
            "enable_thinking": args.enable_thinking,
            "model_kind": args.model_kind,
            "train_mode": train_mode,
            "seed": int(args.seed_list[0]),
            "fast_decode": bool(args.fast_decode),
        }
        pre_path = _write_json_atomic(out_dir / PRE_EVAL_FILENAME, pre_eval_payload)
        print(
            f"[GRPO pilot] pre-training held-out accuracy {pre_eval.accuracy:.4f} on {pre_eval.n} items "
            f"(truncated {pre_eval.frac_truncated:.2f}, no answer {pre_eval.frac_no_answer:.2f}, "
            f"eval_sec {pre_sec:.1f}s) -> {pre_path}"
        )
        return pre_eval_payload

    if args.pre_eval_json:
        loaded_pre = load_and_verify_pre_eval(
            Path(args.pre_eval_json),
            eval_tasks=eval_tasks,
            init_signature=init_sig_json,
            args=args,
            eval_source=data_info["eval_source"],
        )
        results["pre_eval"] = dict(loaded_pre["pre_eval"])
        results["pre_eval"]["reused_from"] = str(args.pre_eval_json)
        eval_item_ids = list(loaded_pre["eval_item_ids"])
        pre_correct = [bool(x) for x in loaded_pre["pre_correct"]]
        pre_eval_accuracy = float(results["pre_eval"]["accuracy"])
        pre_eval_n = int(results["pre_eval"]["n"])
        print(
            f"[GRPO pilot] reused pre-training held-out accuracy {pre_eval_accuracy:.4f} on {pre_eval_n} items "
            f"from {args.pre_eval_json} (initial_signature sha256={init_sig_json['sha256'][:12]}...)"
        )
    else:
        pre_eval, pre_sec = run_evaluation(bundle, eval_tasks, args)
        results["pre_eval"] = pre_eval.to_dict()
        results["pre_eval"]["eval_sec"] = round(pre_sec, 3)
        results["pre_eval"]["response_len"] = _quantiles([float(x) for x in pre_eval.response_lens])
        results["pre_eval"]["sample_responses"] = [
            t[:2000] for t in pre_eval.response_texts[: max(0, args.log_sample_responses)]
        ]
        eval_item_ids = list(pre_eval.task_ids)
        pre_correct = [bool(x) for x in pre_eval.correct]
        pre_eval_accuracy = float(pre_eval.accuracy)
        print(
            f"[GRPO pilot] pre-training held-out accuracy {pre_eval.accuracy:.4f} on {pre_eval.n} items "
            f"(truncated {pre_eval.frac_truncated:.2f}, no answer {pre_eval.frac_no_answer:.2f})"
        )
    results["eval_item_ids"] = list(eval_item_ids)
    results["pre_correct"] = list(pre_correct)
    results["initial_signature"] = init_sig_json
    results["initial_signatures_by_seed"] = {}
    _write_results(out_dir, results)

    # ---- arms ----------------------------------------------------------------------------
    arm_runs: dict[str, dict[int, dict[str, Any]]] = {a: {} for a in args.arm_list}
    post_correct: dict[str, dict[int, list[bool]]] = {a: {} for a in args.arm_list}
    identical_start: Optional[bool] = True
    all_resp_lens: list[float] = []
    n_trunc = n_roll = 0
    for seed in args.seed_list:
        signatures: list[list[torch.Tensor]] = []
        results["seeds"][str(seed)] = {"runs": {}}
        for arm in args.arm_list:
            try:
                res = run_arm(bundle, arm, seed, train_tasks, eval_tasks, args, out_dir=out_dir)
            except Exception as exc:
                results["error"] = {"arm": arm, "seed": int(seed), "type": type(exc).__name__, "message": str(exc)}
                _write_results(out_dir, results)
                raise
            signatures.append(res.pop("_init_signature"))
            if not signatures_equal(signatures[0], signatures[-1]):
                identical_start = False
                raise RuntimeError(f"arm {arm!r} (seed {seed}) did not start from the same weights as the first arm")
            if seed == args.seed_list[0] and not serialized_signatures_equal(init_sig_json, res["initial_signature"]):
                identical_start = False
                raise RuntimeError(f"arm {arm!r} (seed {seed}) initial_signature diverged from pre-eval snapshot")
            results["seeds"][str(seed)]["initial_signature"] = res["initial_signature"]
            results["initial_signatures_by_seed"][str(seed)] = res["initial_signature"]
            resp = res["response_lens"]
            all_resp_lens.extend(float(x) for x in resp)
            n_roll += int(res["rollouts"]["n_rollouts"])
            n_trunc += int(round(res["rollouts"]["frac_truncated"] * res["rollouts"]["n_rollouts"]))
            arm_runs[arm][seed] = res
            post_correct[arm][seed] = [bool(x) for x in res["post_eval"]["correct"]]
            results["seeds"][str(seed)]["runs"][arm] = res
            if seed == args.seed_list[0]:
                results["runs"][arm] = res
            ro = res["rollouts"]
            fs = res["weight_change_first_step"]
            print(
                f"[GRPO pilot | seed {seed} | {arm:10s}] held-out acc {res['post_eval_accuracy']:.4f} "
                f"(pre {pre_eval_accuracy:.4f}) | train reward(last<=10) {res['mean_reward_final']:.3f} | "
                f"|U|/T {res['mean_active_ratio'] if res['mean_active_ratio'] is not None else float('nan'):.3f} | "
                f"degenerate groups {ro['n_degenerate_groups']}/{ro['n_groups']} | "
                f"median resp {ro['response_len'].get('median', float('nan')):.0f} tok, truncated {ro['frac_truncated']:.2f} | "
                f"first step moved {'n/a' if not fs or fs.get('frac_changed_given_grad_forward') is None else format(fs['frac_changed_given_grad_forward'], '.3f')} | "
                f"rollout {res['timing']['rollout_sec']:.1f}s learner {res['timing']['learner_total_sec']:.1f}s"
            )
            _write_results(out_dir, results)
        del signatures

    # ---- regime, verdict ------------------------------------------------------------------
    regime = regime_summary(all_resp_lens, (n_trunc / n_roll) if n_roll else None, args)
    regime["eval_response_len_pre"] = results["pre_eval"]["response_len"]
    regime["selection_by_arm"] = {
        arm: {k: _mean([run["selection"][k] for run in runs.values() if run["selection"].get(k) is not None])
              for k in ("active_ratio", "decision_frac", "frac_u_decision", "frac_u_window", "frac_u_anchor", "frac_u_random")}
        for arm, runs in arm_runs.items() if runs
    }
    results["regime"] = regime
    if not args.tiny_debug and regime["frac_truncated_train"] is not None and regime["frac_truncated_train"] > 0.5:
        results["warnings"].append(
            f"{regime['frac_truncated_train']:.0%} of training rollouts hit --max-new-tokens without EOS / stop: "
            "the prompt format may not be working or the budget is too small; rewards are then mostly 0"
        )
    verdict, extras = build_verdict(
        item_ids=eval_item_ids, pre_correct=pre_correct, post_correct=post_correct, arm_runs=arm_runs,
        regime=regime, args=args, trainable_float32=True, identical_start=identical_start,
    )
    for w in results["warnings"]:
        verdict.add_note("Warning: " + w)
    results["verdict"] = verdict.to_dict()
    results["verdict_scope"] = extras.get("scope")
    results["comparisons"] = extras["comparisons"]
    results["power"] = extras["power"]
    results["complete"] = True
    path = _write_results(out_dir, results)

    print(verdict.format())
    print(f"[GRPO pilot] verdict scope: {extras.get('scope')}")
    print(f"[CDWB GRPO Pilot] Saved -> {path}")
    results["_verdict_exit_code"] = verdict.exit_code
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        results = run(args)
    except WeightsDidNotMoveError as exc:
        print(f"[GRPO pilot] ABORTED: {exc}", file=sys.stderr)
        return 3
    if args.exit_code_from_verdict and not args.pre_eval_only:
        return int(results["_verdict_exit_code"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
