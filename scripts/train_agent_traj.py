#!/usr/bin/env python3
"""32K-64K Multi-Turn Coding-Agent Trajectory SFT Training Harness (Full-FT & LoRA).

Trains a CausalLM (Qwen2 / Qwen3 / Llama-3) on real 16K-64K multi-turn coding-agent trajectories
(e.g., ``SWE-bench/SWE-smith-trajectories``, ``nebius/SWE-agent-trajectories``,
``SWE-Gym/OpenHands-SFT-Trajectories``, ``R2E-Gym/R2EGym-SFT-Trajectories``) with scattered
multi-turn assistant-only loss masks ``S`` (~5-15% assistant tokens; ~85-95% tool/file/test logs).

Supported Arms (``--arm <single>`` or ``--arms <comma-list>``):
  1. ``dense_full_ckpt``           : HF activation checkpointing (``use_reentrant=False``), ``|U|/T = 1.0``.
  2. ``dense_partial_ckpt``        : Optimal earliest-layer partial checkpointing (``--partial-ckpt-frac``).
  3. ``dense_compiled_fused``      : Strong dense baseline with ``torch.compile`` + Liger fused CE
                                     (if installed, else chunked linear-CE) + configurable checkpointing.
  4. ``cdwb_nested_cached_u_ckpt`` : Streaming zero-cache 1-hop attention harvest over scattered multi-turn
                                     ``S`` -> Top-Down Nested Causal Cone (``S <= U_{L-1} <= ... <= U_0``) ->
                                     ``CDWBPackedContext(u_checkpointing=True)`` with epoch-0 mask caching.
  5. ``prefix_stopgrad_u_ckpt``    : Direct-path-only baseline (``U = S`` strictly; all observation tokens
                                     detached from backward; zero selection pass).
  6. ``tokendrop_global_u_ckpt``   : Layer-normalized ``||h_{l+1} - h_l||_2`` top-k causal tokens union ``S``
                                     at matched ``rho``.
  7. ``random_u_u_ckpt``           : Deterministic seeded random causal ``U >= S`` at matched ``rho``.

Training Modes:
  * ``--lora``    : Frozen base (BF16 on CUDA, FP32 on CPU) + float32 LoRA adapters.
  * ``--full-ft`` : Full fine-tuning (all parameters trainable) with exact 0.0 inactive-token grad isolation.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import inspect
import json
import math
import os
import random
import sys
import time
import weakref
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import cdwb.hf_patch as hf_patch_mod
import cdwb.packed_ops as packed_ops_mod
from cdwb.hf_patch import (
    CDWBPackedContext,
    _CDWB_SCORING_HARVEST_ATTN_NAME,
    _cdwb_scoring_harvest_attn_forward,
    _get_scoring_ctx_stacks,
)
from cdwb.hooks import get_decoder_layers, verify_inactive_grad_zero
from cdwb.longrange_bench import WordStubTokenizer
from cdwb.lora import DEFAULT_LORA_TARGETS, attach_lora, count_lora_parameters, reset_lora
from cdwb.packed_ops import cdwb_selective_ce_loss
from cdwb.selection import _reverse_depth_weights, build_nested_causal_cone
from cdwb.traj_data import (
    AgentTrajectoryExample,
    DATASET_SPECS,
    LENGTH_BUCKETS,
    load_agent_trajectories,
)

SCHEMA_VERSION = 1
ALL_ARMS: tuple[str, ...] = (
    "dense_full_ckpt",
    "dense_partial_ckpt",
    "dense_compiled_fused",
    "cdwb_nested_cached_u_ckpt",
    "prefix_stopgrad_u_ckpt",
    "tokendrop_global_u_ckpt",
    "random_u_u_ckpt",
)
DEFAULT_ARMS: tuple[str, ...] = (
    "dense_full_ckpt",
    "cdwb_nested_cached_u_ckpt",
    "prefix_stopgrad_u_ckpt",
    "tokendrop_global_u_ckpt",
    "random_u_u_ckpt",
)
DENSE_ARMS: tuple[str, ...] = (
    "dense_full_ckpt",
    "dense_partial_ckpt",
    "dense_compiled_fused",
)
PRE_EVAL_FILENAME = "pre_eval.json"


# ======================================================================================
# CLI
# ======================================================================================


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="32K-64K Multi-Turn Coding-Agent Trajectory SFT Harness (Full-FT & LoRA).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_argument_group("model & mode")
    g.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    g.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp32"])
    g.add_argument("--device", type=str, default=None)
    g.add_argument("--trust-remote-code", action="store_true")
    mode_grp = g.add_mutually_exclusive_group()
    mode_grp.add_argument("--lora", action="store_true", help="Train float32 LoRA adapters over frozen base (default).")
    mode_grp.add_argument("--full-ft", action="store_true", help="Full fine-tuning (all model parameters trainable).")
    g.add_argument("--tiny-debug", action="store_true", help="Fast CPU synthetic multi-turn trajectory fixture.")
    g.add_argument("--tiny-arch", type=str, default="qwen3", choices=["qwen3", "qwen2", "llama"])

    g = p.add_argument_group("data")
    g.add_argument(
        "--dataset",
        type=str,
        default="swe-smith",
        help=f"Dataset alias ({', '.join(DATASET_SPECS)}), HF repo ID, or local .jsonl path.",
    )
    g.add_argument("--split", type=str, default=None, help="Dataset split override (defaults to spec's default split).")
    g.add_argument("--length-bucket", type=str, default="all", choices=["all", *LENGTH_BUCKETS.keys()])
    g.add_argument("--num-train", type=int, default=None, help="Number of train trajectories (default 128; 6 tiny).")
    g.add_argument("--num-eval", type=int, default=None, help="Number of repo-disjoint eval trajectories (default 32; 4 tiny).")
    g.add_argument("--max-seq-len", type=int, default=None, help="Max token length T (default 32768; 512 tiny).")
    g.add_argument("--min-seq-len", type=int, default=None, help="Min token length T (default 8192; 64 tiny).")
    g.add_argument("--min-assistant-turns", type=int, default=2)
    g.add_argument("--min-assistant-frac", type=float, default=0.02)
    g.add_argument("--max-assistant-frac", type=float, default=None, help="Max |S|/T (default 0.25; 0.40 tiny).")
    g.add_argument("--include-unresolved", action="store_true", help="Include trajectories with resolved=False.")
    g.add_argument("--truncate-turns", action="store_true", help="Drop trailing turns if a trajectory exceeds --max-seq-len.")
    g.add_argument("--max-scan-rows", type=int, default=None, help="Cap raw rows scanned from HF dataset.")
    g.add_argument("--eval-seed", type=int, default=1234, help="Seed for repo-disjoint eval split.")

    g = p.add_argument_group("training & arms")
    g.add_argument("--arm", type=str, default=None, choices=list(ALL_ARMS), help="Single arm to run.")
    g.add_argument("--arms", type=str, default=None, help=f"Comma-separated arms (default: {','.join(DEFAULT_ARMS)}).")
    g.add_argument("--epochs", type=int, default=2)
    g.add_argument("--grad-accum", type=int, default=None, help="Micro-steps per optimizer step (default 4; 2 tiny).")
    g.add_argument("--lora-rank", type=int, default=None, help="LoRA rank (default 32; 4 tiny).")
    g.add_argument("--lora-alpha", type=float, default=None, help="LoRA alpha (default 64.0; 8.0 tiny).")
    g.add_argument("--lora-targets", type=str, default=",".join(DEFAULT_LORA_TARGETS))
    g.add_argument("--lr", type=float, default=None, help="Peak LR (default 1e-4 LoRA / 2e-5 Full-FT; 2e-3 tiny).")
    g.add_argument("--weight-decay", type=float, default=0.0)
    g.add_argument("--warmup-ratio", type=float, default=0.10)
    g.add_argument("--max-grad-norm", type=float, default=1.0)
    g.add_argument("--seed", type=int, default=42, help="Training/LoRA/order RNG seed.")
    g.add_argument("--data-seed", type=int, default=None, help="Train sampling seed (defaults to --seed).")
    g.add_argument("--head-chunk", type=int, default=256, help="Positions per chunked lm_head CE/eval slice.")
    g.add_argument("--min-weight-change-frac", type=float, default=0.25)

    g = p.add_argument_group("CDWB & dense baseline tuning")
    g.add_argument("--target-ratio", type=float, default=None, help="Target |U|/T rho (default 0.20; 0.45 tiny).")
    g.add_argument("--depth-power", type=float, default=1.0)
    g.add_argument("--kv-storage", type=str, default="resident_fp8", choices=["exact", "resident_fp8", "stream_cpu"])
    g.add_argument("--packed-backend", type=str, default="auto", choices=["auto", "triton", "ref"])
    g.add_argument("--fwd-chunk-size", type=int, default=8192, help="Forward token chunk size for U-ckpt when supported.")
    g.add_argument("--no-cache-masks", action="store_true", help="Disable epoch-0 mask caching on cdwb_nested_cached_u_ckpt.")
    g.add_argument("--online-select", action="store_true", help="Use single-pass online_select_ratio when supported by hf_patch.")
    g.add_argument("--partial-ckpt-frac", type=float, default=0.50, help="Checkpointed layer fraction for dense_partial_ckpt.")
    g.add_argument(
        "--compiled-ckpt-frac",
        type=float,
        default=None,
        help="Checkpointed layer fraction for dense_compiled_fused (default: 1.0 if max_seq_len>=24576 or --full-ft, else 0.50).",
    )
    g.add_argument("--no-torch-compile", action="store_true", help="Skip torch.compile on dense_compiled_fused (keeps fused/chunked CE).")

    g = p.add_argument_group("pre-eval, checkpoint & output")
    g.add_argument("--pre-eval-only", action="store_true", help="Run pre-eval once, write pre_eval.json, and exit 0.")
    g.add_argument("--pre-eval-json", type=str, default=None, help="Reuse verified pre_eval.json.")
    g.add_argument("--save-checkpoint", action="store_true", help="Save trained LoRA adapter or Full-FT weights for eval_agent_traj.py.")
    g.add_argument("--output-dir", type=str, default="outputs/agent_traj_sft")
    g.add_argument("--log-every", type=int, default=10)
    return p


def resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    tiny = bool(args.tiny_debug)
    args.train_mode = "full-ft" if bool(args.full_ft) else "lora"

    def _default(name: str, real: Any, debug: Any) -> None:
        if getattr(args, name) is None:
            setattr(args, name, debug if tiny else real)

    _default("num_train", 128, 6)
    _default("num_eval", 32, 4)
    _default("max_seq_len", 32768, 1280)
    _default("min_seq_len", 8192, 64)
    _default("max_assistant_frac", 0.25, 0.45)
    _default("grad_accum", 4, 2)
    _default("lora_rank", 32, 4)
    _default("lora_alpha", 64.0, 8.0)
    default_real_lr = 2e-5 if args.train_mode == "full-ft" else 1e-4
    _default("lr", default_real_lr, 2e-3)
    _default("target_ratio", 0.20, 0.45)
    if args.compiled_ckpt_frac is None:
        args.compiled_ckpt_frac = (
            1.0 if (int(args.max_seq_len) >= 24576 or args.train_mode == "full-ft") else 0.50
        )

    if args.arm is not None and args.arms is not None:
        raise ValueError("Pass at most one of --arm or --arms, not both.")
    if args.arm is not None:
        arm_list = [args.arm]
    elif args.arms is not None:
        arm_list = [a.strip() for a in str(args.arms).split(",") if a.strip()]
    else:
        arm_list = list(DEFAULT_ARMS)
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
    if not 0.0 <= float(args.partial_ckpt_frac) <= 1.0:
        raise ValueError("--partial-ckpt-frac must be in [0, 1].")
    if not 0.0 <= float(args.compiled_ckpt_frac) <= 1.0:
        raise ValueError("--compiled-ckpt-frac must be in [0, 1].")
    if float(args.lr) <= 0.0:
        raise ValueError("--lr must be positive.")
    if args.data_seed is None:
        args.data_seed = int(args.seed)
    return args


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return resolve_args(build_parser().parse_args(argv))


# ======================================================================================
# Model, Checkpointing, Signatures & Diagnostics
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


def build_tiny_model(arch: str, vocab_size: int, seed: int, device: torch.device) -> nn.Module:
    """Build a tiny Qwen3, Qwen2, or Llama-3 CausalLM (float32) for fast CPU tests."""
    from transformers import (
        LlamaConfig,
        LlamaForCausalLM,
        Qwen2Config,
        Qwen2ForCausalLM,
        Qwen3Config,
        Qwen3ForCausalLM,
    )

    torch.manual_seed(int(seed))
    cfg_kwargs = dict(
        vocab_size=int(vocab_size),
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        attention_dropout=0.0,
    )
    if arch == "qwen3":
        model: nn.Module = Qwen3ForCausalLM(Qwen3Config(**cfg_kwargs))
    elif arch == "qwen2":
        model = Qwen2ForCausalLM(Qwen2Config(**cfg_kwargs))
    elif arch == "llama":
        model = LlamaForCausalLM(LlamaConfig(**cfg_kwargs))
    else:
        raise ValueError(f"Unsupported tiny arch: {arch!r}")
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
        raise RuntimeError(f"Active dropout modules found: {bad[:5]}")


def trainable_named_parameters(model: nn.Module) -> list[tuple[str, torch.Tensor]]:
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def compute_trainable_signature_sha256(model: nn.Module) -> str:
    """Exact 64-char SHA-256 hex digest over all trainable parameter names, shapes, dtypes, and bytes."""
    h = hashlib.sha256()
    for name, p in trainable_named_parameters(model):
        t_cpu = p.detach().to("cpu").contiguous()
        h.update(str(name).encode("utf-8"))
        h.update(b"\0")
        h.update(str(tuple(t_cpu.shape)).encode("utf-8"))
        h.update(str(t_cpu.dtype).encode("utf-8"))
        # Convert bf16 via uint16 view so numpy().tobytes() never fails on bfloat16 tensors.
        if t_cpu.dtype == torch.bfloat16:
            h.update(t_cpu.view(torch.uint16).numpy().tobytes())
        else:
            h.update(t_cpu.numpy().tobytes())
    return h.hexdigest()


def _snapshot_trainable_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().to("cpu").clone() for name, p in trainable_named_parameters(model)}


def _restore_trainable_cpu(model: nn.Module, snapshot: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, p in trainable_named_parameters(model):
            p.copy_(snapshot[name].to(device=p.device, dtype=p.dtype))


def _autocast_ctx(device: torch.device, dtype_str: str):
    if dtype_str == "bf16":
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return nullcontext()


def _sync_time(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _expandable_segments_status() -> dict[str, Any]:
    alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    parts = [kv.strip() for kv in alloc_conf.split(",") if kv.strip()]
    kv_map: dict[str, str] = {}
    for part in parts:
        if ":" in part:
            k, v = part.split(":", 1)
            kv_map[k.strip()] = v.strip()
    enabled = kv_map.get("expandable_segments", "").lower() in ("true", "1", "yes")
    return {
        "PYTORCH_CUDA_ALLOC_CONF": alloc_conf,
        "expandable_segments_enabled": enabled,
    }


def _disable_ckpt(model: nn.Module) -> None:
    if hasattr(model, "activation_checkpointing_disable"):
        model.activation_checkpointing_disable()
    elif hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()


def _enable_ckpt(model: nn.Module) -> None:
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def _configure_partial_ckpt(model: nn.Module, ckpt_frac: float) -> int:
    """Enable HF activation checkpointing on earliest `round(ckpt_frac * L)` layers."""
    if hasattr(packed_ops_mod, "configure_partial_checkpointing"):
        return int(packed_ops_mod.configure_partial_checkpointing(model, float(ckpt_frac)))
    layers = get_decoder_layers(model)
    num_layers = len(layers)
    _disable_ckpt(model)
    if ckpt_frac <= 0.0:
        return 0
    _enable_ckpt(model)
    n_ckpt = max(1, min(num_layers, int(round(float(ckpt_frac) * num_layers))))
    for idx, layer in enumerate(layers):
        layer.gradient_checkpointing = bool(idx < n_ckpt)
    return n_ckpt


def _liger_available() -> bool:
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # noqa: F401

        return True
    except Exception:
        return False


def _selective_ce_loss_compat(
    hidden: torch.Tensor,
    head_weight: torch.Tensor,
    targets: torch.Tensor,
    pos_s: torch.Tensor,
    *,
    head_bias: Optional[torch.Tensor] = None,
    chunk_size: Optional[int] = None,
    use_liger: bool = False,
) -> torch.Tensor:
    """Call `cdwb_selective_ce_loss`, delegating `chunk_size` and `use_liger` when supported."""
    sig = inspect.signature(cdwb_selective_ce_loss)
    has_chunk = "chunk_size" in sig.parameters
    has_liger = "use_liger" in sig.parameters
    if has_chunk or has_liger:
        extra: dict[str, Any] = {}
        if has_chunk and chunk_size is not None:
            extra["chunk_size"] = int(chunk_size)
        if has_liger:
            extra["use_liger"] = bool(use_liger)
        return cdwb_selective_ce_loss(hidden, head_weight, targets, pos_s, lm_head_bias=head_bias, **extra)

    if use_liger and _liger_available() and head_bias is None:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

        h_s = hidden[0].index_select(0, pos_s)
        t_s = targets[0].index_select(0, pos_s)
        liger_ce = LigerFusedLinearCrossEntropyLoss()
        return liger_ce(head_weight.to(dtype=h_s.dtype), h_s, t_s).float()

    return cdwb_selective_ce_loss(hidden, head_weight, targets, pos_s, lm_head_bias=head_bias)


# ======================================================================================
# Scattered Multi-Turn Active-Set Selectors
# ======================================================================================


@torch.no_grad()
def harvest_multiturn_hop1_mass(
    model: nn.Module,
    input_ids: torch.Tensor,
    pos_s: torch.Tensor,
    *,
    backend: str = "auto",
) -> torch.Tensor:
    """Streaming zero-cache 1-hop attention harvest (`0 B` QK cache) for scattered multi-turn `pos_s`."""
    if hasattr(hf_patch_mod, "harvest_anchor_mass_streaming"):
        return hf_patch_mod.harvest_anchor_mass_streaming(
            model, input_ids, pos_s, backend=backend
        )

    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"harvest_multiturn_hop1_mass expects [1, T], got {tuple(input_ids.shape)}")
    seq_len = int(input_ids.shape[1])
    device = input_ids.device
    body, _ = _get_body_and_head(model)
    layers = get_decoder_layers(model)
    num_layers = len(layers)

    s_cpu = torch.unique(
        pos_s.detach().to(device="cpu", dtype=torch.long)[
            (pos_s.detach().to("cpu") >= 0) & (pos_s.detach().to("cpu") < seq_len)
        ],
        sorted=True,
    )
    s_max_pos = int(s_cpu[-1].item()) if s_cpu.numel() > 0 else None
    s_dev = s_cpu.to(device=device, dtype=torch.long)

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
                "s_provided": s_dev,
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
def select_tokendrop_global_mask(
    model: nn.Module,
    input_ids: torch.Tensor,
    pos_s: torch.Tensor,
    *,
    target_ratio: float,
) -> torch.Tensor:
    """Layer-normalized residual-update norm `||h_{l+1} - h_l||_2` top-k causal tokens union `S`."""
    seq_len = int(input_ids.shape[1])
    device = input_ids.device
    body, _ = _get_body_and_head(model)
    layers = get_decoder_layers(model)
    num_layers = len(layers)

    s_clean = torch.unique(
        pos_s.to(device=device, dtype=torch.long)[(pos_s >= 0) & (pos_s < seq_len)],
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
        body(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    agg_score = (resnorms / resnorms.mean(dim=1, keepdim=True).clamp(min=1e-8)).mean(dim=0)
    eligible = torch.ones(seq_len, dtype=torch.bool, device=device)
    eligible[s_clean] = False
    if s_clean.numel() > 0:
        max_s = int(s_clean.max().item())
        if max_s + 1 < seq_len:
            eligible[max_s + 1 :] = False

    mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
    mask[s_clean] = True
    rem_budget = max(0, target_budget - int(s_clean.numel()))
    num_elig = int(eligible.sum().item())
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


# ======================================================================================
# Held-Out Multi-Turn Assistant NLL / Accuracy Evaluation
# ======================================================================================


@torch.no_grad()
def evaluate_trajectories_nll(
    model: nn.Module,
    examples: Sequence[AgentTrajectoryExample],
    *,
    device: torch.device,
    dtype_str: str,
    head_chunk: int = 256,
) -> dict[str, Any]:
    """Compute exact held-out multi-turn assistant NLL, PPL, and Top-1 accuracy (tool & edit breakdown)."""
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
            ids_in = full[:-1].unsqueeze(0)
            pos_s = torch.tensor(ex.pos_s, dtype=torch.long, device=device)
            targets_s = full[1:].index_select(0, pos_s)
            edit_mask = torch.tensor(ex.is_edit_s, dtype=torch.bool, device=device)
            tool_mask = torch.tensor(ex.is_tool_s, dtype=torch.bool, device=device)

            with _autocast_ctx(device, dtype_str):
                hidden = body(input_ids=ids_in, use_cache=False).last_hidden_state[0]
            h_s = hidden.index_select(0, pos_s)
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

            asst_nll = float(nll.mean().item())
            asst_acc = float(correct.float().mean().item())
            n_edit = int(edit_mask.sum().item())
            n_tool = int(tool_mask.sum().item())
            edit_nll = float(nll[edit_mask].mean().item()) if n_edit > 0 else asst_nll
            edit_acc = float(correct[edit_mask].float().mean().item()) if n_edit > 0 else asst_acc
            tool_nll = float(nll[tool_mask].mean().item()) if n_tool > 0 else asst_nll
            tool_acc = float(correct[tool_mask].float().mean().item()) if n_tool > 0 else asst_acc

            records.append(
                {
                    "traj_id": ex.traj_id,
                    "instance_id": ex.instance_id,
                    "repo": ex.repo,
                    "seq_len": int(ex.seq_len),
                    "length_bucket": ex.length_bucket,
                    "n_assistant_turns": int(ex.n_assistant_turns),
                    "n_assistant_tokens": int(n_s),
                    "assistant_frac": round(float(ex.assistant_fraction), 6),
                    "n_edit_tokens": int(n_edit),
                    "n_tool_tokens": int(n_tool),
                    "assistant_nll": asst_nll,
                    "assistant_tok_acc": asst_acc,
                    "edit_turn_nll": edit_nll,
                    "edit_turn_tok_acc": edit_acc,
                    "tool_turn_nll": tool_nll,
                    "tool_turn_tok_acc": tool_acc,
                }
            )
    finally:
        if was_training:
            model.train()

    mean_nll = float(np.mean([r["assistant_nll"] for r in records])) if records else 0.0
    mean_acc = float(np.mean([r["assistant_tok_acc"] for r in records])) if records else 0.0
    mean_edit_nll = float(np.mean([r["edit_turn_nll"] for r in records])) if records else 0.0
    mean_edit_acc = float(np.mean([r["edit_turn_tok_acc"] for r in records])) if records else 0.0
    mean_tool_nll = float(np.mean([r["tool_turn_nll"] for r in records])) if records else 0.0
    mean_tool_acc = float(np.mean([r["tool_turn_tok_acc"] for r in records])) if records else 0.0
    return {
        "mean_assistant_nll": mean_nll,
        "assistant_ppl": float(math.exp(min(mean_nll, 80.0))),
        "mean_assistant_tok_acc": mean_acc,
        "mean_edit_turn_nll": mean_edit_nll,
        "mean_edit_turn_tok_acc": mean_edit_acc,
        "mean_tool_turn_nll": mean_tool_nll,
        "mean_tool_turn_tok_acc": mean_tool_acc,
        "records": records,
    }


# ======================================================================================
# JSON Utilities & Pre-Eval Provenance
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
    eval_examples: Sequence[AgentTrajectoryExample],
    initial_signature: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"--pre-eval-json not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for req in ("eval_traj_ids", "initial_signature", "pre_eval"):
        if req not in data:
            raise ValueError(f"--pre-eval-json missing required field {req!r}: {path}")
    expected_ids = [ex.traj_id for ex in eval_examples]
    if list(data["eval_traj_ids"]) != expected_ids:
        raise ValueError("--pre-eval-json eval_traj_ids mismatch.")
    if str(data["initial_signature"]) != str(initial_signature):
        raise ValueError("--pre-eval-json initial_signature mismatch.")
    loaded_cfg = data.get("config", {})
    if isinstance(loaded_cfg, dict):
        for key in ("model", "train_mode", "dataset", "num_eval", "max_seq_len", "seed", "dtype"):
            if key in loaded_cfg and key in config and loaded_cfg[key] != config[key]:
                raise ValueError(f"--pre-eval-json config mismatch for {key!r}: {loaded_cfg[key]!r} vs {config[key]!r}")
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


class _FP32MasterAdamW(torch.optim.Optimizer):
    """Memory-efficient mixed-precision AdamW for BF16/FP16 Full-FT (10 B/param optimizer state).

    Keeps model weights and gradients in their native BF16/FP16 dtype (zero overhead for CUDA/Triton
    kernels) while maintaining per-parameter:
      - ``master``     : FP32 master weights (4 B/param)
      - ``exp_avg``    : BF16 first moment   (2 B/param)
      - ``exp_avg_sq`` : FP32 second moment  (4 B/param)

    Chunked in-place updates cap temporary scratch memory at <= 64 MB even on large ``lm_head`` /
    ``embed_tokens`` matrices, and optionally track exact FP32 master movement fraction on step 0.
    """

    _CHUNK_ELEMS = 4_194_304  # 16 MB per FP32 slice

    def __init__(
        self,
        params: Sequence[torch.Tensor],
        lr: float = 2e-5,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameters: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = dict(lr=float(lr), betas=betas, eps=float(eps), weight_decay=float(weight_decay))
        super().__init__(params, defaults)
        self.last_step_moved_frac: Optional[float] = None

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None, *, track_movement: bool = False):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        n_grad_total = 0
        n_moved_total = 0

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            weight_decay = float(group["weight_decay"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.detach()
                if grad.is_sparse:
                    raise RuntimeError("_FP32MasterAdamW does not support sparse gradients.")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["master"] = p.detach().float().clone()
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.bfloat16)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                state["step"] += 1
                step_t = int(state["step"])
                bias_correction1 = 1.0 - (beta1 ** step_t)
                bias_correction2_sqrt = math.sqrt(1.0 - (beta2 ** step_t))
                step_size = lr / bias_correction1

                master: torch.Tensor = state["master"]
                exp_avg: torch.Tensor = state["exp_avg"]
                exp_avg_sq: torch.Tensor = state["exp_avg_sq"]

                numel = int(p.numel())
                if numel == 0:
                    continue

                if p.data.is_contiguous() and grad.is_contiguous() and master.is_contiguous():
                    p_flat = p.data.view(-1)
                    g_flat = grad.view(-1)
                    m_flat = master.view(-1)
                    ea_flat = exp_avg.view(-1)
                    eas_flat = exp_avg_sq.view(-1)
                    chunk = self._CHUNK_ELEMS
                    for start in range(0, numel, chunk):
                        end = min(numel, start + chunk)
                        g_sl = g_flat[start:end].float()
                        m_sl = m_flat[start:end]
                        prev_sl = m_sl.clone() if track_movement else None
                        if weight_decay != 0.0:
                            m_sl.mul_(1.0 - lr * weight_decay)
                        ea_f32 = ea_flat[start:end].float()
                        ea_f32.mul_(beta1).add_(g_sl, alpha=1.0 - beta1)
                        ea_flat[start:end].copy_(ea_f32.to(torch.bfloat16))
                        v_sl = eas_flat[start:end]
                        v_sl.mul_(beta2).addcmul_(g_sl, g_sl, value=1.0 - beta2)
                        denom = v_sl.sqrt().div_(bias_correction2_sqrt).add_(eps)
                        m_sl.addcdiv_(ea_f32, denom, value=-step_size)
                        p_flat[start:end].copy_(m_sl.to(dtype=p.dtype))
                        if track_movement and prev_sl is not None:
                            nz = g_sl != 0
                            n_g = int(nz.sum().item())
                            n_grad_total += n_g
                            if n_g > 0:
                                n_moved_total += int(((m_sl != prev_sl) & nz).sum().item())
                else:
                    g_f32 = grad.float()
                    prev = master.clone() if track_movement else None
                    if weight_decay != 0.0:
                        master.mul_(1.0 - lr * weight_decay)
                    ea_f32 = exp_avg.float()
                    ea_f32.mul_(beta1).add_(g_f32, alpha=1.0 - beta1)
                    exp_avg.copy_(ea_f32.to(torch.bfloat16))
                    exp_avg_sq.mul_(beta2).addcmul_(g_f32, g_f32, value=1.0 - beta2)
                    denom = exp_avg_sq.sqrt().div_(bias_correction2_sqrt).add_(eps)
                    master.addcdiv_(ea_f32, denom, value=-step_size)
                    p.data.copy_(master.to(dtype=p.dtype))
                    if track_movement and prev is not None:
                        nz = g_f32 != 0
                        n_g = int(nz.sum().item())
                        n_grad_total += n_g
                        if n_g > 0:
                            n_moved_total += int(((master != prev) & nz).sum().item())

        if track_movement:
            self.last_step_moved_frac = (float(n_moved_total) / float(n_grad_total)) if n_grad_total > 0 else 0.0
        return loss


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
    tokenizer: Any,
    init_snapshot: Optional[dict[str, torch.Tensor]],
    train_examples: Sequence[AgentTrajectoryExample],
    eval_examples: Sequence[AgentTrajectoryExample],
    pre_eval: dict[str, Any],
    initial_signature: str,
    config: dict[str, Any],
    environment: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    dtype_str: str,
    out_dir: Path,
) -> dict[str, Any]:
    """Reset weights to exact initial state, train one arm on scattered multi-turn SFT, and evaluate."""
    if args.train_mode == "lora":
        reset_lora(model, seed=int(args.seed))
    elif init_snapshot is not None:
        _restore_trainable_cpu(model, init_snapshot)

    cur_sig = compute_trainable_signature_sha256(model)
    if cur_sig != initial_signature:
        raise RuntimeError(f"[{arm}] initial_signature after reset ({cur_sig}) != expected ({initial_signature})")

    trainable_params = [p for _, p in trainable_named_parameters(model)]
    if not trainable_params:
        raise RuntimeError(f"[{arm}] model has zero trainable parameters.")
    body, head = _get_body_and_head(model)
    num_layers = len(get_decoder_layers(model))

    _disable_ckpt(model)

    is_dense = arm in DENSE_ARMS
    n_ckpt_layers = 0
    compiled_active = False
    compiled_note = "not_requested"
    saved_layer_forwards: list[tuple[nn.Module, Any]] = []

    if arm == "dense_full_ckpt":
        n_ckpt_layers = _configure_partial_ckpt(model, 1.0)
    elif arm == "dense_partial_ckpt":
        n_ckpt_layers = _configure_partial_ckpt(model, float(args.partial_ckpt_frac))
    elif arm == "dense_compiled_fused":
        n_ckpt_layers = _configure_partial_ckpt(model, float(args.compiled_ckpt_frac))
        if (not args.no_torch_compile) and (not args.tiny_debug) and hasattr(torch, "compile"):
            try:
                for lyr in get_decoder_layers(model):
                    saved_layer_forwards.append((lyr, lyr.forward))
                    lyr.forward = torch.compile(lyr.forward, dynamic=True)  # type: ignore[method-assign]
                compiled_active = True
                compiled_note = "per_layer_torch.compile(dynamic=True)"
            except Exception as exc:
                for lyr, orig_fwd in saved_layer_forwards:
                    lyr.forward = orig_fwd  # type: ignore[method-assign]
                saved_layer_forwards.clear()
                compiled_active = False
                compiled_note = f"fallback_eager:{type(exc).__name__}"
        else:
            compiled_note = "disabled_tiny_or_flag"

    use_fp32_master_adamw = (
        args.train_mode == "full-ft"
        and any(p.dtype in (torch.bfloat16, torch.float16) for p in trainable_params)
    )
    if use_fp32_master_adamw:
        optimizer: torch.optim.Optimizer = _FP32MasterAdamW(
            trainable_params, lr=float(args.lr), weight_decay=float(args.weight_decay)
        )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params, lr=float(args.lr), weight_decay=float(args.weight_decay)
        )
    total_opt_steps = int(args.epochs) * math.ceil(len(train_examples) / float(args.grad_accum))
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
    asst_fracs: list[float] = []

    select_sec_total = 0.0
    select_backbone_sec_total = 0.0
    select_alloc_sec_total = 0.0
    fwd_bwd_opt_sec_total = 0.0
    cached_masks: dict[int, tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = {}
    cache_after_ep0 = (arm == "cdwb_nested_cached_u_ckpt") and (not bool(args.no_cache_masks))

    packed_init_params = inspect.signature(CDWBPackedContext.__init__).parameters
    supports_fwd_chunk = "fwd_chunk_size" in packed_init_params
    supports_online_sel = "online_select_ratio" in packed_init_params
    use_online_select = (
        arm == "cdwb_nested_cached_u_ckpt" and bool(args.online_select) and supports_online_sel
    )

    max_inactive_grad: Optional[float] = None
    first_step_moved_frac: Optional[float] = None
    n_examples_seen = 0
    opt_step = 0
    oom_info: Optional[dict[str, Any]] = None

    train_wall_start = _sync_time(device)
    optimizer.zero_grad(set_to_none=True)

    try:
        for epoch in range(int(args.epochs)):
            if oom_info is not None:
                break
            order = list(range(len(train_examples)))
            random.Random(f"agent-traj-order:{int(args.seed)}:{epoch}").shuffle(order)

            for batch_start in range(0, len(order), int(args.grad_accum)):
                if oom_info is not None:
                    break
                batch_indices = order[batch_start : batch_start + int(args.grad_accum)]
                micro_k = len(batch_indices)
                step_losses: list[float] = []

                for micro_i, ex_idx in enumerate(batch_indices):
                    ex = train_examples[ex_idx]
                    full = torch.tensor(ex.full_ids, dtype=torch.long, device=device)
                    ids_in = full[:-1].unsqueeze(0)
                    targets = full[1:].unsqueeze(0)
                    pos_s = torch.tensor(ex.pos_s, dtype=torch.long, device=device)
                    seq_len = int(ex.seq_len)
                    seq_lens.append(seq_len)
                    asst_fracs.append(float(ex.assistant_fraction))

                    # ---- 1. Active-set selection -------------------------------------------------
                    cone_masks: Optional[torch.Tensor] = None
                    shared_mask: Optional[torch.Tensor] = None
                    online_this_step = False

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
                        dt = _sync_time(device) - t_sel0
                        select_alloc_sec_total += dt
                        select_sec_total += dt
                    elif use_online_select:
                        online_this_step = True
                    else:
                        t_sel0 = _sync_time(device)
                        model.eval()
                        if arm == "cdwb_nested_cached_u_ckpt":
                            with _autocast_ctx(device, dtype_str):
                                pl_mass = harvest_multiturn_hop1_mass(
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
                        elif arm == "prefix_stopgrad_u_ckpt":
                            shared_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
                            shared_mask[pos_s] = True
                            select_alloc_sec_total += _sync_time(device) - t_sel0
                            active_ratios.append(float(shared_mask.float().mean().item()))
                        elif arm == "tokendrop_global_u_ckpt":
                            with _autocast_ctx(device, dtype_str):
                                shared_mask = select_tokendrop_global_mask(
                                    model, ids_in, pos_s, target_ratio=float(args.target_ratio)
                                )
                            select_backbone_sec_total += _sync_time(device) - t_sel0
                            active_ratios.append(float(shared_mask.float().mean().item()))
                        elif arm == "random_u_u_ckpt":
                            shared_mask = select_random_causal_mask(
                                seq_len,
                                pos_s,
                                target_ratio=float(args.target_ratio),
                                seed=int(args.seed) * 1_000_003 + epoch * 100_003 + ex_idx,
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

                    # ---- 2. Forward + Backward ---------------------------------------------------
                    t_fb0 = _sync_time(device)
                    check_iso = (not is_dense) and (opt_step == 0) and (micro_i == 0)

                    if is_dense:
                        model.train()
                        try:
                            with _autocast_ctx(device, dtype_str):
                                hidden = body(input_ids=ids_in, use_cache=False).last_hidden_state
                                loss = _selective_ce_loss_compat(
                                    hidden,
                                    head.weight,
                                    targets,
                                    pos_s,
                                    head_bias=getattr(head, "bias", None),
                                    chunk_size=int(args.head_chunk),
                                    use_liger=(arm == "dense_compiled_fused"),
                                )
                            if loss.dtype != torch.float32:
                                raise RuntimeError(f"Expected float32 loss, got {loss.dtype}")
                            (loss / float(micro_k)).backward()
                        except RuntimeError as exc:
                            if "out of memory" in str(exc).lower():
                                peak_oom = (
                                    float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 2)
                                    if device.type == "cuda"
                                    else None
                                )
                                oom_info = {
                                    "oom": True,
                                    "oom_step": int(opt_step),
                                    "oom_epoch": int(epoch),
                                    "oom_traj_id": ex.traj_id,
                                    "oom_seq_len": int(seq_len),
                                    "peak_cuda_alloc_mb": round(peak_oom, 2) if peak_oom is not None else None,
                                    "error": str(exc),
                                }
                                optimizer.zero_grad(set_to_none=True)
                                if device.type == "cuda":
                                    torch.cuda.empty_cache()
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
                        if supports_fwd_chunk and int(args.fwd_chunk_size) > 0:
                            ctx_kwargs["fwd_chunk_size"] = int(args.fwd_chunk_size)
                        if online_this_step:
                            ctx_kwargs["online_select_ratio"] = float(args.target_ratio)
                            if "online_depth_power" in packed_init_params:
                                ctx_kwargs["online_depth_power"] = float(args.depth_power)
                        elif cone_masks is not None:
                            ctx_kwargs["active_mask_per_layer"] = cone_masks
                        else:
                            assert shared_mask is not None
                            ctx_kwargs["active_mask"] = shared_mask

                        with CDWBPackedContext(model, **ctx_kwargs) as ctx:
                            with _autocast_ctx(device, dtype_str):
                                hidden = body(input_ids=ids_in, use_cache=False).last_hidden_state
                                loss = _selective_ce_loss_compat(
                                    hidden,
                                    head.weight,
                                    targets,
                                    pos_s,
                                    head_bias=getattr(head, "bias", None),
                                    chunk_size=int(args.head_chunk),
                                    use_liger=False,
                                )
                            if loss.dtype != torch.float32:
                                raise RuntimeError(f"Expected float32 loss, got {loss.dtype}")
                            (loss / float(micro_k)).backward()

                        if online_this_step:
                            last_cone = getattr(ctx, "last_cone_masks", None)
                            last_ratio = getattr(ctx, "last_active_ratio", None)
                            if last_cone is not None:
                                cone_masks = last_cone
                                if cache_after_ep0 and epoch == 0:
                                    cached_masks[ex_idx] = (last_cone.detach().cpu(), None)
                            if last_ratio is not None:
                                active_ratios.append(float(last_ratio))
                            elif cone_masks is not None:
                                active_ratios.append(float(cone_masks.float().mean().item()))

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
                if is_first and not use_fp32_master_adamw:
                    pre_vals = [p.detach().clone() for p in trainable_params]
                    grad_nz = [
                        (p.grad != 0) if p.grad is not None else torch.zeros_like(p, dtype=torch.bool)
                        for p in trainable_params
                    ]
                cur_lr = float(optimizer.param_groups[0]["lr"])
                if use_fp32_master_adamw:
                    assert isinstance(optimizer, _FP32MasterAdamW)
                    optimizer.step(track_movement=is_first)
                else:
                    optimizer.step()
                scheduler.step()
                if is_first:
                    if use_fp32_master_adamw:
                        assert isinstance(optimizer, _FP32MasterAdamW)
                        first_step_moved_frac = float(optimizer.last_step_moved_frac or 0.0)
                        precision_label = "torch.float32 (master)"
                    else:
                        first_step_moved_frac = _compute_moved_frac(pre_vals, trainable_params, grad_nz, fwd_dtype)
                        del pre_vals, grad_nz
                        precision_label = str(fwd_dtype)
                    if first_step_moved_frac < float(args.min_weight_change_frac):
                        raise RuntimeError(
                            f"[{arm}] first optimizer step moved only {first_step_moved_frac:.3f} of non-zero-grad "
                            f"elements at {precision_label}, below {args.min_weight_change_frac:.3f}."
                        )
                optimizer.zero_grad(set_to_none=True)
                t_now = _sync_time(device)
                fwd_bwd_opt_sec_total += t_now - t_opt0

                mean_step_loss = float(np.mean(step_losses))
                opt_step += 1
                step_history.append(
                    {
                        "step": int(opt_step),
                        "epoch": float(epoch + float(batch_start + micro_k) / float(len(order))),
                        "wall_sec": round(t_now - train_wall_start, 4),
                        "loss": mean_step_loss,
                        "lr": cur_lr,
                        "grad_norm": grad_norm,
                    }
                )
                if args.log_every and (opt_step % int(args.log_every) == 0 or opt_step == total_opt_steps):
                    print(
                        f"[AgentTraj {args.train_mode:7s} | {arm:25s}] step {opt_step:3d}/{total_opt_steps} "
                        f"loss={mean_step_loss:.4f} lr={cur_lr:.2e} gnorm={grad_norm:.3f} "
                        f"wall={t_now - train_wall_start:.1f}s (sel={select_sec_total:.1f}s, fbo={fwd_bwd_opt_sec_total:.1f}s)",
                        flush=True,
                    )
    finally:
        if saved_layer_forwards:
            for lyr, orig_fwd in saved_layer_forwards:
                lyr.forward = orig_fwd  # type: ignore[method-assign]
            saved_layer_forwards.clear()
            try:
                torch._dynamo.reset()
            except Exception:
                pass
        _disable_ckpt(model)

    total_train_wall_sec = _sync_time(device) - train_wall_start
    peak_alloc_mb: Optional[float] = (
        float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 2) if device.type == "cuda" else None
    )
    peak_reserved_mb: Optional[float] = (
        float(torch.cuda.max_memory_reserved(device)) / float(1024 ** 2) if device.type == "cuda" else None
    )

    del optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    config_arm = dict(config)
    config_arm["optimizer"] = "FP32MasterAdamW" if use_fp32_master_adamw else "AdamW"
    config_arm["cache_masks_after_epoch_0"] = bool(cache_after_ep0)
    config_arm["online_select_used"] = bool(use_online_select)
    if is_dense:
        config_arm["ckpt_layers"] = int(n_ckpt_layers)
        config_arm["num_layers"] = int(num_layers)
        if arm == "dense_compiled_fused":
            config_arm["compiled_active"] = bool(compiled_active)
            config_arm["compiled_note"] = compiled_note
            config_arm["liger_available"] = bool(_liger_available())

    if oom_info is not None:
        payload_oom: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "arm": arm,
            "train_mode": args.train_mode,
            "complete": False,
            "oom": True,
            "oom_info": oom_info,
            "error": oom_info["error"],
            "config": config_arm,
            "environment": dict(environment),
            "initial_signature": initial_signature,
            "max_inactive_hidden_grad": None,
            "mean_active_ratio": 1.0,
            "train_stats": {
                "n_examples_seen": int(n_examples_seen),
                "n_opt_steps": int(opt_step),
                "mean_seq_len": float(np.mean(seq_lens)) if seq_lens else 0.0,
                "mean_assistant_frac": float(np.mean(asst_fracs)) if asst_fracs else 0.0,
                "total_train_wall_sec": round(total_train_wall_sec, 4),
                "select_sec": round(select_sec_total, 4),
                "select_backbone_sec": round(select_backbone_sec_total, 4),
                "select_alloc_sec": round(select_alloc_sec_total, 4),
                "fwd_bwd_opt_sec": round(fwd_bwd_opt_sec_total, 4),
                "peak_cuda_alloc_mb": oom_info["peak_cuda_alloc_mb"],
                "peak_cuda_reserved_mb": round(peak_reserved_mb, 2) if peak_reserved_mb is not None else None,
            },
            "step_history": step_history,
            "eval_traj_ids": [ex.traj_id for ex in eval_examples],
            "pre_eval": pre_eval,
            "post_eval": None,
        }
        _write_json_atomic(out_dir / f"agent_traj_arm_{arm}.json", payload_oom)
        return payload_oom

    post_eval = evaluate_trajectories_nll(
        model, eval_examples, device=device, dtype_str=dtype_str, head_chunk=int(args.head_chunk)
    )

    ckpt_path_str: Optional[str] = None
    if bool(args.save_checkpoint):
        ckpt_path = out_dir / f"checkpoint_{args.train_mode}_{arm}.pt"
        save_blob: dict[str, Any] = {
            "arm": arm,
            "train_mode": args.train_mode,
            "config": config_arm,
            "initial_signature": initial_signature,
            "tiny_debug": bool(args.tiny_debug),
            "tiny_arch": str(args.tiny_arch) if args.tiny_debug else None,
            "vocab_size": int(model.get_input_embeddings().weight.shape[0]),
            "train_repos": sorted({ex.repo for ex in train_examples}),
            "eval_traj_ids": [ex.traj_id for ex in eval_examples],
            "lora_targets": list(args.lora_target_list) if args.train_mode == "lora" else None,
        }
        if args.train_mode == "lora":
            save_blob["lora_state_dict"] = {
                k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad
            }
        else:
            save_blob["state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if isinstance(tokenizer, WordStubTokenizer):
            save_blob["stub_vocab"] = list(tokenizer._id_to_piece)
        torch.save(save_blob, ckpt_path)
        ckpt_path_str = str(ckpt_path)

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "arm": arm,
        "train_mode": args.train_mode,
        "complete": True,
        "config": config_arm,
        "environment": dict(environment),
        "initial_signature": initial_signature,
        "checkpoint_path": ckpt_path_str,
        "first_step_moved_frac": float(first_step_moved_frac if first_step_moved_frac is not None else 0.0),
        "max_inactive_hidden_grad": max_inactive_grad,
        "mean_active_ratio": float(np.mean(active_ratios)) if active_ratios else 1.0,
        "train_stats": {
            "n_examples_seen": int(n_examples_seen),
            "n_opt_steps": int(opt_step),
            "mean_seq_len": float(np.mean(seq_lens)) if seq_lens else 0.0,
            "mean_assistant_frac": float(np.mean(asst_fracs)) if asst_fracs else 0.0,
            "total_train_wall_sec": round(total_train_wall_sec, 4),
            "select_sec": round(select_sec_total, 4),
            "select_backbone_sec": round(select_backbone_sec_total, 4),
            "select_alloc_sec": round(select_alloc_sec_total, 4),
            "fwd_bwd_opt_sec": round(fwd_bwd_opt_sec_total, 4),
            "peak_cuda_alloc_mb": round(peak_alloc_mb, 2) if peak_alloc_mb is not None else None,
            "peak_cuda_reserved_mb": round(peak_reserved_mb, 2) if peak_reserved_mb is not None else None,
        },
        "step_history": step_history,
        "eval_traj_ids": [ex.traj_id for ex in eval_examples],
        "pre_eval": pre_eval,
        "post_eval": post_eval,
    }
    arm_path = _write_json_atomic(out_dir / f"agent_traj_arm_{arm}.json", payload)
    print(
        f"[AgentTraj {args.train_mode:7s} | {arm:25s}] DONE -> {arm_path} | "
        f"asst_nll {pre_eval['mean_assistant_nll']:.4f} -> {post_eval['mean_assistant_nll']:.4f} | "
        f"edit_nll {pre_eval['mean_edit_turn_nll']:.4f} -> {post_eval['mean_edit_turn_nll']:.4f} | "
        f"wall {total_train_wall_sec:.1f}s (sel={select_sec_total:.1f}s, fbo={fwd_bwd_opt_sec_total:.1f}s) | "
        f"peak_alloc_mb={peak_alloc_mb if peak_alloc_mb is not None else 'n/a'} | "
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

    if args.tiny_debug:
        tokenizer: Any = WordStubTokenizer()
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=bool(args.trust_remote_code))

    train_examples, eval_examples, data_info = load_agent_trajectories(
        args.dataset,
        tokenizer,
        split=args.split,
        num_train=int(args.num_train),
        num_eval=int(args.num_eval),
        max_seq_len=int(args.max_seq_len),
        min_seq_len=int(args.min_seq_len),
        length_bucket=str(args.length_bucket),
        min_assistant_turns=int(args.min_assistant_turns),
        min_assistant_frac=float(args.min_assistant_frac),
        max_assistant_frac=float(args.max_assistant_frac),
        only_resolved=not bool(args.include_unresolved),
        truncate_turns=bool(args.truncate_turns),
        data_seed=int(args.data_seed),
        eval_seed=int(args.eval_seed),
        max_scan_rows=args.max_scan_rows,
        tiny_debug=bool(args.tiny_debug),
        load_dataset_fn=load_dataset_fn,
    )

    if args.tiny_debug:
        vocab_size = max(128, int(tokenizer.vocab_size) + 8)
        model: nn.Module = build_tiny_model(args.tiny_arch, vocab_size, seed=int(args.seed), device=device)
    else:
        from transformers import AutoModelForCausalLM

        load_dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=load_dtype, trust_remote_code=bool(args.trust_remote_code)
        )
        model.config.use_cache = False
        model = model.to(device=device)

    _assert_no_active_dropout(model)

    lora_info: dict[str, Any] = {}
    if args.train_mode == "lora":
        attach_lora(
            model,
            rank=int(args.lora_rank),
            alpha=float(args.lora_alpha),
            targets=args.lora_target_list,
            seed=int(args.seed),
        )
        lora_info = {"n_lora_params": int(count_lora_parameters(model))}
    else:
        for p in model.parameters():
            p.requires_grad_(True)

    initial_signature = compute_trainable_signature_sha256(model)
    init_snapshot = (
        _snapshot_trainable_cpu(model)
        if (args.train_mode == "full-ft" and len(args.arm_list) > 1 and not args.pre_eval_only)
        else None
    )

    alloc_status = _expandable_segments_status()
    environment = {
        "torch_version": torch.__version__,
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dtype": dtype_str,
        "liger_available": _liger_available(),
        **alloc_status,
    }
    config = {
        "model": f"tiny-{args.tiny_arch}" if args.tiny_debug else str(args.model),
        "train_mode": args.train_mode,
        "dataset": data_info.get("dataset"),
        "split": data_info.get("split"),
        "length_bucket": str(args.length_bucket),
        "num_train": len(train_examples),
        "num_eval": len(eval_examples),
        "max_seq_len": int(args.max_seq_len),
        "min_seq_len": int(args.min_seq_len),
        "epochs": int(args.epochs),
        "grad_accum": int(args.grad_accum),
        "lr": float(args.lr),
        "target_ratio": float(args.target_ratio),
        "kv_storage": str(args.kv_storage),
        "lora_rank": int(args.lora_rank) if args.train_mode == "lora" else None,
        "lora_alpha": float(args.lora_alpha) if args.train_mode == "lora" else None,
        "lora_targets": list(args.lora_target_list) if args.train_mode == "lora" else None,
        "include_unresolved": bool(args.include_unresolved),
        "truncate_turns": bool(args.truncate_turns),
        "seed": int(args.seed),
        "data_seed": int(args.data_seed),
        "eval_seed": int(args.eval_seed),
        "dtype": dtype_str,
        "data_info": data_info,
        "lora_info": lora_info,
    }

    if args.pre_eval_json:
        loaded = load_and_verify_pre_eval(
            Path(args.pre_eval_json),
            eval_examples=eval_examples,
            initial_signature=initial_signature,
            config=config,
        )
        pre_eval = loaded["pre_eval"]
    else:
        pre_eval = evaluate_trajectories_nll(
            model, eval_examples, device=device, dtype_str=dtype_str, head_chunk=int(args.head_chunk)
        )
        pre_payload = {
            "schema_version": SCHEMA_VERSION,
            "initial_signature": initial_signature,
            "config": config,
            "environment": environment,
            "eval_traj_ids": [ex.traj_id for ex in eval_examples],
            "pre_eval": pre_eval,
        }
        _write_json_atomic(out_dir / PRE_EVAL_FILENAME, pre_payload)
        if args.pre_eval_only:
            print(
                f"[AgentTraj pre-eval] saved -> {out_dir / PRE_EVAL_FILENAME} | "
                f"mean_asst_nll={pre_eval['mean_assistant_nll']:.4f}",
                flush=True,
            )
            return pre_payload

    arm_results: dict[str, Any] = {}
    for arm in args.arm_list:
        arm_results[arm] = train_one_arm(
            arm=arm,
            model=model,
            tokenizer=tokenizer,
            init_snapshot=init_snapshot,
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

    summary = {
        "schema_version": SCHEMA_VERSION,
        "config": config,
        "environment": environment,
        "initial_signature": initial_signature,
        "arms": arm_results,
    }
    _write_json_atomic(out_dir / "agent_traj_summary.json", summary)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
