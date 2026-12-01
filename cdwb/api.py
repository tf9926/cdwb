"""Drop-in public Python API for Causal Decision-Window Backprop (CDWB).

Provides a 3-line interface for both Full Fine-Tuning and LoRA (native `cdwb.lora` or HuggingFace
`peft`) across Qwen2, Qwen3, Llama, and Mistral causal language models while preserving the model's
checkpoint format. Merge trained LoRA adapters before exporting standalone dense weights.

Full fine-tuning example::

    from cdwb import CDWBConfig, enable_cdwb, disable_cdwb

    model = enable_cdwb(model, CDWBConfig(budget_ratio=0.15))
    optimizer.zero_grad(set_to_none=True)
    out = model(input_ids=input_ids, labels=labels)
    out.loss.backward()
    optimizer.step()
    disable_cdwb(model)
    model.save_pretrained("./exported-dense-model")
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import math
import time
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterator, Literal, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast

import cdwb.hf_patch as _hf_patch
from cdwb.hf_patch import CDWBPackedContext
from cdwb.hooks import CDWBContext, _infer_head_counts, _infer_head_dim, get_decoder_layers
from cdwb.kernels.sparse_flash_bwd import KVStorageMode
from cdwb.lora import LoRALinear
from cdwb.packed_ops import cdwb_selective_ce_loss
from cdwb.selection import (
    _reverse_depth_weights,
    build_nested_causal_cone,
    select_active_set,
    select_head_tail_window_mask,
    select_local_window_mask,
    select_stopgrad_mask,
)

__all__ = [
    "CDWBConfig",
    "CDWBModelInfo",
    "CDWBRuntimeStats",
    "CDWBStepSpec",
    "CDWBStepStats",
    "SelectorMode",
    "cdwb_context",
    "cdwb_step_context",
    "clear_cdwb_mask_cache",
    "compute_selective_causal_lm_loss",
    "disable_cdwb",
    "enable_cdwb",
    "extract_supervised_positions",
    "get_cdwb_config",
    "get_cdwb_stats",
    "harvest_anchor_mass",
    "inspect_model_for_cdwb",
    "is_cdwb_enabled",
    "select_cdwb_active_masks",
]

AdapterMode = Literal["full_ft", "cdwb_lora", "peft_lora", "frozen"]
SelectorMode = Literal["attention", "head_tail", "local", "stopgrad"]
_SUPPORTED_ARCH_HINT = "Qwen2, Qwen3, Llama, or Mistral decoder-only CausalLM"


@dataclass
class CDWBConfig:
    """Configuration for drop-in Causal Decision-Window Backprop (CDWB).

    Attributes:
        budget_ratio: Mean target active-token fraction `rho = mean_l(|U_l| / T)` in `(0, 1]`.
        nested: If True (recommended), allocate per-layer top-down nested causal cones
            `S <= U_{L-1} <= ... <= U_0` via `build_nested_causal_cone`. If False, use a shared
            per-sequence active mask `U >= S`.
        cached_activations: Cache active-token attention outputs (`o[U_q]`, `lse[U_q]`) or
            packed-`U` op activations during forward so dense `O(T^2)` attention is never
            recomputed in backward.
        ckpt_active: Use CDWB's layer-level active-token checkpointing (`u_checkpointing=True`),
            storing only `[B, |U_l|, hidden_size]` layer inputs and rematerializing active slices
            of norms/QKV/MLP during backward. Replaces HuggingFace full-layer checkpointing.
        min_seq_len: Sequences shorter than `min_seq_len` automatically fall back to dense
            forward/backward (selection overhead is not amortized on short inputs).
        fallback_dense_when_high_supervision: Fall back to dense when the supervised token fraction
            `|S| / T` strictly exceeds this threshold (default `0.45`).
        kv_storage: Storage mode for inactive KV tensors used by sparse-KV attention backward:
            `"resident_fp8"` (default), `"exact"`, or `"stream_cpu"`.
        backend: Kernel backend (`"auto"`, `"triton"`, or `"ref"`).
        window_size: Local causal window radius around `S` when `nested=False`.
        num_hops: Number of attention expansion hops when `nested=False` (1 or 2+).
        depth_power: Reverse-depth layer weighting exponent `p` in `w_l ~ ((l + 1) / L)^p`.
        cache_masks: Reuse selected active masks across epochs for identical `(input_ids, pos_s)`.
        max_mask_cache_entries: Maximum LRU entries retained when `cache_masks=True`.
        ignore_index: Label ignore index for causal LM supervision extraction (default `-100`).
        selective_lm_head: When `labels`/`shift_labels` are supplied, project `lm_head` strictly on
            supervised positions `S` instead of materializing `[B, T, V]` logits.
        fallback_on_padded: If True, gracefully fall back to dense on padded `attention_mask` or
            non-monotonic `position_ids`; if False, raise `ValueError`.
        fallback_on_multi_batch: If True, gracefully fall back to dense when `batch_size != 1`;
            if False, raise `ValueError`.
        fwd_chunk_size: Optional token chunk size forwarded to `CDWBPackedContext` when supported
            (caps 32K-64K forward peak VRAM).
        selector: Token selection strategy: `"attention"` (default, 1-hop incoming attention mass
            from `S`), `"head_tail"` (zero-pass 50/50 prompt head + recency tail window),
            `"local"` (zero-pass recency tail window), or `"stopgrad"` (`U = S` prefix stop-grad).
        online_select: If True (with `selector="attention"` and `ckpt_active=True`), harvest 1-hop
            attention mass inside the single training forward pass (`online_select_ratio`) instead
            of running a separate two-pass selection forward.
    """

    budget_ratio: float = 0.20
    nested: bool = True
    cached_activations: bool = True
    ckpt_active: bool = True
    min_seq_len: int = 2048
    fallback_dense_when_high_supervision: float = 0.45
    kv_storage: KVStorageMode = "resident_fp8"
    backend: str = "auto"
    window_size: int = 32
    num_hops: int = 1
    depth_power: float = 1.0
    cache_masks: bool = False
    max_mask_cache_entries: int = 4096
    ignore_index: int = -100
    selective_lm_head: bool = True
    lm_head_chunk_size: int = 512
    fallback_on_padded: bool = True
    fallback_on_multi_batch: bool = True
    fwd_chunk_size: Optional[int] = None
    selector: SelectorMode = "attention"
    online_select: bool = False

    def __post_init__(self) -> None:
        if not (0.0 < float(self.budget_ratio) <= 1.0):
            raise ValueError(f"budget_ratio must be in (0, 1], got {self.budget_ratio!r}.")
        if int(self.min_seq_len) < 0:
            raise ValueError(f"min_seq_len must be non-negative, got {self.min_seq_len!r}.")
        if not (0.0 < float(self.fallback_dense_when_high_supervision) <= 1.0):
            raise ValueError(
                "fallback_dense_when_high_supervision must be in (0, 1], "
                f"got {self.fallback_dense_when_high_supervision!r}."
            )
        if self.kv_storage not in ("exact", "resident_fp8", "stream_cpu"):
            raise ValueError(
                f"Unknown kv_storage={self.kv_storage!r}; expected 'exact', 'resident_fp8', or 'stream_cpu'."
            )
        if self.backend not in ("auto", "triton", "ref"):
            raise ValueError(f"Unknown backend={self.backend!r}; expected 'auto', 'triton', or 'ref'.")
        if self.selector not in ("attention", "head_tail", "local", "stopgrad"):
            raise ValueError(
                f"Unknown selector={self.selector!r}; expected 'attention', 'head_tail', 'local', or 'stopgrad'."
            )
        if self.online_select and not self.ckpt_active:
            raise ValueError("online_select=True requires ckpt_active=True.")
        if int(self.window_size) < 0:
            raise ValueError(f"window_size must be non-negative, got {self.window_size!r}.")
        if int(self.num_hops) < 1:
            raise ValueError(f"num_hops must be >= 1, got {self.num_hops!r}.")
        if float(self.depth_power) < 0.0:
            raise ValueError(f"depth_power must be non-negative, got {self.depth_power!r}.")
        if int(self.max_mask_cache_entries) < 0:
            raise ValueError(
                f"max_mask_cache_entries must be non-negative, got {self.max_mask_cache_entries!r}."
            )
        if int(self.lm_head_chunk_size) < 0:
            raise ValueError(f"lm_head_chunk_size must be non-negative, got {self.lm_head_chunk_size!r}.")
        if self.fwd_chunk_size is not None and int(self.fwd_chunk_size) <= 0:
            raise ValueError(f"fwd_chunk_size must be positive or None, got {self.fwd_chunk_size!r}.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CDWBModelInfo:
    """Architecture introspection summary produced by `inspect_model_for_cdwb`."""

    model_type: str
    num_layers: int
    hidden_size: Optional[int]
    num_attention_heads: Optional[int]
    num_key_value_heads: Optional[int]
    head_dim: Optional[int]
    has_qk_norm: bool
    adapter_mode: AdapterMode
    trainable_params: int
    total_params: int
    is_peft_wrapped: bool
    base_lm: nn.Module = field(repr=False)


@dataclass
class CDWBStepStats:
    """Per-step telemetry recorded after each forward pass through a CDWB-enabled model."""

    used_cdwb: bool
    fallback_reason: Optional[str]
    seq_len: int
    batch_size: int
    num_supervised: int
    supervision_ratio: float
    active_ratio: float
    mask_cache_hit: bool = False
    selection_ms: float = 0.0
    peak_vram_gb: Optional[float] = None


@dataclass
class CDWBRuntimeStats:
    """Cumulative runtime statistics for a CDWB-enabled model."""

    steps_total: int = 0
    steps_cdwb: int = 0
    steps_fallback: int = 0
    mask_cache_hits: int = 0
    last_step: Optional[CDWBStepStats] = None
    fallback_counts: dict[str, int] = field(default_factory=dict)

    @property
    def fallback_rate(self) -> float:
        return (self.steps_fallback / self.steps_total) if self.steps_total > 0 else 0.0

    def record(self, step: CDWBStepStats) -> None:
        self.steps_total += 1
        if step.used_cdwb:
            self.steps_cdwb += 1
        else:
            self.steps_fallback += 1
            reason = step.fallback_reason or "unknown"
            self.fallback_counts[reason] = self.fallback_counts.get(reason, 0) + 1
        if step.mask_cache_hit:
            self.mask_cache_hits += 1
        self.last_step = step


@dataclass
class CDWBStepSpec:
    """Optional per-step supervision or precomputed mask override (used by RL / custom loops)."""

    pos_s: Optional[torch.Tensor] = None
    supervised_mask: Optional[torch.Tensor] = None
    active_mask: Optional[torch.Tensor] = None
    active_mask_per_layer: Optional[torch.Tensor] = None
    return_full_logits: bool = False


class _CDWBModelHandle:
    """Internal non-intrusive controller kept in a WeakKeyDictionary (zero model state pollution)."""

    def __init__(
        self,
        user_model: nn.Module,
        target_mod: nn.Module,
        info: CDWBModelInfo,
        config: CDWBConfig,
        had_instance_forward: bool,
        orig_forward_attr: Any,
        orig_bound_forward: Callable[..., Any],
    ) -> None:
        self.user_model_ref = weakref.ref(user_model)
        self.target_mod = target_mod
        self.info = info
        self.config = config
        self.had_instance_forward = had_instance_forward
        self.orig_forward_attr = orig_forward_attr
        self.orig_bound_forward = orig_bound_forward
        self.stats = CDWBRuntimeStats()
        self.mask_cache: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()
        self.step_spec_stack: list[CDWBStepSpec] = []


_CDWB_HANDLES: weakref.WeakKeyDictionary[nn.Module, _CDWBModelHandle] = weakref.WeakKeyDictionary()
_TARGET_TO_HANDLE: weakref.WeakKeyDictionary[nn.Module, _CDWBModelHandle] = weakref.WeakKeyDictionary()


# ======================================================================================
# Architecture Introspection & PEFT/Wrapper Unwrapping
# ======================================================================================


def _is_peft_model(model: nn.Module) -> bool:
    return hasattr(model, "peft_config") and (
        callable(getattr(model, "get_base_model", None))
        or hasattr(getattr(model, "base_model", None), "model")
    )


def _has_peft_lora_modules(model: nn.Module) -> bool:
    for mod in model.modules():
        if hasattr(mod, "base_layer") and hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            return True
    return False


def _unwrap_model(model: nn.Module) -> tuple[nn.Module, bool]:
    """Unwrap DDP/DataParallel and PEFT wrappers to locate the underlying CausalLM module."""
    cur = model
    is_peft = False
    for _ in range(8):
        if hasattr(cur, "module") and isinstance(getattr(cur, "module"), nn.Module):
            cur = getattr(cur, "module")
            continue
        if _is_peft_model(cur):
            is_peft = True
            get_base = getattr(cur, "get_base_model", None)
            if callable(get_base):
                nxt = get_base()
                if isinstance(nxt, nn.Module) and nxt is not cur:
                    cur = nxt
                    continue
            base_m = getattr(cur, "base_model", None)
            inner = getattr(base_m, "model", None) if base_m is not None else None
            if isinstance(inner, nn.Module) and inner is not cur:
                cur = inner
                continue
        break
    return cur, is_peft


def _get_backbone_and_lm_head(base_lm: nn.Module) -> tuple[nn.Module, Optional[nn.Module]]:
    """Return `(backbone, lm_head)` for a HuggingFace CausalLM."""
    backbone = getattr(base_lm, "model", None)
    if not isinstance(backbone, nn.Module):
        candidate = getattr(base_lm, "base_model", None)
        if isinstance(candidate, nn.Module) and candidate is not base_lm:
            backbone = candidate
        else:
            backbone = base_lm
    lm_head: Optional[nn.Module] = None
    get_out = getattr(base_lm, "get_output_embeddings", None)
    if callable(get_out):
        out_emb = get_out()
        if isinstance(out_emb, nn.Module):
            lm_head = out_emb
    if lm_head is None:
        cand_head = getattr(base_lm, "lm_head", None)
        if isinstance(cand_head, nn.Module):
            lm_head = cand_head
    return backbone, lm_head


def inspect_model_for_cdwb(model: nn.Module) -> CDWBModelInfo:
    """Validate that `model` is compatible with CDWB and return an architecture summary.

    Raises:
        TypeError: If `model` is not an `nn.Module`.
        ValueError / NotImplementedError: With actionable remediation steps if the architecture
            or attention configuration is incompatible (e.g., unsupported layer layout, non-zero
            `attention_dropout`, or active `sliding_window`).
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"enable_cdwb expects a torch.nn.Module, got {type(model).__name__}.")

    base_lm, is_peft = _unwrap_model(model)
    cfg = getattr(base_lm, "config", None)
    if getattr(cfg, "is_encoder_decoder", False):
        raise ValueError(
            f"Model {type(base_lm).__name__} is an encoder-decoder model; CDWB supports "
            f"causal decoder-only models ({_SUPPORTED_ARCH_HINT})."
        )

    try:
        layers = get_decoder_layers(base_lm)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported architecture {type(base_lm).__name__}: could not locate decoder layers. "
            f"CDWB supports {_SUPPORTED_ARCH_HINT} (exposing `model.layers` or `layers`)."
        ) from exc

    num_layers = len(layers)
    if num_layers == 0:
        raise ValueError(f"Model {type(base_lm).__name__} has 0 decoder layers.")

    for l_idx, layer in enumerate(layers):
        for attr in ("input_layernorm", "self_attn", "post_attention_layernorm", "mlp"):
            if getattr(layer, attr, None) is None:
                raise NotImplementedError(
                    f"Decoder layer {l_idx} ({type(layer).__name__}) is missing `{attr}`. "
                    f"CDWB requires standard pre-LN decoder layers ({_SUPPORTED_ARCH_HINT})."
                )
        attn = layer.self_attn
        for proj_attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if getattr(attn, proj_attr, None) is None:
                raise NotImplementedError(
                    f"Layer {l_idx}.self_attn ({type(attn).__name__}) is missing `{proj_attr}`. "
                    f"Fused QKV projections are not yet supported; use {_SUPPORTED_ARCH_HINT}."
                )
        sw = getattr(attn, "sliding_window", None)
        if sw is None:
            attn_cfg = getattr(attn, "config", None) or cfg
            if attn_cfg is not None and getattr(attn_cfg, "use_sliding_window", True) is not False:
                sw = getattr(attn_cfg, "sliding_window", None)
        if sw is not None:
            raise ValueError(
                f"Layer {l_idx} has sliding_window={sw}, which is not supported by CDWB. "
                "Set `model.config.sliding_window = None` (and clear layer sliding_window) "
                "before calling `enable_cdwb`."
            )
        attn_drop = float(
            getattr(attn, "attention_dropout", None)
            or getattr(getattr(attn, "config", None) or cfg, "attention_dropout", 0.0)
            or 0.0
        )
        if attn_drop != 0.0:
            raise ValueError(
                f"Layer {l_idx} has attention_dropout={attn_drop}, but CDWB requires "
                "`attention_dropout == 0.0`. Disable attention dropout before calling `enable_cdwb`."
            )

    layer0_attn = layers[0].self_attn
    has_qk_norm = isinstance(getattr(layer0_attn, "q_norm", None), nn.Module) or isinstance(
        getattr(layer0_attn, "k_norm", None), nn.Module
    )
    head_dim: Optional[int] = None
    num_q_heads: Optional[int] = None
    num_kv_heads: Optional[int] = None
    try:
        head_dim = _infer_head_dim(base_lm, layer0_attn)
        num_q_heads, num_kv_heads = _infer_head_counts(base_lm, layer0_attn, head_dim)
    except Exception:
        pass

    total_params = sum(int(p.numel()) for p in model.parameters())
    trainable_params = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)

    has_cdwb_lora = any(isinstance(m, LoRALinear) for m in model.modules())
    has_peft_lora = is_peft or _has_peft_lora_modules(model)
    if has_cdwb_lora:
        adapter_mode: AdapterMode = "cdwb_lora"
    elif has_peft_lora:
        adapter_mode = "peft_lora"
    elif trainable_params > 0:
        adapter_mode = "full_ft"
    else:
        adapter_mode = "frozen"

    model_type = str(getattr(cfg, "model_type", type(base_lm).__name__))
    hidden_size = getattr(cfg, "hidden_size", None)
    return CDWBModelInfo(
        model_type=model_type,
        num_layers=num_layers,
        hidden_size=int(hidden_size) if hidden_size is not None else None,
        num_attention_heads=num_q_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        has_qk_norm=has_qk_norm,
        adapter_mode=adapter_mode,
        trainable_params=trainable_params,
        total_params=total_params,
        is_peft_wrapped=is_peft,
        base_lm=base_lm,
    )


# ======================================================================================
# Causal Label Shift Alignment & Selective LM Head Loss
# ======================================================================================


def extract_supervised_positions(
    labels: Optional[torch.Tensor] = None,
    *,
    shift_labels: Optional[torch.Tensor] = None,
    supervised_mask: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Extract sorted unique 1D supervised hidden-state positions `pos_s` and aligned `shift_labels`.

    Follows HuggingFace `ForCausalLMLoss` exact shift semantics:
      - When `labels` (`[1, T]` or `[T]`) is provided (and `shift_labels is None`),
        hidden state at position `t` predicts `labels[..., t + 1]`, and position `T - 1`
        has target `ignore_index`. Thus `labels[..., 0]` is never supervised and `pos_s`
        lies strictly in `[0, T - 2]`.
      - When `shift_labels` (`[1, T]` or `[T]`) is provided, it is already aligned to hidden
        states: position `t` predicts `shift_labels[..., t]`, with `pos_s` in `[0, T - 1]`.
      - When `supervised_mask` (`[1, T]` or `[T]` bool) is provided, True marks supervised
        hidden-state positions `pos_s` directly.

    Returns:
        `(pos_s, aligned_shift_labels)` where `pos_s` is a sorted unique 1D `LongTensor`
        and `aligned_shift_labels` is `[1, T]` (or `None` when only `supervised_mask` was passed).
    """
    if shift_labels is not None:
        sl = shift_labels.detach()
        if sl.ndim == 1:
            sl = sl.unsqueeze(0)
        if sl.ndim != 2 or sl.shape[0] != 1:
            raise ValueError(
                f"extract_supervised_positions expects batch_size=1 shift_labels [1, T] or [T], "
                f"got {tuple(shift_labels.shape)}."
            )
        if seq_len is not None and sl.shape[1] != seq_len:
            raise ValueError(
                f"shift_labels length {sl.shape[1]} does not match seq_len={seq_len}."
            )
        pos_s = torch.nonzero(sl[0] != ignore_index, as_tuple=False).squeeze(-1).to(dtype=torch.long)
        return pos_s, sl

    if labels is not None:
        lbl = labels.detach()
        if lbl.ndim == 1:
            lbl = lbl.unsqueeze(0)
        if lbl.ndim != 2 or lbl.shape[0] != 1:
            raise ValueError(
                f"extract_supervised_positions expects batch_size=1 labels [1, T] or [T], "
                f"got {tuple(labels.shape)}."
            )
        if seq_len is not None and lbl.shape[1] != seq_len:
            raise ValueError(f"labels length {lbl.shape[1]} does not match seq_len={seq_len}.")
        # Match transformers.loss.loss_utils.ForCausalLMLoss:
        # shift so hidden_states[:, t] predicts labels[:, t + 1]; position T - 1 -> ignore_index.
        shifted = F.pad(lbl, (0, 1), value=ignore_index)[:, 1:].contiguous()
        pos_s = torch.nonzero(shifted[0] != ignore_index, as_tuple=False).squeeze(-1).to(dtype=torch.long)
        return pos_s, shifted

    if supervised_mask is not None:
        m = supervised_mask.detach().to(dtype=torch.bool)
        if m.ndim == 2:
            if m.shape[0] != 1:
                raise ValueError(
                    f"extract_supervised_positions expects batch_size=1 supervised_mask, "
                    f"got {tuple(supervised_mask.shape)}."
                )
            m = m.squeeze(0)
        if m.ndim != 1:
            raise ValueError(f"supervised_mask must be 1D [T] or 2D [1, T], got {tuple(supervised_mask.shape)}.")
        if seq_len is not None and m.shape[0] != seq_len:
            raise ValueError(f"supervised_mask length {m.shape[0]} does not match seq_len={seq_len}.")
        pos_s = torch.nonzero(m, as_tuple=False).squeeze(-1).to(dtype=torch.long)
        return pos_s, None

    raise ValueError("Provide at least one of `labels`, `shift_labels`, or `supervised_mask`.")


def compute_selective_causal_lm_loss(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    shift_labels: torch.Tensor,
    pos_s: torch.Tensor,
    *,
    ignore_index: int = -100,
    num_items_in_batch: Optional[Union[int, torch.Tensor]] = None,
    chunk_size: Optional[int] = 512,
    use_liger: bool = False,
) -> torch.Tensor:
    """Compute exact shifted CausalLM cross-entropy strictly on `pos_s` without `[B, T, V]`
    or full `[B, |S|, V]` FP32 logit materialization.

    Numerically matches HuggingFace `ForCausalLMLoss` / `fixed_cross_entropy`, including
    `num_items_in_batch` gradient-accumulation normalization.
    """
    pos = pos_s.to(device=hidden_states.device, dtype=torch.long)
    if pos.numel() == 0:
        return hidden_states.sum() * 0.0

    targets_dev = shift_labels.to(device=hidden_states.device)
    t_s = targets_dev.index_select(1, pos)  # [B, |S|]
    valid_count = int((t_s != ignore_index).sum().item())
    if valid_count == 0:
        return hidden_states.sum() * 0.0

    eff_chunk = int(chunk_size) if (chunk_size is not None and int(chunk_size) > 0) else None

    # Fast, zero-spike chunked linear-CE path for standard nn.Linear lm_head (Qwen/Llama/Mistral).
    if isinstance(lm_head, nn.Linear) and (eff_chunk is not None or use_liger):
        sig_params = inspect.signature(cdwb_selective_ce_loss).parameters
        if "chunk_size" in sig_params:
            mean_loss = cdwb_selective_ce_loss(
                hidden_states,
                lm_head.weight,
                targets_dev,
                pos,
                lm_head_bias=lm_head.bias,
                ignore_index=ignore_index,
                chunk_size=eff_chunk,
                use_liger=use_liger,
            )
            if num_items_in_batch is not None:
                denom = (
                    num_items_in_batch.to(device=mean_loss.device, dtype=mean_loss.dtype)
                    if torch.is_tensor(num_items_in_batch)
                    else float(num_items_in_batch)
                )
                return mean_loss * (float(valid_count) / denom)
            return mean_loss

    h_s = hidden_states.index_select(1, pos)  # [B, |S|, D]

    # Support nn.Linear, LoRALinear, or PEFT ModulesToSaveWrapper cleanly via lm_head(h_s).
    dev_type = h_s.device.type
    if not torch.is_autocast_enabled(dev_type):
        head_weight = getattr(lm_head, "weight", None)
        if isinstance(head_weight, torch.Tensor) and head_weight.dtype != h_s.dtype:
            h_s = h_s.to(dtype=head_weight.dtype)

    n_s = int(pos.numel())
    if eff_chunk is not None and n_s > eff_chunk:
        from torch.utils.checkpoint import checkpoint as _torch_ckpt

        def _chunk_ce_sum(h_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
            logits_c = lm_head(h_c).float()
            return F.cross_entropy(
                logits_c.reshape(-1, logits_c.shape[-1]),
                t_c.reshape(-1),
                ignore_index=ignore_index,
                reduction="sum",
            )

        loss_sum = torch.zeros((), dtype=torch.float32, device=h_s.device)
        for start in range(0, n_s, eff_chunk):
            end = min(n_s, start + eff_chunk)
            h_c = h_s[:, start:end, :]
            t_c = t_s[:, start:end]
            if torch.is_grad_enabled() and h_c.requires_grad:
                loss_sum = loss_sum + _torch_ckpt(_chunk_ce_sum, h_c, t_c, use_reentrant=False)
            else:
                loss_sum = loss_sum + _chunk_ce_sum(h_c, t_c)

        denom = (
            num_items_in_batch.to(device=loss_sum.device, dtype=loss_sum.dtype)
            if torch.is_tensor(num_items_in_batch)
            else float(num_items_in_batch)
            if num_items_in_batch is not None
            else float(valid_count)
        )
        return loss_sum / denom

    logits_s = lm_head(h_s).float()  # [B, |S|, V]
    vocab_size = logits_s.shape[-1]
    reduction = "sum" if num_items_in_batch is not None else "mean"
    loss = F.cross_entropy(
        logits_s.reshape(-1, vocab_size),
        t_s.reshape(-1),
        ignore_index=ignore_index,
        reduction=reduction,
    )
    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=loss.device, dtype=loss.dtype)
            if torch.is_tensor(num_items_in_batch)
            else float(num_items_in_batch)
        )
        loss = loss / denom
    return loss


# ======================================================================================
# Streaming Zero-Cache Anchor-Mass Harvest & Active-Set Construction
# ======================================================================================


@torch.no_grad()
def harvest_anchor_mass(
    model: nn.Module,
    input_ids: torch.Tensor,
    pos_s: torch.Tensor,
    *,
    backend: str = "auto",
) -> torch.Tensor:
    """Harvest per-layer 1-hop incoming attention mass `[L, T]` from `pos_s` with zero QK cache.

    Delegates to `cdwb.hf_patch.harvest_anchor_mass_streaming` when available, otherwise runs
    the zero-cache streaming scoring-harvest attention adapter on the backbone (skipping the
    unused `lm_head` projection), with a public fallback to `harvest_model_anchor_mass`.
    """
    base_lm, _ = _unwrap_model(model)

    # 1. Prefer public streaming harvester in cdwb.hf_patch when available.
    streaming_fn = getattr(_hf_patch, "harvest_anchor_mass_streaming", None)
    if callable(streaming_fn):
        return streaming_fn(base_lm, input_ids, pos_s, backend=backend)

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"harvest_anchor_mass expects input_ids [1, T], got {tuple(input_ids.shape)}.")

    seq_len = int(input_ids.shape[1])
    device = input_ids.device
    layers = get_decoder_layers(base_lm)
    num_layers = len(layers)

    s_cpu = pos_s.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    s_cpu = torch.unique(s_cpu[(s_cpu >= 0) & (s_cpu < seq_len)], sorted=True)
    if s_cpu.numel() == 0 or seq_len == 0:
        return torch.zeros((num_layers, seq_len), dtype=torch.float32, device=device)

    # 2. Fast streaming zero-cache backbone harvest using hf_patch's scoring-harvest attention adapter.
    attn_name = getattr(_hf_patch, "_CDWB_SCORING_HARVEST_ATTN_NAME", None)
    attn_fn = getattr(_hf_patch, "_cdwb_scoring_harvest_attn_forward", None)
    get_stacks = getattr(_hf_patch, "_get_scoring_ctx_stacks", None)
    body, _ = _get_backbone_and_lm_head(base_lm)

    if attn_name is not None and callable(attn_fn) and callable(get_stacks) and body is not base_lm:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        s_max_pos = int(s_cpu[-1].item())
        s_dev = s_cpu.to(device=device, dtype=torch.long)
        layer_weights = _reverse_depth_weights(num_layers, 1.0, device)
        layer_weights_list = [float(x) for x in layer_weights.detach().cpu().tolist()]
        per_layer_unweighted = torch.zeros((num_layers, seq_len), dtype=torch.float32, device=device)
        per_layer_weighted = torch.zeros((num_layers, seq_len), dtype=torch.float32, device=device)
        cached_qk: list[Any] = [None] * num_layers
        qk_cache_bytes_box = [0]

        if attn_name not in ALL_ATTENTION_FUNCTIONS:
            ALL_ATTENTION_FUNCTIONS[attn_name] = attn_fn

        saved_cfgs: list[tuple[Any, Any]] = []
        pushed_ids: list[int] = []
        scoring_stacks = get_stacks()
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
                    attn_clone._attn_implementation = attn_name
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

        return per_layer_unweighted

    # 3. Public fallback via harvest_model_anchor_mass (depth_power=0 -> uniform per-layer mass).
    _, per_layer_mass = _hf_patch.harvest_model_anchor_mass(
        base_lm,
        input_ids,
        s_cpu.to(device=device, dtype=torch.long),
        depth_power=0.0,
        backend=backend,
    )
    return per_layer_mass


@torch.no_grad()
def select_cdwb_active_masks(
    model: nn.Module,
    input_ids: torch.Tensor,
    pos_s: torch.Tensor,
    config: CDWBConfig,
) -> tuple[torch.Tensor, float]:
    """Select either nested `[L, T]` or shared `[T]` active-token bool mask(s) and return `(mask, rho)`."""
    base_lm, _ = _unwrap_model(model)
    seq_len = int(input_ids.shape[1])
    device = input_ids.device

    if config.selector == "stopgrad":
        mask = select_stopgrad_mask(seq_len, pos_s, device=device)
        rho = float(mask.float().mean().item()) if seq_len > 0 else 0.0
        return mask, rho
    if config.selector == "local":
        mask = select_local_window_mask(seq_len, pos_s, target_ratio=config.budget_ratio, device=device)
        rho = float(mask.float().mean().item()) if seq_len > 0 else 0.0
        return mask, rho
    if config.selector == "head_tail":
        mask = select_head_tail_window_mask(seq_len, pos_s, target_ratio=config.budget_ratio, device=device)
        rho = float(mask.float().mean().item()) if seq_len > 0 else 0.0
        return mask, rho

    num_layers = len(get_decoder_layers(base_lm))

    if config.nested:
        per_layer_mass = harvest_anchor_mass(base_lm, input_ids, pos_s, backend=config.backend)
        layer_weights = _reverse_depth_weights(num_layers, config.depth_power, device)
        cone = build_nested_causal_cone(
            per_layer_mass,
            pos_s,
            target_ratio=config.budget_ratio,
            layer_weights=layer_weights,
        )
        rho = float(cone.float().mean().item()) if seq_len > 0 else 0.0
        return cone, rho

    if config.num_hops > 1:
        res = _hf_patch.select_active_set_fast(
            base_lm,
            input_ids,
            pos_s,
            window_size=config.window_size,
            target_ratio=config.budget_ratio,
            num_hops=config.num_hops,
            depth_power=config.depth_power,
            mode="cdwb",
            backend=config.backend,
        )
        return res.active_mask, float(res.active_ratio)

    per_layer_mass = harvest_anchor_mass(base_lm, input_ids, pos_s, backend=config.backend)
    layer_weights = _reverse_depth_weights(num_layers, config.depth_power, device)
    weighted = per_layer_mass * layer_weights.view(num_layers, 1)
    total_w = weighted.sum(dim=0)

    def _mass_fn(
        _q_idx: torch.Tensor,
        _qw: Optional[torch.Tensor],
        _pl_qw: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return total_w, weighted

    res = select_active_set(
        seq_len=seq_len,
        decision_indices=pos_s,
        attn_weights=None,
        window_size=config.window_size,
        target_ratio=config.budget_ratio,
        num_hops=1,
        depth_power=config.depth_power,
        mode="cdwb",
        mass_query_fn=_mass_fn,
    )
    return res.active_mask, float(res.active_ratio)


# ======================================================================================
# Helpers for Forward Wrapping, Cache Keys, and Telemetry
# ======================================================================================


def _extract_call_args(
    orig_forward: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    all_args: dict[str, Any] = {}
    try:
        sig = inspect.signature(orig_forward)
        bound = sig.bind_partial(*args, **kwargs)
        for name, param in sig.parameters.items():
            if name not in bound.arguments:
                continue
            val = bound.arguments[name]
            if param.kind == inspect.Parameter.VAR_KEYWORD and isinstance(val, dict):
                all_args.update(val)
            else:
                all_args[name] = val
    except Exception:
        all_args = dict(kwargs)
    for k, v in kwargs.items():
        all_args.setdefault(k, v)
    return all_args


def _has_non_empty_cache(call_args: dict[str, Any]) -> bool:
    if call_args.get("use_cache", False) is True:
        return True
    for key in ("past_key_values", "cache"):
        obj = call_args.get(key, None)
        if obj is None:
            continue
        if hasattr(obj, "get_seq_length"):
            try:
                if int(obj.get_seq_length()) > 0:
                    return True
            except Exception:
                return True
        elif isinstance(obj, (tuple, list)):
            if len(obj) > 0:
                return True
        else:
            return True
    return False


def _is_unpadded_attention_mask(attention_mask: Any) -> bool:
    if attention_mask is None:
        return True
    if not isinstance(attention_mask, torch.Tensor):
        return False
    if attention_mask.ndim != 2:
        return False
    return bool((attention_mask != 0).all().item())


def _is_standard_position_ids(position_ids: Any) -> bool:
    if position_ids is None:
        return True
    if not isinstance(position_ids, torch.Tensor):
        return False
    if position_ids.ndim != 2 or position_ids.shape[1] == 0:
        return True
    expected = torch.arange(position_ids.shape[1], device=position_ids.device, dtype=position_ids.dtype)
    return bool((position_ids == expected.unsqueeze(0)).all().item())


def _make_mask_cache_key(
    input_ids: torch.Tensor,
    pos_s: torch.Tensor,
    config: CDWBConfig,
) -> tuple[Any, ...]:
    h = hashlib.blake2b(digest_size=16)
    h.update(input_ids.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy().tobytes())
    h.update(b"|")
    h.update(pos_s.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy().tobytes())
    return (
        int(input_ids.shape[1]),
        str(config.selector),
        float(config.budget_ratio),
        bool(config.nested),
        int(config.window_size),
        int(config.num_hops),
        float(config.depth_power),
        h.digest(),
    )


def _current_peak_vram_gb(device: torch.device) -> Optional[float]:
    if device.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(device)) / float(1024**3)
    return None


def _build_packed_context(
    base_lm: nn.Module,
    *,
    active_mask: Optional[torch.Tensor],
    active_mask_per_layer: Optional[torch.Tensor],
    pos_s: torch.Tensor,
    config: CDWBConfig,
) -> Union[CDWBPackedContext, CDWBContext]:
    use_u_ckpt = bool(config.ckpt_active)
    has_hf_ckpt = bool(
        getattr(base_lm, "is_activation_checkpointing", None)
        if hasattr(base_lm, "is_activation_checkpointing")
        else getattr(base_lm, "is_gradient_checkpointing", False)
    )
    if (not use_u_ckpt) and has_hf_ckpt:
        raise ValueError(
            "HuggingFace gradient_checkpointing is enabled while CDWBConfig.ckpt_active=False. "
            "Set `CDWBConfig(ckpt_active=True)` so CDWB's active-token checkpointing replaces "
            "full-layer gradient checkpointing."
        )

    if not config.ckpt_active and not config.cached_activations:
        return CDWBContext(
            base_lm,
            active_mask=active_mask,
            active_mask_per_layer=active_mask_per_layer,
        )

    ctx_kwargs: dict[str, Any] = {
        "active_mask": active_mask,
        "active_mask_per_layer": active_mask_per_layer,
        "pos_s": pos_s,
        "kv_storage": config.kv_storage,
        "backend": config.backend,
        "u_checkpointing": use_u_ckpt,
    }
    # Forward-compatible support for optional CDWBPackedContext kwargs (e.g. fwd_chunk_size, recompute_o_active, online_select_ratio).
    sig_params = inspect.signature(CDWBPackedContext.__init__).parameters
    if config.fwd_chunk_size is not None and "fwd_chunk_size" in sig_params:
        ctx_kwargs["fwd_chunk_size"] = int(config.fwd_chunk_size)
    if use_u_ckpt and (not config.cached_activations) and "recompute_o_active" in sig_params:
        ctx_kwargs["recompute_o_active"] = True
    if (
        config.online_select
        and config.selector == "attention"
        and active_mask is None
        and active_mask_per_layer is None
        and "online_select_ratio" in sig_params
    ):
        ctx_kwargs["online_select_ratio"] = float(config.budget_ratio)
        if "online_nested" in sig_params:
            ctx_kwargs["online_nested"] = bool(config.nested)
        if "online_depth_power" in sig_params:
            ctx_kwargs["online_depth_power"] = float(config.depth_power)
        if "online_window_size" in sig_params:
            ctx_kwargs["online_window_size"] = int(config.window_size)

    return CDWBPackedContext(base_lm, **ctx_kwargs)


# ======================================================================================
# Public Lifecycle API: enable_cdwb / disable_cdwb / cdwb_context
# ======================================================================================


def _resolve_handle(model: nn.Module) -> Optional[_CDWBModelHandle]:
    handle = _CDWB_HANDLES.get(model)
    if handle is not None:
        return handle
    handle = _TARGET_TO_HANDLE.get(model)
    if handle is not None:
        return handle
    base_lm, _ = _unwrap_model(model)
    return _TARGET_TO_HANDLE.get(base_lm)


def is_cdwb_enabled(model: nn.Module) -> bool:
    """Return True iff CDWB is currently enabled on `model`."""
    return _resolve_handle(model) is not None


def get_cdwb_config(model: nn.Module) -> Optional[CDWBConfig]:
    """Return the active `CDWBConfig` for `model`, or `None` if CDWB is not enabled."""
    handle = _resolve_handle(model)
    return handle.config if handle is not None else None


def get_cdwb_stats(model: nn.Module) -> Optional[CDWBRuntimeStats]:
    """Return cumulative and last-step `CDWBRuntimeStats` for `model`, or `None` if disabled."""
    handle = _resolve_handle(model)
    return handle.stats if handle is not None else None


def clear_cdwb_mask_cache(model: nn.Module) -> int:
    """Clear any cached active-token masks for `model` and return the number evicted."""
    handle = _resolve_handle(model)
    if handle is None:
        return 0
    count = len(handle.mask_cache)
    handle.mask_cache.clear()
    return count


@contextmanager
def cdwb_step_context(
    model: nn.Module,
    *,
    pos_s: Optional[torch.Tensor] = None,
    supervised_mask: Optional[torch.Tensor] = None,
    active_mask: Optional[torch.Tensor] = None,
    active_mask_per_layer: Optional[torch.Tensor] = None,
    return_full_logits: bool = False,
) -> Iterator[None]:
    """Supply explicit supervision positions or precomputed masks for the next forward pass(es).

    Useful for RL (GRPO/PPO/verl) or custom training loops where `labels` are not passed directly
    into `model(...)`.
    """
    handle = _resolve_handle(model)
    if handle is None:
        raise RuntimeError("CDWB is not enabled on this model; call `enable_cdwb(model, config)` first.")
    spec = CDWBStepSpec(
        pos_s=pos_s,
        supervised_mask=supervised_mask,
        active_mask=active_mask,
        active_mask_per_layer=active_mask_per_layer,
        return_full_logits=return_full_logits,
    )
    handle.step_spec_stack.append(spec)
    try:
        yield
    finally:
        handle.step_spec_stack.pop()


def enable_cdwb(
    model: nn.Module,
    config: Optional[CDWBConfig] = None,
) -> nn.Module:
    """Enable CDWB on `model` in place and return `model`.

    Zero-artifact guarantee:
      - Adds NO submodules, parameters, or buffers to `model`, so `model.state_dict()` and
        `model.save_pretrained()` retain their original dense or adapter format.
      - Automatically bypasses CDWB during inference (`torch.no_grad()` / `generate()` / KV cache).
      - Automatically falls back to dense on short sequences (`T < min_seq_len`), high-supervision
        batches (`|S|/T > fallback_dense_when_high_supervision`), or unsupported mask/batch shapes
        (configurable via `CDWBConfig`).
    """
    if is_cdwb_enabled(model):
        raise RuntimeError(
            "CDWB is already enabled on this model. Call `disable_cdwb(model)` before re-enabling."
        )

    cfg = copy.copy(config) if config is not None else CDWBConfig()
    info = inspect_model_for_cdwb(model)
    target_mod = info.base_lm

    had_instance_forward = "forward" in target_mod.__dict__
    orig_forward_attr = target_mod.__dict__.get("forward", None)
    orig_bound_forward = target_mod.forward

    handle = _CDWBModelHandle(
        user_model=model,
        target_mod=target_mod,
        info=info,
        config=cfg,
        had_instance_forward=had_instance_forward,
        orig_forward_attr=orig_forward_attr,
        orig_bound_forward=orig_bound_forward,
    )

    body, lm_head = _get_backbone_and_lm_head(target_mod)

    def _cdwb_wrapped_forward(*args: Any, **kwargs: Any) -> Any:
        # Remove CDWB-only internal hint if caller passed it.
        return_full_logits = bool(kwargs.pop("return_full_logits", False))

        # 1. Zero-overhead bypass for eval, generate(), and KV-cached decoding.
        if not torch.is_grad_enabled():
            return orig_bound_forward(*args, **kwargs)

        call_args = _extract_call_args(orig_bound_forward, args, kwargs)
        if _has_non_empty_cache(call_args):
            return orig_bound_forward(*args, **kwargs)

        input_ids = call_args.get("input_ids", None)
        inputs_embeds = call_args.get("inputs_embeds", None)
        attention_mask = call_args.get("attention_mask", None)
        position_ids = call_args.get("position_ids", None)
        labels = call_args.get("labels", None)
        shift_labels = call_args.get("shift_labels", None)
        output_attentions = bool(call_args.get("output_attentions", False))
        output_hidden_states = call_args.get("output_hidden_states", None)
        return_dict = call_args.get("return_dict", None)
        num_items_in_batch = call_args.get("num_items_in_batch", None)

        def _fallback(reason: str, bsz: int = 0, seq_len: int = 0, num_sup: int = 0) -> Any:
            out = orig_bound_forward(*args, **kwargs)
            dev = input_ids.device if isinstance(input_ids, torch.Tensor) else torch.device("cpu")
            handle.stats.record(
                CDWBStepStats(
                    used_cdwb=False,
                    fallback_reason=reason,
                    seq_len=seq_len,
                    batch_size=bsz,
                    num_supervised=num_sup,
                    supervision_ratio=(num_sup / seq_len) if seq_len > 0 else 0.0,
                    active_ratio=1.0,
                    peak_vram_gb=_current_peak_vram_gb(dev),
                )
            )
            return out

        if input_ids is None or inputs_embeds is not None or not isinstance(input_ids, torch.Tensor):
            return _fallback("non_token_input")
        if input_ids.ndim != 2:
            return _fallback("non_2d_input_ids")

        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        if output_attentions:
            return _fallback("output_attentions", bsz=bsz, seq_len=seq_len)

        if bsz != 1:
            if cfg.fallback_on_multi_batch:
                return _fallback("batch_size>1", bsz=bsz, seq_len=seq_len)
            raise ValueError(
                f"CDWB requires batch_size=1 for unpadded long-context sequences, got batch_size={bsz}. "
                "Use gradient accumulation or set `CDWBConfig(fallback_on_multi_batch=True)`."
            )

        if seq_len < cfg.min_seq_len:
            return _fallback(f"seq_len<{cfg.min_seq_len}", bsz=bsz, seq_len=seq_len)

        if not _is_unpadded_attention_mask(attention_mask):
            if cfg.fallback_on_padded:
                return _fallback("padded_attention_mask", bsz=bsz, seq_len=seq_len)
            raise ValueError(
                "CDWB does not support padded or custom attention_mask. Pass unpadded sequences "
                "or set `CDWBConfig(fallback_on_padded=True)`."
            )

        if not _is_standard_position_ids(position_ids):
            if cfg.fallback_on_padded:
                return _fallback("non_monotonic_position_ids", bsz=bsz, seq_len=seq_len)
            raise ValueError(
                "CDWB requires standard monotonic position_ids [0, ..., T-1]. "
                "Set `CDWBConfig(fallback_on_padded=True)` to fall back to dense automatically."
            )

        # 2. Extract supervision support S (either from active step spec or labels / shift_labels).
        step_spec = handle.step_spec_stack[-1] if handle.step_spec_stack else None
        if step_spec is not None and step_spec.return_full_logits:
            return_full_logits = True

        aligned_shift_labels: Optional[torch.Tensor] = None
        if shift_labels is not None or labels is not None:
            pos_s, aligned_shift_labels = extract_supervised_positions(
                labels=labels,
                shift_labels=shift_labels,
                seq_len=seq_len,
                ignore_index=cfg.ignore_index,
            )
        elif step_spec is not None and step_spec.pos_s is not None:
            raw_s = step_spec.pos_s.detach().to(device=input_ids.device, dtype=torch.long).reshape(-1)
            pos_s = torch.unique(raw_s[(raw_s >= 0) & (raw_s < seq_len)], sorted=True)
        elif step_spec is not None and step_spec.supervised_mask is not None:
            pos_s, _ = extract_supervised_positions(
                supervised_mask=step_spec.supervised_mask,
                seq_len=seq_len,
                ignore_index=cfg.ignore_index,
            )
        else:
            return _fallback("no_labels_or_supervised_mask", bsz=bsz, seq_len=seq_len)

        num_sup = int(pos_s.numel())
        if num_sup == 0:
            return _fallback("empty_supervision", bsz=bsz, seq_len=seq_len, num_sup=0)

        sup_ratio = float(num_sup) / float(seq_len)
        if sup_ratio > cfg.fallback_dense_when_high_supervision:
            return _fallback("high_supervision", bsz=bsz, seq_len=seq_len, num_sup=num_sup)

        # 3. Resolve or harvest active-token mask(s).
        t0 = time.perf_counter()
        mask_cache_hit = False
        active_mask: Optional[torch.Tensor] = None
        active_mask_per_layer: Optional[torch.Tensor] = None

        if step_spec is not None and (
            step_spec.active_mask_per_layer is not None or step_spec.active_mask is not None
        ):
            active_mask_per_layer = step_spec.active_mask_per_layer
            active_mask = step_spec.active_mask
            if active_mask_per_layer is not None:
                rho = float(active_mask_per_layer.float().mean().item())
            else:
                assert active_mask is not None
                rho = float(active_mask.float().mean().item())
        else:
            cache_key = _make_mask_cache_key(input_ids, pos_s, cfg) if cfg.cache_masks else None
            cached_mask = handle.mask_cache.get(cache_key) if cache_key is not None else None
            if cached_mask is not None:
                mask_cache_hit = True
                handle.mask_cache.move_to_end(cache_key)  # type: ignore[arg-type]
                m_dev = cached_mask.to(device=input_ids.device)
                if m_dev.ndim == 2:
                    active_mask_per_layer = m_dev
                else:
                    active_mask = m_dev
                rho = float(m_dev.float().mean().item())
            else:
                if cfg.online_select and cfg.selector == "attention":
                    rho = float(max(sup_ratio, min(1.0, cfg.budget_ratio)))
                else:
                    selected, rho = select_cdwb_active_masks(target_mod, input_ids, pos_s, cfg)
                    if selected.ndim == 2:
                        active_mask_per_layer = selected
                    else:
                        active_mask = selected
                    if cache_key is not None and cfg.max_mask_cache_entries > 0:
                        handle.mask_cache[cache_key] = selected.detach().to(device="cpu", dtype=torch.bool)
                        while len(handle.mask_cache) > cfg.max_mask_cache_entries:
                            handle.mask_cache.popitem(last=False)

        selection_ms = (time.perf_counter() - t0) * 1e3

        # 4. Run forward inside CDWBPackedContext (or CDWBContext if both ckpt_active & cached_activations False).
        ctx = _build_packed_context(
            target_mod,
            active_mask=active_mask,
            active_mask_per_layer=active_mask_per_layer,
            pos_s=pos_s,
            config=cfg,
        )

        use_selective_head = (
            cfg.selective_lm_head
            and (not return_full_logits)
            and aligned_shift_labels is not None
            and lm_head is not None
            and body is not target_mod
        )

        with ctx:
            if use_selective_head:
                body_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "use_cache": False,
                    "return_dict": True,
                }
                if attention_mask is not None:
                    body_kwargs["attention_mask"] = attention_mask
                if position_ids is not None:
                    body_kwargs["position_ids"] = position_ids
                if output_hidden_states is not None:
                    body_kwargs["output_hidden_states"] = output_hidden_states
                body_out = body(**body_kwargs)
                hidden_states = body_out.last_hidden_state
                assert lm_head is not None and aligned_shift_labels is not None
                loss = compute_selective_causal_lm_loss(
                    hidden_states,
                    lm_head,
                    aligned_shift_labels,
                    pos_s,
                    ignore_index=cfg.ignore_index,
                    num_items_in_batch=num_items_in_batch,
                    chunk_size=cfg.lm_head_chunk_size if cfg.lm_head_chunk_size > 0 else None,
                )
                use_return_dict = (
                    bool(return_dict)
                    if return_dict is not None
                    else bool(getattr(getattr(target_mod, "config", None), "use_return_dict", True))
                )
                if use_return_dict:
                    result: Any = CausalLMOutputWithPast(
                        loss=loss,
                        logits=None,
                        hidden_states=getattr(body_out, "hidden_states", None),
                        attentions=getattr(body_out, "attentions", None),
                    )
                else:
                    result = (loss, None)
            else:
                result = orig_bound_forward(*args, **kwargs)

        handle.stats.record(
            CDWBStepStats(
                used_cdwb=True,
                fallback_reason=None,
                seq_len=seq_len,
                batch_size=bsz,
                num_supervised=num_sup,
                supervision_ratio=sup_ratio,
                active_ratio=rho,
                mask_cache_hit=mask_cache_hit,
                selection_ms=round(selection_ms, 3),
                peak_vram_gb=_current_peak_vram_gb(input_ids.device),
            )
        )
        return result

    target_mod.forward = _cdwb_wrapped_forward  # type: ignore[method-assign]
    _CDWB_HANDLES[model] = handle
    _TARGET_TO_HANDLE[target_mod] = handle
    return model


def disable_cdwb(model: nn.Module) -> nn.Module:
    """Disable CDWB on `model`, restoring its exact original `forward` method and returning `model`.

    Idempotent: calling `disable_cdwb` on a model that does not have CDWB enabled is a safe no-op.
    Trained parameters and attached adapters retain their values and checkpoint format.
    """
    handle = _resolve_handle(model)
    if handle is None:
        return model

    target_mod = handle.target_mod
    if handle.had_instance_forward:
        target_mod.__dict__["forward"] = handle.orig_forward_attr
    else:
        target_mod.__dict__.pop("forward", None)

    handle.mask_cache.clear()
    handle.step_spec_stack.clear()

    user_model = handle.user_model_ref()
    if user_model is not None:
        _CDWB_HANDLES.pop(user_model, None)
    _CDWB_HANDLES.pop(model, None)
    _TARGET_TO_HANDLE.pop(target_mod, None)
    return model


@contextmanager
def cdwb_context(
    model: nn.Module,
    config: Optional[CDWBConfig] = None,
) -> Iterator[nn.Module]:
    """Context manager enabling CDWB on `model` on entry and cleanly disabling it on exit."""
    enable_cdwb(model, config=config)
    try:
        yield model
    finally:
        disable_cdwb(model)
