"""Reversible HuggingFace Transformer patcher (`CDWBPackedContext`) and fused anchor harvesting.

Contract
--------
- Supports unpadded, uncached causal decoder-only forward/backward passes (Qwen2 / Qwen3 / Llama
  style models with standard RMSNorm, linear QKV/O projections, and SiLU SwiGLU MLPs).
- Explicitly rejects:
    * Padded or custom `attention_mask` (validated at the backbone entry point *before*
      Transformers mask preparation can drop an unregistered mask backend).
    * Non-empty `past_key_values` / `cache` (KV-cached / rectangular decoding).
    * Non-monotonic `position_ids` (e.g., packed multi-document sequences with position resets).
    * `sliding_window` attention or non-zero attention dropout.
- Activation checkpointing: when gradient/activation checkpointing is enabled on the model,
  `loss.backward()` MUST be called inside the `with CDWBPackedContext(...):` block so that
  recomputation executes the same packed ops as forward.
- Exception safety: if `__enter__` fails partway through patching, all partial state changes
  are rolled back automatically.
"""

from __future__ import annotations

import copy
import inspect
import math
import threading
import time
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from cdwb.hooks import (
    HIDDEN_GRAD_REDUCTIONS,
    _apply_rotary_emb,
    _get_rotary_cos_sin,
    _infer_head_counts,
    _infer_head_dim,
    get_decoder_layers,
    validate_nested_pos_u,
)
from cdwb.kernels.fused_ops import (
    fused_rmsnorm_fwd,
    fused_rope_fwd,
    fused_silu_mul_fwd,
)
from cdwb.kernels.harvest_anchors import cdwb_harvest_anchors, compute_causal_lse
from cdwb.kernels.sparse_flash_bwd import (
    KVStorageMode,
    _dense_causal_sdpa_forward,
    _dense_causal_sdpa_forward_with_lse,
    cdwb_flash_bwd_dkv,
    cdwb_flash_bwd_dq,
    cdwb_flash_fwd_active,
    cdwb_sparse_kv_attention,
    dequantize_kv_fp8,
    quantize_kv_fp8,
)
from cdwb.kernels.stream_prefetch import CDWBStreamPrefetcher
from cdwb.lora import LoRALinear
from cdwb.packed_ops import (
    cdwb_packed_linear,
    cdwb_packed_lora_linear,
    cdwb_packed_rmsnorm,
    cdwb_packed_swiglu,
    cdwb_packed_tokenwise_module,
)

_CDWB_ATTN_NAME = "cdwb_sparse_kv"
_CDWB_SCORING_HARVEST_ATTN_NAME = "cdwb_scoring_harvest"
_THREAD_STATE = threading.local()


def _get_attn_ctx_stacks() -> dict[int, list[dict[str, Any]]]:
    stacks = getattr(_THREAD_STATE, "attn_stacks", None)
    if stacks is None:
        stacks = {}
        _THREAD_STATE.attn_stacks = stacks
    return stacks


def _get_scoring_ctx_stacks() -> dict[int, list[dict[str, Any]]]:
    stacks = getattr(_THREAD_STATE, "scoring_stacks", None)
    if stacks is None:
        stacks = {}
        _THREAD_STATE.scoring_stacks = stacks
    return stacks


def _get_active_ctx_stack() -> list[dict[str, Any]]:
    """Return a flat view of all active per-module context frames on the current thread."""
    return [frame for frames in _get_attn_ctx_stacks().values() for frame in frames]


def _validate_backbone_call_inputs(
    orig_forward: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> None:
    """Validate raw caller inputs before HuggingFace mask/cache preparation transforms them."""
    all_args: dict[str, Any] = {}
    try:
        sig = inspect.signature(orig_forward)
        bound = sig.bind_partial(*args, **kwargs)
        for param_name, param in sig.parameters.items():
            if param_name not in bound.arguments:
                continue
            val = bound.arguments[param_name]
            if param.kind == inspect.Parameter.VAR_KEYWORD and isinstance(val, dict):
                all_args.update(val)
            else:
                all_args[param_name] = val
    except Exception:
        all_args = dict(kwargs)
    for key, val in kwargs.items():
        all_args.setdefault(key, val)

    attn_mask = all_args.get("attention_mask", None)
    if attn_mask is not None:
        if isinstance(attn_mask, torch.Tensor):
            if attn_mask.ndim != 2:
                raise ValueError(
                    f"CDWBPackedContext does not support {attn_mask.ndim}D custom attention_mask; "
                    "only unpadded causal sequences are supported."
                )
            if not bool((attn_mask != 0).all().item()):
                raise ValueError(
                    "CDWBPackedContext does not support padded attention_mask (zeros detected). "
                    "Pass unpadded sequences without padding tokens."
                )
        else:
            raise ValueError(
                f"CDWBPackedContext does not support attention_mask of type {type(attn_mask).__name__}."
            )

    for cache_key in ("past_key_values", "cache"):
        cache_obj = all_args.get(cache_key, None)
        if cache_obj is not None:
            seq_len = None
            if hasattr(cache_obj, "get_seq_length"):
                try:
                    seq_len = int(cache_obj.get_seq_length())
                except Exception:
                    seq_len = 1
            elif isinstance(cache_obj, (tuple, list)):
                seq_len = len(cache_obj)
            else:
                seq_len = 1
            if seq_len and seq_len > 0:
                raise ValueError(
                    f"CDWBPackedContext does not support non-empty {cache_key} (KV-cached decoding)."
                )

    pos_ids = all_args.get("position_ids", None)
    if isinstance(pos_ids, torch.Tensor) and pos_ids.ndim == 2 and pos_ids.shape[1] > 0:
        expected = torch.arange(pos_ids.shape[1], device=pos_ids.device, dtype=pos_ids.dtype)
        if not bool((pos_ids == expected.unsqueeze(0)).all().item()):
            raise ValueError(
                "CDWBPackedContext requires standard monotonic position_ids [0, ..., T-1] "
                "(packed multi-document resets or offset decoding positions are not supported)."
            )


def _is_standard_causal_mask_4d(mask: Any, batch_size: int, seq_len: int) -> bool:
    """Return True iff `mask` is an unpadded standard 4D causal mask `[B|1, 1, T, T]`.

    Transformers 4.51+ generates a 4D additive causal mask for custom attention backends even
    on unpadded, uncached inputs. Validating the exact lower/upper triangle allows compatibility
    across Transformers 4.51 through 5.x while still rejecting padded, sliding-window, or
    packed-document masks.
    """
    if not isinstance(mask, torch.Tensor) or mask.ndim != 4:
        return False
    if mask.shape[0] not in (1, batch_size) or mask.shape[1] != 1:
        return False
    if mask.shape[2] != seq_len or mask.shape[3] != seq_len:
        return False

    tril = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=mask.device))
    if mask.dtype == torch.bool:
        return bool((mask == tril.view(1, 1, seq_len, seq_len)).all().item())
    if mask.is_floating_point():
        if bool(torch.isnan(mask).any().item()):
            return False
        if not bool((mask[..., tril] == 0).all().item()):
            return False
        if seq_len <= 1:
            return True
        return bool((mask[..., ~tril] <= -1e4).all().item())
    return False


def _get_validated_pos_pair(
    state: dict[str, Any],
    seq_len: int,
    device: torch.device,
    layer_idx: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return pre-validated `(pos_u, pos_inactive)` on `device` with zero per-layer GPU syncs."""
    pos_len: int = state["pos_len"]
    if pos_len > 0:
        if state["pos_min"] < 0 or state["pos_max"] >= seq_len:
            raise ValueError(
                f"pos_u out of bounds for seq_len={seq_len}: [{state['pos_min']}, {state['pos_max']}]"
            )
    per_layer_cpu: Optional[list[torch.Tensor]] = state.get("pos_per_layer_cpu")
    cache_layer = layer_idx if (per_layer_cpu is not None and layer_idx is not None) else -1
    key = (cache_layer, seq_len, str(device))
    pos_cache: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = state["pos_cache"]
    cached = pos_cache.get(key)
    if cached is not None:
        return cached

    pos_cpu: torch.Tensor = per_layer_cpu[layer_idx] if cache_layer >= 0 and per_layer_cpu is not None else state["pos_cpu"]
    active_mask_cpu = torch.zeros(seq_len, dtype=torch.bool)
    if pos_cpu.numel() > 0:
        active_mask_cpu[pos_cpu] = True
    pos_inact_cpu = torch.nonzero(~active_mask_cpu, as_tuple=False).squeeze(-1)

    pos_dev = pos_cpu.to(device=device, dtype=torch.long)
    pos_inact_dev = pos_inact_cpu.to(device=device, dtype=torch.long)
    pair = (pos_dev, pos_inact_dev)
    pos_cache[key] = pair
    return pair


def _get_layer_cone_bundle(
    state: dict[str, Any],
    layer_idx: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
    """Return `(pos_kv, pos_inact, pos_q, pos_q_in_kv, pos_kv_in_u0, pos_u0)` on `device`
    for `layer_idx`, cached with zero per-layer GPU syncs.
    """
    pos_len: int = state["pos_len"]
    if pos_len > 0:
        if state["pos_min"] < 0 or state["pos_max"] >= seq_len:
            raise ValueError(
                f"pos_u out of bounds for seq_len={seq_len}: [{state['pos_min']}, {state['pos_max']}]"
            )

    per_layer_cpu: Optional[list[torch.Tensor]] = state.get("pos_per_layer_cpu")
    if per_layer_cpu is None and state.get("pos_s_cpu") is None:
        pos_dev, pos_inact_dev = _get_validated_pos_pair(state, seq_len, device)
        return pos_dev, pos_inact_dev, pos_dev, None, None, pos_dev

    cone_cache: dict[
        tuple[int, int, str],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor],
    ] = state["cone_cache"]
    key = (layer_idx, seq_len, str(device))
    cached = cone_cache.get(key)
    if cached is not None:
        return cached

    pos_kv_dev, pos_inact_dev = _get_validated_pos_pair(state, seq_len, device, layer_idx=layer_idx)
    pos_u0_dev, _ = _get_validated_pos_pair(state, seq_len, device, layer_idx=0)
    pos_q_cpu: torch.Tensor = state["pos_q_per_layer_cpu"][layer_idx]
    pos_kv_cpu: torch.Tensor = (
        per_layer_cpu[layer_idx] if per_layer_cpu is not None else state["pos_cpu"]
    )
    pos_u0_cpu: torch.Tensor = per_layer_cpu[0] if per_layer_cpu is not None else state["pos_cpu"]

    if pos_q_cpu.numel() == pos_kv_cpu.numel() and bool(torch.equal(pos_q_cpu, pos_kv_cpu)):
        pos_q_dev = pos_kv_dev
        pos_q_in_kv_dev: Optional[torch.Tensor] = None
    else:
        pos_q_dev = pos_q_cpu.to(device=device, dtype=torch.long)
        if pos_q_cpu.numel() > 0:
            pos_q_in_kv_dev = torch.searchsorted(pos_kv_cpu, pos_q_cpu).to(device=device, dtype=torch.long)
        else:
            pos_q_in_kv_dev = torch.empty(0, dtype=torch.long, device=device)

    if pos_kv_cpu.numel() == pos_u0_cpu.numel() and bool(torch.equal(pos_kv_cpu, pos_u0_cpu)):
        pos_kv_in_u0_dev: Optional[torch.Tensor] = None
    else:
        if pos_kv_cpu.numel() > 0:
            pos_kv_in_u0_dev = torch.searchsorted(pos_u0_cpu, pos_kv_cpu).to(device=device, dtype=torch.long)
        else:
            pos_kv_in_u0_dev = torch.empty(0, dtype=torch.long, device=device)

    bundle = (pos_kv_dev, pos_inact_dev, pos_q_dev, pos_q_in_kv_dev, pos_kv_in_u0_dev, pos_u0_dev)
    cone_cache[key] = bundle
    return bundle


def _get_final_norm_pos(state: dict[str, Any], seq_len: int, device: torch.device) -> torch.Tensor:
    pos_len: int = state["pos_len"]
    if pos_len > 0 and (state["pos_min"] < 0 or state["pos_max"] >= seq_len):
        raise ValueError(
            f"pos_u out of bounds for seq_len={seq_len}: [{state['pos_min']}, {state['pos_max']}]"
        )
    key = ("final", seq_len, str(device))
    fcache: dict[tuple[str, int, str], torch.Tensor] = state["final_pos_cache"]
    cached = fcache.get(key)
    if cached is not None:
        return cached
    pos_dev = state["pos_final_cpu"].to(device=device, dtype=torch.long)
    fcache[key] = pos_dev
    return pos_dev


def _validate_causal_mask_cached(
    state: dict[str, Any],
    attention_mask: Optional[torch.Tensor],
    batch_size: int,
    seq_len: int,
) -> None:
    if attention_mask is None:
        return
    mask_cache: dict[tuple[int, int, int, int], tuple[weakref.ref[torch.Tensor], bool]] = state["mask_cache"]
    key = (id(attention_mask), int(getattr(attention_mask, "_version", -1)), batch_size, seq_len)
    cached = mask_cache.get(key)
    if cached is not None and cached[0]() is attention_mask:
        ok = cached[1]
    else:
        ok = _is_standard_causal_mask_4d(attention_mask, batch_size=batch_size, seq_len=seq_len)
        mask_cache[key] = (weakref.ref(attention_mask), ok)
    if not ok:
        raise ValueError(
            "CDWBPackedContext expects unpadded causal sequences (attention_mask=None or "
            "an unpadded standard 4D causal mask)."
        )


def _cdwb_hf_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    sliding_window: Optional[int] = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """HuggingFace `ALL_ATTENTION_FUNCTIONS` adapter for `cdwb_sparse_kv_attention`."""
    mod_stack = _get_attn_ctx_stacks().get(id(module))
    if not mod_stack:
        raise RuntimeError(
            "cdwb_sparse_kv attention interface was invoked for an unpatched module or outside of a CDWBPackedContext."
        )
    if dropout != 0.0:
        raise ValueError(f"CDWBPackedContext requires attention dropout=0.0, got {dropout}")
    if sliding_window is not None:
        raise ValueError(
            f"CDWBPackedContext does not support sliding_window={sliding_window}."
        )
    if query.shape[2] != key.shape[2] or key.shape[2] != value.shape[2]:
        raise ValueError(
            f"CDWBPackedContext requires square attention (q_len == kv_len), got "
            f"q={tuple(query.shape)}, k={tuple(key.shape)}, v={tuple(value.shape)}."
        )

    state = mod_stack[-1]
    _validate_causal_mask_cached(state, attention_mask, batch_size=query.shape[0], seq_len=query.shape[2])

    pos_u, pos_inact = _get_validated_pos_pair(
        state, int(query.shape[2]), query.device, layer_idx=state.get("layer_idx")
    )
    kv_storage: KVStorageMode = state["kv_storage"]
    backend: str = state["backend"]
    prefetcher: Optional[CDWBStreamPrefetcher] = state.get("prefetcher")

    attn_out = cdwb_sparse_kv_attention(
        query,
        key,
        value,
        pos_u=pos_u,
        sm_scale=scaling,
        kv_storage=kv_storage,
        backend=backend,
        prefetcher=prefetcher,
        pos_inactive=pos_inact,
        validate_pos=False,
    )
    # HuggingFace attention interfaces return [B, T, H_q, D].
    return attn_out.transpose(1, 2).contiguous(), None


def _is_standard_rmsnorm(mod: nn.Module) -> bool:
    return (
        "gemma" not in type(mod).__name__.lower()
        and hasattr(mod, "weight")
        and isinstance(mod.weight, nn.Parameter)
        and (hasattr(mod, "variance_epsilon") or hasattr(mod, "eps"))
    )


def _get_rmsnorm_eps(mod: nn.Module) -> float:
    if hasattr(mod, "variance_epsilon"):
        return float(mod.variance_epsilon)
    return float(mod.eps)


def _is_standard_swiglu_mlp(mod: nn.Module) -> bool:
    if not (hasattr(mod, "gate_proj") and hasattr(mod, "up_proj") and hasattr(mod, "down_proj")):
        return False
    for name in ("gate_proj", "up_proj", "down_proj"):
        sub = getattr(mod, name)
        if not isinstance(sub, nn.Linear) or sub.bias is not None:
            return False
    act_fn = getattr(mod, "act_fn", None)
    if act_fn is None:
        return False
    return "silu" in type(act_fn).__name__.lower()


def _is_lora_swiglu_mlp(mod: nn.Module) -> bool:
    if not (hasattr(mod, "gate_proj") and hasattr(mod, "up_proj") and hasattr(mod, "down_proj")):
        return False
    has_lora = False
    for name in ("gate_proj", "up_proj", "down_proj"):
        sub = getattr(mod, name)
        if isinstance(sub, LoRALinear):
            has_lora = True
        elif not isinstance(sub, nn.Linear):
            return False
    if not has_lora:
        return False
    act_fn = getattr(mod, "act_fn", None)
    if act_fn is None:
        return False
    return "silu" in type(act_fn).__name__.lower()


def _layer_returns_tuple(layer: nn.Module) -> bool:
    """Detect whether a HF DecoderLayer.forward returns a tuple `(hidden_states, ...)` (Transformers 4.x)
    or a bare `torch.Tensor` (Transformers 5.x).
    """
    try:
        ann = inspect.signature(type(layer).forward).return_annotation
        if ann is not inspect.Signature.empty:
            ann_str = str(ann).lower()
            if "tuple" in ann_str:
                return True
            if "tensor" in ann_str and "tuple" not in ann_str:
                return False
    except Exception:
        pass
    try:
        src = inspect.getsource(type(layer).forward)
        for line in reversed(src.splitlines()):
            s = line.strip()
            if s.startswith("return "):
                return "(" in s or "," in s or "outputs" in s
    except Exception:
        pass
    return False


def _validate_u_ckpt_layer(layer: nn.Module, layer_idx: int) -> None:
    """Validate that `layer` matches the standard pre-LN decoder layer structure for U-checkpointing."""
    for attr in ("input_layernorm", "self_attn", "post_attention_layernorm", "mlp"):
        if getattr(layer, attr, None) is None:
            raise NotImplementedError(
                f"CDWBPackedContext(u_checkpointing=True) requires layer {layer_idx} to define `{attr}`."
            )
    attn = layer.self_attn
    for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if getattr(attn, attr, None) is None:
            raise NotImplementedError(
                f"CDWBPackedContext(u_checkpointing=True) requires layer {layer_idx}.self_attn.{attr}."
            )
    if getattr(attn, "sliding_window", None) is not None:
        raise ValueError(
            f"CDWBPackedContext(u_checkpointing=True) does not support sliding_window={attn.sliding_window}."
        )
    attn_dropout = float(getattr(attn, "attention_dropout", 0.0) or 0.0)
    if attn_dropout != 0.0:
        raise ValueError(
            f"CDWBPackedContext(u_checkpointing=True) requires attention_dropout=0.0, got {attn_dropout}."
        )
    supported_mods = [
        layer.input_layernorm,
        layer.post_attention_layernorm,
        layer.mlp,
        attn.q_proj,
        attn.k_proj,
        attn.v_proj,
        attn.o_proj,
        getattr(attn, "q_norm", None),
        getattr(attn, "k_norm", None),
    ]
    covered_pids = {
        id(p) for mod in supported_mods if isinstance(mod, nn.Module) for p in mod.parameters()
    }
    uncovered = [name for name, p in layer.named_parameters() if id(p) not in covered_pids]
    if uncovered:
        raise NotImplementedError(
            f"CDWBPackedContext(u_checkpointing=True) does not cover extra parameter(s) in layer "
            f"{layer_idx}: {uncovered[:4]}."
        )


def _unwrap_causal_lm(model: nn.Module) -> nn.Module:
    """Unwrap PEFT (`PeftModel`) wrappers to reach the underlying HuggingFace CausalLM/backbone."""
    cur = model
    for _ in range(4):
        if hasattr(cur, "base_model") and hasattr(cur.base_model, "model") and cur.base_model.model is not cur:
            # PeftModel -> LoraModel -> PreTrainedModel
            cur = cur.base_model.model
            continue
        break
    return cur


def _get_decoder_layers_compat(model: nn.Module) -> nn.ModuleList:
    """Locate decoder layers on Qwen2/Qwen3/Llama/Mistral models, including PEFT-wrapped models."""
    try:
        return get_decoder_layers(model)
    except ValueError:
        unwrapped = _unwrap_causal_lm(model)
        if unwrapped is not model:
            return get_decoder_layers(unwrapped)
        raise


def _get_backbone_and_head(model: nn.Module) -> tuple[nn.Module, Optional[nn.Module]]:
    """Return `(backbone, lm_head)` robustly for CausalLMs, bare backbones, and PEFT models."""
    unwrapped = _unwrap_causal_lm(model)
    backbone = getattr(unwrapped, "model", None)
    if not isinstance(backbone, nn.Module):
        backbone = getattr(unwrapped, "transformer", None)
    if not isinstance(backbone, nn.Module):
        backbone = unwrapped
    head = (
        unwrapped.get_output_embeddings()
        if hasattr(unwrapped, "get_output_embeddings")
        else getattr(unwrapped, "lm_head", None)
    )
    return backbone, head if isinstance(head, nn.Module) else None


def _run_fwd_rmsnorm(norm_mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run forward-only RMSNorm using fused Triton kernel when standard RMSNorm, else module."""
    if _is_standard_rmsnorm(norm_mod):
        return fused_rmsnorm_fwd(x, norm_mod.weight, _get_rmsnorm_eps(norm_mod))
    return norm_mod(x)


def _run_fwd_swiglu_mlp(mlp: nn.Module, h: torch.Tensor) -> torch.Tensor:
    """Run forward-only SwiGLU MLP with fused Triton `silu(gate) * up` when standard SwiGLU."""
    if _is_standard_swiglu_mlp(mlp):
        gate = mlp.gate_proj(h)
        up = mlp.up_proj(h)
        act = fused_silu_mul_fwd(gate, up)
        del gate, up
        return mlp.down_proj(act)
    return mlp(h)


def _run_fwd_post_ln_mlp_residual(
    x_mid: torch.Tensor,
    post_ln: nn.Module,
    mlp: nn.Module,
    fwd_chunk_size: Optional[int],
) -> torch.Tensor:
    """Compute `x_mid + mlp(post_ln(x_mid))` under `no_grad`, chunking along sequence dim when
    `seq_len > fwd_chunk_size` to cap peak transient MLP VRAM at 32K-64K.
    """
    seq_len = int(x_mid.shape[1])
    if fwd_chunk_size is not None and int(fwd_chunk_size) > 0 and seq_len > int(fwd_chunk_size):
        chunk = int(fwd_chunk_size)
        out = torch.empty_like(x_mid)
        for c0 in range(0, seq_len, chunk):
            c1 = min(c0 + chunk, seq_len)
            xm_c = x_mid[:, c0:c1, :]
            h2_c = _run_fwd_rmsnorm(post_ln, xm_c)
            mlp_c = _run_fwd_swiglu_mlp(mlp, h2_c)
            out[:, c0:c1, :] = xm_c + mlp_c
            del h2_c, mlp_c
        return out
    h2 = _run_fwd_rmsnorm(post_ln, x_mid)
    mlp_out = _run_fwd_swiglu_mlp(mlp, h2)
    del h2
    return x_mid + mlp_out


def _get_cached_rope_u(
    state: dict[str, Any],
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos: torch.Tensor,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice and cache `(cos[U], sin[U])` across all layers of the same forward pass so only
    ONE `[B, |U|, D]` copy is saved, using weakrefs + entry clearing to prevent stale `id()` reuse.
    """
    cos_src = cos
    sin_src = sin
    if cos.ndim == 2:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    rope_cache: dict[str, Any] = state["rope_u_cache"]
    key = (
        id(cos_src),
        int(getattr(cos_src, "_version", -1)),
        id(sin_src),
        int(getattr(sin_src, "_version", -1)),
        seq_len,
        str(pos.device),
    )
    entry = rope_cache.get("last")
    if (
        entry is not None
        and entry[0] == key
        and entry[1]() is cos_src
        and entry[2]() is sin_src
    ):
        return entry[3]
    cos_u = cos.index_select(1, pos).contiguous()
    sin_u = sin.index_select(1, pos).contiguous()
    pair = (cos_u, sin_u)
    rope_cache["last"] = (key, weakref.ref(cos_src), weakref.ref(sin_src), pair)
    return pair


def _get_cached_rope_full(
    state: dict[str, Any],
    cos: torch.Tensor,
    sin: torch.Tensor,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache ONE shared `[B|1, T, D]` `(cos, sin)` copy across all layers in online-harvest mode."""
    cos_src = cos
    sin_src = sin
    if cos.ndim == 2:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    rope_cache: dict[str, Any] = state["rope_u_cache"]
    key = (
        "full",
        id(cos_src),
        int(getattr(cos_src, "_version", -1)),
        id(sin_src),
        int(getattr(sin_src, "_version", -1)),
        seq_len,
        str(cos.device),
    )
    entry = rope_cache.get("last_full")
    if (
        entry is not None
        and entry[0] == key
        and entry[1]() is cos_src
        and entry[2]() is sin_src
    ):
        return entry[3]
    pair = (cos.contiguous(), sin.contiguous())
    rope_cache["last_full"] = (key, weakref.ref(cos_src), weakref.ref(sin_src), pair)
    return pair


def _finalize_online_cone(
    state: dict[str, Any],
    seq_len: int,
    device: torch.device,
) -> None:
    """Finalize active sets `U_0 >= ... >= U_{L-1} >= S` from harvested per-layer attention mass
    at the end of layer `L - 1` during single-pass online-harvest forward.
    """
    from cdwb.selection import _reverse_depth_weights, build_nested_causal_cone, select_active_set

    pl_mass: torch.Tensor = state["online_per_layer_mass"]
    num_layers = int(pl_mass.shape[0])
    pos_s_cpu: torch.Tensor = state["pos_s_cpu"]
    pos_s_dev: torch.Tensor = state["online_s_dev"]
    target_ratio = float(state["online_select_ratio"])
    depth_power = float(state["online_depth_power"])
    nested = bool(state["online_nested"])
    window_size = int(state["online_window_size"])

    state["pos_cache"].clear()
    state["cone_cache"].clear()
    state["final_pos_cache"].clear()

    lw = _reverse_depth_weights(num_layers, depth_power, device)
    owner_ctx = state.get("owner_ctx")

    if nested:
        pl_prob = pl_mass / pl_mass.sum(dim=1, keepdim=True).clamp(min=1e-12)
        cone_masks = build_nested_causal_cone(
            pl_prob, pos_s_dev, target_ratio=target_ratio, layer_weights=lw
        )
        per_layer_cpu = [
            torch.nonzero(cone_masks[l_idx], as_tuple=False).squeeze(-1).to(device="cpu", dtype=torch.long)
            for l_idx in range(num_layers)
        ]
        state["pos_per_layer_cpu"] = per_layer_cpu
        state["pos_cpu"] = per_layer_cpu[0]
        state["pos_q_per_layer_cpu"] = [
            per_layer_cpu[l_idx + 1] if (l_idx + 1 < num_layers) else pos_s_cpu
            for l_idx in range(num_layers)
        ]
        state["pos_final_cpu"] = pos_s_cpu
        if owner_ctx is not None:
            owner_ctx.last_cone_masks = cone_masks
            owner_ctx.last_active_mask = cone_masks[0]
            owner_ctx.last_active_ratio = float(cone_masks.float().mean().item())
            owner_ctx.last_per_layer_mass = pl_mass
    else:
        pl_weighted = pl_mass * lw.view(num_layers, 1)
        total_w = pl_weighted.sum(dim=0)

        def _mass_fn(_q: torch.Tensor, _qw: Optional[torch.Tensor], _pl_qw: Optional[torch.Tensor]):
            return total_w, pl_weighted

        sel = select_active_set(
            seq_len=seq_len,
            decision_indices=pos_s_dev,
            attn_weights=None,
            window_size=window_size,
            target_ratio=target_ratio,
            num_hops=1,
            depth_power=depth_power,
            mode="cdwb",
            mass_query_fn=_mass_fn,
        )
        u_cpu = sel.active_indices.detach().to(device="cpu", dtype=torch.long)
        state["pos_per_layer_cpu"] = None
        state["pos_cpu"] = u_cpu
        state["pos_q_per_layer_cpu"] = [
            pos_s_cpu if l_idx == num_layers - 1 else u_cpu for l_idx in range(num_layers)
        ]
        state["pos_final_cpu"] = pos_s_cpu
        if owner_ctx is not None:
            owner_ctx.last_cone_masks = None
            owner_ctx.last_active_mask = sel.active_mask
            owner_ctx.last_active_ratio = float(sel.active_ratio)
            owner_ctx.last_per_layer_mass = pl_mass

    u0_cpu: torch.Tensor = state["pos_cpu"]
    state["pos_len"] = int(u0_cpu.numel())
    state["pos_min"] = int(u0_cpu[0].item()) if u0_cpu.numel() > 0 else 0
    state["pos_max"] = int(u0_cpu[-1].item()) if u0_cpu.numel() > 0 else -1
    state["online_finalized"] = True


class CDWBUCheckpointHFLayerFn(torch.autograd.Function):
    """Layer-level U-checkpointing autograd function for HuggingFace pre-LN decoder layers
    (Qwen3 / Qwen2 / Llama / Mistral, Full-FT, `cdwb.lora.LoRALinear`, or PEFT LoRA).

    Supports:
      - Shared `U` (`pos_q == pos_kv`) and top-down nested causal cones (`S ⊆ U_{L-1} ⊆ ... ⊆ U_0`)
        with rectangular `cdwb_flash_bwd_dkv` (zero zero-padding).
      - Forward MLP chunking (`fwd_chunk_size`) + fused Triton RMSNorm/RoPE/SwiGLU under `no_grad`.
      - Optional `recompute_o_active=True` (drops `o_active` & `lse_active` storage, halving
        U-checkpoint GPU activation VRAM by recomputing active queries via `cdwb_flash_fwd_active`).
      - Optional single-pass online anchor harvesting (`online_mode=True`): harvests 1-hop incoming
        attention mass from `S` during the single training forward (0 B QK cache, zero second
        backbone pass) and finalizes `U_l` at layer `L - 1` before `loss.backward()` begins.
    First-order autograd only.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        hidden_states: torch.Tensor,
        pos_kv: Optional[torch.Tensor],
        pos_inact: Optional[torch.Tensor],
        pos_q: Optional[torch.Tensor],
        pos_q_in_kv: Optional[torch.Tensor],
        pos_kv_in_u0: Optional[torch.Tensor],
        pos_u0: Optional[torch.Tensor],
        cos: Optional[torch.Tensor],
        sin: Optional[torch.Tensor],
        state: dict[str, Any],
        layer: nn.Module,
        meta: tuple[int, int, int, float, int, int],
        *params: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, hidden_size = hidden_states.shape
        head_dim, num_q_heads, num_kv_heads, sm_scale, layer_idx, num_layers = meta
        attn = layer.self_attn
        q_norm = getattr(attn, "q_norm", None)
        k_norm = getattr(attn, "k_norm", None)

        dev_type = hidden_states.device.type
        device = hidden_states.device
        amp_enabled = torch.is_autocast_enabled(dev_type)
        amp_dtype = torch.get_autocast_dtype(dev_type) if amp_enabled else hidden_states.dtype
        kv_storage: KVStorageMode = state["kv_storage"]
        backend: str = state["backend"]
        prefetcher: Optional[CDWBStreamPrefetcher] = state.get("prefetcher")
        fwd_chunk_size: Optional[int] = state.get("fwd_chunk_size", 8192)
        recompute_o_active: bool = bool(state.get("recompute_o_active", False))
        online_mode: bool = bool(state.get("online_mode", False))
        needs_bwd = any(ctx.needs_input_grad)

        with torch.no_grad(), torch.autocast(
            device_type=dev_type, enabled=amp_enabled, dtype=amp_dtype
        ):
            h1 = _run_fwd_rmsnorm(layer.input_layernorm, hidden_states)
            q = attn.q_proj(h1).view(bsz, seq_len, num_q_heads, head_dim)
            if isinstance(q_norm, nn.Module):
                q = _run_fwd_rmsnorm(q_norm, q)
            q = q.transpose(1, 2)

            k = attn.k_proj(h1).view(bsz, seq_len, num_kv_heads, head_dim)
            if isinstance(k_norm, nn.Module):
                k = _run_fwd_rmsnorm(k_norm, k)
            k = k.transpose(1, 2)

            v = attn.v_proj(h1).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
            del h1

            if cos is not None and sin is not None:
                q, k = fused_rope_fwd(q, k, cos, sin)

            attn_compute_dtype = amp_dtype if amp_enabled else q.dtype
            q_in = q.to(dtype=attn_compute_dtype)
            k_in = k.to(dtype=attn_compute_dtype)
            v_in = v.to(dtype=attn_compute_dtype)
            del q, k, v

            need_lse_fwd = (needs_bwd and not recompute_o_active) or online_mode
            if not need_lse_fwd:
                o = _dense_causal_sdpa_forward(q_in, k_in, v_in, sm_scale=sm_scale)
                lse_all = None
            else:
                o, lse_all = _dense_causal_sdpa_forward_with_lse(
                    q_in, k_in, v_in, sm_scale=sm_scale, backend=backend
                )

            # Single-pass online anchor harvesting directly on post-RoPE (Q, K, LSE).
            if online_mode:
                pl_mass: Optional[torch.Tensor] = state.get("online_per_layer_mass")
                if pl_mass is None or pl_mass.shape != (num_layers, seq_len) or pl_mass.device != device:
                    pl_mass = torch.zeros((num_layers, seq_len), dtype=torch.float32, device=device)
                    state["online_per_layer_mass"] = pl_mass
                s_dev: torch.Tensor = state["online_s_dev"]
                if s_dev.device != device:
                    s_dev = s_dev.to(device=device, dtype=torch.long)
                    state["online_s_dev"] = s_dev
                if s_dev.numel() > 0:
                    q_s = q_in.index_select(2, s_dev).contiguous()
                    lse_s = lse_all.index_select(2, s_dev).contiguous() if lse_all is not None else None
                    mass_l = cdwb_harvest_anchors(
                        q_sub=q_s,
                        k_all=k_in,
                        query_pos=s_dev,
                        lse=lse_s,
                        sm_scale=sm_scale,
                        layer_weight=1.0,
                        query_weights=None,
                        backend=backend,
                        validate_pos=False,
                        max_q_pos=state.get("online_s_max_pos"),
                    )
                    pl_mass[layer_idx] = mass_l.mean(dim=0)
                    del q_s, lse_s, mass_l

            # Extract/offload attention-stage checkpoints IMMEDIATELY before o_proj & MLP so
            # full-length Q/K/V/LSE temporaries are freed before MLP allocations begin.
            x_saved = torch.empty(0, dtype=hidden_states.dtype, device=device)
            o_saved = torch.empty(0, dtype=attn_compute_dtype, device=device)
            lse_saved = torch.empty(0, dtype=torch.float32, device=device)
            cos_saved = torch.empty(0, device=device)
            sin_saved = torch.empty(0, device=device)
            k_inact = torch.empty(0, dtype=attn_compute_dtype, device=device)
            v_inact = torch.empty(0, dtype=attn_compute_dtype, device=device)
            k_inact_scale: Optional[torch.Tensor] = None
            v_inact_scale: Optional[torch.Tensor] = None
            offload_lease = None
            offload_kind = "none"

            if needs_bwd:
                if kv_storage not in ("exact", "resident_fp8", "stream_cpu"):
                    raise ValueError(
                        f"Unknown kv_storage={kv_storage!r}; expected 'exact', 'resident_fp8', or 'stream_cpu'"
                    )

                if online_mode:
                    if cos is not None and sin is not None:
                        cos_saved, sin_saved = _get_cached_rope_full(state, cos, sin, seq_len)

                    if not recompute_o_active:
                        if lse_all is None:
                            all_pos = torch.arange(seq_len, device=device, dtype=torch.long)
                            lse_saved = compute_causal_lse(
                                q_in, k_in, all_pos, sm_scale=sm_scale, backend=backend, validate_pos=False
                            )
                        else:
                            lse_saved = lse_all.contiguous()

                    if kv_storage == "stream_cpu" and prefetcher is not None:
                        if recompute_o_active:
                            offload_lease = prefetcher.offload_tensors_lease(
                                (hidden_states.contiguous(), k_in.contiguous(), v_in.contiguous())
                            )
                            offload_kind = "online_xkv"
                        else:
                            offload_lease = prefetcher.offload_tensors_lease(
                                (hidden_states.contiguous(), o.contiguous(), k_in.contiguous(), v_in.contiguous())
                            )
                            offload_kind = "online_xokv"
                    elif kv_storage == "stream_cpu":
                        x_saved = hidden_states.detach().to("cpu")
                        if not recompute_o_active:
                            o_saved = o.detach().to("cpu")
                        k_inact = k_in.detach().to("cpu")
                        v_inact = v_in.detach().to("cpu")
                        offload_kind = "online_sync_cpu"
                    elif kv_storage == "resident_fp8":
                        x_saved = hidden_states.contiguous()
                        if not recompute_o_active:
                            o_saved = o.contiguous()
                        k_inact, k_inact_scale = quantize_kv_fp8(k_in.contiguous())
                        v_inact, v_inact_scale = quantize_kv_fp8(v_in.contiguous())
                    else:  # exact
                        x_saved = hidden_states.contiguous()
                        if not recompute_o_active:
                            o_saved = o.contiguous()
                        k_inact = k_in.contiguous()
                        v_inact = v_in.contiguous()
                else:
                    assert pos_kv is not None and pos_inact is not None and pos_q is not None and pos_u0 is not None
                    x_saved = hidden_states.index_select(1, pos_kv).contiguous()
                    if not recompute_o_active:
                        o_saved = o.index_select(2, pos_q).contiguous()
                        if lse_all is not None:
                            lse_saved = lse_all.index_select(2, pos_q).contiguous()
                        else:
                            q_active = q_in.index_select(2, pos_q).contiguous()
                            lse_saved = compute_causal_lse(
                                q_active, k_in, pos_q, sm_scale=sm_scale, backend=backend, validate_pos=False
                            )
                            del q_active

                    if cos is not None and sin is not None:
                        cos_saved, sin_saved = _get_cached_rope_u(state, cos, sin, pos_u0, seq_len)

                    if pos_kv.numel() > 0 and pos_q.numel() > 0:
                        k_inact = k_in.index_select(2, pos_inact).contiguous()
                        v_inact = v_in.index_select(2, pos_inact).contiguous()
                        if kv_storage == "resident_fp8":
                            k_inact, k_inact_scale = quantize_kv_fp8(k_inact)
                            v_inact, v_inact_scale = quantize_kv_fp8(v_inact)
                        elif kv_storage == "stream_cpu" and prefetcher is not None and pos_inact.numel() > 0:
                            offload_lease = prefetcher.offload_lease(k_inact, v_inact)
                            offload_kind = "kv_inact"
                            k_inact = torch.empty(0, device="cpu")
                            v_inact = torch.empty(0, device="cpu")
                        elif kv_storage == "stream_cpu":
                            if hidden_states.is_cuda and pos_inact.numel() > 0:
                                k_buf = torch.empty(k_inact.shape, dtype=k_inact.dtype, device="cpu", pin_memory=True)
                                v_buf = torch.empty(v_inact.shape, dtype=v_inact.dtype, device="cpu", pin_memory=True)
                                k_buf.copy_(k_inact, non_blocking=False)
                                v_buf.copy_(v_inact, non_blocking=False)
                                k_inact, v_inact = k_buf, v_buf
                            else:
                                k_inact = k_inact.to("cpu")
                                v_inact = v_inact.to("cpu")

            del q_in, k_in, v_in, lse_all

            o_flat = o.transpose(1, 2).contiguous().reshape(bsz, seq_len, num_q_heads * head_dim)
            del o
            attn_out = attn.o_proj(o_flat)
            del o_flat
            x_mid = hidden_states + attn_out
            del attn_out
            out = _run_fwd_post_ln_mlp_residual(
                x_mid, layer.post_attention_layernorm, layer.mlp, fwd_chunk_size
            )
            del x_mid

            if online_mode and layer_idx == num_layers - 1:
                _finalize_online_cone(state, seq_len, device)

            if not needs_bwd:
                return out

        empty_long = torch.empty(0, dtype=torch.long, device=device)
        ctx.save_for_backward(
            x_saved,
            o_saved,
            lse_saved,
            cos_saved,
            sin_saved,
            pos_kv if pos_kv is not None else empty_long,
            pos_q if pos_q is not None else empty_long,
            pos_q_in_kv if pos_q_in_kv is not None else empty_long,
            pos_kv_in_u0 if pos_kv_in_u0 is not None else empty_long,
            pos_inact if pos_inact is not None else empty_long,
            k_inact,
            v_inact,
            k_inact_scale if k_inact_scale is not None else torch.empty(0, device=device),
            v_inact_scale if v_inact_scale is not None else torch.empty(0, device=device),
        )
        ctx.has_asymmetric_q = pos_q_in_kv is not None
        ctx.has_sub_u0 = pos_kv_in_u0 is not None
        ctx.online_mode = online_mode
        ctx.recompute_o_active = recompute_o_active
        ctx.offload_kind = offload_kind
        ctx.state = state
        ctx.layer_idx = layer_idx
        ctx.layer = layer
        ctx.params = params
        ctx.meta = (head_dim, num_q_heads, num_kv_heads, sm_scale)
        ctx.has_rope = cos is not None and sin is not None
        ctx.bsz = bsz
        ctx.seq_len = seq_len
        ctx.hidden_size = hidden_size
        ctx.kv_storage = kv_storage
        ctx.backend = backend
        ctx.dev_type = dev_type
        ctx.amp_enabled = amp_enabled
        ctx.amp_dtype = amp_dtype
        ctx.attn_compute_dtype = attn_compute_dtype
        ctx.x_dtype = hidden_states.dtype
        ctx.orig_device = device
        ctx.offload_lease = offload_lease
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):  # type: ignore[override]
        (
            x_saved,
            o_saved,
            lse_saved,
            cos_saved,
            sin_saved,
            pos_kv_saved,
            pos_q_saved,
            pos_q_in_kv_saved,
            pos_kv_in_u0_saved,
            pos_inact_saved,
            k_inact,
            v_inact,
            k_inact_scale,
            v_inact_scale,
        ) = ctx.saved_tensors

        layer: nn.Module = ctx.layer
        attn = layer.self_attn
        q_norm = getattr(attn, "q_norm", None)
        k_norm = getattr(attn, "k_norm", None)
        head_dim, num_q_heads, num_kv_heads, sm_scale = ctx.meta
        params: tuple[torch.Tensor, ...] = ctx.params
        param_needs = ctx.needs_input_grad[12:]
        needs_x = ctx.needs_input_grad[0]
        bsz: int = ctx.bsz
        seq_len: int = ctx.seq_len
        hidden_size: int = ctx.hidden_size
        device: torch.device = ctx.orig_device
        attn_dtype: torch.dtype = ctx.attn_compute_dtype

        k_all_pre: Optional[torch.Tensor] = None
        v_all_pre: Optional[torch.Tensor] = None
        o_active: Optional[torch.Tensor] = None
        lse_active: Optional[torch.Tensor] = None

        if ctx.online_mode:
            if not ctx.state.get("online_finalized", False):
                _finalize_online_cone(ctx.state, seq_len, device)
            pos_kv, pos_inact, pos_q, pos_q_in_kv, pos_kv_in_u0, _ = _get_layer_cone_bundle(
                ctx.state, ctx.layer_idx, seq_len, device
            )
            m_kv = int(pos_kv.numel())
            m_q = int(pos_q.numel())
            if m_kv == 0 or m_q == 0:
                if ctx.offload_lease is not None:
                    ctx.offload_lease.fetch_tensors(auto_prefetch_prev=True)
                dx = (
                    torch.zeros((bsz, seq_len, hidden_size), dtype=ctx.x_dtype, device=device)
                    if needs_x
                    else None
                )
                p_grads = [torch.zeros_like(p) if need else None for p, need in zip(params, param_needs)]
                return (dx, None, None, None, None, None, None, None, None, None, None, None, *p_grads)

            if ctx.offload_lease is not None:
                fetched = ctx.offload_lease.fetch_tensors(auto_prefetch_prev=True)
                if ctx.offload_kind == "online_xkv":
                    x_full, k_all_pre, v_all_pre = fetched[0], fetched[1], fetched[2]
                else:
                    x_full, o_full, k_all_pre, v_all_pre = fetched[0], fetched[1], fetched[2], fetched[3]
                    o_active = o_full.index_select(2, pos_q).to(dtype=attn_dtype).contiguous()
                    del o_full
                x_active = x_full.index_select(1, pos_kv).to(dtype=ctx.x_dtype).contiguous()
                del x_full
                k_all_pre = k_all_pre.to(dtype=attn_dtype)
                v_all_pre = v_all_pre.to(dtype=attn_dtype)
            elif ctx.offload_kind == "online_sync_cpu":
                x_active = x_saved.index_select(1, pos_kv.to("cpu")).to(device=device, dtype=ctx.x_dtype).contiguous()
                if not ctx.recompute_o_active:
                    o_active = o_saved.index_select(2, pos_q.to("cpu")).to(device=device, dtype=attn_dtype).contiguous()
                k_all_pre = k_inact.to(device=device, dtype=attn_dtype)
                v_all_pre = v_inact.to(device=device, dtype=attn_dtype)
            elif ctx.kv_storage == "resident_fp8":
                x_active = x_saved.index_select(1, pos_kv).contiguous()
                if not ctx.recompute_o_active:
                    o_active = o_saved.index_select(2, pos_q).contiguous()
                k_all_pre = dequantize_kv_fp8(k_inact, k_inact_scale, dtype=attn_dtype)
                v_all_pre = dequantize_kv_fp8(v_inact, v_inact_scale, dtype=attn_dtype)
            else:
                x_active = x_saved.index_select(1, pos_kv).contiguous()
                if not ctx.recompute_o_active:
                    o_active = o_saved.index_select(2, pos_q).contiguous()
                k_all_pre = k_inact
                v_all_pre = v_inact

            if not ctx.recompute_o_active:
                lse_active = lse_saved.index_select(2, pos_q).contiguous()
        else:
            pos_kv = pos_kv_saved
            pos_q = pos_q_saved
            pos_inact = pos_inact_saved
            pos_q_in_kv = pos_q_in_kv_saved if ctx.has_asymmetric_q else None
            pos_kv_in_u0 = pos_kv_in_u0_saved if ctx.has_sub_u0 else None
            x_active = x_saved
            if not ctx.recompute_o_active:
                o_active = o_saved
                lse_active = lse_saved

        m_kv = int(pos_kv.numel())
        m_q = int(pos_q.numel())

        if m_kv == 0 or m_q == 0:
            dx = (
                torch.zeros((bsz, seq_len, hidden_size), dtype=ctx.x_dtype, device=device)
                if needs_x
                else None
            )
            p_grads = [torch.zeros_like(p) if need else None for p, need in zip(params, param_needs)]
            return (dx, None, None, None, None, None, None, None, None, None, None, None, *p_grads)

        param_to_idx = {id(p): i for i, p in enumerate(params)}
        p_grads: list[Optional[torch.Tensor]] = [None] * len(params)

        def _collect_req(submods: list[Optional[nn.Module]]) -> list[tuple[int, torch.Tensor]]:
            seen: set[int] = set()
            out_list: list[tuple[int, torch.Tensor]] = []
            for mod in submods:
                if mod is None:
                    continue
                for p in mod.parameters():
                    pid = id(p)
                    idx = param_to_idx.get(pid)
                    if idx is not None and param_needs[idx] and pid not in seen:
                        seen.add(pid)
                        out_list.append((idx, p))
            return out_list

        p1_req = _collect_req([attn.o_proj, layer.post_attention_layernorm, layer.mlp])
        p2_req = _collect_req([layer.input_layernorm, attn.q_proj, attn.k_proj, attn.v_proj, q_norm, k_norm])

        d_out_q = d_out.index_select(1, pos_q).contiguous()

        def _run_phase1(o_act: torch.Tensor) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
            with torch.enable_grad(), torch.autocast(
                device_type=ctx.dev_type, enabled=ctx.amp_enabled, dtype=ctx.amp_dtype
            ):
                x_q_src = x_active if pos_q_in_kv is None else x_active.index_select(1, pos_q_in_kv)
                x_u_p1 = x_q_src.detach().requires_grad_(needs_x)
                o_u_leaf = o_act.detach().requires_grad_(True)
                o_proj_in = o_u_leaf.transpose(1, 2).contiguous().reshape(bsz, m_q, num_q_heads * head_dim)
                x_mid_u = x_u_p1 + attn.o_proj(o_proj_in)
                h2_u = layer.post_attention_layernorm(x_mid_u)
                y_u = x_mid_u + layer.mlp(h2_u)

                p1_targets: list[torch.Tensor] = ([x_u_p1] if needs_x else []) + [o_u_leaf] + [p for _, p in p1_req]
                p1_raw = torch.autograd.grad(y_u, p1_targets, grad_outputs=d_out_q, allow_unused=True)

            cur = 0
            dx_r = None
            if needs_x:
                dx_r = p1_raw[cur]
                cur += 1
            do_r = p1_raw[cur]
            cur += 1
            for (idx, _), g in zip(p1_req, p1_raw[cur:]):
                p_grads[idx] = g
            return dx_r, do_r

        def _run_phase2():
            with torch.enable_grad(), torch.autocast(
                device_type=ctx.dev_type, enabled=ctx.amp_enabled, dtype=ctx.amp_dtype
            ):
                x_u_p2 = x_active.detach().requires_grad_(needs_x)
                h1_kv = layer.input_layernorm(x_u_p2)
                h1_q = h1_kv if pos_q_in_kv is None else h1_kv.index_select(1, pos_q_in_kv)

                q_u = attn.q_proj(h1_q).view(bsz, m_q, num_q_heads, head_dim)
                if isinstance(q_norm, nn.Module):
                    q_u = q_norm(q_u)
                q_u = q_u.transpose(1, 2)

                k_u = attn.k_proj(h1_kv).view(bsz, m_kv, num_kv_heads, head_dim)
                if isinstance(k_norm, nn.Module):
                    k_u = k_norm(k_u)
                k_u = k_u.transpose(1, 2)

                v_u = attn.v_proj(h1_kv).view(bsz, m_kv, num_kv_heads, head_dim).transpose(1, 2)

                if ctx.has_rope:
                    if ctx.online_mode:
                        cos_kv = cos_saved.index_select(1, pos_kv)
                        sin_kv = sin_saved.index_select(1, pos_kv)
                    else:
                        cos_kv = cos_saved if pos_kv_in_u0 is None else cos_saved.index_select(1, pos_kv_in_u0)
                        sin_kv = sin_saved if pos_kv_in_u0 is None else sin_saved.index_select(1, pos_kv_in_u0)
                    cos_q = cos_kv if pos_q_in_kv is None else cos_kv.index_select(1, pos_q_in_kv)
                    sin_q = sin_kv if pos_q_in_kv is None else sin_kv.index_select(1, pos_q_in_kv)
                    q_u = _apply_rotary_emb(q_u, cos_q, sin_q)
                    k_u = _apply_rotary_emb(k_u, cos_kv, sin_kv)
            return x_u_p2, q_u, k_u, v_u

        def _assemble_kv_all(k_u_c: torch.Tensor, v_u_c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if k_all_pre is not None and v_all_pre is not None:
                if ctx.kv_storage == "resident_fp8" and pos_kv.numel() > 0:
                    k_all_pre.index_copy_(2, pos_kv, k_u_c)
                    v_all_pre.index_copy_(2, pos_kv, v_u_c)
                return k_all_pre, v_all_pre
            k_all = torch.empty((bsz, num_kv_heads, seq_len, head_dim), dtype=attn_dtype, device=device)
            v_all = torch.empty((bsz, num_kv_heads, seq_len, head_dim), dtype=attn_dtype, device=device)
            k_all.index_copy_(2, pos_kv, k_u_c)
            v_all.index_copy_(2, pos_kv, v_u_c)
            if pos_inact.numel() > 0:
                if ctx.kv_storage == "resident_fp8":
                    k_rest = dequantize_kv_fp8(k_inact, k_inact_scale, dtype=attn_dtype)
                    v_rest = dequantize_kv_fp8(v_inact, v_inact_scale, dtype=attn_dtype)
                elif ctx.offload_lease is not None:
                    k_rest, v_rest = ctx.offload_lease.fetch(auto_prefetch_prev=True)
                    k_rest = k_rest.to(dtype=attn_dtype)
                    v_rest = v_rest.to(dtype=attn_dtype)
                elif ctx.kv_storage == "stream_cpu":
                    k_rest = k_inact.to(device=device, dtype=attn_dtype, non_blocking=device.type == "cuda")
                    v_rest = v_inact.to(device=device, dtype=attn_dtype, non_blocking=device.type == "cuda")
                else:
                    k_rest = k_inact
                    v_rest = v_inact
                k_all.index_copy_(2, pos_inact, k_rest)
                v_all.index_copy_(2, pos_inact, v_rest)
            return k_all, v_all

        if ctx.recompute_o_active:
            # Recompute-O order: Phase 2 -> assemble KV -> active-only Flash fwd -> Phase 1 -> Phase 3 -> Phase 4.
            x_u_p2, q_u, k_u, v_u = _run_phase2()
            with torch.no_grad():
                q_u_c = q_u.detach().to(dtype=attn_dtype).contiguous()
                k_u_c = k_u.detach().to(dtype=attn_dtype).contiguous()
                v_u_c = v_u.detach().to(dtype=attn_dtype).contiguous()
                k_all, v_all = _assemble_kv_all(k_u_c, v_u_c)
                o_active, lse_active = cdwb_flash_fwd_active(
                    q_u_c, k_all, v_all, pos_q, sm_scale=sm_scale, backend=ctx.backend
                )
            dx_q_resid, do_q = _run_phase1(o_active)
        else:
            assert o_active is not None and lse_active is not None
            dx_q_resid, do_q = _run_phase1(o_active)
            x_u_p2, q_u, k_u, v_u = _run_phase2()
            with torch.no_grad():
                q_u_c = q_u.detach().to(dtype=attn_dtype).contiguous()
                k_u_c = k_u.detach().to(dtype=attn_dtype).contiguous()
                v_u_c = v_u.detach().to(dtype=attn_dtype).contiguous()
                k_all, v_all = _assemble_kv_all(k_u_c, v_u_c)

        # Phase 3: sparse-KV attention backward (rectangular dkv for nested cones, zero zero-padding).
        with torch.no_grad():
            do_q_c = (
                do_q.to(dtype=attn_dtype).contiguous()
                if do_q is not None
                else torch.zeros_like(o_active, dtype=attn_dtype)
            )
            dq_q = cdwb_flash_bwd_dq(
                q_active=q_u_c,
                k_all=k_all,
                v_all=v_all,
                o_active=o_active,
                do_active=do_q_c,
                lse_active=lse_active,
                pos_u=pos_q,
                sm_scale=sm_scale,
                backend=ctx.backend,
                validate_pos=False,
            )
            del k_all, v_all, k_all_pre, v_all_pre

            if pos_q_in_kv is None:
                dk_kv, dv_kv = cdwb_flash_bwd_dkv(
                    q_active=q_u_c,
                    k_active=k_u_c,
                    v_active=v_u_c,
                    o_active=o_active,
                    do_active=do_q_c,
                    lse_active=lse_active,
                    sm_scale=sm_scale,
                    backend=ctx.backend,
                )
            else:
                dk_kv, dv_kv = cdwb_flash_bwd_dkv(
                    q_active=q_u_c,
                    k_active=k_u_c,
                    v_active=v_u_c,
                    o_active=o_active,
                    do_active=do_q_c,
                    lse_active=lse_active,
                    sm_scale=sm_scale,
                    backend=ctx.backend,
                    pos_q=pos_q,
                    pos_kv=pos_kv,
                )

        # Phase 4: backprop (dq_q, dk_kv, dv_kv) through RoPE + qk_norm + q/k/v_proj + input_layernorm
        with torch.enable_grad(), torch.autocast(
            device_type=ctx.dev_type, enabled=ctx.amp_enabled, dtype=ctx.amp_dtype
        ):
            p2_targets: list[torch.Tensor] = ([x_u_p2] if needs_x else []) + [p for _, p in p2_req]
            p2_outs: list[torch.Tensor] = []
            p2_gouts: list[torch.Tensor] = []
            for out_t, gout_t in (
                (q_u, dq_q.to(dtype=q_u.dtype)),
                (k_u, dk_kv.to(dtype=k_u.dtype)),
                (v_u, dv_kv.to(dtype=v_u.dtype)),
            ):
                if out_t.requires_grad:
                    p2_outs.append(out_t)
                    p2_gouts.append(gout_t)
            if p2_targets and p2_outs:
                p2_raw = torch.autograd.grad(
                    tuple(p2_outs),
                    p2_targets,
                    grad_outputs=tuple(p2_gouts),
                    allow_unused=True,
                )
            else:
                p2_raw = (None,) * len(p2_targets)

        cursor = 0
        dx_kv_attn = None
        if needs_x:
            dx_kv_attn = p2_raw[cursor]
            cursor += 1
        for (idx, _), g in zip(p2_req, p2_raw[cursor:]):
            p_grads[idx] = g

        dx = None
        if needs_x:
            dx = torch.zeros((bsz, seq_len, hidden_size), dtype=ctx.x_dtype, device=device)
            if dx_kv_attn is not None:
                dx.index_copy_(1, pos_kv, dx_kv_attn.to(dtype=ctx.x_dtype))
            if dx_q_resid is not None:
                dx.index_add_(1, pos_q, dx_q_resid.to(dtype=ctx.x_dtype))

        return (dx, None, None, None, None, None, None, None, None, None, None, None, *p_grads)


class CDWBPackedContext:
    """Reversible context manager patching a HuggingFace CausalLM to use CDWB packed-`U`
    autograd ops and `CDWBSparseKVAttention` (with optional layer-level `u_checkpointing=True`
    and top-down nested causal cones `pos_u_per_layer` / `active_mask_per_layer`).

    Keep `loss.backward()` inside the `with` block when activation checkpointing is enabled.
    """

    def __init__(
        self,
        model: nn.Module,
        active_mask: Optional[torch.Tensor] = None,
        *,
        pos_u: Optional[torch.Tensor] = None,
        active_mask_per_layer: Optional[Union[torch.Tensor, Sequence[torch.Tensor]]] = None,
        pos_u_per_layer: Optional[Sequence[torch.Tensor]] = None,
        pos_s: Optional[torch.Tensor] = None,
        kv_storage: KVStorageMode = "exact",
        backend: str = "auto",
        u_checkpointing: bool = False,
        record_hidden_grads: bool = False,
        hidden_grad_reduce: Optional[str] = None,
        fwd_chunk_size: Optional[int] = 8192,
        recompute_o_active: bool = False,
        online_select_ratio: Optional[float] = None,
        online_nested: bool = True,
        online_depth_power: float = 1.0,
        online_window_size: int = 32,
    ) -> None:
        n_specs = sum(x is not None for x in (active_mask, pos_u, active_mask_per_layer, pos_u_per_layer))
        if online_select_ratio is not None:
            if n_specs != 0:
                raise ValueError(
                    "Do not pass `active_mask`/`pos_u`/`active_mask_per_layer`/`pos_u_per_layer` "
                    "together with `online_select_ratio`."
                )
            if pos_s is None:
                raise ValueError("`online_select_ratio` requires `pos_s` (supervised decision positions).")
            if not u_checkpointing:
                raise ValueError("`online_select_ratio` requires `u_checkpointing=True`.")
            if not (0.0 < float(online_select_ratio) <= 1.0):
                raise ValueError(f"online_select_ratio must be in (0, 1], got {online_select_ratio}")
        elif n_specs != 1:
            raise ValueError(
                "Provide exactly one of `active_mask`, `pos_u`, `active_mask_per_layer`, or `pos_u_per_layer`."
            )
        if hidden_grad_reduce not in HIDDEN_GRAD_REDUCTIONS:
            raise ValueError(
                f"Unknown hidden_grad_reduce={hidden_grad_reduce!r}; expected one of {HIDDEN_GRAD_REDUCTIONS}."
            )

        self._online_mode: bool = online_select_ratio is not None
        self._online_select_ratio: Optional[float] = (
            float(online_select_ratio) if online_select_ratio is not None else None
        )
        self._online_nested: bool = bool(online_nested)
        self._online_depth_power: float = float(online_depth_power)
        self._online_window_size: int = int(online_window_size)
        self.fwd_chunk_size: Optional[int] = int(fwd_chunk_size) if (fwd_chunk_size is not None and int(fwd_chunk_size) > 0) else None
        self.recompute_o_active: bool = bool(recompute_o_active)

        self._pos_per_layer_cpu: Optional[list[torch.Tensor]] = None
        if self._online_mode:
            assert pos_s is not None
            ps = pos_s.detach().to(device="cpu", dtype=torch.long)
            if ps.ndim != 1:
                raise ValueError(f"pos_s must be 1D, got shape {tuple(ps.shape)}")
            ps = torch.unique(ps, sorted=True)
            self._pos_s_cpu: Optional[torch.Tensor] = ps
            pos = ps
        else:
            if pos_u_per_layer is not None:
                self._pos_per_layer_cpu = validate_nested_pos_u(pos_u_per_layer)
                pos = self._pos_per_layer_cpu[0]
            elif active_mask_per_layer is not None:
                if isinstance(active_mask_per_layer, torch.Tensor):
                    if active_mask_per_layer.ndim != 2:
                        raise ValueError(
                            f"Tensor active_mask_per_layer must be 2D [L, T], got {tuple(active_mask_per_layer.shape)}."
                        )
                    raw_masks = [
                        active_mask_per_layer[i].detach().to(dtype=torch.bool)
                        for i in range(active_mask_per_layer.shape[0])
                    ]
                else:
                    raw_masks = [m.detach().to(dtype=torch.bool) for m in active_mask_per_layer]
                raw_pos: list[torch.Tensor] = []
                for l_idx, m in enumerate(raw_masks):
                    if m.ndim == 2 and m.shape[0] == 1:
                        m = m.squeeze(0)
                    if m.ndim != 1:
                        raise ValueError(
                            f"CDWBPackedContext expects 1D [T] or [1, T] per-layer masks, got {tuple(m.shape)} at layer {l_idx}."
                        )
                    raw_pos.append(torch.nonzero(m, as_tuple=False).squeeze(-1).to(dtype=torch.long))
                self._pos_per_layer_cpu = validate_nested_pos_u(raw_pos)
                pos = self._pos_per_layer_cpu[0]
            elif pos_u is not None:
                pos = pos_u.detach().to(dtype=torch.long)
                if pos.ndim != 1:
                    raise ValueError(f"pos_u must be 1D, got shape {tuple(pos.shape)}")
                pos = torch.unique(pos, sorted=True)
            else:
                assert active_mask is not None
                mask = active_mask.detach().to(dtype=torch.bool)
                if mask.ndim == 2 and mask.shape[0] == 1:
                    mask = mask.squeeze(0)
                if mask.ndim != 1:
                    raise ValueError(
                        f"CDWBPackedContext expects 1D [T] or [1, T] active_mask, got {tuple(mask.shape)}"
                    )
                pos = torch.nonzero(mask, as_tuple=False).squeeze(-1).to(dtype=torch.long)

            self._pos_s_cpu = None
            if pos_s is not None:
                ps = pos_s.detach().to(device="cpu", dtype=torch.long)
                if ps.ndim != 1:
                    raise ValueError(f"pos_s must be 1D, got shape {tuple(ps.shape)}")
                ps = torch.unique(ps, sorted=True)
                top_u_cpu = (
                    self._pos_per_layer_cpu[-1]
                    if self._pos_per_layer_cpu is not None
                    else pos.to(device="cpu", dtype=torch.long)
                )
                if ps.numel() > 0:
                    if top_u_cpu.numel() == 0 or not bool(torch.isin(ps, top_u_cpu).all().item()):
                        raise ValueError("Top-down nesting violated: pos_s must be a subset of top-layer U_{L-1}.")
                self._pos_s_cpu = ps

        self.model = model
        self.pos_u = pos
        self._pos_cpu = pos.to(device="cpu", dtype=torch.long)
        self._pos_len = int(self._pos_cpu.numel())
        self._pos_min = int(self._pos_cpu[0].item()) if self._pos_len > 0 else 0
        self._pos_max = int(self._pos_cpu[-1].item()) if self._pos_len > 0 else -1

        self.kv_storage: KVStorageMode = kv_storage
        self.backend = backend
        self.u_checkpointing = bool(u_checkpointing)
        self.record_hidden_grads = bool(record_hidden_grads)
        self.hidden_grad_reduce = hidden_grad_reduce
        self.hidden_grads: dict[int, torch.Tensor] = {}
        self.last_active_ratio: Optional[float] = None
        self.last_cone_masks: Optional[torch.Tensor] = None
        self.last_active_mask: Optional[torch.Tensor] = None
        self.last_per_layer_mass: Optional[torch.Tensor] = None

        self._saved_forwards: list[tuple[nn.Module, Callable[..., Any]]] = []
        self._saved_attn_impls: list[tuple[Any, Any]] = []
        self._saved_grad_ckpt: list[tuple[Any, bool]] = []
        self._pushed_attn_ids: list[int] = []
        self._bwd_hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._active: bool = False
        self.prefetcher: Optional[CDWBStreamPrefetcher] = None

    def _patch_forward(self, module: nn.Module, new_forward: Callable[..., Any]) -> None:
        self._saved_forwards.append((module, module.forward))
        module.forward = new_forward  # type: ignore[method-assign]

    def __enter__(self) -> "CDWBPackedContext":
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        if self._active:
            raise RuntimeError(
                "CDWBPackedContext instance is already active and cannot be re-entered; "
                "create a new CDWBPackedContext for nested usage."
            )

        # Validate decoder layer discovery BEFORE mutating any model or thread state.
        unwrapped = _unwrap_causal_lm(self.model)
        backbone, _ = _get_backbone_and_head(self.model)
        layers = _get_decoder_layers_compat(self.model)
        num_layers = len(layers)
        if self._pos_per_layer_cpu is not None and len(self._pos_per_layer_cpu) != num_layers:
            raise ValueError(
                f"Per-layer active sets have {len(self._pos_per_layer_cpu)} entries, "
                f"expected {num_layers} decoder layers."
            )
        if self.u_checkpointing:
            for layer_idx, layer in enumerate(layers):
                _validate_u_ckpt_layer(layer, layer_idx)

        try:
            self._active = True
            self.hidden_grads.clear()
            if _CDWB_ATTN_NAME not in ALL_ATTENTION_FUNCTIONS:
                ALL_ATTENTION_FUNCTIONS[_CDWB_ATTN_NAME] = _cdwb_hf_attention_forward

            if self.kv_storage == "stream_cpu":
                first_param = next(self.model.parameters(), None)
                dev = first_param.device if first_param is not None else self.pos_u.device
                self.prefetcher = CDWBStreamPrefetcher(device=dev)
            else:
                self.prefetcher = None

            # Rebind shallow-copied configs on this model's modules rather than mutating a
            # potentially shared config object in place, so unrelated models built from the
            # same config instance remain completely unaffected.
            seen_cfg_owners: set[int] = set()
            cfg_clones: dict[int, Any] = {}

            def _bind_isolated_config(owner: Any) -> None:
                if owner is None or id(owner) in seen_cfg_owners:
                    return
                orig_cfg = getattr(owner, "config", None)
                if orig_cfg is None:
                    return
                seen_cfg_owners.add(id(owner))
                cloned = cfg_clones.get(id(orig_cfg))
                if cloned is None:
                    cloned = copy.copy(orig_cfg)
                    if self.u_checkpointing:
                        # U-checkpointing replaces layer.forward directly; keep sdpa/fa2 so HF
                        # create_causal_mask returns None instead of materializing a [1, 1, T, T] mask.
                        orig_impl = getattr(orig_cfg, "_attn_implementation", None)
                        if orig_impl not in ("sdpa", "flash_attention_2"):
                            cloned._attn_implementation = "sdpa"
                    else:
                        cloned._attn_implementation = _CDWB_ATTN_NAME
                    cfg_clones[id(orig_cfg)] = cloned
                self._saved_attn_impls.append((owner, orig_cfg))
                owner.config = cloned

            _bind_isolated_config(self.model)
            _bind_isolated_config(unwrapped)
            _bind_isolated_config(backbone)

            pos_q_per_layer_cpu: list[torch.Tensor] = []
            if self._pos_per_layer_cpu is not None:
                for l_idx in range(num_layers):
                    if l_idx + 1 < num_layers:
                        pos_q_per_layer_cpu.append(self._pos_per_layer_cpu[l_idx + 1])
                    else:
                        pos_q_per_layer_cpu.append(
                            self._pos_s_cpu if self._pos_s_cpu is not None else self._pos_per_layer_cpu[-1]
                        )
                pos_final_cpu = self._pos_s_cpu if self._pos_s_cpu is not None else self._pos_per_layer_cpu[-1]
            else:
                for l_idx in range(num_layers):
                    if l_idx == num_layers - 1 and self._pos_s_cpu is not None:
                        pos_q_per_layer_cpu.append(self._pos_s_cpu)
                    else:
                        pos_q_per_layer_cpu.append(self._pos_cpu)
                pos_final_cpu = self._pos_s_cpu if self._pos_s_cpu is not None else self._pos_cpu

            online_s_dev = self._pos_s_cpu if self._pos_s_cpu is not None else torch.empty(0, dtype=torch.long)
            online_s_max_pos = int(online_s_dev[-1].item()) if online_s_dev.numel() > 0 else None

            ctx_state: dict[str, Any] = {
                "pos_u": self.pos_u,
                "pos_cpu": self._pos_cpu,
                "pos_per_layer_cpu": self._pos_per_layer_cpu,
                "pos_q_per_layer_cpu": pos_q_per_layer_cpu,
                "pos_s_cpu": self._pos_s_cpu,
                "pos_final_cpu": pos_final_cpu,
                "pos_len": self._pos_len,
                "pos_min": self._pos_min,
                "pos_max": self._pos_max,
                "pos_cache": {},
                "cone_cache": {},
                "final_pos_cache": {},
                "mask_cache": {},
                "rope_u_cache": {},
                "kv_storage": self.kv_storage,
                "backend": self.backend,
                "prefetcher": self.prefetcher,
                "fwd_chunk_size": self.fwd_chunk_size,
                "recompute_o_active": self.recompute_o_active,
                "online_mode": self._online_mode,
                "online_select_ratio": self._online_select_ratio,
                "online_nested": self._online_nested,
                "online_depth_power": self._online_depth_power,
                "online_window_size": self._online_window_size,
                "online_s_dev": online_s_dev,
                "online_s_max_pos": online_s_max_pos,
                "online_per_layer_mass": None,
                "online_finalized": False,
                "owner_ctx": self,
            }

            # Wrap top-level and inner backbone forwards to reject padding/cache/position resets
            # BEFORE HuggingFace mask preparation can discard an unregistered mask backend,
            # and clear per-forward transient caches (`mask_cache`, `rope_u_cache`) on each call.
            seen_entries: set[int] = set()
            for entry_mod in (self.model, unwrapped, backbone):
                if isinstance(entry_mod, nn.Module) and id(entry_mod) not in seen_entries:
                    seen_entries.add(id(entry_mod))
                    orig_fwd = entry_mod.forward

                    def _make_entry_guard(orig: Callable[..., Any]) -> Callable[..., Any]:
                        def _guarded_fwd(*args: Any, **kwargs: Any) -> Any:
                            _validate_backbone_call_inputs(orig, args, kwargs)
                            ctx_state["mask_cache"].clear()
                            ctx_state["rope_u_cache"].clear()
                            if ctx_state["online_mode"]:
                                ctx_state["online_per_layer_mass"] = None
                                ctx_state["online_finalized"] = False
                            return orig(*args, **kwargs)

                        return _guarded_fwd

                    self._patch_forward(entry_mod, _make_entry_guard(orig_fwd))

            if self.u_checkpointing:
                # Disable HF full-layer gradient checkpointing while U-checkpointing is active
                # so HF does not wrap and recompute dense O(T^2) attention during backward.
                seen_gc: set[int] = set()
                for owner in (self.model, unwrapped, backbone, *layers):
                    if owner is not None and id(owner) not in seen_gc and hasattr(owner, "gradient_checkpointing"):
                        seen_gc.add(id(owner))
                        prev_gc = bool(getattr(owner, "gradient_checkpointing"))
                        if prev_gc:
                            self._saved_grad_ckpt.append((owner, prev_gc))
                            owner.gradient_checkpointing = False

                for layer_idx, layer in enumerate(layers):
                    attn = layer.self_attn
                    head_dim = _infer_head_dim(unwrapped, attn)
                    num_q_heads, num_kv_heads = _infer_head_counts(unwrapped, attn, head_dim)
                    scale = float(getattr(attn, "scaling", 1.0 / math.sqrt(head_dim)))
                    meta = (head_dim, num_q_heads, num_kv_heads, scale, layer_idx, num_layers)
                    returns_tuple = _layer_returns_tuple(layer)

                    def _make_u_layer_fwd(
                        lyr: nn.Module,
                        attn_mod: nn.Module,
                        lyr_idx: int,
                        lyr_meta: tuple[int, int, int, float, int, int],
                        ret_tuple: bool,
                    ) -> Callable[..., Any]:
                        def _fwd(
                            hidden_states: torch.Tensor,
                            attention_mask: Optional[torch.Tensor] = None,
                            position_ids: Optional[torch.Tensor] = None,
                            *args: Any,
                            **kwargs: Any,
                        ) -> Any:
                            if kwargs.get("output_attentions", False):
                                raise ValueError(
                                    "CDWBPackedContext(u_checkpointing=True) does not support output_attentions=True."
                                )
                            bsz, seq_len, _ = hidden_states.shape
                            _validate_causal_mask_cached(ctx_state, attention_mask, bsz, seq_len)
                            if ctx_state["online_mode"]:
                                pos_kv = pos_inact = pos_q = pos_q_in_kv = pos_kv_in_u0 = pos_u0 = None
                            else:
                                pos_kv, pos_inact, pos_q, pos_q_in_kv, pos_kv_in_u0, pos_u0 = _get_layer_cone_bundle(
                                    ctx_state, lyr_idx, seq_len, hidden_states.device
                                )
                            rope_kwargs = dict(kwargs)
                            if position_ids is not None:
                                rope_kwargs.setdefault("position_ids", position_ids)
                            cos_sin = _get_rotary_cos_sin(unwrapped, attn_mod, hidden_states, rope_kwargs)
                            if cos_sin is None:
                                for rot_owner in (backbone, unwrapped, self.model):
                                    rotary = getattr(rot_owner, "rotary_emb", None)
                                    if rotary is None:
                                        continue
                                    p_ids = rope_kwargs.get("position_ids", None)
                                    if p_ids is None:
                                        p_ids = (
                                            torch.arange(seq_len, device=hidden_states.device)
                                            .unsqueeze(0)
                                            .expand(bsz, seq_len)
                                        )
                                    try:
                                        out_rot = rotary(hidden_states, p_ids)
                                        if isinstance(out_rot, tuple) and len(out_rot) == 2:
                                            cos_sin = (out_rot[0], out_rot[1])
                                            break
                                    except TypeError:
                                        pass
                            cos, sin = cos_sin if cos_sin is not None else (None, None)
                            params = tuple(lyr.parameters())
                            out = CDWBUCheckpointHFLayerFn.apply(
                                hidden_states,
                                pos_kv,
                                pos_inact,
                                pos_q,
                                pos_q_in_kv,
                                pos_kv_in_u0,
                                pos_u0,
                                cos,
                                sin,
                                ctx_state,
                                lyr,
                                lyr_meta,
                                *params,
                            )
                            return (out,) if ret_tuple else out

                        return _fwd

                    self._patch_forward(layer, _make_u_layer_fwd(layer, attn, layer_idx, meta, returns_tuple))
            else:
                attn_stacks = _get_attn_ctx_stacks()

                for layer_idx, layer in enumerate(layers):
                    for norm_attr in ("input_layernorm", "post_attention_layernorm"):
                        norm_mod = getattr(layer, norm_attr, None)
                        if norm_mod is not None and _is_standard_rmsnorm(norm_mod):
                            eps = _get_rmsnorm_eps(norm_mod)
                            use_q_pos = norm_attr == "post_attention_layernorm"

                            def _make_norm_fwd(
                                m: nn.Module, e: float, lyr_idx: int, use_q: bool
                            ) -> Callable[[torch.Tensor], torch.Tensor]:
                                def _fwd(x: torch.Tensor) -> torch.Tensor:
                                    pos_kv, _, pos_q, _, _, _ = _get_layer_cone_bundle(
                                        ctx_state, lyr_idx, int(x.shape[1]), x.device
                                    )
                                    return cdwb_packed_rmsnorm(
                                        x, m.weight, e, pos_q if use_q else pos_kv, validate_pos=False
                                    )

                                return _fwd

                            self._patch_forward(norm_mod, _make_norm_fwd(norm_mod, eps, layer_idx, use_q_pos))

                    attn = getattr(layer, "self_attn", None)
                    if attn is not None:
                        attn_id = id(attn)
                        layer_attn_state = dict(ctx_state)
                        layer_attn_state["layer_idx"] = layer_idx
                        attn_stacks.setdefault(attn_id, []).append(layer_attn_state)
                        self._pushed_attn_ids.append(attn_id)

                        _bind_isolated_config(attn)

                        for proj_attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                            proj = getattr(attn, proj_attr, None)
                            use_q_pos = proj_attr == "o_proj"
                            if isinstance(proj, nn.Linear):

                                def _make_lin_fwd(
                                    m: nn.Linear, lyr_idx: int, use_q: bool
                                ) -> Callable[[torch.Tensor], torch.Tensor]:
                                    def _fwd(x: torch.Tensor) -> torch.Tensor:
                                        pos_kv, _, pos_q, _, _, _ = _get_layer_cone_bundle(
                                            ctx_state, lyr_idx, int(x.shape[1]), x.device
                                        )
                                        return cdwb_packed_linear(
                                            x, m.weight, m.bias, pos_q if use_q else pos_kv, validate_pos=False
                                        )

                                    return _fwd

                                self._patch_forward(proj, _make_lin_fwd(proj, layer_idx, use_q_pos))
                            elif isinstance(proj, LoRALinear):

                                def _make_lora_fwd(
                                    m: LoRALinear, lyr_idx: int, use_q: bool
                                ) -> Callable[[torch.Tensor], torch.Tensor]:
                                    def _fwd(x: torch.Tensor) -> torch.Tensor:
                                        pos_kv, _, pos_q, _, _, _ = _get_layer_cone_bundle(
                                            ctx_state, lyr_idx, int(x.shape[1]), x.device
                                        )
                                        return cdwb_packed_lora_linear(
                                            x,
                                            m.base.weight,
                                            m.base.bias,
                                            m.lora_A,
                                            m.lora_B,
                                            m.scaling,
                                            m.enabled,
                                            m.compute_in_float32,
                                            pos_q if use_q else pos_kv,
                                            validate_pos=False,
                                        )

                                    return _fwd

                                self._patch_forward(proj, _make_lora_fwd(proj, layer_idx, use_q_pos))
                            elif isinstance(proj, nn.Module):
                                orig_proj_fwd = proj.forward

                                def _make_generic_proj_fwd(
                                    m: nn.Module, orig: Callable[..., Any], lyr_idx: int, use_q: bool
                                ) -> Callable[[torch.Tensor], torch.Tensor]:
                                    def _fwd(x: torch.Tensor) -> torch.Tensor:
                                        pos_kv, _, pos_q, _, _, _ = _get_layer_cone_bundle(
                                            ctx_state, lyr_idx, int(x.shape[1]), x.device
                                        )
                                        return cdwb_packed_tokenwise_module(
                                            m, orig, x, pos_q if use_q else pos_kv, validate_pos=False
                                        )

                                    return _fwd

                                self._patch_forward(proj, _make_generic_proj_fwd(proj, orig_proj_fwd, layer_idx, use_q_pos))

                        for qkn_attr in ("q_norm", "k_norm"):
                            qkn = getattr(attn, qkn_attr, None)
                            if qkn is not None and _is_standard_rmsnorm(qkn):
                                eps = _get_rmsnorm_eps(qkn)

                                def _make_qkn_fwd(
                                    m: nn.Module, e: float, lyr_idx: int
                                ) -> Callable[[torch.Tensor], torch.Tensor]:
                                    def _fwd(x: torch.Tensor) -> torch.Tensor:
                                        pos_kv, _ = _get_validated_pos_pair(
                                            ctx_state, int(x.shape[1]), x.device, layer_idx=lyr_idx
                                        )
                                        return cdwb_packed_rmsnorm(x, m.weight, e, pos_kv, validate_pos=False)

                                    return _fwd

                                self._patch_forward(qkn, _make_qkn_fwd(qkn, eps, layer_idx))

                    mlp = getattr(layer, "mlp", None)
                    if mlp is not None and _is_standard_swiglu_mlp(mlp):

                        def _make_mlp_fwd(m: nn.Module, lyr_idx: int) -> Callable[[torch.Tensor], torch.Tensor]:
                            def _fwd(x: torch.Tensor) -> torch.Tensor:
                                _, _, pos_q, _, _, _ = _get_layer_cone_bundle(
                                    ctx_state, lyr_idx, int(x.shape[1]), x.device
                                )
                                return cdwb_packed_swiglu(
                                    x,
                                    m.gate_proj.weight,
                                    m.up_proj.weight,
                                    m.down_proj.weight,
                                    pos_q,
                                    validate_pos=False,
                                )

                            return _fwd

                        self._patch_forward(mlp, _make_mlp_fwd(mlp, layer_idx))
                    elif mlp is not None and isinstance(mlp, nn.Module):
                        orig_mlp_fwd = mlp.forward

                        def _make_lora_mlp_fwd(
                            m: nn.Module, orig: Callable[..., Any], lyr_idx: int
                        ) -> Callable[[torch.Tensor], torch.Tensor]:
                            def _fwd(x: torch.Tensor) -> torch.Tensor:
                                _, _, pos_q, _, _, _ = _get_layer_cone_bundle(
                                    ctx_state, lyr_idx, int(x.shape[1]), x.device
                                )
                                return cdwb_packed_tokenwise_module(
                                    m, orig, x, pos_q, validate_pos=False
                                )

                            return _fwd

                        self._patch_forward(mlp, _make_lora_mlp_fwd(mlp, orig_mlp_fwd, layer_idx))

            final_norm = getattr(backbone, "norm", None)
            if final_norm is None:
                final_norm = getattr(unwrapped, "norm", None)
            if final_norm is not None and _is_standard_rmsnorm(final_norm):
                eps = _get_rmsnorm_eps(final_norm)

                def _make_fnorm_fwd(m: nn.Module, e: float) -> Callable[[torch.Tensor], torch.Tensor]:
                    def _fwd(x: torch.Tensor) -> torch.Tensor:
                        pos_fin = _get_final_norm_pos(ctx_state, int(x.shape[1]), x.device)
                        return cdwb_packed_rmsnorm(x, m.weight, e, pos_fin, validate_pos=False)

                    return _fwd

                self._patch_forward(final_norm, _make_fnorm_fwd(final_norm, eps))

            if self.record_hidden_grads:
                reduce_mode = self.hidden_grad_reduce
                for layer_idx, layer in enumerate(layers):

                    def _make_fwd_grad_hook(idx: int):
                        def _fwd_hook(_mod: nn.Module, _inputs: Any, output: Any) -> None:
                            h = output[0] if isinstance(output, tuple) else output
                            if not isinstance(h, torch.Tensor) or not h.requires_grad:
                                return

                            def _tensor_hook(g: torch.Tensor) -> None:
                                g_det = g.detach()
                                if reduce_mode == "token_norm":
                                    g_det = g_det.float().norm(dim=-1, keepdim=True)
                                self.hidden_grads[idx] = g_det

                            h.register_hook(_tensor_hook)

                        return _fwd_hook

                    self._bwd_hooks.append(layer.register_forward_hook(_make_fwd_grad_hook(layer_idx)))
        except Exception:
            self.__exit__(None, None, None)
            raise

        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for h in reversed(self._bwd_hooks):
            h.remove()
        self._bwd_hooks.clear()

        if self._pushed_attn_ids:
            attn_stacks = _get_attn_ctx_stacks()
            for attn_id in reversed(self._pushed_attn_ids):
                mod_stack = attn_stacks.get(attn_id)
                if mod_stack:
                    mod_stack.pop()
                    if not mod_stack:
                        attn_stacks.pop(attn_id, None)
            self._pushed_attn_ids.clear()

        for module, orig_forward in reversed(self._saved_forwards):
            module.forward = orig_forward  # type: ignore[method-assign]
        self._saved_forwards.clear()

        for owner, prev_gc in reversed(self._saved_grad_ckpt):
            owner.gradient_checkpointing = prev_gc
        self._saved_grad_ckpt.clear()

        for owner, orig_cfg in reversed(self._saved_attn_impls):
            owner.config = orig_cfg
        self._saved_attn_impls.clear()
        self._active = False


@torch.no_grad()
def harvest_model_anchor_mass(
    model: nn.Module,
    input_ids: torch.Tensor,
    query_indices: torch.Tensor,
    *,
    depth_power: float = 1.0,
    query_weights: Optional[torch.Tensor] = None,
    per_layer_query_weights: Optional[torch.Tensor] = None,
    backend: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one `no_grad` backbone pass using `cdwb_harvest_anchors` to collect incoming
    attention mass `[T]` and per-layer mass `[L, T]` without retaining `[H, |Q|, T]` tensors.

    Note: In this standalone implementation, each hop invokes a `no_grad` backbone pass and
    recomputes Q/K projections and causal LSE for `query_indices` inside attention pre-hooks.
    """
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"harvest_model_anchor_mass expects input_ids [1, T], got {tuple(input_ids.shape)}")

    device = input_ids.device
    seq_len = input_ids.shape[1]
    layers = get_decoder_layers(model)
    num_layers = len(layers)

    q_idx = query_indices.to(device=device, dtype=torch.long)
    if q_idx.ndim != 1:
        raise ValueError(f"query_indices must be 1D, got shape {tuple(q_idx.shape)}")

    per_layer_scores = torch.zeros((num_layers, seq_len), dtype=torch.float32, device=device)
    total_scores = torch.zeros(seq_len, dtype=torch.float32, device=device)
    if q_idx.numel() == 0 or seq_len == 0:
        return total_scores, per_layer_scores

    from cdwb.selection import _reverse_depth_weights

    layer_weights = _reverse_depth_weights(num_layers, depth_power, device)

    qw_norm: Optional[torch.Tensor] = None
    if per_layer_query_weights is None and query_weights is not None:
        qw = query_weights.to(device=device, dtype=torch.float32)
        qw_sum = qw.sum()
        qw_norm = (qw / qw_sum) if float(qw_sum.item()) > 0.0 else torch.full_like(qw, 1.0 / max(1, qw.numel()))

    pl_qw: Optional[torch.Tensor] = (
        per_layer_query_weights.to(device=device, dtype=torch.float32)
        if per_layer_query_weights is not None
        else None
    )

    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_pre_hook(layer_idx: int, attn_mod: nn.Module):
        if getattr(attn_mod, "sliding_window", None) is not None:
            raise NotImplementedError(
                f"Layer {layer_idx} uses sliding_window={attn_mod.sliding_window}; not supported."
            )
        head_dim = _infer_head_dim(model, attn_mod)
        num_q_heads, num_kv_heads = _infer_head_counts(model, attn_mod, head_dim)
        scale = float(getattr(attn_mod, "scaling", 1.0 / math.sqrt(head_dim)))

        def _pre_hook(_module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden_states = args[0] if len(args) > 0 else kwargs["hidden_states"]

            k_out = attn_mod.k_proj(hidden_states).view(1, seq_len, num_kv_heads, head_dim)
            k_norm = getattr(attn_mod, "k_norm", None)
            if isinstance(k_norm, nn.Module):
                k_out = k_norm(k_out)
            k_states = k_out.transpose(1, 2)

            h_q = hidden_states.index_select(1, q_idx)
            q_out = attn_mod.q_proj(h_q).view(1, q_idx.numel(), num_q_heads, head_dim)
            q_norm = getattr(attn_mod, "q_norm", None)
            if isinstance(q_norm, nn.Module):
                q_out = q_norm(q_out)
            q_states = q_out.transpose(1, 2)

            cos_sin = _get_rotary_cos_sin(model, attn_mod, hidden_states, kwargs)
            if cos_sin is not None:
                cos, sin = cos_sin
                if cos.ndim == 2:
                    cos = cos.unsqueeze(0)
                    sin = sin.unsqueeze(0)
                k_states = _apply_rotary_emb(k_states, cos, sin)
                q_states = _apply_rotary_emb(
                    q_states, cos.index_select(1, q_idx), sin.index_select(1, q_idx)
                )

            if pl_qw is not None:
                lw = 1.0
                qw_layer = pl_qw[layer_idx]
            else:
                lw = float(layer_weights[layer_idx].item())
                qw_layer = qw_norm

            mass = cdwb_harvest_anchors(
                q_sub=q_states,
                k_all=k_states,
                query_pos=q_idx,
                lse=None,
                sm_scale=scale,
                layer_weight=lw,
                query_weights=qw_layer,
                backend=backend,
            )
            per_layer_scores[layer_idx] = mass.squeeze(0)

        return _pre_hook

    try:
        for idx, layer in enumerate(layers):
            attn_mod = layer.self_attn
            handles.append(
                attn_mod.register_forward_pre_hook(_make_pre_hook(idx, attn_mod), with_kwargs=True)
            )
        backbone = getattr(model, "model", None)
        if isinstance(backbone, nn.Module):
            backbone(input_ids=input_ids, use_cache=False)
        else:
            model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    total_scores = per_layer_scores.sum(dim=0)
    return total_scores, per_layer_scores


@torch.no_grad()
def select_active_set_fast(
    model: nn.Module,
    input_ids: torch.Tensor,
    decision_indices: torch.Tensor,
    *,
    window_size: int = 32,
    target_ratio: float = 0.20,
    num_hops: int = 2,
    depth_power: float = 1.0,
    mode: str = "cdwb",
    prompt_end: int = 0,
    seed: int = 0,
    backend: str = "auto",
):
    """Active-set selection using `harvest_model_anchor_mass` (retains `[L, T]` mass scores
    rather than `[L, H, |Q|, T]` attention tensors).
    """
    from cdwb.selection import select_active_set

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"select_active_set_fast expects input_ids [1, T], got {tuple(input_ids.shape)}")

    seq_len = int(input_ids.shape[1])

    def _mass_fn(
        q_idx: torch.Tensor,
        qw: Optional[torch.Tensor],
        pl_qw: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return harvest_model_anchor_mass(
            model=model,
            input_ids=input_ids,
            query_indices=q_idx,
            depth_power=depth_power,
            query_weights=qw,
            per_layer_query_weights=pl_qw,
            backend=backend,
        )

    return select_active_set(
        seq_len=seq_len,
        decision_indices=decision_indices,
        attn_weights=None,
        window_size=window_size,
        target_ratio=target_ratio,
        num_hops=num_hops,
        depth_power=depth_power,
        mode=mode,
        prompt_end=prompt_end,
        seed=seed,
        mass_query_fn=_mass_fn if mode in ("cdwb", "window_zero") else None,
    )


@dataclass
class ScoringPassHarvestResult:
    """Outputs produced in ONE `no_grad` GRPO scoring forward pass (zero extra backbone forwards)."""

    old_log_probs: torch.Tensor        # [T - 1] float32 next-token log-probs
    entropies: torch.Tensor            # [T - 1] float32 Shannon entropies
    decision_indices: torch.Tensor     # [|S|] sorted long positions in [0, T - 1)
    active_set: Any                    # cdwb.selection.ActiveSetResult (S ⊆ U)
    per_layer_hop1_mass: torch.Tensor  # [L, T] float32 unweighted hop-1 attention mass from S
    weighted_hop1_mass: torch.Tensor   # [L, T] float32 reverse-depth-weighted hop-1 mass
    harvest_mode: str                  # "streaming_zero_cache" or "deferred_qk_cache"
    backbone_forward_count: int        # Always 1
    qk_cache_bytes: int                # Strictly 0 in streaming_zero_cache mode
    timing_ms: dict[str, float]


@torch.no_grad()
def score_hidden_chunked(
    hidden: torch.Tensor,
    lm_head: nn.Module,
    input_ids: torch.Tensor,
    *,
    head_chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute float32 next-token `old_log_probs` `[T-1]` and `entropies` `[T-1]` in chunks
    without materializing full `[T, V]` logits.
    """
    from cdwb.selection import safe_categorical_entropy

    h_2d = hidden[0] if hidden.ndim == 3 else hidden
    seq_len = int(input_ids.shape[1])
    n_pos = seq_len - 1
    device = h_2d.device
    old_lp = torch.empty(n_pos, dtype=torch.float32, device=device)
    entropies = torch.empty(n_pos, dtype=torch.float32, device=device)
    targets = input_ids[0, 1:]
    chunk = max(1, int(head_chunk))
    with torch.autocast(device_type=device.type, enabled=False):
        head_w = lm_head.weight.float()
        head_b = lm_head.bias.float() if getattr(lm_head, "bias", None) is not None else None
        for a in range(0, n_pos, chunk):
            b = min(a + chunk, n_pos)
            logits_c = F.linear(h_2d[a:b].float(), head_w, head_b)
            log_probs_c = F.log_softmax(logits_c, dim=-1)
            old_lp[a:b] = log_probs_c.gather(-1, targets[a:b, None]).squeeze(-1)
            entropies[a:b] = safe_categorical_entropy(logits_c)
    return old_lp, entropies


def _select_top_entropy_positions(
    entropies: torch.Tensor,
    top_frac: float,
    start: int = 0,
) -> torch.Tensor:
    n_total = int(entropies.numel())
    start_clamped = max(0, min(int(start), n_total))
    tail = entropies[start_clamped:]
    if tail.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=entropies.device)
    k = max(1, min(int(tail.numel()), int(math.ceil(float(top_frac) * int(tail.numel())))))
    top = torch.topk(tail, k=k, largest=True, sorted=False).indices
    return torch.sort(top + start_clamped).values.to(dtype=torch.long)


def _cdwb_scoring_harvest_attn_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    sliding_window: Optional[int] = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Attention adapter for `harvest_during_scoring_pass`: runs fused SDPA-with-LSE directly on
    already-projected post-RoPE `(Q, K, V)` and streams 1-hop anchor mass (with `qk_cache_bytes=0`)
    or caches post-RoPE `(Q, K, LSE)` for deferred/2-hop selection.
    """
    mod_stack = _get_scoring_ctx_stacks().get(id(module))
    if not mod_stack:
        raise RuntimeError(
            "cdwb_scoring_harvest attention interface invoked outside harvest_during_scoring_pass."
        )
    if dropout != 0.0:
        raise ValueError(f"harvest_during_scoring_pass requires attention dropout=0.0, got {dropout}")
    if sliding_window is not None:
        raise ValueError(
            f"harvest_during_scoring_pass does not support sliding_window={sliding_window}."
        )
    if query.shape[2] != key.shape[2] or key.shape[2] != value.shape[2]:
        raise ValueError(
            f"harvest_during_scoring_pass requires square uncached attention, got "
            f"q={tuple(query.shape)}, k={tuple(key.shape)}, v={tuple(value.shape)}."
        )

    state = mod_stack[-1]
    _validate_causal_mask_cached(state, attention_mask, batch_size=query.shape[0], seq_len=query.shape[2])

    layer_idx: int = state["layer_idx"]
    backend: str = state["backend"]
    head_dim = int(query.shape[3])
    scale = (1.0 / math.sqrt(head_dim)) if scaling is None else float(scaling)

    dev_type = query.device.type
    compute_dtype = torch.get_autocast_dtype(dev_type) if torch.is_autocast_enabled(dev_type) else query.dtype
    q_in = query.to(dtype=compute_dtype)
    k_in = key.to(dtype=compute_dtype)
    v_in = value.to(dtype=compute_dtype)

    o, lse_all = _dense_causal_sdpa_forward_with_lse(
        q_in, k_in, v_in, sm_scale=scale, backend=backend
    )

    if state["streaming"]:
        s_dev: torch.Tensor = state["s_provided"]
        if s_dev.numel() > 0:
            q_sub = q_in.index_select(2, s_dev).contiguous()
            lse_sub = lse_all.index_select(2, s_dev).contiguous() if lse_all is not None else None
            mass_unw = cdwb_harvest_anchors(
                q_sub=q_sub,
                k_all=k_in,
                query_pos=s_dev,
                lse=lse_sub,
                sm_scale=scale,
                layer_weight=1.0,
                query_weights=None,
                backend=backend,
                validate_pos=False,
                max_q_pos=state["s_max_pos"],
            ).squeeze(0)
            state["per_layer_unweighted"][layer_idx] = mass_unw
            state["per_layer_weighted"][layer_idx] = mass_unw * state["layer_weights_list"][layer_idx]
    else:
        q_offset: int = state["q_offset"]
        target_cache_dev: torch.device = state["target_cache_dev"]
        q_store = q_in[:, :, q_offset:, :].to(device=target_cache_dev).contiguous()
        k_store = k_in.to(device=target_cache_dev).contiguous()
        lse_store = (
            lse_all[:, :, q_offset:].to(device=target_cache_dev).contiguous()
            if lse_all is not None
            else None
        )
        added_bytes = int(
            q_store.numel() * q_store.element_size()
            + k_store.numel() * k_store.element_size()
            + (lse_store.numel() * lse_store.element_size() if lse_store is not None else 0)
        )
        state["qk_cache_bytes"][0] += added_bytes
        state["cached_qk"][layer_idx] = (q_store, k_store, lse_store, scale)

    return o.transpose(1, 2).contiguous(), None


@torch.no_grad()
def harvest_during_scoring_pass(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    decision_indices: Optional[torch.Tensor] = None,
    top_frac: float = 0.05,
    response_start: int = 0,
    window_size: int = 32,
    target_ratio: float = 0.20,
    num_hops: int = 1,
    depth_power: float = 1.0,
    head_chunk: int = 256,
    cache_device: Optional[Union[torch.device, str]] = None,
    backend: str = "auto",
) -> ScoringPassHarvestResult:
    """Production zero-extra-backbone-forward anchor harvester fused into the mandatory GRPO
    scoring forward pass (`old_log_probs` + `entropies` + active set `U` in ONE backbone pass).

    Uses a lightweight `ALL_ATTENTION_FUNCTIONS` adapter (`cdwb_scoring_harvest`) directly on
    already-projected post-RoPE `(Q, K, V)` with fused SDPA-with-LSE:
      - Zero extra Q/K projections, zero redundant RoPE, zero extra LSE pass on CUDA BF16/FP16.
      - Keeps `body.config._attn_implementation` as `sdpa`/`flash_attention_2` so HF never
        materializes an unused 4D `[1, 1, T, T]` causal mask.
      - `streaming_zero_cache` (`decision_indices` provided & `num_hops == 1`): streams 1-hop
        anchor mass on-the-fly with strictly `qk_cache_bytes == 0`.
      - `deferred_qk_cache` (`decision_indices is None` or `num_hops >= 2`): caches post-RoPE
        `(Q, K, LSE)` during the single scoring pass, determines `S` from `entropies` if needed,
        harvests 1-hop/2-hop anchors, and frees the cache before returning.
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from cdwb.selection import _reverse_depth_weights, select_active_set

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"harvest_during_scoring_pass expects input_ids [1, T], got {tuple(input_ids.shape)}")
    seq_len = int(input_ids.shape[1])
    if seq_len < 2:
        raise ValueError(f"input_ids must have length >= 2 for next-token scoring, got {seq_len}")

    body, head = _get_backbone_and_head(model)
    if body is None or head is None or not hasattr(head, "weight"):
        raise NotImplementedError(
            f"{type(model).__name__}: harvest_during_scoring_pass requires a CausalLM with separate backbone and linear lm_head."
        )

    device = input_ids.device
    layers = _get_decoder_layers_compat(model)
    num_layers = len(layers)
    layer_weights = _reverse_depth_weights(num_layers, depth_power, device)
    layer_weights_list = [float(x) for x in layer_weights.detach().cpu().tolist()]

    s_provided: Optional[torch.Tensor] = None
    s_max_pos: Optional[int] = None
    if decision_indices is not None:
        raw_s = decision_indices.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        if raw_s.numel() > 0:
            s_min = int(raw_s.min().item())
            s_max = int(raw_s.max().item())
            if s_min < 0 or s_max >= seq_len - 1:
                raise ValueError(
                    f"harvest_during_scoring_pass expects decision_indices in [0, {seq_len - 2}] "
                    f"(next-token scoring positions matching old_log_probs of length T-1={seq_len - 1}); "
                    f"got min={s_min}, max={s_max} for seq_len={seq_len}."
                )
        s_clean_cpu = torch.unique(raw_s, sorted=True)
        if s_clean_cpu.numel() > 0:
            s_max_pos = int(s_clean_cpu[-1].item())
        s_provided = s_clean_cpu.to(device=device, dtype=torch.long)

    streaming = (s_provided is not None) and (int(num_hops) == 1)
    harvest_mode = "streaming_zero_cache" if streaming else "deferred_qk_cache"
    q_offset = 0
    if (not streaming) and int(num_hops) == 1 and int(response_start) > 0:
        q_offset = max(0, min(seq_len - 1, int(response_start) - 1))

    target_cache_dev = torch.device(cache_device) if cache_device is not None else device

    per_layer_unweighted = torch.zeros((num_layers, seq_len), dtype=torch.float32, device=device)
    per_layer_weighted = torch.zeros((num_layers, seq_len), dtype=torch.float32, device=device)
    cached_qk: list[Optional[tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], float]]] = [None] * num_layers
    qk_cache_bytes_box = [0]
    backbone_forward_count = 0

    if _CDWB_SCORING_HARVEST_ATTN_NAME not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS[_CDWB_SCORING_HARVEST_ATTN_NAME] = _cdwb_scoring_harvest_attn_forward

    saved_cfgs: list[tuple[Any, Any]] = []
    pushed_ids: list[int] = []
    scoring_stacks = _get_scoring_ctx_stacks()
    shared_mask_cache: dict[tuple[int, int, int, int], tuple[weakref.ref[torch.Tensor], bool]] = {}

    def _count_backbone(_mod: nn.Module, _args: tuple[Any, ...]) -> None:
        nonlocal backbone_forward_count
        backbone_forward_count += 1

    count_handle = body.register_forward_pre_hook(_count_backbone)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    try:
        # Keep body config as sdpa/flash_attention_2 so HF never materializes a 4D causal mask,
        # while routing each layer's self_attn to our zero-overhead scoring-harvest interface.
        orig_body_cfg = getattr(body, "config", None)
        if orig_body_cfg is not None:
            body_clone = copy.copy(orig_body_cfg)
            if getattr(orig_body_cfg, "_attn_implementation", None) not in ("sdpa", "flash_attention_2"):
                body_clone._attn_implementation = "sdpa"
            saved_cfgs.append((body, orig_body_cfg))
            body.config = body_clone

        for l_idx, layer in enumerate(layers):
            attn = layer.self_attn
            if getattr(attn, "sliding_window", None) is not None:
                raise NotImplementedError(
                    f"Layer {l_idx} uses sliding_window={attn.sliding_window}; not supported."
                )
            orig_attn_cfg = getattr(attn, "config", None)
            if orig_attn_cfg is not None:
                attn_clone = copy.copy(orig_attn_cfg)
                attn_clone._attn_implementation = _CDWB_SCORING_HARVEST_ATTN_NAME
                saved_cfgs.append((attn, orig_attn_cfg))
                attn.config = attn_clone

            l_state: dict[str, Any] = {
                "layer_idx": l_idx,
                "streaming": streaming,
                "s_provided": s_provided,
                "s_max_pos": s_max_pos,
                "q_offset": q_offset,
                "target_cache_dev": target_cache_dev,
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

        hidden = body(input_ids=input_ids, use_cache=False).last_hidden_state[0]
    finally:
        count_handle.remove()
        for aid in reversed(pushed_ids):
            st = scoring_stacks.get(aid)
            if st:
                st.pop()
                if not st:
                    scoring_stacks.pop(aid, None)
        for owner, orig_cfg in reversed(saved_cfgs):
            owner.config = orig_cfg

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t1 = time.perf_counter()

    old_lp, entropies = score_hidden_chunked(hidden, head, input_ids, head_chunk=head_chunk)
    del hidden

    if s_provided is not None:
        s_idx = s_provided
    else:
        s_idx = _select_top_entropy_positions(entropies, top_frac=top_frac, start=max(int(response_start) - 1, 0))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t2 = time.perf_counter()

    if streaming:
        total_w = per_layer_weighted.sum(dim=0)

        def _streaming_mass_fn(
            _q_idx: torch.Tensor,
            _qw: Optional[torch.Tensor],
            _pl_qw: Optional[torch.Tensor],
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return total_w, per_layer_weighted

        active = select_active_set(
            seq_len=seq_len,
            decision_indices=s_idx,
            attn_weights=None,
            window_size=window_size,
            target_ratio=target_ratio,
            num_hops=1,
            depth_power=depth_power,
            mode="cdwb",
            prompt_end=response_start,
            mass_query_fn=_streaming_mass_fn,
        )
    else:
        hop1_recorded = False

        def _cached_mass_fn(
            q_idx: torch.Tensor,
            qw: Optional[torch.Tensor],
            pl_qw: Optional[torch.Tensor],
        ) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal hop1_recorded
            q_dev = q_idx.to(device=device, dtype=torch.long)
            pl_scores = torch.zeros((num_layers, seq_len), dtype=torch.float32, device=device)
            if q_dev.numel() == 0:
                return torch.zeros(seq_len, dtype=torch.float32, device=device), pl_scores

            qw_norm: Optional[torch.Tensor] = None
            if pl_qw is None and qw is not None:
                qw_f = qw.to(device=device, dtype=torch.float32)
                s_val = float(qw_f.sum().item())
                qw_norm = (qw_f / s_val) if s_val > 0.0 else torch.full_like(qw_f, 1.0 / max(1, qw_f.numel()))
            pl_qw_dev = pl_qw.to(device=device, dtype=torch.float32) if pl_qw is not None else None

            for ell in range(num_layers):
                entry = cached_qk[ell]
                assert entry is not None
                q_all_l, k_all_l, lse_all_l, scale_l = entry
                q_rel = q_dev - q_offset
                if int(q_rel.min().item()) < 0:
                    raise RuntimeError(
                        f"Query index below q_offset={q_offset} in cached_qk; use num_hops>=2 or response_start=0."
                    )
                q_rel_cache = q_rel.to(device=q_all_l.device)
                q_sub_l = q_all_l.index_select(2, q_rel_cache).to(device=device)
                k_dev_l = k_all_l.to(device=device)
                lse_sub_l = (
                    lse_all_l.index_select(2, q_rel_cache).to(device=device)
                    if lse_all_l is not None
                    else None
                )

                if pl_qw_dev is not None:
                    lw = 1.0
                    qw_layer = pl_qw_dev[ell]
                else:
                    lw = float(layer_weights[ell].item())
                    qw_layer = qw_norm

                if (not hop1_recorded) and (pl_qw_dev is None) and (qw_norm is None):
                    mass_unw = cdwb_harvest_anchors(
                        q_sub=q_sub_l,
                        k_all=k_dev_l,
                        query_pos=q_dev,
                        lse=lse_sub_l,
                        sm_scale=scale_l,
                        layer_weight=1.0,
                        query_weights=None,
                        backend=backend,
                    ).squeeze(0)
                    per_layer_unweighted[ell] = mass_unw
                    pl_scores[ell] = mass_unw * lw
                    per_layer_weighted[ell] = pl_scores[ell]
                else:
                    pl_scores[ell] = cdwb_harvest_anchors(
                        q_sub=q_sub_l,
                        k_all=k_dev_l,
                        query_pos=q_dev,
                        lse=lse_sub_l,
                        sm_scale=scale_l,
                        layer_weight=lw,
                        query_weights=qw_layer,
                        backend=backend,
                    ).squeeze(0)

            if not hop1_recorded:
                hop1_recorded = True
            return pl_scores.sum(dim=0), pl_scores

        try:
            active = select_active_set(
                seq_len=seq_len,
                decision_indices=s_idx,
                attn_weights=None,
                window_size=window_size,
                target_ratio=target_ratio,
                num_hops=num_hops,
                depth_power=depth_power,
                mode="cdwb",
                prompt_end=response_start,
                mass_query_fn=_cached_mass_fn,
            )
        finally:
            cached_qk.clear()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t3 = time.perf_counter()

    return ScoringPassHarvestResult(
        old_log_probs=old_lp,
        entropies=entropies,
        decision_indices=s_idx,
        active_set=active,
        per_layer_hop1_mass=per_layer_unweighted,
        weighted_hop1_mass=per_layer_weighted,
        harvest_mode=harvest_mode,
        backbone_forward_count=backbone_forward_count,
        qk_cache_bytes=int(qk_cache_bytes_box[0]),
        timing_ms={
            "backbone_plus_harvest_ms": round((t1 - t0) * 1e3, 3),
            "lm_head_ms": round((t2 - t1) * 1e3, 3),
            "selection_ms": round((t3 - t2) * 1e3, 3),
            "total_ms": round((t3 - t0) * 1e3, 3),
        },
    )


@torch.no_grad()
def harvest_anchor_mass_streaming(
    model: nn.Module,
    input_ids: torch.Tensor,
    decision_indices: torch.Tensor,
    *,
    backend: str = "auto",
) -> torch.Tensor:
    """Streaming zero-cache 1-hop incoming attention-mass harvester (`0 B` QK cache, 1 backbone
    pass, skips `lm_head` projection).

    Works identically across Qwen2 / Qwen3 / Llama-3 / Mistral, Full-FT, `cdwb.lora.LoRALinear`,
    and PEFT LoRA, supporting both contiguous trailing spans and scattered multi-turn `S`.
    Returns float32 `[L, T]` unweighted per-layer incoming attention mass from `decision_indices`.
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from cdwb.selection import _reverse_depth_weights

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(
            f"harvest_anchor_mass_streaming expects input_ids [1, T], got {tuple(input_ids.shape)}"
        )
    seq_len = int(input_ids.shape[1])
    device = input_ids.device
    body, _ = _get_backbone_and_head(model)
    layers = _get_decoder_layers_compat(model)
    num_layers = len(layers)

    raw_s = decision_indices.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    valid_s = raw_s[(raw_s >= 0) & (raw_s < seq_len)]
    s_clean_cpu = torch.unique(valid_s, sorted=True)
    s_max_pos = int(s_clean_cpu[-1].item()) if s_clean_cpu.numel() > 0 else None
    s_provided = s_clean_cpu.to(device=device, dtype=torch.long)

    per_layer_unweighted = torch.zeros((num_layers, seq_len), dtype=torch.float32, device=device)
    if s_provided.numel() == 0 or seq_len == 0:
        return per_layer_unweighted

    layer_weights = _reverse_depth_weights(num_layers, 1.0, device)
    layer_weights_list = [float(x) for x in layer_weights.detach().cpu().tolist()]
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
            if getattr(attn, "sliding_window", None) is not None:
                raise NotImplementedError(
                    f"Layer {l_idx} uses sliding_window={attn.sliding_window}; not supported."
                )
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

    return per_layer_unweighted
