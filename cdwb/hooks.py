"""PyTorch detach hooks & lightweight query-subset attention extraction for CDWB.

Implements the exact multi-layer KV-detach semantics of Causal Decision-Window
Backprop (CDWB) on HuggingFace Qwen2 / Qwen3 / Llama decoder-only Transformers:
- Forward pass is 100% dense and bit-identical (works with eager, SDPA, FA2, GQA, RoPE, QK-Norm).
- At every layer l, K and V projections (and k_norm if present, e.g. Qwen3) for inactive
  tokens (~active_mask) are wrapped with `torch.where(mask_bc, t, t.detach())`.
- Whenever the loss is supported strictly on decision tokens S ⊆ U (`active_mask`),
  downward induction guarantees dL/dh_l[~active_mask] == 0 identically at every layer l.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import torch
import torch.nn as nn


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the decoder layer ModuleList for Qwen2/Qwen3/Llama/Mistral/GPT-style models."""
    candidates = [
        ("model", "layers"),
        ("layers",),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    ]
    for path in candidates:
        cur: Any = model
        found = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                found = False
                break
        if found and isinstance(cur, nn.ModuleList):
            return cur
    raise ValueError(
        f"Could not locate decoder layers on model of type {type(model).__name__}. "
        "Expected model.model.layers, model.layers, or model.transformer.h."
    )


def _normalize_active_mask(
    active_mask: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Return a bool mask of shape [B, T] on `device`."""
    mask = active_mask.to(device=device, dtype=torch.bool)
    if mask.ndim == 1:
        if mask.shape[0] != seq_len:
            raise ValueError(
                f"1D active_mask length {mask.shape[0]} does not match seq_len {seq_len}."
            )
        mask = mask.unsqueeze(0).expand(batch_size, seq_len)
    elif mask.ndim == 2:
        if mask.shape[0] == 1 and batch_size > 1:
            mask = mask.expand(batch_size, seq_len)
        elif mask.shape != (batch_size, seq_len):
            raise ValueError(
                f"2D active_mask shape {tuple(mask.shape)} does not match ({batch_size}, {seq_len})."
            )
    else:
        raise ValueError(f"active_mask must be 1D [T] or 2D [B, T], got shape {tuple(mask.shape)}.")
    return mask


#: Explicit tensor layouts understood by the KV-detach hooks (B = batch, T = sequence,
#: H = key/value heads, D / d = feature dims).
KV_LAYOUTS = ("BTD", "BTHD", "BHTD")


def _broadcast_mask_for_tensor(
    tensor: torch.Tensor,
    mask_bt: torch.Tensor,
    layout: Optional[str] = None,
) -> torch.Tensor:
    """Broadcast a [B, T] bool mask against a K/V tensor whose layout is stated by the caller.

    Args:
        tensor: 3-D `[B, T, D]` or 4-D `[B, T, H, d]` / `[B, H, T, d]` tensor.
        mask_bt: Bool mask of shape `[B, T]`.
        layout: One of `KV_LAYOUTS`. `"BTD"` -> `[B, T, D]`, `"BTHD"` -> `[B, T, H, d]`,
            `"BHTD"` -> `[B, H, T, d]`. The tensor shape is validated against the layout and an
            error is raised on mismatch (nothing is guessed).
            `None` selects the LEGACY size-comparison heuristic, which is ambiguous for 4-D tensors
            when T equals the number of heads (it then silently assumes `[B, T, H, d]`). It is kept
            only for backward compatibility; all hook sites in this module pass an explicit layout.
    """
    bsz, seq_len = mask_bt.shape
    if layout is not None:
        if layout not in KV_LAYOUTS:
            raise ValueError(f"Unknown KV layout {layout!r}; expected one of {KV_LAYOUTS}.")
        if tensor.ndim != len(layout):
            raise ValueError(
                f"KV layout {layout!r} expects a {len(layout)}-D tensor, got shape {tuple(tensor.shape)}."
            )
        t_axis = layout.index("T")
        if tensor.shape[0] != bsz or tensor.shape[t_axis] != seq_len:
            raise ValueError(
                f"Tensor shape {tuple(tensor.shape)} is inconsistent with declared layout {layout!r} "
                f"and active_mask [B={bsz}, T={seq_len}]."
            )
        if layout == "BTD":
            return mask_bt.unsqueeze(-1)
        if layout == "BTHD":
            return mask_bt.unsqueeze(-1).unsqueeze(-1)
        return mask_bt.unsqueeze(1).unsqueeze(-1)  # "BHTD"

    # ---- legacy heuristic (layout=None) ----
    if tensor.ndim == 3:
        # Standard projection output: [B, T, D]
        if tensor.shape[0] != bsz or tensor.shape[1] != seq_len:
            raise ValueError(
                f"Expected 3D tensor [B={bsz}, T={seq_len}, D], got {tuple(tensor.shape)}."
            )
        return mask_bt.unsqueeze(-1)
    if tensor.ndim == 4:
        # Qwen3 k_norm output is [B, T, H_kv, d_h]; transposed K/V is [B, H_kv, T, d_h].
        if tensor.shape[0] == bsz and tensor.shape[1] == seq_len:
            return mask_bt.unsqueeze(-1).unsqueeze(-1)
        if tensor.shape[0] == bsz and tensor.shape[2] == seq_len:
            return mask_bt.unsqueeze(1).unsqueeze(-1)
        raise ValueError(
            f"Cannot align 4D tensor shape {tuple(tensor.shape)} with mask [B={bsz}, T={seq_len}]."
        )
    raise ValueError(f"Unsupported tensor rank {tensor.ndim} for CDWB KV detach hook.")


def _detach_inactive(
    tensor: torch.Tensor,
    active_mask: torch.Tensor,
    layout: Optional[str] = None,
) -> torch.Tensor:
    """Keep forward values bit-identical while zeroing backward gradient on ~active_mask.

    Returns `torch.where(mask, tensor, tensor.detach())`, or `tensor` itself when it does not
    require grad (e.g. inside `torch.no_grad()`).

    Args:
        tensor: K or V tensor (see `layout`).
        active_mask: Bool mask `[T]` or `[B, T]`.
        layout: Explicit layout, one of `KV_LAYOUTS` (see `_broadcast_mask_for_tensor`). `None`
            falls back to the legacy shape-guessing heuristic (ambiguous when T == #heads).
    """
    if not tensor.requires_grad:
        return tensor
    if layout is not None:
        if layout not in KV_LAYOUTS:
            raise ValueError(f"Unknown KV layout {layout!r}; expected one of {KV_LAYOUTS}.")
        if tensor.ndim != len(layout):
            raise ValueError(
                f"KV layout {layout!r} expects a {len(layout)}-D tensor, got shape {tuple(tensor.shape)}."
            )
        bsz = tensor.shape[0]
        seq_len = tensor.shape[layout.index("T")]
    elif tensor.ndim == 3:
        bsz, seq_len = tensor.shape[0], tensor.shape[1]
    elif tensor.ndim == 4:
        bsz = tensor.shape[0]
        seq_len = active_mask.shape[-1]
    else:
        raise ValueError(f"Unexpected tensor rank {tensor.ndim} in _detach_inactive.")
    mask_bt = _normalize_active_mask(active_mask, bsz, seq_len, tensor.device)
    mask_bc = _broadcast_mask_for_tensor(tensor, mask_bt, layout=layout)
    return torch.where(mask_bc, tensor, tensor.detach())


#: Supported values of `CDWBContext(hidden_grad_reduce=...)`.
HIDDEN_GRAD_REDUCTIONS = (None, "token_norm")


def validate_nested_active_masks(masks: Sequence[torch.Tensor]) -> None:
    """Validate top-down monotone nesting `U_{l+1} ⊆ U_l` across `L` per-layer bool masks."""
    if len(masks) == 0:
        raise ValueError("Per-layer active masks must be non-empty.")
    ref_shape = tuple(masks[0].shape)
    if masks[0].ndim not in (1, 2):
        raise ValueError(f"Each per-layer active_mask must be 1D [T] or 2D [B, T], got {ref_shape}.")
    for l_idx, m in enumerate(masks):
        if tuple(m.shape) != ref_shape:
            raise ValueError(
                f"Per-layer active_mask shape mismatch at layer {l_idx}: {tuple(m.shape)} vs {ref_shape}."
            )
    for l_idx in range(len(masks) - 1):
        upper = masks[l_idx + 1].to(dtype=torch.bool)
        lower = masks[l_idx].to(device=upper.device, dtype=torch.bool)
        if bool((upper & ~lower).any().item()):
            raise ValueError(
                f"Top-down nesting violated between layer {l_idx + 1} and layer {l_idx}: "
                "expected U_{l+1} ⊆ U_l (every token active in layer l+1 must be active in layer l)."
            )


def validate_nested_pos_u(pos_list: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Normalize per-layer 1D active-index tensors to sorted unique CPU `long` tensors and
    validate top-down monotone nesting `U_{l+1} ⊆ U_l`.
    """
    if len(pos_list) == 0:
        raise ValueError("pos_u_per_layer must be non-empty.")
    norm: list[torch.Tensor] = []
    for l_idx, p in enumerate(pos_list):
        t = p.detach().to(device="cpu", dtype=torch.long)
        if t.ndim != 1:
            raise ValueError(f"pos_u_per_layer[{l_idx}] must be 1D, got shape {tuple(t.shape)}.")
        norm.append(torch.unique(t, sorted=True))
    for l_idx in range(len(norm) - 1):
        upper = norm[l_idx + 1]
        lower = norm[l_idx]
        if upper.numel() > 0:
            if lower.numel() == 0 or not bool(torch.isin(upper, lower).all().item()):
                raise ValueError(
                    f"Top-down nesting violated between layer {l_idx + 1} and layer {l_idx}: "
                    "expected U_{l+1} ⊆ U_l."
                )
    return norm


class CDWBContext:
    """Context manager enforcing exact CDWB KV-detach semantics across all decoder layers.

    Supports either a single shared `active_mask` across all layers OR top-down nested per-layer
    causal cones (`active_mask_per_layer` / `pos_u_per_layer` with `S ⊆ U_{L-1} ⊆ ... ⊆ U_0`).

    Usage:
        with CDWBContext(model, active_mask, record_hidden_grads=True) as ctx:
            out = model(input_ids=input_ids)
            loss = compute_rlvr_loss_on_S(out.logits, ...)
            loss.backward()                      # call backward INSIDE the context (see below)
        is_zero, max_abs = verify_inactive_grad_zero(ctx.hidden_grads, active_mask)

    Hook sites and tensor layouts (stated explicitly, never guessed from sizes):
      * `k_proj` / `v_proj` outputs are 3-D `[B, T, D_kv]` (`"BTD"`).
      * `k_norm` (Qwen3 QK-norm): in the installed `transformers` Qwen3 source
        (`Qwen3Attention.forward`) the norm is applied as
        `self.k_norm(self.k_proj(hidden_states).view(B, T, -1, head_dim)).transpose(1, 2)`,
        i.e. its output is `[B, T, H_kv, d_h]` (`"BTHD"`, the default of `k_norm_layout`).
        A 3-D k_norm output is treated as `"BTD"`. Hooking `k_norm` in addition to `k_proj` makes
        `k_norm.weight` receive gradient only through ACTIVE keys (its gradient through inactive
        keys is cut, exactly like every other parameter on the K path).
      * Fused GPT-2 style `c_attn`: the K and V thirds of the `[B, T, 3D]` output (`"BTD"`).

    Hidden-gradient recording (`record_hidden_grads=True`):
      * `hidden_grads[l]` is dL/d(output of decoder layer l), shape `[B, T, d]` (or `[B, T, 1]`
        per-token L2 norms in float32 when `hidden_grad_reduce="token_norm"`, which is all that
        `verify_inactive_grad_zero` and the leak diagnostics need and is `d` times smaller).
      * A fresh `hidden_grads` dict is started whenever `model` (the module passed to this
        context) begins a forward call with autograd enabled; a `torch.no_grad()` forward does
        not reset it. Gradients arriving later for an OLDER forward's graph are written to that
        older forward's dict, never mixed into the current one. Decoder-layer forward hooks never
        clear anything, so re-running layers during backward (gradient checkpointing) cannot wipe
        recorded gradients. If you call sub-modules directly (not `model(...)`), nothing is
        reset automatically: entries are simply overwritten by the latest backward.

    Gradient (activation) checkpointing — verified against the installed transformers source
    (`modeling_layers.GradientCheckpointingLayer`, `PreTrainedModel.activation_checkpointing_enable`):
      * Checkpointing is only active when `layer.gradient_checkpointing and layer.training and
        torch.is_grad_enabled()`, i.e. it REQUIRES `model.train()`; in `model.eval()` the flag is
        silently ignored. The default is `use_reentrant=False`.
      * The K/V sub-module hooks run inside the checkpointed function, so the backward-time
        recomputation needs these hooks to still be installed: `loss.backward()` MUST be called
        inside the `with` block.
          - `use_reentrant=False` (default): leaving the context before backward makes torch raise
            `CheckpointError` ("A different number of tensors was saved ...") — loud, not silent.
          - `use_reentrant=True`: the first pass runs under `no_grad` and the detach is applied
            only during the backward replay. Leaving the context first would silently yield the
            EXACT (non-CDWB) gradient, so `__exit__` raises `RuntimeError` when it sees deferred
            K/V calls that were never replayed. This guard is best-effort (it relies on seeing a
            grad-enabled forward of `model` or of a decoder layer).

    Args:
        model: Decoder-only Transformer (CausalLM wrapper or base model).
        active_mask: Bool mask `[T]` or `[B, T]`, True = token in U (shared across layers).
        record_hidden_grads: Record per-layer hidden-state gradients into `hidden_grads`.
        hidden_grad_reduce: `None` (store full `[B, T, d]` clones, default) or `"token_norm"`
            (store float32 `[B, T, 1]` per-token L2 norms).
        k_norm_layout: Layout of a 4-D `k_norm` output; `"BTHD"` (Qwen3) or `"BHTD"`.
        active_mask_per_layer: Optional per-layer bool masks (`[L, T]` tensor or length-`L` sequence
            of `[T]` / `[B, T]` bool tensors) for top-down nested causal cones.
        pos_u_per_layer: Optional length-`L` sequence of 1D sorted active-token index tensors.
        enforce_nested: If True (default), validate monotone top-down nesting `U_{l+1} ⊆ U_l`.
    """

    def __init__(
        self,
        model: nn.Module,
        active_mask: Optional[torch.Tensor] = None,
        record_hidden_grads: bool = False,
        hidden_grad_reduce: Optional[str] = None,
        k_norm_layout: str = "BTHD",
        *,
        active_mask_per_layer: Optional[Union[torch.Tensor, Sequence[torch.Tensor]]] = None,
        pos_u_per_layer: Optional[Sequence[torch.Tensor]] = None,
        enforce_nested: bool = True,
    ) -> None:
        if hidden_grad_reduce not in HIDDEN_GRAD_REDUCTIONS:
            raise ValueError(
                f"hidden_grad_reduce must be one of {HIDDEN_GRAD_REDUCTIONS}, got {hidden_grad_reduce!r}."
            )
        if k_norm_layout not in ("BTHD", "BHTD"):
            raise ValueError(f"k_norm_layout must be 'BTHD' or 'BHTD', got {k_norm_layout!r}.")
        n_specs = sum(x is not None for x in (active_mask, active_mask_per_layer, pos_u_per_layer))
        if n_specs != 1:
            raise ValueError(
                "Provide exactly one of `active_mask`, `active_mask_per_layer`, or `pos_u_per_layer`."
            )

        self.model = model
        self.active_mask: Optional[torch.Tensor] = None
        self._masks_per_layer: Optional[list[torch.Tensor]] = None
        self._pos_u_per_layer: Optional[list[torch.Tensor]] = None
        self._pos_mask_cache: dict[tuple[int, int, str], torch.Tensor] = {}

        if active_mask is not None:
            self.active_mask = active_mask.detach().to(dtype=torch.bool)
        elif active_mask_per_layer is not None:
            if isinstance(active_mask_per_layer, torch.Tensor):
                if active_mask_per_layer.ndim != 2:
                    raise ValueError(
                        f"Tensor active_mask_per_layer must be 2D [L, T], got {tuple(active_mask_per_layer.shape)}."
                    )
                masks_list = [
                    active_mask_per_layer[i].detach().to(dtype=torch.bool)
                    for i in range(active_mask_per_layer.shape[0])
                ]
            else:
                masks_list = [m.detach().to(dtype=torch.bool) for m in active_mask_per_layer]
            if enforce_nested:
                validate_nested_active_masks(masks_list)
            self._masks_per_layer = masks_list
        else:
            assert pos_u_per_layer is not None
            if enforce_nested:
                self._pos_u_per_layer = validate_nested_pos_u(pos_u_per_layer)
            else:
                if len(pos_u_per_layer) == 0:
                    raise ValueError("pos_u_per_layer must be non-empty.")
                self._pos_u_per_layer = []
                for l_idx, p in enumerate(pos_u_per_layer):
                    t = p.detach().to(device="cpu", dtype=torch.long)
                    if t.ndim != 1:
                        raise ValueError(f"pos_u_per_layer[{l_idx}] must be 1D, got shape {tuple(t.shape)}.")
                    self._pos_u_per_layer.append(torch.unique(t, sorted=True))

        self.record_hidden_grads = record_hidden_grads
        self.hidden_grad_reduce = hidden_grad_reduce
        self.k_norm_layout = k_norm_layout
        self.hidden_grads: dict[int, torch.Tensor] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        # Bookkeeping for the reentrant-checkpointing guard (see class docstring).
        self._model_grad_forward_depth = 0
        self._layer_grad_forward: dict[int, bool] = {}
        self._pending_deferred_kv = 0

    def _get_layer_mask(self, layer_idx: int, seq_len: int, device: torch.device) -> torch.Tensor:
        if self.active_mask is not None:
            return self.active_mask
        if self._masks_per_layer is not None:
            return self._masks_per_layer[layer_idx]
        assert self._pos_u_per_layer is not None
        key = (layer_idx, seq_len, str(device))
        cached = self._pos_mask_cache.get(key)
        if cached is not None:
            return cached
        pos_cpu = self._pos_u_per_layer[layer_idx]
        if pos_cpu.numel() > 0:
            p_min = int(pos_cpu[0].item())
            p_max = int(pos_cpu[-1].item())
            if p_min < 0 or p_max >= seq_len:
                raise ValueError(
                    f"pos_u_per_layer[{layer_idx}] out of bounds for seq_len={seq_len}: [{p_min}, {p_max}]."
                )
        mask = torch.zeros(seq_len, dtype=torch.bool)
        if pos_cpu.numel() > 0:
            mask[pos_cpu] = True
        mask_dev = mask.to(device=device)
        self._pos_mask_cache[key] = mask_dev
        return mask_dev

    # ------------------------------------------------------------------ K/V detach hooks
    def _detach_kv(self, tensor: torch.Tensor, layout: str, layer_idx: int) -> torch.Tensor:
        if tensor.requires_grad:
            if self._pending_deferred_kv > 0:
                self._pending_deferred_kv -= 1
            seq_len = tensor.shape[layout.index("T")]
            layer_mask = self._get_layer_mask(layer_idx, seq_len, tensor.device)
            return _detach_inactive(tensor, layer_mask, layout=layout)
        # No grad on this tensor. If the enclosing model / decoder-layer call started with autograd
        # enabled but autograd is disabled here, a reentrant checkpoint deferred this computation
        # to backward time: remember that a replay (with these hooks installed) is still owed.
        outer_grad = self._model_grad_forward_depth > 0 or self._layer_grad_forward.get(layer_idx, False)
        if outer_grad and not torch.is_grad_enabled():
            self._pending_deferred_kv += 1
        return tensor

    def _make_kv_hook(self, layout: str = "BTD", layer_idx: int = -1, layout_4d: Optional[str] = None):
        """Forward hook detaching inactive positions of a module output with a declared layout.

        `layout` applies to 3-D outputs; `layout_4d` (if given) applies to 4-D outputs.
        """

        def _pick(t: torch.Tensor) -> str:
            if t.ndim == 4:
                if layout_4d is None:
                    raise ValueError(
                        f"CDWB hook on layer {layer_idx} declared layout {layout!r} but received a "
                        f"4-D tensor of shape {tuple(t.shape)}."
                    )
                return layout_4d
            return layout

        def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
            if isinstance(output, torch.Tensor):
                return self._detach_kv(output, _pick(output), layer_idx)
            if isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], torch.Tensor):
                return (self._detach_kv(output[0], _pick(output[0]), layer_idx),) + output[1:]
            return output

        return _hook

    # ------------------------------------------------------------------ hidden-grad recording
    def _reduce_hidden_grad(self, grad: torch.Tensor) -> torch.Tensor:
        if self.hidden_grad_reduce == "token_norm":
            return grad.detach().float().norm(dim=-1, keepdim=True)
        return grad.detach().clone()

    def _make_layer_grad_hook(self, layer_idx: int):
        def _fwd_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
            # NOTE: never clear `self.hidden_grads` here. Under gradient checkpointing a layer may
            # be re-run during backward (layer 0 last), which must not wipe recorded gradients.
            hidden = output[0] if isinstance(output, tuple) else output
            if isinstance(hidden, torch.Tensor) and hidden.requires_grad:
                store = self.hidden_grads  # dict of the forward pass this tensor belongs to

                def _save_grad(grad: torch.Tensor) -> None:
                    store[layer_idx] = self._reduce_hidden_grad(grad)

                hidden.register_hook(_save_grad)
            return output

        return _fwd_hook

    def _make_layer_pre_hook(self, layer_idx: int):
        def _pre_hook(_module: nn.Module, _args: tuple[Any, ...]) -> None:
            self._layer_grad_forward[layer_idx] = torch.is_grad_enabled()

        return _pre_hook

    def _model_pre_hook(self, _module: nn.Module, _args: tuple[Any, ...]) -> None:
        if torch.is_grad_enabled():
            self._model_grad_forward_depth += 1
            if self.record_hidden_grads and self._model_grad_forward_depth == 1:
                # New grad-enabled forward pass: start a fresh record (older graphs keep theirs).
                self.hidden_grads = {}

    def _model_post_hook(self, _module: nn.Module, _args: tuple[Any, ...], _output: Any) -> None:
        if torch.is_grad_enabled() and self._model_grad_forward_depth > 0:
            self._model_grad_forward_depth -= 1

    def __enter__(self) -> "CDWBContext":
        layers = get_decoder_layers(self.model)
        if self._masks_per_layer is not None and len(self._masks_per_layer) != len(layers):
            raise ValueError(
                f"active_mask_per_layer has {len(self._masks_per_layer)} entries, expected {len(layers)} decoder layers."
            )
        if self._pos_u_per_layer is not None and len(self._pos_u_per_layer) != len(layers):
            raise ValueError(
                f"pos_u_per_layer has {len(self._pos_u_per_layer)} entries, expected {len(layers)} decoder layers."
            )
        self.hidden_grads = {}
        self._model_grad_forward_depth = 0
        self._layer_grad_forward = {}
        self._pending_deferred_kv = 0
        try:
            self._install_hooks(layers)
        except Exception:
            self._remove_hooks()
            raise
        return self

    def _install_hooks(self, layers: nn.ModuleList) -> None:
        self._handles.append(self.model.register_forward_pre_hook(self._model_pre_hook))
        self._handles.append(self.model.register_forward_hook(self._model_post_hook, always_call=True))

        for layer_idx, layer in enumerate(layers):
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                attn = getattr(layer, "attn", None)
            if attn is None:
                raise ValueError(f"Decoder layer {layer_idx} has no `self_attn` or `attn` module.")

            self._handles.append(layer.register_forward_pre_hook(self._make_layer_pre_hook(layer_idx)))

            hooked_any = False
            for proj_name in ("k_proj", "v_proj"):
                proj = getattr(attn, proj_name, None)
                if isinstance(proj, nn.Module):
                    # k_proj / v_proj (nn.Linear on [B, T, D]) -> [B, T, D_kv].
                    self._handles.append(
                        proj.register_forward_hook(self._make_kv_hook("BTD", layer_idx))
                    )
                    hooked_any = True

            # Qwen3 applies learnable RMSNorm `k_norm` AFTER `k_proj`, on the [B, T, H_kv, d_h] view.
            # Hooking `k_norm` too ensures `k_norm.weight` receives zero gradient from ~active_mask.
            k_norm = getattr(attn, "k_norm", None)
            if isinstance(k_norm, nn.Module):
                self._handles.append(
                    k_norm.register_forward_hook(
                        self._make_kv_hook("BTD", layer_idx, layout_4d=self.k_norm_layout)
                    )
                )

            # Fallback for fused QKV projections (e.g. GPT-2 c_attn)
            if not hooked_any:
                c_attn = getattr(attn, "c_attn", None)
                if isinstance(c_attn, nn.Module):
                    def _fused_qkv_hook(
                        _m: nn.Module,
                        _in: tuple[Any, ...],
                        out: torch.Tensor,
                        _layer_idx: int = layer_idx,
                    ) -> torch.Tensor:
                        q, k, v = out.chunk(3, dim=-1)
                        k = self._detach_kv(k, "BTD", _layer_idx)
                        v = self._detach_kv(v, "BTD", _layer_idx)
                        return torch.cat([q, k, v], dim=-1)

                    self._handles.append(c_attn.register_forward_hook(_fused_qkv_hook))
                    hooked_any = True

            if not hooked_any:
                raise ValueError(
                    f"Could not find k_proj/v_proj (or c_attn) on attention module of layer {layer_idx}."
                )

            if self.record_hidden_grads:
                self._handles.append(layer.register_forward_hook(self._make_layer_grad_hook(layer_idx)))

    def _remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._remove_hooks()
        pending = self._pending_deferred_kv
        self._pending_deferred_kv = 0
        if exc_type is None and pending > 0:
            raise RuntimeError(
                f"CDWBContext exited with {pending} K/V projection call(s) that ran without autograd "
                "inside a grad-enabled forward and were never replayed. This is what reentrant "
                "gradient checkpointing (use_reentrant=True) does: the detach is applied only when "
                "the layer is recomputed during backward, so calling backward() after leaving the "
                "context would silently produce the EXACT gradient instead of the CDWB gradient. "
                "Call loss.backward() inside the `with CDWBContext(...)` block (or wrap forwards "
                "that are never back-propagated in torch.no_grad())."
            )


def verify_inactive_grad_zero(
    hidden_grads: dict[int, torch.Tensor],
    active_mask: Optional[Union[torch.Tensor, Sequence[torch.Tensor], Mapping[int, torch.Tensor]]] = None,
    atol: float = 1e-7,
    *,
    active_mask_per_layer: Optional[Union[torch.Tensor, Sequence[torch.Tensor], Mapping[int, torch.Tensor]]] = None,
) -> tuple[bool, float]:
    """Verify that recorded hidden-state gradients on ~active_mask are zero at every layer.

    Args:
        hidden_grads: Mapping from layer index -> gradient tensor of shape [B, T, d] or [T, d].
        active_mask: Shared bool mask of shape [T] or [B, T], OR a sequence/mapping of per-layer
            masks when `active_mask_per_layer` is not given.
        atol: Maximum permitted absolute inactive gradient magnitude.
        active_mask_per_layer: Explicit per-layer masks (`[L, T]` bool tensor, length-`L` sequence,
            or `{layer_idx: mask}` mapping) for top-down nested causal cones.

    Returns:
        (is_zero, max_abs_inactive_grad).
    """
    if not hidden_grads:
        raise ValueError(
            "hidden_grads is empty. Pass `record_hidden_grads=True` to CDWBContext and run backward()."
        )
    if (active_mask is None) == (active_mask_per_layer is None):
        raise ValueError("Provide exactly one of `active_mask` or `active_mask_per_layer`.")

    per_layer_source: Optional[Union[torch.Tensor, Sequence[torch.Tensor], Mapping[int, torch.Tensor]]] = (
        active_mask_per_layer
    )
    shared_mask: Optional[torch.Tensor] = None
    if per_layer_source is None:
        if isinstance(active_mask, torch.Tensor):
            shared_mask = active_mask
        else:
            per_layer_source = active_mask

    max_abs = 0.0
    for layer_idx, grad in sorted(hidden_grads.items()):
        if grad.ndim == 2:
            grad_bt = grad.unsqueeze(0)
        elif grad.ndim == 3:
            grad_bt = grad
        else:
            raise ValueError(f"Expected 2D [T, d] or 3D [B, T, d] grad, got {tuple(grad.shape)}.")

        if shared_mask is not None:
            layer_mask = shared_mask
        elif isinstance(per_layer_source, Mapping):
            layer_mask = per_layer_source[layer_idx]
        elif isinstance(per_layer_source, torch.Tensor):
            if per_layer_source.ndim != 2:
                raise ValueError(
                    f"Tensor active_mask_per_layer must be 2D [L, T], got {tuple(per_layer_source.shape)}."
                )
            layer_mask = per_layer_source[layer_idx]
        else:
            assert per_layer_source is not None
            layer_mask = per_layer_source[layer_idx]

        bsz, seq_len, _ = grad_bt.shape
        mask_bt = _normalize_active_mask(layer_mask, bsz, seq_len, grad_bt.device)
        inactive_mask = ~mask_bt
        if inactive_mask.any():
            inact_vals = grad_bt[inactive_mask]
            if not bool(torch.isfinite(inact_vals).all().item()):
                bad_val = float("nan") if bool(torch.isnan(inact_vals).any().item()) else float("inf")
                return False, bad_val
            layer_max = float(inact_vals.abs().max().item())
            if layer_max > max_abs:
                max_abs = layer_max

    return (max_abs <= atol), max_abs


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings to x of shape [B, H, L, d_h] with cos/sin of [B, L, d_h] or [1, L, d_h]."""
    if cos.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return (x * cos) + (_rotate_half(x) * sin)


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    bsz, num_kv_heads, seq_len, head_dim = hidden_states.shape
    expanded = hidden_states[:, :, None, :, :].expand(bsz, num_kv_heads, n_rep, seq_len, head_dim)
    return expanded.reshape(bsz, num_kv_heads * n_rep, seq_len, head_dim)


def _infer_head_counts(model: nn.Module, attn: nn.Module, head_dim: int) -> tuple[int, int]:
    """Infer (num_query_heads, num_kv_heads) robustly across transformers 4.45–5.x."""
    cfg = getattr(model, "config", None)
    num_q = getattr(attn, "num_heads", None)
    if num_q is None and cfg is not None:
        num_q = getattr(cfg, "num_attention_heads", None)
    if num_q is None:
        num_q = attn.q_proj.out_features // head_dim

    num_kv = getattr(attn, "num_key_value_heads", None)
    if num_kv is None and cfg is not None:
        num_kv = getattr(cfg, "num_key_value_heads", num_q)
    if num_kv is None:
        num_kv = attn.k_proj.out_features // head_dim
    return int(num_q), int(num_kv)


def _infer_head_dim(model: nn.Module, attn: nn.Module) -> int:
    head_dim = getattr(attn, "head_dim", None)
    if head_dim is not None:
        return int(head_dim)
    cfg = getattr(model, "config", None)
    if cfg is not None:
        if getattr(cfg, "head_dim", None) is not None:
            return int(cfg.head_dim)
        return int(cfg.hidden_size // cfg.num_attention_heads)
    raise ValueError("Unable to determine attention head_dim.")


def _get_rotary_cos_sin(
    model: nn.Module,
    attn: nn.Module,
    hidden_states: torch.Tensor,
    kwargs: dict[str, Any],
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Retrieve (cos, sin) of shape [B, T, d_h] from kwargs or model/attn rotary_emb."""
    pos_emb = kwargs.get("position_embeddings", None)
    if pos_emb is not None and isinstance(pos_emb, tuple) and len(pos_emb) == 2:
        return pos_emb[0], pos_emb[1]

    rotary = getattr(attn, "rotary_emb", None)
    if rotary is None and hasattr(model, "model"):
        rotary = getattr(model.model, "rotary_emb", None)
    if rotary is None:
        return None

    bsz, seq_len = hidden_states.shape[:2]
    pos_ids = kwargs.get("position_ids", None)
    if pos_ids is None:
        pos_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0).expand(bsz, seq_len)

    try:
        out = rotary(hidden_states, pos_ids)
        if isinstance(out, tuple) and len(out) == 2:
            return out[0], out[1]
    except TypeError:
        pass
    return None


def _query_chunks(q_idx: torch.Tensor, query_chunk_size: Optional[int]) -> list[torch.Tensor]:
    """Split a 1D LongTensor of query positions into consecutive chunks (one chunk if size is None)."""
    if query_chunk_size is None:
        return [q_idx]
    size = int(query_chunk_size)
    if size <= 0:
        raise ValueError(f"query_chunk_size must be a positive int or None, got {query_chunk_size}.")
    if q_idx.numel() == 0:
        return [q_idx]
    return list(torch.split(q_idx, size))


def _run_query_attention_pass(
    model: nn.Module,
    input_ids: torch.Tensor,
    q_idx: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    query_chunk_size: Optional[int],
    reduce_fn: Callable[[torch.Tensor], torch.Tensor],
    output_device: Optional[torch.device | str],
) -> list[torch.Tensor]:
    """One dense `no_grad` forward that streams exact attention rows through `reduce_fn`.

    For every decoder layer and every chunk of query positions, the exact causal attention
    probabilities `probs` of shape `[B, H, c, T]` (float32, `c <= query_chunk_size`) are computed
    from that layer's actual input hidden states, immediately mapped through
    `reduce_fn(probs) -> [B, H', c, ...]`, moved to `output_device`, and released before the next
    chunk is computed. Per-layer results are the chunk results concatenated along dim 2.

    Peak transient memory on the model device is therefore two `[B, H, c, T]` float32 tensors
    (pre-softmax scores and probabilities) plus one layer's K states `[B, H, T, d_h]` float32,
    independent of the number of layers and of |Q|. The retained memory is whatever `reduce_fn`
    returns.

    Supports Qwen2 / Qwen3 (QK-norm) / Llama style attention modules with `q_proj`/`k_proj`,
    GQA and RoPE. Other architectures fall back to `output_attentions=True`, which materialises
    full `[B, H, T, T]` attention for all layers at once (NOT memory bounded).

    Not supported (raises): sliding-window attention layers (`attn.sliding_window` set).
    """
    bsz, seq_len = input_ids.shape
    device = input_ids.device
    layers = get_decoder_layers(model)
    first_attn = getattr(layers[0], "self_attn", None)
    can_use_fast_qk = (
        first_attn is not None
        and hasattr(first_attn, "q_proj")
        and hasattr(first_attn, "k_proj")
    )
    chunks = _query_chunks(q_idx, query_chunk_size)

    def _emit(reduced: torch.Tensor) -> torch.Tensor:
        return reduced.to(output_device) if output_device is not None else reduced

    if not can_use_fast_qk:
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
            use_cache=False,
        )
        results = []
        for a in out.attentions:
            parts = [_emit(reduce_fn(a[:, :, chunk, :].float())) for chunk in chunks]
            results.append(parts[0] if len(parts) == 1 else torch.cat(parts, dim=2))
        return results

    extracted: list[Optional[torch.Tensor]] = [None] * len(layers)
    handles: list[torch.utils.hooks.RemovableHandle] = []

    k_pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)  # [1, T]

    pad_block: Optional[torch.Tensor] = None
    if attention_mask is not None:
        am = attention_mask.to(device=device)
        if am.ndim == 1:
            am = am.unsqueeze(0)
        pad_block = (am == 0).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]

    def _make_pre_hook(layer_idx: int, attn_mod: nn.Module):
        if getattr(attn_mod, "sliding_window", None) is not None:
            raise NotImplementedError(
                f"Layer {layer_idx} uses sliding-window attention (sliding_window="
                f"{attn_mod.sliding_window}); the fast query-subset attention path assumes full "
                "causal attention and would return wrong weights."
            )
        head_dim = _infer_head_dim(model, attn_mod)
        num_q_heads, num_kv_heads = _infer_head_counts(model, attn_mod, head_dim)
        num_kv_groups = num_q_heads // num_kv_heads
        scale = getattr(attn_mod, "scaling", 1.0 / math.sqrt(head_dim))

        def _pre_hook(_module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden_states = args[0] if len(args) > 0 else kwargs["hidden_states"]

            # Keys for ALL positions, computed once per layer: [B, H_q, T, d_h] float32.
            k_proj_out = attn_mod.k_proj(hidden_states).view(bsz, seq_len, num_kv_heads, head_dim)
            k_norm = getattr(attn_mod, "k_norm", None)
            if isinstance(k_norm, nn.Module):
                k_proj_out = k_norm(k_proj_out)
            k_states = k_proj_out.transpose(1, 2)  # [B, H_kv, T, d_h]

            cos_sin = _get_rotary_cos_sin(model, attn_mod, hidden_states, kwargs)
            cos = sin = None
            if cos_sin is not None:
                cos, sin = cos_sin
                if cos.ndim == 2:
                    cos = cos.unsqueeze(0)
                    sin = sin.unsqueeze(0)
                k_states = _apply_rotary_emb(k_states, cos, sin)
            k_rep_t = _repeat_kv(k_states, num_kv_groups).float().transpose(-2, -1)  # [B, H_q, d_h, T]
            del k_proj_out, k_states

            q_norm = getattr(attn_mod, "q_norm", None)
            parts: list[torch.Tensor] = []
            for chunk in chunks:
                # Queries only for this chunk of positions: [B, H_q, c, d_h].
                h_q = hidden_states[:, chunk, :]  # [B, c, D]
                q_proj_out = attn_mod.q_proj(h_q).view(bsz, chunk.numel(), num_q_heads, head_dim)
                if isinstance(q_norm, nn.Module):
                    q_proj_out = q_norm(q_proj_out)
                q_states = q_proj_out.transpose(1, 2)
                if cos is not None:
                    q_states = _apply_rotary_emb(q_states, cos[:, chunk, :], sin[:, chunk, :])

                with torch.autocast(device_type=hidden_states.device.type, enabled=False):
                    scores = torch.matmul(q_states.float(), k_rep_t) * float(scale)  # [B, H_q, c, T]
                    causal_block = k_pos > chunk.unsqueeze(1)  # [c, T] True where masked out
                    scores = scores.masked_fill(causal_block.unsqueeze(0).unsqueeze(0), float("-inf"))
                    if pad_block is not None:
                        scores = scores.masked_fill(pad_block, float("-inf"))

                    probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
                del scores
                reduced = _emit(reduce_fn(probs))
                # Release this chunk's [B, H, c, T] tensor before the next chunk is computed.
                del probs
                parts.append(reduced)
                del reduced

            extracted[layer_idx] = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)

        return _pre_hook

    try:
        for idx, layer in enumerate(layers):
            attn_mod = layer.self_attn
            handles.append(
                attn_mod.register_forward_pre_hook(_make_pre_hook(idx, attn_mod), with_kwargs=True)
            )
        # Bypass CausalLM vocabulary projection (`lm_head`) when available so extraction never
        # allocates `[B, T, V]` logits unnecessarily.
        backbone: nn.Module = model
        if hasattr(model, "lm_head"):
            for attr in ("model", "transformer"):
                cand = getattr(model, attr, None)
                if isinstance(cand, nn.Module):
                    backbone = cand
                    break
        backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    if any(t is None for t in extracted):
        raise RuntimeError("Failed to extract attention weights from one or more decoder layers.")
    return [t for t in extracted if t is not None]


@torch.no_grad()
def extract_layer_attentions_for_queries(
    model: nn.Module,
    input_ids: torch.Tensor,
    query_indices: Optional[torch.Tensor | Sequence[int]] = None,
    attention_mask: Optional[torch.Tensor] = None,
    squeeze_batch: bool = True,
    output_device: Optional[torch.device | str] = None,
    head_reduce: Optional[str] = None,
    query_chunk_size: Optional[int] = None,
) -> list[torch.Tensor]:
    """Compute exact per-layer causal attention weights ONLY for `query_indices` in O(|Q| * T) memory.

    Avoids materializing full [H, T, T] matrices on 8K–16K sequences during the `no_grad`
    anchor-harvesting / leak-evaluation pass. Supports Qwen2, Qwen3 (with QK-norm), and Llama
    with GQA + RoPE, and falls back to `output_attentions=True` for non-standard architectures.

    Memory (float32, per call): the RETURNED list holds `L * H * |Q| * T * 4` bytes with
    `head_reduce=None`, i.e. it still scales with layers x heads. For Qwen3-4B (L=36, H=32) at
    T=8192 and |Q|~2400 that is ~90 GB, which is why anchor selection should use
    `head_reduce="mean"` (`L * |Q| * T * 4` bytes, 32x smaller) and the leak diagnostic should
    use `extract_inactive_attention_mass` (`L * H * |Q| * 4` bytes). `query_chunk_size` bounds
    the transient `[B, H, c, T]` score/probability tensors on the model device.

    Attention is recomputed in float32 from the layer's input hidden states. For a model running
    in bf16 this differs from the model's own (bf16-score) attention at the level of bf16
    rounding of the logits.

    Args:
        model: CausalLM or base Transformer model.
        input_ids: LongTensor of shape [B, T] (or [T]).
        query_indices: Optional 1D sequence/LongTensor of query positions in [0, T).
            If None, extracts all T queries (shape [H, T, T]).
        attention_mask: Optional [B, T] padding mask (1 = keep, 0 = mask).
        squeeze_batch: If True and B == 1, return [H, |Q|, T] per layer; else [B, H, |Q|, T].
        output_device: Optional device to move extracted attention tensors to (e.g. "cpu").
        head_reduce: `None` (default; keep all heads, H' = H) or `"mean"` (average over heads on
            the fly, keeping a singleton head axis: H' = 1). `cdwb.selection.select_active_set`
            only ever uses the head mean, so passing `"mean"` tensors gives the same selection.
        query_chunk_size: If set, queries are processed in chunks of at most this many positions
            so that the transient on-device tensors are `[B, H, chunk, T]`. `None` (default)
            processes all queries at once (previous behaviour). Results do not depend on it.

    Returns:
        List of length L of float32 attention weight tensors of shape `[H', |Q|, T]`
        (or `[B, H', |Q|, T]`).
    """
    if head_reduce not in (None, "mean"):
        raise ValueError(f"head_reduce must be None or 'mean', got {head_reduce!r}.")
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    bsz, seq_len = input_ids.shape
    device = input_ids.device

    if query_indices is None:
        q_idx = torch.arange(seq_len, device=device, dtype=torch.long)
    else:
        q_idx = torch.as_tensor(query_indices, device=device, dtype=torch.long).reshape(-1)

    if head_reduce == "mean":
        def _reduce(probs: torch.Tensor) -> torch.Tensor:
            return probs.mean(dim=1, keepdim=True)
    else:
        def _reduce(probs: torch.Tensor) -> torch.Tensor:
            return probs

    per_layer = _run_query_attention_pass(
        model, input_ids, q_idx, attention_mask, query_chunk_size, _reduce, output_device
    )
    if squeeze_batch and bsz == 1:
        per_layer = [a.squeeze(0) for a in per_layer]
    return per_layer


@torch.no_grad()
def extract_inactive_attention_mass(
    model: nn.Module,
    input_ids: torch.Tensor,
    active_mask: torch.Tensor,
    query_indices: Optional[torch.Tensor | Sequence[int]] = None,
    attention_mask: Optional[torch.Tensor] = None,
    query_chunk_size: Optional[int] = 256,
    output_device: Optional[torch.device | str] = None,
) -> list[torch.Tensor]:
    """Streaming "tail mass": per layer, the attention mass each query puts on INACTIVE keys.

    For layer l, head h and query position i this returns
        tail[l][h, r] = sum_{j in U^c} A^{(l,h)}_{q_r, j},        q_r = query_indices[r],
    which is exactly the quantity `cdwb.metrics.compute_adjoint_weighted_leak` derives from full
    attention tensors (`attn[:, U, :][:, :, ~mask].sum(-1)`). Feed the result to
    `cdwb.metrics.compute_adjoint_weighted_leak_from_tail_mass` /
    `compute_max_attention_leak_from_tail_mass`.

    Never materialises `[H, |Q|, T]` for more than one layer, and within a layer never more than
    `[1, H, query_chunk_size, T]` at a time (two such float32 tensors transiently: scores and
    probabilities). Retained output: `L` tensors of `[H, |Q|]` float32. (Exception: architectures
    without `q_proj`/`k_proj` use the `output_attentions=True` fallback, which is not bounded.)

    Numerics: the sum over inactive keys is evaluated as a float32 matrix-vector product, so it
    agrees with the gather-then-sum of the non-streaming path to float32 rounding (~1e-6), not
    bit-for-bit.

    Args:
        model: CausalLM or base Transformer model.
        input_ids: LongTensor `[1, T]` or `[T]` (batch size must be 1).
        active_mask: Bool mask `[T]` or `[1, T]`, True = token in U.
        query_indices: Query positions; defaults to the active positions in ascending order
            (`active_mask.nonzero()`), which is the order the leak functions expect.
        attention_mask: Optional `[1, T]` padding mask (1 = keep, 0 = mask).
        query_chunk_size: Maximum number of queries per transient `[1, H, c, T]` tensor
            (`None` = all queries at once).
        output_device: Optional device for the returned tensors (e.g. "cpu").

    Returns:
        List of length L of float32 tensors of shape `[H, |Q|]` with values in [0, 1].
    """
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    bsz, seq_len = input_ids.shape
    if bsz != 1:
        raise ValueError(f"extract_inactive_attention_mass expects batch size 1, got {bsz}.")
    device = input_ids.device

    mask = active_mask.detach().to(device=device, dtype=torch.bool)
    if mask.ndim == 2 and mask.shape[0] == 1:
        mask = mask.squeeze(0)
    if mask.ndim != 1 or mask.shape[0] != seq_len:
        raise ValueError(
            f"active_mask must have shape [{seq_len}] or [1, {seq_len}], got {tuple(active_mask.shape)}."
        )

    if query_indices is None:
        q_idx = mask.nonzero(as_tuple=False).squeeze(-1)
    else:
        q_idx = torch.as_tensor(query_indices, device=device, dtype=torch.long).reshape(-1)

    inactive_f = (~mask).to(dtype=torch.float32)  # [T]

    def _reduce(probs: torch.Tensor) -> torch.Tensor:
        # probs: [1, H, c, T] -> [1, H, c] mass on inactive keys.
        return torch.matmul(probs, inactive_f.to(device=probs.device))

    per_layer = _run_query_attention_pass(
        model, input_ids, q_idx, attention_mask, query_chunk_size, _reduce, output_device
    )
    return [t.squeeze(0).clamp_(min=0.0, max=1.0) for t in per_layer]
