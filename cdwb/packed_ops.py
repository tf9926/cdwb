"""Packed active-token (`U`) autograd ops and reference decoder block for CDWB.

Contract
--------
- All packed ops keep the forward pass dense over all `T` tokens and save only the active token
  slices `[B, |U|, ...]` for backward.
- First-order autograd only (saved active tensors are sliced under `torch.no_grad()`, so
  higher-order differentiation via `create_graph=True` is not supported).
- AMP-compatible: when `torch.autocast` is active in forward (e.g. FP32 master weights with BF16
  autocast), forward and backward compute in the autocast dtype and cast gradients back to each
  input/parameter's original dtype.
- Under the standard PyTorch `[B, T, D]` tensor interface, backward scatters active gradients
  into full-length zero-initialized `[B, T, D]` tensors at each op boundary.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from cdwb.kernels.harvest_anchors import compute_causal_lse
from cdwb.kernels.sparse_flash_bwd import (
    KVStorageMode,
    _dense_causal_sdpa_forward,
    _dense_causal_sdpa_forward_with_lse,
    cdwb_flash_bwd_dkv,
    cdwb_flash_bwd_dq,
    cdwb_sparse_kv_attention,
    dequantize_kv_fp8,
    quantize_kv_fp8,
)
from cdwb.kernels.stream_prefetch import CDWBStreamPrefetcher


def _resolve_amp_dtype(x: torch.Tensor) -> torch.dtype:
    """Return active autocast dtype for `x.device.type` if enabled, else `x.dtype`."""
    dev_type = x.device.type
    if torch.is_autocast_enabled(dev_type):
        return torch.get_autocast_dtype(dev_type)
    return x.dtype


def _validate_unique_pos_u(pos_u: torch.Tensor, seq_len: int, device: torch.device) -> torch.Tensor:
    """Validate that `pos_u` is 1D, within `[0, seq_len)`, and contains no duplicate indices."""
    pos = pos_u.to(device=device, dtype=torch.long)
    if pos.ndim != 1:
        raise ValueError(f"pos_u must be 1D, got shape {tuple(pos.shape)}")
    if pos.numel() > 0:
        p_min = int(pos.min().item())
        p_max = int(pos.max().item())
        if p_min < 0 or p_max >= seq_len:
            raise ValueError(f"pos_u out of bounds for seq_len={seq_len}: [{p_min}, {p_max}]")
        if pos.numel() > 1 and torch.unique(pos).numel() != pos.numel():
            raise ValueError("pos_u must contain unique token indices without duplicates.")
    return pos


def _resolve_pos_u(
    pos_u: torch.Tensor,
    seq_len: int,
    device: torch.device,
    validate_pos: bool = True,
) -> torch.Tensor:
    if validate_pos:
        return _validate_unique_pos_u(pos_u, seq_len, device)
    if pos_u.device == device and pos_u.dtype == torch.long:
        return pos_u
    return pos_u.to(device=device, dtype=torch.long)


class CDWBPackedLinear(torch.autograd.Function):
    """Dense-forward linear projection with packed-`U` activation storage and backward.

    First-order autograd only.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        pos_u: torch.Tensor,
        validate_pos: bool = True,
    ) -> torch.Tensor:
        pos = _resolve_pos_u(pos_u, x.shape[1], x.device, validate_pos=validate_pos)
        compute_dtype = _resolve_amp_dtype(x)

        with torch.no_grad():
            x_c = x.to(dtype=compute_dtype)
            w_c = weight.to(dtype=compute_dtype)
            b_c = bias.to(dtype=compute_dtype) if bias is not None else None
            y = F.linear(x_c, w_c, b_c)
            if ctx.needs_input_grad[1] or ctx.needs_input_grad[0] or (bias is not None and ctx.needs_input_grad[2]):
                x_active = (
                    x_c.index_select(1, pos).contiguous()
                    if ctx.needs_input_grad[1]
                    else torch.empty(0, dtype=compute_dtype, device=x.device)
                )
            else:
                x_active = torch.empty(0, dtype=compute_dtype, device=x.device)

        ctx.save_for_backward(x_active, weight, pos)
        ctx.bsz = x.shape[0]
        ctx.d_in = x.shape[-1]
        ctx.seq_len = x.shape[1]
        ctx.compute_dtype = compute_dtype
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = bias.dtype if bias is not None else None
        ctx.needs_x_grad = ctx.needs_input_grad[0]
        ctx.needs_w_grad = ctx.needs_input_grad[1]
        ctx.needs_b_grad = bias is not None and ctx.needs_input_grad[2]
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):  # type: ignore[override]
        x_active, weight, pos = ctx.saved_tensors
        bsz: int = ctx.bsz
        d_in: int = ctx.d_in
        m_u: int = int(pos.numel())
        d_out = weight.shape[0]
        seq_len: int = ctx.seq_len
        compute_dtype: torch.dtype = ctx.compute_dtype

        with torch.no_grad(), torch.autocast(device_type=dy.device.type, enabled=False):
            dy_active = dy.index_select(1, pos).to(dtype=compute_dtype).contiguous()
            dy_2d = dy_active.reshape(bsz * m_u, d_out)

            dx = None
            if ctx.needs_x_grad:
                w_c = weight.to(dtype=compute_dtype)
                dx_active = torch.matmul(dy_2d, w_c).reshape(bsz, m_u, d_in).to(dtype=ctx.x_dtype)
                dx = torch.zeros((bsz, seq_len, d_in), dtype=ctx.x_dtype, device=dy.device)
                dx.index_copy_(1, pos, dx_active)

            dw = None
            if ctx.needs_w_grad:
                x_2d = x_active.to(dtype=compute_dtype).reshape(bsz * m_u, d_in)
                dw = torch.matmul(dy_2d.transpose(0, 1), x_2d).to(dtype=ctx.w_dtype)

            db = None
            if ctx.needs_b_grad:
                db = dy_2d.sum(dim=0).to(dtype=ctx.b_dtype)

        return dx, dw, db, None, None


def cdwb_packed_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    pos_u: torch.Tensor,
    validate_pos: bool = True,
) -> torch.Tensor:
    return CDWBPackedLinear.apply(x, weight, bias, pos_u, validate_pos)


class CDWBPackedRMSNorm(torch.autograd.Function):
    """Dense-forward RMSNorm with packed-`U` activation storage and backward.

    Supports both 3D `[B, T, D]` (layer norms) and 4D `[B, T, H, D]` (QK-Norms).
    First-order autograd only.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        pos_u: torch.Tensor,
        validate_pos: bool = True,
    ) -> torch.Tensor:
        pos = _resolve_pos_u(pos_u, x.shape[1], x.device, validate_pos=validate_pos)

        # Match native HF RMSNorm semantics: compute variance/rsqrt in float32, cast normalized
        # activations back to x.dtype, then multiply by weight with standard PyTorch dtype promotion.
        with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
            x_f32 = x.float()
            rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
            y = weight * (x_f32 * rstd).to(dtype=x.dtype)

            if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
                x_active = x.index_select(1, pos).contiguous()
                rstd_active = rstd.index_select(1, pos).contiguous()
            else:
                x_active = torch.empty(0, dtype=x.dtype, device=x.device)
                rstd_active = torch.empty(0, dtype=rstd.dtype, device=x.device)

        ctx.save_for_backward(x_active, rstd_active, weight, pos)
        ctx.full_shape = tuple(x.shape)
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.needs_x_grad = ctx.needs_input_grad[0]
        ctx.needs_w_grad = ctx.needs_input_grad[1]
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):  # type: ignore[override]
        x_active, rstd_active, weight, pos = ctx.saved_tensors
        full_shape = ctx.full_shape

        with torch.no_grad(), torch.autocast(device_type=dy.device.type, enabled=False):
            dy_active = dy.index_select(1, pos).contiguous()
            x_f32 = x_active.float()
            dy_f32 = dy_active.float()
            x_norm = x_f32 * rstd_active
            # Forward casts normalized x to x.dtype before multiplying by weight.
            x_norm_cast = x_norm.to(dtype=ctx.x_dtype).float()

            dw = None
            if ctx.needs_w_grad:
                reduce_dims = tuple(range(x_norm_cast.ndim - 1))
                dw = (dy_f32 * x_norm_cast).sum(dim=reduce_dims).to(dtype=ctx.w_dtype)

            dx = None
            if ctx.needs_x_grad:
                w_f32 = weight.float()
                # Backward through `.to(dtype=ctx.x_dtype)` rounds upstream grad to x.dtype
                # before entering the FP32 RMSNorm derivative.
                g = (dy_f32 * w_f32).to(dtype=ctx.x_dtype).float()
                mean_gx = (g * x_norm).mean(dim=-1, keepdim=True)
                dx_active = (rstd_active * (g - x_norm * mean_gx)).to(dtype=ctx.x_dtype)
                dx = torch.zeros(full_shape, dtype=ctx.x_dtype, device=dy.device)
                dx.index_copy_(1, pos, dx_active)

        return dx, dw, None, None, None


def cdwb_packed_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    pos_u: torch.Tensor,
    validate_pos: bool = True,
) -> torch.Tensor:
    return CDWBPackedRMSNorm.apply(x, weight, eps, pos_u, validate_pos)


class CDWBPackedSwiGLU(torch.autograd.Function):
    """Dense-forward SwiGLU MLP (`down(silu(gate(x)) * up(x))`) with packed-`U` backward.

    Saves only active slices `x[U]`, `gate[U]`, `up[U]`, honors `ctx.needs_input_grad`
    to skip unused weight GEMMs on frozen parameters, and supports autocast mixed precision.
    First-order autograd only.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        pos_u: torch.Tensor,
        validate_pos: bool = True,
    ) -> torch.Tensor:
        pos = _resolve_pos_u(pos_u, x.shape[1], x.device, validate_pos=validate_pos)
        compute_dtype = _resolve_amp_dtype(x)

        with torch.no_grad():
            x_c = x.to(dtype=compute_dtype)
            wg_c = w_gate.to(dtype=compute_dtype)
            wu_c = w_up.to(dtype=compute_dtype)
            wd_c = w_down.to(dtype=compute_dtype)

            gate = F.linear(x_c, wg_c)
            up = F.linear(x_c, wu_c)
            act = F.silu(gate) * up
            out = F.linear(act, wd_c)

            x_active = (
                x_c.index_select(1, pos).contiguous()
                if (ctx.needs_input_grad[1] or ctx.needs_input_grad[2])
                else torch.empty(0, dtype=compute_dtype, device=x.device)
            )
            gate_active = gate.index_select(1, pos).contiguous()
            up_active = up.index_select(1, pos).contiguous()

        ctx.save_for_backward(x_active, gate_active, up_active, w_gate, w_up, w_down, pos)
        ctx.seq_len = x.shape[1]
        ctx.compute_dtype = compute_dtype
        ctx.x_dtype = x.dtype
        ctx.wg_dtype = w_gate.dtype
        ctx.wu_dtype = w_up.dtype
        ctx.wd_dtype = w_down.dtype
        ctx.needs_x_grad = ctx.needs_input_grad[0]
        ctx.needs_wg_grad = ctx.needs_input_grad[1]
        ctx.needs_wu_grad = ctx.needs_input_grad[2]
        ctx.needs_wd_grad = ctx.needs_input_grad[3]
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):  # type: ignore[override]
        x_active, gate_active, up_active, w_gate, w_up, w_down, pos = ctx.saved_tensors
        bsz, m_u, d_ff = gate_active.shape
        d_model = w_down.shape[0]
        seq_len: int = ctx.seq_len
        compute_dtype: torch.dtype = ctx.compute_dtype

        with torch.no_grad(), torch.autocast(device_type=dy.device.type, enabled=False):
            dy_active = dy.index_select(1, pos).to(dtype=compute_dtype).contiguous()
            dy_2d = dy_active.reshape(bsz * m_u, d_model)
            gate_2d = gate_active.to(dtype=compute_dtype).reshape(bsz * m_u, d_ff)
            up_2d = up_active.to(dtype=compute_dtype).reshape(bsz * m_u, d_ff)

            sig = torch.sigmoid(gate_2d.float())
            silu_gate = (gate_2d.float() * sig).to(dtype=compute_dtype)

            dw_down = None
            if ctx.needs_wd_grad:
                act_2d = silu_gate * up_2d
                dw_down = torch.matmul(dy_2d.transpose(0, 1), act_2d).to(dtype=ctx.wd_dtype)

            need_upstream = ctx.needs_x_grad or ctx.needs_wg_grad or ctx.needs_wu_grad
            dx = dw_gate = dw_up = None
            if need_upstream:
                wd_c = w_down.to(dtype=compute_dtype)
                d_act = torch.matmul(dy_2d, wd_c)

                d_up = d_act * silu_gate
                dsilu_dg = (sig * (1.0 + gate_2d.float() * (1.0 - sig))).to(dtype=compute_dtype)
                d_gate = d_act * up_2d * dsilu_dg

                if ctx.needs_wg_grad or ctx.needs_wu_grad:
                    x_2d = x_active.to(dtype=compute_dtype).reshape(bsz * m_u, d_model)
                    if ctx.needs_wg_grad:
                        dw_gate = torch.matmul(d_gate.transpose(0, 1), x_2d).to(dtype=ctx.wg_dtype)
                    if ctx.needs_wu_grad:
                        dw_up = torch.matmul(d_up.transpose(0, 1), x_2d).to(dtype=ctx.wu_dtype)

                if ctx.needs_x_grad:
                    wg_c = w_gate.to(dtype=compute_dtype)
                    wu_c = w_up.to(dtype=compute_dtype)
                    dx_2d = (torch.matmul(d_gate, wg_c) + torch.matmul(d_up, wu_c)).to(dtype=ctx.x_dtype)
                    dx = torch.zeros((bsz, seq_len, d_model), dtype=ctx.x_dtype, device=dy.device)
                    dx.index_copy_(1, pos, dx_2d.reshape(bsz, m_u, d_model))

        return dx, dw_gate, dw_up, dw_down, None, None


def cdwb_packed_swiglu(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    pos_u: torch.Tensor,
    validate_pos: bool = True,
) -> torch.Tensor:
    return CDWBPackedSwiGLU.apply(x, w_gate, w_up, w_down, pos_u, validate_pos)


class CDWBPackedLoRALinear(torch.autograd.Function):
    """Dense-forward `LoRALinear` (`base(x) + scaling * B(A(x))`) with packed-`U` storage and backward.

    Saves only `x[U]` (`[B, |U|, d_in]`), matching `cdwb.lora.LoRALinear` exactly under FP32, BF16,
    AMP autocast, `enabled=False`, and `compute_in_float32=True/False`. First-order autograd only.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        base_bias: Optional[torch.Tensor],
        lora_A: torch.Tensor,
        lora_B: torch.Tensor,
        scaling: float,
        enabled: bool,
        compute_in_float32: bool,
        pos_u: torch.Tensor,
        validate_pos: bool = True,
    ) -> torch.Tensor:
        pos = _resolve_pos_u(pos_u, x.shape[1], x.device, validate_pos=validate_pos)
        dev_type = x.device.type
        amp_enabled = torch.is_autocast_enabled(dev_type)
        amp_dtype = torch.get_autocast_dtype(dev_type) if amp_enabled else x.dtype

        with torch.no_grad():
            with torch.autocast(device_type=dev_type, enabled=amp_enabled, dtype=amp_dtype):
                out = F.linear(x, base_weight, base_bias)
                if enabled:
                    if compute_in_float32:
                        with torch.autocast(device_type=dev_type, enabled=False):
                            delta = F.linear(F.linear(x.float(), lora_A.float()), lora_B.float())
                    else:
                        delta = F.linear(F.linear(x, lora_A.to(x.dtype)), lora_B.to(x.dtype))
                    out = out + (delta * scaling).to(out.dtype)

            need_x_save = ctx.needs_input_grad[1] or (
                enabled and (ctx.needs_input_grad[3] or ctx.needs_input_grad[4])
            )
            x_active = (
                x.index_select(1, pos).contiguous()
                if need_x_save
                else torch.empty(0, dtype=x.dtype, device=x.device)
            )

        ctx.save_for_backward(
            x_active,
            base_weight,
            base_bias if base_bias is not None else torch.empty(0, device=x.device),
            lora_A,
            lora_B,
            pos,
        )
        ctx.has_bias = base_bias is not None
        ctx.scaling = float(scaling)
        ctx.enabled = bool(enabled)
        ctx.compute_in_float32 = bool(compute_in_float32)
        ctx.amp_enabled = amp_enabled
        ctx.amp_dtype = amp_dtype
        ctx.dev_type = dev_type
        ctx.bsz = x.shape[0]
        ctx.seq_len = x.shape[1]
        ctx.d_in = x.shape[-1]
        ctx.x_dtype = x.dtype
        ctx.needs_x = ctx.needs_input_grad[0]
        ctx.needs_bw = ctx.needs_input_grad[1]
        ctx.needs_bb = base_bias is not None and ctx.needs_input_grad[2]
        ctx.needs_la = bool(enabled) and ctx.needs_input_grad[3]
        ctx.needs_lb = bool(enabled) and ctx.needs_input_grad[4]
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):  # type: ignore[override]
        x_active, base_weight, base_bias_saved, lora_A, lora_B, pos = ctx.saved_tensors
        base_bias = base_bias_saved if ctx.has_bias else None
        m_u = int(pos.numel())

        if m_u == 0:
            dx = (
                torch.zeros((ctx.bsz, ctx.seq_len, ctx.d_in), dtype=ctx.x_dtype, device=dy.device)
                if ctx.needs_x
                else None
            )
            dbw = torch.zeros_like(base_weight) if ctx.needs_bw else None
            dbb = torch.zeros_like(base_bias) if (ctx.needs_bb and base_bias is not None) else None
            dla = torch.zeros_like(lora_A) if ctx.needs_la else None
            dlb = torch.zeros_like(lora_B) if ctx.needs_lb else None
            return dx, dbw, dbb, dla, dlb, None, None, None, None, None

        dy_active = dy.index_select(1, pos).contiguous()

        # Recompute on packed |U| tokens using fresh leaf views so pack_hook().detach() never strips grad.
        with torch.enable_grad(), torch.autocast(
            device_type=ctx.dev_type, enabled=ctx.amp_enabled, dtype=ctx.amp_dtype
        ):
            if x_active.numel() > 0:
                x_u = x_active.detach().requires_grad_(ctx.needs_x)
            else:
                x_u = torch.zeros(
                    (ctx.bsz, m_u, ctx.d_in), dtype=ctx.x_dtype, device=dy.device, requires_grad=ctx.needs_x
                )
            bw = base_weight.detach().requires_grad_(ctx.needs_bw)
            bb = base_bias.detach().requires_grad_(ctx.needs_bb) if base_bias is not None else None
            la = lora_A.detach().requires_grad_(ctx.needs_la)
            lb = lora_B.detach().requires_grad_(ctx.needs_lb)

            out_u = F.linear(x_u, bw, bb)
            if ctx.enabled:
                if ctx.compute_in_float32:
                    with torch.autocast(device_type=ctx.dev_type, enabled=False):
                        delta_u = F.linear(F.linear(x_u.float(), la.float()), lb.float())
                else:
                    delta_u = F.linear(F.linear(x_u, la.to(x_u.dtype)), lb.to(x_u.dtype))
                out_u = out_u + (delta_u * ctx.scaling).to(out_u.dtype)

            req_specs: list[tuple[str, torch.Tensor]] = []
            if ctx.needs_x:
                req_specs.append(("x", x_u))
            if ctx.needs_bw:
                req_specs.append(("bw", bw))
            if ctx.needs_bb and bb is not None:
                req_specs.append(("bb", bb))
            if ctx.needs_la:
                req_specs.append(("la", la))
            if ctx.needs_lb:
                req_specs.append(("lb", lb))

            grads_map: dict[str, Optional[torch.Tensor]] = {}
            if req_specs:
                raw_grads = torch.autograd.grad(
                    out_u,
                    [t for _, t in req_specs],
                    grad_outputs=dy_active,
                    allow_unused=True,
                )
                for (name, _), g in zip(req_specs, raw_grads):
                    grads_map[name] = g

        dx = None
        if ctx.needs_x:
            dx = torch.zeros((ctx.bsz, ctx.seq_len, ctx.d_in), dtype=ctx.x_dtype, device=dy.device)
            gx = grads_map.get("x")
            if gx is not None:
                dx.index_copy_(1, pos, gx.to(dtype=ctx.x_dtype))

        return (
            dx,
            grads_map.get("bw"),
            grads_map.get("bb"),
            grads_map.get("la"),
            grads_map.get("lb"),
            None,
            None,
            None,
            None,
            None,
        )


def cdwb_packed_lora_linear(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    base_bias: Optional[torch.Tensor],
    lora_A: torch.Tensor,
    lora_B: torch.Tensor,
    scaling: float,
    enabled: bool,
    compute_in_float32: bool,
    pos_u: torch.Tensor,
    validate_pos: bool = True,
) -> torch.Tensor:
    return CDWBPackedLoRALinear.apply(
        x, base_weight, base_bias, lora_A, lora_B, scaling, enabled, compute_in_float32, pos_u, validate_pos
    )


class CDWBPackedTokenwiseModule(torch.autograd.Function):
    """Dense-forward tokenwise `nn.Module` (e.g. LoRA-wrapped SwiGLU MLP) with packed-`U`
    activation checkpointing: saves only `x[U]` and recomputes backward strictly on `|U|` tokens.

    First-order autograd only.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        pos_u: torch.Tensor,
        validate_pos: bool,
        module: nn.Module,
        orig_forward: object,
        *params: torch.Tensor,
    ) -> torch.Tensor:
        pos = _resolve_pos_u(pos_u, x.shape[1], x.device, validate_pos=validate_pos)
        dev_type = x.device.type
        amp_enabled = torch.is_autocast_enabled(dev_type)
        amp_dtype = torch.get_autocast_dtype(dev_type) if amp_enabled else x.dtype

        with torch.no_grad(), torch.autocast(
            device_type=dev_type, enabled=amp_enabled, dtype=amp_dtype
        ):
            y = orig_forward(x)  # type: ignore[operator]
            needs_any = any(ctx.needs_input_grad)
            x_active = (
                x.index_select(1, pos).contiguous()
                if needs_any
                else torch.empty(0, dtype=x.dtype, device=x.device)
            )

        ctx.save_for_backward(x_active, pos)
        ctx.module = module
        ctx.orig_forward = orig_forward
        ctx.params = params
        ctx.amp_enabled = amp_enabled
        ctx.amp_dtype = amp_dtype
        ctx.dev_type = dev_type
        ctx.x_shape = tuple(x.shape)
        ctx.x_dtype = x.dtype
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):  # type: ignore[override]
        x_active, pos = ctx.saved_tensors
        params: tuple[torch.Tensor, ...] = ctx.params
        needs_x = ctx.needs_input_grad[0]
        param_needs = ctx.needs_input_grad[5:]
        m_u = int(pos.numel())

        if m_u == 0:
            dx = torch.zeros(ctx.x_shape, dtype=ctx.x_dtype, device=dy.device) if needs_x else None
            p_grads = [torch.zeros_like(p) if need else None for p, need in zip(params, param_needs)]
            return (dx, None, None, None, None, *p_grads)

        dy_active = dy.index_select(1, pos).contiguous()
        req_param_indices = [i for i, need in enumerate(param_needs) if need]
        req_params = [params[i] for i in req_param_indices]

        with torch.enable_grad(), torch.autocast(
            device_type=ctx.dev_type, enabled=ctx.amp_enabled, dtype=ctx.amp_dtype
        ):
            x_u = x_active.detach().requires_grad_(needs_x)
            y_u = ctx.orig_forward(x_u)
            targets: list[torch.Tensor] = []
            if needs_x:
                targets.append(x_u)
            targets.extend(req_params)
            raw_grads = (
                torch.autograd.grad(y_u, targets, grad_outputs=dy_active, allow_unused=True)
                if targets
                else ()
            )

        cursor = 0
        dx = None
        if needs_x:
            gx = raw_grads[cursor]
            cursor += 1
            dx = torch.zeros(ctx.x_shape, dtype=ctx.x_dtype, device=dy.device)
            if gx is not None:
                dx.index_copy_(1, pos, gx.to(dtype=ctx.x_dtype))

        p_grads: list[Optional[torch.Tensor]] = [None] * len(params)
        for idx in req_param_indices:
            p_grads[idx] = raw_grads[cursor]
            cursor += 1

        return (dx, None, None, None, None, *p_grads)


def cdwb_packed_tokenwise_module(
    module: nn.Module,
    orig_forward: object,
    x: torch.Tensor,
    pos_u: torch.Tensor,
    validate_pos: bool = True,
) -> torch.Tensor:
    params = tuple(module.parameters())
    return CDWBPackedTokenwiseModule.apply(x, pos_u, validate_pos, module, orig_forward, *params)


def has_liger_fused_ce() -> bool:
    """Return True if `liger_kernel` fused linear cross-entropy is importable."""
    try:
        from liger_kernel.transformers.fused_linear_cross_entropy import (  # type: ignore[import-not-found]
            LigerFusedLinearCrossEntropyLoss,
        )

        return LigerFusedLinearCrossEntropyLoss is not None
    except Exception:
        return False


class _CDWBChunkedLinearCEFn(torch.autograd.Function):
    """Memory-efficient chunked linear + float32 cross-entropy over selected tokens `S`.

    Never materializes full `[N, V]` logits in forward or backward: peak transient memory is
    `O(chunk_size * V)` instead of `O(|S| * V)` (saving ~4 GB at 64K / 10% supervised tokens on
    152K-vocab models), while producing mathematically exact loss and `(d_h, d_weight, d_bias)`.
    First-order autograd only.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        h_2d: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        targets_1d: torch.Tensor,
        weights_1d: Optional[torch.Tensor],
        ignore_index: int,
        chunk_size: int,
    ) -> torch.Tensor:
        n_tok, hidden_dim = h_2d.shape
        device = h_2d.device
        chunk = max(1, int(chunk_size))

        valid = targets_1d != int(ignore_index)
        valid_count = valid.sum()
        if n_tok == 0 or int(valid_count.item()) == 0:
            ctx.empty = True
            ctx.save_for_backward(
                torch.empty(0, device=device),
                weight,
                bias if bias is not None else torch.empty(0, device=device),
                torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, device=device),
            )
            ctx.has_bias = bias is not None
            ctx.has_weights = weights_1d is not None
            ctx.h_shape = h_2d.shape
            ctx.h_dtype = h_2d.dtype
            ctx.w_dtype = weight.dtype
            ctx.b_dtype = bias.dtype if bias is not None else None
            ctx.ignore_index = int(ignore_index)
            ctx.chunk_size = chunk
            ctx.denom = 1.0
            return torch.zeros((), dtype=torch.float32, device=device)

        denom = float(valid_count.item())
        w_cast = weight.to(dtype=h_2d.dtype)
        b_cast = bias.to(dtype=h_2d.dtype) if bias is not None else None
        loss_acc = torch.zeros((), dtype=torch.float32, device=device)

        with torch.no_grad():
            for a in range(0, n_tok, chunk):
                b = min(a + chunk, n_tok)
                logits_c = F.linear(h_2d[a:b], w_cast, b_cast).float()
                per_tok = F.cross_entropy(
                    logits_c, targets_1d[a:b], ignore_index=int(ignore_index), reduction="none"
                )
                if weights_1d is not None:
                    w_c = weights_1d[a:b].to(dtype=torch.float32, device=device)
                    v_c = valid[a:b].to(dtype=torch.float32)
                    loss_acc = loss_acc + (per_tok * w_c * v_c).sum()
                else:
                    loss_acc = loss_acc + per_tok.sum()

        loss = loss_acc / denom

        ctx.empty = False
        ctx.save_for_backward(
            h_2d,
            weight,
            bias if bias is not None else torch.empty(0, device=device),
            targets_1d,
            weights_1d if weights_1d is not None else torch.empty(0, device=device),
        )
        ctx.has_bias = bias is not None
        ctx.has_weights = weights_1d is not None
        ctx.h_shape = h_2d.shape
        ctx.h_dtype = h_2d.dtype
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = bias.dtype if bias is not None else None
        ctx.ignore_index = int(ignore_index)
        ctx.chunk_size = chunk
        ctx.denom = denom
        return loss

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):  # type: ignore[override]
        h_2d, weight, bias_saved, targets_1d, weights_saved = ctx.saved_tensors
        bias = bias_saved if ctx.has_bias else None
        weights_1d = weights_saved if ctx.has_weights else None

        needs_h = ctx.needs_input_grad[0]
        needs_w = ctx.needs_input_grad[1]
        needs_b = ctx.has_bias and ctx.needs_input_grad[2]

        if ctx.empty:
            dh = torch.zeros(ctx.h_shape, dtype=ctx.h_dtype, device=grad_loss.device) if needs_h else None
            dw = torch.zeros_like(weight) if needs_w else None
            db = torch.zeros_like(bias) if (needs_b and bias is not None) else None
            return dh, dw, db, None, None, None, None

        n_tok = h_2d.shape[0]
        device = h_2d.device
        chunk = ctx.chunk_size
        ignore_idx = ctx.ignore_index
        g_scale = grad_loss.detach().to(dtype=torch.float32) / float(ctx.denom)

        dh = torch.empty_like(h_2d) if needs_h else None
        dw_acc = torch.zeros(weight.shape, dtype=torch.float32, device=device) if needs_w else None
        db_acc = torch.zeros(bias.shape, dtype=torch.float32, device=device) if (needs_b and bias is not None) else None

        w_cast = weight.detach().to(dtype=h_2d.dtype)
        b_cast = bias.detach().to(dtype=h_2d.dtype) if bias is not None else None

        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            for a in range(0, n_tok, chunk):
                b = min(a + chunk, n_tok)
                h_c = h_2d[a:b]
                t_c = targets_1d[a:b]
                valid_c = t_c != ignore_idx

                logits_c = F.linear(h_c, w_cast, b_cast).float()
                probs_c = torch.softmax(logits_c, dim=-1)

                # dL/dlogits = (probs - one_hot(target)) * tok_scale on valid positions, else 0.
                valid_pos = torch.nonzero(valid_c, as_tuple=False).squeeze(-1)
                if valid_pos.numel() > 0:
                    probs_c[valid_pos, t_c[valid_pos]] -= 1.0
                if weights_1d is not None:
                    tok_w = weights_1d[a:b].to(dtype=torch.float32, device=device) * valid_c.to(dtype=torch.float32)
                    dlogits_c = probs_c * (tok_w * g_scale).unsqueeze(-1)
                else:
                    dlogits_c = probs_c * (valid_c.to(dtype=torch.float32) * g_scale).unsqueeze(-1)

                dlogits_cast = dlogits_c.to(dtype=h_2d.dtype)
                if needs_h and dh is not None:
                    dh[a:b] = torch.matmul(dlogits_cast, w_cast)
                if needs_w and dw_acc is not None:
                    dw_acc.add_(torch.matmul(dlogits_cast.transpose(0, 1), h_c).float())
                if needs_b and db_acc is not None:
                    db_acc.add_(dlogits_c.sum(dim=0))

        dw = dw_acc.to(dtype=ctx.w_dtype) if dw_acc is not None else None
        db = db_acc.to(dtype=ctx.b_dtype) if (db_acc is not None and ctx.b_dtype is not None) else None
        return dh, dw, db, None, None, None, None


def cdwb_selective_ce_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    decision_pos: torch.Tensor,
    lm_head_bias: Optional[torch.Tensor] = None,
    weights: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    chunk_size: Optional[int] = None,
    use_liger: bool = False,
) -> torch.Tensor:
    """Compute cross-entropy (or weighted policy loss) on decision tokens `S` without
    materializing `[B, T, V]` logits.

    Positions whose target equals `ignore_index` are excluded from both numerator and denominator.
    When `chunk_size` is set or `use_liger=True`, avoids materializing `[|S|, V]` float32 logits
    (dispatching to `LigerFusedLinearCrossEntropyLoss` if installed and applicable, otherwise
    to `_CDWBChunkedLinearCEFn`).
    """
    pos_s = decision_pos.to(device=hidden_states.device, dtype=torch.long)
    if pos_s.numel() == 0:
        return hidden_states.sum() * 0.0

    h_s = hidden_states.index_select(1, pos_s)  # [B, |S|, D]
    t_s = targets.index_select(1, pos_s)  # [B, |S|]
    valid = t_s != ignore_index
    valid_count = valid.sum()
    if int(valid_count.item()) == 0:
        return hidden_states.sum() * 0.0

    if use_liger and weights is None and hidden_states.is_cuda and has_liger_fused_ce():
        from liger_kernel.transformers.fused_linear_cross_entropy import (  # type: ignore[import-not-found]
            LigerFusedLinearCrossEntropyLoss,
        )

        liger_ce = LigerFusedLinearCrossEntropyLoss(ignore_index=int(ignore_index), reduction="mean")
        h_2d = h_s.reshape(-1, h_s.shape[-1])
        t_1d = t_s.reshape(-1)
        w_in = lm_head_weight.to(dtype=h_2d.dtype)
        b_in = lm_head_bias.to(dtype=h_2d.dtype) if lm_head_bias is not None else None
        return liger_ce(w_in, h_2d, t_1d, bias=b_in).float()

    eff_chunk = chunk_size
    if eff_chunk is None and use_liger:
        eff_chunk = 1024

    if eff_chunk is not None and int(eff_chunk) > 0:
        h_2d = h_s.reshape(-1, h_s.shape[-1])
        t_1d = t_s.reshape(-1)
        w_1d = weights.reshape(-1) if weights is not None else None
        return _CDWBChunkedLinearCEFn.apply(
            h_2d, lm_head_weight, lm_head_bias, t_1d, w_1d, int(ignore_index), int(eff_chunk)
        )

    logits_s = F.linear(
        h_s,
        lm_head_weight.to(dtype=h_s.dtype),
        lm_head_bias.to(dtype=h_s.dtype) if lm_head_bias is not None else None,
    ).float()

    per_tok_loss = F.cross_entropy(
        logits_s.reshape(-1, logits_s.shape[-1]),
        t_s.reshape(-1),
        ignore_index=ignore_index,
        reduction="none",
    ).reshape(t_s.shape)

    if weights is not None:
        w = weights.to(dtype=per_tok_loss.dtype, device=per_tok_loss.device)
        return (per_tok_loss * w * valid.to(dtype=per_tok_loss.dtype)).sum() / valid_count.to(dtype=per_tok_loss.dtype)
    return per_tok_loss.sum() / valid_count.to(dtype=per_tok_loss.dtype)


def configure_partial_checkpointing(model: nn.Module, ckpt_frac: float) -> int:
    """Configure earliest-layer partial activation checkpointing (`use_reentrant=False`).

    Checkpoints the earliest `k = round(ckpt_frac * L)` decoder layers (0..k-1) so upper
    uncheckpointed layers (k..L-1) free their activations during backward before lower-layer
    recomputation begins (minimum peak VRAM for a given recompute fraction).

    Returns the exact number of checkpointed decoder layers.
    """
    from cdwb.hooks import get_decoder_layers

    frac = float(ckpt_frac)
    if not (0.0 <= frac <= 1.0):
        raise ValueError(f"ckpt_frac must be in [0, 1], got {ckpt_frac}")

    layers = get_decoder_layers(model)
    num_layers = len(layers)
    if frac <= 0.0:
        if hasattr(model, "activation_checkpointing_disable"):
            model.activation_checkpointing_disable()
        elif hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        for layer in layers:
            if hasattr(layer, "gradient_checkpointing"):
                layer.gradient_checkpointing = False
        return 0

    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    n_ckpt = num_layers if frac >= 1.0 else max(1, min(num_layers, int(round(frac * num_layers))))
    for idx, layer in enumerate(layers):
        layer.gradient_checkpointing = bool(idx < n_ckpt)
    return sum(1 for layer in layers if bool(getattr(layer, "gradient_checkpointing", False)))


class CDWBUCheckpointDecoderBlockFn(torch.autograd.Function):
    """Layer-level U-checkpointed autograd function for `CDWBDecoderBlock`.

    Forward runs densely over all `T` tokens and retains ONLY minimal packed-`U` checkpoints
    (`x[U_kv]`, `o[U_q]`, `lse[U_q]`) plus inactive KV according to `kv_storage` (`exact`,
    `resident_fp8`, or `stream_cpu`). Backward recomputes norm, QKV/O projections, and SwiGLU
    MLP strictly on the active tokens WITHOUT recomputing dense `O(T^2)` attention.

    Supports both shared `U` (`pos_q is None`) and asymmetric top-down nested causal cones
    (`pos_q ⊆ pos_u`, where `o_proj`/`norm2`/`mlp`/`q_proj`/`dq` run strictly on `pos_q`).

    First-order autograd only.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        pos_u: torch.Tensor,
        pos_inactive: Optional[torch.Tensor],
        pos_q: Optional[torch.Tensor],
        pos_q_in_kv: Optional[torch.Tensor],
        kv_storage: KVStorageMode,
        backend: str,
        prefetcher: Optional[CDWBStreamPrefetcher],
        block: "CDWBDecoderBlock",
        validate_pos: bool,
        *params: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        pos_kv = _resolve_pos_u(pos_u, seq_len, x.device, validate_pos=validate_pos)
        if validate_pos and pos_kv.numel() > 1 and bool((pos_kv[1:] <= pos_kv[:-1]).any().item()):
            raise ValueError("pos_u must be strictly increasing (sorted unique indices).")

        if pos_q is None:
            pos_q_dev = pos_kv
            q_in_kv_dev: Optional[torch.Tensor] = None
        else:
            pos_q_dev = _resolve_pos_u(pos_q, seq_len, x.device, validate_pos=validate_pos)
            if validate_pos and pos_q_dev.numel() > 1 and bool((pos_q_dev[1:] <= pos_q_dev[:-1]).any().item()):
                raise ValueError("pos_q must be strictly increasing (sorted unique indices).")
            if pos_q_in_kv is not None:
                q_in_kv_dev = (
                    pos_q_in_kv
                    if (pos_q_in_kv.device == x.device and pos_q_in_kv.dtype == torch.long)
                    else pos_q_in_kv.to(device=x.device, dtype=torch.long)
                )
            elif pos_q_dev.numel() == pos_kv.numel() and bool(torch.equal(pos_q_dev, pos_kv)):
                q_in_kv_dev = None
            else:
                if pos_q_dev.numel() > 0:
                    if pos_kv.numel() == 0:
                        raise ValueError("Nested cone violated: pos_q must be a subset of pos_u.")
                    q_in_kv_dev = torch.searchsorted(pos_kv, pos_q_dev)
                    if validate_pos:
                        valid = (q_in_kv_dev < pos_kv.numel()) & (
                            pos_kv[q_in_kv_dev.clamp(max=pos_kv.numel() - 1)] == pos_q_dev
                        )
                        if not bool(valid.all().item()):
                            raise ValueError("Nested cone violated: pos_q must be a subset of pos_u.")
                else:
                    q_in_kv_dev = torch.empty(0, dtype=torch.long, device=x.device)

        dev_type = x.device.type
        amp_enabled = torch.is_autocast_enabled(dev_type)
        amp_dtype = torch.get_autocast_dtype(dev_type) if amp_enabled else x.dtype
        sm_scale = 1.0 / math.sqrt(block.head_dim)
        needs_bwd = any(ctx.needs_input_grad)

        with torch.no_grad(), torch.autocast(
            device_type=dev_type, enabled=amp_enabled, dtype=amp_dtype
        ):
            h = block._dense_rmsnorm(x, block.norm1_weight)
            q = block.q_proj(h).view(bsz, seq_len, block.num_heads, block.head_dim).transpose(1, 2)
            k = block.k_proj(h).view(bsz, seq_len, block.num_kv_heads, block.head_dim).transpose(1, 2)
            v = block.v_proj(h).view(bsz, seq_len, block.num_kv_heads, block.head_dim).transpose(1, 2)

            attn_compute_dtype = amp_dtype if amp_enabled else q.dtype
            q_in = q.to(dtype=attn_compute_dtype)
            k_in = k.to(dtype=attn_compute_dtype)
            v_in = v.to(dtype=attn_compute_dtype)

            if not needs_bwd:
                o = _dense_causal_sdpa_forward(q_in, k_in, v_in, sm_scale=sm_scale)
                lse_all = None
            else:
                o, lse_all = _dense_causal_sdpa_forward_with_lse(
                    q_in, k_in, v_in, sm_scale=sm_scale, backend=backend
                )

            attn_out = block.o_proj(o.transpose(1, 2).contiguous().view(bsz, seq_len, block.hidden_size))
            x_mid = x + attn_out
            h2 = block._dense_rmsnorm(x_mid, block.norm2_weight)
            mlp_out = block.down_proj(F.silu(block.gate_proj(h2)) * block.up_proj(h2))
            out = x_mid + mlp_out

            if not needs_bwd:
                return out

            x_active = x.index_select(1, pos_kv).contiguous()
            o_active = o.index_select(2, pos_q_dev).contiguous()
            if lse_all is not None:
                lse_active = lse_all.index_select(2, pos_q_dev).contiguous()
            else:
                q_active = q_in.index_select(2, pos_q_dev).contiguous()
                lse_active = compute_causal_lse(
                    q_active, k_in, pos_q_dev, sm_scale=sm_scale, backend=backend, validate_pos=False
                )

            if pos_inactive is not None:
                pos_inact = (
                    pos_inactive
                    if (pos_inactive.device == x.device and pos_inactive.dtype == torch.long)
                    else pos_inactive.to(device=x.device, dtype=torch.long)
                )
            else:
                active_mask = torch.zeros(seq_len, dtype=torch.bool, device=x.device)
                active_mask[pos_kv] = True
                pos_inact = torch.nonzero(~active_mask, as_tuple=False).squeeze(-1)

            k_inact_scale: Optional[torch.Tensor] = None
            v_inact_scale: Optional[torch.Tensor] = None
            offload_lease = None

            if kv_storage not in ("exact", "resident_fp8", "stream_cpu"):
                raise ValueError(
                    f"Unknown kv_storage={kv_storage!r}; expected 'exact', 'resident_fp8', or 'stream_cpu'"
                )
            if pos_kv.numel() == 0 or pos_q_dev.numel() == 0:
                k_inact = torch.empty(0, dtype=attn_compute_dtype, device=x.device)
                v_inact = torch.empty(0, dtype=attn_compute_dtype, device=x.device)
            else:
                k_inact = k_in.index_select(2, pos_inact).contiguous()
                v_inact = v_in.index_select(2, pos_inact).contiguous()

                if kv_storage == "resident_fp8":
                    k_inact, k_inact_scale = quantize_kv_fp8(k_inact)
                    v_inact, v_inact_scale = quantize_kv_fp8(v_inact)
                elif kv_storage == "stream_cpu" and prefetcher is not None and pos_inact.numel() > 0:
                    offload_lease = prefetcher.offload_lease(k_inact, v_inact)
                    k_inact = torch.empty(0, device="cpu")
                    v_inact = torch.empty(0, device="cpu")
                elif kv_storage == "stream_cpu":
                    if x.is_cuda and pos_inact.numel() > 0:
                        k_buf = torch.empty(k_inact.shape, dtype=k_inact.dtype, device="cpu", pin_memory=True)
                        v_buf = torch.empty(v_inact.shape, dtype=v_inact.dtype, device="cpu", pin_memory=True)
                        k_buf.copy_(k_inact, non_blocking=False)
                        v_buf.copy_(v_inact, non_blocking=False)
                        k_inact, v_inact = k_buf, v_buf
                    else:
                        k_inact = k_inact.to("cpu")
                        v_inact = v_inact.to("cpu")

        ctx.save_for_backward(
            x_active,
            o_active,
            lse_active,
            pos_kv,
            pos_q_dev,
            q_in_kv_dev if q_in_kv_dev is not None else torch.empty(0, dtype=torch.long, device=x.device),
            pos_inact,
            k_inact,
            v_inact,
            k_inact_scale if k_inact_scale is not None else torch.empty(0, device=x.device),
            v_inact_scale if v_inact_scale is not None else torch.empty(0, device=x.device),
        )
        ctx.has_asymmetric_q = q_in_kv_dev is not None
        ctx.block = block
        ctx.params = params
        ctx.seq_len = seq_len
        ctx.sm_scale = sm_scale
        ctx.kv_storage = kv_storage
        ctx.backend = backend
        ctx.dev_type = dev_type
        ctx.amp_enabled = amp_enabled
        ctx.amp_dtype = amp_dtype
        ctx.attn_compute_dtype = attn_compute_dtype
        ctx.x_dtype = x.dtype
        ctx.orig_device = x.device
        ctx.offload_lease = offload_lease
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):  # type: ignore[override]
        (
            x_active,
            o_active,
            lse_active,
            pos_kv,
            pos_q,
            q_in_kv_saved,
            pos_inact,
            k_inact,
            v_inact,
            k_inact_scale,
            v_inact_scale,
        ) = ctx.saved_tensors

        block: CDWBDecoderBlock = ctx.block
        params: tuple[torch.Tensor, ...] = ctx.params
        param_needs = ctx.needs_input_grad[10:]
        needs_x = ctx.needs_input_grad[0]
        bsz = x_active.shape[0]
        m_kv = int(pos_kv.numel())
        m_q = int(pos_q.numel())
        seq_len: int = ctx.seq_len
        device: torch.device = ctx.orig_device
        pos_q_in_kv: Optional[torch.Tensor] = q_in_kv_saved if ctx.has_asymmetric_q else None

        if m_kv == 0 or m_q == 0:
            dx = (
                torch.zeros((bsz, seq_len, block.hidden_size), dtype=ctx.x_dtype, device=device)
                if needs_x
                else None
            )
            p_grads = [torch.zeros_like(p) if need else None for p, need in zip(params, param_needs)]
            return (dx, None, None, None, None, None, None, None, None, None, *p_grads)

        param_to_idx = {id(p): i for i, p in enumerate(params)}
        p_grads: list[Optional[torch.Tensor]] = [None] * len(params)

        def _collect_req(submods: Sequence[Union[nn.Module, nn.Parameter]]) -> list[tuple[int, torch.Tensor]]:
            seen: set[int] = set()
            out_list: list[tuple[int, torch.Tensor]] = []
            for item in submods:
                plist = [item] if isinstance(item, nn.Parameter) else list(item.parameters())
                for p in plist:
                    pid = id(p)
                    idx = param_to_idx.get(pid)
                    if idx is not None and param_needs[idx] and pid not in seen:
                        seen.add(pid)
                        out_list.append((idx, p))
            return out_list

        p1_req = _collect_req([block.o_proj, block.norm2_weight, block.gate_proj, block.up_proj, block.down_proj])
        p2_req = _collect_req([block.norm1_weight, block.q_proj, block.k_proj, block.v_proj])

        d_out_q = d_out.index_select(1, pos_q).contiguous()

        # Phase 1: recompute o_proj + residual + norm2 + SwiGLU strictly on |U_q| tokens
        with torch.enable_grad(), torch.autocast(
            device_type=ctx.dev_type, enabled=ctx.amp_enabled, dtype=ctx.amp_dtype
        ):
            x_q_src = x_active if pos_q_in_kv is None else x_active.index_select(1, pos_q_in_kv)
            x_u_p1 = x_q_src.detach().requires_grad_(needs_x)
            o_u_leaf = o_active.detach().requires_grad_(True)
            o_proj_in = o_u_leaf.transpose(1, 2).contiguous().reshape(bsz, m_q, block.hidden_size)
            x_mid_u = x_u_p1 + block.o_proj(o_proj_in)
            h2_u = block._dense_rmsnorm(x_mid_u, block.norm2_weight)
            y_u = x_mid_u + block.down_proj(F.silu(block.gate_proj(h2_u)) * block.up_proj(h2_u))

            p1_targets: list[torch.Tensor] = ([x_u_p1] if needs_x else []) + [o_u_leaf] + [p for _, p in p1_req]
            p1_raw = torch.autograd.grad(y_u, p1_targets, grad_outputs=d_out_q, allow_unused=True)

        p1_cur = 0
        dx_q_resid = None
        if needs_x:
            dx_q_resid = p1_raw[p1_cur]
            p1_cur += 1
        do_q = p1_raw[p1_cur]
        p1_cur += 1
        for (idx, _), g in zip(p1_req, p1_raw[p1_cur:]):
            p_grads[idx] = g
        del y_u, h2_u, x_mid_u, o_proj_in, x_u_p1, o_u_leaf, p1_raw

        # Phase 2: recompute norm1 + k/v_proj on |U_kv| and q_proj strictly on |U_q|
        with torch.enable_grad(), torch.autocast(
            device_type=ctx.dev_type, enabled=ctx.amp_enabled, dtype=ctx.amp_dtype
        ):
            x_u_p2 = x_active.detach().requires_grad_(needs_x)
            h1_kv = block._dense_rmsnorm(x_u_p2, block.norm1_weight)
            h1_q = h1_kv if pos_q_in_kv is None else h1_kv.index_select(1, pos_q_in_kv)
            q_u = block.q_proj(h1_q).view(bsz, m_q, block.num_heads, block.head_dim).transpose(1, 2)
            k_u = block.k_proj(h1_kv).view(bsz, m_kv, block.num_kv_heads, block.head_dim).transpose(1, 2)
            v_u = block.v_proj(h1_kv).view(bsz, m_kv, block.num_kv_heads, block.head_dim).transpose(1, 2)

        # Phase 3: sparse-KV attention backward (no dense attention forward recomputation).
        with torch.no_grad():
            attn_dtype = ctx.attn_compute_dtype
            q_u_c = q_u.detach().to(dtype=attn_dtype).contiguous()
            k_u_c = k_u.detach().to(dtype=attn_dtype).contiguous()
            v_u_c = v_u.detach().to(dtype=attn_dtype).contiguous()
            do_q_c = (
                do_q.to(dtype=attn_dtype).contiguous()
                if do_q is not None
                else torch.zeros_like(o_active, dtype=attn_dtype)
            )

            k_all = torch.empty((bsz, block.num_kv_heads, seq_len, block.head_dim), dtype=attn_dtype, device=device)
            v_all = torch.empty((bsz, block.num_kv_heads, seq_len, block.head_dim), dtype=attn_dtype, device=device)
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

            dq_q = cdwb_flash_bwd_dq(
                q_active=q_u_c,
                k_all=k_all,
                v_all=v_all,
                o_active=o_active,
                do_active=do_q_c,
                lse_active=lse_active,
                pos_u=pos_q,
                sm_scale=ctx.sm_scale,
                backend=ctx.backend,
                validate_pos=False,
            )
            del k_all, v_all

            if pos_q_in_kv is None:
                dk_kv, dv_kv = cdwb_flash_bwd_dkv(
                    q_active=q_u_c,
                    k_active=k_u_c,
                    v_active=v_u_c,
                    o_active=o_active,
                    do_active=do_q_c,
                    lse_active=lse_active,
                    sm_scale=ctx.sm_scale,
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
                    sm_scale=ctx.sm_scale,
                    backend=ctx.backend,
                    pos_q=pos_q,
                    pos_kv=pos_kv,
                )

        # Phase 4: backprop (dq_q, dk_kv, dv_kv) through q/k/v_proj + norm1
        with torch.enable_grad(), torch.autocast(
            device_type=ctx.dev_type, enabled=ctx.amp_enabled, dtype=ctx.amp_dtype
        ):
            p2_targets: list[torch.Tensor] = ([x_u_p2] if needs_x else []) + [p for _, p in p2_req]
            if p2_targets:
                p2_raw = torch.autograd.grad(
                    (q_u, k_u, v_u),
                    p2_targets,
                    grad_outputs=(dq_q.to(dtype=q_u.dtype), dk_kv.to(dtype=k_u.dtype), dv_kv.to(dtype=v_u.dtype)),
                    allow_unused=True,
                )
            else:
                p2_raw = ()

        cursor = 0
        dx_kv_attn = None
        if needs_x:
            dx_kv_attn = p2_raw[cursor]
            cursor += 1
        for (idx, _), g in zip(p2_req, p2_raw[cursor:]):
            p_grads[idx] = g

        dx = None
        if needs_x:
            dx = torch.zeros((bsz, seq_len, block.hidden_size), dtype=ctx.x_dtype, device=device)
            if dx_kv_attn is not None:
                dx.index_copy_(1, pos_kv, dx_kv_attn.to(dtype=ctx.x_dtype))
            if dx_q_resid is not None:
                dx.index_add_(1, pos_q, dx_q_resid.to(dtype=ctx.x_dtype))

        return (dx, None, None, None, None, None, None, None, None, None, *p_grads)


class CDWBDecoderBlock(nn.Module):
    """Pre-LN GQA + SwiGLU decoder block supporting dense, KV-detach, packed-`U`, and U-checkpoint modes."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        intermediate_size: int,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})")
        if num_heads % num_kv_heads != 0:
            raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.intermediate_size = intermediate_size
        self.rms_norm_eps = rms_norm_eps

        self.norm1_weight = nn.Parameter(torch.ones(hidden_size))
        self.norm2_weight = nn.Parameter(torch.ones(hidden_size))

        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=False)

        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def _dense_rmsnorm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_f32 = x.float()
            rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.rms_norm_eps)
            return weight * (x_f32 * rstd).to(dtype=x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        pos_u: Optional[torch.Tensor] = None,
        mode: Literal["dense", "dense_kv_detach", "cdwb_packed"] = "dense",
        kv_storage: KVStorageMode = "exact",
        backend: str = "auto",
        prefetcher: Optional[CDWBStreamPrefetcher] = None,
        u_checkpointing: bool = False,
        pos_inactive: Optional[torch.Tensor] = None,
        validate_pos: bool = True,
        pos_q: Optional[torch.Tensor] = None,
        pos_q_in_kv: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        sm_scale = 1.0 / math.sqrt(self.head_dim)

        if mode == "cdwb_packed":
            if pos_u is None:
                raise ValueError("pos_u is required when mode='cdwb_packed'")

            if u_checkpointing:
                params = tuple(self.parameters())
                return CDWBUCheckpointDecoderBlockFn.apply(
                    x,
                    pos_u,
                    pos_inactive,
                    pos_q,
                    pos_q_in_kv,
                    kv_storage,
                    backend,
                    prefetcher,
                    self,
                    validate_pos,
                    *params,
                )

            pos_out = pos_u if pos_q is None else pos_q
            h = cdwb_packed_rmsnorm(x, self.norm1_weight, self.rms_norm_eps, pos_u, validate_pos=validate_pos)
            q = cdwb_packed_linear(h, self.q_proj.weight, self.q_proj.bias, pos_u, validate_pos=validate_pos)
            k = cdwb_packed_linear(h, self.k_proj.weight, self.k_proj.bias, pos_u, validate_pos=validate_pos)
            v = cdwb_packed_linear(h, self.v_proj.weight, self.v_proj.bias, pos_u, validate_pos=validate_pos)

            q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

            attn_out = cdwb_sparse_kv_attention(
                q,
                k,
                v,
                pos_u=pos_u,
                sm_scale=sm_scale,
                kv_storage=kv_storage,
                backend=backend,
                prefetcher=prefetcher,
                pos_inactive=pos_inactive,
                validate_pos=validate_pos,
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
            attn_out = cdwb_packed_linear(
                attn_out, self.o_proj.weight, self.o_proj.bias, pos_out, validate_pos=validate_pos
            )
            x = x + attn_out

            h2 = cdwb_packed_rmsnorm(x, self.norm2_weight, self.rms_norm_eps, pos_out, validate_pos=validate_pos)
            mlp_out = cdwb_packed_swiglu(
                h2, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight, pos_out, validate_pos=validate_pos
            )
            return x + mlp_out

        # Dense or dense_kv_detach
        h = self._dense_rmsnorm(x, self.norm1_weight)
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)

        if mode == "dense_kv_detach":
            if pos_u is None:
                raise ValueError("pos_u is required when mode='dense_kv_detach'")
            mask = torch.zeros(seq_len, dtype=torch.bool, device=x.device)
            mask[pos_u.to(device=x.device, dtype=torch.long)] = True
            mask_bc = mask.view(1, seq_len, 1)
            k = torch.where(mask_bc, k, k.detach())
            v = torch.where(mask_bc, v, v.detach())
        elif mode != "dense":
            raise ValueError(f"Unknown mode {mode!r}")

        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.num_heads != self.num_kv_heads:
            try:
                attn_out = F.scaled_dot_product_attention(
                    q, k, v, is_causal=True, scale=sm_scale, enable_gqa=True
                )
            except TypeError:
                g = self.num_heads // self.num_kv_heads
                attn_out = F.scaled_dot_product_attention(
                    q,
                    k.repeat_interleave(g, dim=1),
                    v.repeat_interleave(g, dim=1),
                    is_causal=True,
                    scale=sm_scale,
                )
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=sm_scale)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        x = x + self.o_proj(attn_out)

        h2 = self._dense_rmsnorm(x, self.norm2_weight)
        mlp_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp_out


@dataclass
class SavedTensorStats:
    """Unique underlying storage bytes retained by autograd (plus optional prefetcher host buffers)."""

    device_bytes: int = 0
    cpu_offload_bytes: int = 0
    num_storages: int = 0

    @property
    def total_bytes(self) -> int:
        return self.device_bytes + self.cpu_offload_bytes


def _identity_unpack(t: torch.Tensor) -> torch.Tensor:
    """Module-level identity unpack hook (avoids closure/frame reference cycles on OOM)."""
    return t


@contextmanager
def track_saved_activation_bytes(
    exclude_params: Optional[Union[nn.Module, Sequence[nn.Module]]] = None,
    primary_device: Optional[torch.device] = None,
    prefetcher: Optional[CDWBStreamPrefetcher] = None,
) -> Iterator[SavedTensorStats]:
    """Measure unique underlying storage bytes saved by autograd during forward, excluding
    model parameter storages.

    Uses `t.untyped_storage().data_ptr()` and `t.untyped_storage().nbytes()` so tensor views
    account for their actual retained allocation rather than only the view slice size.
    If `prefetcher` is provided, its currently retained host offload bytes are added to
    `cpu_offload_bytes` on context exit.
    """
    stats = SavedTensorStats()
    seen_storages: set[Tuple[int, str]] = set()
    param_storages: set[Tuple[int, str]] = set()
    inferred_device = primary_device

    modules: Sequence[nn.Module] = ()
    if isinstance(exclude_params, nn.Module):
        modules = (exclude_params,)
    elif exclude_params is not None:
        modules = tuple(exclude_params)

    for mod in modules:
        for p in mod.parameters():
            st = p.untyped_storage()
            param_storages.add((st.data_ptr(), str(p.device)))
            if inferred_device is None:
                inferred_device = p.device

    def pack_hook(t: torch.Tensor) -> torch.Tensor:
        if t.numel() > 0:
            st = t.untyped_storage()
            key = (st.data_ptr(), str(t.device))
            if key not in param_storages and key not in seen_storages:
                seen_storages.add(key)
                nbytes = int(st.nbytes())
                stats.num_storages += 1
                if inferred_device is not None and inferred_device.type != "cpu" and t.device.type == "cpu":
                    stats.cpu_offload_bytes += nbytes
                else:
                    stats.device_bytes += nbytes
        # Return a detached alias (shares storage, grad_fn=None) so C++ SavedVariable does not
        # form an uncollectable reference cycle if forward aborts (e.g. OOM) before backward runs.
        return t.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, _identity_unpack):
        yield stats

    if prefetcher is not None:
        stats.cpu_offload_bytes += prefetcher.current_host_bytes
