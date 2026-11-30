"""Fused Triton forward-only elementwise/norm/RoPE kernels for CDWB `no_grad` U-checkpoint forward.

All ops match HuggingFace Qwen2 / Qwen3 / Llama exact numerics (including FP32 RMSNorm variance
and cast-to-input-dtype before weight scaling) and fall back cleanly to PyTorch on CPU or when
Triton is unavailable.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _rmsnorm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_x_row,
        stride_y_row,
        N_COLS,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < N_COLS
        offs_i64 = offs.to(tl.int64)

        x = tl.load(X_ptr + row_idx * stride_x_row + offs_i64, mask=mask, other=0.0)
        x_f32 = x.to(tl.float32)
        mean_sq = tl.sum(x_f32 * x_f32, axis=0) / N_COLS
        rstd = tl.math.rsqrt(mean_sq + eps)
        # Match HF RMSNorm: cast normalized activation back to x.dtype before weight multiply,
        # performing the multiply in fp32 for Triton BF16 portability before casting on store.
        x_norm = (x_f32 * rstd).to(X_ptr.dtype.element_ty).to(tl.float32)
        w = tl.load(W_ptr + offs_i64, mask=mask, other=0.0).to(tl.float32)
        y = (x_norm * w).to(Y_ptr.dtype.element_ty)
        tl.store(Y_ptr + row_idx * stride_y_row + offs_i64, y, mask=mask)

    @triton.jit
    def _silu_mul_fwd_kernel(
        Gate_ptr,
        Up_ptr,
        Out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < n_elements
        g = tl.load(Gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(Up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = (g * sig).to(Out_ptr.dtype.element_ty).to(tl.float32)
        out = (silu_g * u).to(Out_ptr.dtype.element_ty)
        tl.store(Out_ptr + offs, out, mask=mask)

    @triton.jit
    def _rope_fwd_kernel(
        X_ptr,
        Cos_ptr,
        Sin_ptr,
        Out_ptr,
        stride_xb,
        stride_xh,
        stride_xt,
        stride_xd,
        stride_cb,
        stride_ct,
        stride_cd,
        stride_ob,
        stride_oh,
        stride_ot,
        stride_od,
        H,
        T,
        COS_B,
        HALF_D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H
        b_cos = 0 if COS_B == 1 else b

        offs = tl.arange(0, BLOCK_D)
        mask = offs < HALF_D
        offs_i64 = offs.to(tl.int64)
        offs2_i64 = offs_i64 + HALF_D

        x_base = X_ptr + b * stride_xb + h * stride_xh + pid_t * stride_xt
        x1 = tl.load(x_base + offs_i64 * stride_xd, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_base + offs2_i64 * stride_xd, mask=mask, other=0.0).to(tl.float32)

        c_base = Cos_ptr + b_cos * stride_cb + pid_t * stride_ct
        s_base = Sin_ptr + b_cos * stride_cb + pid_t * stride_ct
        c1 = tl.load(c_base + offs_i64 * stride_cd, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(c_base + offs2_i64 * stride_cd, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_base + offs_i64 * stride_cd, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_base + offs2_i64 * stride_cd, mask=mask, other=0.0).to(tl.float32)

        # Match HF `(x * cos) + (rotate_half(x) * sin)` in fp32 for Triton BF16 portability.
        out_ty = Out_ptr.dtype.element_ty
        y1 = ((x1 * c1) - (x2 * s1)).to(out_ty)
        y2 = ((x2 * c2) + (x1 * s2)).to(out_ty)

        o_base = Out_ptr + b * stride_ob + h * stride_oh + pid_t * stride_ot
        tl.store(o_base + offs_i64 * stride_od, y1, mask=mask)
        tl.store(o_base + offs2_i64 * stride_od, y2, mask=mask)


def fused_rmsnorm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Forward-only RMSNorm (supports 2D/3D/4D last-dim normalization) with fused Triton on CUDA."""
    out_dtype = torch.promote_types(x.dtype, weight.dtype)
    if (
        _HAS_TRITON
        and x.is_cuda
        and not torch.is_grad_enabled()
        and x.numel() > 0
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        d = int(x.shape[-1])
        block_size = triton.next_power_of_2(d)
        if block_size <= 16384:
            x_2d = x.contiguous().reshape(-1, d)
            w_c = weight.contiguous()
            y_2d = torch.empty(x_2d.shape, dtype=out_dtype, device=x.device)
            n_rows = int(x_2d.shape[0])
            num_warps = 4 if block_size <= 2048 else (8 if block_size <= 8192 else 16)
            _rmsnorm_fwd_kernel[(n_rows,)](
                x_2d,
                w_c,
                y_2d,
                x_2d.stride(0),
                y_2d.stride(0),
                d,
                float(eps),
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
            return y_2d.view(x.shape)

    with torch.autocast(device_type=x.device.type, enabled=False):
        x_f32 = x.float()
        rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        return weight * (x_f32 * rstd).to(dtype=x.dtype)


def fused_silu_mul_fwd(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Forward-only `F.silu(gate) * up` with fused 1-pass Triton kernel on CUDA."""
    if (
        _HAS_TRITON
        and gate.is_cuda
        and not torch.is_grad_enabled()
        and gate.numel() > 0
        and gate.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and up.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        g_c = gate.contiguous()
        u_c = up.contiguous()
        out_dtype = torch.promote_types(g_c.dtype, u_c.dtype)
        out = torch.empty(g_c.shape, dtype=out_dtype, device=g_c.device)
        n_elem = int(g_c.numel())
        block_size = 1024
        grid = (triton.cdiv(n_elem, block_size),)
        _silu_mul_fwd_kernel[grid](
            g_c,
            u_c,
            out,
            n_elem,
            BLOCK_SIZE=block_size,
            num_warps=4,
        )
        return out
    return F.silu(gate) * up


def fused_rope_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward-only RoPE on `q [B, H_q, T, D]` and `k [B, H_kv, T, D]` with fused Triton on CUDA."""
    cos_in = cos.unsqueeze(0) if cos.ndim == 2 else cos
    sin_in = sin.unsqueeze(0) if sin.ndim == 2 else sin

    if (
        _HAS_TRITON
        and q.is_cuda
        and not torch.is_grad_enabled()
        and q.numel() > 0
        and q.shape[-1] % 2 == 0
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and k.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and cos_in.ndim == 3
        and sin_in.ndim == 3
        and cos_in.shape == sin_in.shape
        and cos_in.shape[0] in (1, q.shape[0])
        and cos_in.shape[1] >= q.shape[2]
        and cos_in.shape[-1] == q.shape[-1]
        and k.shape[0] == q.shape[0]
        and k.shape[2] == q.shape[2]
        and k.shape[-1] == q.shape[-1]
    ):
        half_d = int(q.shape[-1]) // 2
        block_d = max(16, triton.next_power_of_2(half_d))
        if block_d <= 512:
            cos_c = cos_in.contiguous()
            sin_c = sin_in.contiguous()
            cos_b = int(cos_c.shape[0])

            def _apply_one(x: torch.Tensor) -> torch.Tensor:
                bsz, n_h, seq_len, _ = x.shape
                out_dtype = torch.promote_types(x.dtype, cos_c.dtype)
                out = torch.empty(x.shape, dtype=out_dtype, device=x.device)
                grid = (seq_len, bsz * n_h)
                _rope_fwd_kernel[grid](
                    x,
                    cos_c,
                    sin_c,
                    out,
                    x.stride(0),
                    x.stride(1),
                    x.stride(2),
                    x.stride(3),
                    cos_c.stride(0),
                    cos_c.stride(1),
                    cos_c.stride(2),
                    out.stride(0),
                    out.stride(1),
                    out.stride(2),
                    out.stride(3),
                    n_h,
                    seq_len,
                    cos_b,
                    HALF_D=half_d,
                    BLOCK_D=block_d,
                    num_warps=4,
                )
                return out

            return _apply_one(q), _apply_one(k)

    # PyTorch reference fallback (matches cdwb.hooks._apply_rotary_emb exactly)
    c4 = cos_in.unsqueeze(1) if cos_in.ndim == 3 else cos_in
    s4 = sin_in.unsqueeze(1) if sin_in.ndim == 3 else sin_in
    half = q.shape[-1] // 2
    q_rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
    k_rot = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
    return (q * c4) + (q_rot * s4), (k * c4) + (k_rot * s4)
