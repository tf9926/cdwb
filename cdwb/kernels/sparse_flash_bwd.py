"""Sparse-KV causal attention backward kernels (`cdwb_flash_bwd_dq`, `cdwb_flash_bwd_dkv`)
and `CDWBSparseKVAttention` autograd wrapper.

Contract
--------
- Forward: dense causal SDPA on unpadded square sequences (`q.shape[2] == k.shape[2] == v.shape[2]`).
  Rectangular / KV-cached attention (`q_len != kv_len`) is rejected explicitly.
- Saved state:
    * Active slices `Q[U]`, `O[U]`, `LSE[U]`, `K[U]`, `V[U]` (`M = |U|`).
    * Inactive `K[U^c]`, `V[U^c]` stored per `kv_storage`:
        - `"exact"`: full precision on device.
        - `"resident_fp8"`: 1-byte FP8 (or int8 fallback) + per-row float32 scale on device.
        - `"stream_cpu"`: host-offloaded via `CDWBStreamPrefetcher` (handle-keyed) or
          blocking pinned D2H fallback when no prefetcher is supplied.
- Backward:
    * First-order autograd only.
    * `dQ[U^c] = 0`, `dK[U^c] = 0`, `dV[U^c] = 0`.
    * Note: Because the PyTorch tensor API returns full `[B, H, T, D]` gradients, dense zero-padded
      gradient tensors and reconstructed `K_all, V_all` are materialized transiently during backward.
"""

from __future__ import annotations

import math
from typing import Literal, Optional, Tuple

import torch
import torch.nn.functional as F

from cdwb.kernels.harvest_anchors import compute_causal_lse
from cdwb.kernels.stream_prefetch import CDWBStreamPrefetcher

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

KVStorageMode = Literal["exact", "resident_fp8", "stream_cpu"]

_FP8_E4M3_MAX = 448.0
_LOG2E = 1.4426950408889634


if _HAS_TRITON:

    @triton.jit
    def _quantize_kv_fp8_kernel(
        X_ptr,
        Q_ptr,
        S_ptr,
        stride_x_row,
        stride_q_row,
        D,
        FP8_MAX: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        offs_i64 = offs.to(tl.int64)

        x = tl.load(X_ptr + row * stride_x_row + offs_i64, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=0)
        amax = tl.maximum(amax, 1.0e-12)
        scale = amax / FP8_MAX
        q = tl.maximum(tl.minimum(x / scale, FP8_MAX), -FP8_MAX).to(Q_ptr.dtype.element_ty)
        tl.store(Q_ptr + row * stride_q_row + offs_i64, q, mask=mask)
        tl.store(S_ptr + row, scale)

    @triton.jit
    def _dequantize_kv_fp8_kernel(
        Q_ptr,
        S_ptr,
        Y_ptr,
        stride_q_row,
        stride_y_row,
        D,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        offs_i64 = offs.to(tl.int64)

        q = tl.load(Q_ptr + row * stride_q_row + offs_i64, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(S_ptr + row).to(tl.float32)
        y = (q * scale).to(Y_ptr.dtype.element_ty)
        tl.store(Y_ptr + row * stride_y_row + offs_i64, y, mask=mask)


def quantize_kv_fp8(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[B, H_kv, N, D]` to 1-byte FP8 (`float8_e4m3fn`, or `int8` fallback) + scale."""
    if t.numel() == 0:
        q_dtype = getattr(torch, "float8_e4m3fn", torch.int8)
        return (
            torch.empty_like(t, dtype=q_dtype),
            torch.empty(t.shape[:-1] + (1,), dtype=torch.float32, device=t.device),
        )

    if (
        _HAS_TRITON
        and t.is_cuda
        and hasattr(torch, "float8_e4m3fn")
        and t.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        d = int(t.shape[-1])
        block_d = max(16, triton.next_power_of_2(d))
        if block_d <= 1024:
            x_2d = t.contiguous().reshape(-1, d)
            n_rows = int(x_2d.shape[0])
            q_2d = torch.empty((n_rows, d), dtype=torch.float8_e4m3fn, device=t.device)
            s_1d = torch.empty((n_rows,), dtype=torch.float32, device=t.device)
            _quantize_kv_fp8_kernel[(n_rows,)](
                x_2d,
                q_2d,
                s_1d,
                x_2d.stride(0),
                q_2d.stride(0),
                d,
                FP8_MAX=_FP8_E4M3_MAX,
                BLOCK_D=block_d,
                num_warps=4,
            )
            return q_2d.view(t.shape), s_1d.view(t.shape[:-1] + (1,))

    t_f32 = t.float()
    amax = t_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)

    if hasattr(torch, "float8_e4m3fn"):
        scale = amax / _FP8_E4M3_MAX
        q = (t_f32 / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        return q, scale

    scale = amax / 127.0
    q = torch.round((t_f32 / scale).clamp(-127.0, 127.0)).to(torch.int8)
    return q, scale


def dequantize_kv_fp8(q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Dequantize `(q, scale)` produced by `quantize_kv_fp8` back to `dtype`."""
    if q.numel() == 0:
        return torch.empty_like(q, dtype=dtype)
    if (
        _HAS_TRITON
        and q.is_cuda
        and dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        d = int(q.shape[-1])
        block_d = max(16, triton.next_power_of_2(d))
        if block_d <= 1024:
            q_2d = q.contiguous().reshape(-1, d)
            s_1d = scale.contiguous().reshape(-1)
            n_rows = int(q_2d.shape[0])
            y_2d = torch.empty((n_rows, d), dtype=dtype, device=q.device)
            _dequantize_kv_fp8_kernel[(n_rows,)](
                q_2d,
                s_1d,
                y_2d,
                q_2d.stride(0),
                y_2d.stride(0),
                d,
                BLOCK_D=block_d,
                num_warps=4,
            )
            return y_2d.view(q.shape)
    return (q.float() * scale).to(dtype=dtype)


def _validate_dq_inputs(
    q_active: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    o_active: torch.Tensor,
    do_active: torch.Tensor,
    lse_active: torch.Tensor,
    pos_u: torch.Tensor,
    validate_pos: bool = True,
) -> tuple[int, int, int, int, int, int]:
    if q_active.ndim != 4 or k_all.ndim != 4 or v_all.ndim != 4:
        raise ValueError("q_active, k_all, and v_all must be 4D tensors")
    bsz, h_q, m_u, head_dim = q_active.shape
    bsz_k, h_kv, seq_len, d_k = k_all.shape
    if k_all.shape != v_all.shape:
        raise ValueError(f"k_all {tuple(k_all.shape)} and v_all {tuple(v_all.shape)} must match")
    if bsz != bsz_k or d_k != head_dim:
        raise ValueError(f"Incompatible shapes: q_active={tuple(q_active.shape)}, k_all={tuple(k_all.shape)}")
    if h_kv <= 0 or h_q <= 0 or h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be a positive multiple of H_kv ({h_kv})")
    if o_active.shape != q_active.shape or do_active.shape != q_active.shape:
        raise ValueError(
            f"o_active {tuple(o_active.shape)} and do_active {tuple(do_active.shape)} "
            f"must match q_active {tuple(q_active.shape)}"
        )
    if lse_active.shape != (bsz, h_q, m_u):
        raise ValueError(f"lse_active must have shape {(bsz, h_q, m_u)}, got {tuple(lse_active.shape)}")
    if pos_u.ndim != 1 or pos_u.shape[0] != m_u:
        raise ValueError(f"pos_u must have shape [{m_u}], got {tuple(pos_u.shape)}")
    dev = q_active.device
    if any(t.device != dev for t in (k_all, v_all, o_active, do_active, lse_active)):
        raise ValueError("All tensor arguments to cdwb_flash_bwd_dq must be on the same device")
    if any(t.dtype != q_active.dtype for t in (k_all, v_all, o_active, do_active)):
        raise ValueError(
            "Mixed dtypes are not supported in cdwb_flash_bwd_dq: "
            f"q={q_active.dtype}, k={k_all.dtype}, v={v_all.dtype}, "
            f"o={o_active.dtype}, do={do_active.dtype}. Align inputs to a single compute dtype first."
        )
    if validate_pos and m_u > 0 and seq_len > 0:
        p_min = int(pos_u.min().item())
        p_max = int(pos_u.max().item())
        if p_min < 0 or p_max >= seq_len:
            raise ValueError(f"pos_u out of bounds for seq_len={seq_len}: [{p_min}, {p_max}]")
    return bsz, h_q, h_kv, m_u, seq_len, head_dim


def _validate_dkv_inputs(
    q_active: torch.Tensor,
    k_active: torch.Tensor,
    v_active: torch.Tensor,
    o_active: torch.Tensor,
    do_active: torch.Tensor,
    lse_active: torch.Tensor,
    pos_q: Optional[torch.Tensor] = None,
    pos_kv: Optional[torch.Tensor] = None,
) -> tuple[int, int, int, int, int, int]:
    if q_active.ndim != 4 or k_active.ndim != 4 or v_active.ndim != 4:
        raise ValueError("q_active, k_active, and v_active must be 4D tensors")
    bsz, h_q, m_q, head_dim = q_active.shape
    bsz_k, h_kv, m_kv, d_k = k_active.shape
    if k_active.shape != v_active.shape:
        raise ValueError(f"k_active {tuple(k_active.shape)} and v_active {tuple(v_active.shape)} must match")
    if (pos_q is None) != (pos_kv is None):
        raise ValueError("Provide either both `pos_q` and `pos_kv` (rectangular) or neither (square).")
    if bsz != bsz_k or d_k != head_dim:
        raise ValueError(
            f"Incompatible active shapes: q={tuple(q_active.shape)}, k={tuple(k_active.shape)}"
        )
    if pos_q is None:
        if m_kv != m_q:
            raise ValueError(
                f"Incompatible active shapes: q={tuple(q_active.shape)}, k={tuple(k_active.shape)} "
                "(pass pos_q and pos_kv for rectangular nested-cone dkv)."
            )
    else:
        assert pos_kv is not None
        if pos_q.ndim != 1 or pos_q.shape[0] != m_q:
            raise ValueError(f"pos_q must have shape [{m_q}], got {tuple(pos_q.shape)}")
        if pos_kv.ndim != 1 or pos_kv.shape[0] != m_kv:
            raise ValueError(f"pos_kv must have shape [{m_kv}], got {tuple(pos_kv.shape)}")
    if h_kv <= 0 or h_q <= 0 or h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be a positive multiple of H_kv ({h_kv})")
    if o_active.shape != q_active.shape or do_active.shape != q_active.shape:
        raise ValueError("o_active and do_active must match q_active shape")
    if lse_active.shape != (bsz, h_q, m_q):
        raise ValueError(f"lse_active must have shape {(bsz, h_q, m_q)}, got {tuple(lse_active.shape)}")
    dev = q_active.device
    if any(t.device != dev for t in (k_active, v_active, o_active, do_active, lse_active)):
        raise ValueError("All tensor arguments to cdwb_flash_bwd_dkv must be on the same device")
    if any(t.dtype != q_active.dtype for t in (k_active, v_active, o_active, do_active)):
        raise ValueError(
            "Mixed dtypes are not supported in cdwb_flash_bwd_dkv: "
            f"q={q_active.dtype}, k={k_active.dtype}, v={v_active.dtype}, "
            f"o={o_active.dtype}, do={do_active.dtype}. Align inputs to a single compute dtype first."
        )
    return bsz, h_q, h_kv, m_q, m_kv, head_dim


def flash_bwd_dq_ref(
    q_active: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    o_active: torch.Tensor,
    do_active: torch.Tensor,
    lse_active: torch.Tensor,
    pos_u: torch.Tensor,
    sm_scale: Optional[float] = None,
    block_m: int = 64,
    block_n: int = 128,
) -> torch.Tensor:
    """Tiled float32 PyTorch reference for `cdwb_flash_bwd_dq`."""
    bsz, h_q, h_kv, m_u, seq_len, head_dim = _validate_dq_inputs(
        q_active, k_all, v_all, o_active, do_active, lse_active, pos_u
    )
    if m_u == 0:
        return torch.empty_like(q_active)

    scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)
    pos = pos_u.to(device=q_active.device, dtype=torch.long)
    group_size = h_q // h_kv

    delta = (do_active.float() * o_active.float()).sum(dim=-1)  # [B, H_q, M]
    lse_f32 = lse_active.float()
    dq_out = torch.zeros((bsz, h_q, m_u, head_dim), dtype=torch.float32, device=q_active.device)

    with torch.autocast(device_type=q_active.device.type, enabled=False):
        for i0 in range(0, m_u, block_m):
            i1 = min(i0 + block_m, m_u)
            bm = i1 - i0
            q_blk = q_active[:, :, i0:i1, :].float().view(bsz, h_kv, group_size, bm, head_dim)
            do_blk = do_active[:, :, i0:i1, :].float().view(bsz, h_kv, group_size, bm, head_dim)
            lse_blk = lse_f32[:, :, i0:i1].view(bsz, h_kv, group_size, bm, 1)
            d_blk = delta[:, :, i0:i1].view(bsz, h_kv, group_size, bm, 1)
            q_pos_blk = pos[i0:i1]
            n_limit = min(seq_len, int(q_pos_blk.max().item()) + 1)

            dq_acc = torch.zeros_like(q_blk)
            for j0 in range(0, n_limit, block_n):
                j1 = min(j0 + block_n, n_limit)
                bn = j1 - j0
                k_blk = k_all[:, :, j0:j1, :].float().unsqueeze(2)  # [B, H_kv, 1, bn, D]
                v_blk = v_all[:, :, j0:j1, :].float().unsqueeze(2)

                k_idx = torch.arange(j0, j1, device=q_active.device, dtype=torch.long)
                causal = (k_idx.unsqueeze(0) <= q_pos_blk.unsqueeze(1)).view(1, 1, 1, bm, bn)

                scores = torch.matmul(q_blk, k_blk.transpose(-2, -1)) * scale
                diff = torch.where(causal, scores - lse_blk, torch.full_like(scores, -1.0e9))
                p = torch.where(causal, torch.exp(diff), torch.zeros_like(scores))
                dp = torch.matmul(do_blk, v_blk.transpose(-2, -1))
                ds = p * (dp - d_blk) * scale
                dq_acc = dq_acc + torch.matmul(ds, k_blk)

            dq_out[:, :, i0:i1, :] = dq_acc.view(bsz, h_q, bm, head_dim)

    return dq_out.to(dtype=q_active.dtype)


if _HAS_TRITON:

    @triton.jit
    def _cdwb_flash_bwd_dq_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        dO_ptr,
        LSE_ptr,
        Delta_ptr,
        PosU_ptr,
        dQ_ptr,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_dob,
        stride_doh,
        stride_dom,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_lm,
        stride_dqb,
        stride_dqh,
        stride_dqm,
        stride_dqd,
        M_u,
        T,
        H_q,
        GROUP_SIZE,
        sm_scale,
        sm_scale_log2,
        INPUT_PRECISION: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Triton kernel for sparse active-query dQ backward with split interior/diagonal causal loop."""
        LOG2E: tl.constexpr = 1.4426950408889634
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)

        b = (pid_bh // H_q).to(tl.int64)
        h_q = (pid_bh % H_q).to(tl.int64)
        h_kv = h_q // GROUP_SIZE

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < M_u
        mask_d = offs_d < HEAD_DIM
        offs_m_i64 = offs_m.to(tl.int64)
        offs_d_i64 = offs_d.to(tl.int64)

        q_pos = tl.load(PosU_ptr + offs_m_i64, mask=mask_m, other=-1)
        max_q_pos = tl.max(q_pos, axis=0)
        min_q_pos = tl.min(tl.where(mask_m, q_pos, T), axis=0)

        q_ptrs = (
            Q_ptr + b * stride_qb + h_q * stride_qh + offs_m_i64[:, None] * stride_qm + offs_d_i64[None, :] * stride_qd
        )
        do_ptrs = (
            dO_ptr + b * stride_dob + h_q * stride_doh + offs_m_i64[:, None] * stride_dom + offs_d_i64[None, :] * stride_dod
        )
        q_tile = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)
        do_tile = tl.load(do_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

        lse_log2 = tl.load(
            LSE_ptr + b * stride_lb + h_q * stride_lh + offs_m_i64 * stride_lm, mask=mask_m, other=0.0
        ) * LOG2E
        delta_tile = tl.load(
            Delta_ptr + b * stride_lb + h_q * stride_lh + offs_m_i64 * stride_lm, mask=mask_m, other=0.0
        )

        dq_acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

        n_end = tl.minimum(T, max_q_pos + 1)
        full_end = tl.minimum(T, min_q_pos + 1)

        n0 = 0
        # Fast path: strictly causal interior tiles (no per-element causal masking needed).
        while n0 + BLOCK_N <= full_end:
            offs_n_i64 = (n0 + tl.arange(0, BLOCK_N)).to(tl.int64)
            k_ptrs = (
                K_ptr + b * stride_kb + h_kv * stride_kh + offs_n_i64[:, None] * stride_kn + offs_d_i64[None, :] * stride_kd
            )
            v_ptrs = (
                V_ptr + b * stride_vb + h_kv * stride_vh + offs_n_i64[:, None] * stride_vn + offs_d_i64[None, :] * stride_vd
            )
            k_tile = tl.load(k_ptrs, mask=mask_d[None, :], other=0.0)
            v_tile = tl.load(v_ptrs, mask=mask_d[None, :], other=0.0)

            qk_log2 = tl.dot(q_tile, tl.trans(k_tile), input_precision=INPUT_PRECISION) * sm_scale_log2
            p = tl.where(mask_m[:, None], tl.math.exp2(qk_log2 - lse_log2[:, None]), 0.0)

            dp = tl.dot(do_tile, tl.trans(v_tile), input_precision=INPUT_PRECISION)
            ds = (p * (dp - delta_tile[:, None]) * sm_scale).to(k_tile.dtype)
            dq_acc += tl.dot(ds, k_tile, input_precision=INPUT_PRECISION)
            n0 += BLOCK_N

        # Boundary / diagonal tiles requiring explicit causal masking.
        while n0 < n_end:
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T
            offs_n_i64 = offs_n.to(tl.int64)

            k_ptrs = (
                K_ptr + b * stride_kb + h_kv * stride_kh + offs_n_i64[:, None] * stride_kn + offs_d_i64[None, :] * stride_kd
            )
            v_ptrs = (
                V_ptr + b * stride_vb + h_kv * stride_vh + offs_n_i64[:, None] * stride_vn + offs_d_i64[None, :] * stride_vd
            )
            k_tile = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)
            v_tile = tl.load(v_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)

            qk_log2 = tl.dot(q_tile, tl.trans(k_tile), input_precision=INPUT_PRECISION) * sm_scale_log2
            causal = (offs_n[None, :] <= q_pos[:, None]) & mask_m[:, None] & mask_n[None, :]
            diff = tl.where(causal, qk_log2 - lse_log2[:, None], -1.0e9)
            p = tl.where(causal, tl.math.exp2(diff), 0.0)

            dp = tl.dot(do_tile, tl.trans(v_tile), input_precision=INPUT_PRECISION)
            ds = (p * (dp - delta_tile[:, None]) * sm_scale).to(k_tile.dtype)
            dq_acc += tl.dot(ds, k_tile, input_precision=INPUT_PRECISION)
            n0 += BLOCK_N

        dq_ptrs = (
            dQ_ptr + b * stride_dqb + h_q * stride_dqh + offs_m_i64[:, None] * stride_dqm + offs_d_i64[None, :] * stride_dqd
        )
        tl.store(dq_ptrs, dq_acc.to(dQ_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_d[None, :])


def _select_triton_launch_config(
    device: torch.device,
    dtype: torch.dtype,
    head_dim: int,
    *,
    kernel: str = "dq",
    cc_override: Optional[tuple[int, int]] = None,
) -> tuple[int, int, int, int, str]:
    """Select architecture-aware `(block_m, block_n, num_warps, num_stages, input_precision)`.

    On Hopper+ (SM90+, 228 KB SMEM), `BLOCK_N=128, num_stages=3` fits cleanly in shared memory
    for `head_dim <= 128` BF16/FP16 kernels. On Ampere/Ada (SM80/SM89, 100-164 KB SMEM),
    3-stage `128x128` K+V pipelines exceed SMEM/register budgets and spill heavily, so we cap
    `BLOCK_N=64, num_stages=2`. For BF16/FP16 inputs, avoid `"ieee"` (which is intended for FP32
    and can degrade Tensor Core lowering on older Triton/SM80 toolchains).
    """
    is_low_prec = dtype in (torch.float16, torch.bfloat16)
    if cc_override is not None:
        major = int(cc_override[0])
    elif device.type == "cuda" and torch.cuda.is_available():
        major = int(torch.cuda.get_device_capability(device)[0])
    else:
        major = 9

    is_hopper_plus = major >= 9
    block_m = 64
    num_warps = 4
    input_precision = "tf32" if is_low_prec else "ieee"

    if kernel == "dkv":
        block_n = 64
        num_stages = 3 if (is_hopper_plus and is_low_prec and head_dim <= 128) else 2
    else:
        block_n = 128 if (is_hopper_plus and is_low_prec and head_dim <= 128) else 64
        num_stages = 3 if (is_hopper_plus and is_low_prec and head_dim <= 128) else 2

    return block_m, block_n, num_warps, num_stages, input_precision


def cdwb_flash_bwd_dq(
    q_active: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    o_active: torch.Tensor,
    do_active: torch.Tensor,
    lse_active: torch.Tensor,
    pos_u: torch.Tensor,
    sm_scale: Optional[float] = None,
    backend: str = "auto",
    validate_pos: bool = True,
) -> torch.Tensor:
    """Compute `dQ_active` for active tokens `pos_u` against all causal K, V."""
    if backend not in ("auto", "triton", "ref"):
        raise ValueError(f"Unknown backend {backend!r}")

    bsz, h_q, h_kv, m_u, seq_len, head_dim = _validate_dq_inputs(
        q_active, k_all, v_all, o_active, do_active, lse_active, pos_u, validate_pos=validate_pos
    )

    use_triton = backend == "triton" or (backend == "auto" and _HAS_TRITON and q_active.is_cuda)
    if backend == "triton" and not (_HAS_TRITON and q_active.is_cuda):
        raise RuntimeError("backend='triton' requires CUDA and an installed `triton` package.")

    if not use_triton or m_u == 0:
        return flash_bwd_dq_ref(
            q_active=q_active,
            k_all=k_all,
            v_all=v_all,
            o_active=o_active,
            do_active=do_active,
            lse_active=lse_active,
            pos_u=pos_u,
            sm_scale=sm_scale,
        )

    scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)

    q_c = q_active.contiguous()
    k_c = k_all.to(dtype=q_c.dtype).contiguous()
    v_c = v_all.to(dtype=q_c.dtype).contiguous()
    do_c = do_active.to(dtype=q_c.dtype).contiguous()
    lse_c = lse_active.to(dtype=torch.float32).contiguous()
    delta_c = (do_c.float() * o_active.float()).sum(dim=-1).contiguous()
    pos_c = pos_u.to(device=q_active.device, dtype=torch.int32).contiguous()
    dq_out = torch.empty_like(q_c)

    block_m, block_n, num_warps, num_stages, input_precision = _select_triton_launch_config(
        q_c.device, q_c.dtype, head_dim, kernel="dq"
    )
    block_d = max(16, triton.next_power_of_2(head_dim))
    grid = (triton.cdiv(m_u, block_m), bsz * h_q)

    _cdwb_flash_bwd_dq_kernel[grid](
        q_c,
        k_c,
        v_c,
        do_c,
        lse_c,
        delta_c,
        pos_c,
        dq_out,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        q_c.stride(3),
        k_c.stride(0),
        k_c.stride(1),
        k_c.stride(2),
        k_c.stride(3),
        v_c.stride(0),
        v_c.stride(1),
        v_c.stride(2),
        v_c.stride(3),
        do_c.stride(0),
        do_c.stride(1),
        do_c.stride(2),
        do_c.stride(3),
        lse_c.stride(0),
        lse_c.stride(1),
        lse_c.stride(2),
        dq_out.stride(0),
        dq_out.stride(1),
        dq_out.stride(2),
        dq_out.stride(3),
        m_u,
        seq_len,
        h_q,
        h_q // h_kv,
        scale,
        scale * _LOG2E,
        INPUT_PRECISION=input_precision,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        HEAD_DIM=head_dim,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return dq_out


def flash_bwd_dkv_ref(
    q_active: torch.Tensor,
    k_active: torch.Tensor,
    v_active: torch.Tensor,
    o_active: torch.Tensor,
    do_active: torch.Tensor,
    lse_active: torch.Tensor,
    sm_scale: Optional[float] = None,
    block_m: int = 64,
    block_n: int = 64,
    pos_q: Optional[torch.Tensor] = None,
    pos_kv: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tiled float32 PyTorch reference for `cdwb_flash_bwd_dkv` on sorted active indices.

    Supports both square (`pos_q is None`, `m_q == m_kv`) and rectangular nested-cone
    (`pos_q` and `pos_kv` provided, `m_q <= m_kv`) active blocks without zero-padding.
    """
    bsz, h_q, h_kv, m_q, m_kv, head_dim = _validate_dkv_inputs(
        q_active, k_active, v_active, o_active, do_active, lse_active, pos_q=pos_q, pos_kv=pos_kv
    )
    if m_kv == 0 or m_q == 0:
        return torch.zeros_like(k_active), torch.zeros_like(v_active)

    scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)
    group_size = h_q // h_kv
    dev = q_active.device

    delta = (do_active.float() * o_active.float()).sum(dim=-1)
    lse_f32 = lse_active.float()

    dk_out = torch.zeros((bsz, h_kv, m_kv, head_dim), dtype=torch.float32, device=k_active.device)
    dv_out = torch.zeros((bsz, h_kv, m_kv, head_dim), dtype=torch.float32, device=v_active.device)

    pos_q_dev = pos_q.to(device=dev, dtype=torch.long) if pos_q is not None else None
    pos_kv_dev = pos_kv.to(device=dev, dtype=torch.long) if pos_kv is not None else None

    with torch.autocast(device_type=dev.type, enabled=False):
        for j0 in range(0, m_kv, block_n):
            j1 = min(j0 + block_n, m_kv)
            bn = j1 - j0
            k_blk = k_active[:, :, j0:j1, :].float().unsqueeze(2)  # [B, H_kv, 1, bn, D]
            v_blk = v_active[:, :, j0:j1, :].float().unsqueeze(2)
            k_pos_blk = (
                pos_kv_dev[j0:j1]
                if pos_kv_dev is not None
                else torch.arange(j0, j1, device=dev, dtype=torch.long)
            )
            if pos_q_dev is not None:
                m_start = int(torch.searchsorted(pos_q_dev, k_pos_blk[0], right=False).item())
            else:
                m_start = j0
            if m_start >= m_q:
                continue

            dk_acc = torch.zeros((bsz, h_kv, group_size, bn, head_dim), dtype=torch.float32, device=k_active.device)
            dv_acc = torch.zeros((bsz, h_kv, group_size, bn, head_dim), dtype=torch.float32, device=v_active.device)

            for i0 in range(m_start, m_q, block_m):
                i1 = min(i0 + block_m, m_q)
                bm = i1 - i0
                q_blk = q_active[:, :, i0:i1, :].float().view(bsz, h_kv, group_size, bm, head_dim)
                do_blk = do_active[:, :, i0:i1, :].float().view(bsz, h_kv, group_size, bm, head_dim)
                lse_blk = lse_f32[:, :, i0:i1].view(bsz, h_kv, group_size, bm, 1)
                d_blk = delta[:, :, i0:i1].view(bsz, h_kv, group_size, bm, 1)

                q_pos_blk = (
                    pos_q_dev[i0:i1]
                    if pos_q_dev is not None
                    else torch.arange(i0, i1, device=dev, dtype=torch.long)
                )
                causal = (k_pos_blk.unsqueeze(0) <= q_pos_blk.unsqueeze(1)).view(1, 1, 1, bm, bn)

                scores = torch.matmul(q_blk, k_blk.transpose(-2, -1)) * scale
                diff = torch.where(causal, scores - lse_blk, torch.full_like(scores, -1.0e9))
                p = torch.where(causal, torch.exp(diff), torch.zeros_like(scores))
                dp = torch.matmul(do_blk, v_blk.transpose(-2, -1))
                ds = p * (dp - d_blk) * scale

                dv_acc = dv_acc + torch.matmul(p.transpose(-2, -1), do_blk)
                dk_acc = dk_acc + torch.matmul(ds.transpose(-2, -1), q_blk)

            dk_out[:, :, j0:j1, :] = dk_acc.sum(dim=2)
            dv_out[:, :, j0:j1, :] = dv_acc.sum(dim=2)

    return dk_out.to(dtype=k_active.dtype), dv_out.to(dtype=v_active.dtype)


if _HAS_TRITON:

    @triton.jit
    def _cdwb_flash_bwd_dkv_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        dO_ptr,
        LSE_ptr,
        Delta_ptr,
        dK_ptr,
        dV_ptr,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_dob,
        stride_doh,
        stride_dom,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_lm,
        stride_dkb,
        stride_dkh,
        stride_dkn,
        stride_dkd,
        stride_dvb,
        stride_dvh,
        stride_dvn,
        stride_dvd,
        M_u,
        H_kv,
        GROUP_SIZE: tl.constexpr,
        sm_scale,
        sm_scale_log2,
        INPUT_PRECISION: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Triton kernel for square packed active-block dK/dV backward with GQA head reduction."""
        LOG2E: tl.constexpr = 1.4426950408889634
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)

        b = (pid_bh // H_kv).to(tl.int64)
        h_kv = (pid_bh % H_kv).to(tl.int64)

        n_start = pid_n * BLOCK_N
        offs_n = n_start + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_n = offs_n < M_u
        mask_d = offs_d < HEAD_DIM
        offs_n_i64 = offs_n.to(tl.int64)
        offs_d_i64 = offs_d.to(tl.int64)

        k_ptrs = (
            K_ptr + b * stride_kb + h_kv * stride_kh + offs_n_i64[:, None] * stride_kn + offs_d_i64[None, :] * stride_kd
        )
        v_ptrs = (
            V_ptr + b * stride_vb + h_kv * stride_vh + offs_n_i64[:, None] * stride_vn + offs_d_i64[None, :] * stride_vd
        )
        k_tile = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        v_tile = tl.load(v_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)

        dk_acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv_acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

        diag_end = tl.minimum(M_u, n_start + BLOCK_N)
        for g in range(0, GROUP_SIZE):
            h_q = h_kv * GROUP_SIZE + g
            m0 = n_start
            # Diagonal / boundary tiles where offs_n <= offs_m must be checked.
            while m0 < diag_end:
                offs_m = m0 + tl.arange(0, BLOCK_M)
                mask_m = offs_m < M_u
                offs_m_i64 = offs_m.to(tl.int64)

                q_ptrs = (
                    Q_ptr + b * stride_qb + h_q * stride_qh + offs_m_i64[:, None] * stride_qm + offs_d_i64[None, :] * stride_qd
                )
                do_ptrs = (
                    dO_ptr
                    + b * stride_dob
                    + h_q * stride_doh
                    + offs_m_i64[:, None] * stride_dom
                    + offs_d_i64[None, :] * stride_dod
                )
                q_tile = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)
                do_tile = tl.load(do_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

                lse_log2 = tl.load(
                    LSE_ptr + b * stride_lb + h_q * stride_lh + offs_m_i64 * stride_lm, mask=mask_m, other=0.0
                ) * LOG2E
                delta_tile = tl.load(
                    Delta_ptr + b * stride_lb + h_q * stride_lh + offs_m_i64 * stride_lm, mask=mask_m, other=0.0
                )

                qk_log2 = tl.dot(q_tile, tl.trans(k_tile), input_precision=INPUT_PRECISION) * sm_scale_log2
                causal = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
                diff = tl.where(causal, qk_log2 - lse_log2[:, None], -1.0e9)
                p = tl.where(causal, tl.math.exp2(diff), 0.0)

                dp = tl.dot(do_tile, tl.trans(v_tile), input_precision=INPUT_PRECISION)
                ds = p * (dp - delta_tile[:, None]) * sm_scale

                dv_acc += tl.dot(tl.trans(p.to(do_tile.dtype)), do_tile, input_precision=INPUT_PRECISION)
                dk_acc += tl.dot(tl.trans(ds.to(q_tile.dtype)), q_tile, input_precision=INPUT_PRECISION)
                m0 += BLOCK_M

            # Strictly causal interior tiles: offs_m >= m0 >= n_start + BLOCK_N > offs_n.
            while m0 < M_u:
                offs_m = m0 + tl.arange(0, BLOCK_M)
                mask_m = offs_m < M_u
                offs_m_i64 = offs_m.to(tl.int64)

                q_ptrs = (
                    Q_ptr + b * stride_qb + h_q * stride_qh + offs_m_i64[:, None] * stride_qm + offs_d_i64[None, :] * stride_qd
                )
                do_ptrs = (
                    dO_ptr
                    + b * stride_dob
                    + h_q * stride_doh
                    + offs_m_i64[:, None] * stride_dom
                    + offs_d_i64[None, :] * stride_dod
                )
                q_tile = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)
                do_tile = tl.load(do_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

                lse_log2 = tl.load(
                    LSE_ptr + b * stride_lb + h_q * stride_lh + offs_m_i64 * stride_lm, mask=mask_m, other=0.0
                ) * LOG2E
                delta_tile = tl.load(
                    Delta_ptr + b * stride_lb + h_q * stride_lh + offs_m_i64 * stride_lm, mask=mask_m, other=0.0
                )

                qk_log2 = tl.dot(q_tile, tl.trans(k_tile), input_precision=INPUT_PRECISION) * sm_scale_log2
                valid = mask_m[:, None] & mask_n[None, :]
                p = tl.where(valid, tl.math.exp2(qk_log2 - lse_log2[:, None]), 0.0)

                dp = tl.dot(do_tile, tl.trans(v_tile), input_precision=INPUT_PRECISION)
                ds = p * (dp - delta_tile[:, None]) * sm_scale

                dv_acc += tl.dot(tl.trans(p.to(do_tile.dtype)), do_tile, input_precision=INPUT_PRECISION)
                dk_acc += tl.dot(tl.trans(ds.to(q_tile.dtype)), q_tile, input_precision=INPUT_PRECISION)
                m0 += BLOCK_M

        dk_ptrs = (
            dK_ptr + b * stride_dkb + h_kv * stride_dkh + offs_n_i64[:, None] * stride_dkn + offs_d_i64[None, :] * stride_dkd
        )
        dv_ptrs = (
            dV_ptr + b * stride_dvb + h_kv * stride_dvh + offs_n_i64[:, None] * stride_dvn + offs_d_i64[None, :] * stride_dvd
        )
        tl.store(dk_ptrs, dk_acc.to(dK_ptr.dtype.element_ty), mask=mask_n[:, None] & mask_d[None, :])
        tl.store(dv_ptrs, dv_acc.to(dV_ptr.dtype.element_ty), mask=mask_n[:, None] & mask_d[None, :])

    @triton.jit
    def _cdwb_flash_bwd_dkv_rect_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        dO_ptr,
        LSE_ptr,
        Delta_ptr,
        PosQ_ptr,
        PosKV_ptr,
        MStart_ptr,
        dK_ptr,
        dV_ptr,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_dob,
        stride_doh,
        stride_dom,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_lm,
        stride_dkb,
        stride_dkh,
        stride_dkn,
        stride_dkd,
        stride_dvb,
        stride_dvh,
        stride_dvn,
        stride_dvd,
        M_q,
        M_kv,
        H_kv,
        GROUP_SIZE: tl.constexpr,
        sm_scale,
        sm_scale_log2,
        INPUT_PRECISION: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Rectangular nested-cone dK/dV backward kernel (`M_q <= M_kv`, zero zero-padding)."""
        LOG2E: tl.constexpr = 1.4426950408889634
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)

        b = (pid_bh // H_kv).to(tl.int64)
        h_kv = (pid_bh % H_kv).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_n = offs_n < M_kv
        mask_d = offs_d < HEAD_DIM
        offs_n_i64 = offs_n.to(tl.int64)
        offs_d_i64 = offs_d.to(tl.int64)

        dk_acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv_acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

        m_start = tl.load(MStart_ptr + pid_n)
        if m_start < M_q:
            k_pos = tl.load(PosKV_ptr + offs_n_i64, mask=mask_n, other=2147483647)
            max_k_pos = tl.max(tl.where(mask_n, k_pos, -1), axis=0)

            k_ptrs = (
                K_ptr + b * stride_kb + h_kv * stride_kh + offs_n_i64[:, None] * stride_kn + offs_d_i64[None, :] * stride_kd
            )
            v_ptrs = (
                V_ptr + b * stride_vb + h_kv * stride_vh + offs_n_i64[:, None] * stride_vn + offs_d_i64[None, :] * stride_vd
            )
            k_tile = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)
            v_tile = tl.load(v_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)

            for g in range(0, GROUP_SIZE):
                h_q = h_kv * GROUP_SIZE + g
                m0 = m_start
                while m0 < M_q:
                    offs_m = m0 + tl.arange(0, BLOCK_M)
                    mask_m = offs_m < M_q
                    offs_m_i64 = offs_m.to(tl.int64)

                    q_pos = tl.load(PosQ_ptr + offs_m_i64, mask=mask_m, other=-1)
                    min_q_pos = tl.min(tl.where(mask_m, q_pos, 2147483647), axis=0)

                    q_ptrs = (
                        Q_ptr + b * stride_qb + h_q * stride_qh + offs_m_i64[:, None] * stride_qm + offs_d_i64[None, :] * stride_qd
                    )
                    do_ptrs = (
                        dO_ptr
                        + b * stride_dob
                        + h_q * stride_doh
                        + offs_m_i64[:, None] * stride_dom
                        + offs_d_i64[None, :] * stride_dod
                    )
                    q_tile = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)
                    do_tile = tl.load(do_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

                    lse_log2 = tl.load(
                        LSE_ptr + b * stride_lb + h_q * stride_lh + offs_m_i64 * stride_lm, mask=mask_m, other=0.0
                    ) * LOG2E
                    delta_tile = tl.load(
                        Delta_ptr + b * stride_lb + h_q * stride_lh + offs_m_i64 * stride_lm, mask=mask_m, other=0.0
                    )

                    qk_log2 = tl.dot(q_tile, tl.trans(k_tile), input_precision=INPUT_PRECISION) * sm_scale_log2
                    if min_q_pos >= max_k_pos:
                        valid = mask_m[:, None] & mask_n[None, :]
                        p = tl.where(valid, tl.math.exp2(qk_log2 - lse_log2[:, None]), 0.0)
                    else:
                        causal = (k_pos[None, :] <= q_pos[:, None]) & mask_m[:, None] & mask_n[None, :]
                        diff = tl.where(causal, qk_log2 - lse_log2[:, None], -1.0e9)
                        p = tl.where(causal, tl.math.exp2(diff), 0.0)

                    dp = tl.dot(do_tile, tl.trans(v_tile), input_precision=INPUT_PRECISION)
                    ds = p * (dp - delta_tile[:, None]) * sm_scale

                    dv_acc += tl.dot(tl.trans(p.to(do_tile.dtype)), do_tile, input_precision=INPUT_PRECISION)
                    dk_acc += tl.dot(tl.trans(ds.to(q_tile.dtype)), q_tile, input_precision=INPUT_PRECISION)
                    m0 += BLOCK_M

        dk_ptrs = (
            dK_ptr + b * stride_dkb + h_kv * stride_dkh + offs_n_i64[:, None] * stride_dkn + offs_d_i64[None, :] * stride_dkd
        )
        dv_ptrs = (
            dV_ptr + b * stride_dvb + h_kv * stride_dvh + offs_n_i64[:, None] * stride_dvn + offs_d_i64[None, :] * stride_dvd
        )
        tl.store(dk_ptrs, dk_acc.to(dK_ptr.dtype.element_ty), mask=mask_n[:, None] & mask_d[None, :])
        tl.store(dv_ptrs, dv_acc.to(dV_ptr.dtype.element_ty), mask=mask_n[:, None] & mask_d[None, :])


def cdwb_flash_bwd_dkv(
    q_active: torch.Tensor,
    k_active: torch.Tensor,
    v_active: torch.Tensor,
    o_active: torch.Tensor,
    do_active: torch.Tensor,
    lse_active: torch.Tensor,
    sm_scale: Optional[float] = None,
    backend: str = "auto",
    pos_q: Optional[torch.Tensor] = None,
    pos_kv: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute packed `(dK_active, dV_active)` for active tokens.

    Supports both square (`pos_q is None`, `M_q == M_kv`) and rectangular nested-cone
    (`pos_q` and `pos_kv` provided, sorted increasing, `M_q <= M_kv`) active blocks.
    """
    if backend not in ("auto", "triton", "ref"):
        raise ValueError(f"Unknown backend {backend!r}")

    bsz, h_q, h_kv, m_q, m_kv, head_dim = _validate_dkv_inputs(
        q_active, k_active, v_active, o_active, do_active, lse_active, pos_q=pos_q, pos_kv=pos_kv
    )

    use_triton = backend == "triton" or (backend == "auto" and _HAS_TRITON and q_active.is_cuda)
    if backend == "triton" and not (_HAS_TRITON and q_active.is_cuda):
        raise RuntimeError("backend='triton' requires CUDA and an installed `triton` package.")

    if not use_triton or m_kv == 0 or m_q == 0:
        return flash_bwd_dkv_ref(
            q_active=q_active,
            k_active=k_active,
            v_active=v_active,
            o_active=o_active,
            do_active=do_active,
            lse_active=lse_active,
            sm_scale=sm_scale,
            pos_q=pos_q,
            pos_kv=pos_kv,
        )

    scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)

    q_c = q_active.contiguous()
    k_c = k_active.to(dtype=q_c.dtype).contiguous()
    v_c = v_active.to(dtype=q_c.dtype).contiguous()
    do_c = do_active.to(dtype=q_c.dtype).contiguous()
    lse_c = lse_active.to(dtype=torch.float32).contiguous()
    delta_c = (do_c.float() * o_active.float()).sum(dim=-1).contiguous()
    dk_out = torch.empty_like(k_c)
    dv_out = torch.empty_like(v_c)

    block_m, block_n, num_warps, num_stages, input_precision = _select_triton_launch_config(
        q_c.device, q_c.dtype, head_dim, kernel="dkv"
    )
    block_d = max(16, triton.next_power_of_2(head_dim))
    grid = (triton.cdiv(m_kv, block_n), bsz * h_kv)

    if pos_q is None:
        _cdwb_flash_bwd_dkv_kernel[grid](
            q_c,
            k_c,
            v_c,
            do_c,
            lse_c,
            delta_c,
            dk_out,
            dv_out,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            q_c.stride(3),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            k_c.stride(3),
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            v_c.stride(3),
            do_c.stride(0),
            do_c.stride(1),
            do_c.stride(2),
            do_c.stride(3),
            lse_c.stride(0),
            lse_c.stride(1),
            lse_c.stride(2),
            dk_out.stride(0),
            dk_out.stride(1),
            dk_out.stride(2),
            dk_out.stride(3),
            dv_out.stride(0),
            dv_out.stride(1),
            dv_out.stride(2),
            dv_out.stride(3),
            m_kv,
            h_kv,
            GROUP_SIZE=h_q // h_kv,
            sm_scale=scale,
            sm_scale_log2=scale * _LOG2E,
            INPUT_PRECISION=input_precision,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            HEAD_DIM=head_dim,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        assert pos_kv is not None
        pos_q_long = pos_q.to(device=q_active.device, dtype=torch.long).contiguous()
        pos_kv_long = pos_kv.to(device=q_active.device, dtype=torch.long).contiguous()
        block_starts = pos_kv_long[::block_n].contiguous()
        m_start_per_block = torch.searchsorted(pos_q_long, block_starts, right=False).to(dtype=torch.int32).contiguous()
        pos_q_i32 = pos_q_long.to(dtype=torch.int32).contiguous()
        pos_kv_i32 = pos_kv_long.to(dtype=torch.int32).contiguous()
        _cdwb_flash_bwd_dkv_rect_kernel[grid](
            q_c,
            k_c,
            v_c,
            do_c,
            lse_c,
            delta_c,
            pos_q_i32,
            pos_kv_i32,
            m_start_per_block,
            dk_out,
            dv_out,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            q_c.stride(3),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            k_c.stride(3),
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            v_c.stride(3),
            do_c.stride(0),
            do_c.stride(1),
            do_c.stride(2),
            do_c.stride(3),
            lse_c.stride(0),
            lse_c.stride(1),
            lse_c.stride(2),
            dk_out.stride(0),
            dk_out.stride(1),
            dk_out.stride(2),
            dk_out.stride(3),
            dv_out.stride(0),
            dv_out.stride(1),
            dv_out.stride(2),
            dv_out.stride(3),
            m_q,
            m_kv,
            h_kv,
            GROUP_SIZE=h_q // h_kv,
            sm_scale=scale,
            sm_scale_log2=scale * _LOG2E,
            INPUT_PRECISION=input_precision,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            HEAD_DIM=head_dim,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return dk_out.to(dtype=k_active.dtype), dv_out.to(dtype=v_active.dtype)


def flash_fwd_active_ref(
    q_active: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    pos_q: torch.Tensor,
    sm_scale: Optional[float] = None,
    block_m: int = 64,
    block_n: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tiled float32 PyTorch reference computing exact causal `(o_active, lse_active)`
    for active queries `q_active [B, H_q, M_q, D]` at positions `pos_q` against `k_all, v_all`.
    """
    bsz, h_q, m_q, head_dim = q_active.shape
    _, h_kv, seq_len, _ = k_all.shape
    if m_q == 0:
        return (
            torch.empty_like(q_active),
            torch.empty((bsz, h_q, 0), dtype=torch.float32, device=q_active.device),
        )
    scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)
    pos = pos_q.to(device=q_active.device, dtype=torch.long)
    group_size = h_q // h_kv
    o_out = torch.empty((bsz, h_q, m_q, head_dim), dtype=torch.float32, device=q_active.device)
    lse_out = torch.empty((bsz, h_q, m_q), dtype=torch.float32, device=q_active.device)

    with torch.autocast(device_type=q_active.device.type, enabled=False):
        for i0 in range(0, m_q, block_m):
            i1 = min(i0 + block_m, m_q)
            bm = i1 - i0
            q_pos_blk = pos[i0:i1]
            n_limit = min(seq_len, int(q_pos_blk.max().item()) + 1)
            q_blk = q_active[:, :, i0:i1, :].float().view(bsz, h_kv, group_size, bm, head_dim)
            m_acc = torch.full(
                (bsz, h_kv, group_size, bm), float("-inf"), dtype=torch.float32, device=q_active.device
            )
            l_acc = torch.zeros(
                (bsz, h_kv, group_size, bm), dtype=torch.float32, device=q_active.device
            )
            o_acc = torch.zeros_like(q_blk)

            for j0 in range(0, n_limit, block_n):
                j1 = min(j0 + block_n, n_limit)
                k_blk = k_all[:, :, j0:j1, :].float().unsqueeze(2)
                v_blk = v_all[:, :, j0:j1, :].float().unsqueeze(2)
                scores = torch.matmul(q_blk, k_blk.transpose(-2, -1)) * scale
                k_idx = torch.arange(j0, j1, device=q_active.device, dtype=torch.long)
                causal = (k_idx.unsqueeze(0) <= q_pos_blk.unsqueeze(1)).view(1, 1, 1, bm, j1 - j0)
                scores = scores.masked_fill(~causal, float("-inf"))
                blk_max = scores.max(dim=-1).values
                new_m = torch.maximum(m_acc, blk_max)
                safe_new_m = torch.where(torch.isfinite(new_m), new_m, torch.zeros_like(new_m))
                alpha = torch.where(
                    torch.isfinite(m_acc), torch.exp(m_acc - safe_new_m), torch.zeros_like(m_acc)
                )
                p = torch.where(causal, torch.exp(scores - safe_new_m.unsqueeze(-1)), torch.zeros_like(scores))
                o_acc = o_acc * alpha.unsqueeze(-1) + torch.matmul(p, v_blk)
                l_acc = l_acc * alpha + p.sum(dim=-1)
                m_acc = new_m

            o_out[:, :, i0:i1, :] = (o_acc / l_acc.clamp(min=1e-38).unsqueeze(-1)).view(bsz, h_q, bm, head_dim)
            lse_out[:, :, i0:i1] = (m_acc + torch.log(l_acc.clamp(min=1e-38))).view(bsz, h_q, bm)

    return o_out.to(dtype=q_active.dtype), lse_out


if _HAS_TRITON:

    @triton.jit
    def _cdwb_flash_fwd_active_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        PosQ_ptr,
        O_ptr,
        LSE_ptr,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_ob,
        stride_oh,
        stride_om,
        stride_od,
        stride_lb,
        stride_lh,
        stride_lm,
        M_q,
        T,
        H_q,
        GROUP_SIZE,
        sm_scale_log2,
        INPUT_PRECISION: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Fused online-softmax causal forward for active queries `Q[M_q]` against `K[T], V[T]`."""
        LN2: tl.constexpr = 0.6931471805599453
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)

        b = (pid_bh // H_q).to(tl.int64)
        h_q = (pid_bh % H_q).to(tl.int64)
        h_kv = h_q // GROUP_SIZE

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < M_q
        mask_d = offs_d < HEAD_DIM
        offs_m_i64 = offs_m.to(tl.int64)
        offs_d_i64 = offs_d.to(tl.int64)

        q_pos = tl.load(PosQ_ptr + offs_m_i64, mask=mask_m, other=-1)
        max_q = tl.max(q_pos, axis=0)
        min_q = tl.min(tl.where(mask_m, q_pos, T), axis=0)
        n_end = tl.minimum(T, max_q + 1)
        full_end = tl.minimum(T, min_q + 1)

        q_ptrs = (
            Q_ptr + b * stride_qb + h_q * stride_qh + offs_m_i64[:, None] * stride_qm + offs_d_i64[None, :] * stride_qd
        )
        q_tile = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        o_acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

        n0 = 0
        while n0 + BLOCK_N <= full_end:
            offs_n_i64 = (n0 + tl.arange(0, BLOCK_N)).to(tl.int64)
            k_ptrs = (
                K_ptr + b * stride_kb + h_kv * stride_kh + offs_n_i64[:, None] * stride_kn + offs_d_i64[None, :] * stride_kd
            )
            v_ptrs = (
                V_ptr + b * stride_vb + h_kv * stride_vh + offs_n_i64[:, None] * stride_vn + offs_d_i64[None, :] * stride_vd
            )
            k_tile = tl.load(k_ptrs, mask=mask_d[None, :], other=0.0)
            v_tile = tl.load(v_ptrs, mask=mask_d[None, :], other=0.0)

            qk = tl.dot(q_tile, tl.trans(k_tile), input_precision=INPUT_PRECISION) * sm_scale_log2
            tile_max = tl.max(qk, axis=1)
            new_m = tl.maximum(m_i, tile_max)
            has_old = m_i != -float("inf")
            has_new = new_m != -float("inf")
            safe_new_m = tl.where(has_new, new_m, 0.0)
            alpha = tl.where(has_old, tl.math.exp2(m_i - safe_new_m), 0.0)
            p = tl.math.exp2(qk - safe_new_m[:, None])

            o_acc = o_acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile, input_precision=INPUT_PRECISION)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = new_m
            n0 += BLOCK_N

        while n0 < n_end:
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T
            offs_n_i64 = offs_n.to(tl.int64)
            k_ptrs = (
                K_ptr + b * stride_kb + h_kv * stride_kh + offs_n_i64[:, None] * stride_kn + offs_d_i64[None, :] * stride_kd
            )
            v_ptrs = (
                V_ptr + b * stride_vb + h_kv * stride_vh + offs_n_i64[:, None] * stride_vn + offs_d_i64[None, :] * stride_vd
            )
            k_tile = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)
            v_tile = tl.load(v_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)

            qk = tl.dot(q_tile, tl.trans(k_tile), input_precision=INPUT_PRECISION) * sm_scale_log2
            causal = (offs_n[None, :] <= q_pos[:, None]) & mask_m[:, None] & mask_n[None, :]
            qk_masked = tl.where(causal, qk, -float("inf"))

            tile_max = tl.max(qk_masked, axis=1)
            new_m = tl.maximum(m_i, tile_max)
            has_old = m_i != -float("inf")
            has_new = new_m != -float("inf")
            safe_new_m = tl.where(has_new, new_m, 0.0)
            alpha = tl.where(has_old, tl.math.exp2(m_i - safe_new_m), 0.0)
            p = tl.where(causal, tl.math.exp2(qk_masked - safe_new_m[:, None]), 0.0)

            o_acc = o_acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile, input_precision=INPUT_PRECISION)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = new_m
            n0 += BLOCK_N

        o_final = o_acc / tl.maximum(l_i[:, None], 1.0e-38)
        lse_nat = m_i * LN2 + tl.log(tl.maximum(l_i, 1.0e-38))

        o_ptrs = (
            O_ptr + b * stride_ob + h_q * stride_oh + offs_m_i64[:, None] * stride_om + offs_d_i64[None, :] * stride_od
        )
        tl.store(o_ptrs, o_final.to(O_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_d[None, :])
        tl.store(LSE_ptr + b * stride_lb + h_q * stride_lh + offs_m_i64 * stride_lm, lse_nat, mask=mask_m)


def cdwb_flash_fwd_active(
    q_active: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    pos_q: torch.Tensor,
    sm_scale: Optional[float] = None,
    backend: str = "auto",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute causal `(o_active, lse_active)` strictly on active queries `pos_q` against `k_all, v_all`."""
    if backend not in ("auto", "triton", "ref"):
        raise ValueError(f"Unknown backend {backend!r}")
    bsz, h_q, m_q, head_dim = q_active.shape
    _, h_kv, seq_len, _ = k_all.shape
    use_triton = backend == "triton" or (backend == "auto" and _HAS_TRITON and q_active.is_cuda)
    if backend == "triton" and not (_HAS_TRITON and q_active.is_cuda):
        raise RuntimeError("backend='triton' requires CUDA and an installed `triton` package.")

    if not use_triton or m_q == 0 or q_active.dtype == torch.float64:
        return flash_fwd_active_ref(q_active, k_all, v_all, pos_q, sm_scale=sm_scale)

    scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)
    q_c = q_active.contiguous()
    k_c = k_all.to(dtype=q_c.dtype).contiguous()
    v_c = v_all.to(dtype=q_c.dtype).contiguous()
    pos_c = pos_q.to(device=q_active.device, dtype=torch.int32).contiguous()
    o_out = torch.empty_like(q_c)
    lse_out = torch.empty((bsz, h_q, m_q), dtype=torch.float32, device=q_active.device)

    block_m, block_n, num_warps, num_stages, input_precision = _select_triton_launch_config(
        q_c.device, q_c.dtype, head_dim, kernel="fwd_active"
    )
    block_d = max(16, triton.next_power_of_2(head_dim))
    grid = (triton.cdiv(m_q, block_m), bsz * h_q)

    _cdwb_flash_fwd_active_kernel[grid](
        q_c,
        k_c,
        v_c,
        pos_c,
        o_out,
        lse_out,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        q_c.stride(3),
        k_c.stride(0),
        k_c.stride(1),
        k_c.stride(2),
        k_c.stride(3),
        v_c.stride(0),
        v_c.stride(1),
        v_c.stride(2),
        v_c.stride(3),
        o_out.stride(0),
        o_out.stride(1),
        o_out.stride(2),
        o_out.stride(3),
        lse_out.stride(0),
        lse_out.stride(1),
        lse_out.stride(2),
        m_q,
        seq_len,
        h_q,
        h_q // h_kv,
        scale * _LOG2E,
        INPUT_PRECISION=input_precision,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        HEAD_DIM=head_dim,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return o_out, lse_out


_FUSED_LSE_IMPL_CACHE: dict[tuple[str, torch.dtype, int, int, int], str] = {}


def _dense_causal_sdpa_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """Dense causal SDPA forward using native GQA when supported."""
    h_q = q.shape[1]
    h_kv = k.shape[1]
    if h_q != h_kv:
        try:
            return F.scaled_dot_product_attention(
                q, k, v, is_causal=True, scale=sm_scale, enable_gqa=True
            )
        except TypeError:
            group_size = h_q // h_kv
            k = k.repeat_interleave(group_size, dim=1)
            v = v.repeat_interleave(group_size, dim=1)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=sm_scale)


def _normalize_fused_lse(lse: torch.Tensor, bsz: int, h_q: int, seq_len: int) -> Optional[torch.Tensor]:
    """Normalize ATen cuDNN / Flash SDPA `logsumexp` output to `[B, H_q, T]` float32."""
    if lse.ndim == 4 and lse.shape[-1] == 1:
        lse = lse.squeeze(-1)
    if lse.ndim != 3 or lse.shape[0] != bsz or lse.shape[1] != h_q or lse.shape[2] < seq_len:
        return None
    if lse.shape[2] != seq_len:
        lse = lse[:, :, :seq_len]
    return lse.float()


def _invoke_fused_sdpa_lse(
    impl: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    bsz, h_q, seq_len, _ = q.shape
    q_in = q if q.stride(-1) == 1 else q.contiguous()
    k_in = k if k.stride(-1) == 1 else k.contiguous()
    v_in = v if v.stride(-1) == 1 else v.contiguous()
    if impl == "cudnn":
        res = torch.ops.aten._scaled_dot_product_cudnn_attention(
            q_in, k_in, v_in, None, True, 0.0, True, False, scale=sm_scale
        )
        o, raw_lse = res[0], res[1]
    elif impl == "flash":
        res = torch.ops.aten._scaled_dot_product_flash_attention(
            q_in, k_in, v_in, 0.0, True, False, scale=sm_scale
        )
        o, raw_lse = res[0], res[1]
    else:
        return None
    lse = _normalize_fused_lse(raw_lse, bsz, h_q, seq_len)
    if lse is None or o.shape != q.shape:
        return None
    return o, lse


def _select_fused_sdpa_lse_impl(
    device: torch.device,
    dtype: torch.dtype,
    h_q: int,
    h_kv: int,
    head_dim: int,
) -> str:
    """One-time self-verifying probe selecting a fused CUDA SDPA forward that returns exact natural-log LSE."""
    key = (str(device), dtype, h_q, h_kv, head_dim)
    cached = _FUSED_LSE_IMPL_CACHE.get(key)
    if cached is not None:
        return cached

    candidates: list[str] = []
    if hasattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention"):
        candidates.append("cudnn")
    if h_q == h_kv and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention"):
        candidates.append("flash")

    chosen = "none"
    if candidates:
        t_probe = 32
        scale = 1.0 / math.sqrt(head_dim)
        gen = torch.Generator(device=device)
        gen.manual_seed(0)
        with torch.no_grad():
            q_p = torch.randn((1, t_probe, h_q, head_dim), device=device, dtype=dtype, generator=gen).transpose(1, 2)
            k_p = torch.randn((1, t_probe, h_kv, head_dim), device=device, dtype=dtype, generator=gen).transpose(1, 2)
            v_p = torch.randn((1, t_probe, h_kv, head_dim), device=device, dtype=dtype, generator=gen).transpose(1, 2)
            pos_p = torch.arange(t_probe, device=device, dtype=torch.long)
            o_ref = _dense_causal_sdpa_forward(q_p, k_p, v_p, sm_scale=scale)
            lse_ref = compute_causal_lse(q_p, k_p, pos_p, sm_scale=scale, backend="ref", validate_pos=False)
            for cand in candidates:
                try:
                    out_pair = _invoke_fused_sdpa_lse(cand, q_p, k_p, v_p, sm_scale=scale)
                    if out_pair is None:
                        continue
                    o_c, lse_c = out_pair
                    if (
                        torch.isfinite(lse_c).all()
                        and torch.allclose(o_c.float(), o_ref.float(), atol=2e-2, rtol=2e-2)
                        and torch.allclose(lse_c, lse_ref, atol=1.5e-2, rtol=1.5e-2)
                    ):
                        chosen = cand
                        break
                except Exception:
                    continue

    _FUSED_LSE_IMPL_CACHE[key] = chosen
    return chosen


def _dense_causal_sdpa_forward_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
    backend: str = "auto",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run dense causal SDPA forward, returning `(o, lse_all)` from a single fused cuDNN/Flash
    kernel on CUDA when verified available, or `(o, None)` so the caller computes `lse_active`.
    """
    if (
        backend != "ref"
        and q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.shape[2] > 0
    ):
        impl = _select_fused_sdpa_lse_impl(
            q.device, q.dtype, int(q.shape[1]), int(k.shape[1]), int(q.shape[3])
        )
        if impl != "none":
            try:
                out_pair = _invoke_fused_sdpa_lse(impl, q, k, v, sm_scale=sm_scale)
                if out_pair is not None:
                    return out_pair
            except Exception:
                pass
    return _dense_causal_sdpa_forward(q, k, v, sm_scale=sm_scale), None


class CDWBSparseKVAttention(torch.autograd.Function):
    """Sparse-KV causal attention autograd function (first-order autograd only)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_u: torch.Tensor,
        sm_scale: Optional[float] = None,
        kv_storage: KVStorageMode = "exact",
        backend: str = "auto",
        prefetcher: Optional[CDWBStreamPrefetcher] = None,
        pos_inactive: Optional[torch.Tensor] = None,
        validate_pos: bool = True,
    ) -> torch.Tensor:
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError("q, k, v must be 4D tensors [B, H, T, D]")
        if k.shape != v.shape:
            raise ValueError(f"k {tuple(k.shape)} and v {tuple(v.shape)} shapes must match")
        bsz, h_q, seq_len, head_dim = q.shape
        if k.shape[0] != bsz or k.shape[2] != seq_len or k.shape[3] != head_dim:
            raise ValueError(
                f"CDWBSparseKVAttention requires square uncached attention (q_len == kv_len): "
                f"got q={tuple(q.shape)}, k={tuple(k.shape)}"
            )
        if h_q % k.shape[1] != 0:
            raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({k.shape[1]})")

        # Align compute dtype under autocast so SDPA, saved Q/K/V, and LSE see identical inputs.
        dev_type = q.device.type
        compute_dtype = torch.get_autocast_dtype(dev_type) if torch.is_autocast_enabled(dev_type) else q.dtype
        q_in = q.to(dtype=compute_dtype)
        k_in = k.to(dtype=compute_dtype)
        v_in = v.to(dtype=compute_dtype)
        needs_bwd = any(ctx.needs_input_grad[:3])

        scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)

        if validate_pos:
            pos = pos_u.to(device=q.device, dtype=torch.long)
            if pos.ndim != 1:
                raise ValueError(f"pos_u must be 1D, got shape {tuple(pos.shape)}")
            if pos.numel() > 0:
                if int(pos.min().item()) < 0 or int(pos.max().item()) >= seq_len:
                    raise ValueError(f"pos_u contains out-of-bounds indices for seq_len={seq_len}")
            if pos.numel() > 1 and bool((pos[1:] <= pos[:-1]).any().item()):
                raise ValueError("pos_u must be strictly increasing (sorted unique indices).")
        else:
            pos = pos_u if (pos_u.device == q.device and pos_u.dtype == torch.long) else pos_u.to(device=q.device, dtype=torch.long)

        with torch.no_grad():
            if not needs_bwd:
                return _dense_causal_sdpa_forward(q_in, k_in, v_in, sm_scale=scale)

            o, lse_all = _dense_causal_sdpa_forward_with_lse(
                q_in, k_in, v_in, sm_scale=scale, backend=backend
            )

            q_active = q_in.index_select(2, pos).contiguous()
            o_active = o.index_select(2, pos).contiguous()
            if lse_all is not None:
                lse_active = lse_all.index_select(2, pos).contiguous()
            else:
                lse_active = compute_causal_lse(
                    q_active, k_in, pos, sm_scale=scale, backend=backend, validate_pos=False
                )

            k_inact_scale: Optional[torch.Tensor] = None
            v_inact_scale: Optional[torch.Tensor] = None
            offload_lease = None

            if kv_storage == "exact":
                # Store full K/V contiguously without splitting/reassembling; identical total bytes
                # (|U| + (T - |U|) = T) while eliminating 2 forward copies and 4 backward scatters.
                k_active = torch.empty(0, dtype=compute_dtype, device=q.device)
                v_active = torch.empty(0, dtype=compute_dtype, device=q.device)
                pos_inact = torch.empty(0, dtype=torch.long, device=q.device)
                k_inact = k_in.contiguous()
                v_inact = v_in.contiguous()
            else:
                k_active = k_in.index_select(2, pos).contiguous()
                v_active = v_in.index_select(2, pos).contiguous()
                if pos_inactive is not None:
                    pos_inact = (
                        pos_inactive
                        if (pos_inactive.device == q.device and pos_inactive.dtype == torch.long)
                        else pos_inactive.to(device=q.device, dtype=torch.long)
                    )
                else:
                    active_mask = torch.zeros(seq_len, dtype=torch.bool, device=q.device)
                    active_mask[pos] = True
                    pos_inact = torch.nonzero(~active_mask, as_tuple=False).squeeze(-1)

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
                    if q.is_cuda and pos_inact.numel() > 0:
                        k_buf = torch.empty(k_inact.shape, dtype=k_inact.dtype, device="cpu", pin_memory=True)
                        v_buf = torch.empty(v_inact.shape, dtype=v_inact.dtype, device="cpu", pin_memory=True)
                        k_buf.copy_(k_inact, non_blocking=False)
                        v_buf.copy_(v_inact, non_blocking=False)
                        k_inact, v_inact = k_buf, v_buf
                    else:
                        k_inact = k_inact.to("cpu")
                        v_inact = v_inact.to("cpu")
                else:
                    raise ValueError(
                        f"Unknown kv_storage={kv_storage!r}; expected 'exact', 'resident_fp8', or 'stream_cpu'"
                    )

        ctx.save_for_backward(
            q_active,
            o_active,
            k_active,
            v_active,
            lse_active,
            pos,
            pos_inact,
            k_inact,
            v_inact,
            k_inact_scale if k_inact_scale is not None else torch.empty(0, device=q.device),
            v_inact_scale if v_inact_scale is not None else torch.empty(0, device=q.device),
        )
        ctx.seq_len = seq_len
        ctx.sm_scale = scale
        ctx.kv_storage = kv_storage
        ctx.backend = backend
        ctx.q_dtype = q.dtype
        ctx.k_dtype = k.dtype
        ctx.v_dtype = v.dtype
        ctx.compute_dtype = compute_dtype
        ctx.orig_device = q.device
        ctx.offload_lease = offload_lease
        return o

    @staticmethod
    def backward(ctx, do: torch.Tensor):  # type: ignore[override]
        (
            q_active,
            o_active,
            k_active,
            v_active,
            lse_active,
            pos,
            pos_inactive,
            k_inact,
            v_inact,
            k_inact_scale,
            v_inact_scale,
        ) = ctx.saved_tensors

        seq_len: int = ctx.seq_len
        scale: float = ctx.sm_scale
        kv_storage: KVStorageMode = ctx.kv_storage
        backend: str = ctx.backend
        compute_dtype: torch.dtype = ctx.compute_dtype
        device: torch.device = ctx.orig_device

        bsz, h_q, _, head_dim = q_active.shape

        do_active = do.index_select(2, pos).to(dtype=compute_dtype).contiguous()

        if kv_storage == "exact":
            k_all = k_inact
            v_all = v_inact
            h_kv = k_all.shape[1]
            k_act = k_all.index_select(2, pos).contiguous()
            v_act = v_all.index_select(2, pos).contiguous()
        else:
            h_kv = k_active.shape[1]
            k_act = k_active
            v_act = v_active
            k_all = torch.empty((bsz, h_kv, seq_len, head_dim), dtype=compute_dtype, device=device)
            v_all = torch.empty((bsz, h_kv, seq_len, head_dim), dtype=compute_dtype, device=device)
            k_all.index_copy_(2, pos, k_act)
            v_all.index_copy_(2, pos, v_act)

            if pos_inactive.numel() > 0:
                if kv_storage == "resident_fp8":
                    k_inact_restored = dequantize_kv_fp8(k_inact, k_inact_scale, dtype=compute_dtype)
                    v_inact_restored = dequantize_kv_fp8(v_inact, v_inact_scale, dtype=compute_dtype)
                elif ctx.offload_lease is not None:
                    k_inact_restored, v_inact_restored = ctx.offload_lease.fetch(
                        auto_prefetch_prev=True
                    )
                    k_inact_restored = k_inact_restored.to(dtype=compute_dtype)
                    v_inact_restored = v_inact_restored.to(dtype=compute_dtype)
                elif kv_storage == "stream_cpu":
                    k_inact_restored = k_inact.to(device=device, dtype=compute_dtype, non_blocking=device.type == "cuda")
                    v_inact_restored = v_inact.to(device=device, dtype=compute_dtype, non_blocking=device.type == "cuda")
                else:
                    k_inact_restored = k_inact
                    v_inact_restored = v_inact
                k_all.index_copy_(2, pos_inactive, k_inact_restored)
                v_all.index_copy_(2, pos_inactive, v_inact_restored)

        dq_active = cdwb_flash_bwd_dq(
            q_active=q_active,
            k_all=k_all,
            v_all=v_all,
            o_active=o_active,
            do_active=do_active,
            lse_active=lse_active,
            pos_u=pos,
            sm_scale=scale,
            backend=backend,
            validate_pos=False,
        )
        dk_active, dv_active = cdwb_flash_bwd_dkv(
            q_active=q_active,
            k_active=k_act,
            v_active=v_act,
            o_active=o_active,
            do_active=do_active,
            lse_active=lse_active,
            sm_scale=scale,
            backend=backend,
        )

        dq = torch.zeros((bsz, h_q, seq_len, head_dim), dtype=ctx.q_dtype, device=device)
        dk = torch.zeros((bsz, h_kv, seq_len, head_dim), dtype=ctx.k_dtype, device=device)
        dv = torch.zeros((bsz, h_kv, seq_len, head_dim), dtype=ctx.v_dtype, device=device)
        dq.index_copy_(2, pos, dq_active.to(dtype=ctx.q_dtype))
        dk.index_copy_(2, pos, dk_active.to(dtype=ctx.k_dtype))
        dv.index_copy_(2, pos, dv_active.to(dtype=ctx.v_dtype))

        return dq, dk, dv, None, None, None, None, None, None, None


def cdwb_sparse_kv_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pos_u: torch.Tensor,
    sm_scale: Optional[float] = None,
    kv_storage: KVStorageMode = "exact",
    backend: str = "auto",
    prefetcher: Optional[CDWBStreamPrefetcher] = None,
    pos_inactive: Optional[torch.Tensor] = None,
    validate_pos: bool = True,
) -> torch.Tensor:
    return CDWBSparseKVAttention.apply(
        q, k, v, pos_u, sm_scale, kv_storage, backend, prefetcher, pos_inactive, validate_pos
    )
