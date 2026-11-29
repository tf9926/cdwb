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


def quantize_kv_fp8(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[B, H_kv, N, D]` to 1-byte FP8 (`float8_e4m3fn`, or `int8` fallback) + scale."""
    if t.numel() == 0:
        q_dtype = getattr(torch, "float8_e4m3fn", torch.int8)
        return (
            torch.empty_like(t, dtype=q_dtype),
            torch.empty(t.shape[:-1] + (1,), dtype=torch.float32, device=t.device),
        )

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
) -> tuple[int, int, int, int, int]:
    if q_active.ndim != 4 or k_active.ndim != 4 or v_active.ndim != 4:
        raise ValueError("q_active, k_active, and v_active must be 4D tensors")
    bsz, h_q, m_u, head_dim = q_active.shape
    bsz_k, h_kv, m_kv, d_k = k_active.shape
    if k_active.shape != v_active.shape:
        raise ValueError(f"k_active {tuple(k_active.shape)} and v_active {tuple(v_active.shape)} must match")
    if bsz != bsz_k or m_kv != m_u or d_k != head_dim:
        raise ValueError(
            f"Incompatible active shapes: q={tuple(q_active.shape)}, k={tuple(k_active.shape)}"
        )
    if h_kv <= 0 or h_q <= 0 or h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be a positive multiple of H_kv ({h_kv})")
    if o_active.shape != q_active.shape or do_active.shape != q_active.shape:
        raise ValueError("o_active and do_active must match q_active shape")
    if lse_active.shape != (bsz, h_q, m_u):
        raise ValueError(f"lse_active must have shape {(bsz, h_q, m_u)}, got {tuple(lse_active.shape)}")
    dev = q_active.device
    if any(t.device != dev for t in (k_active, v_active, o_active, do_active, lse_active)):
        raise ValueError("All tensor arguments to cdwb_flash_bwd_dkv must be on the same device")
    if any(t.dtype != q_active.dtype for t in (k_active, v_active, o_active, do_active)):
        raise ValueError(
            "Mixed dtypes are not supported in cdwb_flash_bwd_dkv: "
            f"q={q_active.dtype}, k={k_active.dtype}, v={v_active.dtype}, "
            f"o={o_active.dtype}, do={do_active.dtype}. Align inputs to a single compute dtype first."
        )
    return bsz, h_q, h_kv, m_u, head_dim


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
        INPUT_PRECISION: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Triton kernel for sparse active-query dQ backward."""
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)

        b = pid_bh // H_q
        h_q = pid_bh % H_q
        h_kv = h_q // GROUP_SIZE

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < M_u
        mask_d = offs_d < HEAD_DIM

        q_pos = tl.load(PosU_ptr + offs_m, mask=mask_m, other=-1)
        max_q_pos = tl.max(q_pos, axis=0)

        q_ptrs = (
            Q_ptr + b * stride_qb + h_q * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        )
        do_ptrs = (
            dO_ptr + b * stride_dob + h_q * stride_doh + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod
        )
        q_tile = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)
        do_tile = tl.load(do_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

        lse_tile = tl.load(LSE_ptr + b * stride_lb + h_q * stride_lh + offs_m * stride_lm, mask=mask_m, other=0.0)
        delta_tile = tl.load(
            Delta_ptr + b * stride_lb + h_q * stride_lh + offs_m * stride_lm, mask=mask_m, other=0.0
        )

        dq_acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

        n_end = tl.minimum(T, max_q_pos + 1)
        for n0 in range(0, n_end, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T

            k_ptrs = (
                K_ptr + b * stride_kb + h_kv * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
            )
            v_ptrs = (
                V_ptr + b * stride_vb + h_kv * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
            )
            k_tile = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)
            v_tile = tl.load(v_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)

            qk = tl.dot(q_tile, tl.trans(k_tile), input_precision=INPUT_PRECISION) * sm_scale
            causal = (offs_n[None, :] <= q_pos[:, None]) & mask_m[:, None] & mask_n[None, :]
            diff = tl.where(causal, qk - lse_tile[:, None], -1.0e9)
            p = tl.where(causal, tl.exp(diff), 0.0)

            dp = tl.dot(do_tile, tl.trans(v_tile), input_precision=INPUT_PRECISION)
            ds = (p * (dp - delta_tile[:, None]) * sm_scale).to(k_tile.dtype)
            dq_acc += tl.dot(ds, k_tile, input_precision=INPUT_PRECISION)

        dq_ptrs = (
            dQ_ptr + b * stride_dqb + h_q * stride_dqh + offs_m[:, None] * stride_dqm + offs_d[None, :] * stride_dqd
        )
        tl.store(dq_ptrs, dq_acc.to(dQ_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_d[None, :])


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

    block_m = 64
    block_n = 64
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
        INPUT_PRECISION="ieee",
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        HEAD_DIM=head_dim,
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
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tiled float32 PyTorch reference for `cdwb_flash_bwd_dkv` on sorted active indices."""
    bsz, h_q, h_kv, m_u, head_dim = _validate_dkv_inputs(
        q_active, k_active, v_active, o_active, do_active, lse_active
    )
    if m_u == 0:
        return torch.empty_like(k_active), torch.empty_like(v_active)

    scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)
    group_size = h_q // h_kv

    delta = (do_active.float() * o_active.float()).sum(dim=-1)
    lse_f32 = lse_active.float()

    dk_out = torch.zeros((bsz, h_kv, m_u, head_dim), dtype=torch.float32, device=k_active.device)
    dv_out = torch.zeros((bsz, h_kv, m_u, head_dim), dtype=torch.float32, device=v_active.device)

    with torch.autocast(device_type=q_active.device.type, enabled=False):
        for j0 in range(0, m_u, block_n):
            j1 = min(j0 + block_n, m_u)
            bn = j1 - j0
            k_blk = k_active[:, :, j0:j1, :].float().unsqueeze(2)  # [B, H_kv, 1, bn, D]
            v_blk = v_active[:, :, j0:j1, :].float().unsqueeze(2)
            k_idx = torch.arange(j0, j1, device=q_active.device, dtype=torch.long)

            dk_acc = torch.zeros((bsz, h_kv, group_size, bn, head_dim), dtype=torch.float32, device=k_active.device)
            dv_acc = torch.zeros((bsz, h_kv, group_size, bn, head_dim), dtype=torch.float32, device=v_active.device)

            for i0 in range(j0, m_u, block_m):
                i1 = min(i0 + block_m, m_u)
                bm = i1 - i0
                q_blk = q_active[:, :, i0:i1, :].float().view(bsz, h_kv, group_size, bm, head_dim)
                do_blk = do_active[:, :, i0:i1, :].float().view(bsz, h_kv, group_size, bm, head_dim)
                lse_blk = lse_f32[:, :, i0:i1].view(bsz, h_kv, group_size, bm, 1)
                d_blk = delta[:, :, i0:i1].view(bsz, h_kv, group_size, bm, 1)

                q_idx = torch.arange(i0, i1, device=q_active.device, dtype=torch.long)
                causal = (k_idx.unsqueeze(0) <= q_idx.unsqueeze(1)).view(1, 1, 1, bm, bn)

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
        INPUT_PRECISION: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Triton kernel for packed active-block dK/dV backward with GQA head reduction."""
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)

        b = pid_bh // H_kv
        h_kv = pid_bh % H_kv

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_n = offs_n < M_u
        mask_d = offs_d < HEAD_DIM

        k_ptrs = (
            K_ptr + b * stride_kb + h_kv * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        )
        v_ptrs = (
            V_ptr + b * stride_vb + h_kv * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        )
        k_tile = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        v_tile = tl.load(v_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)

        dk_acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv_acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

        m_start = pid_n * BLOCK_N
        for g in range(0, GROUP_SIZE):
            h_q = h_kv * GROUP_SIZE + g
            for m0 in range(m_start, M_u, BLOCK_M):
                offs_m = m0 + tl.arange(0, BLOCK_M)
                mask_m = offs_m < M_u

                q_ptrs = (
                    Q_ptr + b * stride_qb + h_q * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
                )
                do_ptrs = (
                    dO_ptr
                    + b * stride_dob
                    + h_q * stride_doh
                    + offs_m[:, None] * stride_dom
                    + offs_d[None, :] * stride_dod
                )
                q_tile = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)
                do_tile = tl.load(do_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

                lse_tile = tl.load(
                    LSE_ptr + b * stride_lb + h_q * stride_lh + offs_m * stride_lm, mask=mask_m, other=0.0
                )
                delta_tile = tl.load(
                    Delta_ptr + b * stride_lb + h_q * stride_lh + offs_m * stride_lm, mask=mask_m, other=0.0
                )

                qk = tl.dot(q_tile, tl.trans(k_tile), input_precision=INPUT_PRECISION) * sm_scale
                causal = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
                diff = tl.where(causal, qk - lse_tile[:, None], -1.0e9)
                p = tl.where(causal, tl.exp(diff), 0.0)

                dp = tl.dot(do_tile, tl.trans(v_tile), input_precision=INPUT_PRECISION)
                ds = p * (dp - delta_tile[:, None]) * sm_scale

                dv_acc += tl.dot(tl.trans(p.to(do_tile.dtype)), do_tile, input_precision=INPUT_PRECISION)
                dk_acc += tl.dot(tl.trans(ds.to(q_tile.dtype)), q_tile, input_precision=INPUT_PRECISION)

        dk_ptrs = (
            dK_ptr + b * stride_dkb + h_kv * stride_dkh + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd
        )
        dv_ptrs = (
            dV_ptr + b * stride_dvb + h_kv * stride_dvh + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd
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
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute packed `(dK_active, dV_active)` for active tokens."""
    if backend not in ("auto", "triton", "ref"):
        raise ValueError(f"Unknown backend {backend!r}")

    bsz, h_q, h_kv, m_u, head_dim = _validate_dkv_inputs(
        q_active, k_active, v_active, o_active, do_active, lse_active
    )

    use_triton = backend == "triton" or (backend == "auto" and _HAS_TRITON and q_active.is_cuda)
    if backend == "triton" and not (_HAS_TRITON and q_active.is_cuda):
        raise RuntimeError("backend='triton' requires CUDA and an installed `triton` package.")

    if not use_triton or m_u == 0:
        return flash_bwd_dkv_ref(
            q_active=q_active,
            k_active=k_active,
            v_active=v_active,
            o_active=o_active,
            do_active=do_active,
            lse_active=lse_active,
            sm_scale=sm_scale,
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

    block_m = 64
    block_n = 64
    block_d = max(16, triton.next_power_of_2(head_dim))
    grid = (triton.cdiv(m_u, block_n), bsz * h_kv)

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
        m_u,
        h_kv,
        GROUP_SIZE=h_q // h_kv,
        sm_scale=scale,
        INPUT_PRECISION="ieee",
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        HEAD_DIM=head_dim,
    )
    return dk_out.to(dtype=k_active.dtype), dv_out.to(dtype=v_active.dtype)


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
