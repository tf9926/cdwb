"""Fused incoming attention-mass aggregation (`cdwb_harvest_anchors`) and tiled causal LSE.

Contract
--------
- Inputs:
    * `q_sub`: `[B, H_q, M_q, D]` query vectors at positions `query_pos`
    * `k_all`: `[B, H_kv, T, D]` all key vectors (`H_q % H_kv == 0`)
    * `query_pos`: `[M_q]` 1D integer tensor of query positions in `[0, T)`
    * `lse`: optional `[B, H_q, M_q]` natural log-sum-exp per query
    * `query_weights`: optional `[M_q]` scalar weights per query
- Output:
    * `key_mass`: `[B, T]` float32 incoming attention mass summed across `query_pos` and averaged
      across query heads, scaled by `layer_weight`.
- Precision:
    * Reference computes dot products and softmax in float32.
    * Triton kernel computes softmax and accumulation in float32, with explicit `input_precision="ieee"`
      when inputs are float32.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def _validate_harvest_inputs(
    q_sub: torch.Tensor,
    k_all: torch.Tensor,
    query_pos: torch.Tensor,
    lse: Optional[torch.Tensor] = None,
    query_weights: Optional[torch.Tensor] = None,
    validate_pos: bool = True,
) -> tuple[int, int, int, int, int, int]:
    if q_sub.ndim != 4 or k_all.ndim != 4:
        raise ValueError(
            f"Expected 4D tensors q_sub [B, H_q, M_q, D] and k_all [B, H_kv, T, D], "
            f"got {tuple(q_sub.shape)} and {tuple(k_all.shape)}"
        )
    bsz, h_q, m_q, head_dim = q_sub.shape
    bsz_k, h_kv, seq_len, d_k = k_all.shape
    if bsz != bsz_k:
        raise ValueError(f"Batch mismatch: q_sub={bsz}, k_all={bsz_k}")
    if d_k != head_dim:
        raise ValueError(f"Head dim mismatch: q_sub={head_dim}, k_all={d_k}")
    if h_kv <= 0 or h_q <= 0 or h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be a positive multiple of H_kv ({h_kv})")
    if q_sub.device != k_all.device:
        raise ValueError(f"Device mismatch: q_sub={q_sub.device}, k_all={k_all.device}")
    if q_sub.dtype != k_all.dtype:
        raise ValueError(
            f"Mixed dtypes are not supported in cdwb_harvest_anchors: "
            f"q_sub={q_sub.dtype}, k_all={k_all.dtype}. Cast inputs to a common dtype first."
        )
    if query_pos.ndim != 1 or query_pos.shape[0] != m_q:
        raise ValueError(f"query_pos must have shape [{m_q}], got {tuple(query_pos.shape)}")
    if validate_pos and m_q > 0 and seq_len > 0:
        q_min = int(query_pos.min().item())
        q_max = int(query_pos.max().item())
        if q_min < 0 or q_max >= seq_len:
            raise ValueError(f"query_pos out of bounds for seq_len={seq_len}: [{q_min}, {q_max}]")
    if lse is not None:
        if lse.shape != (bsz, h_q, m_q):
            raise ValueError(f"lse must have shape {(bsz, h_q, m_q)}, got {tuple(lse.shape)}")
        if lse.device != q_sub.device:
            raise ValueError(f"Device mismatch: lse={lse.device}, q_sub={q_sub.device}")
    if query_weights is not None:
        if query_weights.ndim != 1 or query_weights.shape[0] != m_q:
            raise ValueError(
                f"query_weights must have shape [{m_q}], got {tuple(query_weights.shape)}"
            )
    return bsz, h_q, h_kv, m_q, seq_len, head_dim


def compute_causal_lse(
    q_sub: torch.Tensor,
    k_all: torch.Tensor,
    query_pos: torch.Tensor,
    sm_scale: Optional[float] = None,
    block_m: int = 64,
    block_n: int = 128,
    backend: str = "auto",
    validate_pos: bool = True,
) -> torch.Tensor:
    """Compute causal log-sum-exp `lse[b, h, m]` for queries at `query_pos`.

    Dispatches to the fused Triton kernel on CUDA when available (`backend='auto'` or `'triton'`),
    otherwise uses the tiled float32 PyTorch reference (`O(B * H_q * block_m * block_n)` transient
    memory without materializing expanded `[B, H_q, T, D]` keys).
    """
    if backend not in ("auto", "triton", "ref"):
        raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'triton', or 'ref'")
    bsz, h_q, h_kv, m_q, seq_len, head_dim = _validate_harvest_inputs(
        q_sub, k_all, query_pos, validate_pos=validate_pos
    )
    if m_q == 0:
        return torch.empty((bsz, h_q, 0), dtype=torch.float32, device=q_sub.device)

    scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)

    needs_grad = bool(torch.is_grad_enabled() and (q_sub.requires_grad or k_all.requires_grad))
    unsupported_triton_dtype = q_sub.dtype == torch.float64
    if backend == "triton":
        if not (_HAS_TRITON and q_sub.is_cuda):
            raise RuntimeError("backend='triton' requires CUDA and an installed `triton` package.")
        if needs_grad:
            raise ValueError("backend='triton' does not support autograd; use backend='ref' or detach inputs.")
        if unsupported_triton_dtype:
            raise ValueError("backend='triton' does not support float64 inputs; use backend='ref'.")
        use_triton = True
    else:
        use_triton = (
            backend == "auto"
            and _HAS_TRITON
            and q_sub.is_cuda
            and not needs_grad
            and not unsupported_triton_dtype
        )

    if use_triton:
        q_c = q_sub.contiguous()
        k_c = k_all.contiguous()
        q_pos_i32 = query_pos.to(device=q_sub.device, dtype=torch.int32).contiguous()
        lse_out = torch.empty((bsz, h_q, m_q), dtype=torch.float32, device=q_sub.device)
        is_low_prec = q_c.dtype in (torch.float16, torch.bfloat16)
        is_hopper_plus = (
            int(torch.cuda.get_device_capability(q_c.device)[0]) >= 9
            if (q_c.device.type == "cuda" and torch.cuda.is_available())
            else True
        )
        tri_bm = 64
        tri_bn = 128 if (is_hopper_plus and is_low_prec and head_dim <= 128) else 64
        tri_bd = max(16, triton.next_power_of_2(head_dim))
        num_warps = 4
        num_stages = 3 if (is_hopper_plus and is_low_prec and head_dim <= 128) else 2
        grid = (triton.cdiv(m_q, tri_bm), bsz * h_q)
        _cdwb_causal_lse_kernel[grid](
            q_c,
            k_c,
            q_pos_i32,
            lse_out,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            q_c.stride(3),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            k_c.stride(3),
            lse_out.stride(0),
            lse_out.stride(1),
            lse_out.stride(2),
            m_q,
            seq_len,
            h_q,
            h_q // h_kv,
            scale,
            BLOCK_M=tri_bm,
            BLOCK_N=tri_bn,
            BLOCK_D=tri_bd,
            HEAD_DIM=head_dim,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return lse_out

    q_pos = query_pos.to(device=q_sub.device, dtype=torch.long)
    group_size = h_q // h_kv

    lse_out = torch.empty((bsz, h_q, m_q), dtype=torch.float32, device=q_sub.device)

    with torch.autocast(device_type=q_sub.device.type, enabled=False):
        for i0 in range(0, m_q, block_m):
            i1 = min(i0 + block_m, m_q)
            bm = i1 - i0
            q_pos_blk = q_pos[i0:i1]
            n_limit = min(seq_len, int(q_pos_blk.max().item()) + 1)

            # Reshape Q to [B, H_kv, group_size, bm, D] to multiply against native [B, H_kv, 1, D, bn]
            q_blk = q_sub[:, :, i0:i1, :].float().view(bsz, h_kv, group_size, bm, head_dim)
            m_acc = torch.full(
                (bsz, h_kv, group_size, bm), float("-inf"), dtype=torch.float32, device=q_sub.device
            )
            l_acc = torch.zeros(
                (bsz, h_kv, group_size, bm), dtype=torch.float32, device=q_sub.device
            )

            for j0 in range(0, n_limit, block_n):
                j1 = min(j0 + block_n, n_limit)
                k_blk_t = k_all[:, :, j0:j1, :].float().transpose(-2, -1).unsqueeze(2)
                scores = torch.matmul(q_blk, k_blk_t) * scale  # [B, H_kv, g, bm, bn]

                k_idx = torch.arange(j0, j1, device=q_sub.device, dtype=torch.long)
                causal = k_idx.unsqueeze(0) <= q_pos_blk.unsqueeze(1)  # [bm, bn]
                causal_bc = causal.view(1, 1, 1, bm, j1 - j0)
                scores = scores.masked_fill(~causal_bc, float("-inf"))

                blk_max = scores.max(dim=-1).values
                new_m = torch.maximum(m_acc, blk_max)
                safe_new_m = torch.where(torch.isfinite(new_m), new_m, torch.zeros_like(new_m))
                exp_old = torch.where(
                    torch.isfinite(m_acc),
                    torch.exp(m_acc - safe_new_m),
                    torch.zeros_like(m_acc),
                )
                exp_scores = torch.where(
                    causal_bc,
                    torch.exp(scores - safe_new_m.unsqueeze(-1)),
                    torch.zeros_like(scores),
                )
                l_acc = l_acc * exp_old + exp_scores.sum(dim=-1)
                m_acc = new_m

            lse_out[:, :, i0:i1] = (m_acc + torch.log(l_acc.clamp(min=1e-38))).view(bsz, h_q, bm)

    return lse_out


def harvest_anchors_ref(
    q_sub: torch.Tensor,
    k_all: torch.Tensor,
    query_pos: torch.Tensor,
    lse: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    layer_weight: float = 1.0,
    query_weights: Optional[torch.Tensor] = None,
    block_m: int = 64,
    block_n: int = 128,
    validate_pos: bool = True,
    max_q_pos: Optional[int] = None,
) -> torch.Tensor:
    """Tiled float32 PyTorch reference for `cdwb_harvest_anchors`."""
    bsz, h_q, h_kv, m_q, seq_len, head_dim = _validate_harvest_inputs(
        q_sub, k_all, query_pos, lse=lse, query_weights=query_weights, validate_pos=validate_pos
    )

    out = torch.zeros((bsz, seq_len), dtype=torch.float32, device=q_sub.device)
    if m_q == 0 or seq_len == 0 or layer_weight == 0.0:
        return out

    scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)
    q_pos = query_pos.to(device=q_sub.device, dtype=torch.long)

    if lse is None:
        lse_f32 = compute_causal_lse(
            q_sub, k_all, q_pos, sm_scale=scale, block_m=block_m, block_n=block_n, backend="ref", validate_pos=False
        )
    else:
        lse_f32 = lse.to(device=q_sub.device, dtype=torch.float32)

    qw = (
        query_weights.to(device=q_sub.device, dtype=torch.float32)
        if query_weights is not None
        else None
    )

    group_size = h_q // h_kv
    resolved_max_q = int(q_pos.max().item()) if max_q_pos is None else int(max_q_pos)
    n_limit = min(seq_len, resolved_max_q + 1)
    norm_factor = float(layer_weight) / float(h_q)

    with torch.autocast(device_type=q_sub.device.type, enabled=False):
        for j0 in range(0, n_limit, block_n):
            j1 = min(j0 + block_n, n_limit)
            bn = j1 - j0
            k_blk_t = k_all[:, :, j0:j1, :].float().transpose(-2, -1).unsqueeze(2)  # [B, H_kv, 1, D, bn]
            k_idx = torch.arange(j0, j1, device=q_sub.device, dtype=torch.long)

            acc = torch.zeros((bsz, bn), dtype=torch.float32, device=q_sub.device)
            for i0 in range(0, m_q, block_m):
                i1 = min(i0 + block_m, m_q)
                bm = i1 - i0
                q_pos_blk = q_pos[i0:i1]
                if int(q_pos_blk.max().item()) < j0:
                    continue

                q_blk = q_sub[:, :, i0:i1, :].float().view(bsz, h_kv, group_size, bm, head_dim)
                lse_blk = lse_f32[:, :, i0:i1].view(bsz, h_kv, group_size, bm, 1)

                scores = torch.matmul(q_blk, k_blk_t) * scale  # [B, H_kv, g, bm, bn]
                causal = (k_idx.unsqueeze(0) <= q_pos_blk.unsqueeze(1)).view(1, 1, 1, bm, bn)
                diff = torch.where(causal, scores - lse_blk, torch.full_like(scores, -1.0e9))
                probs = torch.where(causal, torch.exp(diff), torch.zeros_like(scores))
                if qw is not None:
                    probs = probs * qw[i0:i1].view(1, 1, 1, bm, 1)
                acc = acc + probs.sum(dim=(1, 2, 3))

            out[:, j0:j1] = acc * norm_factor

    return out


if _HAS_TRITON:

    @triton.jit
    def _cdwb_causal_lse_kernel(
        Q_ptr,
        K_ptr,
        QPos_ptr,
        LSE_ptr,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_lb,
        stride_lh,
        stride_lm,
        M_q,
        T,
        H_q,
        GROUP_SIZE,
        sm_scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Fused online-softmax causal LSE for sparse active queries `Q[M_q]` against `K[T]`."""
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

        q_pos = tl.load(QPos_ptr + offs_m_i64, mask=mask_m, other=-1)
        max_q = tl.max(q_pos, axis=0)
        n_end = tl.minimum(T, max_q + 1)
        min_q = tl.min(tl.where(mask_m, q_pos, T), axis=0)
        full_end = tl.minimum(T, min_q + 1)

        q_ptrs = (
            Q_ptr
            + b * stride_qb
            + h_q * stride_qh
            + offs_m_i64[:, None] * stride_qm
            + offs_d_i64[None, :] * stride_qd
        )
        q_tile = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

        n0 = 0
        # Fast path for strictly causal interior tiles (all keys < full_end <= q_pos + 1 and < T).
        while n0 + BLOCK_N <= full_end:
            offs_n = n0 + tl.arange(0, BLOCK_N)
            offs_n_i64 = offs_n.to(tl.int64)

            k_ptrs = (
                K_ptr
                + b * stride_kb
                + h_kv * stride_kh
                + offs_n_i64[:, None] * stride_kn
                + offs_d_i64[None, :] * stride_kd
            )
            k_tile = tl.load(k_ptrs, mask=mask_d[None, :], other=0.0)

            qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee") * sm_scale
            tile_max = tl.max(qk, axis=1)
            new_m = tl.maximum(m_i, tile_max)
            has_old = m_i != -float("inf")
            has_new = new_m != -float("inf")
            safe_new_m = tl.where(has_new, new_m, 0.0)
            alpha = tl.where(has_old, tl.where(m_i == safe_new_m, 1.0, tl.exp(m_i - safe_new_m)), 0.0)
            p = tl.where(qk == safe_new_m[:, None], 1.0, tl.exp(qk - safe_new_m[:, None]))

            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = new_m
            n0 += BLOCK_N

        # Boundary / diagonal tiles requiring explicit causal masking.
        while n0 < n_end:
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T
            offs_n_i64 = offs_n.to(tl.int64)

            k_ptrs = (
                K_ptr
                + b * stride_kb
                + h_kv * stride_kh
                + offs_n_i64[:, None] * stride_kn
                + offs_d_i64[None, :] * stride_kd
            )
            k_tile = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)

            qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee") * sm_scale
            causal = (offs_n[None, :] <= q_pos[:, None]) & mask_m[:, None] & mask_n[None, :]
            qk_masked = tl.where(causal, qk, -float("inf"))

            tile_max = tl.max(qk_masked, axis=1)
            new_m = tl.maximum(m_i, tile_max)
            # Use exact != -inf checks so valid extreme finite scores (e.g. -2e30) do not underflow,
            # and handle +inf scores without inf - inf = NaN.
            has_old = m_i != -float("inf")
            has_new = new_m != -float("inf")
            safe_new_m = tl.where(has_new, new_m, 0.0)
            alpha = tl.where(has_old, tl.where(m_i == safe_new_m, 1.0, tl.exp(m_i - safe_new_m)), 0.0)
            p = tl.where(
                causal,
                tl.where(qk_masked == safe_new_m[:, None], 1.0, tl.exp(qk_masked - safe_new_m[:, None])),
                0.0,
            )

            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = new_m
            n0 += BLOCK_N

        lse = m_i + tl.log(l_i)
        out_ptrs = LSE_ptr + b * stride_lb + h_q * stride_lh + offs_m_i64 * stride_lm
        tl.store(out_ptrs, lse, mask=mask_m)

    @triton.jit
    def _cdwb_harvest_anchors_kernel(
        Q_ptr,
        K_ptr,
        LSE_ptr,
        QPos_ptr,
        QW_ptr,
        Out_ptr,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_lb,
        stride_lh,
        stride_lm,
        stride_ob,
        stride_on,
        M_q,
        T,
        H_kv,
        GROUP_SIZE: tl.constexpr,
        sm_scale_log2,
        norm_factor,
        HAS_QW: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """GQA-grouped Triton kernel: each program owns one (batch, head_kv, key_block) tile,
        loading K once across all `GROUP_SIZE` query heads and skipping strictly non-causal Q blocks.
        """
        LOG2E: tl.constexpr = 1.4426950408889634
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)

        b = (pid_bh // H_kv).to(tl.int64)
        h_kv = (pid_bh % H_kv).to(tl.int64)

        n_start = pid_n * BLOCK_N
        offs_n = n_start + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_n = offs_n < T
        mask_d = offs_d < HEAD_DIM
        offs_n_i64 = offs_n.to(tl.int64)
        offs_d_i64 = offs_d.to(tl.int64)

        k_ptrs = (
            K_ptr
            + b * stride_kb
            + h_kv * stride_kh
            + offs_n_i64[:, None] * stride_kn
            + offs_d_i64[None, :] * stride_kd
        )
        k_tile = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for m0 in range(0, M_q, BLOCK_M):
            offs_m = m0 + tl.arange(0, BLOCK_M)
            mask_m = offs_m < M_q
            offs_m_i64 = offs_m.to(tl.int64)
            q_pos = tl.load(QPos_ptr + offs_m_i64, mask=mask_m, other=-1)

            # Skip query block entirely when every query position precedes this key block.
            max_q_blk = tl.max(q_pos, axis=0)
            if max_q_blk >= n_start:
                min_q_blk = tl.min(tl.where(mask_m, q_pos, T), axis=0)
                n_blk_last = tl.minimum(T - 1, n_start + BLOCK_N - 1)
                is_interior = min_q_blk >= n_blk_last
                if HAS_QW:
                    qw_tile = tl.load(QW_ptr + offs_m_i64, mask=mask_m, other=0.0)

                for g in range(0, GROUP_SIZE):
                    h_q = h_kv * GROUP_SIZE + g
                    q_ptrs = (
                        Q_ptr
                        + b * stride_qb
                        + h_q * stride_qh
                        + offs_m_i64[:, None] * stride_qm
                        + offs_d_i64[None, :] * stride_qd
                    )
                    q_tile = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

                    lse_ptrs = LSE_ptr + b * stride_lb + h_q * stride_lh + offs_m_i64 * stride_lm
                    lse_log2 = tl.load(lse_ptrs, mask=mask_m, other=0.0) * LOG2E

                    qk_log2 = tl.dot(q_tile, tl.trans(k_tile), input_precision=INPUT_PRECISION) * sm_scale_log2
                    if is_interior:
                        valid = mask_m[:, None] & mask_n[None, :]
                        p = tl.where(valid, tl.math.exp2(qk_log2 - lse_log2[:, None]), 0.0)
                    else:
                        causal = (offs_n[None, :] <= q_pos[:, None]) & mask_m[:, None] & mask_n[None, :]
                        diff = tl.where(causal, qk_log2 - lse_log2[:, None], -1.0e9)
                        p = tl.where(causal, tl.math.exp2(diff), 0.0)
                    if HAS_QW:
                        p = p * qw_tile[:, None]
                    acc += tl.sum(p, axis=0)

        out_ptrs = Out_ptr + b * stride_ob + offs_n_i64 * stride_on
        tl.atomic_add(out_ptrs, acc * norm_factor, mask=mask_n)


def cdwb_harvest_anchors(
    q_sub: torch.Tensor,
    k_all: torch.Tensor,
    query_pos: torch.Tensor,
    lse: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    layer_weight: float = 1.0,
    query_weights: Optional[torch.Tensor] = None,
    backend: str = "auto",
    validate_pos: bool = True,
    max_q_pos: Optional[int] = None,
) -> torch.Tensor:
    """Fused incoming-attention-mass aggregation for anchor selection.

    Dispatches to the Triton kernel on CUDA when available (supporting both unweighted
    and `query_weights` accumulation), otherwise uses `harvest_anchors_ref`.
    """
    if backend not in ("auto", "triton", "ref"):
        raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'triton', or 'ref'")

    bsz, h_q, h_kv, m_q, seq_len, head_dim = _validate_harvest_inputs(
        q_sub, k_all, query_pos, lse=lse, query_weights=query_weights, validate_pos=validate_pos
    )

    needs_grad = bool(
        torch.is_grad_enabled()
        and (
            q_sub.requires_grad
            or k_all.requires_grad
            or (lse is not None and lse.requires_grad)
            or (query_weights is not None and query_weights.requires_grad)
        )
    )
    unsupported_triton_dtype = q_sub.dtype == torch.float64
    if backend == "triton":
        if not (_HAS_TRITON and q_sub.is_cuda):
            raise RuntimeError("backend='triton' requires CUDA and an installed `triton` package.")
        if needs_grad:
            raise ValueError("backend='triton' does not support autograd; use backend='ref' or detach inputs.")
        if unsupported_triton_dtype:
            raise ValueError("backend='triton' does not support float64 inputs; use backend='ref'.")
        use_triton = True
    else:
        use_triton = (
            backend == "auto"
            and _HAS_TRITON
            and q_sub.is_cuda
            and not needs_grad
            and not unsupported_triton_dtype
        )

    if not use_triton or m_q == 0 or seq_len == 0 or layer_weight == 0.0:
        return harvest_anchors_ref(
            q_sub=q_sub,
            k_all=k_all,
            query_pos=query_pos,
            lse=lse,
            sm_scale=sm_scale,
            layer_weight=layer_weight,
            query_weights=query_weights,
            validate_pos=False,
            max_q_pos=max_q_pos,
        )

    scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)
    q_pos = query_pos.to(device=q_sub.device, dtype=torch.int32).contiguous()

    if lse is None:
        lse_f32 = compute_causal_lse(
            q_sub, k_all, q_pos.long(), sm_scale=scale, backend=backend, validate_pos=False
        ).contiguous()
    else:
        lse_f32 = lse.to(device=q_sub.device, dtype=torch.float32).contiguous()

    q_c = q_sub.contiguous()
    k_c = k_all.to(dtype=q_c.dtype).contiguous()
    out = torch.zeros((bsz, seq_len), dtype=torch.float32, device=q_sub.device)

    has_qw = query_weights is not None
    qw_c = (
        query_weights.to(device=q_sub.device, dtype=torch.float32).contiguous()
        if query_weights is not None
        else torch.empty(1, dtype=torch.float32, device=q_sub.device)
    )

    resolved_max_q = int(q_pos.max().item()) if max_q_pos is None else int(max_q_pos)
    n_limit = min(seq_len, resolved_max_q + 1)
    if n_limit <= 0:
        return out

    is_low_prec = q_c.dtype in (torch.float16, torch.bfloat16)
    is_hopper_plus = (
        int(torch.cuda.get_device_capability(q_c.device)[0]) >= 9
        if (q_c.device.type == "cuda" and torch.cuda.is_available())
        else True
    )
    block_m = 64
    block_n = 128 if (is_hopper_plus and is_low_prec and head_dim <= 128) else 64
    block_d = max(16, triton.next_power_of_2(head_dim))
    num_warps = 4
    num_stages = 3 if (is_hopper_plus and is_low_prec and head_dim <= 128) else 2
    input_precision = "tf32" if is_low_prec else "ieee"
    grid = (triton.cdiv(n_limit, block_n), bsz * h_kv)
    log2e = 1.4426950408889634

    _cdwb_harvest_anchors_kernel[grid](
        q_c,
        k_c,
        lse_f32,
        q_pos,
        qw_c,
        out,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        q_c.stride(3),
        k_c.stride(0),
        k_c.stride(1),
        k_c.stride(2),
        k_c.stride(3),
        lse_f32.stride(0),
        lse_f32.stride(1),
        lse_f32.stride(2),
        out.stride(0),
        out.stride(1),
        m_q,
        seq_len,
        h_kv,
        GROUP_SIZE=h_q // h_kv,
        sm_scale_log2=scale * log2e,
        norm_factor=float(layer_weight) / float(h_q),
        HAS_QW=has_qw,
        INPUT_PRECISION=input_precision,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        HEAD_DIM=head_dim,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out
