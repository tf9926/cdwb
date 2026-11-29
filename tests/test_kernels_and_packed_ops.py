"""Numerical parity, isolation, and activation-memory tests for CDWB kernels
and packed-U autograd ops (`cdwb.kernels` and `cdwb.packed_ops`).
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from cdwb.kernels import (
    TRITON_AVAILABLE,
    cdwb_flash_bwd_dkv,
    cdwb_flash_bwd_dq,
    cdwb_harvest_anchors,
    cdwb_sparse_kv_attention,
    compute_causal_lse,
    dequantize_kv_fp8,
    quantize_kv_fp8,
)
from cdwb.packed_ops import (
    CDWBDecoderBlock,
    cdwb_packed_linear,
    cdwb_packed_rmsnorm,
    cdwb_packed_swiglu,
    cdwb_selective_ce_loss,
    track_saved_activation_bytes,
)


def _dense_causal_attn_probs(q: torch.Tensor, k: torch.Tensor, sm_scale: float) -> torch.Tensor:
    """Explicit materialized [B, H_q, T, T] causal attention probabilities for ground-truth testing."""
    bsz, h_q, seq_len, _ = q.shape
    h_kv = k.shape[1]
    if h_q != h_kv:
        k = k.repeat_interleave(h_q // h_kv, dim=1)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * sm_scale
    causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device))
    scores = scores.masked_fill(~causal.unsqueeze(0).unsqueeze(0), float("-inf"))
    return F.softmax(scores, dim=-1)


# ---------------------------------------------------------------------------
# 1. Kernel 1: cdwb_harvest_anchors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("h_q,h_kv", [(4, 4), (8, 2), (6, 2)])
@pytest.mark.parametrize("seq_len", [32, 97])
def test_harvest_anchors_matches_dense_causal_attention(h_q: int, h_kv: int, seq_len: int) -> None:
    torch.manual_seed(0)
    bsz, head_dim = 2, 16
    sm_scale = 1.0 / math.sqrt(head_dim)

    q = torch.randn(bsz, h_q, seq_len, head_dim)
    k = torch.randn(bsz, h_kv, seq_len, head_dim)
    query_pos = torch.tensor([0, 3, 7, seq_len // 2, seq_len - 1], dtype=torch.long)

    q_sub = q.index_select(2, query_pos)
    probs_dense = _dense_causal_attn_probs(q, k, sm_scale)  # [B, H_q, T, T]
    expected_mass = probs_dense.index_select(2, query_pos).mean(dim=1).sum(dim=1)  # [B, T]

    # Without precomputed LSE
    mass_auto = cdwb_harvest_anchors(q_sub, k, query_pos, lse=None, sm_scale=sm_scale, backend="ref")
    torch.testing.assert_close(mass_auto, expected_mass, atol=1e-5, rtol=1e-5)

    # With precomputed LSE and layer_weight
    lse = compute_causal_lse(q_sub, k, query_pos, sm_scale=sm_scale, block_n=16)
    mass_w = cdwb_harvest_anchors(
        q_sub, k, query_pos, lse=lse, sm_scale=sm_scale, layer_weight=0.75, backend="ref"
    )
    torch.testing.assert_close(mass_w, expected_mass * 0.75, atol=1e-5, rtol=1e-5)

    # Conservation: each query's causal softmax sums to 1.0
    torch.testing.assert_close(
        mass_auto.sum(dim=-1),
        torch.full((bsz,), float(query_pos.numel())),
        atol=1e-4,
        rtol=1e-4,
    )


def test_harvest_anchors_empty_and_weighted() -> None:
    torch.manual_seed(1)
    q = torch.randn(1, 4, 20, 8)
    k = torch.randn(1, 2, 20, 8)
    empty_pos = torch.empty(0, dtype=torch.long)
    out = cdwb_harvest_anchors(q[:, :, :0, :], k, empty_pos, backend="ref")
    assert out.shape == (1, 20)
    assert out.abs().max().item() == 0.0

    q_pos = torch.tensor([2, 10, 19], dtype=torch.long)
    qw = torch.tensor([0.5, 2.0, 1.5])
    probs = _dense_causal_attn_probs(q, k, 1.0 / math.sqrt(8)).index_select(2, q_pos)
    expected = (probs * qw.view(1, 1, -1, 1)).mean(dim=1).sum(dim=1)
    got = cdwb_harvest_anchors(q.index_select(2, q_pos), k, q_pos, query_weights=qw, backend="ref")
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 2. Kernels 2 & 3: cdwb_flash_bwd_dq, cdwb_flash_bwd_dkv, CDWBSparseKVAttention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("h_q,h_kv", [(4, 4), (4, 2), (8, 2)])
@pytest.mark.parametrize("kv_storage", ["exact", "stream_cpu"])
def test_sparse_kv_attention_matches_detach_autograd(h_q: int, h_kv: int, kv_storage: str) -> None:
    torch.manual_seed(42)
    bsz, seq_len, head_dim = 2, 73, 16
    sm_scale = 1.0 / math.sqrt(head_dim)

    pos_u = torch.tensor([0, 1, 5, 12, 13, 14, 31, 48, 60, 71, 72], dtype=torch.long)
    active_mask = torch.zeros(seq_len, dtype=torch.bool)
    active_mask[pos_u] = True

    q0 = torch.randn(bsz, h_q, seq_len, head_dim)
    k0 = torch.randn(bsz, h_kv, seq_len, head_dim)
    v0 = torch.randn(bsz, h_kv, seq_len, head_dim)

    # Loss supported strictly on pos_u (matching CDWB requirement S ⊆ U)
    loss_weights = torch.zeros(bsz, h_q, seq_len, head_dim)
    loss_weights[:, :, pos_u, :] = torch.randn(bsz, h_q, pos_u.numel(), head_dim)

    # Ground truth: standard PyTorch autograd with exact KV detach on ~active_mask
    q_ref = q0.clone().requires_grad_(True)
    k_ref = k0.clone().requires_grad_(True)
    v_ref = v0.clone().requires_grad_(True)
    mask_bc = active_mask.view(1, 1, seq_len, 1)
    k_det = torch.where(mask_bc, k_ref, k_ref.detach())
    v_det = torch.where(mask_bc, v_ref, v_ref.detach())
    if h_q != h_kv:
        k_det_e = k_det.repeat_interleave(h_q // h_kv, dim=1)
        v_det_e = v_det.repeat_interleave(h_q // h_kv, dim=1)
    else:
        k_det_e, v_det_e = k_det, v_det
    o_ref = F.scaled_dot_product_attention(q_ref, k_det_e, v_det_e, is_causal=True, scale=sm_scale)
    (o_ref * loss_weights).sum().backward()

    # CDWB sparse-KV attention
    q_cdwb = q0.clone().requires_grad_(True)
    k_cdwb = k0.clone().requires_grad_(True)
    v_cdwb = v0.clone().requires_grad_(True)
    o_cdwb = cdwb_sparse_kv_attention(
        q_cdwb, k_cdwb, v_cdwb, pos_u=pos_u, sm_scale=sm_scale, kv_storage=kv_storage, backend="ref"
    )
    (o_cdwb * loss_weights).sum().backward()

    # Forward must be bit-identical
    torch.testing.assert_close(o_cdwb, o_ref, atol=0.0, rtol=0.0)

    # Backward must match exactly
    torch.testing.assert_close(q_cdwb.grad, q_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_cdwb.grad, k_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v_cdwb.grad, v_ref.grad, atol=1e-5, rtol=1e-5)

    # Inactive gradients must be identically zero
    assert q_cdwb.grad[:, :, ~active_mask, :].abs().max().item() == 0.0
    assert k_cdwb.grad[:, :, ~active_mask, :].abs().max().item() == 0.0
    assert v_cdwb.grad[:, :, ~active_mask, :].abs().max().item() == 0.0


def test_sparse_kv_attention_resident_fp8_high_fidelity_and_compression() -> None:
    torch.manual_seed(7)
    bsz, h_q, h_kv, seq_len, head_dim = 1, 8, 2, 64, 32
    pos_u = torch.tensor([0, 4, 15, 16, 17, 40, 62, 63], dtype=torch.long)

    q0 = torch.randn(bsz, h_q, seq_len, head_dim)
    k0 = torch.randn(bsz, h_kv, seq_len, head_dim)
    v0 = torch.randn(bsz, h_kv, seq_len, head_dim)
    loss_w = torch.zeros_like(q0)
    loss_w[:, :, pos_u, :] = torch.randn(bsz, h_q, pos_u.numel(), head_dim)

    # Check FP8 quantize/dequantize round-trip
    q_fp8, scale = quantize_kv_fp8(k0)
    assert q_fp8.element_size() == 1
    k_rec = dequantize_kv_fp8(q_fp8, scale, dtype=k0.dtype)
    cos_rec = F.cosine_similarity(k0.reshape(-1), k_rec.reshape(-1), dim=0).item()
    assert cos_rec > 0.998

    # Exact vs resident_fp8 gradients
    q_ex, k_ex, v_ex = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    o_ex = cdwb_sparse_kv_attention(q_ex, k_ex, v_ex, pos_u, kv_storage="exact", backend="ref")
    (o_ex * loss_w).sum().backward()

    q_fp, k_fp, v_fp = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    o_fp = cdwb_sparse_kv_attention(q_fp, k_fp, v_fp, pos_u, kv_storage="resident_fp8", backend="ref")
    (o_fp * loss_w).sum().backward()

    # Forward is still bit-identical; dK/dV are exact (active KV stays full precision).
    torch.testing.assert_close(o_fp, o_ex, atol=0.0, rtol=0.0)
    torch.testing.assert_close(k_fp.grad, k_ex.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(v_fp.grad, v_ex.grad, atol=1e-6, rtol=1e-6)

    # dQ uses FP8 inactive KV -> cosine > 0.999
    cos_dq = F.cosine_similarity(q_fp.grad.reshape(-1), q_ex.grad.reshape(-1), dim=0).item()
    assert cos_dq > 0.999


# ---------------------------------------------------------------------------
# 3. Packed-U Autograd Ops & Multi-Layer CDWBDecoderBlock Parity
# ---------------------------------------------------------------------------


def test_packed_linear_rmsnorm_swiglu_exact_parity() -> None:
    torch.manual_seed(123)
    bsz, seq_len, d_model, d_ff = 2, 40, 32, 64
    pos_u = torch.tensor([0, 3, 10, 11, 25, 39], dtype=torch.long)
    mask = torch.zeros(seq_len, dtype=torch.bool)
    mask[pos_u] = True

    dy = torch.zeros(bsz, seq_len, d_model)
    dy[:, pos_u, :] = torch.randn(bsz, pos_u.numel(), d_model)

    # --- Linear ---
    x0 = torch.randn(bsz, seq_len, d_model)
    w0 = torch.randn(d_model, d_model) * 0.1
    b0 = torch.randn(d_model) * 0.1

    x1, w1, b1 = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
    y1 = F.linear(x1, w1, b1)
    (y1 * dy).sum().backward()

    x2, w2, b2 = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
    y2 = cdwb_packed_linear(x2, w2, b2, pos_u)
    (y2 * dy).sum().backward()

    torch.testing.assert_close(y2, y1, atol=0.0, rtol=0.0)
    torch.testing.assert_close(x2.grad, x1.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w2.grad, w1.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(b2.grad, b1.grad, atol=1e-5, rtol=1e-5)

    # --- RMSNorm ---
    rw0 = torch.randn(d_model)
    x1, rw1 = x0.clone().requires_grad_(True), rw0.clone().requires_grad_(True)
    rstd = torch.rsqrt(x1.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    y1 = (x1.float() * rstd).to(x1.dtype) * rw1
    (y1 * dy).sum().backward()

    x2, rw2 = x0.clone().requires_grad_(True), rw0.clone().requires_grad_(True)
    y2 = cdwb_packed_rmsnorm(x2, rw2, 1e-6, pos_u)
    (y2 * dy).sum().backward()

    torch.testing.assert_close(y2, y1, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(x2.grad, x1.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rw2.grad, rw1.grad, atol=1e-5, rtol=1e-5)

    # --- SwiGLU ---
    wg0 = torch.randn(d_ff, d_model) * 0.1
    wu0 = torch.randn(d_ff, d_model) * 0.1
    wd0 = torch.randn(d_model, d_ff) * 0.1

    x1 = x0.clone().requires_grad_(True)
    wg1, wu1, wd1 = wg0.clone().requires_grad_(True), wu0.clone().requires_grad_(True), wd0.clone().requires_grad_(True)
    y1 = F.linear(F.silu(F.linear(x1, wg1)) * F.linear(x1, wu1), wd1)
    (y1 * dy).sum().backward()

    x2 = x0.clone().requires_grad_(True)
    wg2, wu2, wd2 = wg0.clone().requires_grad_(True), wu0.clone().requires_grad_(True), wd0.clone().requires_grad_(True)
    y2 = cdwb_packed_swiglu(x2, wg2, wu2, wd2, pos_u)
    (y2 * dy).sum().backward()

    torch.testing.assert_close(y2, y1, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(x2.grad, x1.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(wg2.grad, wg1.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(wu2.grad, wu1.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(wd2.grad, wd1.grad, atol=1e-5, rtol=1e-5)


def test_multilayer_cdwb_packed_matches_dense_kv_detach_and_saves_memory() -> None:
    """End-to-end 3-layer GQA stack + selective CE:
      1. Bit-identical forward vs dense_kv_detach
      2. Exact parameter-gradient match across all 3 layers & lm_head
      3. Zero input gradient on U^c
      4. >3x reduction in saved autograd activation bytes at rho=0.20
    """
    torch.manual_seed(99)
    bsz, seq_len, hidden, heads, kv_heads, inter, vocab = 1, 100, 64, 8, 2, 192, 128
    pos_u = torch.linspace(0, seq_len - 1, steps=20).long().unique()
    pos_s = pos_u[-5:]  # S ⊆ U
    active_mask = torch.zeros(seq_len, dtype=torch.bool)
    active_mask[pos_u] = True

    blocks = nn.ModuleList(
        [CDWBDecoderBlock(hidden, heads, kv_heads, inter) for _ in range(3)]
    )
    lm_head = nn.Linear(hidden, vocab, bias=False)
    targets = torch.randint(0, vocab, (bsz, seq_len))
    x_init = torch.randn(bsz, seq_len, hidden)

    def _run(mode: str, kv_storage: str = "exact"):
        for p in list(blocks.parameters()) + list(lm_head.parameters()):
            p.grad = None
        x = x_init.clone().requires_grad_(True)
        with track_saved_activation_bytes(exclude_params=blocks) as mem:
            h = x
            for blk in blocks:
                h = blk(h, pos_u=pos_u, mode=mode, kv_storage=kv_storage, backend="ref")
            loss = cdwb_selective_ce_loss(h, lm_head.weight, targets, pos_s)
        loss.backward()
        grads = {
            f"blk{i}.{n}": p.grad.detach().clone()
            for i, blk in enumerate(blocks)
            for n, p in blk.named_parameters()
        }
        grads["lm_head"] = lm_head.weight.grad.detach().clone()
        return h.detach().clone(), loss.item(), x.grad.detach().clone(), grads, mem

    h_ref, loss_ref, xgrad_ref, grads_ref, mem_dense = _run("dense_kv_detach")
    h_cdwb, loss_cdwb, xgrad_cdwb, grads_cdwb, mem_cdwb = _run("cdwb_packed", kv_storage="exact")
    _, _, _, _, mem_fp8 = _run("cdwb_packed", kv_storage="resident_fp8")

    # 1. Forward & loss exact
    torch.testing.assert_close(h_cdwb, h_ref, atol=1e-5, rtol=1e-5)
    assert abs(loss_cdwb - loss_ref) < 1e-6

    # 2. Every parameter gradient matches dense_kv_detach
    for name in grads_ref:
        torch.testing.assert_close(grads_cdwb[name], grads_ref[name], atol=1e-4, rtol=1e-4)

    # 3. Exact detach isolation on input embeddings
    assert xgrad_cdwb[:, ~active_mask, :].abs().max().item() == 0.0
    torch.testing.assert_close(xgrad_cdwb, xgrad_ref, atol=1e-4, rtol=1e-4)

    # 4. Real saved-activation memory reduction (>3x at rho=0.20, and FP8 < exact)
    ratio_exact = mem_dense.total_bytes / mem_cdwb.total_bytes
    assert ratio_exact > 3.0, f"Expected >3x activation savings, got {ratio_exact:.2f}x"
    assert mem_fp8.total_bytes < mem_cdwb.total_bytes


def test_multilayer_u_checkpointing_parity_and_memory_reduction() -> None:
    """CDWBDecoderBlock with `u_checkpointing=True`:
      1. Exact forward & parameter/input gradient parity vs `dense_kv_detach` (exact & stream_cpu)
      2. Exact parity vs dense unpatched block when `U = all`
      3. Dramatic saved-activation reduction: U-ckpt < dense_full_ckpt << cdwb_exact
      4. Resident FP8 cosine > 0.999 vs exact
      5. AMP BF16 parity with FP32 master weights
    """
    from torch.utils.checkpoint import checkpoint
    from cdwb.kernels import CDWBStreamPrefetcher

    torch.manual_seed(141)
    bsz, seq_len, hidden, heads, kv_heads, inter, vocab = 1, 100, 64, 8, 2, 192, 128
    pos_u = torch.linspace(0, seq_len - 1, steps=20).long().unique()
    pos_s = pos_u[-5:]
    active_mask = torch.zeros(seq_len, dtype=torch.bool)
    active_mask[pos_u] = True

    blocks = nn.ModuleList([CDWBDecoderBlock(hidden, heads, kv_heads, inter) for _ in range(3)])
    lm_head = nn.Linear(hidden, vocab, bias=False)
    targets = torch.randint(0, vocab, (bsz, seq_len))
    x_init = torch.randn(bsz, seq_len, hidden)

    def _run(mode: str, kv_storage: str = "exact", u_ckpt: bool = False, full_ckpt: bool = False, use_all_u: bool = False):
        for p in list(blocks.parameters()) + list(lm_head.parameters()):
            p.grad = None
        x = x_init.clone().requires_grad_(True)
        pref = CDWBStreamPrefetcher(device=x.device) if kv_storage == "stream_cpu" else None
        pu = torch.arange(seq_len, dtype=torch.long) if use_all_u else pos_u
        with track_saved_activation_bytes(exclude_params=[blocks, lm_head], prefetcher=pref) as mem:
            h = x
            for blk in blocks:
                if full_ckpt:
                    h = checkpoint(lambda inp, b=blk: b(inp, pos_u=None, mode="dense"), h, use_reentrant=False)
                else:
                    h = blk(
                        h,
                        pos_u=None if mode == "dense" else pu,
                        mode=mode,
                        kv_storage=kv_storage,
                        backend="ref",
                        prefetcher=pref,
                        u_checkpointing=u_ckpt,
                    )
            loss = cdwb_selective_ce_loss(h, lm_head.weight, targets, pos_s)
        loss.backward()
        grads = {
            f"blk{i}.{n}": p.grad.detach().clone()
            for i, blk in enumerate(blocks)
            for n, p in blk.named_parameters()
        }
        grads["lm_head"] = lm_head.weight.grad.detach().clone()
        return h.detach().clone(), loss.item(), x.grad.detach().clone(), grads, mem, pref

    h_ref, loss_ref, xgrad_ref, grads_ref, _, _ = _run("dense_kv_detach")
    _, _, _, _, mem_full_ckpt, _ = _run("dense", full_ckpt=True)
    _, _, _, _, mem_cdwb_exact, _ = _run("cdwb_packed", kv_storage="exact", u_ckpt=False)
    h_ue, loss_ue, xgrad_ue, grads_ue, mem_ue, _ = _run("cdwb_packed", kv_storage="exact", u_ckpt=True)
    h_us, loss_us, xgrad_us, grads_us, mem_us, pref_us = _run("cdwb_packed", kv_storage="stream_cpu", u_ckpt=True)
    h_uf, loss_uf, xgrad_uf, grads_uf, mem_uf, _ = _run("cdwb_packed", kv_storage="resident_fp8", u_ckpt=True)

    # Exact forward & backward parity for exact and stream_cpu
    for h_g, loss_g, xg_g, g_dict in ((h_ue, loss_ue, xgrad_ue, grads_ue), (h_us, loss_us, xgrad_us, grads_us)):
        torch.testing.assert_close(h_g, h_ref, atol=1e-5, rtol=1e-5)
        assert abs(loss_g - loss_ref) < 1e-6
        assert xg_g[:, ~active_mask, :].abs().max().item() == 0.0
        torch.testing.assert_close(xg_g, xgrad_ref, atol=1e-4, rtol=1e-4)
        for name in grads_ref:
            torch.testing.assert_close(g_dict[name], grads_ref[name], atol=1e-4, rtol=1e-4)

    # Prefetcher LIFO telemetry & zero leaks
    assert pref_us is not None
    assert pref_us.num_offloads == 3
    assert pref_us.num_sync_fetches == 1
    assert pref_us.num_prefetch_hits == 2
    assert pref_us.current_host_bytes == 0

    # Resident FP8 high fidelity
    flat_ref = torch.cat([grads_ref[k].reshape(-1) for k in sorted(grads_ref)])
    flat_uf = torch.cat([grads_uf[k].reshape(-1) for k in sorted(grads_uf)])
    assert F.cosine_similarity(flat_uf, flat_ref, dim=0).item() > 0.999

    # U=all matches dense_full_ckpt identically
    h_dense, loss_dense, xg_dense, grads_dense, _, _ = _run("dense", full_ckpt=True)
    h_all, loss_all, xg_all, grads_all, _, _ = _run("cdwb_packed", kv_storage="exact", u_ckpt=True, use_all_u=True)
    torch.testing.assert_close(h_all, h_dense, atol=1e-5, rtol=1e-5)
    assert abs(loss_all - loss_dense) < 1e-6
    torch.testing.assert_close(xg_all, xg_dense, atol=1e-4, rtol=1e-4)
    for name in grads_dense:
        torch.testing.assert_close(grads_all[name], grads_dense[name], atol=1e-4, rtol=1e-4)

    # Dramatic saved-activation reduction (device bytes: u_ckpt_stream < u_ckpt_resident < dense_full_ckpt << cdwb_exact)
    assert mem_uf.device_bytes < mem_full_ckpt.device_bytes
    assert mem_us.device_bytes < mem_uf.device_bytes
    assert mem_cdwb_exact.device_bytes / mem_us.device_bytes > 4.0

    # AMP BF16 with FP32 master weights
    blk_amp = CDWBDecoderBlock(hidden, heads, kv_heads, inter)
    x_amp = x_init.clone().requires_grad_(True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_amp = blk_amp(x_amp, pos_u=pos_u, mode="cdwb_packed", kv_storage="exact", backend="ref", u_checkpointing=True)
    y_amp[:, pos_s, :].float().sum().backward()
    assert x_amp.grad is not None and x_amp.grad.dtype == torch.float32
    assert x_amp.grad[:, ~active_mask, :].abs().max().item() == 0.0
    for p in blk_amp.parameters():
        assert p.grad is not None and p.grad.dtype == torch.float32 and torch.isfinite(p.grad).all()


def test_decoder_block_nested_causal_cone_exact_parity_and_memory() -> None:
    """Top-down nested causal cones (`S ⊂ U_2 ⊂ U_1 ⊂ U_0`) on a 3-layer `CDWBDecoderBlock` stack:
      1. Exact forward & parameter/input gradient parity vs per-layer `dense_kv_detach`
         for both `u_checkpointing=True` (exact & stream_cpu) and `u_checkpointing=False`.
      2. Exact zero hidden gradient outside `U_l` at every layer boundary (and `U_0^c` on input).
      3. Strictly lower saved device activation bytes than uniform `u_ckpt_stream` at matched mean `rho`.
      4. Non-subset `pos_q` raises `ValueError`.
    """
    from cdwb.kernels import CDWBStreamPrefetcher

    torch.manual_seed(303)
    bsz, seq_len, hidden, heads, kv_heads, inter, vocab = 1, 100, 64, 8, 2, 192, 128
    # Strictly nested cones with mean |U_l| = (34 + 20 + 6) / 3 = 20 (rho = 0.20)
    pos_s = torch.tensor([12, 35, 58, 74, 88, 99], dtype=torch.long)
    u2 = pos_s.clone()
    u1 = torch.unique(torch.cat([u2, torch.arange(0, 98, 7, dtype=torch.long)]), sorted=True)[:20]
    u1 = torch.unique(torch.cat([u1, u2]), sorted=True)
    u0 = torch.unique(torch.cat([u1, torch.arange(0, 100, 3, dtype=torch.long)]), sorted=True)[:34]
    u0 = torch.unique(torch.cat([u0, u1]), sorted=True)
    cones = [u0, u1, u2]
    assert torch.isin(u2, u1).all() and torch.isin(u1, u0).all()

    blocks = nn.ModuleList([CDWBDecoderBlock(hidden, heads, kv_heads, inter) for _ in range(3)])
    lm_head = nn.Linear(hidden, vocab, bias=False)
    targets = torch.randint(0, vocab, (bsz, seq_len))
    x_init = torch.randn(bsz, seq_len, hidden)

    def _run_nested(mode: str, kv_storage: str = "exact", u_ckpt: bool = False):
        for p in list(blocks.parameters()) + list(lm_head.parameters()):
            p.grad = None
        x = x_init.clone().requires_grad_(True)
        pref = CDWBStreamPrefetcher(device=x.device) if kv_storage == "stream_cpu" else None
        layer_outs: list[torch.Tensor] = []
        with track_saved_activation_bytes(exclude_params=[blocks, lm_head], prefetcher=pref) as mem:
            h = x
            for l_idx, blk in enumerate(blocks):
                pos_q_l = cones[l_idx + 1] if l_idx + 1 < len(blocks) else pos_s
                if mode == "dense_kv_detach":
                    h = blk(h, pos_u=cones[l_idx], mode="dense_kv_detach")
                else:
                    h = blk(
                        h,
                        pos_u=cones[l_idx],
                        pos_q=pos_q_l,
                        mode="cdwb_packed",
                        kv_storage=kv_storage,
                        backend="ref",
                        prefetcher=pref,
                        u_checkpointing=u_ckpt,
                    )
                h.retain_grad()
                layer_outs.append(h)
            loss = cdwb_selective_ce_loss(h, lm_head.weight, targets, pos_s)
        loss.backward()
        grads = {
            f"blk{i}.{n}": p.grad.detach().clone()
            for i, blk in enumerate(blocks)
            for n, p in blk.named_parameters()
        }
        grads["lm_head"] = lm_head.weight.grad.detach().clone()
        h_grads = [t.grad.detach().clone() for t in layer_outs]
        return h.detach().clone(), loss.item(), x.grad.detach().clone(), grads, h_grads, mem, pref

    h_ref, loss_ref, xg_ref, grads_ref, _, _, _ = _run_nested("dense_kv_detach")
    h_pk, loss_pk, xg_pk, grads_pk, hg_pk, _, _ = _run_nested("cdwb_packed", kv_storage="exact", u_ckpt=False)
    h_us, loss_us, xg_us, grads_us, hg_us, mem_nested_us, pref_us = _run_nested(
        "cdwb_packed", kv_storage="stream_cpu", u_ckpt=True
    )

    for h_g, loss_g, xg_g, g_dict, hg_list in (
        (h_pk, loss_pk, xg_pk, grads_pk, hg_pk),
        (h_us, loss_us, xg_us, grads_us, hg_us),
    ):
        torch.testing.assert_close(h_g, h_ref, atol=1e-5, rtol=1e-5)
        assert abs(loss_g - loss_ref) < 1e-6
        torch.testing.assert_close(xg_g, xg_ref, atol=1e-4, rtol=1e-4)
        mask0 = torch.zeros(seq_len, dtype=torch.bool)
        mask0[u0] = True
        assert xg_g[:, ~mask0, :].abs().max().item() == 0.0
        for l_idx, hg in enumerate(hg_list):
            next_u = cones[l_idx + 1] if l_idx + 1 < len(cones) else pos_s
            m_next = torch.zeros(seq_len, dtype=torch.bool)
            m_next[next_u] = True
            assert hg[:, ~m_next, :].abs().max().item() == 0.0
        for name in grads_ref:
            torch.testing.assert_close(g_dict[name], grads_ref[name], atol=1e-4, rtol=1e-4)

    assert pref_us is not None and pref_us.num_offloads == 3 and pref_us.current_host_bytes == 0

    # Compare saved device bytes against uniform U (same average active token count).
    avg_m = int(round(sum(u.numel() for u in cones) / len(cones)))
    u_unif = torch.unique(torch.cat([pos_s, torch.linspace(0, seq_len - 1, steps=avg_m).long()]), sorted=True)[:avg_m]
    for p in list(blocks.parameters()) + list(lm_head.parameters()):
        p.grad = None
    x_u = x_init.clone().requires_grad_(True)
    pref_unif = CDWBStreamPrefetcher(device=x_u.device)
    with track_saved_activation_bytes(exclude_params=[blocks, lm_head], prefetcher=pref_unif) as mem_unif_us:
        hu = x_u
        for blk in blocks:
            hu = blk(
                hu, pos_u=u_unif, mode="cdwb_packed", kv_storage="stream_cpu",
                backend="ref", prefetcher=pref_unif, u_checkpointing=True,
            )
        loss_u = cdwb_selective_ce_loss(hu, lm_head.weight, targets, pos_s)
    loss_u.backward()
    assert mem_nested_us.device_bytes < mem_unif_us.device_bytes

    # Non-subset pos_q must raise ValueError
    with pytest.raises(ValueError, match="subset"):
        blocks[0](
            x_init.clone().requires_grad_(True),
            pos_u=torch.tensor([0, 5, 10], dtype=torch.long),
            pos_q=torch.tensor([0, 7], dtype=torch.long),
            mode="cdwb_packed",
            u_checkpointing=True,
        )


@pytest.mark.parametrize("compute_in_float32", [False, True])
@pytest.mark.parametrize("enabled", [True, False])
def test_packed_lora_linear_parity_and_memory(compute_in_float32: bool, enabled: bool) -> None:
    """`cdwb_packed_lora_linear` must match `LoRALinear` under FP32, AMP BF16, and
    `track_saved_activation_bytes` (whose `pack_hook` detaches saved tensors).
    """
    from cdwb.lora import LoRALinear
    from cdwb.packed_ops import cdwb_packed_lora_linear

    torch.manual_seed(202)
    bsz, seq_len, d_in, d_out, rank = 1, 64, 32, 48, 4
    pos_u = torch.tensor([0, 5, 17, 32, 48, 63], dtype=torch.long)

    base = nn.Linear(d_in, d_out, bias=True)
    lora_mod = LoRALinear(base, rank=rank, alpha=8.0, seed=1, compute_in_float32=compute_in_float32)
    lora_mod.enabled = enabled
    with torch.no_grad():
        lora_mod.lora_B.normal_(0.0, 0.1)

    x0 = torch.randn(bsz, seq_len, d_in)
    dy = torch.zeros(bsz, seq_len, d_out)
    dy[:, pos_u, :] = torch.randn(bsz, pos_u.numel(), d_out)

    # Dense reference
    x_ref = x0.clone().requires_grad_(True)
    lora_mod.zero_grad(set_to_none=True)
    with track_saved_activation_bytes(exclude_params=lora_mod) as mem_dense:
        y_ref = lora_mod(x_ref)
    (y_ref * dy).sum().backward()
    gx_ref = x_ref.grad.detach().clone()
    ga_ref = None if lora_mod.lora_A.grad is None else lora_mod.lora_A.grad.detach().clone()
    gb_ref = None if lora_mod.lora_B.grad is None else lora_mod.lora_B.grad.detach().clone()

    # Packed LoRA under track_saved_activation_bytes (verifies pack_hook().detach() safety).
    x_pk = x0.clone().requires_grad_(True)
    lora_mod.zero_grad(set_to_none=True)
    with track_saved_activation_bytes(exclude_params=lora_mod) as mem_pk:
        y_pk = cdwb_packed_lora_linear(
            x_pk,
            lora_mod.base.weight,
            lora_mod.base.bias,
            lora_mod.lora_A,
            lora_mod.lora_B,
            lora_mod.scaling,
            lora_mod.enabled,
            lora_mod.compute_in_float32,
            pos_u,
        )
    (y_pk * dy).sum().backward()

    torch.testing.assert_close(y_pk, y_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(x_pk.grad, gx_ref, atol=1e-5, rtol=1e-5)
    if enabled:
        torch.testing.assert_close(lora_mod.lora_A.grad, ga_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(lora_mod.lora_B.grad, gb_ref, atol=1e-5, rtol=1e-5)
        assert mem_pk.device_bytes < mem_dense.device_bytes / 3.0
    else:
        assert lora_mod.lora_A.grad is None and lora_mod.lora_B.grad is None


# ---------------------------------------------------------------------------
# 4. Regression tests: AMP, validation, prefetcher handles, ignore_index, storage views
# ---------------------------------------------------------------------------


def test_packed_ops_amp_bf16_with_fp32_master_weights() -> None:
    """FP32 master weights under BF16 autocast with backward outside autocast must succeed."""
    torch.manual_seed(17)
    bsz, seq_len, d_model, d_ff = 1, 32, 32, 64
    pos_u = torch.tensor([0, 5, 12, 19, 31], dtype=torch.long)

    # Direct packed linear & SwiGLU produce BF16 outputs under autocast and FP32 grads in backward
    x_lin = torch.randn(bsz, seq_len, d_model, requires_grad=True)
    w_lin = torch.randn(d_model, d_model, requires_grad=True)
    b_lin = torch.randn(d_model, requires_grad=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_lin = cdwb_packed_linear(x_lin, w_lin, b_lin, pos_u)
    assert y_lin.dtype == torch.bfloat16
    y_lin[:, pos_u, :].sum().backward()
    assert x_lin.grad.dtype == torch.float32 and w_lin.grad.dtype == torch.float32 and b_lin.grad.dtype == torch.float32

    x_mlp = torch.randn(bsz, seq_len, d_model, requires_grad=True)
    wg = torch.randn(d_ff, d_model, requires_grad=True)
    wu = torch.randn(d_ff, d_model, requires_grad=True)
    wd = torch.randn(d_model, d_ff, requires_grad=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_mlp = cdwb_packed_swiglu(x_mlp, wg, wu, wd, pos_u)
    assert y_mlp.dtype == torch.bfloat16
    y_mlp[:, pos_u, :].sum().backward()
    assert wg.grad.dtype == torch.float32 and wu.grad.dtype == torch.float32 and wd.grad.dtype == torch.float32

    # Full CDWBDecoderBlock under BF16 autocast
    blk = CDWBDecoderBlock(hidden_size=d_model, num_heads=4, num_kv_heads=2, intermediate_size=d_ff)
    x = torch.randn(bsz, seq_len, d_model, requires_grad=True)
    dy = torch.zeros_like(x)
    dy[:, pos_u, :] = torch.randn(bsz, pos_u.numel(), d_model)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        y = blk(x, pos_u=pos_u, mode="cdwb_packed", kv_storage="exact", backend="ref")

    (y * dy.to(y.dtype)).sum().backward()
    assert x.grad is not None and x.grad.dtype == torch.float32
    for name, p in blk.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert p.grad.dtype == torch.float32
        assert torch.isfinite(p.grad).all()


def test_packed_swiglu_and_rmsnorm_honor_frozen_weights() -> None:
    torch.manual_seed(18)
    bsz, seq_len, d_model, d_ff = 1, 24, 16, 32
    pos_u = torch.tensor([0, 4, 11, 23], dtype=torch.long)
    x0 = torch.randn(bsz, seq_len, d_model)
    wg = torch.randn(d_ff, d_model) * 0.1
    wu = torch.randn(d_ff, d_model) * 0.1
    wd = torch.randn(d_model, d_ff) * 0.1
    dy = torch.zeros(bsz, seq_len, d_model)
    dy[:, pos_u, :] = torch.randn(bsz, pos_u.numel(), d_model)

    # Frozen weights: only x requires grad
    x_ref = x0.clone().requires_grad_(True)
    y_ref = F.linear(F.silu(F.linear(x_ref, wg)) * F.linear(x_ref, wu), wd)
    (y_ref * dy).sum().backward()

    x_pk = x0.clone().requires_grad_(True)
    y_pk = cdwb_packed_swiglu(x_pk, wg, wu, wd, pos_u)
    (y_pk * dy).sum().backward()

    torch.testing.assert_close(x_pk.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert wg.grad is None and wu.grad is None and wd.grad is None


def test_selective_ce_loss_handles_ignore_index_correctly() -> None:
    torch.manual_seed(19)
    bsz, seq_len, hidden, vocab = 1, 16, 24, 32
    h = torch.randn(bsz, seq_len, hidden, requires_grad=True)
    w = torch.randn(vocab, hidden) * 0.1
    pos_s = torch.tensor([2, 5, 9, 14], dtype=torch.long)
    targets = torch.randint(0, vocab, (bsz, seq_len))
    targets[0, 5] = -100
    targets[0, 14] = -100

    loss_got = cdwb_selective_ce_loss(h, w, targets, pos_s, ignore_index=-100)
    logits_s = F.linear(h.index_select(1, pos_s), w).float()
    loss_ref = F.cross_entropy(logits_s.reshape(-1, vocab), targets.index_select(1, pos_s).reshape(-1), ignore_index=-100)
    torch.testing.assert_close(loss_got, loss_ref, atol=1e-6, rtol=1e-6)


def test_kernel_input_validation_and_rectangular_rejection() -> None:
    q = torch.randn(1, 3, 16, 8)
    k = torch.randn(1, 2, 16, 8)
    v = torch.randn(1, 2, 16, 8)
    pos = torch.tensor([0, 4, 8], dtype=torch.long)

    # Non-divisible GQA heads rejected
    with pytest.raises(ValueError, match="multiple"):
        cdwb_harvest_anchors(q.index_select(2, pos), k, pos, backend="ref")

    # Out-of-bounds query_pos rejected
    q4 = torch.randn(1, 4, 16, 8)
    with pytest.raises(ValueError, match="out of bounds"):
        cdwb_harvest_anchors(q4[:, :, :2, :], k, torch.tensor([0, 99]), backend="ref")

    # Rectangular / KV-cached attention rejected
    q_rect = torch.randn(1, 4, 4, 8, requires_grad=True)
    k_rect = torch.randn(1, 2, 10, 8, requires_grad=True)
    v_rect = torch.randn(1, 2, 10, 8, requires_grad=True)
    with pytest.raises(ValueError, match="square"):
        cdwb_sparse_kv_attention(q_rect, k_rect, v_rect, torch.tensor([0, 2]), backend="ref")


def test_stream_prefetcher_multi_forward_and_retain_graph_error() -> None:
    from cdwb.kernels import CDWBStreamPrefetcher

    torch.manual_seed(20)
    pref = CDWBStreamPrefetcher(device=torch.device("cpu"))
    pos_u = torch.tensor([0, 3, 7, 15], dtype=torch.long)

    q1 = torch.randn(1, 4, 16, 8, requires_grad=True)
    k1 = torch.randn(1, 2, 16, 8, requires_grad=True)
    v1 = torch.randn(1, 2, 16, 8, requires_grad=True)
    q2 = torch.randn(1, 4, 16, 8, requires_grad=True)
    k2 = torch.randn(1, 2, 16, 8, requires_grad=True)
    v2 = torch.randn(1, 2, 16, 8, requires_grad=True)

    # Two forwards before backward must not overwrite each other
    o1 = cdwb_sparse_kv_attention(q1, k1, v1, pos_u, kv_storage="stream_cpu", backend="ref", prefetcher=pref)
    o2 = cdwb_sparse_kv_attention(q2, k2, v2, pos_u, kv_storage="stream_cpu", backend="ref", prefetcher=pref)
    assert pref.num_offloads == 2
    assert pref.current_host_bytes > 0

    (o1[:, :, pos_u, :].sum() + o2[:, :, pos_u, :].sum()).backward()
    assert pref.current_host_bytes == 0
    assert len(pref._order) == 0

    # retain_graph=True second backward raises explicit RuntimeError
    pref2 = CDWBStreamPrefetcher(device=torch.device("cpu"))
    q3 = torch.randn(1, 4, 16, 8, requires_grad=True)
    k3 = torch.randn(1, 2, 16, 8, requires_grad=True)
    v3 = torch.randn(1, 2, 16, 8, requires_grad=True)
    o3 = cdwb_sparse_kv_attention(q3, k3, v3, pos_u, kv_storage="stream_cpu", backend="ref", prefetcher=pref2)
    loss3 = o3[:, :, pos_u, :].sum()
    loss3.backward(retain_graph=True)
    with pytest.raises(RuntimeError, match="already consumed"):
        loss3.backward()


def test_storage_accounting_views_and_type_hints() -> None:
    import typing

    hints = typing.get_type_hints(CDWBDecoderBlock.forward)
    assert "mode" in hints

    # A 1-element view of a 1024-float (4096-byte) tensor must report full underlying storage
    base = torch.randn(1024, requires_grad=True)
    with track_saved_activation_bytes() as mem:
        y = (base[:1] * base[:1]).sum()
    assert mem.device_bytes >= 4096
    y.backward()


def test_amp_attention_lse_and_harvest_numerical_parity() -> None:
    """Autocast must not round LSE matmuls in attention forward or overflow FP16 anchor harvest."""
    # Exact 1-token BF16 autocast case: Q=K=10, V=1 -> forward=1, dV must be exactly 1.0
    q = torch.full((1, 1, 1, 8), 10.0, dtype=torch.bfloat16, requires_grad=True)
    k = q.detach().clone().requires_grad_()
    v = torch.ones_like(q, requires_grad=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        o = cdwb_sparse_kv_attention(q, k, v, torch.tensor([0]), backend="ref")
    o.float().sum().backward()
    torch.testing.assert_close(o.float(), torch.ones_like(o, dtype=torch.float32), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(v.grad.float(), torch.ones_like(v, dtype=torch.float32), atol=1e-3, rtol=1e-3)

    # Multi-token BF16 autocast numerical parity against dense SDPA (all tokens active)
    torch.manual_seed(23)
    bsz, h_q, h_kv, seq_len, d = 1, 4, 2, 16, 16
    pos_all = torch.arange(seq_len, dtype=torch.long)
    q0 = torch.randn(bsz, h_q, seq_len, d) * 1.5
    k0 = torch.randn(bsz, h_kv, seq_len, d) * 1.5
    v0 = torch.randn(bsz, h_kv, seq_len, d)
    do = torch.randn(bsz, h_q, seq_len, d)

    q_ref, k_ref, v_ref = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        o_ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, is_causal=True, enable_gqa=True)
    (o_ref.float() * do).sum().backward()

    q_cd, k_cd, v_cd = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        o_cd = cdwb_sparse_kv_attention(q_cd, k_cd, v_cd, pos_all, kv_storage="exact", backend="ref")
    (o_cd.float() * do).sum().backward()

    torch.testing.assert_close(o_cd.float(), o_ref.float(), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(q_cd.grad, q_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_cd.grad, k_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(v_cd.grad, v_ref.grad, atol=2e-2, rtol=2e-2)

    # FP16 reference anchor harvesting under autocast must not overflow -1e9 mask
    q16 = torch.randn(1, 2, 4, 8, dtype=torch.float16)
    k16 = torch.randn(1, 2, 16, 8, dtype=torch.float16)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        mass = cdwb_harvest_anchors(q16, k16, torch.tensor([2, 5, 10, 15]), backend="ref")
    assert torch.isfinite(mass).all()
    torch.testing.assert_close(mass.sum(), torch.tensor(4.0), atol=1e-2, rtol=1e-2)


def test_stream_prefetcher_bounded_residency_gc_lease_and_nograd() -> None:
    import gc
    from cdwb.kernels import CDWBStreamPrefetcher

    # Interleaved consumption must cap speculative prefetched residency to max_prefetched (default 1)
    pref = CDWBStreamPrefetcher(device=torch.device("cpu"))
    handles = [pref.offload(torch.ones(1, 1, 10, 8), torch.ones(1, 1, 10, 8)) for _ in range(10)]
    for h in handles[::-2]:
        pref.fetch(h)
        assert len(pref._prefetched) <= pref.max_prefetched

    # no_grad forward skips offloading completely
    pref_ng = CDWBStreamPrefetcher(device=torch.device("cpu"))
    pos_u = torch.tensor([0, 3, 7], dtype=torch.long)
    q = torch.randn(1, 2, 12, 8)
    k = torch.randn(1, 2, 12, 8)
    v = torch.randn(1, 2, 12, 8)
    with torch.no_grad():
        _ = cdwb_sparse_kv_attention(q, k, v, pos_u, kv_storage="stream_cpu", backend="ref", prefetcher=pref_ng)
    assert pref_ng.num_offloads == 0
    assert pref_ng.current_host_bytes == 0

    # Abandoned autograd graph releases offload buffers automatically via OffloadLease
    pref_ab = CDWBStreamPrefetcher(device=torch.device("cpu"))
    qa = torch.randn(1, 2, 12, 8, requires_grad=True)
    ka = torch.randn(1, 2, 12, 8, requires_grad=True)
    va = torch.randn(1, 2, 12, 8, requires_grad=True)
    out = cdwb_sparse_kv_attention(qa, ka, va, pos_u, kv_storage="stream_cpu", backend="ref", prefetcher=pref_ab)
    assert pref_ab.num_offloads == 1 and pref_ab.current_host_bytes > 0
    del out
    gc.collect()
    assert pref_ab.current_host_bytes == 0
    assert len(pref_ab._offloaded) == 0


# ---------------------------------------------------------------------------
# 5. CUDA + Triton parity tests (auto-run on H100/A100, skipped on CPU/macOS)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (TRITON_AVAILABLE and torch.cuda.is_available()),
    reason="Triton parity test requires CUDA + triton",
)
@pytest.mark.parametrize(
    "dtype,head_dim,seq_len,stride,tol",
    [
        (torch.bfloat16, 64, 512, 5, 5e-2),   # multi-tile M=103 > 64, T=512 > 128
        (torch.float32, 64, 300, 3, 1e-3),    # FP32 IEEE precision + multi-tile M=100
        (torch.bfloat16, 8, 160, 2, 5e-2),    # small head_dim < 16 (clamped BLOCK_D=16)
    ],
)
def test_triton_kernels_match_reference_on_cuda(
    dtype: torch.dtype, head_dim: int, seq_len: int, stride: int, tol: float
) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    bsz, h_q, h_kv = 2, 8, 2
    sm_scale = 1.0 / math.sqrt(head_dim)
    pos_u = torch.arange(0, seq_len, stride, device=device, dtype=torch.long)

    q = torch.randn(bsz, h_q, seq_len, head_dim, device=device, dtype=dtype)
    k = torch.randn(bsz, h_kv, seq_len, head_dim, device=device, dtype=dtype)
    v = torch.randn(bsz, h_kv, seq_len, head_dim, device=device, dtype=dtype)

    q_u = q.index_select(2, pos_u)
    k_u = k.index_select(2, pos_u)
    v_u = v.index_select(2, pos_u)
    lse_ref = compute_causal_lse(q_u, k, pos_u, sm_scale=sm_scale, backend="ref")
    lse_u = compute_causal_lse(q_u, k, pos_u, sm_scale=sm_scale, backend="triton")
    torch.testing.assert_close(lse_u, lse_ref, atol=tol, rtol=tol)

    # Unweighted and weighted harvest_anchors
    m_ref = cdwb_harvest_anchors(q_u, k, pos_u, lse=lse_u, sm_scale=sm_scale, backend="ref")
    m_tri = cdwb_harvest_anchors(q_u, k, pos_u, lse=lse_u, sm_scale=sm_scale, backend="triton")
    torch.testing.assert_close(m_tri, m_ref, atol=tol, rtol=tol)

    qw = torch.rand(pos_u.numel(), device=device, dtype=torch.float32)
    mw_ref = cdwb_harvest_anchors(q_u, k, pos_u, lse=lse_u, sm_scale=sm_scale, query_weights=qw, backend="ref")
    mw_tri = cdwb_harvest_anchors(q_u, k, pos_u, lse=lse_u, sm_scale=sm_scale, query_weights=qw, backend="triton")
    torch.testing.assert_close(mw_tri, mw_ref, atol=tol, rtol=tol)

    o_all = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=sm_scale, enable_gqa=True)
    o_u = o_all.index_select(2, pos_u)
    do_u = torch.randn_like(o_u)

    dq_ref = cdwb_flash_bwd_dq(q_u, k, v, o_u, do_u, lse_u, pos_u, sm_scale=sm_scale, backend="ref")
    dq_tri = cdwb_flash_bwd_dq(q_u, k, v, o_u, do_u, lse_u, pos_u, sm_scale=sm_scale, backend="triton")
    torch.testing.assert_close(dq_tri, dq_ref, atol=tol, rtol=tol)

    dk_ref, dv_ref = cdwb_flash_bwd_dkv(q_u, k_u, v_u, o_u, do_u, lse_u, sm_scale=sm_scale, backend="ref")
    dk_tri, dv_tri = cdwb_flash_bwd_dkv(q_u, k_u, v_u, o_u, do_u, lse_u, sm_scale=sm_scale, backend="triton")
    torch.testing.assert_close(dk_tri, dk_ref, atol=tol, rtol=tol)
    torch.testing.assert_close(dv_tri, dv_ref, atol=tol, rtol=tol)

    # End-to-end autograd path with requires_grad=True inputs must dispatch to Triton inside Function.forward
    q_req = q.detach().clone().requires_grad_(True)
    k_req = k.detach().clone().requires_grad_(True)
    v_req = v.detach().clone().requires_grad_(True)
    o_tri_ag = cdwb_sparse_kv_attention(
        q_req, k_req, v_req, pos_u, sm_scale=sm_scale, kv_storage="exact", backend="triton"
    )
    (o_tri_ag.index_select(2, pos_u) * do_u).sum().backward()
    torch.testing.assert_close(o_tri_ag.index_select(2, pos_u), o_u, atol=tol, rtol=tol)
    torch.testing.assert_close(q_req.grad.index_select(2, pos_u), dq_tri, atol=tol, rtol=tol)
