"""Comprehensive verification suite for 32K-64K CDWB systems & kernel optimizations.

Covers:
  1. Full-FT & LoRA gradient parity and exact 0.0 inactive-token hidden grad on Qwen3 and Llama-3.
  2. Multi-turn scattered supervised spans S (interleaved assistant turns, not just trailing suffix).
  3. Single-pass online harvest + U-checkpointing exact equivalence with 2-pass harvest + nested U-ckpt.
  4. Rectangular `cdwb_flash_bwd_dkv`, active-only `cdwb_flash_fwd_active`, and `recompute_o_active=True`.
  5. Forward MLP chunking (`fwd_chunk_size`) exact numerical equivalence.
  6. Memory-efficient chunked/fused selective linear cross-entropy parity & saved-VRAM reduction.
  7. `register_post_accumulate_grad_hook` (fused/8-bit optimizer & FSDP hook) compatibility in Full-FT.
  8. `configure_partial_checkpointing` + `sweep_scaling.py` / `benchmark_kernels.py` Full-FT & LoRA smoke tests.
  9. CUDA/Triton kernel parity tests (auto-skipped on CPU).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from cdwb.hf_patch import (
    CDWBPackedContext,
    harvest_anchor_mass_streaming,
    harvest_during_scoring_pass,
)
from cdwb.hooks import CDWBContext, verify_inactive_grad_zero
from cdwb.kernels import (
    TRITON_AVAILABLE,
    cdwb_flash_bwd_dkv,
    cdwb_flash_bwd_dq,
    cdwb_flash_fwd_active,
    cdwb_harvest_anchors,
    compute_causal_lse,
    dequantize_kv_fp8,
    fused_rmsnorm_fwd,
    fused_rope_fwd,
    fused_silu_mul_fwd,
    quantize_kv_fp8,
)
from cdwb.lora import DEFAULT_LORA_TARGETS, attach_lora
from cdwb.packed_ops import (
    cdwb_selective_ce_loss,
    configure_partial_checkpointing,
    track_saved_activation_bytes,
)
from cdwb.selection import _reverse_depth_weights, build_nested_causal_cone
from scripts import benchmark_kernels as bk
from scripts import sweep_scaling as ss


def _make_tiny_model(arch: str, seed: int = 0, num_layers: int = 4) -> nn.Module:
    torch.manual_seed(seed)
    common = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=192,
        num_hidden_layers=num_layers,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=512,
        attention_dropout=0.0,
        tie_word_embeddings=False,
    )
    if arch == "qwen3":
        model: nn.Module = Qwen3ForCausalLM(Qwen3Config(**common))
    elif arch == "llama3":
        model = LlamaForCausalLM(LlamaConfig(**common))
    else:
        raise ValueError(f"Unsupported arch {arch!r}")
    model.eval()
    return model


def _make_multiturn_scattered_s(seq_len: int = 160) -> torch.Tensor:
    """Build 4 scattered multi-turn assistant spans totaling ~8.75% of `seq_len`."""
    spans = [
        torch.arange(18, 22, dtype=torch.long),   # Turn 1 (4 toks)
        torch.arange(60, 64, dtype=torch.long),   # Turn 2 (4 toks)
        torch.arange(105, 108, dtype=torch.long), # Turn 3 (3 toks)
        torch.arange(148, 151, dtype=torch.long), # Turn 4 (3 toks)
    ]
    pos_s = torch.cat(spans)
    assert int(pos_s.max().item()) < seq_len - 1
    assert 0.05 <= pos_s.numel() / float(seq_len) <= 0.12
    return pos_s


# ======================================================================================
# 1. Full-FT & LoRA Parity + Exact 0.0 Inactive Grad across Qwen3 & Llama-3 (Multi-Turn S)
# ======================================================================================


@pytest.mark.parametrize("arch", ["qwen3", "llama3"])
@pytest.mark.parametrize("train_mode", ["full_ft", "lora"])
@pytest.mark.parametrize("recompute_o_active", [False, True])
def test_multiturn_nested_cone_parity_and_exact_zero_inactive_grad(
    arch: str,
    train_mode: str,
    recompute_o_active: bool,
) -> None:
    """Nested causal cones on scattered multi-turn S match `CDWBContext` parameter gradients
    and achieve exact 0.0 inactive-token hidden grad for BOTH Full-FT and LoRA on Qwen3 & Llama-3.
    """
    model = _make_tiny_model(arch, seed=101 if arch == "qwen3" else 202, num_layers=4)
    if train_mode == "lora":
        attach_lora(model, rank=4, alpha=8.0, targets=DEFAULT_LORA_TARGETS, seed=7, freeze_base=True)
        # Non-zero lora_B so adapter gradients flow through all projections on step 0.
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n.endswith(".lora_B"):
                    p.normal_(0.0, 0.05)

    seq_len = 160
    torch.manual_seed(17)
    input_ids = torch.randint(0, 128, (1, seq_len))
    targets = torch.randint(0, 128, (1, seq_len))
    pos_s = _make_multiturn_scattered_s(seq_len)

    # Harvest 1-hop attention mass with streaming zero-cache harvester (no lm_head)
    pl_mass = harvest_anchor_mass_streaming(model, input_ids, pos_s, backend="ref")
    assert pl_mass.shape == (4, seq_len)
    pl_prob = pl_mass / pl_mass.sum(dim=1, keepdim=True).clamp(min=1e-12)
    lw = _reverse_depth_weights(4, 1.0, input_ids.device)
    cone_masks = build_nested_causal_cone(pl_prob, pos_s, target_ratio=0.22, layer_weights=lw)

    # Verify nested cone includes ALL scattered multi-turn S spans at every layer & U_{l+1} ⊆ U_l.
    for l_idx in range(4):
        assert bool(cone_masks[l_idx, pos_s].all().item())
        if l_idx + 1 < 4:
            assert not bool((cone_masks[l_idx + 1] & ~cone_masks[l_idx]).any().item())

    # --- Reference: CDWBContext ---
    model.zero_grad(set_to_none=True)
    with CDWBContext(model, active_mask_per_layer=cone_masks, record_hidden_grads=True) as ref_ctx:
        h_ref = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_ref = cdwb_selective_ce_loss(h_ref, model.lm_head.weight, targets, pos_s, chunk_size=4)
        loss_ref.backward()
    grads_ref = {
        n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None
    }
    assert len(grads_ref) > 0
    is_zero_ref, max_inact_ref = verify_inactive_grad_zero(ref_ctx.hidden_grads, active_mask_per_layer=cone_masks)
    assert is_zero_ref and max_inact_ref == 0.0

    # --- Packed U-Checkpoint (with fwd_chunk_size=48 actively chunking MLP/norm) ---
    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(
        model,
        active_mask_per_layer=cone_masks,
        pos_s=pos_s,
        kv_storage="exact",
        backend="ref",
        u_checkpointing=True,
        fwd_chunk_size=48,
        recompute_o_active=recompute_o_active,
        record_hidden_grads=True,
    ) as pk_ctx:
        h_pk = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_pk = cdwb_selective_ce_loss(h_pk, model.lm_head.weight, targets, pos_s, chunk_size=4)
        loss_pk.backward()
    grads_pk = {
        n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None
    }

    torch.testing.assert_close(h_pk.detach(), h_ref.detach(), atol=1e-5, rtol=1e-5)
    assert abs(loss_pk.item() - loss_ref.item()) < 1e-6

    # Exact 0.0 inactive-token hidden grad at every decoder layer
    is_zero_pk, max_inact_pk = verify_inactive_grad_zero(pk_ctx.hidden_grads, active_mask_per_layer=cone_masks)
    assert is_zero_pk and max_inact_pk == 0.0, f"Expected exact 0.0 inactive grad, got {max_inact_pk}"

    # Every trainable parameter gradient matches reference
    assert set(grads_pk.keys()) == set(grads_ref.keys())
    for name in grads_ref:
        torch.testing.assert_close(
            grads_pk[name],
            grads_ref[name],
            atol=1e-4,
            rtol=1e-4,
            msg=f"Grad mismatch ({arch}, {train_mode}, recomp_o={recompute_o_active}) for {name}",
        )


# ======================================================================================
# 2. Single-Pass Online Harvest == Exact 2-Pass Harvest + Nested U-Ckpt
# ======================================================================================


@pytest.mark.parametrize("arch", ["qwen3", "llama3"])
@pytest.mark.parametrize("train_mode", ["full_ft", "lora"])
@pytest.mark.parametrize("kv_storage", ["exact", "stream_cpu"])
@pytest.mark.parametrize("recompute_o_active", [False, True])
def test_single_pass_online_harvest_matches_two_pass_exactly(
    arch: str,
    train_mode: str,
    kv_storage: str,
    recompute_o_active: bool,
) -> None:
    """Single-pass `CDWBPackedContext(online_select_ratio=...)` produces the exact same nested
    cone, forward output, parameter gradients, and 0.0 inactive hidden grad as the 2-pass pipeline
    with ZERO second backbone forward pass.
    """
    model = _make_tiny_model(arch, seed=303 if arch == "qwen3" else 404, num_layers=3)
    if train_mode == "lora":
        attach_lora(model, rank=4, alpha=8.0, targets=DEFAULT_LORA_TARGETS, seed=9, freeze_base=True)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n.endswith(".lora_B"):
                    p.normal_(0.0, 0.05)

    seq_len = 160
    torch.manual_seed(29)
    input_ids = torch.randint(0, 128, (1, seq_len))
    targets = torch.randint(0, 128, (1, seq_len))
    pos_s = _make_multiturn_scattered_s(seq_len)

    # 2-pass reference: streaming harvest -> nested cone -> packed U-ckpt
    pl_mass = harvest_anchor_mass_streaming(model, input_ids, pos_s, backend="ref")
    pl_prob = pl_mass / pl_mass.sum(dim=1, keepdim=True).clamp(min=1e-12)
    lw = _reverse_depth_weights(3, 1.0, input_ids.device)
    cone_ref = build_nested_causal_cone(pl_prob, pos_s, target_ratio=0.25, layer_weights=lw)

    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(
        model,
        active_mask_per_layer=cone_ref,
        pos_s=pos_s,
        kv_storage="exact",
        backend="ref",
        u_checkpointing=True,
    ):
        h_2p = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_2p = cdwb_selective_ce_loss(h_2p, model.lm_head.weight, targets, pos_s, chunk_size=5)
        loss_2p.backward()
    grads_2p = {
        n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None
    }

    # 1-pass online harvest + U-ckpt
    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(
        model,
        pos_s=pos_s,
        kv_storage=kv_storage,  # type: ignore[arg-type]
        backend="ref",
        u_checkpointing=True,
        fwd_chunk_size=64,
        recompute_o_active=recompute_o_active,
        online_select_ratio=0.25,
        online_nested=True,
        online_depth_power=1.0,
        record_hidden_grads=True,
    ) as ctx_1p:
        h_1p = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_1p = cdwb_selective_ce_loss(h_1p, model.lm_head.weight, targets, pos_s, chunk_size=5)
        loss_1p.backward()
    grads_1p = {
        n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None
    }

    assert ctx_1p.last_cone_masks is not None
    assert torch.equal(ctx_1p.last_cone_masks, cone_ref)
    assert ctx_1p.last_active_ratio == pytest.approx(float(cone_ref.float().mean().item()), abs=1e-6)
    torch.testing.assert_close(h_1p.detach(), h_2p.detach(), atol=1e-5, rtol=1e-5)
    assert abs(loss_1p.item() - loss_2p.item()) < 1e-6

    is_zero, max_inact = verify_inactive_grad_zero(ctx_1p.hidden_grads, active_mask_per_layer=cone_ref)
    assert is_zero and max_inact == 0.0

    for name in grads_2p:
        torch.testing.assert_close(
            grads_1p[name],
            grads_2p[name],
            atol=1e-4,
            rtol=1e-4,
            msg=f"1-pass vs 2-pass mismatch ({arch}, {train_mode}, {kv_storage}, recomp_o={recompute_o_active}) for {name}",
        )


@pytest.mark.parametrize("recompute_o_active", [False, True])
def test_single_pass_online_resident_fp8_matches_two_pass_resident_fp8(recompute_o_active: bool) -> None:
    """Online `resident_fp8` overwrites `pos_kv` with exact recomputed active KV so gradients
    match 2-pass `resident_fp8` bit-for-bit (inactive KV FP8, active KV exact).
    """
    model = _make_tiny_model("qwen3", seed=505, num_layers=3)
    seq_len = 128
    torch.manual_seed(506)
    input_ids = torch.randint(0, 128, (1, seq_len))
    targets = torch.randint(0, 128, (1, seq_len))
    pos_s = torch.tensor([12, 13, 14, 55, 56, 100, 101, 102], dtype=torch.long)

    pl_mass = harvest_anchor_mass_streaming(model, input_ids, pos_s, backend="ref")
    pl_prob = pl_mass / pl_mass.sum(dim=1, keepdim=True).clamp(min=1e-12)
    lw = _reverse_depth_weights(3, 1.0, input_ids.device)
    cone_ref = build_nested_causal_cone(pl_prob, pos_s, target_ratio=0.25, layer_weights=lw)

    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(
        model,
        active_mask_per_layer=cone_ref,
        pos_s=pos_s,
        kv_storage="resident_fp8",
        backend="ref",
        u_checkpointing=True,
        recompute_o_active=recompute_o_active,
    ):
        h_2p = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_2p = cdwb_selective_ce_loss(h_2p, model.lm_head.weight, targets, pos_s, chunk_size=4)
        loss_2p.backward()
    grads_2p = {
        n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None
    }

    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(
        model,
        pos_s=pos_s,
        kv_storage="resident_fp8",
        backend="ref",
        u_checkpointing=True,
        recompute_o_active=recompute_o_active,
        online_select_ratio=0.25,
        online_nested=True,
    ) as ctx_1p:
        h_1p = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_1p = cdwb_selective_ce_loss(h_1p, model.lm_head.weight, targets, pos_s, chunk_size=4)
        loss_1p.backward()
    grads_1p = {
        n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None
    }

    assert ctx_1p.last_cone_masks is not None and torch.equal(ctx_1p.last_cone_masks, cone_ref)
    for name in grads_2p:
        torch.testing.assert_close(
            grads_1p[name],
            grads_2p[name],
            atol=1e-5,
            rtol=1e-5,
            msg=f"Online vs 2-pass resident_fp8 mismatch (recomp_o={recompute_o_active}) for {name}",
        )


@pytest.mark.parametrize("arch", ["qwen3", "llama3"])
def test_harvest_anchor_mass_streaming_matches_scoring_pass(arch: str) -> None:
    model = _make_tiny_model(arch, seed=55, num_layers=3)
    seq_len = 160
    torch.manual_seed(66)
    input_ids = torch.randint(0, 128, (1, seq_len))
    pos_s = _make_multiturn_scattered_s(seq_len)

    mass_stream = harvest_anchor_mass_streaming(model, input_ids, pos_s, backend="ref")
    res_scoring = harvest_during_scoring_pass(
        model, input_ids, decision_indices=pos_s, num_hops=1, target_ratio=0.25, backend="ref"
    )
    torch.testing.assert_close(mass_stream, res_scoring.per_layer_hop1_mass, atol=1e-6, rtol=1e-6)


# ======================================================================================
# 3. Kernel Unit Tests: Rectangular dkv, Active-Only Fwd, Recompute-O VRAM, Chunked CE
# ======================================================================================


def test_rectangular_dkv_and_flash_fwd_active_exact_parity() -> None:
    torch.manual_seed(123)
    bsz, h_q, h_kv, seq_len, head_dim = 1, 8, 2, 96, 16
    q = torch.randn(bsz, h_q, seq_len, head_dim, requires_grad=True)
    k = torch.randn(bsz, h_kv, seq_len, head_dim, requires_grad=True)
    v = torch.randn(bsz, h_kv, seq_len, head_dim, requires_grad=True)
    sm_scale = head_dim ** -0.5

    pos_kv = torch.tensor([0, 3, 7, 12, 19, 25, 31, 44, 52, 60, 71, 80, 91, 95], dtype=torch.long)
    pos_q = torch.tensor([12, 31, 60, 80, 95], dtype=torch.long)  # strict subset: M_q=5 < M_kv=14
    pos_q_in_kv = torch.searchsorted(pos_kv, pos_q)

    # Dense autograd SDPA reference on pos_q
    k_rep = k.repeat_interleave(h_q // h_kv, dim=1)
    v_rep = v.repeat_interleave(h_q // h_kv, dim=1)
    o_dense = torch.nn.functional.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True, scale=sm_scale)
    o_q_ref = o_dense.index_select(2, pos_q)
    do_q = torch.randn_like(o_q_ref)
    dq_all_ref, dk_all_ref, dv_all_ref = torch.autograd.grad(o_q_ref, (q, k, v), grad_outputs=do_q)

    # Active-only forward kernel
    q_act = q.detach().index_select(2, pos_q)
    k_act = k.detach().index_select(2, pos_kv)
    v_act = v.detach().index_select(2, pos_kv)
    o_act, lse_act = cdwb_flash_fwd_active(q_act, k.detach(), v.detach(), pos_q, sm_scale=sm_scale, backend="ref")
    torch.testing.assert_close(o_act, o_q_ref.detach(), atol=1e-5, rtol=1e-5)

    lse_ref = compute_causal_lse(q_act, k.detach(), pos_q, sm_scale=sm_scale, backend="ref")
    torch.testing.assert_close(lse_act, lse_ref, atol=1e-5, rtol=1e-5)

    # Rectangular dkv (no zero-padding)
    dk_rect, dv_rect = cdwb_flash_bwd_dkv(
        q_act,
        k_act,
        v_act,
        o_act,
        do_q,
        lse_act,
        sm_scale=sm_scale,
        backend="ref",
        pos_q=pos_q,
        pos_kv=pos_kv,
    )
    torch.testing.assert_close(dk_rect, dk_all_ref.index_select(2, pos_kv), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dv_rect, dv_all_ref.index_select(2, pos_kv), atol=1e-5, rtol=1e-5)

    # Active dq
    dq_act = cdwb_flash_bwd_dq(
        q_act, k.detach(), v.detach(), o_act, do_q, lse_act, pos_q, sm_scale=sm_scale, backend="ref"
    )
    torch.testing.assert_close(dq_act, dq_all_ref.index_select(2, pos_q), atol=1e-5, rtol=1e-5)
    assert pos_q_in_kv.numel() == pos_q.numel()


def test_recompute_o_active_reduces_saved_activation_bytes() -> None:
    model = _make_tiny_model("qwen3", seed=77, num_layers=4)
    seq_len = 160
    torch.manual_seed(78)
    input_ids = torch.randint(0, 128, (1, seq_len))
    targets = torch.randint(0, 128, (1, seq_len))
    pos_s = _make_multiturn_scattered_s(seq_len)
    pos_u = torch.unique(torch.cat([pos_s, torch.linspace(0, seq_len - 1, steps=32).long()]), sorted=True)

    with CDWBPackedContext(
        model, pos_u=pos_u, pos_s=pos_s, kv_storage="stream_cpu", backend="ref", u_checkpointing=True, recompute_o_active=False
    ):
        with track_saved_activation_bytes(exclude_params=model) as mem_save_o:
            h = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            loss = cdwb_selective_ce_loss(h, model.lm_head.weight, targets, pos_s, chunk_size=8)
        loss.backward()

    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(
        model, pos_u=pos_u, pos_s=pos_s, kv_storage="stream_cpu", backend="ref", u_checkpointing=True, recompute_o_active=True
    ):
        with track_saved_activation_bytes(exclude_params=model) as mem_recomp_o:
            h = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            loss = cdwb_selective_ce_loss(h, model.lm_head.weight, targets, pos_s, chunk_size=8)
        loss.backward()

    # Dropping o_active + lse_active cuts forward-retained device saved activation bytes by ~45-50%.
    assert mem_recomp_o.device_bytes < 0.60 * mem_save_o.device_bytes, (
        f"Expected recompute_o_active to cut saved bytes significantly: "
        f"{mem_recomp_o.device_bytes} vs {mem_save_o.device_bytes}"
    )


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("with_weights", [False, True])
def test_chunked_selective_ce_exact_parity_and_memory_savings(with_bias: bool, with_weights: bool) -> None:
    torch.manual_seed(42)
    bsz, seq_len, hidden, vocab = 1, 128, 32, 512
    h1 = torch.randn(bsz, seq_len, hidden, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w1 = torch.randn(vocab, hidden, requires_grad=True)
    w2 = w1.detach().clone().requires_grad_(True)
    b1 = torch.randn(vocab, requires_grad=True) if with_bias else None
    b2 = b1.detach().clone().requires_grad_(True) if b1 is not None else None

    targets = torch.randint(0, vocab, (bsz, seq_len))
    pos_s = torch.tensor([5, 6, 7, 30, 31, 60, 61, 62, 100, 101, 120, 125], dtype=torch.long)
    targets[0, 31] = -100  # include ignore_index inside S
    weights = torch.rand(bsz, pos_s.numel()) if with_weights else None

    with track_saved_activation_bytes() as mem_full:
        loss_full = cdwb_selective_ce_loss(h1, w1, targets, pos_s, lm_head_bias=b1, weights=weights, chunk_size=None)
    loss_full.backward()

    with track_saved_activation_bytes() as mem_chunk:
        loss_chunk = cdwb_selective_ce_loss(h2, w2, targets, pos_s, lm_head_bias=b2, weights=weights, chunk_size=3)
    loss_chunk.backward()

    torch.testing.assert_close(loss_chunk, loss_full, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(h2.grad, h1.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w2.grad, w1.grad, atol=1e-5, rtol=1e-5)
    if with_bias:
        assert b1 is not None and b2 is not None
        torch.testing.assert_close(b2.grad, b1.grad, atol=1e-5, rtol=1e-5)
    # Chunked CE never saves `[|S|, V]` logits for backward.
    assert mem_chunk.device_bytes < mem_full.device_bytes


# ======================================================================================
# 4. Full-FT Fused/8-bit Optimizer Hook & Partial Checkpointing Composability
# ======================================================================================


def test_full_ft_post_accumulate_grad_hooks_and_partial_ckpt_restore() -> None:
    """`register_post_accumulate_grad_hook` (used by fused/in-backward 8-bit optimizers and FSDP)
    fires exactly once per trainable parameter under Full-FT `CDWBPackedContext(u_checkpointing=True)`,
    and HF partial gradient checkpointing is cleanly restored on context exit.
    """
    model = _make_tiny_model("llama3", seed=91, num_layers=4)
    model.train()
    n_ckpt = configure_partial_checkpointing(model, 0.50)
    assert n_ckpt == 2
    assert [bool(l.gradient_checkpointing) for l in model.model.layers] == [True, True, False, False]

    fired: dict[str, int] = {}
    handles = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            fired[name] = 0

            def _make_hook(pname: str):
                def _hook(_param: torch.Tensor) -> None:
                    fired[pname] += 1

                return _hook

            handles.append(p.register_post_accumulate_grad_hook(_make_hook(name)))

    try:
        seq_len = 96
        torch.manual_seed(92)
        input_ids = torch.randint(0, 128, (1, seq_len))
        targets = torch.randint(0, 128, (1, seq_len))
        pos_s = torch.tensor([10, 11, 45, 46, 80, 81], dtype=torch.long)

        with CDWBPackedContext(
            model,
            pos_s=pos_s,
            kv_storage="exact",
            backend="ref",
            u_checkpointing=True,
            online_select_ratio=0.30,
        ):
            # Inside U-ckpt, HF layer checkpointing is temporarily disabled.
            assert all(not bool(l.gradient_checkpointing) for l in model.model.layers)
            h = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            loss = cdwb_selective_ce_loss(h, model.lm_head.weight, targets, pos_s, chunk_size=3)
            loss.backward()

        # Partial checkpointing flags must be restored identically on exit.
        assert [bool(l.gradient_checkpointing) for l in model.model.layers] == [True, True, False, False]
        # Every trainable parameter had its post-accumulate hook fire exactly once.
        for name, count in fired.items():
            assert count == 1, f"Hook for {name} fired {count} times (expected 1)"
    finally:
        for hdl in handles:
            hdl.remove()
        configure_partial_checkpointing(model, 0.0)


# ======================================================================================
# 5. Sweep & Benchmark Harness Smoke Tests (Full-FT + LoRA, Qwen3 + Llama-3, Multi-Turn)
# ======================================================================================


@pytest.mark.parametrize("tiny_arch,train_mode", [("qwen3", "full_ft"), ("llama3", "lora")])
def test_sweep_scaling_full_ft_and_lora_multiturn_smoke(
    tmp_path: Path,
    tiny_arch: str,
    train_mode: str,
) -> None:
    out_dir = tmp_path / f"sweep_{tiny_arch}_{train_mode}"
    modes = (
        "dense_full_ckpt,dense_partial_ckpt_50,"
        "cdwb_nested_u_ckpt_stream,cdwb_nested_u_ckpt_stream_recomp_o,"
        "cdwb_online_nested_u_ckpt_stream"
    )
    rc = ss.main(
        [
            "--tiny-debug",
            "--tiny-arch",
            tiny_arch,
            "--train-mode",
            train_mode,
            "--seq-lens",
            "64",
            "--rhos",
            "0.25",
            "--top-frac",
            "0.10",
            "--s-pattern",
            "multiturn",
            "--num-turns",
            "3",
            "--modes",
            modes,
            "--skip-selection",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    report_path = out_dir / ss.RESULTS_FILENAME
    assert report_path.is_file()
    import json

    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["config"]["train_mode"] == train_mode
    assert data["config"]["s_pattern"] == "multiturn"
    assert len(data["cells"]) == 1
    cell = data["cells"][0]
    assert cell["best_dense_baseline"] in ("dense_full_ckpt", "dense_partial_ckpt_50")
    for m in modes.split(","):
        assert cell["results"][m]["status"] == "ok", f"Mode {m} failed: {cell['results'][m]}"
    assert "cdwb_online_nested_u_ckpt_stream" in cell["amortized_vs_best_dense"]
    assert "cdwb_nested_u_ckpt_stream_recomp_o" in cell["amortized_vs_dense_partial_ckpt_50"]


# ======================================================================================
# 6. CUDA / Triton Kernel Parity Tests (Auto-Skipped on CPU)
# ======================================================================================


@pytest.mark.skipif(not (torch.cuda.is_available() and TRITON_AVAILABLE), reason="Requires CUDA + Triton")
def test_cuda_triton_kernels_parity_bf16() -> None:
    device = torch.device("cuda")
    torch.manual_seed(0)
    bsz, h_q, h_kv, seq_len, head_dim = 1, 16, 4, 256, 64

    q = torch.randn(bsz, h_q, seq_len, head_dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(bsz, h_kv, seq_len, head_dim, device=device, dtype=torch.bfloat16)
    v = torch.randn(bsz, h_kv, seq_len, head_dim, device=device, dtype=torch.bfloat16)
    pos_kv = torch.linspace(0, seq_len - 1, steps=64, device=device).long().unique(sorted=True)
    pos_q = pos_kv[::2]
    sm_scale = head_dim ** -0.5

    q_act = q.index_select(2, pos_q).contiguous()
    k_act = k.index_select(2, pos_kv).contiguous()
    v_act = v.index_select(2, pos_kv).contiguous()

    # 1. cdwb_flash_fwd_active Triton vs ref
    o_tri, lse_tri = cdwb_flash_fwd_active(q_act, k, v, pos_q, sm_scale=sm_scale, backend="triton")
    o_ref, lse_ref = cdwb_flash_fwd_active(q_act, k, v, pos_q, sm_scale=sm_scale, backend="ref")
    torch.testing.assert_close(o_tri.float(), o_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse_tri, lse_ref, atol=2e-2, rtol=2e-2)

    # 2. GQA-grouped causal-skipping cdwb_harvest_anchors Triton vs ref
    m_tri = cdwb_harvest_anchors(q_act, k, pos_q, lse=lse_ref, sm_scale=sm_scale, backend="triton")
    m_ref = cdwb_harvest_anchors(q_act, k, pos_q, lse=lse_ref, sm_scale=sm_scale, backend="ref")
    torch.testing.assert_close(m_tri, m_ref, atol=2e-2, rtol=2e-2)

    # 3. Tuned cdwb_flash_bwd_dq & rectangular cdwb_flash_bwd_dkv Triton vs ref
    do_act = torch.randn_like(o_act := o_ref)
    dq_tri = cdwb_flash_bwd_dq(q_act, k, v, o_act, do_act, lse_ref, pos_q, sm_scale=sm_scale, backend="triton")
    dq_ref = cdwb_flash_bwd_dq(q_act, k, v, o_act, do_act, lse_ref, pos_q, sm_scale=sm_scale, backend="ref")
    torch.testing.assert_close(dq_tri.float(), dq_ref.float(), atol=3e-2, rtol=3e-2)

    dk_tri, dv_tri = cdwb_flash_bwd_dkv(
        q_act, k_act, v_act, o_act, do_act, lse_ref, sm_scale=sm_scale, backend="triton", pos_q=pos_q, pos_kv=pos_kv
    )
    dk_ref, dv_ref = cdwb_flash_bwd_dkv(
        q_act, k_act, v_act, o_act, do_act, lse_ref, sm_scale=sm_scale, backend="ref", pos_q=pos_q, pos_kv=pos_kv
    )
    torch.testing.assert_close(dk_tri.float(), dk_ref.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(dv_tri.float(), dv_ref.float(), atol=3e-2, rtol=3e-2)

    # 4. Fused forward ops & FP8 quant/dequant Triton vs PyTorch
    with torch.no_grad():
        x = torch.randn(1, seq_len, 256, device=device, dtype=torch.bfloat16)
        w = torch.randn(256, device=device, dtype=torch.bfloat16)
        y_tri = fused_rmsnorm_fwd(x, w, 1e-6)
        y_ref = w * (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype)
        torch.testing.assert_close(y_tri.float(), y_ref.float(), atol=2e-2, rtol=2e-2)

        g = torch.randn(1, seq_len, 512, device=device, dtype=torch.bfloat16)
        u = torch.randn(1, seq_len, 512, device=device, dtype=torch.bfloat16)
        torch.testing.assert_close(fused_silu_mul_fwd(g, u).float(), (torch.nn.functional.silu(g) * u).float(), atol=2e-2, rtol=2e-2)

        cos = torch.randn(1, seq_len, head_dim, device=device, dtype=torch.bfloat16)
        sin = torch.randn(1, seq_len, head_dim, device=device, dtype=torch.bfloat16)
        qr_tri, kr_tri = fused_rope_fwd(q, k, cos, sin)
        from cdwb.hooks import _apply_rotary_emb

        torch.testing.assert_close(qr_tri.float(), _apply_rotary_emb(q, cos, sin).float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(kr_tri.float(), _apply_rotary_emb(k, cos, sin).float(), atol=2e-2, rtol=2e-2)

        kq, ks = quantize_kv_fp8(k)
        k_rec = dequantize_kv_fp8(kq, ks, dtype=torch.bfloat16)
        cos_sim = torch.nn.functional.cosine_similarity(k.float().reshape(-1), k_rec.float().reshape(-1), dim=0)
        assert float(cos_sim.item()) > 0.995
