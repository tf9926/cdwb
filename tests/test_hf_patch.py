"""End-to-end parity, memory-savings, and safety tests for `CDWBPackedContext` on real
HuggingFace `Qwen3ForCausalLM` and `Qwen2ForCausalLM` models.
"""

from __future__ import annotations

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from cdwb.hf_patch import (
    CDWBPackedContext,
    harvest_during_scoring_pass,
    harvest_model_anchor_mass,
    score_hidden_chunked,
    select_active_set_fast,
)
from cdwb.hooks import CDWBContext, extract_layer_attentions_for_queries, verify_inactive_grad_zero
from cdwb.lora import attach_lora, lora_parameters
from cdwb.packed_ops import cdwb_selective_ce_loss, track_saved_activation_bytes
from cdwb.selection import _reverse_depth_weights, _score_incoming_attention, select_active_set


def _make_tiny_qwen3(seed: int = 0) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=192,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        attention_dropout=0.0,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg)
    model.eval()
    return model


def _make_tiny_qwen2(seed: int = 1) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=192,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=256,
        attention_dropout=0.0,
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


@pytest.mark.parametrize("arch", ["qwen3", "qwen2"])
def test_hf_packed_context_matches_cdwb_context_exactly(arch: str) -> None:
    """Every parameter gradient and forward hidden state under `CDWBPackedContext(exact)` must
    match `CDWBContext` KV-detach hooks on HuggingFace Qwen3 (QK-Norm, no QKV bias)
    and Qwen2 (QKV bias, no QK-Norm) models.
    """
    model = _make_tiny_qwen3(seed=11) if arch == "qwen3" else _make_tiny_qwen2(seed=22)
    seq_len = 80
    torch.manual_seed(7)
    input_ids = torch.randint(0, 128, (1, seq_len))
    targets = torch.randint(0, 128, (1, seq_len))

    pos_u = torch.tensor([0, 1, 4, 10, 11, 12, 27, 35, 36, 50, 62, 63, 64, 77, 78, 79], dtype=torch.long)
    pos_s = torch.tensor([12, 36, 64, 79], dtype=torch.long)  # S ⊆ U
    active_mask = torch.zeros(seq_len, dtype=torch.bool)
    active_mask[pos_u] = True

    # --- Reference: CDWBContext ---
    model.zero_grad(set_to_none=True)
    with CDWBContext(model, active_mask, record_hidden_grads=True) as ref_ctx:
        out_ref = model.model(input_ids=input_ids, use_cache=False)
        h_ref = out_ref.last_hidden_state
        loss_ref = cdwb_selective_ce_loss(h_ref, model.lm_head.weight, targets, pos_s)
        loss_ref.backward()
    grads_ref = {
        n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
        for n, p in model.named_parameters()
    }
    # Verify ref isolation held
    is_zero, max_inact = verify_inactive_grad_zero(ref_ctx.hidden_grads, active_mask)
    assert is_zero is True and max_inact == 0.0
    assert len(ref_ctx.hidden_grads) == 3

    # --- Packed: CDWBPackedContext (exact) ---
    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(model, active_mask, kv_storage="exact", backend="ref"):
        out_pk = model.model(input_ids=input_ids, use_cache=False)
        h_pk = out_pk.last_hidden_state
        loss_pk = cdwb_selective_ce_loss(h_pk, model.lm_head.weight, targets, pos_s)
        loss_pk.backward()
    grads_pk = {
        n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
        for n, p in model.named_parameters()
    }

    # 1. Forward hidden states & loss match
    torch.testing.assert_close(h_pk.detach(), h_ref.detach(), atol=1e-5, rtol=1e-5)
    assert abs(loss_pk.item() - loss_ref.item()) < 1e-6

    # 2. Every single parameter gradient matches across all layers + embed_tokens + norm + lm_head
    for name in grads_ref:
        torch.testing.assert_close(
            grads_pk[name],
            grads_ref[name],
            atol=1e-4,
            rtol=1e-4,
            msg=f"Gradient mismatch for {arch} param {name}",
        )


def test_hf_packed_context_saves_activation_memory_and_supports_fp8_and_stream() -> None:
    model = _make_tiny_qwen3(seed=33)
    seq_len = 120
    torch.manual_seed(9)
    input_ids = torch.randint(0, 128, (1, seq_len))
    targets = torch.randint(0, 128, (1, seq_len))

    pos_u = torch.linspace(0, seq_len - 1, steps=24).long().unique()  # rho = 0.20
    pos_s = pos_u[-6:]
    active_mask = torch.zeros(seq_len, dtype=torch.bool)
    active_mask[pos_u] = True

    # Dense No-Ckpt baseline
    model.zero_grad(set_to_none=True)
    with track_saved_activation_bytes(exclude_params=model) as mem_dense:
        h_d = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_d = cdwb_selective_ce_loss(h_d, model.lm_head.weight, targets, pos_s)
    loss_d.backward()

    # CDWB-Exact
    model.zero_grad(set_to_none=True)
    with track_saved_activation_bytes(exclude_params=model) as mem_exact:
        with CDWBPackedContext(model, active_mask, kv_storage="exact", backend="ref"):
            h_e = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            loss_e = cdwb_selective_ce_loss(h_e, model.lm_head.weight, targets, pos_s)
    loss_e.backward()
    flat_exact = torch.cat([p.grad.detach().reshape(-1) for p in model.parameters() if p.grad is not None])

    # CDWB-Resident FP8
    model.zero_grad(set_to_none=True)
    with track_saved_activation_bytes(exclude_params=model) as mem_fp8:
        with CDWBPackedContext(model, active_mask, kv_storage="resident_fp8", backend="ref"):
            h_f = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            loss_f = cdwb_selective_ce_loss(h_f, model.lm_head.weight, targets, pos_s)
    loss_f.backward()
    flat_fp8 = torch.cat([p.grad.detach().reshape(-1) for p in model.parameters() if p.grad is not None])

    # CDWB-Stream CPU
    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(model, active_mask, kv_storage="stream_cpu", backend="ref"):
        h_s = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_s = cdwb_selective_ce_loss(h_s, model.lm_head.weight, targets, pos_s)
    loss_s.backward()
    flat_stream = torch.cat([p.grad.detach().reshape(-1) for p in model.parameters() if p.grad is not None])

    # Real saved-activation reduction on HuggingFace Qwen3ForCausalLM
    savings_ratio = mem_dense.total_bytes / mem_exact.total_bytes
    assert savings_ratio > 2.5, f"Expected >2.5x savings on HF Qwen3, got {savings_ratio:.2f}x"
    assert mem_fp8.total_bytes < mem_exact.total_bytes

    # Stream CPU is exact; FP8 is > 0.999 cosine with exact
    torch.testing.assert_close(flat_stream, flat_exact, atol=1e-5, rtol=1e-5)
    cos_fp8 = torch.nn.functional.cosine_similarity(flat_fp8, flat_exact, dim=0).item()
    assert cos_fp8 > 0.999, f"Expected FP8 grad cosine > 0.999, got {cos_fp8:.6f}"


def test_hf_packed_context_clean_restore_on_exception() -> None:
    model = _make_tiny_qwen3(seed=44)
    orig_impl = model.config._attn_implementation
    orig_mlp_fwd = model.model.layers[0].mlp.forward
    orig_q_fwd = model.model.layers[0].self_attn.q_proj.forward

    active_mask = torch.ones(16, dtype=torch.bool)
    with pytest.raises(RuntimeError, match="boom"):
        with CDWBPackedContext(model, active_mask):
            assert model.config._attn_implementation == "cdwb_sparse_kv"
            raise RuntimeError("boom")

    assert model.config._attn_implementation == orig_impl
    assert model.model.layers[0].mlp.forward == orig_mlp_fwd
    assert model.model.layers[0].self_attn.q_proj.forward == orig_q_fwd

    # Normal forward still works after exception cleanup
    x = torch.randint(0, 128, (1, 16))
    out = model(input_ids=x, use_cache=False)
    assert out.logits.shape == (1, 16, 128)


@pytest.mark.parametrize("arch", ["qwen3", "qwen2"])
def test_harvest_model_anchor_mass_matches_selection_reference(arch: str) -> None:
    """`harvest_model_anchor_mass` must match `extract_layer_attentions_for_queries`
    + `_score_incoming_attention` to float32 precision for uniform, query-weighted, and Hop-2
    per-layer-weighted modes without materializing `[H, |Q|, T]` tensors.
    """
    model = _make_tiny_qwen3(seed=55) if arch == "qwen3" else _make_tiny_qwen2(seed=66)
    seq_len = 64
    torch.manual_seed(13)
    input_ids = torch.randint(0, 128, (1, seq_len))
    q_idx = torch.tensor([5, 19, 37, 63], dtype=torch.long)

    # Reference via query-subset attention extraction
    attn_layers = extract_layer_attentions_for_queries(model, input_ids, q_idx)
    norm_layers = [a.squeeze(0).float() for a in attn_layers]
    layer_w = _reverse_depth_weights(len(norm_layers), depth_power=1.5, device=input_ids.device)
    compact_map = {int(t): r for r, t in enumerate(q_idx.tolist())}

    # 1) Uniform query weights
    ref_tot, ref_pl = _score_incoming_attention(
        norm_layers, layer_w, q_idx, None, seq_len, compact_map
    )
    got_tot, got_pl = harvest_model_anchor_mass(
        model, input_ids, q_idx, depth_power=1.5, backend="ref"
    )
    torch.testing.assert_close(got_pl, ref_pl, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_tot, ref_tot, atol=1e-5, rtol=1e-5)

    # 2) Per-query weights
    qw = torch.tensor([0.2, 0.5, 1.0, 2.3])
    ref_tot_w, ref_pl_w = _score_incoming_attention(
        norm_layers, layer_w, q_idx, qw, seq_len, compact_map
    )
    got_tot_w, got_pl_w = harvest_model_anchor_mass(
        model, input_ids, q_idx, depth_power=1.5, query_weights=qw, backend="ref"
    )
    torch.testing.assert_close(got_pl_w, ref_pl_w, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_tot_w, ref_tot_w, atol=1e-5, rtol=1e-5)

    # 3) Hop-2 per-layer query weights
    pl_qw = torch.rand(len(norm_layers), q_idx.numel())
    ref_tot_h2, ref_pl_h2 = _score_incoming_attention(
        norm_layers, layer_w, q_idx, None, seq_len, compact_map, per_layer_query_weights=pl_qw
    )
    got_tot_h2, got_pl_h2 = harvest_model_anchor_mass(
        model, input_ids, q_idx, depth_power=1.5, per_layer_query_weights=pl_qw, backend="ref"
    )
    torch.testing.assert_close(got_pl_h2, ref_pl_h2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_tot_h2, ref_tot_h2, atol=1e-5, rtol=1e-5)


def test_hf_packed_context_compatible_with_cdwb_lora() -> None:
    """When `cdwb.lora.attach_lora` is active, `CDWBPackedContext` must produce identical
    LoRA adapter gradients to `CDWBContext`.
    """
    model = _make_tiny_qwen3(seed=77)
    for p in model.parameters():
        p.requires_grad_(False)
    attach_lora(model, rank=4, alpha=8.0, seed=0)
    # Give lora_B non-zero weights so both A and B receive non-trivial gradients
    with torch.no_grad():
        for p in lora_parameters(model):
            p.normal_(0.0, 0.05)

    seq_len = 48
    torch.manual_seed(21)
    input_ids = torch.randint(0, 128, (1, seq_len))
    targets = torch.randint(0, 128, (1, seq_len))
    pos_u = torch.tensor([0, 3, 12, 13, 25, 45, 46, 47], dtype=torch.long)
    pos_s = torch.tensor([13, 47], dtype=torch.long)
    active_mask = torch.zeros(seq_len, dtype=torch.bool)
    active_mask[pos_u] = True

    # Reference: CDWBContext + LoRA
    model.zero_grad(set_to_none=True)
    with CDWBContext(model, active_mask):
        h_ref = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_ref = cdwb_selective_ce_loss(h_ref, model.lm_head.weight, targets, pos_s)
        loss_ref.backward()
    ref_grads = [p.grad.detach().clone() for p in lora_parameters(model)]

    # Packed: CDWBPackedContext + LoRA
    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(model, active_mask, kv_storage="exact", backend="ref"):
        h_pk = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_pk = cdwb_selective_ce_loss(h_pk, model.lm_head.weight, targets, pos_s)
        loss_pk.backward()
    pk_grads = [p.grad.detach().clone() for p in lora_parameters(model)]

    torch.testing.assert_close(h_pk.detach(), h_ref.detach(), atol=1e-5, rtol=1e-5)
    for g_pk, g_ref in zip(pk_grads, ref_grads):
        torch.testing.assert_close(g_pk, g_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("num_hops", [1, 2])
def test_select_active_set_fast_matches_reference_selection(num_hops: int) -> None:
    """`select_active_set_fast` (O(LT) fused anchor harvesting) must select the exact same active set U
    as `extract_layer_attentions_for_queries` + `select_active_set` for 1-hop and 2-hop.
    """
    model = _make_tiny_qwen3(seed=88)
    seq_len = 96
    torch.manual_seed(31)
    input_ids = torch.randint(0, 128, (1, seq_len))
    s_idx = torch.tensor([35, 61, 84, 95], dtype=torch.long)

    attn_s = extract_layer_attentions_for_queries(model, input_ids, s_idx)
    res_ref = select_active_set(
        seq_len=seq_len,
        decision_indices=s_idx,
        attn_weights=attn_s,
        window_size=4,
        target_ratio=0.25,
        num_hops=num_hops,
        depth_power=1.0,
        mode="cdwb",
        query_indices=s_idx,
        attn_query_fn=lambda q: extract_layer_attentions_for_queries(model, input_ids, q),
    )

    res_fast = select_active_set_fast(
        model=model,
        input_ids=input_ids,
        decision_indices=s_idx,
        window_size=4,
        target_ratio=0.25,
        num_hops=num_hops,
        depth_power=1.0,
        mode="cdwb",
        backend="ref",
    )

    assert torch.equal(res_fast.decision_indices, res_ref.decision_indices)
    assert torch.equal(res_fast.window_indices, res_ref.window_indices)
    assert torch.equal(res_fast.anchor_indices, res_ref.anchor_indices)
    assert torch.equal(res_fast.active_indices, res_ref.active_indices)
    assert torch.equal(res_fast.active_mask, res_ref.active_mask)


def test_hf_stream_cpu_prefetcher_reverse_order_hits_and_zero_leaks() -> None:
    """In `kv_storage='stream_cpu'`, a 3-layer Qwen3 model must offload all 3 layers during
    forward, fetch layer 2 synchronously, prefetch-hit layers 1 and 0 in LIFO backward order,
    leave zero buffers retained, and match exact gradients.
    """
    model = _make_tiny_qwen3(seed=99)
    seq_len = 48
    torch.manual_seed(5)
    input_ids = torch.randint(0, 128, (1, seq_len))
    targets = torch.randint(0, 128, (1, seq_len))
    pos_u = torch.tensor([0, 4, 15, 22, 33, 46, 47], dtype=torch.long)
    pos_s = torch.tensor([22, 47], dtype=torch.long)
    active_mask = torch.zeros(seq_len, dtype=torch.bool)
    active_mask[pos_u] = True

    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(model, active_mask, kv_storage="exact", backend="ref"):
        h_e = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_e = cdwb_selective_ce_loss(h_e, model.lm_head.weight, targets, pos_s)
    loss_e.backward()
    grads_exact = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    # Backward called AFTER context exit (verifies prefetcher buffers stay alive until backward)
    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(model, active_mask, kv_storage="stream_cpu", backend="ref") as ctx:
        h_s = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_s = cdwb_selective_ce_loss(h_s, model.lm_head.weight, targets, pos_s)
    loss_s.backward()
    grads_stream = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    assert ctx.prefetcher is not None
    assert ctx.prefetcher.num_offloads == 3
    assert ctx.prefetcher.num_sync_fetches == 1
    assert ctx.prefetcher.num_prefetch_hits == 2
    assert len(ctx.prefetcher._offloaded) == 0
    assert len(ctx.prefetcher._prefetched) == 0

    for g_s, g_e in zip(grads_stream, grads_exact):
        torch.testing.assert_close(g_s, g_e, atol=1e-5, rtol=1e-5)


def test_hf_packed_context_rejects_padding_and_reset_positions() -> None:
    """Left/right padding masks, 4D masks, and non-monotonic position_ids must raise explicitly."""
    model = _make_tiny_qwen3(seed=101)
    seq_len = 16
    input_ids = torch.randint(0, 128, (1, seq_len))
    active_mask = torch.ones(seq_len, dtype=torch.bool)

    left_pad = torch.ones(1, seq_len, dtype=torch.long)
    left_pad[0, :4] = 0
    right_pad = torch.ones(1, seq_len, dtype=torch.long)
    right_pad[0, -4:] = 0
    all_ones = torch.ones(1, seq_len, dtype=torch.long)
    reset_pos = torch.cat([torch.arange(8), torch.arange(8)]).unsqueeze(0)

    with CDWBPackedContext(model, active_mask, backend="ref"):
        # Unpadded all-ones mask is allowed
        out = model.model(input_ids=input_ids, attention_mask=all_ones, use_cache=False)
        assert out.last_hidden_state.shape == (1, seq_len, 64)

        with pytest.raises(ValueError, match="padded attention_mask"):
            model.model(input_ids=input_ids, attention_mask=left_pad, use_cache=False)

        with pytest.raises(ValueError, match="padded attention_mask"):
            model.model(input_ids=input_ids, attention_mask=right_pad, use_cache=False)

        with pytest.raises(ValueError, match="4D custom attention_mask"):
            model.model(
                input_ids=input_ids,
                attention_mask=torch.zeros(1, 1, seq_len, seq_len),
                use_cache=False,
            )

        with pytest.raises(ValueError, match="monotonic position_ids"):
            model.model(input_ids=input_ids, position_ids=reset_pos, use_cache=False)


def test_hf_packed_context_failed_enter_rolls_back_cleanly() -> None:
    from cdwb.hf_patch import _get_active_ctx_stack

    class _NotATransformer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"_attn_implementation": "sdpa"})()

    bad = _NotATransformer()
    stack_before = len(_get_active_ctx_stack())
    with pytest.raises(ValueError, match="Could not locate decoder layers"):
        with CDWBPackedContext(bad, torch.ones(8, dtype=torch.bool)):
            pass
    assert bad.config._attn_implementation == "sdpa"
    assert len(_get_active_ctx_stack()) == stack_before


def test_hf_packed_context_activation_checkpointing_inside_context() -> None:
    """When activation checkpointing is enabled, running forward + backward inside
    `CDWBPackedContext` must succeed and match uncheckpointed gradients.
    """
    model = _make_tiny_qwen3(seed=102)
    seq_len = 40
    torch.manual_seed(3)
    input_ids = torch.randint(0, 128, (1, seq_len))
    targets = torch.randint(0, 128, (1, seq_len))
    pos_u = torch.tensor([0, 4, 12, 20, 28, 38, 39], dtype=torch.long)
    pos_s = torch.tensor([20, 39], dtype=torch.long)
    active_mask = torch.zeros(seq_len, dtype=torch.bool)
    active_mask[pos_u] = True

    # Uncheckpointed reference
    model.zero_grad(set_to_none=True)
    model.eval()
    with CDWBPackedContext(model, active_mask, kv_storage="exact", backend="ref"):
        h_ref = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_ref = cdwb_selective_ce_loss(h_ref, model.lm_head.weight, targets, pos_s)
        loss_ref.backward()
    grads_ref = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    # Checkpointed inside context
    model.zero_grad(set_to_none=True)
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    with CDWBPackedContext(model, active_mask, kv_storage="exact", backend="ref"):
        h_ck = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_ck = cdwb_selective_ce_loss(h_ck, model.lm_head.weight, targets, pos_s)
        loss_ck.backward()
    grads_ck = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    for g_ck, g_ref in zip(grads_ck, grads_ref):
        torch.testing.assert_close(g_ck, g_ref, atol=1e-5, rtol=1e-5)


def test_hf_packed_context_amp_bf16_numerical_parity_with_native_qwen3() -> None:
    """With FP32 master weights under BF16 autocast and all tokens active, CDWBPackedContext
    must preserve native HF Qwen3 output dtype (FP32 from RMSNorm) and match forward & gradients.
    """
    model_nat = _make_tiny_qwen3(seed=105)
    model_pk = _make_tiny_qwen3(seed=105)
    model_pk.load_state_dict(model_nat.state_dict())

    seq_len = 16
    torch.manual_seed(42)
    input_ids = torch.randint(0, 128, (1, seq_len))
    pos_all = torch.arange(seq_len, dtype=torch.long)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        h_nat = model_nat.model(input_ids=input_ids, use_cache=False).last_hidden_state
    h_nat.float().pow(2).mean().backward()

    with CDWBPackedContext(model_pk, pos_u=pos_all, kv_storage="exact", backend="ref"):
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            h_pk = model_pk.model(input_ids=input_ids, use_cache=False).last_hidden_state
    h_pk.float().pow(2).mean().backward()

    assert h_pk.dtype == h_nat.dtype == torch.float32
    torch.testing.assert_close(h_pk, h_nat, atol=1e-4, rtol=1e-4)
    for (n, p_nat), (_, p_pk) in zip(model_nat.named_parameters(), model_pk.named_parameters()):
        if p_nat.grad is None:
            assert p_pk.grad is None, f"Unexpected grad for {n}"
        else:
            assert p_pk.grad is not None, f"Missing grad for {n}"
            torch.testing.assert_close(p_pk.grad, p_nat.grad, atol=5e-3, rtol=5e-3)


def test_hf_packed_context_rejects_cache_aliases_without_mutating_cache() -> None:
    """Both `past_key_values` (deprecated alias in Transformers 5.x) and `cache` must be rejected
    at entry before layer 0 can append to the cache.
    """
    model = _make_tiny_qwen3(seed=106)
    with torch.no_grad():
        primed = model(input_ids=torch.randint(0, 128, (1, 8)), use_cache=True)
        cache = primed.past_key_values

    for cache_kw in ("past_key_values", "cache"):
        before = [cache.get_seq_length(i) for i in range(len(model.model.layers))]
        with CDWBPackedContext(model, pos_u=torch.tensor([0, 1]), backend="ref"):
            with pytest.raises(ValueError, match="KV-cached decoding"):
                model.model(input_ids=torch.randint(0, 128, (1, 4)), **{cache_kw: cache})
        after = [cache.get_seq_length(i) for i in range(len(model.model.layers))]
        assert after == before == [8, 8, 8], f"Cache mutated under {cache_kw}: {before} -> {after}"


def test_hf_attention_adapter_validates_standard_4d_causal_mask() -> None:
    """Standard 4D additive/boolean causal masks (e.g. Transformers 4.51) must be accepted by the
    attention adapter, while padded or bidirectional 4D masks must be rejected.
    """
    from cdwb.hf_patch import _cdwb_hf_attention_forward

    model = _make_tiny_qwen3(seed=107)
    bsz, h_q, h_kv, seq_len, head_dim = 1, 4, 2, 8, 16
    q = torch.randn(bsz, h_q, seq_len, head_dim, requires_grad=True)
    k = torch.randn(bsz, h_kv, seq_len, head_dim, requires_grad=True)
    v = torch.randn(bsz, h_kv, seq_len, head_dim, requires_grad=True)

    # Standard additive 4D causal mask (Transformers 4.51 style)
    causal_add = torch.zeros((1, 1, seq_len, seq_len), dtype=torch.float32)
    causal_add.masked_fill_(torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1), torch.finfo(torch.float32).min)

    # Standard boolean 4D causal mask
    causal_bool = torch.tril(torch.ones((1, 1, seq_len, seq_len), dtype=torch.bool))

    # Padded 4D causal mask (token 0 masked out everywhere)
    padded_add = causal_add.clone()
    padded_add[..., :, 0] = torch.finfo(torch.float32).min

    # Bidirectional 4D mask (all zeros)
    bidir_add = torch.zeros((1, 1, seq_len, seq_len), dtype=torch.float32)

    with CDWBPackedContext(model, pos_u=torch.tensor([0, 3, 7]), backend="ref"):
        out1, _ = _cdwb_hf_attention_forward(model.model.layers[0].self_attn, q, k, v, attention_mask=causal_add)
        assert out1.shape == (bsz, seq_len, h_q, head_dim)

        out2, _ = _cdwb_hf_attention_forward(model.model.layers[0].self_attn, q, k, v, attention_mask=causal_bool)
        assert out2.shape == (bsz, seq_len, h_q, head_dim)

        with pytest.raises(ValueError, match="unpadded causal"):
            _cdwb_hf_attention_forward(model.model.layers[0].self_attn, q, k, v, attention_mask=padded_add)

        with pytest.raises(ValueError, match="unpadded causal"):
            _cdwb_hf_attention_forward(model.model.layers[0].self_attn, q, k, v, attention_mask=bidir_add)


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_hf_checkpointed_stream_cpu_zero_orphan_buffers(use_reentrant: bool) -> None:
    """Checkpointed Qwen3 + `kv_storage='stream_cpu'` must release all offload/prefetch handles
    after backward (no orphan leaks across repeated steps).
    """
    import gc

    model = _make_tiny_qwen3(seed=108)
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": use_reentrant})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    model.train()

    seq_len = 24
    pos_u = torch.tensor([0, 5, 12, 23], dtype=torch.long)
    pos_s = torch.tensor([12, 23], dtype=torch.long)
    ids = torch.randint(0, 128, (1, seq_len))
    targets = torch.randint(0, 128, (1, seq_len))

    with CDWBPackedContext(model, pos_u=pos_u, kv_storage="stream_cpu", backend="ref") as ctx:
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            h = model.model(input_ids=ids, use_cache=False).last_hidden_state
            loss = cdwb_selective_ce_loss(h, model.lm_head.weight, targets, pos_s)
            loss.backward()
            del h, loss
            gc.collect()
            assert ctx.prefetcher is not None
            assert len(ctx.prefetcher._offloaded) == 0
            assert len(ctx.prefetcher._prefetched) == 0
            assert ctx.prefetcher.current_host_bytes == 0


@pytest.mark.parametrize("arch", ["qwen3", "qwen3_wide_head", "qwen2"])
def test_hf_u_checkpointing_matches_cdwb_context_and_reduces_saved_memory(arch: str) -> None:
    """`CDWBPackedContext(..., u_checkpointing=True)` must match `CDWBContext` parameter gradients
    exactly across Qwen3, Qwen3 with `num_heads * head_dim != hidden_size` (Qwen3-4B layout), and
    Qwen2, while reducing saved activation memory well below `dense_full_ckpt` and `cdwb_exact`.
    """
    if arch == "qwen3":
        model = _make_tiny_qwen3(seed=111)
    elif arch == "qwen3_wide_head":
        torch.manual_seed(112)
        cfg = Qwen3Config(
            vocab_size=128,
            hidden_size=48,
            intermediate_size=144,
            num_hidden_layers=3,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=8,  # 8 * 8 = 64 != hidden_size (48), mirrors Qwen3-4B (32*128=4096 != 2560)
            max_position_embeddings=256,
            attention_dropout=0.0,
            tie_word_embeddings=False,
        )
        model = Qwen3ForCausalLM(cfg).eval()
    else:
        model = _make_tiny_qwen2(seed=113)

    seq_len = 100
    torch.manual_seed(17)
    input_ids = torch.randint(0, 128, (1, seq_len))
    targets = torch.randint(0, 128, (1, seq_len))
    pos_u = torch.linspace(0, seq_len - 1, steps=20).long().unique()
    pos_s = pos_u[-5:]
    active_mask = torch.zeros(seq_len, dtype=torch.bool)
    active_mask[pos_u] = True

    # Reference: CDWBContext
    model.zero_grad(set_to_none=True)
    with CDWBContext(model, active_mask, record_hidden_grads=True) as ref_ctx:
        h_ref = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_ref = cdwb_selective_ce_loss(h_ref, model.lm_head.weight, targets, pos_s)
        loss_ref.backward()
    grads_ref = {
        n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
        for n, p in model.named_parameters()
    }

    # Dense full checkpoint saved memory
    model.zero_grad(set_to_none=True)
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    with track_saved_activation_bytes(exclude_params=model) as mem_full_ckpt:
        h_fc = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_fc = cdwb_selective_ce_loss(h_fc, model.lm_head.weight, targets, pos_s)
    loss_fc.backward()

    # CDWB+U-Ckpt (exact) while HF gradient_checkpointing is still enabled -> auto-suppresses double ckpt.
    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(
        model, active_mask, kv_storage="exact", backend="ref", u_checkpointing=True, record_hidden_grads=True
    ) as u_ctx:
        h_ue = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_ue = cdwb_selective_ce_loss(h_ue, model.lm_head.weight, targets, pos_s)
        loss_ue.backward()
    grads_ue = {
        n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
        for n, p in model.named_parameters()
    }
    # HF gradient checkpointing must be restored after context exit
    assert any(bool(getattr(l, "gradient_checkpointing", False)) for l in model.model.layers)

    # Verify hidden-grad isolation hook on CDWBPackedContext(u_checkpointing=True)
    is_zero, max_inact = verify_inactive_grad_zero(u_ctx.hidden_grads, active_mask, atol=0.0)
    assert is_zero is True and max_inact == 0.0
    assert len(u_ctx.hidden_grads) == 3

    torch.testing.assert_close(h_ue.detach(), h_ref.detach(), atol=1e-5, rtol=1e-5)
    assert abs(loss_ue.item() - loss_ref.item()) < 1e-6
    for name in grads_ref:
        torch.testing.assert_close(grads_ue[name], grads_ref[name], atol=1e-4, rtol=1e-4, msg=f"{arch} {name}")

    # Disable HF grad ckpt for clean saved-memory comparison
    if hasattr(model, "activation_checkpointing_disable"):
        model.activation_checkpointing_disable()
    else:
        model.gradient_checkpointing_disable()
    model.eval()

    # Standard packed (no U-ckpt)
    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(model, active_mask, kv_storage="exact", backend="ref"):
        with track_saved_activation_bytes(exclude_params=model) as mem_packed_exact:
            h_pe = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            loss_pe = cdwb_selective_ce_loss(h_pe, model.lm_head.weight, targets, pos_s)
        loss_pe.backward()

    # U-ckpt Resident FP8
    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(model, active_mask, kv_storage="resident_fp8", backend="ref", u_checkpointing=True):
        with track_saved_activation_bytes(exclude_params=model) as mem_u_res:
            h_ur = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            loss_ur = cdwb_selective_ce_loss(h_ur, model.lm_head.weight, targets, pos_s)
        loss_ur.backward()
    flat_ur = torch.cat([p.grad.detach().reshape(-1) for p in model.parameters() if p.grad is not None])
    flat_ref = torch.cat([grads_ref[n].reshape(-1) for n, p in model.named_parameters() if p.grad is not None])
    assert torch.nn.functional.cosine_similarity(flat_ur, flat_ref, dim=0).item() > 0.999

    # U-ckpt Stream CPU
    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(model, active_mask, kv_storage="stream_cpu", backend="ref", u_checkpointing=True) as s_ctx:
        with track_saved_activation_bytes(exclude_params=model, prefetcher=s_ctx.prefetcher) as mem_u_stream:
            h_us = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            loss_us = cdwb_selective_ce_loss(h_us, model.lm_head.weight, targets, pos_s)
        loss_us.backward()
    assert s_ctx.prefetcher is not None
    assert s_ctx.prefetcher.num_offloads == 3
    assert s_ctx.prefetcher.num_sync_fetches == 1
    assert s_ctx.prefetcher.num_prefetch_hits == 2
    assert s_ctx.prefetcher.current_host_bytes == 0
    for name, p in model.named_parameters():
        g_us = p.grad.detach() if p.grad is not None else torch.zeros_like(p)
        torch.testing.assert_close(g_us, grads_ref[name], atol=1e-4, rtol=1e-4)

    # Real saved-activation reduction: U-ckpt < full_ckpt << packed_exact
    assert mem_u_res.device_bytes < mem_full_ckpt.device_bytes
    assert mem_u_stream.device_bytes < mem_u_res.device_bytes
    assert mem_packed_exact.device_bytes / mem_u_stream.device_bytes > 4.0


def test_hf_u_checkpointing_u_all_matches_dense_and_amp_bf16() -> None:
    """When `U = all`, `CDWBPackedContext(..., u_checkpointing=True)` matches native HF dense
    forward & gradients in both FP32 and BF16 autocast with FP32 master weights.
    """
    model_nat = _make_tiny_qwen3(seed=120)
    model_u = _make_tiny_qwen3(seed=120)
    model_u.load_state_dict(model_nat.state_dict())

    seq_len = 24
    torch.manual_seed(55)
    input_ids = torch.randint(0, 128, (1, seq_len))
    pos_all = torch.arange(seq_len, dtype=torch.long)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        h_nat = model_nat.model(input_ids=input_ids, use_cache=False).last_hidden_state
    h_nat.float().pow(2).mean().backward()

    with CDWBPackedContext(model_u, pos_u=pos_all, kv_storage="exact", backend="ref", u_checkpointing=True):
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            h_u = model_u.model(input_ids=input_ids, use_cache=False).last_hidden_state
        h_u.float().pow(2).mean().backward()

    assert h_u.dtype == h_nat.dtype == torch.float32
    torch.testing.assert_close(h_u, h_nat, atol=1e-4, rtol=1e-4)
    for (n, p_nat), (_, p_u) in zip(model_nat.named_parameters(), model_u.named_parameters()):
        if p_nat.grad is None:
            assert p_u.grad is None, f"Unexpected grad for {n}"
        else:
            assert p_u.grad is not None, f"Missing grad for {n}"
            torch.testing.assert_close(p_u.grad, p_nat.grad, atol=5e-3, rtol=5e-3)


@pytest.mark.parametrize("u_checkpointing", [False, True])
@pytest.mark.parametrize("compute_in_float32", [False, True])
def test_hf_packed_lora_exact_parity_memory_savings_and_selection(
    u_checkpointing: bool, compute_in_float32: bool
) -> None:
    """`CDWBPackedContext` with `LoRALinear` (both packed and U-ckpt modes) must:
      1. Match `CDWBContext` LoRA adapter gradients identically (with `max_inactive_grad == 0.0`).
      2. Dramatically reduce saved activations vs dense LoRA (proving LoRA linears & MLP are packed!).
      3. Respect `lora_disabled(model)` inside the context.
      4. Match `select_active_set_fast` against `extract_layer_attentions_for_queries` with LoRA active.
    """
    from cdwb.lora import lora_disabled

    model = _make_tiny_qwen3(seed=130)
    attach_lora(model, rank=4, alpha=8.0, seed=3, compute_in_float32=compute_in_float32)
    with torch.no_grad():
        for p in lora_parameters(model):
            p.normal_(0.0, 0.05)

    seq_len = 80
    torch.manual_seed(61)
    input_ids = torch.randint(0, 128, (1, seq_len))
    targets = torch.randint(0, 128, (1, seq_len))
    pos_u = torch.linspace(0, seq_len - 1, steps=16).long().unique()
    pos_s = pos_u[-4:]
    active_mask = torch.zeros(seq_len, dtype=torch.bool)
    active_mask[pos_u] = True

    # Reference: CDWBContext + LoRA
    model.zero_grad(set_to_none=True)
    with track_saved_activation_bytes(exclude_params=model) as mem_dense_lora:
        with CDWBContext(model, active_mask):
            h_ref = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            loss_ref = cdwb_selective_ce_loss(h_ref, model.lm_head.weight, targets, pos_s)
            loss_ref.backward()
    ref_grads = [p.grad.detach().clone() for p in lora_parameters(model)]

    # Packed / U-ckpt + LoRA
    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(
        model,
        active_mask,
        kv_storage="stream_cpu",
        backend="ref",
        u_checkpointing=u_checkpointing,
        record_hidden_grads=True,
        hidden_grad_reduce="token_norm",
    ) as ctx:
        with track_saved_activation_bytes(exclude_params=model, prefetcher=ctx.prefetcher) as mem_pk_lora:
            h_pk = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            loss_pk = cdwb_selective_ce_loss(h_pk, model.lm_head.weight, targets, pos_s)
        loss_pk.backward()
    pk_grads = [p.grad.detach().clone() for p in lora_parameters(model)]

    torch.testing.assert_close(h_pk.detach(), h_ref.detach(), atol=1e-5, rtol=1e-5)
    for g_pk, g_ref in zip(pk_grads, ref_grads):
        torch.testing.assert_close(g_pk, g_ref, atol=1e-4, rtol=1e-4)

    is_zero, max_inact = verify_inactive_grad_zero(ctx.hidden_grads, active_mask, atol=0.0)
    assert is_zero is True and max_inact == 0.0
    assert len(ctx.hidden_grads) == 3

    # Must save dramatically less memory than dense LoRA (at least 3x reduction at rho=0.20)
    assert mem_dense_lora.device_bytes / mem_pk_lora.device_bytes > 3.0

    # lora_disabled inside CDWBPackedContext must match base forward
    with torch.no_grad():
        with lora_disabled(model):
            h_base_ref = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            with CDWBPackedContext(model, active_mask, kv_storage="exact", backend="ref", u_checkpointing=u_checkpointing):
                h_base_pk = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
    torch.testing.assert_close(h_base_pk, h_base_ref, atol=1e-5, rtol=1e-5)

    # select_active_set_fast with LoRA active must match reference selection
    attn_s = extract_layer_attentions_for_queries(model, input_ids, pos_s)
    res_ref = select_active_set(
        seq_len=seq_len,
        decision_indices=pos_s,
        attn_weights=attn_s,
        window_size=4,
        target_ratio=0.25,
        num_hops=2,
        mode="cdwb",
        query_indices=pos_s,
        attn_query_fn=lambda q: extract_layer_attentions_for_queries(model, input_ids, q),
    )
    res_fast = select_active_set_fast(
        model, input_ids, pos_s, window_size=4, target_ratio=0.25, num_hops=2, mode="cdwb", backend="ref"
    )
    assert torch.equal(res_fast.active_mask, res_ref.active_mask)


def test_benchmark_kernels_u_ckpt_modes_report_reduced_saved_bytes() -> None:
    """Verify `cdwb_u_ckpt_resident` and `cdwb_u_ckpt_stream` in `scripts/benchmark_kernels.py`
    execute cleanly and report lower saved device memory than both `dense_full_ckpt` and `cdwb_exact`.
    """
    import importlib.util
    from pathlib import Path

    bench_path = Path(__file__).resolve().parent.parent / "scripts" / "benchmark_kernels.py"
    spec = importlib.util.spec_from_file_location("benchmark_kernels_mod", bench_path)
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    model = _make_tiny_qwen3(seed=140)
    seq_len = 80
    torch.manual_seed(71)
    input_ids = torch.randint(0, 128, (1, seq_len))
    targets = torch.randint(0, 128, (1, seq_len))
    pos_u = torch.linspace(0, seq_len - 1, steps=16).long().unique()
    pos_s = pos_u[-4:]

    r_full = bench.benchmark_hf_mode(model, input_ids, targets, pos_u, pos_s, "dense_full_ckpt", 1, 1, "ref")
    r_exact = bench.benchmark_hf_mode(model, input_ids, targets, pos_u, pos_s, "cdwb_exact", 1, 1, "ref")
    r_ures = bench.benchmark_hf_mode(model, input_ids, targets, pos_u, pos_s, "cdwb_u_ckpt_resident", 1, 1, "ref")
    r_ustr = bench.benchmark_hf_mode(model, input_ids, targets, pos_u, pos_s, "cdwb_u_ckpt_stream", 1, 1, "ref")

    for r in (r_full, r_exact, r_ures, r_ustr):
        assert r["status"] == "ok"
    assert r_ures["saved_device_mb"] < r_full["saved_device_mb"]
    assert r_ustr["saved_device_mb"] < r_ures["saved_device_mb"]
    assert r_exact["saved_device_mb"] / r_ustr["saved_device_mb"] > 4.0
    assert r_ustr["saved_cpu_offload_mb"] > 0.0


def test_hf_u_ckpt_preserves_sdpa_mask_free_rejects_extra_params_and_skips_empty_offload() -> None:
    """Regression tests for U-checkpointing hardening:
      1. `u_checkpointing=True` keeps `_attn_implementation='sdpa'` so HF does not materialize a
         4D `[1, 1, T, T]` causal mask, while still rejecting padded masks.
      2. Extra unhandled parameters on a decoder layer raise `NotImplementedError` upfront.
      3. Empty active set `pos_u = []` performs zero `stream_cpu` offloads.
    """
    model = _make_tiny_qwen3(seed=150)
    seq_len = 24
    ids = torch.randint(0, 128, (1, seq_len))
    pos_u = torch.tensor([0, 7, 15, 23], dtype=torch.long)

    # 1. Keeps _attn_implementation='sdpa' and passes attention_mask=None to layers
    seen_masks: list[object] = []

    def _pre_hook(_mod, args, kwargs):
        seen_masks.append(kwargs.get("attention_mask", args[1] if len(args) > 1 else None))

    handle = model.model.layers[0].register_forward_pre_hook(_pre_hook, with_kwargs=True)
    try:
        with CDWBPackedContext(model, pos_u=pos_u, kv_storage="exact", backend="ref", u_checkpointing=True):
            assert model.config._attn_implementation == "sdpa"
            assert model.model.config._attn_implementation == "sdpa"
            _ = model.model(input_ids=ids, use_cache=False)
            pad_mask = torch.ones(1, seq_len, dtype=torch.long)
            pad_mask[0, -2:] = 0
            with pytest.raises(ValueError, match="padded attention_mask"):
                model.model(input_ids=ids, attention_mask=pad_mask, use_cache=False)
    finally:
        handle.remove()
    assert seen_masks and seen_masks[0] is None

    # 2. Empty active set skips stream_cpu offloading completely
    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(
        model, pos_u=torch.empty(0, dtype=torch.long), kv_storage="stream_cpu", backend="ref", u_checkpointing=True
    ) as empty_ctx:
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state
        h.sum().backward()
    assert empty_ctx.prefetcher is not None
    assert empty_ctx.prefetcher.num_offloads == 0
    assert empty_ctx.prefetcher.current_host_bytes == 0

    # 3. Extra unhandled parameter on a decoder layer raises NotImplementedError
    model.model.layers[0].extra_norm_weight = torch.nn.Parameter(torch.ones(64))
    try:
        with pytest.raises(NotImplementedError, match="extra parameter"):
            with CDWBPackedContext(model, pos_u=pos_u, u_checkpointing=True):
                pass
    finally:
        del model.model.layers[0].extra_norm_weight


@pytest.mark.parametrize("arch", ["qwen3", "qwen3_wide_head", "qwen2"])
@pytest.mark.parametrize("u_checkpointing", [False, True])
@pytest.mark.parametrize("kv_storage", ["exact", "stream_cpu"])
def test_hf_nested_causal_cones_exact_parity_and_zero_inactive_grad(
    arch: str, u_checkpointing: bool, kv_storage: str
) -> None:
    """Top-down nested causal cones (`S ⊆ U_{L-1} ⊆ ... ⊆ U_0`) in `CDWBPackedContext` must:
      1. Match `CDWBContext(pos_u_per_layer=...)` forward states & EVERY parameter gradient.
      2. Satisfy `max_inactive_grad == 0.0` at every layer `l` on `U_l^c` AND on the strictly
         tighter upper cone complement `U_{l+1}^c` (and `S^c` at layer `L-1`).
      3. Have zero prefetcher leaks under `stream_cpu`.
    """
    if arch == "qwen3":
        model = _make_tiny_qwen3(seed=160)
    elif arch == "qwen3_wide_head":
        torch.manual_seed(161)
        cfg = Qwen3Config(
            vocab_size=128,
            hidden_size=48,
            intermediate_size=144,
            num_hidden_layers=3,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=256,
            attention_dropout=0.0,
            tie_word_embeddings=False,
        )
        model = Qwen3ForCausalLM(cfg).eval()
    else:
        model = _make_tiny_qwen2(seed=162)

    seq_len = 80
    torch.manual_seed(81)
    input_ids = torch.randint(0, 128, (1, seq_len))
    targets = torch.randint(0, 128, (1, seq_len))

    pos_s = torch.tensor([14, 38, 61, 79], dtype=torch.long)
    u2 = torch.tensor([10, 14, 38, 55, 61, 79], dtype=torch.long)
    u1 = torch.tensor([2, 10, 14, 22, 30, 38, 45, 55, 61, 70, 79], dtype=torch.long)
    u0 = torch.tensor([0, 2, 5, 10, 14, 18, 22, 26, 30, 38, 45, 50, 55, 61, 66, 70, 75, 79], dtype=torch.long)
    cones = [u0, u1, u2]
    masks_per_layer = torch.zeros((3, seq_len), dtype=torch.bool)
    for l_idx, u_l in enumerate(cones):
        masks_per_layer[l_idx, u_l] = True

    # Reference: CDWBContext(pos_u_per_layer=cones)
    model.zero_grad(set_to_none=True)
    with CDWBContext(model, pos_u_per_layer=cones, record_hidden_grads=True) as ref_ctx:
        h_ref = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_ref = cdwb_selective_ce_loss(h_ref, model.lm_head.weight, targets, pos_s)
        loss_ref.backward()
    grads_ref = {
        n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
        for n, p in model.named_parameters()
    }
    ok_ref, max_ref = verify_inactive_grad_zero(
        ref_ctx.hidden_grads, active_mask_per_layer=masks_per_layer, atol=0.0
    )
    assert ok_ref and max_ref == 0.0

    # Packed / U-ckpt nested cones (with pos_s restricting top-layer Q/O/MLP to S).
    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(
        model,
        pos_u_per_layer=cones,
        pos_s=pos_s,
        kv_storage=kv_storage,
        backend="ref",
        u_checkpointing=u_checkpointing,
        record_hidden_grads=True,
    ) as pk_ctx:
        h_pk = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_pk = cdwb_selective_ce_loss(h_pk, model.lm_head.weight, targets, pos_s)
        loss_pk.backward()
    grads_pk = {
        n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
        for n, p in model.named_parameters()
    }

    torch.testing.assert_close(h_pk.detach(), h_ref.detach(), atol=1e-5, rtol=1e-5)
    assert abs(loss_pk.item() - loss_ref.item()) < 1e-6
    for name in grads_ref:
        torch.testing.assert_close(
            grads_pk[name], grads_ref[name], atol=1e-4, rtol=1e-4,
            msg=f"Nested cone grad mismatch ({arch}, u_ckpt={u_checkpointing}, {kv_storage}) param={name}",
        )

    # Verify exact zero inactive hidden gradients at EVERY layer on U_l^c AND tighter U_{l+1}^c / S^c
    ok_pk, max_pk = verify_inactive_grad_zero(
        pk_ctx.hidden_grads, active_mask_per_layer=masks_per_layer, atol=0.0
    )
    assert ok_pk and max_pk == 0.0
    tight_masks = torch.zeros((3, seq_len), dtype=torch.bool)
    tight_masks[0, u1] = True
    tight_masks[1, u2] = True
    tight_masks[2, pos_s] = True
    ok_tight, max_tight = verify_inactive_grad_zero(
        pk_ctx.hidden_grads, active_mask_per_layer=tight_masks, atol=0.0
    )
    assert ok_tight and max_tight == 0.0

    if kv_storage == "stream_cpu":
        assert pk_ctx.prefetcher is not None
        assert pk_ctx.prefetcher.num_offloads == 3
        assert pk_ctx.prefetcher.num_sync_fetches == 1
        assert pk_ctx.prefetcher.num_prefetch_hits == 2
        assert pk_ctx.prefetcher.current_host_bytes == 0


def test_hf_nested_causal_cones_validation_and_lora_amp() -> None:
    """Validation of non-nested cones / bad pos_s / wrong length, plus LoRA + BF16 AMP parity."""
    model = _make_tiny_qwen3(seed=170)
    u_small = torch.tensor([0, 5, 10], dtype=torch.long)
    u_large = torch.tensor([0, 5, 10, 15, 20], dtype=torch.long)

    # Bottom-up (non-nested) must raise ValueError in both CDWBContext and CDWBPackedContext
    with pytest.raises(ValueError, match="Top-down nesting violated"):
        CDWBContext(model, pos_u_per_layer=[u_small, u_large, u_large])
    with pytest.raises(ValueError, match="Top-down nesting violated"):
        CDWBPackedContext(model, pos_u_per_layer=[u_small, u_large, u_large])
    # pos_s not subset of U_{L-1}
    with pytest.raises(ValueError, match="pos_s must be a subset"):
        CDWBPackedContext(model, pos_u_per_layer=[u_large, u_large, u_small], pos_s=torch.tensor([15]))
    # Wrong layer count
    with pytest.raises(ValueError, match="expected 3 decoder layers"):
        with CDWBPackedContext(model, pos_u_per_layer=[u_large, u_small]):
            pass

    # LoRA + BF16 AMP parity under nested cones
    attach_lora(model, rank=4, alpha=8.0, seed=9)
    with torch.no_grad():
        for p in lora_parameters(model):
            p.normal_(0.0, 0.05)

    seq_len = 48
    input_ids = torch.randint(0, 128, (1, seq_len))
    targets = torch.randint(0, 128, (1, seq_len))
    pos_s = torch.tensor([12, 47], dtype=torch.long)
    cones = [
        torch.tensor([0, 4, 8, 12, 20, 28, 36, 44, 47], dtype=torch.long),
        torch.tensor([4, 12, 28, 44, 47], dtype=torch.long),
        torch.tensor([12, 47], dtype=torch.long),
    ]

    model.zero_grad(set_to_none=True)
    with CDWBContext(model, pos_u_per_layer=cones):
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            h_ref = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_ref = cdwb_selective_ce_loss(h_ref, model.lm_head.weight, targets, pos_s)
        loss_ref.backward()
    ref_lora = [p.grad.detach().clone() for p in lora_parameters(model)]

    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(model, pos_u_per_layer=cones, pos_s=pos_s, kv_storage="stream_cpu", backend="ref", u_checkpointing=True):
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            h_pk = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_pk = cdwb_selective_ce_loss(h_pk, model.lm_head.weight, targets, pos_s)
        loss_pk.backward()
    pk_lora = [p.grad.detach().clone() for p in lora_parameters(model)]

    torch.testing.assert_close(h_pk.detach(), h_ref.detach(), atol=1e-4, rtol=1e-4)
    for g_pk, g_ref in zip(pk_lora, ref_lora):
        torch.testing.assert_close(g_pk, g_ref, atol=5e-3, rtol=5e-3)


@pytest.mark.parametrize("arch", ["qwen3", "qwen2"])
def test_production_harvest_during_scoring_pass_exact_parity_and_zero_cache(arch: str) -> None:
    """`cdwb.hf_patch.harvest_during_scoring_pass` must:
      1. Match bare `score_hidden_chunked` (`old_log_probs` & `entropies`) identically.
      2. In `streaming_zero_cache` (rollout-time `S`, 1-hop): run 1 backbone pass, keep
         `qk_cache_bytes == 0`, and select the EXACT same active set as `select_active_set_fast(num_hops=1)`.
      3. In `deferred_qk_cache` (`num_hops=2` or `decision_indices=None`): run 1 backbone pass
         and match `select_active_set_fast(num_hops=2)` exactly.
      4. Restore model config cleanly even with LoRA attached.
    """
    model = _make_tiny_qwen3(seed=180) if arch == "qwen3" else _make_tiny_qwen2(seed=181)
    if arch == "qwen3":
        attach_lora(model, rank=4, alpha=8.0, seed=4)
        with torch.no_grad():
            for p in lora_parameters(model):
                p.normal_(0.0, 0.05)

    orig_impl = model.config._attn_implementation
    seq_len = 64
    torch.manual_seed(91)
    input_ids = torch.randint(0, 128, (1, seq_len))
    pos_s = torch.tensor([24, 41, 55, 62], dtype=torch.long)

    # Bare scoring reference
    with torch.no_grad():
        h_bare = model.model(input_ids=input_ids, use_cache=False).last_hidden_state[0]
        lp_bare, ent_bare = score_hidden_chunked(h_bare, model.lm_head, input_ids, head_chunk=16)

    # 1) Streaming zero-cache 1-hop
    res_1h = harvest_during_scoring_pass(
        model,
        input_ids,
        decision_indices=pos_s,
        window_size=4,
        target_ratio=0.25,
        num_hops=1,
        depth_power=1.0,
        head_chunk=16,
        backend="ref",
    )
    assert res_1h.harvest_mode == "streaming_zero_cache"
    assert res_1h.backbone_forward_count == 1
    assert res_1h.qk_cache_bytes == 0
    assert model.config._attn_implementation == orig_impl
    torch.testing.assert_close(res_1h.old_log_probs, lp_bare, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(res_1h.entropies, ent_bare, atol=1e-5, rtol=1e-5)

    ref_1h = select_active_set_fast(
        model, input_ids, pos_s, window_size=4, target_ratio=0.25, num_hops=1, depth_power=1.0, backend="ref"
    )
    assert torch.equal(res_1h.active_set.active_mask, ref_1h.active_mask)
    assert torch.equal(res_1h.active_set.anchor_indices, ref_1h.anchor_indices)

    _, ref_mass_pl = harvest_model_anchor_mass(model, input_ids, pos_s, depth_power=1.0, backend="ref")
    torch.testing.assert_close(res_1h.weighted_hop1_mass, ref_mass_pl, atol=1e-5, rtol=1e-5)

    # 2) Deferred Q/K cache 2-hop
    res_2h = harvest_during_scoring_pass(
        model,
        input_ids,
        decision_indices=pos_s,
        window_size=4,
        target_ratio=0.25,
        num_hops=2,
        depth_power=1.0,
        head_chunk=16,
        backend="ref",
    )
    assert res_2h.harvest_mode == "deferred_qk_cache"
    assert res_2h.backbone_forward_count == 1
    assert res_2h.qk_cache_bytes > 0
    ref_2h = select_active_set_fast(
        model, input_ids, pos_s, window_size=4, target_ratio=0.25, num_hops=2, depth_power=1.0, backend="ref"
    )
    assert torch.equal(res_2h.active_set.active_mask, ref_2h.active_mask)
    assert torch.equal(res_2h.active_set.anchor_indices, ref_2h.anchor_indices)

    # 3) Deferred 1-hop with decision_indices=None (entropy-derived S from response_start)
    res_auto = harvest_during_scoring_pass(
        model,
        input_ids,
        decision_indices=None,
        top_frac=0.10,
        response_start=20,
        window_size=4,
        target_ratio=0.25,
        num_hops=1,
        head_chunk=16,
        backend="ref",
    )
    assert res_auto.backbone_forward_count == 1
    assert int(res_auto.decision_indices.min().item()) >= 19
    assert bool(res_auto.active_set.active_mask[res_auto.decision_indices].all().item())


def test_benchmark_kernels_nested_u_ckpt_and_scoring_fusion() -> None:
    """Verify `cdwb_nested_u_ckpt_stream` and `benchmark_hf_scoring_fusion` in `benchmark_kernels.py`."""
    import importlib.util
    from pathlib import Path

    bench_path = Path(__file__).resolve().parent.parent / "scripts" / "benchmark_kernels.py"
    spec = importlib.util.spec_from_file_location("benchmark_kernels_nested_fusion", bench_path)
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    assert "cdwb_nested_u_ckpt_stream" in bench.HF_MODES
    model = _make_tiny_qwen3(seed=190)
    seq_len = 80
    torch.manual_seed(92)
    input_ids = torch.randint(0, 128, (1, seq_len))
    targets = torch.randint(0, 128, (1, seq_len))
    pos_u = torch.linspace(0, seq_len - 2, steps=16).long().unique()
    pos_s = pos_u[-4:]

    r_ustr = bench.benchmark_hf_mode(model, input_ids, targets, pos_u, pos_s, "cdwb_u_ckpt_stream", 1, 1, "ref")
    r_nest = bench.benchmark_hf_mode(model, input_ids, targets, pos_u, pos_s, "cdwb_nested_u_ckpt_stream", 1, 1, "ref")
    assert r_ustr["status"] == "ok" and r_nest["status"] == "ok"
    assert r_nest["saved_device_mb"] <= r_ustr["saved_device_mb"]

    sf = bench.benchmark_hf_scoring_fusion(model, input_ids, pos_s, 0.20, 4, "ref", iters=2, warmup=1, head_chunk=32)
    assert sf["scoring_plus_1hop"]["backbone_forward_count"] == 1
    assert sf["scoring_plus_1hop"]["qk_cache_bytes"] == 0
    assert sf["scoring_plus_1hop"]["harvest_mode"] == "streaming_zero_cache"
    assert sf["old_lp_max_abs_diff"] < 1e-5
    assert sf["entropy_max_abs_diff"] < 1e-5


def test_u_checkpointing_qv_only_lora_matches_hook_reference() -> None:
    """Regression: Q/V-only LoRA (frozen embeddings & k_proj) must not crash in U-ckpt backward
    phase 4 and must match the CDWBContext KV-detach hook reference gradients.
    """
    import copy
    from cdwb.lora import attach_lora

    model_ref = _make_tiny_qwen3(seed=201)
    model_u = copy.deepcopy(model_ref)
    for m in (model_ref, model_u):
        for p in m.parameters():
            p.requires_grad_(False)
        attach_lora(m, rank=4, alpha=8.0, targets=("q_proj", "v_proj"), seed=202)

    seq_len = 24
    torch.manual_seed(203)
    input_ids = torch.randint(0, 128, (1, seq_len))
    targets = torch.randint(0, 128, (1, seq_len))
    pos_u = torch.tensor([0, 2, 5, 9, 12, 16, 19, 22], dtype=torch.long)
    pos_s = torch.tensor([16, 19, 22], dtype=torch.long)
    mask = torch.zeros(seq_len, dtype=torch.bool)
    mask[pos_u] = True

    with CDWBContext(model_ref, mask):
        h_ref = model_ref.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_ref = cdwb_selective_ce_loss(h_ref, model_ref.lm_head.weight, targets, pos_s)
        loss_ref.backward()

    with CDWBPackedContext(model_u, mask, kv_storage="exact", u_checkpointing=True, backend="ref"):
        h_u = model_u.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_u = cdwb_selective_ce_loss(h_u, model_u.lm_head.weight, targets, pos_s)
        loss_u.backward()

    checked = 0
    for (n_r, p_r), (n_u, p_u) in zip(model_ref.named_parameters(), model_u.named_parameters()):
        assert n_r == n_u
        if not p_r.requires_grad:
            assert p_u.grad is None
            continue
        assert p_r.grad is not None and p_u.grad is not None, f"Missing grad on {n_r}"
        torch.testing.assert_close(p_u.grad, p_r.grad, rtol=1e-4, atol=1e-4)
        checked += 1
    assert checked > 0


def test_harvest_during_scoring_pass_rejects_oob_decision_indices() -> None:
    """`harvest_during_scoring_pass` must reject decision positions outside [0, T-2] so every
    returned decision index is valid for indexing `old_log_probs` of length T-1.
    """
    model = _make_tiny_qwen3(seed=210)
    seq_len = 16
    torch.manual_seed(211)
    input_ids = torch.randint(0, 128, (1, seq_len))

    with pytest.raises(ValueError, match=r"\[0, 14\]"):
        harvest_during_scoring_pass(
            model,
            input_ids,
            decision_indices=torch.tensor([15], dtype=torch.long),
            num_hops=1,
            backend="ref",
        )

    with pytest.raises(ValueError, match=r"\[0, 14\]"):
        harvest_during_scoring_pass(
            model,
            input_ids,
            decision_indices=torch.tensor([-1, 5], dtype=torch.long),
            num_hops=1,
            backend="ref",
        )

    ok = harvest_during_scoring_pass(
        model,
        input_ids,
        decision_indices=torch.tensor([3, 14], dtype=torch.long),
        num_hops=1,
        backend="ref",
    )
    assert ok.old_log_probs.shape == (seq_len - 1,)
    # Every returned decision index safely indexes old_log_probs.
    gathered = ok.old_log_probs[ok.decision_indices]
    assert gathered.shape == (2,)
    assert torch.isfinite(gathered).all()


def test_build_nested_causal_cone_package_export_and_budget_invariants() -> None:
    """`build_nested_causal_cone` is exported from top-level `cdwb`, enforces top-down nesting
    `S ⊆ U_{L-1} ⊆ ... ⊆ U_0`, and `_solve_monotone_prefix_budget` respects the exact budget.
    """
    import cdwb
    from cdwb.selection import _solve_monotone_prefix_budget

    assert hasattr(cdwb, "build_nested_causal_cone")
    torch.manual_seed(220)
    per_layer = torch.rand(4, 32)
    s = torch.tensor([20, 25, 30], dtype=torch.long)
    masks = cdwb.build_nested_causal_cone(per_layer, s, target_ratio=0.25)
    assert masks.shape == (4, 32)
    assert bool(masks[:, s].all().item())
    # Monotone top-down nesting: U_{l+1} ⊆ U_l for every l.
    for ell in range(3):
        assert bool((~masks[ell + 1] | masks[ell]).all().item())
    # Mean layer budget matches round(0.25 * 32) = 8.
    assert int(masks.sum().item()) == 4 * 8

    # Budget safety on non-concave counterexample [[6, 0], [0, 10]] with budget=2.
    scores = torch.tensor([[6.0, 0.0], [0.0, 10.0]])
    ends = _solve_monotone_prefix_budget(scores, total_slots=2)
    assert int(ends.sum().item()) <= 2
    assert bool((ends >= 0).all().item()) and bool((ends <= 2).all().item())








