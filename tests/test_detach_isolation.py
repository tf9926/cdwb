"""Verification suite for CDWB multi-layer KV-detach isolation & attention extraction.

Tests:
  (a) 100% bit-identical forward logits under CDWBContext (eager & SDPA, Qwen2 & Llama, GQA 4:1).
  (b) Exact zero hidden-state gradients on ~active_mask at EVERY layer (max_abs < 1e-7)
      for both 1D [T] and 2D [B, T] masks when loss is supported on S ⊆ U.
  (c) Exact parameter gradient equality when active_mask is all-True.
  (d) Monotonic decrease in gradient truncation error & adjoint-weighted leak as |U|/T -> 1.
  (e) Numerical agreement between fast O(|Q|*T) extract_layer_attentions_for_queries and
      exact HuggingFace output_attentions=True.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from cdwb.hooks import (
    CDWBContext,
    extract_layer_attentions_for_queries,
    get_decoder_layers,
    verify_inactive_grad_zero,
)
from cdwb.metrics import compute_adjoint_weighted_leak, compute_grad_fidelity
from cdwb.selection import select_active_set, select_decision_tokens


def _make_tiny_qwen2(seed: int = 0, attn_implementation: str = "eager") -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,  # GQA 4:1
        max_position_embeddings=256,
        tie_word_embeddings=True,
        attn_implementation=attn_implementation,
    )
    model = Qwen2ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    return model


def _make_tiny_llama(seed: int = 1, attn_implementation: str = "eager") -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,  # GQA 4:1
        max_position_embeddings=256,
        tie_word_embeddings=True,
        attn_implementation=attn_implementation,
    )
    model = LlamaForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    return model


def _loss_on_indices(logits: torch.Tensor, input_ids: torch.Tensor, s_idx: torch.Tensor) -> torch.Tensor:
    """Next-token policy-gradient-style loss strictly supported on positions s_idx < T - 1."""
    sel_logits = logits[:, s_idx, :]  # [B, |S|, V]
    targets = input_ids[:, s_idx + 1]  # [B, |S|]
    log_probs = F.log_softmax(sel_logits, dim=-1)
    token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return -token_lp.mean()


def _snapshot_param_grads(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad and p.grad is not None
    }


@pytest.mark.parametrize("arch", ["qwen2", "llama"])
@pytest.mark.parametrize("attn_impl", ["eager", "sdpa"])
def test_bit_identical_forward_and_zero_inactive_grads(arch: str, attn_impl: str) -> None:
    model = (
        _make_tiny_qwen2(seed=7, attn_implementation=attn_impl)
        if arch == "qwen2"
        else _make_tiny_llama(seed=7, attn_implementation=attn_impl)
    )
    seq_len = 48
    torch.manual_seed(101)
    input_ids = torch.randint(4, 128, (1, seq_len), dtype=torch.long)

    # Decision tokens S ⊆ U, strictly < T - 1.
    s_idx = torch.tensor([20, 35, 44], dtype=torch.long)
    active_mask = torch.zeros(seq_len, dtype=torch.bool)
    for t in s_idx.tolist():
        active_mask[max(0, t - 3) : t + 1] = True
    active_mask[0:4] = True  # prompt anchors

    # Exact forward reference (no hooks).
    with torch.no_grad():
        ref_logits = model(input_ids=input_ids, use_cache=False).logits.clone()

    model.zero_grad(set_to_none=True)
    with CDWBContext(model, active_mask, record_hidden_grads=True) as ctx:
        out = model(input_ids=input_ids, use_cache=False)
        cdwb_logits = out.logits
        # (a) 100% bit-identical forward logits.
        assert torch.equal(cdwb_logits.detach(), ref_logits), (
            f"Forward logits drifted under CDWBContext ({arch}/{attn_impl}): "
            f"max_diff={(cdwb_logits.detach() - ref_logits).abs().max().item():.3e}"
        )
        loss = _loss_on_indices(cdwb_logits, input_ids, s_idx)
        loss.backward()

    # (b) Exact zero hidden-state gradients on ~active_mask at EVERY layer.
    num_layers = len(get_decoder_layers(model))
    assert set(ctx.hidden_grads.keys()) == set(range(num_layers))
    is_zero, max_abs = verify_inactive_grad_zero(ctx.hidden_grads, active_mask, atol=1e-7)
    assert is_zero, f"Inactive hidden grad non-zero ({arch}/{attn_impl}): max_abs={max_abs:.3e}"
    assert max_abs < 1e-7

    # Also sanity-check that active positions DO receive non-zero gradients.
    active_max = max(float(g[:, active_mask, :].abs().max().item()) for g in ctx.hidden_grads.values())
    assert active_max > 1e-5, "Active positions unexpectedly received zero gradient."


def test_batched_2d_active_mask_isolation() -> None:
    model = _make_tiny_qwen2(seed=13, attn_implementation="eager")
    bsz, seq_len = 2, 32
    torch.manual_seed(202)
    input_ids = torch.randint(4, 128, (bsz, seq_len), dtype=torch.long)

    # Distinct active masks per batch item, each containing its own decision token.
    mask_bt = torch.zeros((bsz, seq_len), dtype=torch.bool)
    s_b0 = torch.tensor([12, 24], dtype=torch.long)
    s_b1 = torch.tensor([16, 28], dtype=torch.long)
    mask_bt[0, [0, 1, 10, 11, 12, 22, 23, 24]] = True
    mask_bt[1, [2, 3, 14, 15, 16, 26, 27, 28]] = True

    with torch.no_grad():
        ref_logits = model(input_ids=input_ids, use_cache=False).logits.clone()

    model.zero_grad(set_to_none=True)
    with CDWBContext(model, mask_bt, record_hidden_grads=True) as ctx:
        out = model(input_ids=input_ids, use_cache=False)
        assert torch.equal(out.logits.detach(), ref_logits)
        lp0 = F.log_softmax(out.logits[0, s_b0, :], dim=-1).gather(-1, input_ids[0, s_b0 + 1].unsqueeze(-1)).mean()
        lp1 = F.log_softmax(out.logits[1, s_b1, :], dim=-1).gather(-1, input_ids[1, s_b1 + 1].unsqueeze(-1)).mean()
        (-(lp0 + lp1)).backward()

    is_zero, max_abs = verify_inactive_grad_zero(ctx.hidden_grads, mask_bt, atol=1e-7)
    assert is_zero and max_abs < 1e-7


def test_all_true_mask_matches_exact_gradients() -> None:
    model = _make_tiny_qwen2(seed=21, attn_implementation="eager")
    seq_len = 40
    torch.manual_seed(303)
    input_ids = torch.randint(4, 128, (1, seq_len), dtype=torch.long)
    s_idx = torch.tensor([15, 25, 37], dtype=torch.long)

    # Exact baseline.
    model.zero_grad(set_to_none=True)
    out_ex = model(input_ids=input_ids, use_cache=False)
    _loss_on_indices(out_ex.logits, input_ids, s_idx).backward()
    exact_grads = _snapshot_param_grads(model)

    # All-True CDWBContext.
    all_true = torch.ones(seq_len, dtype=torch.bool)
    model.zero_grad(set_to_none=True)
    with CDWBContext(model, all_true, record_hidden_grads=True) as ctx:
        out_cdwb = model(input_ids=input_ids, use_cache=False)
        _loss_on_indices(out_cdwb.logits, input_ids, s_idx).backward()
    cdwb_grads = _snapshot_param_grads(model)

    assert set(exact_grads.keys()) == set(cdwb_grads.keys())
    for name in exact_grads:
        diff = float((exact_grads[name] - cdwb_grads[name]).abs().max().item())
        assert diff < 1e-6, f"Param {name} differed under all-True mask: max_diff={diff:.3e}"

    fid = compute_grad_fidelity(exact_grads, cdwb_grads)
    assert fid["cosine"] > 0.999999
    assert fid["rel_l2"] < 1e-6
    is_zero, max_abs = verify_inactive_grad_zero(ctx.hidden_grads, all_true, atol=1e-7)
    assert is_zero and max_abs == 0.0


def test_monotonic_error_and_leak_reduction_as_active_ratio_grows() -> None:
    """As nested active set U grows toward full sequence, rel_l2 and leak monotonically drop to 0."""
    model = _make_tiny_qwen2(seed=33, attn_implementation="eager")
    seq_len = 64
    torch.manual_seed(404)
    input_ids = torch.randint(4, 128, (1, seq_len), dtype=torch.long)

    with torch.no_grad():
        logits = model(input_ids=input_ids, use_cache=False).logits[0]
    s_idx = select_decision_tokens(logits[:-1], top_frac=0.08, response_start=12)
    # Include a near-end decision token so causal predecessors span the full sequence.
    s_idx = torch.unique(torch.cat([s_idx, torch.tensor([seq_len - 2], dtype=torch.long)]), sorted=True)
    attns_full = extract_layer_attentions_for_queries(model, input_ids, query_indices=None)

    # Exact reference grads.
    model.zero_grad(set_to_none=True)
    out_ex = model(input_ids=input_ids, use_cache=False)
    _loss_on_indices(out_ex.logits, input_ids, s_idx).backward()
    exact_grads = _snapshot_param_grads(model)

    # Construct strictly nested active sets by expanding budgets over the same CDWB ranking.
    ratios = [0.15, 0.40, 0.70, 1.00]
    rel_l2s: list[float] = []
    mean_leaks: list[float] = []
    prev_mask = torch.zeros(seq_len, dtype=torch.bool)

    for ratio in ratios:
        res = select_active_set(
            seq_len=seq_len,
            decision_indices=s_idx,
            attn_weights=attns_full,
            window_size=4,
            target_ratio=ratio,
            num_hops=2,
            mode="cdwb",
            prompt_end=12,
        )
        # Ensure strict nesting for monotonic theoretical convergence check.
        nested_mask = prev_mask | res.active_mask
        prev_mask = nested_mask

        model.zero_grad(set_to_none=True)
        with CDWBContext(model, nested_mask, record_hidden_grads=True) as ctx:
            out_ap = model(input_ids=input_ids, use_cache=False)
            _loss_on_indices(out_ap.logits, input_ids, s_idx).backward()

        is_zero, max_abs = verify_inactive_grad_zero(ctx.hidden_grads, nested_mask, atol=1e-7)
        assert is_zero and max_abs < 1e-7

        approx_grads = _snapshot_param_grads(model)
        fid = compute_grad_fidelity(exact_grads, approx_grads)
        leaks = compute_adjoint_weighted_leak(attns_full, ctx.hidden_grads, nested_mask)

        rel_l2s.append(fid["rel_l2"])
        mean_leaks.append(sum(leaks) / len(leaks))

    # Exact endpoint at ratio=1.0: zero error, zero leak.
    assert rel_l2s[-1] < 1e-6
    assert mean_leaks[-1] == pytest.approx(0.0, abs=1e-7)

    # Non-increasing mean leak and decreasing error from low -> high ratio.
    for i in range(len(ratios) - 1):
        assert mean_leaks[i + 1] <= mean_leaks[i] + 1e-6, f"Leak not monotonic: {mean_leaks}"
        assert rel_l2s[i + 1] <= rel_l2s[i] + 1e-6, f"rel_l2 increased: {rel_l2s}"
    assert rel_l2s[0] > 0.05 and rel_l2s[0] > rel_l2s[2] > rel_l2s[3] - 1e-6, f"rel_l2 not decreasing: {rel_l2s}"


def test_extract_layer_attentions_matches_hf_output_attentions() -> None:
    model = _make_tiny_qwen2(seed=55, attn_implementation="eager")
    seq_len = 36
    torch.manual_seed(505)
    input_ids = torch.randint(4, 128, (1, seq_len), dtype=torch.long)
    q_idx = torch.tensor([0, 7, 19, 35], dtype=torch.long)

    with torch.no_grad():
        hf_out = model(input_ids=input_ids, output_attentions=True, use_cache=False)

    fast_compact = extract_layer_attentions_for_queries(
        model, input_ids, query_indices=q_idx, squeeze_batch=True
    )
    fast_full = extract_layer_attentions_for_queries(
        model, input_ids, query_indices=None, squeeze_batch=True
    )

    assert len(fast_compact) == len(hf_out.attentions) == len(fast_full)
    for ell, ref_a in enumerate(hf_out.attentions):
        ref_slice = ref_a[0, :, q_idx, :].float()
        assert fast_compact[ell].shape == ref_slice.shape
        assert torch.allclose(fast_compact[ell], ref_slice, atol=1e-5, rtol=1e-5)
        assert torch.allclose(fast_full[ell], ref_a[0].float(), atol=1e-5, rtol=1e-5)
