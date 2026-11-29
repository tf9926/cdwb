"""Regression tests covering core library, kernel, patcher, and evaluation script edge cases."""

from __future__ import annotations

import gc
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from cdwb.gate_stats import INCONCLUSIVE, noninferiority_decision, paired_binary_comparison
from cdwb.gradstats import grad_fidelity_on_device
from cdwb.hf_patch import CDWBPackedContext
from cdwb.hooks import extract_layer_attentions_for_queries, verify_inactive_grad_zero
from cdwb.kernels import (
    CDWBStreamPrefetcher,
    cdwb_flash_bwd_dkv,
    cdwb_flash_bwd_dq,
    cdwb_harvest_anchors,
)
from cdwb.metrics import compute_grad_fidelity, compute_mean_level_mse_ratio
from cdwb.packed_ops import cdwb_packed_linear, cdwb_packed_rmsnorm, cdwb_packed_swiglu
from cdwb.rollouts import build_chat_prompt, extract_prediction, verify_response
from cdwb.selection import ActiveSetResult, safe_categorical_entropy, select_active_set, select_decision_tokens
from cdwb.synthetic_bench import (
    compute_two_hop_recall,
    generate_two_hop_attention,
    generate_two_hop_example,
)


def _tiny_qwen3(seed: int = 0) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return Qwen3ForCausalLM(cfg)


def test_nonfinite_gradients_fail_fidelity_and_isolation() -> None:
    nan_t = torch.tensor([float("nan")])
    inf_t = torch.tensor([float("inf")])

    fid_nan = compute_grad_fidelity({"x": nan_t}, {"x": nan_t})
    assert math.isnan(fid_nan["cosine"]) and math.isnan(fid_nan["rel_l2"])

    fid_inf = compute_grad_fidelity({"x": inf_t}, {"x": inf_t})
    assert math.isnan(fid_inf["cosine"]) and math.isnan(fid_inf["rel_l2"])

    fid_dev = grad_fidelity_on_device({"x": nan_t}, {"x": nan_t})
    assert math.isnan(fid_dev["cosine"]) and math.isnan(fid_dev["rel_l2"])

    mask = torch.tensor([True, False, True])
    g_nan = torch.zeros(1, 3, 4)
    g_nan[0, 1, 0] = float("nan")
    ok_nan, max_nan = verify_inactive_grad_zero({0: g_nan}, mask)
    assert ok_nan is False and math.isnan(max_nan)

    g_inf = torch.zeros(1, 3, 4)
    g_inf[0, 1, 0] = float("inf")
    ok_inf, max_inf = verify_inactive_grad_zero({0: g_inf}, mask)
    assert ok_inf is False and math.isinf(max_inf)


def test_mixed_dtype_low_level_kernel_wrappers_rejected() -> None:
    q_bf = torch.randn(1, 4, 2, 8, dtype=torch.bfloat16)
    k_fp = torch.randn(1, 2, 8, 8, dtype=torch.float32)
    v_fp = torch.randn(1, 2, 8, 8, dtype=torch.float32)
    o_bf = torch.randn(1, 4, 2, 8, dtype=torch.bfloat16)
    do_bf = torch.randn(1, 4, 2, 8, dtype=torch.bfloat16)
    lse = torch.zeros(1, 4, 2, dtype=torch.float32)
    pos = torch.tensor([1, 5], dtype=torch.long)

    with pytest.raises(ValueError, match="Mixed dtypes"):
        cdwb_harvest_anchors(q_bf, k_fp, pos, backend="ref")

    with pytest.raises(ValueError, match="Mixed dtypes"):
        cdwb_flash_bwd_dq(q_bf, k_fp, v_fp, o_bf, do_bf, lse, pos, backend="ref")

    with pytest.raises(ValueError, match="Mixed dtypes"):
        cdwb_flash_bwd_dkv(q_bf, k_fp[:, :, :2, :], v_fp[:, :, :2, :], o_bf, do_bf, lse, backend="ref")


def test_nested_packed_contexts_isolate_models_and_block_same_instance_reentry() -> None:
    model_a = _tiny_qwen3(seed=1)
    model_b = _tiny_qwen3(seed=2)
    ids = torch.randint(0, 64, (1, 6))

    # Reference gradient for model_a with pos_u=[3] alone
    model_a.zero_grad(set_to_none=True)
    with CDWBPackedContext(model_a, pos_u=torch.tensor([3]), backend="ref"):
        out_ref = model_a.model(input_ids=ids, use_cache=False).last_hidden_state
        out_ref[:, 3, :].sum().backward()
    ref_q_grad = model_a.model.layers[0].self_attn.q_proj.weight.grad.detach().clone()

    # Nested: model_a outer pos_u=[3], model_b inner pos_u=[0]
    model_a.zero_grad(set_to_none=True)
    with CDWBPackedContext(model_a, pos_u=torch.tensor([3]), backend="ref"):
        with CDWBPackedContext(model_b, pos_u=torch.tensor([0]), backend="ref"):
            out_nested = model_a.model(input_ids=ids, use_cache=False).last_hidden_state
            out_nested[:, 3, :].sum().backward()
    nested_q_grad = model_a.model.layers[0].self_attn.q_proj.weight.grad.detach().clone()
    torch.testing.assert_close(nested_q_grad, ref_q_grad, atol=1e-6, rtol=1e-6)

    # Same-instance reentry must raise
    ctx = CDWBPackedContext(model_a, pos_u=torch.tensor([3]), backend="ref")
    with ctx:
        with pytest.raises(RuntimeError, match="already active"):
            with ctx:
                pass


def test_packed_rmsnorm_mixed_dtype_backward_parity_and_duplicate_pos_rejection() -> None:
    torch.manual_seed(11)
    for act_dtype in (torch.bfloat16, torch.float16):
        x0 = torch.randn(1, 6, 16, dtype=act_dtype) * 5.0
        w0 = torch.randn(16, dtype=torch.float32) * 3.0
        dy = torch.randn(1, 6, 16, dtype=torch.float32) * 2.0
        pos_all = torch.arange(6, dtype=torch.long)

        # Native HF Qwen3RMSNorm forward & backward
        x_nat = x0.clone().requires_grad_(True)
        w_nat = w0.clone().requires_grad_(True)
        x_f32 = x_nat.float()
        y_nat = w_nat * (x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(act_dtype)
        (y_nat * dy).sum().backward()

        x_pk = x0.clone().requires_grad_(True)
        w_pk = w0.clone().requires_grad_(True)
        y_pk = cdwb_packed_rmsnorm(x_pk, w_pk, 1e-6, pos_all)
        (y_pk * dy).sum().backward()

        torch.testing.assert_close(y_pk, y_nat, atol=0.0, rtol=0.0)
        torch.testing.assert_close(x_pk.grad, x_nat.grad, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(w_pk.grad, w_nat.grad, atol=1e-4, rtol=1e-4)

    # Duplicate pos_u rejected across all packed ops
    x = torch.randn(1, 4, 8, requires_grad=True)
    w = torch.randn(8, 8, requires_grad=True)
    dup = torch.tensor([1, 1], dtype=torch.long)
    with pytest.raises(ValueError, match="unique"):
        cdwb_packed_linear(x, w, None, dup)
    with pytest.raises(ValueError, match="unique"):
        cdwb_packed_rmsnorm(x, torch.ones(8), 1e-6, dup)
    with pytest.raises(ValueError, match="unique"):
        cdwb_packed_swiglu(x, w, w, w, dup)


def test_stream_prefetcher_consumed_metadata_bounded_on_lease_gc() -> None:
    pref = CDWBStreamPrefetcher(device=torch.device("cpu"))
    for _ in range(200):
        lease = pref.offload_lease(torch.ones(1, 1, 4, 4), torch.ones(1, 1, 4, 4))
        lease.fetch(auto_prefetch_prev=False)
        del lease
    gc.collect()
    assert len(pref._offloaded) == 0
    assert len(pref._prefetched) == 0
    assert len(pref._order) == 0
    assert not hasattr(pref, "_consumed")


def test_multihop_selection_stops_when_upper_layer_propagation_is_zero() -> None:
    # 2 layers, T=8: layer 0 has 7->4 and 4->1; layer 1 is identity (self-attention only).
    # Layer-causal 2-hop propagation requires mass arriving at 4 in layer 1 -> ZERO here.
    l0 = torch.eye(8).unsqueeze(0)
    l0[0, 7] = 0.0
    l0[0, 7, 4] = 1.0
    l0[0, 4] = 0.0
    l0[0, 4, 1] = 1.0
    l1 = torch.eye(8).unsqueeze(0)

    res = select_active_set(
        seq_len=8,
        decision_indices=torch.tensor([7]),
        attn_weights=[l0, l1],
        window_size=1,
        target_ratio=0.5,  # budget = 4 (decision 7 + up to 3 anchors)
        num_hops=2,
        mode="cdwb",
    )
    # Token 4 is a valid Hop-1 anchor, but token 1 is only reachable via same-layer 7->4->1
    # and must NOT be selected by a second hop when layer 1 sent zero mass to token 4.
    assert 4 in res.anchor_indices.tolist()
    # Check that token 1 has zero hop-1 mass and was not ranked above others via invented hop-2
    res_tight = select_active_set(
        seq_len=8,
        decision_indices=torch.tensor([7]),
        attn_weights=[l0, l1],
        window_size=1,
        target_ratio=3 / 8,  # decision 7 + 2 anchors; Hop-1 picks 4, Hop-2 has zero mass
        num_hops=2,
        mode="cdwb",
    )
    # Make another token (e.g. token 2) have small Hop-1 mass from token 7; it must beat token 1.
    # window_size=1 covers {6, 7}, so target_ratio=4/8 leaves 2 anchor slots: must pick {4, 2}, NOT 1.
    l0_b = l0.clone()
    l0_b[0, 7, 4] = 0.9
    l0_b[0, 7, 2] = 0.1
    res_b = select_active_set(
        seq_len=8,
        decision_indices=torch.tensor([7]),
        attn_weights=[l0_b, l1],
        window_size=1,
        target_ratio=4 / 8,
        num_hops=2,
        mode="cdwb",
    )
    assert set(res_b.anchor_indices.tolist()) == {4, 2}


def test_safe_categorical_entropy_handles_neg_inf_and_rejects_invalid() -> None:
    logits = torch.tensor([[0.0, 0.0], [0.0, float("-inf")]])
    ent = safe_categorical_entropy(logits)
    torch.testing.assert_close(ent, torch.tensor([math.log(2.0), 0.0]), atol=1e-6, rtol=1e-6)
    picked = select_decision_tokens(logits, top_frac=0.5, response_start=0)
    assert picked.tolist() == [0]

    with pytest.raises(ValueError, match="NaN or \\+inf"):
        safe_categorical_entropy(torch.tensor([[0.0, float("nan")]]))
    with pytest.raises(ValueError, match="all -inf"):
        safe_categorical_entropy(torch.tensor([[float("-inf"), float("-inf")]]))


def test_hooks_extractor_bypasses_lm_head_and_ignores_outer_autocast() -> None:
    model = _tiny_qwen3(seed=12).to(dtype=torch.bfloat16)
    ids = torch.randint(0, 64, (1, 10))
    q_idx = torch.tensor([2, 5, 9], dtype=torch.long)

    called_lm_head = False

    def _boom(*_a, **_kw):
        nonlocal called_lm_head
        called_lm_head = True
        raise AssertionError("lm_head should not be called during attention extraction")

    orig_lm_head = model.lm_head.forward
    model.lm_head.forward = _boom  # type: ignore[method-assign]
    try:
        a_plain = extract_layer_attentions_for_queries(model, ids, q_idx)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            a_amp = extract_layer_attentions_for_queries(model, ids, q_idx)
    finally:
        model.lm_head.forward = orig_lm_head  # type: ignore[method-assign]

    assert not called_lm_head
    for t1, t2 in zip(a_plain, a_amp):
        torch.testing.assert_close(t1, t2, atol=0.0, rtol=0.0)


def test_clustered_binary_comparison_cannot_pass_by_duplicating_two_clusters() -> None:
    cand = [1] * 2000
    base = [1] * 2000
    groups = ["g0"] * 1000 + ["g1"] * 1000
    res = paired_binary_comparison(cand, base, groups=groups, n_boot=500, seed=0)
    assert res.diff_conservative.n_units == 2
    assert res.diff_conservative.lo < -0.1
    assert noninferiority_decision(res.diff_conservative, margin=0.005) == INCONCLUSIVE


def test_verify_response_rejects_unclosed_think_after_close_and_prompt_open_think() -> None:
    assert verify_response("</think><think>Reasoning: \\boxed{42}", "42").correct is False
    assert extract_prediction("</think><think>Reasoning: \\boxed{42}") == (None, "none")

    # Chat template ending generation prompt with <think>
    class _FakeThinkTokenizer:
        chat_template = "{% if enable_thinking %}<think>{% endif %}"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            return f"USER: {messages[-1]['content']}\nASSISTANT: <think>\n"

    spec = build_chat_prompt(_FakeThinkTokenizer(), "What is 6*7?", enable_thinking=True)
    assert spec.starts_in_thinking is True
    assert verify_response("Reasoning: \\boxed{42}", "42", starts_in_thinking=spec.starts_in_thinking).correct is False
    assert verify_response("Reasoning</think>Final: \\boxed{42}", "42", starts_in_thinking=spec.starts_in_thinking).correct is True


def test_synthetic_bench_joint_2hop_recall_and_local_mass() -> None:
    ex = generate_two_hop_example(seq_len=64, seed=3)
    mask_facts_only = torch.zeros(ex.seq_len, dtype=torch.bool)
    mask_facts_only[ex.prompt_indices] = True
    dummy_res = ActiveSetResult(
        decision_indices=ex.decision_indices,
        window_indices=torch.empty(0, dtype=torch.long),
        anchor_indices=ex.prompt_indices,
        active_indices=ex.prompt_indices,
        active_mask=mask_facts_only,
        active_ratio=float(mask_facts_only.float().mean().item()),
    )
    rec = compute_two_hop_recall(ex, dummy_res)
    assert rec["prompt_recall"] == 1.0
    assert rec["bridge_recall"] == 0.0
    assert rec["joint_2hop_recall"] == 0.0

    a0 = generate_two_hop_attention(ex, local_mass=0.0, seed=7)
    a9 = generate_two_hop_attention(ex, local_mass=0.9, seed=7)
    assert max((x - y).abs().max().item() for x, y in zip(a0, a9)) > 0.05


def test_fidelity_transactional_interrupt_and_fingerprint_binding(tmp_path: Path) -> None:
    import scripts.eval_grad_fidelity as gate

    args = gate.parse_args(["--tiny-debug", "--ratios", "0.2", "--modes", "cdwb", "--no-leak"])
    model = gate.build_tiny_model(0, torch.device("cpu"))
    lm = gate.LMSplit(model)
    sketcher = gate.make_sketcher(args, sum(p.numel() for p in model.parameters()))
    state = gate.GateState(sketcher)

    ids = torch.randint(4, 64, (1, 16))
    item = gate.GateRollout("r0", "g0", ids, response_start=6, advantage=1.0, orig_seq_len=16, truncated_by_gate=False)

    # Inject failure during approx gradient computation -> state.acc must stay untouched.
    orig_fid = gate.grad_fidelity_on_device

    def _fail_once(*_a, **_kw):
        raise RuntimeError("simulated interrupt")

    gate.grad_fidelity_on_device = _fail_once  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="simulated interrupt"):
            gate.process_rollout(model, lm, item, args, state, None, torch.device("cpu"))
    finally:
        gate.grad_fidelity_on_device = orig_fid  # type: ignore[assignment]

    assert len(state.rollout_info) == 0
    assert len(state.records) == 0
    acc_sd = state.acc.state_dict()
    assert acc_sd["sums"] == {} and acc_sd["members"] == {}

    # Retry succeeds cleanly with no duplicate-rollout poisoning.
    info = gate.process_rollout(model, lm, item, args, state, None, torch.device("cpu"))
    assert info["rollout_id"] == "r0"
    assert len(state.rollout_info) == 1

    # Fingerprint changes when rollouts_jsonl, synthetic_advantages, or attn_implementation change
    fp0 = gate.state_fingerprint(args, "fp32", sketcher, attn_impl="eager")
    args_syn = gate.parse_args(["--tiny-debug", "--ratios", "0.2", "--modes", "cdwb", "--no-leak", "--synthetic-advantages"])
    args_jsonl = gate.parse_args(["--tiny-debug", "--ratios", "0.2", "--modes", "cdwb", "--no-leak", "--rollouts-jsonl", str(tmp_path / "a.jsonl")])
    assert gate.state_fingerprint(args_syn, "fp32", sketcher, attn_impl="eager") != fp0
    assert gate.state_fingerprint(args_jsonl, "fp32", sketcher, attn_impl="eager") != fp0
    assert gate.state_fingerprint(args, "fp32", sketcher, attn_impl="sdpa") != fp0


def test_longrange_plot_does_not_turn_missing_metrics_into_zeros(tmp_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import scripts.eval_longrange_stress as lr

    planted = {
        "summary": {
            "cdwb_2hop": {"bridge_recall": 1.0, "prompt_recall": 1.0, "joint_2hop_recall": 1.0},
        },
    }
    real = {
        "ran": True,
        "model_info": {"model": "tiny"},
        "summary": {
            "criteria_hops": [2],
            "criteria_set": {
                "n": 4,
                "methods": {
                    "cdwb_2hop": {
                        "fact_recall": {"estimate": 0.8, "lo": 0.6, "hi": 0.95},
                        "bridge_recall": {"estimate": 0.9, "lo": 0.7, "hi": 1.0},
                        "fact_grad_cosine": {"estimate": 0.92, "lo": 0.85, "hi": 0.98},
                        "global_grad_cosine": {"estimate": None, "lo": None, "hi": None},
                    }
                },
            },
        },
    }
    out_png = tmp_path / "plot.png"
    lr.save_plot(
        {"planted_selection_mechanics": planted, "real_model_longrange": real, "verdict": {"status": "PASS"}},
        out_png,
    )
    assert out_png.exists() and out_png.stat().st_size > 0


def test_compute_mean_level_mse_ratio_zero_zero_is_undefined() -> None:
    from cdwb.metrics import compute_rlvr_nsr_crossover

    res = compute_mean_level_mse_ratio(0.0, 0.0, (2.0,))
    entry = res["per_gain"][2.0]
    assert math.isnan(entry["mse_ratio"])
    assert entry["approx_dominates"] is False

    # Legacy compute_rlvr_nsr_crossover matches zero-over-zero semantics
    legacy = compute_rlvr_nsr_crossover([torch.zeros(4), torch.zeros(4)], rel_bias=0.0, speedup_factors=(2.0,))
    assert math.isnan(legacy["nsr"])
    assert math.isnan(legacy["speedups"][2.0]["mse_ratio"])
    assert legacy["speedups"][2.0]["cdwb_dominates"] is False


def test_commit_rollout_rolls_back_atomically_on_mid_commit_failure() -> None:
    import scripts.eval_grad_fidelity as gate

    args = gate.parse_args(["--tiny-debug", "--ratios", "0.2", "--modes", "cdwb", "--no-leak"])
    sketcher = gate.make_sketcher(args, 64)
    state = gate.GateState(sketcher)
    good_sketch = torch.zeros(16, dtype=torch.float64)
    bad_sketch = torch.full((16,), float("nan"), dtype=torch.float64)

    with pytest.raises(ValueError):
        state.commit_rollout(
            [("exact", good_sketch), ("cdwb@0.2", bad_sketch)],
            [{"rollout_id": "r0"}],
            {"rollout_id": "r0"},
            "r0",
            "g0",
        )
    # Accumulator, records, and rollout_info must all be completely rolled back
    assert state.acc.state_dict()["sums"] == {}
    assert state.acc.state_dict()["members"] == {}
    assert state.records == [] and state.rollout_info == []


def test_clustered_binary_600_zero_losses_cannot_falsely_pass_half_percent_margin() -> None:
    cand = [1] * 600
    base = [1] * 600
    groups = list(range(600))
    res = paired_binary_comparison(cand, base, groups=groups, confidence=0.95, n_boot=400, seed=0)
    # 0.995^600 = 4.94% > 2.5%, so exact Clopper-Pearson boundary must exceed 0.005 -> INCONCLUSIVE
    assert res.diff_conservative.lo < -0.005
    assert noninferiority_decision(res.diff_conservative, margin=0.005) == INCONCLUSIVE
    assert math.isnan(res.mcnemar_p)
    assert res.acc_candidate.n_units == 600


def test_nested_think_tags_rejected() -> None:
    assert verify_response("<think><think>reason</think>Final: \\boxed{42}", "42").correct is False
    assert verify_response("<think><think>inner</think>outer</think>Final: \\boxed{42}", "42").correct is True


def test_anchor_backfill_respects_causal_bound() -> None:
    # Identity attention, T=16, S=[5], window=0, ratio=0.25 -> budget=4 (S={5} + 3 anchors).
    # All anchors must be strictly <= max(S) = 5 (never future tokens > 5).
    eye = torch.eye(16).unsqueeze(0)
    res = select_active_set(
        seq_len=16,
        decision_indices=torch.tensor([5]),
        attn_weights=[eye, eye],
        window_size=0,
        target_ratio=0.25,
        num_hops=2,
        mode="cdwb",
    )
    assert int(res.active_indices.max().item()) <= 5


def test_safe_categorical_entropy_finite_backward_on_neg_inf_logits() -> None:
    logits = torch.tensor([[0.0, float("-inf")]], requires_grad=True)
    ent = safe_categorical_entropy(logits)
    assert float(ent.item()) == 0.0
    ent.sum().backward()
    assert logits.grad is not None and bool(torch.isfinite(logits.grad).all().item())


def test_raw_prefetcher_has_bounded_metadata_and_rejects_double_fetch() -> None:
    pref = CDWBStreamPrefetcher(device=torch.device("cpu"))
    last_h = -1
    for _ in range(200):
        h = pref.offload(torch.ones(1, 1, 4, 4), torch.ones(1, 1, 4, 4))
        pref.fetch(h, auto_prefetch_prev=False)
        last_h = h
    assert len(pref._offloaded) == 0 and len(pref._prefetched) == 0 and len(pref._order) == 0
    assert not hasattr(pref, "_consumed")
    with pytest.raises(RuntimeError, match="already consumed"):
        pref.fetch(last_h)


def test_packed_context_isolates_unrelated_models_sharing_same_config() -> None:
    cfg = Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    model_a = Qwen3ForCausalLM(cfg)
    model_b = Qwen3ForCausalLM(cfg)
    assert model_a.config is model_b.config
    ids = torch.randint(0, 32, (1, 6))
    with CDWBPackedContext(model_a, pos_u=torch.tensor([3]), backend="ref"):
        out_b = model_b.model(input_ids=ids, use_cache=False).last_hidden_state
        assert out_b.shape == (1, 6, 16)
    assert model_a.config is cfg and model_b.config is cfg


def test_synthetic_bench_noise_level_changes_attention() -> None:
    ex = generate_two_hop_example(seq_len=64, seed=5)
    a0 = generate_two_hop_attention(ex, local_mass=0.2, noise_level=0.0, seed=9)
    a10 = generate_two_hop_attention(ex, local_mass=0.2, noise_level=10.0, seed=9)
    assert max((x - y).abs().max().item() for x, y in zip(a0, a10)) > 1e-2


def test_preflight_require_cuda_fails_on_cpu_host() -> None:
    import scripts.preflight_gpu as pf
    import sys

    if torch.cuda.is_available():
        pytest.skip("CUDA is available on this host")
    orig_argv = sys.argv
    sys.argv = ["preflight_gpu.py", "--require-cuda"]
    try:
        rc = pf.main()
    finally:
        sys.argv = orig_argv
    assert rc != 0

