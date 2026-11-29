"""Verification suite for CDWB selection, metrics, 2-hop benchmark & script smoke tests.

Tests:
  - `select_decision_tokens` (2D/3D logits, response_start masking, kl_scores weighting).
  - `select_active_set` (all 4 modes, S ⊆ U guarantee, compact+attn_query_fn parity,
    and 1-hop vs 2-hop anchor recovery on controllable 2-hop chains).
  - `compute_adjoint_weighted_leak` vs `compute_max_attention_leak` (showing ε̃_l < ε̄_max
    when uniform heads have low gradient sensitivity, plus full vs compact parity).
  - `estimate_propagation_gain` (Rademacher VJP probes).
  - `compute_rlvr_nsr_crossover` (Corollary 1 crossover threshold & dominance flip).
  - End-to-end `--tiny-debug` CLI smoke tests for the evaluation scripts.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from cdwb.metrics import (
    compute_adjoint_weighted_leak,
    compute_max_attention_leak,
    compute_rlvr_nsr_crossover,
    estimate_propagation_gain,
)
from cdwb.selection import select_active_set, select_decision_tokens
from cdwb.synthetic_bench import (
    TwoHopCausalTransformer,
    compute_two_hop_recall,
    evaluate_two_hop_gradient_recovery,
    generate_two_hop_attention,
    generate_two_hop_example,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_select_decision_tokens_entropy_and_kl() -> None:
    seq_len, vocab = 40, 16
    logits = torch.zeros((seq_len, vocab), dtype=torch.float32)
    # Make most tokens low-entropy (sharp peak at token 0), and positions [25, 31] high-entropy (uniform).
    logits[:, 0] = 10.0
    logits[25, :] = 0.0
    logits[31, :] = 0.0
    # Also make a prompt token (pos 3) uniform; it must be excluded by response_start=10.
    logits[3, :] = 0.0

    s = select_decision_tokens(logits, top_frac=2 / 30, response_start=10)
    assert s.dtype == torch.long
    assert (s >= 10).all()
    assert set(s.tolist()) == {25, 31}

    # 3D [1, T, V] input + kl_scores boosting token 20.
    kl = torch.zeros(seq_len, dtype=torch.float32)
    kl[20] = 20.0
    s_kl = select_decision_tokens(logits.unsqueeze(0), top_frac=1 / 30, kl_scores=kl, response_start=10)
    assert s_kl.tolist() == [20]


@pytest.mark.parametrize("mode", ["cdwb", "no_anchor", "window_zero", "random"])
def test_select_active_set_all_modes_invariants(mode: str) -> None:
    example = generate_two_hop_example(seq_len=96, seed=11)
    attns = generate_two_hop_attention(example, num_layers=4, num_heads=4, seed=11)

    res = select_active_set(
        seq_len=example.seq_len,
        decision_indices=example.decision_indices,
        attn_weights=attns,
        window_size=4,
        target_ratio=0.20,
        num_hops=2,
        mode=mode,
        prompt_end=example.prompt_end,
        seed=7,
    )
    assert res.active_mask.shape == (example.seq_len,)
    assert res.active_mask.dtype == torch.bool
    # S ⊆ U always holds.
    assert res.active_mask[example.decision_indices].all()
    assert res.active_indices.numel() == int(res.active_mask.sum().item())
    assert res.active_ratio == pytest.approx(res.active_indices.numel() / example.seq_len)
    assert res.active_ratio <= 0.25


def test_two_hop_beats_one_hop_and_compact_query_fn_parity() -> None:
    example = generate_two_hop_example(seq_len=128, num_prompt_facts=3, num_bridges=3, num_decisions=3, seed=5)
    attns_full = generate_two_hop_attention(example, num_layers=4, num_heads=4, seed=5)

    res_1hop = select_active_set(
        seq_len=example.seq_len,
        decision_indices=example.decision_indices,
        attn_weights=attns_full,
        window_size=3,
        target_ratio=0.20,
        num_hops=1,
        mode="cdwb",
        prompt_end=example.prompt_end,
    )
    res_2hop = select_active_set(
        seq_len=example.seq_len,
        decision_indices=example.decision_indices,
        attn_weights=attns_full,
        window_size=3,
        target_ratio=0.20,
        num_hops=2,
        mode="cdwb",
        prompt_end=example.prompt_end,
    )
    res_no_anchor = select_active_set(
        seq_len=example.seq_len,
        decision_indices=example.decision_indices,
        attn_weights=attns_full,
        window_size=3,
        target_ratio=0.20,
        num_hops=2,
        mode="no_anchor",
        prompt_end=example.prompt_end,
    )

    rec_1 = compute_two_hop_recall(example, res_1hop)
    rec_2 = compute_two_hop_recall(example, res_2hop)
    rec_na = compute_two_hop_recall(example, res_no_anchor)

    assert rec_2["bridge_recall"] == pytest.approx(1.0)
    assert rec_2["prompt_recall"] == pytest.approx(1.0)
    assert rec_2["prompt_recall"] > rec_1["prompt_recall"]
    assert rec_na["prompt_recall"] == pytest.approx(0.0)

    # Compact [H, |Q|, T] + attn_query_fn must reproduce full 2-hop selection identically.
    compact_init = [a[:, example.decision_indices, :] for a in attns_full]
    res_2hop_compact = select_active_set(
        seq_len=example.seq_len,
        decision_indices=example.decision_indices,
        attn_weights=compact_init,
        window_size=3,
        target_ratio=0.20,
        num_hops=2,
        mode="cdwb",
        prompt_end=example.prompt_end,
        query_indices=example.decision_indices,
        attn_query_fn=lambda q: [a[:, q, :] for a in attns_full],
    )
    assert torch.equal(res_2hop_compact.active_mask, res_2hop.active_mask)


def test_two_hop_causal_transformer_gradient_recovery() -> None:
    example = generate_two_hop_example(seq_len=96, num_prompt_facts=3, num_bridges=3, num_decisions=3, seed=19)
    model = TwoHopCausalTransformer(vocab_size=64, hidden_dim=32, num_layers=4, num_heads=4, seed=19)

    with torch.no_grad():
        attns = model(example.input_ids, example=example, return_attentions=True)["attentions"]

    res_1 = select_active_set(
        seq_len=example.seq_len,
        decision_indices=example.decision_indices,
        attn_weights=attns,
        window_size=3,
        target_ratio=0.20,
        num_hops=1,
        mode="cdwb",
    )
    res_2 = select_active_set(
        seq_len=example.seq_len,
        decision_indices=example.decision_indices,
        attn_weights=attns,
        window_size=3,
        target_ratio=0.20,
        num_hops=2,
        mode="cdwb",
    )

    m1 = evaluate_two_hop_gradient_recovery(model, example, res_1)
    m2 = evaluate_two_hop_gradient_recovery(model, example, res_2)

    assert m1["inactive_grad_zero"] and m2["inactive_grad_zero"]
    assert m1["forward_max_diff"] == pytest.approx(0.0, abs=1e-6)
    assert m2["forward_max_diff"] == pytest.approx(0.0, abs=1e-6)
    assert m2["prompt_recall"] > m1["prompt_recall"]
    assert m2["prompt_grad_cosine"] > m1["prompt_grad_cosine"] + 0.30


def test_adjoint_weighted_leak_tighter_than_max_leak_and_compact_parity() -> None:
    seq_len, num_heads, dim = 20, 2, 8
    active_mask = torch.zeros(seq_len, dtype=torch.bool)
    active_mask[[0, 1, 18, 19]] = True
    active_idx = active_mask.nonzero(as_tuple=False).squeeze(-1)

    # Head 0 (focused, high sensitivity): puts 95% mass on active tokens, 5% on inactive.
    # Head 1 (uniform/noisy, low sensitivity): puts 80% mass on inactive tokens.
    attn = torch.zeros((num_heads, seq_len, seq_len), dtype=torch.float32)
    for q in active_idx.tolist():
        attn[0, q, 0] = 0.95
        attn[0, q, 5] = 0.05
        attn[1, q, 0] = 0.20
        attn[1, q, 5] = 0.80

    # Also test token-level adjoint weighting: token 19 (high grad) has tiny leak vs token 1 (tiny grad).
    attn[0, 1, 0] = 0.40
    attn[0, 1, 5] = 0.60
    attn[0, 19, 0] = 0.98
    attn[0, 19, 5] = 0.02

    hidden_grad = torch.zeros((seq_len, dim), dtype=torch.float32)
    hidden_grad[0] = 0.01
    hidden_grad[1] = 0.01
    hidden_grad[18] = 1.0
    hidden_grad[19] = 10.0

    head_sens = [torch.tensor([10.0, 0.1], dtype=torch.float32)]

    w_leaks_full = compute_adjoint_weighted_leak([attn], {0: hidden_grad}, active_mask, head_sens)
    max_leaks = compute_max_attention_leak([attn], active_mask)

    assert max_leaks[0] == pytest.approx(0.80, abs=1e-5)
    assert w_leaks_full[0] < 0.10
    assert w_leaks_full[0] < max_leaks[0]

    # Compact [H, |U|, T] + [|U|, d] must yield identical value.
    attn_compact = attn[:, active_idx, :]
    w_leaks_compact = compute_adjoint_weighted_leak(
        [attn_compact], {0: hidden_grad[active_idx]}, active_mask, head_sens
    )
    assert w_leaks_compact[0] == pytest.approx(w_leaks_full[0], abs=1e-6)


def test_estimate_propagation_gain_and_nsr_crossover() -> None:
    # 1) Rademacher VJP probe on a tiny 2-layer Pre-LN-like stack.
    torch.manual_seed(0)
    seq_len, dim = 16, 8
    x0 = torch.randn((1, seq_len, dim), requires_grad=True)
    w1 = torch.randn((dim, dim)) * 0.2
    w2 = torch.randn((dim, dim)) * 0.2
    h1 = x0 + torch.tanh(x0 @ w1)
    h2 = h1 + torch.tanh(h1 @ w2)
    active_mask = torch.zeros(seq_len, dtype=torch.bool)
    active_mask[[0, 1, 14, 15]] = True

    gain_seq = estimate_propagation_gain([x0, h1, h2], active_mask, num_probes=6, seed=42)
    assert gain_seq["mean_gain"] > 0.0
    assert math.isfinite(gain_seq["max_gain"])
    assert set(gain_seq["per_layer_gain"].keys()) == {0, 1}

    # 2) Corollary 1 NSR crossover check.
    torch.manual_seed(7)
    signal = torch.ones(32)
    # 16 noisy batch gradients around `signal` -> predictable non-zero NSR.
    batch_grads = [signal + 4.0 * torch.randn(32) for _ in range(16)]
    res_low_bias = compute_rlvr_nsr_crossover(batch_grads, rel_bias=0.05, speedup_factors=(2.0, 2.5))
    assert res_low_bias["nsr"] > 0.5
    assert res_low_bias["speedups"][2.0]["cdwb_dominates"] is True
    assert res_low_bias["speedups"][2.0]["mse_ratio"] < 1.0

    # Large bias exceeding sqrt(1 - 1/2) * NSR should flip dominance to False.
    huge_bias = res_low_bias["nsr"] * 2.0
    res_high_bias = compute_rlvr_nsr_crossover(batch_grads, rel_bias=huge_bias, speedup_factors=(2.0,))
    assert res_high_bias["speedups"][2.0]["cdwb_dominates"] is False
    assert res_high_bias["speedups"][2.0]["mse_ratio"] > 1.0


@pytest.mark.parametrize(
    "script_name,extra_args,expected_files",
    [
        (
            "eval_grad_fidelity.py",
            ["--tiny-debug", "--ratios", "0.20,0.40"],
            ["grad_fidelity_results.json", "grad_fidelity_plot.png"],
        ),
        (
            "eval_longrange_stress.py",
            ["--tiny-debug"],
            ["longrange_stress.json", "longrange_stress.png"],
        ),
        (
            "run_grpo_pilot.py",
            ["--tiny-debug", "--num-steps", "2", "--group-size", "2", "--max-new-tokens", "12"],
            ["grpo_pilot_results.json"],
        ),
    ],
)
def test_eval_scripts_tiny_debug_smoke(
    tmp_path: Path,
    script_name: str,
    extra_args: list[str],
    expected_files: list[str],
) -> None:
    out_dir = tmp_path / script_name.replace(".py", "")
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / script_name),
        *extra_args,
        "--output-dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, (
        f"{script_name} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing or empty output: {fpath}"
        if fname.endswith(".json"):
            data = json.loads(fpath.read_text(encoding="utf-8"))
            assert isinstance(data, dict) and len(data) > 0
