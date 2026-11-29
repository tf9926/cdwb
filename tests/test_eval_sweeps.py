"""Unit & integration tests for `scripts/sweep_scaling.py` and `scripts/analyze_cdwb_ablations.py`."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from scripts import analyze_cdwb_ablations as aca
from scripts import sweep_scaling as ss


def _make_tiny_qwen3(seed: int = 0) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=160,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        attention_dropout=0.0,
        tie_word_embeddings=False,
    )
    return Qwen3ForCausalLM(cfg).eval()


def _make_tiny_qwen2(seed: int = 1) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=160,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        attention_dropout=0.0,
        tie_word_embeddings=False,
    )
    return Qwen2ForCausalLM(cfg).eval()


# ======================================================================================
# sweep_scaling.py tests
# ======================================================================================


def test_build_matched_positions_invariance() -> None:
    dev = torch.device("cpu")
    seq_len = 256
    top_frac = 0.05
    prev_s = None
    for rho in (0.10, 0.20, 0.30):
        pos_u, pos_s = ss.build_matched_positions(seq_len, rho=rho, top_frac=top_frac, device=dev)
        assert pos_u.numel() == int(round(rho * seq_len))
        assert pos_s.numel() == int(round(top_frac * seq_len))
        assert bool(torch.isin(pos_s, pos_u).all().item())
        assert bool((pos_u[1:] > pos_u[:-1]).all().item())
        if prev_s is not None:
            assert torch.equal(pos_s, prev_s)
        prev_s = pos_s


def test_detect_available_hf_modes_graceful_uckpt() -> None:
    # Default benchmark_kernels module
    modes = ss.detect_available_hf_modes()
    for canonical in ss.CANONICAL_MODES:
        assert canonical in modes

    # Mock module with U-ckpt mode declared in HF_MODES, concrete literals, AND a trailing-'_' prefix literal
    def _mock_bench(mode_name: str) -> None:
        if mode_name.startswith("cdwb_u_ckpt_"):
            pass
        kv = {
            "cdwb_exact": "exact",
            "cdwb_exact_uckpt": "exact",
            "cdwb_stream_cpu_uckpt": "stream_cpu",
        }
        _ = kv.get(mode_name)

    mock_mod = SimpleNamespace(
        HF_MODES=["dense_nockpt", "dense_full_ckpt", "cdwb_exact", "cdwb_resident_fp8_uckpt"],
        benchmark_hf_mode=_mock_bench,
    )
    discovered = ss.detect_available_hf_modes(mock_mod)
    assert "cdwb_resident_fp8_uckpt" in discovered
    assert "cdwb_exact_uckpt" in discovered
    assert "cdwb_stream_cpu_uckpt" in discovered
    assert "cdwb_u_ckpt_" not in discovered


def test_pick_primary_cdwb_mode_avoids_dropping_32k_on_oom() -> None:
    report = {
        "config": {"cdwb_modes": ["cdwb_exact", "cdwb_stream_cpu"]},
        "cells": [
            {
                "seq_len": 16384,
                "rho": 0.20,
                "results": {
                    "cdwb_exact": {"status": "ok"},
                    "cdwb_stream_cpu": {"status": "ok"},
                },
            },
            {
                "seq_len": 32768,
                "rho": 0.20,
                "results": {
                    "cdwb_exact": {"status": "OOM"},
                    "cdwb_stream_cpu": {"status": "ok"},
                },
            },
        ],
    }
    assert ss._pick_primary_cdwb_mode(report, requested=None, ref_rho=0.20) == "cdwb_stream_cpu"


def test_amortized_break_even_math_stage1_numbers() -> None:
    base = {"status": "ok", "fwd_ms": 643.68, "step_median_ms": 2617.22, "bwd_ms": 1976.84}
    cdwb = {"status": "ok", "fwd_ms": 790.95, "step_median_ms": 1292.85, "bwd_ms": 531.98}
    sel = {
        "status": "ok",
        "1hop": {"median": 723.73},
        "2hop": {"median": 1441.12},
    }
    res = ss.compute_amortized_analysis(base, cdwb, sel, ppo_epochs_list=(1, 2, 4))
    assert res["available"] is True
    assert res["raw_step_speedup"] == pytest.approx(2617.22 / 1292.85, rel=1e-3)
    assert res["raw_bwd_speedup"] == pytest.approx(1976.84 / 531.98, rel=1e-3)

    s1 = res["strategies"]["1hop"]
    expected_k1 = 723.73 / (2617.22 - 1292.85)
    assert s1["break_even_k"] == pytest.approx(expected_k1, rel=1e-3)
    assert s1["break_even_k_int"] == 1
    assert s1["speedup_by_k"]["1"] == pytest.approx(2617.22 / (1292.85 + 723.73), rel=1e-3)

    s2 = res["strategies"]["2hop"]
    expected_k2 = 1441.12 / (2617.22 - 1292.85)
    assert s2["break_even_k"] == pytest.approx(expected_k2, rel=1e-3)
    assert s2["break_even_k_int"] == 2
    assert s2["speedup_by_k"]["1"] < 1.0
    assert s2["speedup_by_k"]["2"] > 1.25

    # Measured incremental harvest cost for scoring-fused strategies (non-zero).
    sf1 = res["strategies"]["scoring_fused_1hop"]
    assert sf1["selection_ms"] == pytest.approx(723.73 - 643.68, abs=1e-2)
    assert sf1["speedup_by_k"]["1"] < res["raw_step_speedup"]

    sf2_qk = res["strategies"]["scoring_fused_2hop_qkcache"]
    assert sf2_qk["selection_ms"] == pytest.approx(2.0 * (723.73 - 643.68), abs=1e-2)

    sf2_no = res["strategies"]["scoring_fused_2hop_no_qkcache"]
    assert sf2_no["selection_ms"] == pytest.approx(1441.12 - 643.68, abs=1e-2)

    sz = res["strategies"]["precomputed_u_ceiling"]
    assert sz["break_even_k"] == 0.0
    assert sz["break_even_k_int"] == 1
    assert sz["speedup_by_k"]["1"] == pytest.approx(res["raw_step_speedup"], rel=1e-3)

    # Slower-than-baseline CDWB cannot break even
    slow_cdwb = {"status": "ok", "step_median_ms": 3000.0, "bwd_ms": 2000.0}
    res_slow = ss.compute_amortized_analysis(base, slow_cdwb, sel)
    assert res_slow["strategies"]["1hop"]["break_even_k"] is None
    assert res_slow["strategies"]["1hop"]["break_even_k_int"] is None

    # OOM baseline -> unavailable
    oom_base = {"status": "OOM", "step_median_ms": None}
    assert ss.compute_amortized_analysis(oom_base, cdwb, sel)["available"] is False


def test_sweep_scaling_tiny_debug_and_plot_only_with_oom(tmp_path: Path) -> None:
    out_dir = tmp_path / "sweep"
    rc = ss.main(["--tiny-debug", "--output-dir", str(out_dir)])
    assert rc == 0

    json_path = out_dir / ss.RESULTS_FILENAME
    plot_path = out_dir / ss.PLOT_FILENAME
    assert json_path.is_file()
    assert plot_path.is_file() and plot_path.stat().st_size > 5_000

    # Strict JSON validation (no NaN/Infinity tokens)
    raw = json_path.read_text(encoding="utf-8")
    data = json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Non-strict JSON: {x}")))
    assert len(data["cells"]) == 6  # 2 seq_lens x 3 rhos

    # Inject a synthetic CUDA OOM cell and verify --plot-only handles OOMs cleanly
    data["environment"]["gpu_total_gb"] = 80.0
    for cell in data["cells"]:
        for m, r in cell["results"].items():
            if cell["seq_len"] == 128 and m == "dense_nockpt":
                r["status"] = "OOM"
                r["peak_cuda_mb"] = 84096.0
                r["step_median_ms"] = None
            elif r.get("status") == "ok":
                r["peak_cuda_mb"] = 35000.0
    oom_json = tmp_path / "oom_sweep.json"
    oom_json.write_text(json.dumps(data), encoding="utf-8")

    replot_dir = tmp_path / "replot"
    rc2 = ss.main(["--plot-only", str(oom_json), "--output-dir", str(replot_dir)])
    assert rc2 == 0
    assert (replot_dir / ss.PLOT_FILENAME).is_file()


# ======================================================================================
# analyze_cdwb_ablations.py tests
# ======================================================================================


@pytest.mark.parametrize("arch", ["qwen3", "qwen2"])
def test_harvest_during_scoring_pass_parity(arch: str) -> None:
    model = _make_tiny_qwen3(seed=7) if arch == "qwen3" else _make_tiny_qwen2(seed=7)
    torch.manual_seed(42)
    input_ids = torch.randint(0, 96, (1, 64), dtype=torch.long)

    parity = aca.verify_scoring_pass_parity(
        model,
        input_ids,
        top_frac=0.10,
        response_start=16,
        window_size=6,
        target_ratio=0.25,
        depth_power=1.0,
        backend="ref",
    )

    # Streaming 1-hop: 1 backbone forward, 0 Q/K cache bytes, exact parity
    s1 = parity["streaming_1hop"]
    assert s1["harvest_mode"] == "streaming_zero_cache"
    assert s1["backbone_forward_count"] == 1
    assert s1["qk_cache_bytes"] == 0
    assert s1["max_old_lp_diff"] < 1e-5
    assert s1["max_entropy_diff"] < 1e-5
    assert s1["active_exact_match"] is True
    assert s1["active_jaccard"] == 1.0

    # Deferred 1-hop: 1 backbone forward, exact parity
    d1 = parity["deferred_1hop"]
    assert d1["harvest_mode"] == "deferred_qk_cache"
    assert d1["backbone_forward_count"] == 1
    assert d1["qk_cache_bytes"] > 0
    assert d1["max_old_lp_diff"] < 1e-5
    assert d1["max_entropy_diff"] < 1e-5
    assert d1["decision_exact_match"] is True
    assert d1["active_exact_match"] is True
    assert d1["max_mass_diff_vs_streaming"] < 1e-5

    # Deferred 2-hop: still 1 backbone forward, exact parity with 2-hop select_active_set_fast.
    d2 = parity["deferred_2hop"]
    assert d2["backbone_forward_count"] == 1
    assert d2["active_exact_match"] is True
    assert d2["active_jaccard"] == 1.0


def test_nested_causal_cone_isolation_and_tokendrop() -> None:
    model = _make_tiny_qwen3(seed=3)
    torch.manual_seed(99)
    input_ids = torch.randint(0, 96, (1, 64), dtype=torch.long)

    harvest = aca.harvest_during_scoring_pass(
        model,
        input_ids,
        top_frac=0.10,
        response_start=16,
        window_size=4,
        target_ratio=0.25,
        num_hops=1,
        backend="ref",
    )
    td = aca.select_tokendrop_resnorm(model, input_ids, harvest.decision_indices, target_ratio=0.25)

    # TokenDrop global & bottom-up invariants
    expected_budget = int(round(0.25 * 64))
    assert td.global_active_set.active_indices.numel() == expected_budget
    assert bool(td.global_active_set.active_mask[harvest.decision_indices].all().item())
    bu = td.bottom_up_layer_masks
    assert bu.shape == (4, 64)
    # Bottom-up monotonicity: U_0 ⊆ U_1 ⊆ U_2 ⊆ U_3
    for l in range(3):
        assert bool((bu[l + 1] | ~bu[l]).all().item())
    assert abs(td.mean_layer_ratio - expected_budget / 64.0) < 1e-6

    diag = aca.analyze_layer_adaptive_active_sets(
        per_layer_mass=harvest.per_layer_hop1_mass,
        decision_indices=harvest.decision_indices,
        shared_active_mask=harvest.active_set.active_mask,
        target_ratio=0.25,
        tokendrop_result=td,
        model=model,
        input_ids=input_ids,
        eval_grad_cosine=True,
    )
    sc = diag["schemes"]

    # Budget matching across all schemes
    for name in ("shared_u", "nested_causal_cone_ul", "unconstrained_adaptive_ul", "tokendrop_resnorm_shared"):
        assert sc[name]["mean_rho"] == pytest.approx(expected_budget / 64.0, abs=1e-4)

    # Exact inactive-gradient isolation holds for top-down nested schemes.
    assert sc["shared_u"]["top_down_nested"] is True
    assert sc["shared_u"]["max_inactive_hidden_grad"] == 0.0
    assert sc["nested_causal_cone_ul"]["top_down_nested"] is True
    assert sc["nested_causal_cone_ul"]["max_inactive_hidden_grad"] == 0.0

    # Mass capture ordering: unconstrained >= nested_causal_cone >= shared_u (window-constrained)
    assert (
        sc["unconstrained_adaptive_ul"]["reverse_depth_weighted_mass_captured"]
        >= sc["nested_causal_cone_ul"]["reverse_depth_weighted_mass_captured"] - 1e-4
    )
    assert (
        sc["nested_causal_cone_ul"]["reverse_depth_weighted_mass_captured"]
        >= sc["shared_u"]["reverse_depth_weighted_mass_captured"] - 1e-4
    )


def test_nested_causal_cone_scalability() -> None:
    torch.manual_seed(0)
    p = torch.rand(36, 2048)
    p = p / p.sum(dim=1, keepdim=True)
    s = torch.linspace(1024, 2047, 102).long()
    t0 = time.perf_counter()
    m = aca.build_nested_causal_cone(p, s, target_ratio=0.20)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert all(bool((m[l] | ~m[l + 1]).all().item()) for l in range(35))
    assert bool(m[:, s].all().item())
    assert abs(float(m.float().mean().item()) - round(0.20 * 2048) / 2048.0) < 1e-6


def test_analyze_ablations_tiny_debug_cli_and_timing_loader(tmp_path: Path) -> None:
    out_dir = tmp_path / "ablations"
    rc = aca.main(["--tiny-debug", "--output-dir", str(out_dir)])
    assert rc == 0

    rep_path = out_dir / "ablation_report.json"
    md_path = out_dir / "ablation_summary.md"
    png_path = out_dir / "cdwb_ablations_pareto.png"
    assert rep_path.is_file()
    assert md_path.is_file()
    assert png_path.is_file() and png_path.stat().st_size > 5_000

    # Strict JSON validation
    rep = json.loads(
        rep_path.read_text(encoding="utf-8"),
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Non-strict JSON: {x}")),
    )
    assert rep["scoring_pass_parity"]["streaming_1hop"]["active_exact_match"] is True
    assert rep["layer_adaptive"]["schemes"]["nested_causal_cone_ul"]["max_inactive_hidden_grad"] == 0.0
    assert len(rep["fidelity_pareto"]["summary_table"]) > 0
    assert len(rep["fidelity_pareto"]["pareto_points"]) > 0

    # Verify aligned non-zero incremental harvest overhead in pareto_points & Q/K-cache note
    pts = rep["fidelity_pareto"]["pareto_points"]
    sf1_pts = [p for p in pts if p["strategy"] == "scoring_fused_1hop"]
    sf2_pts = [p for p in pts if p["strategy"] == "scoring_fused_2hop_qkcache"]
    ceil_pts = [p for p in pts if p["strategy"] == "precomputed_u_ceiling"]
    assert sf1_pts and all(p["selection_ms"] > 0.0 for p in sf1_pts)
    assert sf1_pts and all(p["projected_from_2hop"] is True for p in sf1_pts)
    assert sf2_pts and all(p["selection_ms"] > 0.0 and p["memory_note"] for p in sf2_pts)
    assert ceil_pts and all(p["selection_ms"] == 0.0 for p in ceil_pts)

    # Verify memory-safe grad-checkpointed CPU-offload path works cleanly
    tiny_m = _make_tiny_qwen3(seed=11)
    ids_m = torch.randint(0, 96, (1, 32), dtype=torch.long)
    s_m = torch.tensor([16, 20, 24], dtype=torch.long)
    grads_cpu, _ = aca._selective_nll_grads(
        tiny_m, ids_m, s_m, layer_masks=None, offload_grads_to_cpu=True, enable_grad_checkpointing=True
    )
    assert grads_cpu and all(g.device.type == "cpu" for g in grads_cpu.values())
    assert tiny_m.training is False

    # Verify load_timing_profile parses benchmark_kernels.py JSON format cleanly
    bench_json = tmp_path / "bench.json"
    bench_json.write_text(
        json.dumps(
            {
                "results": [
                    {"mode": "dense_full_ckpt", "status": "ok", "fwd_ms": 400.0, "step_median_ms": 2000.0},
                    {"mode": "cdwb_exact", "status": "ok", "step_median_ms": 1000.0},
                ],
                "selection_timing": {"1hop": {"median": 500.0}, "2hop": {"median": 950.0}},
            }
        ),
        encoding="utf-8",
    )
    prof = aca.load_timing_profile(bench_json)
    assert prof["dense_full_ckpt_ms"] == 2000.0
    assert prof["dense_full_ckpt_fwd_ms"] == 400.0
    assert prof["cdwb_exact_ms"] == 1000.0
    assert prof["selection_1hop_ms"] == 500.0
    assert prof["selection_2hop_ms"] == 950.0
