"""Unit & integration tests for `scripts/eval_agentic_coding.py` (RQ1: CDWB & Nested Cones vs TokenDrop)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from cdwb.longrange_bench import DecisionForward, WordStubTokenizer, make_tiny_random_lm
from scripts import eval_agentic_coding as eac


@pytest.mark.parametrize("template", eac.BUG_TEMPLATES)
@pytest.mark.parametrize("compact_tiny,context_len", [(True, 256), (False, 1024)])
def test_all_bug_templates_and_span_alignment(template: str, compact_tiny: bool, context_len: int) -> None:
    tok = WordStubTokenizer()
    ex1 = eac.build_agentic_coding_example(
        tok, context_len=context_len, template=template, seed=17, compact_tiny=compact_tiny
    )
    tok2 = WordStubTokenizer()
    ex2 = eac.build_agentic_coding_example(
        tok2, context_len=context_len, template=template, seed=17, compact_tiny=compact_tiny
    )
    assert ex1.full_ids == ex2.full_ids
    assert ex1.bug_span_indices == ex2.bug_span_indices
    assert ex1.assistant_decision_indices == ex2.assistant_decision_indices

    # Naturally sparse assistant loss fraction strictly below target_ratio=0.20
    assert 0.02 < ex1.assistant_loss_fraction < 0.15
    assert len(ex1.bug_span_indices) > 0
    assert len(ex1.patch_decision_indices) > 0
    assert len(ex1.distractor_code_indices) > 0

    # Bug span is masked (disjoint from assistant loss tokens) and strictly precedes Turn 5 patch
    asst_set = set(ex1.assistant_decision_indices)
    bug_set = set(ex1.bug_span_indices)
    assert asst_set.isdisjoint(bug_set)
    assert max(ex1.bug_span_indices) < min(ex1.patch_decision_indices)

    # Corrupted trajectory aligns exactly on Turn 5 patch target tokens after delta_len shift
    assert ex1.corrupted_full_ids != ex1.full_ids
    delta_len = len(ex1.corrupted_full_ids) - len(ex1.full_ids)
    clean_patch_targets = [ex1.full_ids[p + 1] for p in ex1.patch_decision_indices]
    corr_patch_targets = [ex1.corrupted_full_ids[p + delta_len + 1] for p in ex1.patch_decision_indices]
    assert clean_patch_targets == corr_patch_targets


def test_selector_budgets_and_exact_isolation_vs_bottom_up_leak() -> None:
    tok = WordStubTokenizer()
    ex = eac.build_agentic_coding_example(
        tok, context_len=256, template="pricing_tax", seed=42, compact_tiny=True
    )
    model = make_tiny_random_lm(
        vocab_size=tok.vocab_size + 16,
        arch="qwen3",
        hidden_size=48,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        seed=42,
        attn_implementation="eager",
    )
    fwd = DecisionForward(model, mode="auto")

    rec = eac.evaluate_example(
        fwd,
        ex,
        methods=eac.ALL_METHODS,
        target_ratio=0.20,
        window_size=4,
        depth_power=1.0,
        query_chunk_size=64,
        head_chunk=64,
        min_logprob_drop=0.5,
        min_bug_grad_share=0.005,
        min_bug_grad_enrichment=3.0,
        measure_invalid=True,
    )

    m_res = rec["methods"]
    assert set(m_res.keys()) == set(eac.ALL_METHODS)

    # All 7 selectors matched to target_ratio=0.20 and forward-invariant
    for m_name, d in m_res.items():
        assert abs(d["active_ratio"] - 0.20) <= 0.015, f"{m_name}: {d['active_ratio']}"
        assert d["forward_loss_diff"] < 1e-6, f"{m_name}: {d['forward_loss_diff']}"

    # Top-down nested & shared selectors achieve EXACT 0.0 inactive hidden & embedding gradients
    for exact_m in ("cdwb_2hop", "cdwb_1hop", "cdwb_nested_cone", "tokendrop_global", "no_anchor", "random"):
        assert m_res[exact_m]["top_down_nested"] is True
        assert m_res[exact_m]["max_inactive_hidden_grad"] == 0.0, exact_m
        assert m_res[exact_m]["max_inactive_embed_grad"] == 0.0, exact_m

    # Nested cone profile is monotonically non-increasing with layer depth (U_0 >= U_1 >= ... >= U_{L-1})
    cone_rho = m_res["cdwb_nested_cone"]["per_layer_rho"]
    assert cone_rho is not None and len(cone_rho) == 4
    assert all(cone_rho[l] >= cone_rho[l + 1] - 1e-6 for l in range(3))

    # TokenDrop bottom-up is monotonically non-decreasing (U_0 <= ... <= U_{L-1}) and leaks via residual skip
    td_bu_rho = m_res["tokendrop_bottom_up"]["per_layer_rho"]
    assert td_bu_rho is not None and len(td_bu_rho) == 4
    assert all(td_bu_rho[l] <= td_bu_rho[l + 1] + 1e-6 for l in range(3))
    assert m_res["tokendrop_bottom_up"]["top_down_nested"] is False
    assert m_res["tokendrop_bottom_up"]["max_inactive_hidden_grad"] > 0.0


def test_grad_checkpointing_exact_parity() -> None:
    tok = WordStubTokenizer()
    ex = eac.build_agentic_coding_example(
        tok, context_len=256, template="retry_backoff", seed=99, compact_tiny=True
    )
    model_no_ckpt = make_tiny_random_lm(
        vocab_size=tok.vocab_size + 16,
        arch="qwen3",
        hidden_size=48,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        seed=99,
        attn_implementation="eager",
    )
    model_ckpt = copy.deepcopy(model_no_ckpt)
    eac._prepare_model(model_no_ckpt, grad_checkpointing=False)
    eac._prepare_model(model_ckpt, grad_checkpointing=True)

    kwargs = dict(
        methods=eac.ALL_METHODS,
        target_ratio=0.20,
        window_size=4,
        depth_power=1.0,
        query_chunk_size=64,
        head_chunk=64,
        min_logprob_drop=0.5,
        min_bug_grad_share=0.005,
        min_bug_grad_enrichment=3.0,
        measure_invalid=True,
    )
    rec_a = eac.evaluate_example(DecisionForward(model_no_ckpt, mode="auto"), ex, **kwargs)
    rec_b = eac.evaluate_example(DecisionForward(model_ckpt, mode="auto"), ex, **kwargs)

    assert rec_a["exact_loss"] == pytest.approx(rec_b["exact_loss"], abs=1e-5)
    for m in eac.ALL_METHODS:
        da, db = rec_a["methods"][m], rec_b["methods"][m]
        assert da["global_grad_cosine"] == pytest.approx(db["global_grad_cosine"], abs=1e-4)
        assert da["bug_grad_cosine"] == pytest.approx(db["bug_grad_cosine"], abs=1e-4)
        assert da["max_inactive_hidden_grad"] == pytest.approx(db["max_inactive_hidden_grad"], abs=1e-6)


def test_tiny_debug_cli_outputs_strict_json_and_plot(tmp_path: Path) -> None:
    out_dir = tmp_path / "coding_smoke"
    rc = eac.main(["--tiny-debug", "--output-dir", str(out_dir)])
    assert rc == 0

    json_path = out_dir / eac.RESULTS_FILENAME
    plot_path = out_dir / eac.PLOT_FILENAME
    assert json_path.is_file()
    assert plot_path.is_file() and plot_path.stat().st_size > 5_000

    # Strict JSON validation (rejects NaN / Infinity)
    data = json.loads(
        json_path.read_text(encoding="utf-8"),
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Non-strict JSON constant: {x}")),
    )
    assert set(data["agg"].keys()) == set(eac.ALL_METHODS)
    assert data["verdict"]["status"] == "INCONCLUSIVE"
    assert "cdwb_2hop_minus_tokendrop_global" in data["comparisons"]
    assert "cdwb_nested_cone_minus_cdwb_1hop" in data["comparisons"]
    assert data["agg"]["cdwb_nested_cone"]["all_inactive_zero"] is True
    assert data["agg"]["tokendrop_bottom_up"]["max_inactive_hidden_grad"] > 0.0
