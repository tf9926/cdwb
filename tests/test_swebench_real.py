"""Offline unit & integration tests for `scripts/eval_swebench_real.py` (RQ1-Real: SWE-bench_Lite_bm25_13K)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from cdwb.longrange_bench import DecisionForward, WordStubTokenizer, make_tiny_random_lm
from scripts import eval_swebench_real as esr


def test_parse_unified_diff_and_locate_numbered_unnumbered_and_disambiguate() -> None:
    # Numbered file with a blank numbered line ("12") and TWO identical code blocks (lines 10-13 vs 120-123).
    numbered_prompt = (
        "Issue: fix return value.\n"
        "[start of pkg/core.py]\n"
        "10 def foo(x):\n"
        "11     y = x + 1\n"
        "12\n"
        "13     return y\n"
        "120 def foo(x):\n"
        "121     y = x + 1\n"
        "122 \n"
        "123     return y\n"
        "[end of pkg/core.py]\n"
    )
    patch = (
        "diff --git a/pkg/core.py b/pkg/core.py\n"
        "--- a/pkg/core.py\n"
        "+++ b/pkg/core.py\n"
        "@@ -120,4 +120,4 @@\n"
        " def foo(x):\n"
        "-    y = x + 1\n"
        "+    y = x + 2\n"
        " \n"
        "     return y\n"
    )
    hunks = esr.parse_unified_diff_hunks(patch)
    assert len(hunks) == 1
    assert hunks[0].filepath == "pkg/core.py"
    assert hunks[0].old_start == 120
    assert hunks[0].removed_lines == ["    y = x + 1"]

    spans, code_spans, matched, total = esr.locate_patched_hunks_in_prompt(numbered_prompt, patch)
    assert matched == 1 and total == 1
    assert len(spans) == 1 and len(code_spans) == 1
    matched_text = numbered_prompt[spans[0][0] : spans[0][1]]
    # Must disambiguate to line 120..123 rather than line 10..13.
    assert "120 def foo(x):" in matched_text
    assert "10 def foo(x):" not in matched_text

    # Unnumbered file block works identically.
    unnumbered_prompt = (
        "Issue: fix.\n"
        "[start of pkg/core.py]\n"
        "def foo(x):\n"
        "    y = x + 1\n"
        "\n"
        "    return y\n"
        "[end of pkg/core.py]\n"
    )
    spans_u, _, matched_u, _ = esr.locate_patched_hunks_in_prompt(unnumbered_prompt, patch)
    assert matched_u == 1 and len(spans_u) == 1
    assert "y = x + 1" in unnumbered_prompt[spans_u[0][0] : spans_u[0][1]]


def test_leak_free_tail_truncation_drops_readme_first_and_never_peeks_at_patch() -> None:
    tok = WordStubTokenizer()
    big_filler = "\n".join(f"{i} def distractor_{i}(z):\n{i + 1}     return z + {i}" for i in range(1, 80, 2))
    big_readme = "\n".join(f"{i} Project documentation section {i} describing setup and usage." for i in range(1, 70))
    patch = (
        "--- a/repo/target.py\n"
        "+++ b/repo/target.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-def bug(x): return x + 1\n"
        "+def bug(x): return x - 1\n"
        " # end\n"
    )

    target_body = (
        "1 def bug(x): return x + 1\n"
        "2 # end\n"
        "3 def helper_keep_1(a, b): return a + b\n"
        "4 def helper_keep_2(a, b): return a - b\n"
        "5 def helper_keep_3(a, b): return a * b\n"
    )

    # Case A (SWE-bench style-3 order: README.rst first, then alphabetical code files):
    # Dropping README.rst first preserves the code file `repo/target.py` without inspecting `patch`.
    row_readme_first = {
        "instance_id": "repo__readme-0",
        "repo": "org/repo",
        "text": (
            "Issue.\n"
            f"[start of README.rst]\n{big_readme}\n[end of README.rst]\n"
            f"[start of repo/target.py]\n{target_body}[end of repo/target.py]\n"
        ),
        "patch": patch,
    }
    ex_rm, reason_rm = esr.prepare_swebench_example(
        row_readme_first, tok, context_len=250, min_seq_len=32, max_patch_frac=0.45, truncation_policy="drop_tail_files"
    )
    assert ex_rm is not None and reason_rm == "ok"
    assert ex_rm.was_truncated is True
    assert ex_rm.dropped_prompt_files == 1

    # Case B: code file first, big trailing code file second -> drops trailing file cleanly.
    row_top = {
        "instance_id": "repo__top-1",
        "repo": "org/repo",
        "text": (
            "Issue.\n"
            f"[start of repo/target.py]\n{target_body}[end of repo/target.py]\n"
            f"[start of repo/big_tail.py]\n{big_filler}\n[end of repo/big_tail.py]\n"
        ),
        "patch": patch,
    }
    # Under 'filter', oversized prompt is rejected verbatim.
    ex_filt, reason_filt = esr.prepare_swebench_example(
        row_top, tok, context_len=250, min_seq_len=32, max_patch_frac=0.45, truncation_policy="filter"
    )
    assert ex_filt is None and reason_filt == "exceeds_context_len_verbatim"

    # Under 'drop_tail_files', trailing distractor is dropped cleanly without inspecting patch.
    ex_drop, reason_drop = esr.prepare_swebench_example(
        row_top, tok, context_len=250, min_seq_len=32, max_patch_frac=0.45, truncation_policy="drop_tail_files"
    )
    assert ex_drop is not None and reason_drop == "ok"
    assert ex_drop.was_truncated is True
    assert ex_drop.dropped_prompt_files == 1

    # Case C: target file is at the tail of code blocks -> dropped (no oracle patch leakage).
    row_tail = {
        "instance_id": "repo__tail-2",
        "repo": "org/repo",
        "text": (
            "Issue.\n"
            f"[start of repo/small_top.py]\n{target_body.replace('bug', 'ok')}[end of repo/small_top.py]\n"
            f"[start of repo/big_mid.py]\n{big_filler}\n[end of repo/big_mid.py]\n"
            f"[start of repo/target.py]\n{target_body}[end of repo/target.py]\n"
        ),
        "patch": patch,
    }
    ex_tail, reason_tail = esr.prepare_swebench_example(
        row_tail, tok, context_len=250, min_seq_len=32, max_patch_frac=0.45, truncation_policy="drop_tail_files"
    )
    assert ex_tail is None and reason_tail == "patched_hunk_not_in_prompt"


def test_token_alignment_and_zero_policy_bias_loss_mask() -> None:
    tok = WordStubTokenizer()
    row = esr.make_offline_swebench_fixture_rows()[0]
    ex, reason = esr.prepare_swebench_example(
        row, tok, context_len=1024, min_seq_len=64, max_patch_frac=0.30, truncation_policy="filter"
    )
    assert ex is not None and reason == "ok"
    assert ex.was_truncated is False

    # Loss support S predicts only the gold patch tokens (no prompt tokens in loss).
    predicted_ids = [ex.full_ids[p + 1] for p in ex.patch_decision_indices]
    expected_patch_ids = tok.encode(row["patch"], add_special_tokens=False)
    assert predicted_ids == expected_patch_ids

    # Hunk token span decodes back to the exact pre-edit buggy line in the prompt.
    hunk_decoded = tok.decode([ex.full_ids[i] for i in ex.hunk_span_indices])
    assert "without_ordering = self.ordering_parts.search(sql).group(1)" in hunk_decoded
    assert set(ex.hunk_span_indices).isdisjoint(set(ex.patch_decision_indices))
    assert set(ex.hunk_span_indices).isdisjoint(set(ex.non_hunk_code_indices))


def test_swebench_all_7_selectors_isolation_and_grad_ckpt_parity() -> None:
    tok = WordStubTokenizer()
    row = esr.make_offline_swebench_fixture_rows()[1]  # sympy fixture
    ex, reason = esr.prepare_swebench_example(
        row, tok, context_len=1024, min_seq_len=64, max_patch_frac=0.30, truncation_policy="filter"
    )
    assert ex is not None and reason == "ok"

    model_no = make_tiny_random_lm(
        vocab_size=tok.vocab_size + 16,
        arch="qwen3",
        hidden_size=48,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        seed=13,
        attn_implementation="eager",
    )
    model_ck = copy.deepcopy(model_no)
    esr._prepare_model(model_no, grad_checkpointing=False)
    esr._prepare_model(model_ck, grad_checkpointing=True)

    kwargs = dict(
        methods=esr.ALL_METHODS,
        target_ratio=0.30,
        window_size=4,
        depth_power=1.0,
        query_chunk_size=64,
        head_chunk=64,
        seed=13,
    )
    rec_no = esr.evaluate_swebench_example(DecisionForward(model_no, mode="auto"), ex, **kwargs)
    rec_ck = esr.evaluate_swebench_example(DecisionForward(model_ck, mode="auto"), ex, **kwargs)

    assert rec_no["exact_loss"] == pytest.approx(rec_ck["exact_loss"], abs=1e-5)
    for m in esr.ALL_METHODS:
        da, db = rec_no["methods"][m], rec_ck["methods"][m]
        assert abs(da["active_ratio"] - 0.30) <= 0.015
        assert da["forward_loss_diff"] < 1e-6
        assert da["global_grad_cosine"] == pytest.approx(db["global_grad_cosine"], abs=1e-4)
        assert da["hunk_grad_cosine"] == pytest.approx(db["hunk_grad_cosine"], abs=1e-4)
        assert da["max_inactive_hidden_grad"] == pytest.approx(db["max_inactive_hidden_grad"], abs=1e-6)

    for exact_m in ("cdwb_nested_cone", "cdwb_2hop", "cdwb_1hop", "tokendrop_global", "no_anchor", "random"):
        assert rec_no["methods"][exact_m]["max_inactive_hidden_grad"] == 0.0
        assert rec_no["methods"][exact_m]["max_inactive_embed_grad"] == 0.0
    assert rec_no["methods"]["tokendrop_bottom_up"]["max_inactive_hidden_grad"] > 0.0


def test_swebench_tiny_debug_cli_and_injected_loader(tmp_path: Path) -> None:
    out_dir = tmp_path / "swebench_smoke"
    called = {"count": 0}

    def _fake_loader(_name: str, _split: str):
        called["count"] += 1
        return esr.make_offline_swebench_fixture_rows()

    args = esr.build_parser().parse_args(["--tiny-debug", "--output-dir", str(out_dir)])
    payload = esr.run_swebench_benchmark(args, load_dataset_fn=_fake_loader)
    assert called["count"] == 1
    assert payload["n_examples"] == 3
    assert len(payload["repos"]) == 3

    json_path = out_dir / esr.RESULTS_FILENAME
    plot_path = out_dir / esr.PLOT_FILENAME
    assert json_path.is_file()
    assert plot_path.is_file() and plot_path.stat().st_size > 5_000

    # Strict JSON validation (no NaN / Infinity)
    data = json.loads(
        json_path.read_text(encoding="utf-8"),
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Non-strict JSON constant: {x}")),
    )
    assert set(data["agg"].keys()) == set(esr.ALL_METHODS)
    assert data["verdict"]["status"] == "INCONCLUSIVE"
    assert data["agg"]["cdwb_nested_cone"]["all_inactive_zero"] is True
    assert data["agg"]["tokendrop_global"]["all_inactive_zero"] is True
    assert data["agg"]["tokendrop_bottom_up"]["max_inactive_hidden_grad"] > 0.0
    assert "cdwb_nested_cone_minus_tokendrop_global" in data["comparisons"]
    assert data["median_hunk_start_frac"] is not None
    assert data["median_hunk_end_frac"] is not None
    assert data["median_hunk_dist_to_patch_tokens"] > 0
    for rec in data["records"]:
        assert 0.0 <= rec["hunk_start_frac"] <= rec["hunk_end_frac"] <= 1.0
        assert rec["hunk_dist_to_patch_tokens"] >= 0
        assert rec["prompt_tokens"] > 0 and rec["patch_tokens"] > 0
