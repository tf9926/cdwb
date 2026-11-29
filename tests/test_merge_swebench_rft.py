"""Offline unit & integration tests for `scripts/merge_swebench_rft.py`."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

from cdwb.gate_stats import FAIL, INCONCLUSIVE, PASS, paired_diff_ci
from scripts import merge_swebench_rft as msr


def _make_arm_doc(
    arm: str,
    *,
    n_eval: int = 40,
    patch_nll_shift: float = -0.30,
    edit_nll_shift: float = -0.35,
    patch_acc_shift: float = 0.08,
    edit_acc_shift: float = 0.09,
    wall_sec: float = 1200.0,
    select_sec: float = 0.0,
    peak_cuda_mb: Optional[float] = 48_000.0,
    active_ratio: float = 1.0,
    max_inactive_hidden_grad: Optional[float] = None,
    first_step_moved_frac: float = 0.99,
    trainable_float32: bool = True,
    initial_signature: str = "sha256:0123456789abcdef0123456789abcdef",
    kv_storage: Optional[str] = "resident_fp8",
    include_missing_edit_item: bool = False,
) -> dict[str, Any]:
    rng_pre = np.random.default_rng(100)
    repos = ["django/django", "sympy/sympy", "scikit-learn/scikit-learn", "pytest-dev/pytest"]
    eval_ids = [f"repo{i % 4}__issue-{1000 + i}" for i in range(n_eval)]

    pre_records: list[dict[str, Any]] = []
    post_records: list[dict[str, Any]] = []
    rng_noise = np.random.default_rng(abs(hash(arm)) % (2**31))

    for i, iid in enumerate(eval_ids):
        base_pnll = float(1.40 + rng_pre.normal(0.0, 0.15))
        base_enll = float(1.75 + rng_pre.normal(0.0, 0.18))
        base_pacc = float(np.clip(0.62 + rng_pre.normal(0.0, 0.05), 0.1, 0.95))
        base_eacc = float(np.clip(0.55 + rng_pre.normal(0.0, 0.05), 0.1, 0.95))
        has_edit = not (include_missing_edit_item and i == n_eval - 1)

        pre_records.append(
            {
                "instance_id": iid,
                "repo": repos[i % len(repos)],
                "seq_len": 9200 + (i % 7) * 250,
                "n_patch_tokens": 180 + (i % 5) * 20,
                "n_edit_tokens": (75 + (i % 4) * 10) if has_edit else 0,
                "patch_nll": round(base_pnll, 6),
                "edit_line_nll": round(base_enll, 6) if has_edit else None,
                "patch_tok_acc": round(base_pacc, 6),
                "edit_line_tok_acc": round(base_eacc, 6) if has_edit else None,
            }
        )

        # Small deterministic per-PR noise around arm's mean shift
        post_pnll = float(max(0.05, base_pnll + patch_nll_shift + rng_noise.normal(0.0, 0.025)))
        post_enll = float(max(0.05, base_enll + edit_nll_shift + rng_noise.normal(0.0, 0.03)))
        post_pacc = float(np.clip(base_pacc + patch_acc_shift + rng_noise.normal(0.0, 0.01), 0.0, 1.0))
        post_eacc = float(np.clip(base_eacc + edit_acc_shift + rng_noise.normal(0.0, 0.01), 0.0, 1.0))
        post_records.append(
            {
                "instance_id": iid,
                "repo": repos[i % len(repos)],
                "seq_len": 9200 + (i % 7) * 250,
                "n_patch_tokens": 180 + (i % 5) * 20,
                "n_edit_tokens": (75 + (i % 4) * 10) if has_edit else 0,
                "patch_nll": round(post_pnll, 6),
                "edit_line_nll": round(post_enll, 6) if has_edit else None,
                "patch_tok_acc": round(post_pacc, 6),
                "edit_line_tok_acc": round(post_eacc, 6) if has_edit else None,
            }
        )

    def _agg(recs: list[dict[str, Any]]) -> dict[str, Any]:
        pn = [r["patch_nll"] for r in recs]
        en = [r["edit_line_nll"] for r in recs if r["edit_line_nll"] is not None]
        pa = [r["patch_tok_acc"] for r in recs]
        ea = [r["edit_line_tok_acc"] for r in recs if r["edit_line_tok_acc"] is not None]
        mpn = float(np.mean(pn))
        return {
            "mean_patch_nll": round(mpn, 6),
            "patch_ppl": round(math.exp(mpn), 4),
            "mean_edit_line_nll": round(float(np.mean(en)), 6) if en else None,
            "mean_patch_tok_acc": round(float(np.mean(pa)), 6),
            "mean_edit_line_tok_acc": round(float(np.mean(ea)), 6) if ea else None,
            "records": recs,
        }

    n_steps = 12
    step_history = [
        {
            "step": s + 1,
            "epoch": 1 if s < 6 else 2,
            "wall_sec": round(wall_sec * (s + 1) / n_steps, 3),
            "loss": round(1.40 + patch_nll_shift * ((s + 1) / n_steps), 4),
            "lr": 1e-4,
            "grad_norm": 0.42,
        }
        for s in range(n_steps)
    ]

    fbo_sec = max(1.0, wall_sec - select_sec)
    return {
        "schema_version": 1,
        "arm": arm,
        "complete": True,
        "config": {
            "model": "Qwen/Qwen3-8B",
            "train_dataset": "princeton-nlp/SWE-bench_bm25_13K",
            "eval_dataset": "princeton-nlp/SWE-bench_Lite_bm25_13K",
            "num_train": 240,
            "num_eval": n_eval,
            "epochs": 2,
            "grad_accum": 4,
            "max_seq_len": 12288,
            "target_ratio": 0.20,
            "lora_rank": 32,
            "lora_alpha": 64.0,
            "lr": 1e-4,
            "seed": 42,
            "kv_storage": kv_storage,
            "dtype": "bfloat16",
        },
        "environment": {
            "device": "cuda" if peak_cuda_mb else "cpu",
            "gpu_name": "NVIDIA H100 80GB HBM3" if peak_cuda_mb else None,
            "torch_version": "2.6.0",
            "triton_available": bool(peak_cuda_mb),
        },
        "initial_signature": initial_signature,
        "trainable_float32": trainable_float32,
        "first_step_moved_frac": first_step_moved_frac,
        "max_inactive_hidden_grad": max_inactive_hidden_grad,
        "mean_active_ratio": active_ratio,
        "train_stats": {
            "n_examples_seen": 480,
            "n_opt_steps": n_steps,
            "mean_seq_len": 9850.0,
            "mean_loss_frac": 0.025,
            "total_train_wall_sec": wall_sec,
            "select_sec": select_sec,
            "fwd_bwd_opt_sec": fbo_sec,
            "peak_cuda_mb": peak_cuda_mb,
        },
        "step_history": step_history,
        "eval_instance_ids": eval_ids,
        "pre_eval": _agg(pre_records),
        "post_eval": _agg(post_records),
    }


def _make_four_arm_suite(*, include_missing_edit_item: bool = False) -> list[dict[str, Any]]:
    return [
        _make_arm_doc(
            msr.DENSE_ARM,
            patch_nll_shift=-0.34,
            edit_nll_shift=-0.38,
            patch_acc_shift=0.09,
            edit_acc_shift=0.10,
            wall_sec=1600.0,
            select_sec=0.0,
            peak_cuda_mb=47_200.0,
            active_ratio=1.0,
            max_inactive_hidden_grad=None,
            kv_storage=None,
            include_missing_edit_item=include_missing_edit_item,
        ),
        _make_arm_doc(
            msr.CDWB_ARM,
            patch_nll_shift=-0.32,
            edit_nll_shift=-0.36,
            patch_acc_shift=0.085,
            edit_acc_shift=0.095,
            wall_sec=860.0,
            select_sec=140.0,
            peak_cuda_mb=42_100.0,
            active_ratio=0.201,
            max_inactive_hidden_grad=0.0,
            kv_storage="resident_fp8",
            include_missing_edit_item=include_missing_edit_item,
        ),
        _make_arm_doc(
            msr.TOKENDROP_ARM,
            patch_nll_shift=-0.20,
            edit_nll_shift=-0.21,
            patch_acc_shift=0.05,
            edit_acc_shift=0.055,
            wall_sec=840.0,
            select_sec=120.0,
            peak_cuda_mb=42_300.0,
            active_ratio=0.200,
            max_inactive_hidden_grad=0.0,
            kv_storage="resident_fp8",
            include_missing_edit_item=include_missing_edit_item,
        ),
        _make_arm_doc(
            msr.RANDOM_ARM,
            patch_nll_shift=-0.16,
            edit_nll_shift=-0.17,
            patch_acc_shift=0.04,
            edit_acc_shift=0.042,
            wall_sec=750.0,
            select_sec=30.0,
            peak_cuda_mb=42_000.0,
            active_ratio=0.200,
            max_inactive_hidden_grad=0.0,
            kv_storage="resident_fp8",
            include_missing_edit_item=include_missing_edit_item,
        ),
    ]


def test_merge_four_arms_paired_cis_verdict_md_json_and_plot(tmp_path: Path) -> None:
    docs = _make_four_arm_suite(include_missing_edit_item=True)
    paths: list[Path] = []
    for doc in docs:
        p = tmp_path / f"swebench_rft_arm_{doc['arm']}.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        paths.append(p)

    out_dir = tmp_path / "merged_out"
    rc = msr.main([
        "--arm-jsons",
        ",".join(str(p) for p in paths),
        "--output-dir",
        str(out_dir),
        "--n-boot",
        "400",
        "--exit-code-from-verdict",
    ])
    assert rc == 0  # PASS

    json_path = out_dir / msr.MERGED_JSON_FILENAME
    md_path = out_dir / msr.SUMMARY_MD_FILENAME
    plot_path = out_dir / msr.PLOT_FILENAME
    assert json_path.is_file()
    assert md_path.is_file()
    assert plot_path.is_file() and plot_path.stat().st_size > 10_000

    # Strict JSON validation (no NaN / Infinity).
    merged = json.loads(
        json_path.read_text(encoding="utf-8"),
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Non-strict JSON constant: {x}")),
    )
    assert merged["verdict"]["status"] == PASS
    assert merged["arms"] == [msr.DENSE_ARM, msr.CDWB_ARM, msr.TOKENDROP_ARM, msr.RANDOM_ARM]
    assert merged["n_eval"] == 40
    assert len(merged["eval_repos"]) == 4

    # Verify exact paired_diff_ci agreement for cdwb vs tokendrop on patch_nll & edit_line_nll.
    cdwb_pn = [r["patch_nll"] for r in docs[1]["post_eval"]["records"]]
    td_pn = [r["patch_nll"] for r in docs[2]["post_eval"]["records"]]
    expected_ci = paired_diff_ci(cdwb_pn, td_pn, confidence=0.95, method="conservative", n_boot=400, seed=5037)
    got_blk = merged["comparisons"][f"{msr.CDWB_ARM}_minus_{msr.TOKENDROP_ARM}"]["patch_nll"]
    assert got_blk["diff_mean"] == pytest.approx(expected_ci.estimate, abs=1e-5)
    assert got_blk["ci"][1] < 0.0  # CDWB significantly lower NLL than TokenDrop
    assert got_blk["n_cand_better"] == 40

    # Verify missing edit_line_nll item was cleanly omitted (n=39, n_dropped=1) without NaN propagation.
    edit_blk = merged["comparisons"][f"{msr.CDWB_ARM}_minus_{msr.TOKENDROP_ARM}"]["edit_line_nll"]
    assert edit_blk["n"] == 39 and edit_blk["n_dropped"] == 1
    assert edit_blk["ci"][1] < 0.0

    # Verify exact efficiency math: speedup & VRAM savings.
    ef_cdwb = merged["efficiency"][msr.CDWB_ARM]
    assert ef_cdwb["end_to_end_speedup"] == pytest.approx(1600.0 / 860.0, abs=1e-3)
    assert ef_cdwb["fwd_bwd_opt_speedup"] == pytest.approx(1600.0 / 720.0, abs=1e-3)
    assert ef_cdwb["selection_overhead_frac"] == pytest.approx(140.0 / 860.0, abs=1e-3)
    assert ef_cdwb["vram_savings_mb"] == pytest.approx(5100.0, abs=1e-2)

    # Verify Markdown report contains tables & key metrics.
    md = md_path.read_text(encoding="utf-8")
    assert "## Held-Out Performance & End-to-End Efficiency" in md
    assert "## Paired Arm Comparisons" in md
    assert f"`{msr.CDWB_ARM}`" in md
    assert f"`{msr.CDWB_ARM}_minus_{msr.TOKENDROP_ARM}`" in md
    assert "PASS" in md


def test_cross_container_integrity_rejects_tampering() -> None:
    docs = _make_four_arm_suite()
    _, v = msr.validate_and_merge_swebench_rft(docs, n_boot=200)
    assert v.status == PASS

    # 1. Incomplete run
    bad = copy.deepcopy(docs)
    bad[1]["complete"] = False
    with pytest.raises(msr.MergeIntegrityError, match="incomplete"):
        msr.validate_and_merge_swebench_rft(bad, n_boot=100)

    # 2. Tampered initial_signature
    bad = copy.deepcopy(docs)
    bad[2]["initial_signature"] = "sha256:TAMPERED"
    with pytest.raises(msr.MergeIntegrityError, match="initial_signature"):
        msr.validate_and_merge_swebench_rft(bad, n_boot=100)

    # 3. Tampered eval_instance_ids
    bad = copy.deepcopy(docs)
    bad[1]["eval_instance_ids"] = list(reversed(bad[1]["eval_instance_ids"]))
    with pytest.raises(msr.MergeIntegrityError, match="eval_instance_ids"):
        msr.validate_and_merge_swebench_rft(bad, n_boot=100)

    # 4. Tampered pre_eval numeric record beyond 1e-6 tolerance
    bad = copy.deepcopy(docs)
    bad[1]["pre_eval"]["records"][0]["patch_nll"] += 1e-3
    with pytest.raises(msr.MergeIntegrityError, match="pre_eval.records"):
        msr.validate_and_merge_swebench_rft(bad, n_boot=100)

    # 5. Tampered shared config keys
    for key, val in (("lr", 2e-4), ("lora_rank", 16), ("max_seq_len", 8192), ("seed", 99), ("model", "other/model")):
        bad = copy.deepcopy(docs)
        bad[2]["config"][key] = val
        with pytest.raises(msr.MergeIntegrityError, match=key):
            msr.validate_and_merge_swebench_rft(bad, n_boot=100)

    # 6. Duplicate arm
    bad = [copy.deepcopy(docs[0]), copy.deepcopy(docs[0])]
    with pytest.raises(msr.MergeIntegrityError, match="Duplicate arm"):
        msr.validate_and_merge_swebench_rft(bad, n_boot=100)

    # 7. Missing core or comparison arm
    with pytest.raises(msr.MergeIntegrityError, match="Missing required core arm"):
        msr.validate_and_merge_swebench_rft([docs[2], docs[3]], require_core_arms=True, n_boot=100)
    with pytest.raises(msr.MergeIntegrityError, match="Missing required core arm"):
        msr.validate_and_merge_swebench_rft([docs[0], docs[1]], require_core_arms=True, n_boot=100)

    # 8. Non-finite post_eval metric rejected
    bad = copy.deepcopy(docs)
    bad[1]["post_eval"]["records"][0]["patch_nll"] = float("nan")
    with pytest.raises(msr.MergeIntegrityError, match="non-finite"):
        msr.validate_and_merge_swebench_rft(bad, n_boot=100)

    # 9. Mismatched post_eval token metadata vs pre_eval rejected
    bad = copy.deepcopy(docs)
    bad[1]["post_eval"]["records"][0]["n_patch_tokens"] += 1
    with pytest.raises(msr.MergeIntegrityError, match="n_patch_tokens"):
        msr.validate_and_merge_swebench_rft(bad, n_boot=100)

    # 10. Mismatched train_manifest_sha256 rejected
    bad = copy.deepcopy(docs)
    for d in bad:
        d["train_manifest_sha256"] = "sha256:train-a"
    bad[2]["train_manifest_sha256"] = "sha256:train-b"
    with pytest.raises(msr.MergeIntegrityError, match="train_manifest_sha256"):
        msr.validate_and_merge_swebench_rft(bad, n_boot=100)


def test_verdict_preconditions_and_failure_modes(tmp_path: Path) -> None:
    # A. Dense did NOT improve over pre_eval -> INCONCLUSIVE (exit code 2).
    docs_no_learn = _make_four_arm_suite()
    docs_no_learn[0] = _make_arm_doc(
        msr.DENSE_ARM,
        patch_nll_shift=0.05,  # worse than pre_eval
        edit_nll_shift=0.05,
        wall_sec=1600.0,
        peak_cuda_mb=None,  # also exercises CPU plotting without CUDA VRAM
        active_ratio=1.0,
        kv_storage=None,
    )
    for d in docs_no_learn[1:]:
        d["train_stats"]["peak_cuda_mb"] = 0.0
    merged, verdict = msr.validate_and_merge_swebench_rft(docs_no_learn, n_boot=200)
    assert verdict.status == INCONCLUSIVE
    assert verdict.exit_code == 2
    plot_cpu = msr.plot_swebench_rft(merged, tmp_path / "cpu_plot.png")
    assert plot_cpu.is_file() and plot_cpu.stat().st_size > 5_000

    # B. Sparse arm violates detach isolation (max_inactive_hidden_grad > 0) -> INCONCLUSIVE.
    docs_leak = _make_four_arm_suite()
    docs_leak[1]["max_inactive_hidden_grad"] = 1e-4
    _, v_leak = msr.validate_and_merge_swebench_rft(docs_leak, n_boot=200)
    assert v_leak.status == INCONCLUSIVE

    # C. Sparse arm violates active ratio match -> INCONCLUSIVE.
    docs_rho = _make_four_arm_suite()
    docs_rho[2]["mean_active_ratio"] = 0.30
    _, v_rho = msr.validate_and_merge_swebench_rft(docs_rho, n_boot=200)
    assert v_rho.status == INCONCLUSIVE

    # D. CDWB significantly WORSE than TokenDrop while preconditions pass -> FAIL (exit code 1).
    docs_fail = _make_four_arm_suite()
    docs_fail[1] = _make_arm_doc(
        msr.CDWB_ARM,
        patch_nll_shift=-0.05,
        edit_nll_shift=-0.05,
        wall_sec=860.0,
        select_sec=140.0,
        peak_cuda_mb=42_100.0,
        active_ratio=0.20,
        max_inactive_hidden_grad=0.0,
    )
    _, v_fail = msr.validate_and_merge_swebench_rft(docs_fail, n_boot=200)
    assert v_fail.status == FAIL
    assert v_fail.exit_code == 1
