"""Offline unit & integration tests for `scripts/merge_pilot_arms.py`."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from scripts import merge_pilot_arms as mpa
from scripts import run_grpo_pilot as rgp


def _run_tiny_pilot(out_dir: Path, modes: str, *, seeds: str = "42", n_boot: int = 200) -> tuple[dict[str, Any], Path]:
    argv = [
        "--tiny-debug",
        "--modes",
        modes,
        "--seeds",
        seeds,
        "--num-steps",
        "4",
        "--eval-size",
        "16",
        "--n-boot",
        str(n_boot),
        "--log-every",
        "0",
        "--output-dir",
        str(out_dir),
    ]
    res = rgp.run(rgp.parse_args(argv))
    json_path = out_dir / rgp.RESULTS_FILENAME
    return res, json_path


def test_merge_three_separate_tiny_debug_arms_reproduces_exact_sequential_verdict(tmp_path: Path) -> None:
    # 1. Single sequential 3-arm baseline run.
    seq_res, seq_path = _run_tiny_pilot(tmp_path / "seq", "grpo_80_20,cdwb,random_u")
    seq_disk = json.loads(seq_path.read_text(encoding="utf-8"))

    # 2. Three completely separate single-arm runs (simulating 3 parallel Modal containers).
    arm_paths: list[Path] = []
    for arm in ("grpo_80_20", "cdwb", "random_u"):
        _, p = _run_tiny_pilot(tmp_path / f"arm_{arm}", arm)
        arm_paths.append(p)

    # 3a. Merge raw JSONs directly: if `initial_signature` is not yet serialized by `run_grpo_pilot`,
    # verify `merge_pilot_arms` honestly leaves `all arms started from identical weights` unchecked
    # rather than fabricating `True`.
    raw_docs = [json.loads(p.read_text(encoding="utf-8")) for p in arm_paths]
    has_sig = any(
        d.get("initial_signature") is not None
        or any(
            sd.get("initial_signature") is not None
            or any(r.get("initial_signature") is not None for r in sd.get("runs", {}).values())
            for sd in d.get("seeds", {}).values()
        )
        for d in raw_docs
    )
    if not has_sig:
        unverified, _ = mpa.validate_and_merge_arm_jsons(raw_docs)
        assert unverified["merge_integrity"]["verified_initial_signature"] is False
        id_pre = [p for p in unverified["verdict"]["preconditions"] if "identical weights" in p["name"]]
        assert len(id_pre) == 1 and id_pre[0]["passed"] is None

    # 3b. With matching `initial_signature` (as written by parallel containers sharing identical init weights),
    # Merging the 3 separate JSONs must reproduce the exact `build_verdict` output of the sequential run.
    sig_paths: list[Path] = []
    for idx, (arm, doc) in enumerate(zip(("grpo_80_20", "cdwb", "random_u"), raw_docs)):
        d = copy.deepcopy(doc)
        if not has_sig:
            d["initial_signature"] = {"42": "sha256:identical_tiny_debug_seed42"}
        sp = tmp_path / f"sig_{arm}.json"
        sp.write_text(json.dumps(d), encoding="utf-8")
        sig_paths.append(sp)

    merged_dir = tmp_path / "merged"
    unified, verdict, json_path, plot_path = mpa.merge_arm_json_files(sig_paths, merged_dir)

    assert json_path.is_file()
    assert plot_path is not None and plot_path.is_file() and plot_path.stat().st_size > 5_000
    assert unified["merge_integrity"]["verified_initial_signature"] is True
    assert unified["merge_integrity"]["arms"] == ["grpo_80_20", "cdwb", "random_u"]

    # Strict JSON validation (no NaN / Infinity).
    merged_disk = json.loads(
        json_path.read_text(encoding="utf-8"),
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Non-strict JSON constant: {x}")),
    )

    # Exact `build_verdict` equivalence against the single sequential 3-arm run.
    assert merged_disk["verdict"] == seq_disk["verdict"]
    assert merged_disk["verdict_scope"] == seq_disk["verdict_scope"]
    assert merged_disk["comparisons"] == seq_disk["comparisons"]
    assert merged_disk["power"] == seq_disk["power"]
    assert verdict.exit_code == seq_res["_verdict_exit_code"]


def test_merge_four_arms_with_tokendrop_global_and_cli_plot(tmp_path: Path) -> None:
    # Produce 3 real tiny-debug arms + 1 synthetic `tokendrop_global` arm from the exact same init/eval.
    arm_paths: list[Path] = []
    for arm in ("grpo_80_20", "cdwb", "random_u"):
        _, p = _run_tiny_pilot(tmp_path / f"arm_{arm}", arm)
        d = json.loads(p.read_text(encoding="utf-8"))
        d["initial_signature"] = "sha256:shared_4arm_init"
        d["eval_item_ids"] = list(d["pre_eval"]["task_ids"])
        d["pre_correct"] = list(d["pre_eval"]["correct"])
        p.write_text(json.dumps(d), encoding="utf-8")
        arm_paths.append(p)

    # Construct a realistic 4th container JSON for `tokendrop_global`.
    td_doc = json.loads(arm_paths[2].read_text(encoding="utf-8"))
    td_run = copy.deepcopy(td_doc["seeds"]["42"]["runs"]["random_u"])
    td_run["mode"] = "tokendrop_global"
    # Flip a couple of items to guarantee non-degenerate discordant pairs vs cdwb.
    corr = list(td_run["post_eval"]["correct"])
    corr[0] = not corr[0]
    corr[1] = not corr[1]
    td_run["post_eval"]["correct"] = corr
    td_run["post_eval"]["n_correct"] = int(sum(corr))
    td_run["post_eval"]["accuracy"] = float(sum(corr)) / max(1, len(corr))
    td_run["post_eval_accuracy"] = td_run["post_eval"]["accuracy"]
    td_run["post_correct"] = list(corr)
    td_doc["config"]["modes"] = "tokendrop_global"
    td_doc["config"]["arm_list"] = ["tokendrop_global"]
    td_doc["seeds"]["42"]["runs"] = {"tokendrop_global": td_run}
    td_doc["runs"] = {"tokendrop_global": td_run}
    td_path = tmp_path / "arm_tokendrop_global.json"
    td_path.write_text(json.dumps(td_doc), encoding="utf-8")

    out_dir = tmp_path / "merged_4arm"
    rc = mpa.main([
        "--arm-jsons",
        ",".join(str(p) for p in [*arm_paths, td_path]),
        "--output-dir",
        str(out_dir),
    ])
    assert rc == 0

    merged = json.loads((out_dir / rgp.RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert (out_dir / mpa.PLOT_FILENAME).stat().st_size > 5_000
    assert merged["merge_integrity"]["arms"] == ["grpo_80_20", "cdwb", "random_u", "tokendrop_global"]
    assert merged["merge_integrity"]["extra_arms"] == ["tokendrop_global"]
    assert "cdwb_vs_tokendrop_global" in merged["comparisons"]
    assert "tokendrop_global_vs_grpo_80_20" in merged["comparisons"]
    assert "tokendrop_global_vs_pretraining" in merged["comparisons"]
    assert "cdwb_vs_tokendrop_global" in merged["power"]
    assert "tokendrop_global" in merged["extra_arm_diagnostics"]
    assert any("tokendrop_global" in note for note in merged["verdict"]["notes"])


def test_cross_container_integrity_rejects_all_tampering(tmp_path: Path) -> None:
    docs: list[dict[str, Any]] = []
    for arm in ("grpo_80_20", "cdwb", "random_u"):
        _, p = _run_tiny_pilot(tmp_path / f"base_{arm}", arm)
        d = json.loads(p.read_text(encoding="utf-8"))
        d["initial_signature"] = {"42": "sha256:matching"}
        docs.append(d)

    # Sanity: unmodified set merges cleanly.
    unified, _ = mpa.validate_and_merge_arm_jsons(docs)
    assert unified["merge_integrity"]["verified_initial_signature"] is True

    # 1. Mismatched initial_signature
    bad = copy.deepcopy(docs)
    bad[1]["initial_signature"] = {"42": "sha256:TAMPERED"}
    with pytest.raises(mpa.MergeIntegrityError, match="initial_signature"):
        mpa.validate_and_merge_arm_jsons(bad)

    # 2. Partial initial_signature (missing from one container)
    bad = copy.deepcopy(docs)
    del bad[2]["initial_signature"]
    with pytest.raises(mpa.MergeIntegrityError, match="initial_signature"):
        mpa.validate_and_merge_arm_jsons(bad)

    # 3. Mismatched eval_item_ids
    bad = copy.deepcopy(docs)
    bad[1]["pre_eval"]["task_ids"] = list(reversed(bad[1]["pre_eval"]["task_ids"]))
    with pytest.raises(mpa.MergeIntegrityError, match="eval_item_ids"):
        mpa.validate_and_merge_arm_jsons(bad)

    # 4. Mismatched pre_correct
    bad = copy.deepcopy(docs)
    bad[2]["pre_eval"]["correct"][0] = not bad[2]["pre_eval"]["correct"][0]
    with pytest.raises(mpa.MergeIntegrityError, match="pre_correct"):
        mpa.validate_and_merge_arm_jsons(bad)

    # 5. Mismatched config (num_steps / lr / model)
    for key, val in (("num_steps", 99), ("lr", 1e-6), ("model", "other/model")):
        bad = copy.deepcopy(docs)
        bad[1]["config"][key] = val
        with pytest.raises(mpa.MergeIntegrityError, match=key):
            mpa.validate_and_merge_arm_jsons(bad)

    # 6. Duplicate arm across files
    bad = [copy.deepcopy(docs[0]), copy.deepcopy(docs[0]), copy.deepcopy(docs[2])]
    with pytest.raises(mpa.MergeIntegrityError, match="Duplicate"):
        mpa.validate_and_merge_arm_jsons(bad)

    # 7. Missing core arm when require_core_arms=True (and allowed when False)
    with pytest.raises(mpa.MergeIntegrityError, match="Missing required Gate C core arm"):
        mpa.validate_and_merge_arm_jsons(docs[:2], require_core_arms=True)
    partial, _ = mpa.validate_and_merge_arm_jsons(docs[:2], require_core_arms=False)
    assert partial["merge_integrity"]["arms"] == ["grpo_80_20", "cdwb"]

    # 8. Incomplete source JSON
    bad = copy.deepcopy(docs)
    bad[0]["complete"] = False
    with pytest.raises(mpa.MergeIntegrityError, match="incomplete"):
        mpa.validate_and_merge_arm_jsons(bad)

    # 9. Mismatched post_eval.task_ids
    bad = copy.deepcopy(docs)
    bad[1]["seeds"]["42"]["runs"]["cdwb"]["post_eval"]["task_ids"][0] = "wrong-id"
    with pytest.raises(mpa.MergeIntegrityError, match="post_eval.task_ids"):
        mpa.validate_and_merge_arm_jsons(bad)


def test_multi_seed_merge_and_exit_code_from_verdict(tmp_path: Path) -> None:
    seq_res, seq_path = _run_tiny_pilot(tmp_path / "seq_ms", "grpo_80_20,cdwb,random_u", seeds="42,43")
    seq_disk = json.loads(seq_path.read_text(encoding="utf-8"))

    arm_paths: list[Path] = []
    for arm in ("grpo_80_20", "cdwb", "random_u"):
        _, p = _run_tiny_pilot(tmp_path / f"ms_{arm}", arm, seeds="42,43")
        d = json.loads(p.read_text(encoding="utf-8"))
        d["initial_signature"] = {"42": "sha256:s42", "43": "sha256:s43"}
        p.write_text(json.dumps(d), encoding="utf-8")
        arm_paths.append(p)

    out_dir = tmp_path / "merged_ms"
    rc = mpa.main([
        "--arm-jsons",
        *(str(p) for p in arm_paths),
        "--output-dir",
        str(out_dir),
        "--exit-code-from-verdict",
    ])
    assert rc == int(seq_res["_verdict_exit_code"])

    merged_disk = json.loads((out_dir / rgp.RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert merged_disk["merge_integrity"]["seeds"] == [42, 43]
    assert merged_disk["verdict"] == seq_disk["verdict"]
    assert merged_disk["comparisons"] == seq_disk["comparisons"]
    assert merged_disk["power"] == seq_disk["power"]
    assert (out_dir / mpa.PLOT_FILENAME).stat().st_size > 5_000
