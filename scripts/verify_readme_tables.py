#!/usr/bin/env python3
"""CPU-only table regenerator and integrity check for Modal results in README.md.

Reads tracked JSON artifacts in `results/modal_verified/`, recomputes all paired CIs
(including Patch-Token Accuracy and repo-clustered bootstrap sensitivity), verifies
provenance signatures, eval-ID ordering, and headline metrics, and prints Markdown
tables with consistent GiB memory units.

Usage:
    python scripts/verify_readme_tables.py
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.merge_swebench_rft import validate_and_merge_swebench_rft

VERIFIED_DIR = REPO_ROOT / "results" / "modal_verified"


def _load_json(rel: str) -> dict[str, Any]:
    path = VERIFIED_DIR / rel
    if not path.is_file():
        raise FileNotFoundError(f"Missing verified artifact: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _repo_cluster_bootstrap(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    metric: str,
    *,
    n_boot: int = 10_000,
    seed: int = 42,
    equal_repo_weight: bool = False,
) -> tuple[float, float, float]:
    by_repo: dict[str, list[float]] = defaultdict(list)
    for ra, rb in zip(records_a, records_b):
        assert ra["instance_id"] == rb["instance_id"]
        assert ra["repo"] == rb["repo"]
        by_repo[str(ra["repo"])].append(float(ra[metric]) - float(rb[metric]))

    repos = sorted(by_repo.keys())
    repo_arrays = [np.asarray(by_repo[r], dtype=np.float64) for r in repos]
    n_repos = len(repos)
    if equal_repo_weight:
        point = float(np.mean([arr.mean() for arr in repo_arrays]))
    else:
        point = float(np.concatenate(repo_arrays).mean())

    rng = np.random.default_rng(seed)
    repo_means = np.asarray([arr.mean() for arr in repo_arrays], dtype=np.float64)
    repo_counts = np.asarray([len(arr) for arr in repo_arrays], dtype=np.float64)
    repo_sums = repo_means * repo_counts

    draw = rng.integers(0, n_repos, size=(n_boot, n_repos))
    if equal_repo_weight:
        boot_vals = repo_means[draw].mean(axis=1)
    else:
        boot_vals = repo_sums[draw].sum(axis=1) / repo_counts[draw].sum(axis=1)

    lo, hi = np.quantile(boot_vals, [0.025, 0.975])
    return point, float(lo), float(hi)


def verify_swebench_sft() -> None:
    print("## 1. Real SWE-bench Gold-Patch SFT (`Qwen/Qwen3-8B`, H100 80GB, `results/modal_verified/swebench_rft_h100_qwen3_8b/`)")
    arm_files = [
        "swebench_rft_h100_qwen3_8b/swebench_rft_arm_dense_full_ckpt.json",
        "swebench_rft_h100_qwen3_8b/swebench_rft_arm_cdwb_nested_u_ckpt.json",
        "swebench_rft_h100_qwen3_8b/swebench_rft_arm_tokendrop_global_u_ckpt.json",
        "swebench_rft_h100_qwen3_8b/swebench_rft_arm_random_u_u_ckpt.json",
    ]
    docs = [_load_json(p) for p in arm_files]
    merged, verdict = validate_and_merge_swebench_rft(docs, source_labels=arm_files, n_boot=5000, seed=42)
    assert verdict.status == "PASS", f"Expected PASS, got {verdict.status}"

    pre = merged["pre_eval"]
    dense_wall = merged["efficiency"]["dense_full_ckpt"]["total_train_wall_sec"]
    cdwb_wall = merged["efficiency"]["cdwb_nested_u_ckpt"]["total_train_wall_sec"]
    dense_vram = merged["efficiency"]["dense_full_ckpt"]["peak_cuda_mb"] / 1024.0
    cdwb_vram = merged["efficiency"]["cdwb_nested_u_ckpt"]["peak_cuda_mb"] / 1024.0
    time_red_pct = 100.0 * (1.0 - cdwb_wall / dense_wall)
    vram_red_pct = 100.0 * (1.0 - cdwb_vram / dense_vram)

    print(
        f"- Verdict: `{verdict.status}` | n_eval={merged['n_eval']} PRs ({len(merged['eval_repos'])} repos) | "
        f"Training-loop wall reduction: `{time_red_pct:.1f}%` ({dense_wall:.1f}s -> {cdwb_wall:.1f}s, {dense_wall/cdwb_wall:.2f}x) | "
        f"Peak allocated GiB reduction: `{vram_red_pct:.1f}%` ({dense_vram:.2f} -> {cdwb_vram:.2f} GiB, -{dense_vram-cdwb_vram:.2f} GiB)"
    )

    by_arm = {d["arm"]: d for d in docs}
    eval_lens = [int(r["seq_len"]) for r in by_arm["dense_full_ckpt"]["pre_eval"]["records"]]
    n_under_8k = sum(1 for L in eval_lens if L < 8192)
    print(
        f"- Train mean_seq_len={by_arm['dense_full_ckpt']['train_stats']['mean_seq_len']:.2f}, "
        f"mean_loss_frac={100.0 * by_arm['dense_full_ckpt']['train_stats']['mean_loss_frac']:.3f}% | "
        f"Eval seq_len: min={min(eval_lens)}, max={max(eval_lens)}, <8192={n_under_8k}/{len(eval_lens)}"
    )

    print("\n| Arm (internal key) | Patch NLL | Patch PPL | Edit NLL | Patch Acc | Edit Acc | Loop min | E2E / Fwd+Bwd | Peak GiB |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    print(
        f"| `pre_eval` | {pre['patch_nll']['mean']:.4f} | {pre['patch_ppl']:.2f} | "
        f"{pre['edit_line_nll']['mean']:.4f} | {100*pre['patch_tok_acc']['mean']:.2f}% | "
        f"{100*pre['edit_line_tok_acc']['mean']:.2f}% | — | — | — |"
    )
    for arm in merged["arms"]:
        ev = merged["arms_summary"][arm]["post_eval"]
        ef = merged["efficiency"][arm]
        print(
            f"| `{arm}` | {ev['patch_nll']['mean']:.4f} | {ev['patch_ppl']:.2f} | "
            f"{ev['edit_line_nll']['mean']:.4f} | {100*ev['patch_tok_acc']['mean']:.2f}% | "
            f"{100*ev['edit_line_tok_acc']['mean']:.2f}% | {ef['total_train_wall_sec']/60.0:.2f} | "
            f"{ef['end_to_end_speedup']:.2f}x / {ef['fwd_bwd_opt_speedup']:.2f}x | {ef['peak_cuda_mb']/1024.0:.2f} |"
        )

    print("\nPaired 95% conservative CIs (envelope of percentile bootstrap & Student-t):")
    for key in (
        "cdwb_nested_u_ckpt_minus_dense_full_ckpt",
        "cdwb_nested_u_ckpt_minus_tokendrop_global_u_ckpt",
        "cdwb_nested_u_ckpt_minus_random_u_u_ckpt",
        "tokendrop_global_u_ckpt_minus_dense_full_ckpt",
        "tokendrop_global_u_ckpt_minus_random_u_u_ckpt",
    ):
        c = merged["comparisons"][key]
        pn, en, pa, ea = c["patch_nll"], c["edit_line_nll"], c["patch_tok_acc"], c["edit_line_tok_acc"]
        print(
            f"- `{key}`: Patch NLL {pn['diff_mean']:+.4f} [{pn['ci'][0]:+.4f}, {pn['ci'][1]:+.4f}] (wins {pn['n_cand_better']}/{pn['n']}) | "
            f"Edit NLL {en['diff_mean']:+.4f} [{en['ci'][0]:+.4f}, {en['ci'][1]:+.4f}] | "
            f"Patch Acc {100*pa['diff_mean']:+.3f}pp [{100*pa['ci'][0]:+.3f}, {100*pa['ci'][1]:+.3f}] | "
            f"Edit Acc {100*ea['diff_mean']:+.2f}pp [{100*ea['ci'][0]:+.2f}, {100*ea['ci'][1]:+.2f}]"
        )

    cdwb_rec = by_arm["cdwb_nested_u_ckpt"]["post_eval"]["records"]
    resn_rec = by_arm["tokendrop_global_u_ckpt"]["post_eval"]["records"]
    rand_rec = by_arm["random_u_u_ckpt"]["post_eval"]["records"]
    _, lo_pr, hi_pr = _repo_cluster_bootstrap(cdwb_rec, resn_rec, "patch_nll", equal_repo_weight=False)
    _, lo_eq, hi_eq = _repo_cluster_bootstrap(cdwb_rec, rand_rec, "patch_nll", equal_repo_weight=True)
    print(
        f"- Repo-cluster bootstrap (12 repos, 10k resamples): "
        f"`CDWB - GlobalResNorm` (PR-weighted) [{lo_pr:+.5f}, {hi_pr:+.5f}] | "
        f"`CDWB - Random-U` (equal-repo-weighted) [{lo_eq:+.5f}, {hi_eq:+.5f}]"
    )

    # Extended 5 decoupling and efficiency controls (same pre_eval, initial_signature, data_seed=42)
    from cdwb.gate_stats import paired_diff_ci

    extra_arms = [
        "dense_nockpt",
        "cdwb_nested_cached_u_ckpt",
        "cdwb_1hop_u_ckpt",
        "resnorm_nested_u_ckpt",
        "random_u_3ep_u_ckpt",
    ]
    all_docs = dict(by_arm)
    ref_sig = by_arm["dense_full_ckpt"]["initial_signature"]
    ref_ids = by_arm["dense_full_ckpt"]["eval_instance_ids"]
    for ea in extra_arms:
        ed = _load_json(f"swebench_rft_h100_qwen3_8b/swebench_rft_arm_{ea}.json")
        assert ed["complete"] is True, f"{ea} incomplete"
        assert ed["initial_signature"] == ref_sig, f"{ea} initial_signature mismatch"
        assert ed["eval_instance_ids"] == ref_ids, f"{ea} eval_instance_ids mismatch"
        post_ids = [r["instance_id"] for r in ed["post_eval"]["records"]]
        assert post_ids == ref_ids, f"{ea} post_eval instance_id order mismatch"
        all_docs[ea] = ed

    print("\nExtended 5 control arms (shared pre_eval & initial_signature):")
    print("| Arm | GPU | Patch NLL | Edit NLL | Patch Acc | Edit Acc | Wall (s) | Sel (bb/alloc) | Peak GiB |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for ea in extra_arms:
        ed = all_docs[ea]
        pe = ed["post_eval"]
        ts = ed["train_stats"]
        sel_s = f"{ts['select_sec']:.1f}s ({ts['select_backbone_sec']:.1f}/{ts['select_alloc_sec']:.1f})"
        print(
            f"| `{ea}` | {ed['environment']['gpu_name']} | {pe['mean_patch_nll']:.4f} | "
            f"{pe['mean_edit_line_nll']:.4f} | {100*pe['mean_patch_tok_acc']:.2f}% | "
            f"{100*pe['mean_edit_line_tok_acc']:.2f}% | {ts['total_train_wall_sec']:.1f} | "
            f"{sel_s} | {ts['peak_cuda_mb']/1024.0:.2f} |"
        )

    for a, b in (
        ("cdwb_nested_u_ckpt", "resnorm_nested_u_ckpt"),
        ("cdwb_nested_u_ckpt", "cdwb_1hop_u_ckpt"),
        ("cdwb_1hop_u_ckpt", "tokendrop_global_u_ckpt"),
        ("cdwb_nested_cached_u_ckpt", "cdwb_nested_u_ckpt"),
        ("cdwb_nested_cached_u_ckpt", "dense_full_ckpt"),
        ("cdwb_nested_cached_u_ckpt", "dense_nockpt"),
        ("cdwb_nested_cached_u_ckpt", "resnorm_nested_u_ckpt"),
        ("cdwb_nested_cached_u_ckpt", "random_u_3ep_u_ckpt"),
    ):
        ra = all_docs[a]["post_eval"]["records"]
        rb = all_docs[b]["post_eval"]["records"]
        p_ci = paired_diff_ci([r["patch_nll"] for r in ra], [r["patch_nll"] for r in rb], n_boot=5000, seed=42)
        e_ci = paired_diff_ci([r["edit_line_nll"] for r in ra], [r["edit_line_nll"] for r in rb], n_boot=5000, seed=42)
        pa_ci = paired_diff_ci([r["patch_tok_acc"] for r in ra], [r["patch_tok_acc"] for r in rb], n_boot=5000, seed=42)
        pw = sum(1 for x, y in zip(ra, rb) if x["patch_nll"] < y["patch_nll"])
        print(
            f"- `{a} - {b}`: Patch NLL {p_ci.estimate:+.4f} [{p_ci.lo:+.4f}, {p_ci.hi:+.4f}] (wins {pw}/100) | "
            f"Edit NLL {e_ci.estimate:+.4f} [{e_ci.lo:+.4f}, {e_ci.hi:+.4f}] | "
            f"Patch Acc {100*pa_ci.estimate:+.3f}pp [{100*pa_ci.lo:+.3f}, {100*pa_ci.hi:+.3f}]"
        )

    # Partial-layer checkpointing dense baselines (seed=42, pinned H100!)
    p50 = _load_json("swebench_rft_h100_qwen3_8b/swebench_rft_arm_dense_partial_ckpt_50.json")
    p33 = _load_json("swebench_rft_h100_qwen3_8b/swebench_rft_arm_dense_partial_ckpt_33.json")
    assert p50["complete"] is True and p50["environment"]["gpu_name"] == "NVIDIA H100 80GB HBM3"
    assert p50["initial_signature"] == ref_sig and p50["eval_instance_ids"] == ref_ids
    assert [r["instance_id"] for r in p50["post_eval"]["records"]] == ref_ids
    assert p33["complete"] is False and p33["oom"] is True and p33["environment"]["gpu_name"] == "NVIDIA H100 80GB HBM3"
    print(
        f"\nPartial-layer checkpointing dense baselines (seed=42, pinned H100 80GB):\n"
        f"- `dense_partial_ckpt_50` (18/36 ckpt, expandable_segments=True): Patch NLL={p50['post_eval']['mean_patch_nll']:.4f}, "
        f"Edit NLL={p50['post_eval']['mean_edit_line_nll']:.4f}, wall={p50['train_stats']['total_train_wall_sec']/60.0:.2f} min "
        f"({p50['train_stats']['total_train_wall_sec']:.1f}s), peak={p50['train_stats']['peak_cuda_mb']/1024.0:.2f} GiB\n"
        f"- `dense_partial_ckpt_33` (12/36 ckpt): OOM at step {p33['oom_info']['oom_step']} "
        f"(seq_len={p33['oom_info']['oom_seq_len']}, peak={p33['oom_info']['peak_cuda_mb']/1024.0:.2f} GiB)"
    )

    # 3-seed pinned-H100 replication & context-path audit (seeds 42, 43, 44; fixed data_seed=42)
    arms_3s = [
        "dense_full_ckpt",
        "cdwb_nested_cached_u_ckpt",
        "head_tail_window_u_ckpt",
        "local_window_u_ckpt",
        "tokendrop_global_u_ckpt",
        "random_u_u_ckpt",
        "prefix_stopgrad_u_ckpt",
    ]
    seeds = (42, 43, 44)
    sdata: dict[int, dict[str, dict[str, Any]]] = {s: {} for s in seeds}
    for s in seeds:
        sub = "swebench_rft_h100_qwen3_8b" if s == 42 else f"swebench_rft_h100_qwen3_8b/seed{s}"
        for a in arms_3s:
            d = _load_json(f"{sub}/swebench_rft_arm_{a}.json")
            assert d["complete"] is True, f"seed {s} {a} incomplete"
            assert d["environment"]["gpu_name"] == "NVIDIA H100 80GB HBM3", f"seed {s} {a} wrong GPU"
            assert d["eval_instance_ids"] == ref_ids, f"seed {s} {a} eval_ids mismatch"
            assert [r["instance_id"] for r in d["post_eval"]["records"]] == ref_ids
            if a != "dense_full_ckpt":
                assert d["max_inactive_hidden_grad"] == 0.0
            sdata[s][a] = d
        sig_s = sdata[s]["dense_full_ckpt"]["initial_signature"]
        for a in arms_3s:
            assert sdata[s][a]["initial_signature"] == sig_s, f"seed {s} {a} initial_signature mismatch"

    print("\n3-seed pinned-H100 replication (seeds 42, 43, 44; fixed data_seed=42; 21/21 H100 80GB):")
    print("| Arm | Patch NLL (mean +/- sd) | Edit NLL (mean +/- sd) | Patch Acc | Edit Acc | Wall (min) | Peak GiB |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for a in arms_3s:
        pn = [sdata[s][a]["post_eval"]["mean_patch_nll"] for s in seeds]
        en = [sdata[s][a]["post_eval"]["mean_edit_line_nll"] for s in seeds]
        pa = [100.0 * sdata[s][a]["post_eval"]["mean_patch_tok_acc"] for s in seeds]
        ea = [100.0 * sdata[s][a]["post_eval"]["mean_edit_line_tok_acc"] for s in seeds]
        wl = [sdata[s][a]["train_stats"]["total_train_wall_sec"] / 60.0 for s in seeds]
        vr = [sdata[s][a]["train_stats"]["peak_cuda_mb"] / 1024.0 for s in seeds]
        print(
            f"| `{a}` | {np.mean(pn):.4f} +/- {np.std(pn, ddof=1):.4f} | "
            f"{np.mean(en):.4f} +/- {np.std(en, ddof=1):.4f} | {np.mean(pa):.2f}% | "
            f"{np.mean(ea):.2f}% | {np.mean(wl):.2f} | {np.mean(vr):.2f} |"
        )

    def _pr_avg(arm: str, metric: str) -> list[float]:
        return [float(np.mean([sdata[s][arm]["post_eval"]["records"][i][metric] for s in seeds])) for i in range(100)]

    print("3-seed PR-averaged paired 95% CIs (n=100 independent PRs, conditional on training seeds):")
    for a, b in (
        ("cdwb_nested_cached_u_ckpt", "dense_full_ckpt"),
        ("cdwb_nested_cached_u_ckpt", "head_tail_window_u_ckpt"),
        ("cdwb_nested_cached_u_ckpt", "local_window_u_ckpt"),
        ("cdwb_nested_cached_u_ckpt", "tokendrop_global_u_ckpt"),
        ("cdwb_nested_cached_u_ckpt", "random_u_u_ckpt"),
        ("cdwb_nested_cached_u_ckpt", "prefix_stopgrad_u_ckpt"),
        ("head_tail_window_u_ckpt", "dense_full_ckpt"),
        ("dense_full_ckpt", "prefix_stopgrad_u_ckpt"),
        ("head_tail_window_u_ckpt", "prefix_stopgrad_u_ckpt"),
        ("local_window_u_ckpt", "prefix_stopgrad_u_ckpt"),
        ("tokendrop_global_u_ckpt", "prefix_stopgrad_u_ckpt"),
        ("random_u_u_ckpt", "prefix_stopgrad_u_ckpt"),
    ):
        p_ci = paired_diff_ci(_pr_avg(a, "patch_nll"), _pr_avg(b, "patch_nll"), n_boot=5000, seed=42)
        e_ci = paired_diff_ci(_pr_avg(a, "edit_line_nll"), _pr_avg(b, "edit_line_nll"), n_boot=5000, seed=42)
        pa_ci = paired_diff_ci(_pr_avg(a, "patch_tok_acc"), _pr_avg(b, "patch_tok_acc"), n_boot=5000, seed=42)
        pw = sum(1 for x, y in zip(_pr_avg(a, "patch_nll"), _pr_avg(b, "patch_nll")) if x < y)
        print(
            f"- `{a} - {b}`: Patch NLL {p_ci.estimate:+.4f} [{p_ci.lo:+.4f}, {p_ci.hi:+.4f}] (wins {pw}/100) | "
            f"Edit NLL {e_ci.estimate:+.4f} [{e_ci.lo:+.4f}, {e_ci.hi:+.4f}] | "
            f"Patch Acc {100*pa_ci.estimate:+.3f}pp [{100*pa_ci.lo:+.3f}, {100*pa_ci.hi:+.3f}]"
        )
    ctx_tot = float(np.mean([sdata[s]["dense_full_ckpt"]["post_eval"]["mean_patch_nll"] - sdata[s]["prefix_stopgrad_u_ckpt"]["post_eval"]["mean_patch_nll"] for s in seeds]))
    for a in (
        "cdwb_nested_cached_u_ckpt",
        "head_tail_window_u_ckpt",
        "local_window_u_ckpt",
        "tokendrop_global_u_ckpt",
        "random_u_u_ckpt",
    ):
        g = float(np.mean([sdata[s][a]["post_eval"]["mean_patch_nll"] - sdata[s]["prefix_stopgrad_u_ckpt"]["post_eval"]["mean_patch_nll"] for s in seeds]))
        print(f"  context-path recovery `{a}`: {g:+.4f} / {ctx_tot:+.4f} ({100.0 * g / ctx_tot:.1f}%)")

    # Length & supervision-sparsity stratification (3-seed PR averages)
    r0 = sdata[42]["dense_full_ckpt"]["post_eval"]["records"]
    lens = np.asarray([int(r["seq_len"]) for r in r0])
    fracs = np.asarray([float(r["n_patch_tokens"]) / float(r["seq_len"]) for r in r0])
    pr_d = np.asarray(_pr_avg("dense_full_ckpt", "patch_nll"))
    pr_sg = np.asarray(_pr_avg("prefix_stopgrad_u_ckpt", "patch_nll"))
    pr_c = np.asarray(_pr_avg("cdwb_nested_cached_u_ckpt", "patch_nll"))
    pr_ht = np.asarray(_pr_avg("head_tail_window_u_ckpt", "patch_nll"))
    print("3-seed length & supervision-sparsity stratification:")
    for label, mask in (
        ("T<=8192", lens <= 8192),
        ("T>8192", lens > 8192),
        ("T>=10000", lens >= 10000),
        ("|S|/T>=3%", fracs >= 0.03),
        ("|S|/T<3%", fracs < 0.03),
    ):
        gap = float((pr_sg[mask] - pr_d[mask]).mean())
        c_rec = 100.0 * float((pr_sg[mask] - pr_c[mask]).mean()) / gap
        ht_rec = 100.0 * float((pr_sg[mask] - pr_ht[mask]).mean()) / gap
        print(
            f"  - {label:9s} (n={int(mask.sum()):2d}): dense-stopgrad={-gap:+.5f} | "
            f"CDWB rec={c_rec:5.1f}% | head_tail rec={ht_rec:5.1f}% | CDWB-head_tail={float((pr_c[mask]-pr_ht[mask]).mean()):+.5f}"
        )


def verify_systems_and_fusion() -> None:
    # benchmark_kernels.py / sweep_scaling.py record bytes / 1e6; dividing by 1073.741824 gives GiB (bytes / 1024^3).
    mb_to_gib = 1024.0 ** 3 / 1e6
    print("\n## 2. Systems Scaling & Scoring-Pass Fusion (`Qwen/Qwen3-8B`, BF16, H100 80GB, GiB)")
    b16 = _load_json("bench_h100_Qwen_Qwen3-8B_16384_rho0.2.json")
    sweep = _load_json("scaling_sweep.json")
    f16 = _load_json("bench_h100_Qwen_Qwen3-8B_16384_rho0.2_nested_fusion.json")
    f32 = _load_json("bench_h100_Qwen_Qwen3-8B_32768_rho0.2_nested_fusion.json")

    b16_r = {r["mode"]: r for r in b16["results"]}
    print(
        f"- Standalone 16K mean step (`bench_h100_Qwen_Qwen3-8B_16384_rho0.2.json`): "
        f"dense_nockpt=OOM ({b16_r['dense_nockpt']['peak_cuda_mb']/mb_to_gib:.2f} GiB) | "
        f"dense_full_ckpt={b16_r['dense_full_ckpt']['step_ms']:.2f}ms ({b16_r['dense_full_ckpt']['peak_cuda_mb']/mb_to_gib:.2f} GiB, saved {b16_r['dense_full_ckpt']['saved_device_mb']/mb_to_gib:.2f} GiB) | "
        f"cdwb_u_ckpt_resident={b16_r['cdwb_u_ckpt_resident']['step_ms']:.2f}ms ({b16_r['cdwb_u_ckpt_resident']['peak_cuda_mb']/mb_to_gib:.2f} GiB) | "
        f"cdwb_u_ckpt_stream={b16_r['cdwb_u_ckpt_stream']['step_ms']:.2f}ms ({b16_r['cdwb_u_ckpt_stream']['peak_cuda_mb']/mb_to_gib:.2f} GiB)"
    )

    sw_base = {int(k): v for k, v in sweep["baselines"].items()}
    sw_cell = {(int(c["seq_len"]), round(float(c["rho"]), 2)): c["results"] for c in sweep["cells"]}
    for T, rho in ((16384, 0.20), (32768, 0.20), (32768, 0.10)):
        df = sw_base[T]["dense_full_ckpt"]
        no = sw_base[T]["dense_nockpt"]
        rs = sw_cell[(T, rho)]["cdwb_u_ckpt_resident"]
        st = sw_cell[(T, rho)]["cdwb_u_ckpt_stream"]
        print(
            f"- Sweep median T={T}, rho={rho:.2f} (`scaling_sweep.json`): "
            f"dense_nockpt=OOM ({no['peak_cuda_mb']/mb_to_gib:.2f} GiB) | "
            f"dense_full={df['step_median_ms']:.2f}ms ({df['peak_cuda_mb']/mb_to_gib:.2f} GiB) | "
            f"resident={rs['step_median_ms']:.2f}ms ({rs['peak_cuda_mb']/mb_to_gib:.2f} GiB) | "
            f"stream={st['step_median_ms']:.2f}ms ({df['step_median_ms']/st['step_median_ms']:.2f}x median step, "
            f"{df['bwd_ms']/st['bwd_ms']:.2f}x mean bwd, {st['peak_cuda_mb']/mb_to_gib:.2f} GiB, "
            f"delta={(df['peak_cuda_mb']-st['peak_cuda_mb'])/mb_to_gib:.2f} GiB, "
            f"saved_ratio={df['saved_device_mb']/st['saved_device_mb']:.2f}x)"
        )

    print("\nScoring-pass 1-hop fusion (both denominators, from `bench_h100_*_nested_fusion.json`, medians):")
    print("| Config & Mode | Incr. harvest (ms) | Dense / (Sparse + incr) | (Dense + score) / (Sparse + fused score) | Peak GiB | Saved GPU GiB |")
    print("|---|---:|---:|---:|---:|---:|")
    for tag, doc, mode_key in (
        ("16K shared resident", f16, "cdwb_u_ckpt_resident"),
        ("16K nested stream (proj.)", f16, "cdwb_nested_u_ckpt_stream"),
        ("32K shared stream", f32, "cdwb_u_ckpt_stream"),
        ("32K nested stream (proj.)", f32, "cdwb_nested_u_ckpt_stream"),
    ):
        rmap = {r["mode"]: r for r in doc["results"]}
        sf = doc["scoring_fusion_timing"]
        dense_m = rmap["dense_full_ckpt"]["step_median_ms"]
        sparse_m = rmap[mode_key]["step_median_ms"]
        bare_s = sf["scoring_only"]["median"]
        fused_s = sf["scoring_plus_1hop"]["median"]
        incr = sf["incremental_1hop_median_ms"]
        r_incr = dense_m / (sparse_m + incr)
        r_full = (dense_m + bare_s) / (sparse_m + fused_s)
        print(
            f"| {tag} | +{incr:.2f} | {r_incr:.2f}x | {r_full:.2f}x | "
            f"{rmap[mode_key]['peak_cuda_mb']/mb_to_gib:.2f} | {rmap[mode_key]['saved_device_mb']/mb_to_gib:.2f} |"
        )


def verify_fidelity() -> None:
    print("\n## 3. Gradient Fidelity (`Qwen/Qwen3-4B`, A100 80GB)")
    swe = _load_json("swebench_real_results.json")
    ag = _load_json("agentic_coding_results.json")
    lr = _load_json("longrange_stress.json")
    m80 = _load_json("grad_fidelity_math_l345_summary.json")
    m24 = _load_json("ablation_report.json")

    sa = swe["agg"]
    print(
        f"- Real SWE-bench Lite (n={swe['n_examples']} PRs, mean_len={swe['mean_seq_len']:.1f}, `swebench_real_results.json`): "
        f"nested={sa['cdwb_nested_cone']['global_grad_cosine']['mean']:.4f}/{sa['cdwb_nested_cone']['hunk_grad_cosine']['mean']:.4f} | "
        f"shared_1hop={sa['cdwb_1hop']['global_grad_cosine']['mean']:.4f}/{sa['cdwb_1hop']['hunk_grad_cosine']['mean']:.4f} | "
        f"shared_2hop={sa['cdwb_2hop']['global_grad_cosine']['mean']:.4f}/{sa['cdwb_2hop']['hunk_grad_cosine']['mean']:.4f} | "
        f"global_resnorm={sa['tokendrop_global']['global_grad_cosine']['mean']:.4f}/{sa['tokendrop_global']['hunk_grad_cosine']['mean']:.4f} | "
        f"bottom_up_proxy={sa['tokendrop_bottom_up']['global_grad_cosine']['mean']:.4f}/{sa['tokendrop_bottom_up']['hunk_grad_cosine']['mean']:.4f} "
        f"(leak={sa['tokendrop_bottom_up']['max_inactive_hidden_grad']:.3e})"
    )

    aa = ag["agg"]
    print(
        f"- Procedural Agentic Coding (n={ag['n_examples_valid']}/{ag['n_examples_generated']} valid, `agentic_coding_results.json`): "
        f"nested={aa['cdwb_nested_cone']['global_grad_cosine']['mean']:.4f}/{aa['cdwb_nested_cone']['bug_grad_cosine']['mean']:.4f} | "
        f"shared_2hop={aa['cdwb_2hop']['global_grad_cosine']['mean']:.4f}/{aa['cdwb_2hop']['bug_grad_cosine']['mean']:.4f} | "
        f"global_resnorm={aa['tokendrop_global']['global_grad_cosine']['mean']:.4f}/{aa['tokendrop_global']['bug_grad_cosine']['mean']:.4f} | "
        f"bottom_up_bug={aa['tokendrop_bottom_up']['bug_grad_cosine']['mean']:.4f} (leak={aa['tokendrop_bottom_up']['max_inactive_hidden_grad']:.3e})"
    )

    l2_blk = lr["real_model_longrange"]["summary"]["by_hops"]["2"]
    l2 = l2_blk["methods"]["cdwb_2hop"]
    n_lr = l2_blk["n"]
    n_lr_att = lr["real_model_longrange"]["summary"]["counts"]["2"]["attempted"]
    print(
        f"- Long-Range 2-Hop Stress (n={n_lr}/{n_lr_att} valid, `longrange_stress.json`): "
        f"cdwb_2hop global={l2['global_grad_cosine']['estimate']:.4f}, fact={l2['fact_grad_cosine']['estimate']:.4f}"
    )

    a20 = m80["agg"]["cdwb"]["0.2"]["cosine"]
    a30 = m80["agg"]["cdwb"]["0.3"]["cosine"]
    r20 = m80["agg"]["random"]["0.2"]["cosine"]
    print(
        f"- MATH L3-5 80-rollout fidelity (20/104 groups, median_len={m80['median_seq_len_analysed']:.1f}, `grad_fidelity_math_l345_summary.json`): "
        f"cdwb@0.20={a20['estimate']:.4f} [{a20['lo']:.4f}, {a20['hi']:.4f}] | "
        f"cdwb@0.30={a30['estimate']:.4f} | random@0.20={r20['estimate']:.4f}"
    )

    mr = m24["layer_adaptive_multi_rollout"]
    gc = mr["mean_grad_cosine_by_scheme"]
    lk = mr["max_inactive_hidden_grad_by_scheme"]
    print(
        f"- MATH L3-5 24-rollout ablation (`ablation_report.json`): "
        f"nested={gc['nested_causal_cone_ul']:.4f} (leak={lk['nested_causal_cone_ul']:.1f}) | "
        f"shared_1hop={gc['shared_u']:.4f} (leak={lk['shared_u']:.1f}) | "
        f"global_resnorm={gc['tokendrop_resnorm_shared']:.4f} (leak={lk['tokendrop_resnorm_shared']:.1f}) | "
        f"unconstrained={gc['unconstrained_adaptive_ul']:.4f} (leak={lk['unconstrained_adaptive_ul']:.3f})"
    )


def verify_stage_a_64k_and_cpu_offload() -> None:
    mb_to_gib = 1024.0 ** 3 / 1e6
    print("\n## 4. Stage A: H100 Parity, 16K-64K Compiled Scaling & 18-Cell Dense CPU Offload (`stage_a_32k_64k_h100/`)")
    parity = _load_json("stage_a_32k_64k_h100/stage_a_parity_summary.json")
    assert parity["returncode"] == 0, f"Stage A parity failed: {parity}"
    print(f"- H100 CUDA/Triton parity suite: returncode={parity['returncode']}, wall={parity['wall_sec']:.2f}s")

    for label, sweep_rel, offload_rel in (
        (
            "Full-FT (fwd+bwd, no optimizer state)",
            "stage_a_32k_64k_h100/Qwen_Qwen3-8B_fullft_multiturn/scaling_sweep.json",
            "stage_a_32k_64k_h100/dense_cpu_offload_fullft_h100.json",
        ),
        (
            "LoRA r=32 (fwd+bwd)",
            "stage_a_32k_64k_h100/Qwen_Qwen3-8B_lora_r32_multiturn/scaling_sweep.json",
            "stage_a_32k_64k_h100/dense_cpu_offload_lora_r32_h100.json",
        ),
    ):
        sw = _load_json(sweep_rel)
        off = _load_json(offload_rel)
        assert sw["environment"]["gpu_name"] == "NVIDIA H100 80GB HBM3"
        assert off["environment"]["gpu_name"] == "NVIDIA H100 80GB HBM3"
        cells = {(int(c["seq_len"]), round(float(c["rho"]), 2)): c["results"] for c in sw["cells"]}
        print(f"\n### {label}")
        print("| T | dense_full_comp (ms / GiB) | offload 75% / 50% / 0% (ms) | CDWB online rho=0.20 (ms / spd / GiB / host GiB) | recomp_o (ms / host GiB) |")
        print("|---:|---:|---|---:|---:|")
        for T in (16384, 32768, 65536):
            b = sw["baselines"][str(T)]
            ob = off["baselines"][str(T)]
            assert b["dense_nockpt"].get("status") == "OOM"
            if T >= 32768:
                assert b["dense_partial_ckpt_50_compiled"].get("status") == "OOM"
            df = b["dense_full_ckpt_compiled"]
            best_dense_ms = b["dense_partial_ckpt_50_compiled"]["step_median_ms"] if T == 16384 else df["step_median_ms"]
            o75 = ob["dense_partial_ckpt_75_cpu_offload_compiled"]["step_median_ms"]
            o50 = ob["dense_partial_ckpt_50_cpu_offload_compiled"]["step_median_ms"]
            o0 = ob["dense_nockpt_cpu_offload_compiled"]["step_median_ms"]
            # Assert dense CPU offload is strictly slower than GPU full-ckpt at every length & ckpt level
            assert o75 > df["step_median_ms"] and o50 > df["step_median_ms"] and o0 > df["step_median_ms"], (
                f"Expected dense CPU offload slower than dense_full_ckpt_compiled at T={T}"
            )
            on = cells[(T, 0.20)]["cdwb_online_nested_u_ckpt_stream"]
            ro = cells[(T, 0.20)]["cdwb_online_nested_u_ckpt_stream_recomp_o"]
            print(
                f"| {T} | {df['step_median_ms']:.1f} / {df['peak_cuda_mb']/mb_to_gib:.2f} | "
                f"{o75:.1f} / {o50:.1f} / {o0:.1f} | "
                f"{on['step_median_ms']:.1f} / {best_dense_ms/on['step_median_ms']:.2f}x / "
                f"{on['peak_cuda_mb']/mb_to_gib:.2f} / {on['saved_cpu_offload_mb']/mb_to_gib:.2f} | "
                f"{ro['step_median_ms']:.1f} / {ro['saved_cpu_offload_mb']/mb_to_gib:.2f} |"
            )


def verify_stage_b_swe_smith() -> None:
    print("\n## 5. Stage B: Real 32K-64K SWE-smith Agent Trajectory SFT (`stage_b_agent_traj_h100/`)")
    regimes = [
        (
            "64K LoRA 4-step probe (Qwen3-8B, stream_cpu)",
            "stage_b_agent_traj_h100/Qwen_Qwen3-8B_lora_r32_64k_swe-smith_n16_ep1_rho0.2_s42",
            ["dense_full_ckpt", "cdwb_nested_cached_u_ckpt", "prefix_stopgrad_u_ckpt"],
        ),
        (
            "32K Full-FT (Qwen3-4B, _FP32MasterAdamW, resident_fp8)",
            "stage_b_agent_traj_h100/Qwen_Qwen3-4B_fullft_32k_swe-smith_n64_ep2_rho0.2_s42",
            ["dense_full_ckpt", "cdwb_nested_cached_u_ckpt", "prefix_stopgrad_u_ckpt"],
        ),
        (
            "32K LoRA 5-arm (Qwen3-8B, resident_fp8)",
            "stage_b_agent_traj_h100/Qwen_Qwen3-8B_lora_r32_32k_swe-smith_n96_ep2_rho0.2_s42",
            [
                "dense_full_ckpt",
                "dense_compiled_fused",
                "cdwb_nested_cached_u_ckpt",
                "tokendrop_global_u_ckpt",
                "prefix_stopgrad_u_ckpt",
            ],
        ),
    ]
    for title, rel_dir, arms in regimes:
        pre = _load_json(f"{rel_dir}/pre_eval.json")
        ref_sig = pre["initial_signature"]
        print(f"\n### {title}")
        print("| Arm | Asst NLL | Edit NLL | Asst Acc | tool_exact | loc@1 | Wall (s) | Alloc / Res (GiB) |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for a in arms:
            arm_doc = _load_json(f"{rel_dir}/agent_traj_arm_{a}.json")
            ev_doc = _load_json(f"{rel_dir}/agent_traj_eval_{a}.json")
            assert arm_doc["complete"] is True, f"{rel_dir}/{a} incomplete"
            assert arm_doc["environment"]["cuda_device_name"] == "NVIDIA H100 80GB HBM3"
            assert arm_doc["initial_signature"] == ref_sig, f"{rel_dir}/{a} initial_signature mismatch"
            if a not in ("dense_full_ckpt", "dense_compiled_fused"):
                assert arm_doc["max_inactive_hidden_grad"] == 0.0, f"{rel_dir}/{a} non-zero leakage"
            ts = arm_doc["train_stats"]
            ne = ev_doc["nll_eval"]
            ge = ev_doc["generation_eval"]
            print(
                f"| `{a}` | {ne['mean_assistant_nll']:.4f} | {ne['mean_edit_turn_nll']:.4f} | "
                f"{100.0*ne['mean_assistant_tok_acc']:.2f}% | {ge['tool_name_exact_match_rate']:.3f} | "
                f"{ge['file_loc_recall_at_1']:.3f} | {ts['total_train_wall_sec']:.1f} | "
                f"{ts['peak_cuda_alloc_mb']/1024.0:.2f} / {ts['peak_cuda_reserved_mb']/1024.0:.2f} |"
            )


def main() -> int:
    verify_swebench_sft()
    verify_systems_and_fusion()
    verify_fidelity()
    verify_stage_a_64k_and_cpu_offload()
    verify_stage_b_swe_smith()
    print("\n[verify_readme_tables] ALL VERIFIED ARTIFACTS PASSED INTEGRITY CHECKS.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
