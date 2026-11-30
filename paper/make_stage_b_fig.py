#!/usr/bin/env python3
"""Generate publication-grade 2-panel Stage B SWE-smith figure from verified H100 JSONs."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
STAGE_B_ROOT = REPO_ROOT / "results" / "modal_verified" / "stage_b_agent_traj_h100"
OUT_PATH = REPO_ROOT / "paper" / "figures" / "stage_b_swe_smith.png"


def load_run(dirname: str) -> dict:
    run_dir = STAGE_B_ROOT / dirname
    arms = {}
    for arm in ("dense_full_ckpt", "cdwb_nested_cached_u_ckpt", "prefix_stopgrad_u_ckpt"):
        arm_json = json.loads((run_dir / f"agent_traj_arm_{arm}.json").read_text())
        eval_json = json.loads((run_dir / f"agent_traj_eval_{arm}.json").read_text())
        ts = arm_json["train_stats"]
        post = arm_json["post_eval"]
        ge = eval_json["generation_eval"]
        arms[arm] = {
            "wall_s": float(ts["total_train_wall_sec"]),
            "peak_gib": float(ts["peak_cuda_alloc_mb"]) / 1024.0,
            "res_gib": float(ts["peak_cuda_reserved_mb"]) / 1024.0,
            "asst_nll": float(post["mean_assistant_nll"]),
            "edit_nll": float(post["mean_edit_turn_nll"]),
            "asst_acc": float(post["mean_assistant_tok_acc"]) * 100.0,
            "rho": float(arm_json["mean_active_ratio"]),
            "asst_frac": float(ts["mean_assistant_frac"]),
            "mean_T": float(ts["mean_seq_len"]),
            "tool_exact": float(ge["tool_name_exact_match_rate"]) * 100.0,
            "loc1": float(ge["file_loc_recall_at_1"]) * 100.0,
            "ast_valid": float(ge["python_ast_valid_rate"]) * 100.0,
            "n_opt_steps": int(ts["n_opt_steps"]),
        }
    return arms


def recovery_pct(dense_val: float, cdwb_val: float, prefix_val: float, lower_is_better: bool = True) -> float:
    if lower_is_better:
        denom = prefix_val - dense_val
        num = prefix_val - cdwb_val
    else:
        denom = dense_val - prefix_val
        num = cdwb_val - prefix_val
    return 100.0 * (num / denom) if abs(denom) > 1e-12 else 0.0


def main() -> None:
    run_64k = load_run("Qwen_Qwen3-8B_lora_r32_64k_swe-smith_n16_ep1_rho0.2_s42")
    run_32k = load_run("Qwen_Qwen3-4B_fullft_32k_swe-smith_n64_ep2_rho0.2_s42")

    sp_64k = {
        k: run_64k["dense_full_ckpt"]["wall_s"] / run_64k[k]["wall_s"]
        for k in ("dense_full_ckpt", "cdwb_nested_cached_u_ckpt", "prefix_stopgrad_u_ckpt")
    }
    sp_32k = {
        k: run_32k["dense_full_ckpt"]["wall_s"] / run_32k[k]["wall_s"]
        for k in ("dense_full_ckpt", "cdwb_nested_cached_u_ckpt", "prefix_stopgrad_u_ckpt")
    }

    rec_64k_asst = recovery_pct(
        run_64k["dense_full_ckpt"]["asst_nll"],
        run_64k["cdwb_nested_cached_u_ckpt"]["asst_nll"],
        run_64k["prefix_stopgrad_u_ckpt"]["asst_nll"],
        lower_is_better=True,
    )
    rec_64k_edit = recovery_pct(
        run_64k["dense_full_ckpt"]["edit_nll"],
        run_64k["cdwb_nested_cached_u_ckpt"]["edit_nll"],
        run_64k["prefix_stopgrad_u_ckpt"]["edit_nll"],
        lower_is_better=True,
    )
    rec_32k_asst = recovery_pct(
        run_32k["dense_full_ckpt"]["asst_nll"],
        run_32k["cdwb_nested_cached_u_ckpt"]["asst_nll"],
        run_32k["prefix_stopgrad_u_ckpt"]["asst_nll"],
        lower_is_better=True,
    )
    rec_32k_edit = recovery_pct(
        run_32k["dense_full_ckpt"]["edit_nll"],
        run_32k["cdwb_nested_cached_u_ckpt"]["edit_nll"],
        run_32k["prefix_stopgrad_u_ckpt"]["edit_nll"],
        lower_is_better=True,
    )
    rec_32k_loc1 = recovery_pct(
        run_32k["dense_full_ckpt"]["loc1"],
        run_32k["cdwb_nested_cached_u_ckpt"]["loc1"],
        run_32k["prefix_stopgrad_u_ckpt"]["loc1"],
        lower_is_better=False,
    )

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.1,
        "axes.titlesize": 10.3,
        "axes.labelsize": 9.1,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
    })

    c_dense = "#2b5c8f"
    c_cdwb = "#009e73"
    c_cdwb_ft = "#56b4e9"
    c_pref = "#cc79a7"
    c_alloc = "#222222"
    c_res = "#b03a2e"

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.4, 5.0), dpi=300, gridspec_kw={"width_ratios": [1.04, 1.32]}
    )

    # ------------------------------------------------------------------
    # Panel (a): Wall-clock speedup & Peak Allocated / Reserved VRAM
    # ------------------------------------------------------------------
    groups = [
        f"64K LoRA (4-step probe)\nQwen3-8B, mean T={run_64k['dense_full_ckpt']['mean_T']/1000:.1f}K\n|S|/T=11.5%, stream_cpu",
        f"32K Full-FT (32 opt steps)\nQwen3-4B, mean T={run_32k['dense_full_ckpt']['mean_T']/1000:.1f}K\n|S|/T=15.1%, resident_fp8*",
    ]
    x = np.arange(len(groups))
    w = 0.25

    arms_order = ["dense_full_ckpt", "cdwb_nested_cached_u_ckpt", "prefix_stopgrad_u_ckpt"]
    arm_labels = ["Dense Full-Ckpt (eager)", "CDWB Nested U-Ckpt (ours)", "Prefix StopGrad (U = S)"]
    arm_colors = [c_dense, c_cdwb, c_pref]

    speedup_vals = [[sp_64k[a], sp_32k[a]] for a in arms_order]
    alloc_vals = [[run_64k[a]["peak_gib"], run_32k[a]["peak_gib"]] for a in arms_order]
    res_vals = [[run_64k[a]["res_gib"], run_32k[a]["res_gib"]] for a in arms_order]

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)

    bar_x_positions = []
    for idx, (label, color) in enumerate(zip(arm_labels, arm_colors)):
        pos = x + (idx - 1) * w
        bar_x_positions.append(pos)
        ax1.bar(
            pos,
            speedup_vals[idx],
            width=w * 0.88,
            color=color,
            edgecolor="white",
            linewidth=0.7,
            label=label,
            zorder=3,
        )
        for g_idx, (bx, val) in enumerate(zip(pos, speedup_vals[idx])):
            if g_idx == 1 and idx == 2:
                # Put 2.62x cleanly above the pink bar so 63.7R doesn't collide
                ax1.text(
                    bx,
                    val + 0.07,
                    f"{val:.2f}×",
                    ha="center",
                    va="bottom",
                    fontsize=8.1,
                    fontweight="bold",
                    color="#8e3b68",
                    zorder=4,
                )
            elif val >= 1.5:
                ax1.text(
                    bx,
                    val - 0.14,
                    f"{val:.2f}×",
                    ha="center",
                    va="top",
                    fontsize=8.1,
                    fontweight="bold",
                    color="white",
                    zorder=4,
                )
            else:
                ax1.text(
                    bx,
                    val + 0.06,
                    f"{val:.2f}×",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    color="#111111",
                    zorder=4,
                )

    for g_idx in range(len(groups)):
        xs_g = [bar_x_positions[a_idx][g_idx] for a_idx in range(3)]
        ys_alloc = [alloc_vals[a_idx][g_idx] for a_idx in range(3)]
        ys_res = [res_vals[a_idx][g_idx] for a_idx in range(3)]
        ax1_r.plot(
            xs_g,
            ys_alloc,
            color=c_alloc,
            linestyle="--",
            linewidth=1.2,
            marker="D",
            markersize=5.2,
            markerfacecolor="#ffffff",
            markeredgewidth=1.4,
            zorder=5,
            label="Peak Allocated VRAM (GiB)" if g_idx == 0 else None,
        )
        ax1_r.plot(
            xs_g,
            ys_res,
            color=c_res,
            linestyle=":",
            linewidth=1.2,
            marker="s",
            markersize=4.8,
            markerfacecolor="#ffffff",
            markeredgewidth=1.3,
            zorder=5,
            label="Peak Reserved VRAM (GiB)" if g_idx == 0 else None,
        )

        # Clean badges for allocated VRAM
        offsets_alloc = [
            [-5.8, -5.8, -5.8],  # 64K: below diamond
            [-6.0, -6.0, -6.2],  # 32K: below diamond
        ]
        for a_idx, (vx, vy) in enumerate(zip(xs_g, ys_alloc)):
            dy = offsets_alloc[g_idx][a_idx]
            ax1_r.text(
                vx,
                vy + dy,
                f"{vy:.1f}G",
                ha="center",
                va="top",
                fontsize=7.3,
                fontweight="bold" if a_idx == 1 else "normal",
                color="#111111",
                bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="#bbbbbb", alpha=0.92, lw=0.6),
                zorder=6,
            )

        # Reserved VRAM labels above square markers
        offsets_res = [
            [+4.5, +4.5, +4.5],
            [+4.5, +4.5, +4.5],
        ]
        for a_idx, (vx, vy) in enumerate(zip(xs_g, ys_res)):
            dy = offsets_res[g_idx][a_idx]
            ax1_r.text(
                vx,
                vy + dy,
                f"{vy:.1f}R",
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold" if (g_idx == 0 and a_idx == 1) else "normal",
                color=c_res,
                zorder=6,
            )

    ax1.axhline(1.0, color="#777777", linestyle=":", linewidth=0.9, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylabel("End-to-End Loop Speedup vs. Eager Dense (×)")
    ax1.set_ylim(0.0, 4.15)
    ax1_r.set_ylabel("Peak GPU VRAM: Allocated (G) / Reserved (R) (GiB)", color="#222222")
    ax1_r.set_ylim(0.0, 118.0)
    ax1.grid(axis="y", linestyle="-", alpha=0.22, zorder=0)
    ax1.set_title("(a) Wall-Clock Speedup & Allocated / Reserved VRAM", fontweight="bold", pad=10)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(
        h1 + h2,
        l1 + l2,
        loc="upper left",
        ncol=1,
        frameon=True,
        framealpha=0.95,
        edgecolor="#dddddd",
        fontsize=7.3,
    )

    # ------------------------------------------------------------------
    # Panel (b): Context-Path Recovery (%) & 64K Downstream Generation (%)
    # ------------------------------------------------------------------
    rec_x = np.array([0.0, 0.92, 1.98, 2.86, 3.74])
    rec_vals = [rec_64k_asst, rec_64k_edit, rec_32k_asst, rec_32k_edit, rec_32k_loc1]
    rec_labels = [
        "64K Probe\nAsst NLL",
        "64K Probe\nEdit NLL",
        "32K FT\nAsst NLL",
        "32K FT\nEdit NLL",
        "32K FT\nloc@1",
    ]
    rec_colors = [c_cdwb, c_cdwb, c_cdwb_ft, c_cdwb_ft, c_cdwb_ft]

    ax2.bar(
        rec_x,
        rec_vals,
        width=0.60,
        color=rec_colors,
        edgecolor="white",
        linewidth=0.7,
        zorder=3,
    )
    for bx, val in zip(rec_x, rec_vals):
        ax2.text(
            bx,
            val + 2.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color="#111111",
        )

    div_x = 4.42
    ax2.axvline(div_x, color="#999999", linestyle="--", linewidth=1.0, zorder=2)

    gen_centers = np.array([5.50, 7.12, 8.74])
    gen_labels = ["64K Probe\ntool_exact\n(9/32 vs 8/32)", "64K Probe\nloc@1", "64K Probe\nast_valid\n(6/17 each)"]
    gw = 0.41

    gen_dense = [
        run_64k["dense_full_ckpt"]["tool_exact"],
        run_64k["dense_full_ckpt"]["loc1"],
        run_64k["dense_full_ckpt"]["ast_valid"],
    ]
    gen_cdwb = [
        run_64k["cdwb_nested_cached_u_ckpt"]["tool_exact"],
        run_64k["cdwb_nested_cached_u_ckpt"]["loc1"],
        run_64k["cdwb_nested_cached_u_ckpt"]["ast_valid"],
    ]
    gen_pref = [
        run_64k["prefix_stopgrad_u_ckpt"]["tool_exact"],
        run_64k["prefix_stopgrad_u_ckpt"]["loc1"],
        run_64k["prefix_stopgrad_u_ckpt"]["ast_valid"],
    ]

    for offset, vals, col in [
        (-gw, gen_dense, c_dense),
        (0.0, gen_cdwb, c_cdwb),
        (+gw, gen_pref, c_pref),
    ]:
        pos = gen_centers + offset
        ax2.bar(pos, vals, width=gw * 0.88, color=col, edgecolor="white", linewidth=0.7, zorder=3)
        for bx, val in zip(pos, vals):
            ax2.text(
                bx,
                val + 1.8,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if col == c_cdwb else "normal",
                color="#111111",
            )

    ax2.plot([-0.55, div_x - 0.14], [100.0, 100.0], color=c_dense, linestyle=":", linewidth=1.15, zorder=2)
    ax2.text(
        2.86,
        102.2,
        "Dense Reference = 100%",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color=c_dense,
        fontweight="bold",
    )

    ax2.text(
        1.87,
        128.0,
        "CDWB Context-Path Recovery (Seed 42)\n(0% = Prefix StopGrad, 100% = Dense)",
        ha="center",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        color="#222222",
    )
    ax2.text(
        7.12,
        128.0,
        "64K 4-Step Probe Downstream Eval\n(Greedy Rate, %; Exact Action 2/32 Both)",
        ha="center",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        color="#222222",
    )

    handles_b = [
        Patch(facecolor=c_dense, label="Dense Full-Ckpt"),
        Patch(facecolor=c_cdwb, label="CDWB (64K 4-step probe)"),
        Patch(facecolor=c_cdwb_ft, label="CDWB (32K Full-FT, +5.6 pp slots)"),
        Patch(facecolor=c_pref, label="Prefix StopGrad (U = S)"),
    ]
    ax2.legend(
        handles=handles_b,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.84),
        frameon=True,
        framealpha=0.95,
        edgecolor="#dddddd",
        fontsize=7.6,
    )

    all_ticks = np.concatenate([rec_x, gen_centers])
    all_labels = rec_labels + gen_labels
    ax2.set_xticks(all_ticks)
    ax2.set_xticklabels(all_labels, fontsize=7.8)
    ax2.set_xlim(-0.60, 9.55)
    ax2.set_ylim(0.0, 133.0)
    ax2.set_ylabel("Recovery / Downstream Rate (%)")
    ax2.grid(axis="y", linestyle="-", alpha=0.22, zorder=0)
    ax2.set_title("(b) Context-Path Recovery & 64K Probe Downstream Eval", fontweight="bold", pad=10)

    fig.suptitle(
        "Real 32K–64K Multi-Turn SWE-smith Agent Trajectory SFT on NVIDIA H100 80 GB (Seed 42)",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
