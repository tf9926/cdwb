#!/usr/bin/env python3
"""Generate publication-grade 2-panel Stage A Full-FT scaling figure from verified H100 JSON."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
SWEEP_PATH = (
    REPO_ROOT
    / "results"
    / "modal_verified"
    / "stage_a_32k_64k_h100"
    / "Qwen_Qwen3-8B_fullft_multiturn"
    / "scaling_sweep.json"
)
OFFLOAD_PATH = (
    REPO_ROOT
    / "results"
    / "modal_verified"
    / "stage_a_32k_64k_h100"
    / "dense_cpu_offload_fullft_h100.json"
)
OUT_PATH = REPO_ROOT / "paper" / "figures" / "scaling_32k_64k_fullft_h100.png"


def mb_dec_to_gib(mb_dec: float) -> float:
    """Convert decimal MB (bytes / 1e6) logged by benchmark_kernels.py to binary GiB."""
    return float(mb_dec) * 1e6 / float(1024**3)


def main() -> None:
    data = json.loads(SWEEP_PATH.read_text())
    offload_data = json.loads(OFFLOAD_PATH.read_text())
    seq_lens = [16384, 32768, 65536]
    x = np.arange(len(seq_lens))
    x_labels = ["16K\n(16,384)", "32K\n(32,768)", "64K\n(65,536)"]

    # Baselines
    b_full_comp = [data["baselines"][str(T)]["dense_full_ckpt_compiled"] for T in seq_lens]
    b_full_eager = [data["baselines"][str(T)]["dense_full_ckpt"] for T in seq_lens]
    b_p50_comp = [data["baselines"][str(T)]["dense_partial_ckpt_50_compiled"] for T in seq_lens]
    b_off75 = [offload_data["baselines"][str(T)]["dense_partial_ckpt_75_cpu_offload_compiled"] for T in seq_lens]
    b_off0 = [offload_data["baselines"][str(T)]["dense_nockpt_cpu_offload_compiled"] for T in seq_lens]

    sp_off75 = [b_full_comp[i]["step_median_ms"] / b_off75[i]["step_median_ms"] for i in range(len(seq_lens))]
    sp_off0 = [b_full_comp[i]["step_median_ms"] / b_off0[i]["step_median_ms"] for i in range(len(seq_lens))]
    v_off75 = [mb_dec_to_gib(b["peak_cuda_mb"]) for b in b_off75]
    v_off0 = [mb_dec_to_gib(b["peak_cuda_mb"]) for b in b_off0]

    # Index cells by (T, rho)
    cells = {(c["seq_len"], c["rho"]): c["results"] for c in data["cells"]}

    def get_speedups(mode: str, rho: float) -> list[float]:
        return [
            b_full_comp[i]["step_median_ms"] / cells[(T, rho)][mode]["step_median_ms"]
            for i, T in enumerate(seq_lens)
        ]

    def get_vram_gib(mode: str, rho: float) -> list[float]:
        return [mb_dec_to_gib(cells[(T, rho)][mode]["peak_cuda_mb"]) for T in seq_lens]

    def get_host_gib(mode: str, rho: float) -> list[float]:
        return [mb_dec_to_gib(cells[(T, rho)][mode]["saved_cpu_offload_mb"]) for T in seq_lens]

    sp_online_02 = get_speedups("cdwb_online_nested_u_ckpt_stream", 0.2)
    sp_recomp_02 = get_speedups("cdwb_online_nested_u_ckpt_stream_recomp_o", 0.2)
    sp_nested_02 = get_speedups("cdwb_nested_u_ckpt_stream", 0.2)
    sp_flat_02 = get_speedups("cdwb_u_ckpt_stream", 0.2)
    sp_online_01 = get_speedups("cdwb_online_nested_u_ckpt_stream", 0.1)

    # Best dense speedup at 16K relative to dense_full_ckpt_compiled
    p50_16k_vs_full = b_full_comp[0]["step_median_ms"] / b_p50_comp[0]["step_median_ms"]
    sp_online_02_16k_vs_best = (
        b_p50_comp[0]["step_median_ms"]
        / cells[(16384, 0.2)]["cdwb_online_nested_u_ckpt_stream"]["step_median_ms"]
    )

    v_full_eager = [mb_dec_to_gib(b["peak_cuda_mb"]) for b in b_full_eager]
    v_full_comp = [mb_dec_to_gib(b["peak_cuda_mb"]) for b in b_full_comp]
    v_p50_16k = mb_dec_to_gib(b_p50_comp[0]["peak_cuda_mb"])
    v_online_02 = get_vram_gib("cdwb_online_nested_u_ckpt_stream", 0.2)
    v_recomp_02 = get_vram_gib("cdwb_online_nested_u_ckpt_stream_recomp_o", 0.2)
    v_flat_02 = get_vram_gib("cdwb_u_ckpt_stream", 0.2)
    host_online_02 = get_host_gib("cdwb_online_nested_u_ckpt_stream", 0.2)
    host_recomp_02 = get_host_gib("cdwb_online_nested_u_ckpt_stream_recomp_o", 0.2)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.4,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    c_online = "#009e73"
    c_recomp = "#56b4e9"
    c_nested = "#0072b2"
    c_flat = "#e69f00"
    c_rho01 = "#cc79a7"
    c_dense = "#2b5c8f"
    c_eager = "#444444"
    c_oom = "#c0392b"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=300)

    # ------------------------------------------------------------------
    # Panel (a): Step speedup vs. dense_full_ckpt_compiled (fwd+bwd)
    # ------------------------------------------------------------------
    ax1.axhline(1.0, color="#666666", linestyle=":", linewidth=1.1, zorder=1)
    ax1.plot(
        x, sp_online_02, color=c_online, marker="o", linewidth=2.3, markersize=6.8,
        label=r"Online nested stream ($\rho=0.20$, 1-pass)", zorder=5,
    )
    ax1.plot(
        x, sp_recomp_02, color=c_recomp, marker="s", linewidth=1.8, markersize=5.8,
        linestyle="-.", label=r"Online nested + recomp_o ($\rho=0.20$, -40% host)", zorder=4,
    )
    ax1.plot(
        x, sp_nested_02, color=c_nested, marker="^", linewidth=1.7, markersize=6.0,
        linestyle="--", label=r"Supplied-mask nested ($\rho=0.20$)", zorder=4,
    )
    ax1.plot(
        x, sp_flat_02, color=c_flat, marker="d", linewidth=1.5, markersize=5.4,
        linestyle=":", label=r"Supplied-mask flat-U ($\rho=0.20$)", zorder=4,
    )
    ax1.plot(
        x, sp_online_01, color=c_rho01, marker="v", linewidth=1.7, markersize=5.8,
        linestyle="--", label=r"Online nested ($\rho=0.10$, no quality eval)", zorder=3,
    )
    ax1.scatter(
        [0], [p50_16k_vs_full], color=c_oom, marker="P", s=58, zorder=6,
        label="dense_partial_ckpt_50_compiled (16K only)",
    )
    ax1.plot(
        x, sp_off75, color="#8c564b", marker="x", linewidth=1.6, markersize=6.0,
        linestyle="--", label="Dense + CPU offload 75% ckpt (93 GiB host)", zorder=3,
    )
    ax1.plot(
        x, sp_off0, color="#7f7f7f", marker="+", linewidth=1.5, markersize=6.5,
        linestyle=":", label="Dense + CPU offload 0% ckpt (306 GiB host)", zorder=3,
    )

    # Clean value labels on key curves
    for i, val in enumerate(sp_online_02):
        if i == 2:
            ax1.text(
                x[i] + 0.06, val, f"{val:.2f}×", ha="left", va="center",
                fontsize=8.2, fontweight="bold", color="#006b4e",
            )
        else:
            ax1.text(
                x[i], val - 0.16, f"{val:.2f}×", ha="center", va="top",
                fontsize=8.2, fontweight="bold", color="#006b4e",
            )
    for i, val in enumerate(sp_online_01):
        ax1.text(
            x[i], val + 0.08, f"{val:.2f}×", ha="center", va="bottom",
            fontsize=7.8, color="#8e3b68",
        )
    ax1.annotate(
        f"vs. best 16K dense\n(partial-50): {sp_online_02_16k_vs_best:.2f}×",
        xy=(0, p50_16k_vs_full),
        xytext=(0.24, 1.18),
        fontsize=7.4,
        color="#7b241c",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fdf2f2", ec="#d98880", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9),
        zorder=7,
    )

    ax1.text(
        x[2] + 0.06, sp_off75[2], f"{sp_off75[2]:.2f}×", ha="left", va="center",
        fontsize=7.6, color="#6d3f35",
    )
    ax1.text(
        x[2] + 0.06, sp_off0[2], f"{sp_off0[2]:.2f}×", ha="left", va="center",
        fontsize=7.6, color="#555555",
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlabel("Sequence Length T (tokens)")
    ax1.set_ylabel("Fwd+Bwd Speedup vs. dense_full_ckpt_compiled (×)")
    ax1.set_ylim(0.18, 4.30)
    ax1.set_xlim(-0.22, 2.40)
    ax1.grid(axis="y", linestyle="-", alpha=0.22, zorder=0)
    ax1.set_title("(a) Forward+Backward Speedup (No Optimizer State)", fontweight="bold", pad=10)
    ax1.legend(loc="upper left", ncol=1, frameon=True, framealpha=0.95, edgecolor="#dddddd", fontsize=6.7)

    # ------------------------------------------------------------------
    # Panel (b): Peak Allocated GPU VRAM in exact binary GiB (rho=0.20)
    # ------------------------------------------------------------------
    ax2.axhline(79.19, color=c_oom, linestyle=":", linewidth=1.2, zorder=2)
    ax2.text(
        0.02, 80.2, "H100 80 GB Physical Capacity (79.19 GiB)",
        fontsize=7.6, color=c_oom, fontweight="bold", va="bottom", ha="left",
    )
    ax2.axhspan(0.0, 30.5, color="#f0f0f0", alpha=0.65, zorder=0)
    ax2.text(
        1.0, 28.4, "Static BF16 weights + grads (~30.5 GiB; no optimizer state)",
        fontsize=7.5, color="#555555", ha="center", va="top", style="italic",
    )

    ax2.plot(
        x, v_full_eager, color=c_eager, marker="s", linewidth=1.7, markersize=5.6,
        linestyle="--", label="dense_full_ckpt (eager)", zorder=3,
    )
    ax2.plot(
        x, v_full_comp, color=c_dense, marker="s", linewidth=2.1, markersize=6.0,
        label="dense_full_ckpt_compiled", zorder=4,
    )
    ax2.plot(
        x, v_off75, color="#8c564b", marker="x", linewidth=1.5, markersize=5.8,
        linestyle="--", label="Dense + CPU offload 75% (93 GiB host)", zorder=3,
    )
    ax2.plot(
        x, v_off0, color="#7f7f7f", marker="+", linewidth=1.4, markersize=6.2,
        linestyle=":", label="Dense + CPU offload 0% (306 GiB host)", zorder=3,
    )
    ax2.scatter(
        [0], [v_p50_16k], color="#8e44ad", marker="P", s=65, zorder=5,
        label="partial_50_compiled (16K only)",
    )
    ax2.scatter(
        [0, 1, 2], [78.32, 77.99, 78.04], color=c_oom, marker="X", s=72, zorder=6,
        label="OOM (nockpt; partial_50 >=32K)",
    )
    ax2.plot(
        x, v_online_02, color=c_online, marker="o", linewidth=2.3, markersize=6.6,
        label=r"Online nested ($\rho=0.20$)", zorder=5,
    )
    ax2.plot(
        x, v_recomp_02, color=c_recomp, marker="^", linewidth=1.6, markersize=5.6,
        linestyle="-.", label=r"Online + recomp_o ($\rho=0.20$)", zorder=4,
    )
    ax2.plot(
        x, v_flat_02, color=c_flat, marker="d", linewidth=1.6, markersize=5.4,
        linestyle=":", label=r"Supplied flat-U ($\rho=0.20$)", zorder=4,
    )

    # Clean numeric annotations
    ax2.text(0.0, v_p50_16k - 2.3, f"{v_p50_16k:.1f} GiB", fontsize=7.6, color="#6c3483", ha="center", va="top")
    ax2.text(
        0.92, v_full_comp[1] - 0.6, f"{v_full_comp[1]:.1f}", ha="right", va="top",
        fontsize=7.8, fontweight="bold", color=c_dense,
    )
    ax2.text(
        2.0, v_full_comp[2] - 1.6, f"{v_full_comp[2]:.1f}", ha="center", va="top",
        fontsize=7.8, fontweight="bold", color=c_dense,
    )
    ax2.text(
        2.0, v_online_02[2] + 1.5, f"{v_online_02[2]:.1f} GiB", ha="center", va="bottom",
        fontsize=8.0, fontweight="bold", color="#006b4e",
    )
    ax2.text(
        2.0, v_flat_02[2] - 1.6, f"{v_flat_02[2]:.1f} GiB", ha="center", va="top",
        fontsize=7.6, color="#9a6700",
    )
    for i, lbl in [(0, "OOM"), (1, "OOM"), (2, "OOM")]:
        ax2.text(x[i], 75.0, lbl, ha="center", va="top", fontsize=7.5, fontweight="bold", color=c_oom)

    ax2.annotate(
        f"Pinned host offload (32K / 64K):\n• Online: {host_online_02[1]:.1f} / {host_online_02[2]:.1f} GiB\n• recomp_o: {host_recomp_02[1]:.1f} / {host_recomp_02[2]:.1f} GiB",
        xy=(2.0, v_online_02[2]),
        xytext=(1.22, 58.0),
        fontsize=7.0,
        color="#005a42",
        bbox=dict(boxstyle="round,pad=0.25", fc="#eaf7f2", ec="#009e73", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#009e73", lw=0.95, connectionstyle="arc3,rad=0.14"),
        zorder=7,
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.set_xlabel("Sequence Length T (tokens)")
    ax2.set_ylabel("Peak Allocated GPU VRAM (binary GiB)")
    ax2.set_ylim(24.0, 88.5)
    ax2.set_xlim(-0.26, 2.34)
    ax2.grid(axis="y", linestyle="-", alpha=0.22, zorder=0)
    ax2.set_title(r"(b) Peak Allocated GPU VRAM ($\rho=0.20$, Binary GiB)", fontweight="bold", pad=10)
    ax2.legend(loc="center left", bbox_to_anchor=(0.15, 0.56), frameon=True, framealpha=0.95, edgecolor="#dddddd", fontsize=6.4)

    fig.suptitle(
        "Synthetic Full-FT Forward+Backward Scaling on NVIDIA H100 80 GB (Qwen/Qwen3-8B, BF16, |S|/T = 8%)",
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
