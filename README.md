# CDWB: Causal Decision-Window Backprop

PyTorch and Triton implementation of selective token-graph backpropagation for long-context LLM post-training. CDWB keeps the forward pass dense, then restricts backward activation storage and gradient flow to ~20% of tokens per layer using attention-mass nested causal cones and sparse-KV Triton kernels.

On a single H100 (80 GB), across 3 paired seeds (`42, 43, 44`), Qwen3-8B LoRA fine-tuning on 240 real SWE-bench gold patches runs its training loop 1.47x faster than dense training with full activation checkpointing (8.44 vs. 12.41 min; 1.52x with `expandable_segments:True`), and 1.27x faster with 2.83x less peak VRAM than optimal 50%-checkpointed dense (10.73 min, 59.94 GiB vs. 21.21 GiB), while recovering 80.3% of the dense context-path Patch NLL gain over prefix stop-gradient (0.6698 vs. 0.6688 dense, 0.6735 stop-grad).

> Summary and per-arm JSON artifacts from the H100/H200/A100 runs are tracked under [`results/modal_verified/`](results/modal_verified/) (per-rollout payloads are omitted from the 80-rollout MATH summary to keep repository size compact). From a clean clone, run `python scripts/verify_readme_tables.py` (CPU-only, ~3s) to recompute the reported metrics and check provenance signatures and eval-ID ordering.

---

## Method

In long-context coding and reasoning trajectories (8K–32K tokens), supervised positions $S$ (e.g., patch tokens or high-entropy decision tokens) often make up ~5% of the sequence, yet standard loss-masked training caches activations and backpropagates through all $T$ tokens.

CDWB keeps the forward pass dense while detaching keys and values outside a per-layer top-down nested causal cone:
$$S \subseteq U_{L-1} \subseteq U_{L-2} \subseteq \dots \subseteq U_0 \subseteq \{0, \dots, T-1\}, \qquad \frac{1}{L}\sum_{\ell=0}^{L-1}\frac{|U_\ell|}{T} \approx \rho$$
In a Pre-LN Transformer with loss supported on $S$ and K/V detached outside $U_\ell$, top-down nesting ($U_{\ell+1} \subseteq U_\ell$) is sufficient to guarantee exact inactive-token gradient isolation ($\partial \mathcal{L} / \partial h_\ell[U_\ell^c] = 0$) at every layer $\ell \in [0, L-1]$. Per-layer budgets are allocated with a greedy upper-concave-hull prefix heuristic (`cdwb.selection.build_nested_causal_cone`) that stays tight around $S$ in upper layers and widens in lower layers where attention paths fan out.

During backward, selective activation checkpointing (`u_checkpointing`) saves only `[B, |U_0|, d]` layer inputs and rematerializes active-token QKV/MLP slices, paired with fused Triton sparse-KV attention backward (`resident_fp8` or async `stream_cpu` host-offloaded KV).

---

## Results

### 1. Real SWE-bench Gold-Patch SFT (`Qwen/Qwen3-8B`, H100 80GB)

4-arm parallel H100 LoRA SFT (`r=32, alpha=64`, BF16 base, FP32 adapters, 2 epochs, `lr=1e-4`, `grad_accum=4`, single training seed `42`) trained with teacher-forced cross-entropy on 240 `princeton-nlp/SWE-bench_bm25_13K` gold patches (mean length 9,740 tokens, capped at 12,288; 4.91% supervised patch tokens) and evaluated on 100 repo-disjoint held-out `princeton-nlp/SWE-bench_Lite_bm25_13K` PRs across 12 repos (lengths 2,075–12,255; 28/100 under 8,192). All arms share verified identical SHA-256 initial adapter weights and `pre_eval.json` (source: [`results/modal_verified/swebench_rft_h100_qwen3_8b/`](results/modal_verified/swebench_rft_h100_qwen3_8b/)).

![SWE-bench Gold-Patch SFT Results](assets/swebench_rft_results.png)

| Arm (`rho = 0.20` on sparse arms) | Patch NLL ↓ | Patch PPL ↓ | Edit-Line NLL ↓ | Patch Acc ↑ | Edit-Line Acc ↑ | Loop Wall (min) | Speedup (Total / Fwd+Bwd+Opt) | Peak VRAM (GiB) | Max Inactive Grad |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pre_eval` (untrained `Qwen3-8B`) | 0.9322 | 2.54 | 0.8601 | 80.36% | 82.11% | — | — | — | — |
| `dense_full_ckpt` (100% tokens) | **0.6681** | 1.95 | **0.6698** | **83.00%** | 82.94% | 12.37 | 1.00x / 1.00x | 23.09 | — |
| `cdwb_nested_u_ckpt` (ours) | 0.6691 | 1.95 | 0.6725 | 82.86% | **83.00%** | 10.25 | 1.21x / 1.95x | **21.26** | 0.0 |
| Global Residual-Norm Proxy (`tokendrop_global_u_ckpt`)* | 0.6722 | 1.96 | 0.6768 | 82.82% | 82.79% | 9.49 | 1.30x / 2.08x | 21.26 | 0.0 |
| `random_u_u_ckpt` (random anchors) | 0.6731 | 1.96 | 0.6774 | 82.76% | 82.70% | 6.04 | 2.05x / 2.06x | 21.25 | 0.0 |

*\*`tokendrop_global_u_ckpt` is a local global residual-update-norm top-k proxy inspired by TokenDrop, running on CDWB's U-checkpointing runtime rather than the official TokenDrop implementation. Loop wall time covers selection, forward/backward, and optimizer steps (excluding data prep, model loading, and eval).*

Paired 95% conservative CIs (envelope of percentile bootstrap and Student-*t* over `n = 100` PRs; lower is better for NLL, higher for token accuracy):
- `cdwb_nested_u_ckpt − dense_full_ckpt`: Patch NLL `+0.0011 [-0.0002, +0.0024]` (99.6% of dense's `-0.2642` gain), Edit-Line NLL `+0.0026 [-0.0008, +0.0062]` (98.6%), Patch Acc `-0.136 pp [-0.245, -0.026]`, Edit-Line Acc `+0.05 pp [-0.18, +0.30]`.
- `cdwb_nested_u_ckpt − tokendrop_global_u_ckpt`: Patch NLL `-0.0030 [-0.0049, -0.0012]` (wins 58/100), Edit-Line NLL `-0.0043 [-0.0076, -0.0011]` (wins 62/100), Patch Acc `+0.039 pp [-0.095, +0.170]`, Edit-Line Acc `+0.21 pp [-0.22, +0.66]`.
- `cdwb_nested_u_ckpt − random_u_u_ckpt`: Patch NLL `-0.0040 [-0.0061, -0.0019]` (wins 63/100), Edit-Line NLL `-0.0050 [-0.0080, -0.0019]` (wins 67/100), Patch Acc `+0.106 pp [-0.050, +0.262]`, Edit-Line Acc `+0.30 pp [-0.22, +0.84]`.
- `tokendrop_global_u_ckpt − dense_full_ckpt`: Patch NLL `+0.0041 [+0.0021, +0.0062]`, Edit-Line NLL `+0.0069 [+0.0026, +0.0113]`, Patch Acc `-0.174 pp [-0.320, -0.029]`; vs. `random_u_u_ckpt`: Patch NLL `-0.0010 [-0.0021, +0.0002]`.
- Repo-cluster sensitivity (12 repos; SymPy has 28 PRs, Django 26): resampling whole repos (10,000 draws), `cdwb_nested_u_ckpt − tokendrop_global_u_ckpt` stays negative under PR weighting (`[-0.00594, -0.00125]`), while `cdwb_nested_u_ckpt − random_u_u_ckpt` under equal-repo weighting straddles zero (`[-0.00792, +0.00007]`).

#### Follow-Up Control Arms (5 Additional Arms, Same `pre_eval` & Seed)

Five additional arms were run on the exact same `pre_eval.json`, `initial_signature`, and 240/100 split to separate attention mass from nesting, measure uncheckpointed dense memory, test epoch-0 mask caching, and test equal-wall-clock `random_u`:

| Control Arm (`rho = 0.20` on sparse arms) | Hardware* | Patch NLL ↓ | Edit-Line NLL ↓ | Patch Acc ↑ | Edit-Line Acc ↑ | Loop Wall (min) | Selection (Backbone / Alloc) | Peak VRAM (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `cdwb_nested_cached_u_ckpt` (epoch-0 cached masks) | H100 80GB | **0.6692** | **0.6731** | **82.96%** | **83.07%** | **9.08** (1.36x vs dense ckpt) | 128.4s (118.9s / 9.4s) | 21.26 |
| `cdwb_1hop_u_ckpt` (shared 1-hop attention `U`) | H200 141GB* | 0.6703 | 0.6741 | 82.86% | 82.91% | 8.98 | 203.3s (201.8s / 1.4s) | 21.26 |
| `resnorm_nested_u_ckpt` (res-norm + nested cone) | H200 141GB* | 0.6737 | 0.6772 | 82.79% | 82.76% | 9.19 | 201.8s (195.3s / 6.4s) | 21.26 |
| `dense_nockpt` (100% dense, no activation ckpt) | H200 141GB* | 0.6687 | 0.6733 | 83.04% | 83.00% | 8.47 | 0.0s | 97.18 (>80 GiB) |
| `random_u_3ep_u_ckpt` (3 epochs, equal wall budget) | H100 80GB | 0.7067 | 0.7142 | 82.43% | 82.29% | 9.33 | 2.5s (0.0s / 2.4s) | 21.25 |

*\*Modal auto-scheduled three `gpu="H100"` containers onto H200 (141 GB); `scripts/run_modal.py` now pins `gpu="H100!"`. Wall-clock comparisons against `dense_full_ckpt` (741.9s) are strictly H100-to-H100 for `cdwb_nested_u_ckpt` (614.8s), `cdwb_nested_cached_u_ckpt` (544.5s), and `random_u_3ep_u_ckpt` (559.6s).*

Key takeaways (single training seed `42`, 95% conservative CIs over `n = 100` PRs):
1. **Attention mass vs. residual norm under the same nested allocator:** `cdwb_nested_u_ckpt − resnorm_nested_u_ckpt` is `-0.0046 [-0.0065, -0.0026]` Patch NLL (wins 70/100) and `-0.0047 [-0.0078, -0.0016]` Edit-Line NLL (wins 64/100); `cdwb_nested_cached_u_ckpt − resnorm_nested_u_ckpt` is `-0.0045 [-0.0064, -0.0026]` Patch NLL (wins 69/100). With a shared mask, `cdwb_1hop_u_ckpt − tokendrop_global_u_ckpt` is `-0.0019 [-0.0034, -0.0004]`. Top-down nesting improves attention mass (`cdwb_nested − cdwb_1hop = -0.0011 [-0.0023, -0.0000]`, 52/100) while degrading residual norm (0.6722 -> 0.6737). *(The four factorial cells split diagonally across H100 and H200.)*
2. **Epoch-0 mask caching:** `cdwb_nested_cached_u_ckpt` cuts loop wall time by 26.6% vs. `dense_full_ckpt` (1.36x; -11.4% vs. uncached CDWB) with minimal staleness (`+0.0001 [-0.0004, +0.0005]` Patch NLL vs. uncached). Against `dense_full_ckpt` on H100, cached CDWB is `+0.0012 [-0.0002, +0.0025]` Patch NLL, `+0.0033 [+0.0001, +0.0067]` Edit-Line NLL, `-0.040 pp [-0.149, +0.070]` Patch Acc (82.96% vs. 83.00%), and `+0.13 pp [-0.11, +0.38]` Edit-Line Acc (83.07% vs. 82.94%). Profiling shows 92.6% of selection time is the standalone backbone pass (118.9s) vs. 7.3% (9.4s, 39 ms/PR) for the CPU allocator.
3. **Uncheckpointed dense memory wall:** `dense_nockpt` peaked at 97.18 GiB (4.57x CDWB's 21.26 GiB), which does not fit on an 80 GB H100/A100. Its 508.2s runtime was measured on H200 and is not directly wall-clock comparable to H100 runs.
4. **Equal-wall 3-epoch `random_u`:** Running `random_u` for 3 epochs (559.6s on H100) overfit to 0.7067 Patch NLL / 0.7142 Edit NLL (`cdwb_nested_cached − random_u_3ep = -0.0375 [-0.0431, -0.0319]`, wins 96/100). The 2-epoch `random_u` arm (362.6s, 0.6731 Patch NLL) remains a fast cheap baseline.

#### 3-Seed Pinned-H100 Replication, Context-Path Audit & Partial-Layer Checkpointing

All 5 core arms were replicated across 3 training seeds (`42, 43, 44`; fixed `--data-seed 42`, identical SHA-256 initial weights per seed, identical 100-PR eval set, all 15 runs strictly on `NVIDIA H100 80GB HBM3`), alongside a direct-path-only `prefix_stopgrad_u_ckpt` baseline (`U = S` strictly, `rho = 4.91%`, zero backbone selection pass) and optimal early-layer partial activation checkpointing for dense (`dense_partial_ckpt_50` and `dense_partial_ckpt_33`):

| Arm (3 seeds on pinned `H100!`, mean ± sd) | Patch NLL ↓ | Edit-Line NLL ↓ | Patch Acc ↑ | Edit-Line Acc ↑ | Loop Wall (min) | Peak VRAM (GiB) | Context-Path Recovery |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_full_ckpt` (36/36 ckpt) | **0.6688 ± 0.0008** | **0.6707 ± 0.0013** | **82.92%** | 82.89% | 12.41 | 23.06 | 100% |
| `dense_partial_ckpt_50` *(18/36 ckpt, seed 42)* | 0.6682 | 0.6709 | 82.92% | 82.83% | 10.73 | 59.94 | — |
| `dense_partial_ckpt_33` *(12/36 ckpt, seed 42)* | OOM (step 12) | — | — | — | — | 72.53 (OOM) | — |
| `cdwb_nested_cached_u_ckpt` (`rho = 0.20`) | 0.6698 ± 0.0006 | 0.6738 ± 0.0011 | 82.88% | **82.92%** | **8.44** (1.47x / 1.27x*) | 21.21 | **80.3%** |
| `tokendrop_global_u_ckpt` (`rho = 0.20`) | 0.6730 ± 0.0008 | 0.6771 ± 0.0013 | 82.77% | 82.81% | 9.53 | 21.20 | 12.4% |
| `random_u_u_ckpt` (`rho = 0.20`) | 0.6728 ± 0.0003 | 0.6761 ± 0.0019 | 82.75% | 82.82% | 6.06 | 21.20 | 15.1% |
| `prefix_stopgrad_u_ckpt` (`U = S`, `rho = 4.91%`) | 0.6735 ± 0.0004 | 0.6758 ± 0.0014 | 82.67% | 82.87% | 5.35 | 20.73 | 0% (ref) |

*\*1.47x vs. `dense_full_ckpt` across all 3 seeds (1.52x on seeds 43–44 with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, 8.13 min mean); 1.27x faster and 2.83x less peak VRAM than `dense_partial_ckpt_50` (10.73 min, 59.94 GiB).*

3-seed PR-averaged paired 95% conservative CIs (`n = 100` independent PRs, each averaged across seeds `42, 43, 44`):
- `cdwb_nested_cached − dense_full_ckpt`: Patch NLL `+0.0009 [-0.0001, +0.0019]` (per-seed `+0.0012, +0.0009, +0.0008`), Edit-Line NLL `+0.0030 [+0.0002, +0.0060]`, Patch Acc `-0.044 pp [-0.114, +0.026]`, Edit-Line Acc `+0.03 pp`.
- `cdwb_nested_cached − tokendrop_global`: Patch NLL `-0.0032 [-0.0047, -0.0017]` (wins 68/100; 3/3 seeds), Edit-Line NLL `-0.0033 [-0.0058, -0.0008]` (60/100), Patch Acc `+0.113 pp [+0.017, +0.209]`.
- `cdwb_nested_cached − random_u`: Patch NLL `-0.0031 [-0.0047, -0.0014]` (wins 69/100; 3/3 seeds), Edit-Line NLL `-0.0023 [-0.0046, -0.0001]` (58/100), Patch Acc `+0.134 pp [+0.029, +0.240]`.
- `dense_full_ckpt − prefix_stopgrad`: Patch NLL `-0.0047 [-0.0064, -0.0030]` (wins 69/100), Edit-Line NLL `-0.0051 [-0.0090, -0.0014]` (67/100), Patch Acc `+0.250 pp [+0.149, +0.351]`.
- `cdwb_nested_cached − prefix_stopgrad`: Patch NLL `-0.0038 [-0.0053, -0.0022]` (wins 76/100; **80.3%** context-path recovery), Patch Acc `+0.206 pp [+0.103, +0.309]`. By contrast, `tokendrop_global − prefix_stopgrad` (`-0.0006 [-0.0013, +0.0001]`, 12.4%) and `random_u − prefix_stopgrad` (`-0.0007 [-0.0015, +0.0000]`, 15.1%) are not statistically distinguishable from detaching 100% of the prefix on Patch NLL and do not improve Edit-Line NLL (`+0.0013` and `+0.0002`).

---

### 2. Systems Scaling (`4K -> 32K`) & Scoring-Pass Harvest (`Qwen/Qwen3-8B`, BF16, H100 80GB)

![H100 4K to 32K Scaling Sweep](assets/scaling_sweep_h100_qwen3_8b.png)

Synthetic-token microbenchmark step latency and peak VRAM (medians over 3 timed iters, batch=1, from [`scaling_sweep.json`](results/modal_verified/scaling_sweep.json)):

| Mode (`Qwen/Qwen3-8B`, BF16, H100) | `T = 16,384` (`rho = 0.20`) | `T = 32,768` (`rho = 0.20`) | `T = 32,768` (`rho = 0.10`) |
|---|---|---|---|
| `dense_nockpt` | OOM (78.23 GiB) | OOM (77.99 GiB) | OOM (77.99 GiB) |
| `dense_full_ckpt` | 2,591.1 ms \| 33.51 GiB | 6,481.6 ms \| 37.93 GiB | 6,481.6 ms \| 37.93 GiB |
| `cdwb_u_ckpt_resident` (`resident_fp8`) | 1,155.2 ms (2.24x) \| 31.05 GiB | 2,783.3 ms (2.33x) \| 31.57 GiB | 2,229.2 ms (2.91x) \| 31.57 GiB |
| `cdwb_u_ckpt_stream` (`stream_cpu`) | **1,136.4 ms** (2.28x) \| 31.05 GiB | **2,744.7 ms** (2.36x, 4.08x bwd) \| 31.57 GiB | **2,186.2 ms** (2.96x, 7.44x bwd) \| 31.57 GiB |

*(In the separate 5-iter standalone 16K run [`bench_h100_Qwen_Qwen3-8B_16384_rho0.2.json`](results/modal_verified/bench_h100_Qwen_Qwen3-8B_16384_rho0.2.json), mean step times are 2,572.1 ms dense full-ckpt vs. 1,143.3 ms resident and 1,130.1 ms stream.)*

Fused 1-hop anchor harvesting during a scoring pass (`harvest_during_scoring_pass`, 1 backbone forward, 0 B Q/K cache, `0.00e+00` observed max diff on `old_log_probs` and `entropy` for pre-supplied `S`; medians from [`bench_h100_Qwen_Qwen3-8B_16384_rho0.2_nested_fusion.json`](results/modal_verified/bench_h100_Qwen_Qwen3-8B_16384_rho0.2_nested_fusion.json) and [`bench_h100_Qwen_Qwen3-8B_32768_rho0.2_nested_fusion.json`](results/modal_verified/bench_h100_Qwen_Qwen3-8B_32768_rho0.2_nested_fusion.json)):

| Config & Mode (`rho = 0.20`) | Incremental Harvest | `Dense / (Sparse + incr)` | `(Dense + score) / (Sparse + fused score)` | Peak VRAM (GiB) | Saved GPU Activations (GiB) |
|---|---:|---:|---:|---:|---:|
| 16K shared resident | +35.29 ms | 2.18x | 1.61x | 31.04 | 3.24 |
| 16K nested stream (synthetic ramp proj.) | +35.29 ms | 1.73x | 1.42x | 31.07 | 2.26 |
| 32K shared stream | +108.68 ms | 2.29x | 1.68x | 31.57 | 4.62 |
| 32K nested stream (synthetic ramp proj.) | +108.68 ms | 2.19x | 1.65x | 32.48 | 4.52 |

*(Nested rows combine measured 1-hop scoring harvest with a precomputed synthetic nested mask ramp; end-to-end wiring into the production nested allocator and timed learner loop is planned next. `stream_cpu` holds 3.60 GiB of offloaded host KV at 32K.)*

---

### 3. Gradient Fidelity Diagnostics (`Qwen/Qwen3-4B`, A100 80GB, Exact Hook Reference)

![Real SWE-bench Lite Gradient Fidelity](assets/swebench_real_vs_tokendrop.png)

| Benchmark (`rho = 0.20`, exact dense gradient reference) | `cdwb_nested_cone` | `cdwb_1hop` (shared) | `cdwb_2hop` (shared) | Global ResNorm Proxy | Bottom-Up Proxy | Unconstrained / Random |
|---|---:|---:|---:|---:|---:|---:|
| Real SWE-bench Lite (`n = 24` PRs, mean len 5,991, 8 overlap with SFT eval) — Global / Patched-Hunk Cos | **0.9340 / 0.9647** (0.0 leak) | 0.9289 / 0.9365 (0.0 leak) | 0.9181 / 0.8837 (0.0 leak) | 0.7972 / 0.1678 (0.0 leak) | 0.7952 / 0.1320 (4.25e-1 leak) | — |
| Procedural Agentic Coding (`n = 18/32` valid, `T = 8192`) — Global / Bug-Span Cos | **0.9848 / 0.9964** (0.0 leak) | — | 0.9814 / 0.9915 (0.0 leak) | 0.8931 / 0.2184 (0.0 leak) | — / 0.1548 (3.32e-1 leak) | — |
| Long-Range 2-Hop Stress (`n = 25/64` valid, `T = 8192`) — Global / Fact-Span Cos | — | — | **0.9485 / 0.9996** (0.0 leak) | — | — | — |
| MATH L3–5 24-Rollout Ablation (`enable_thinking=false`) — Global Cos | **0.9173** (0.0 leak) | 0.9062 (0.0 leak) | — | 0.8235 (0.0 leak) | 0.8259 (9.51e-2 leak) | Unconstrained: 0.9241 (2.37e-1 leak) |
| MATH L3–5 80-Rollout Fidelity (20/104 groups, median len 1,230) | — | — | 0.8955 `[0.8846, 0.9062]` (`rho=0.30`: 0.9303) | — | — | Random: 0.7240 |

*(Sources: [`swebench_real_results.json`](results/modal_verified/swebench_real_results.json), [`agentic_coding_results.json`](results/modal_verified/agentic_coding_results.json), [`longrange_stress.json`](results/modal_verified/longrange_stress.json), [`ablation_report.json`](results/modal_verified/ablation_report.json), [`grad_fidelity_math_l345_summary.json`](results/modal_verified/grad_fidelity_math_l345_summary.json).)*

---

## What the Results Support vs. Limitations & Next Steps

**Supported by current runs:**
- Across 3 paired seeds (`42, 43, 44`) on pinned H100 80GB, `cdwb_nested_cached_u_ckpt` cuts 8B LoRA SWE-bench SFT training-loop time by 32.0% vs. `dense_full_ckpt` (12.41 -> 8.44 min, 1.47x; 1.52x on seeds 43–44 with `expandable_segments:True`) and runs 1.27x faster with 2.83x less peak VRAM than optimal 50%-checkpointed dense (`dense_partial_ckpt_50`: 10.73 min, 59.94 GiB vs. 21.21 GiB; `dense_partial_ckpt_33` OOMs at step 12, 72.53 GiB).
- Detaching the unsupervised repository prefix (`prefix_stopgrad_u_ckpt`, `U = S`) loses `-0.0047 [-0.0064, -0.0030]` Patch NLL and `0.250 pp` Patch Acc vs. dense. `cdwb_nested_cached_u_ckpt` recovers 80.3% of that context-path gain (`-0.0038 [-0.0053, -0.0022]`, 76/100 wins) and beats both `tokendrop_global` (`-0.0032`, 68/100, `+0.113 pp` Patch Acc) and `random_u` (`-0.0031`, 69/100, `+0.134 pp` Patch Acc) on 3/3 seeds, whereas `tokendrop_global` (12.4%) and `random_u` (15.1%) do not significantly outperform prefix stop-gradient.
- In synthetic 16K–32K microbenchmarks (`Qwen/Qwen3-8B`, BF16, H100), U-checkpointing + sparse-KV Triton backward achieves 2.28x–2.96x median step speedups and 2.46–6.36 GiB lower peak VRAM than full gradient checkpointing (where `dense_nockpt` OOMs near 78 GiB).

**Limitations & next steps:**
- **Longer real trajectories & official TokenDrop runtime:** End-to-end SWE-bench runs above cap context at 12K tokens and use our local residual-norm proxy; next runs will target 24K–64K multi-turn SWE agent trajectories (where partial-checkpointed dense breaks 80 GB) and benchmark against the official TokenDrop implementation.
- **Execution-based SWE-bench `% Resolved`:** Current held-out metrics are teacher-forced NLL and token accuracy; saved LoRA adapters (`--save-adapter`) still need patch generation and containerized `pytest` evaluation.
- **End-to-end fused RLVR:** Wiring `harvest_during_scoring_pass` into `build_nested_causal_cone` and the timed learner update (removing the remaining ~115s standalone backbone pass) and pairing with a fast rollout engine (vLLM/SGLang) for multi-epoch GRPO (an experimental GRPO harness is included in `scripts/run_grpo_pilot.py`).

---

## Package Layout

- `cdwb/selection.py` — `select_decision_tokens`, `select_active_set`, and `build_nested_causal_cone`.
- `cdwb/hooks.py` — PyTorch KV-detach reference hooks (`CDWBContext`) and inactive-gradient checks (`verify_inactive_grad_zero`) for Qwen2 / Qwen3 / Llama models.
- `cdwb/kernels/` — Tiled float32 PyTorch references and `@triton.jit` CUDA kernels (`harvest_anchors.py`, `sparse_flash_bwd.py`, `stream_prefetch.py`).
- `cdwb/packed_ops.py` — Dense-forward, packed-`U`-backward autograd ops (`CDWBPackedLinear`, `CDWBPackedRMSNorm`, `CDWBPackedSwiGLU`, `cdwb_selective_ce_loss`) and saved-activation tracking.
- `cdwb/hf_patch.py` — Reversible HuggingFace patcher (`CDWBPackedContext` with U-checkpointing and per-layer nested cones), `select_active_set_fast`, and `harvest_during_scoring_pass`.
- `cdwb/metrics.py` & `cdwb/gradstats.py` — Gradient fidelity, attention-leak diagnostics, and streaming gradient statistics.

---

## Installation & Verification

Requires Python >= 3.10, PyTorch >= 2.5, and Transformers >= 4.51.

```bash
git clone https://github.com/tf9926/cdwb.git
cd cdwb
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,modal]"

# Unit tests
pytest

# Recompute reported metrics and check provenance hashes/IDs (CPU-only, ~3s)
python scripts/verify_readme_tables.py
```

---

## Reproducing GPU Runs (`scripts/run_modal.py`)

Authenticate Modal once via `modal setup`, then run:

```bash
# 1. 4-arm parallel H100 8B SWE-bench gold-patch SFT
#    (--num-steps sets train PR count; --ppo-epochs sets SFT epochs)
modal run --detach scripts/run_modal.py --stage swebench-sft-parallel \
  --gpu h100 --model Qwen/Qwen3-8B --seq-len 12288 --rho 0.20 \
  --num-steps 240 --ppo-epochs 2 --eval-size 100

# 1b. Sparse follow-up control arms on 80GB H100 (reusing pre_eval.json on the Modal volume;
#     note: dense_nockpt peaks at 97.18 GiB and requires >80GB VRAM such as H200)
for arm in cdwb_nested_cached_u_ckpt cdwb_1hop_u_ckpt resnorm_nested_u_ckpt random_u_3ep_u_ckpt; do
  modal run --detach scripts/run_modal.py --stage swebench-sft-arm \
    --gpu h100 --model Qwen/Qwen3-8B --seq-len 12288 --rho 0.20 \
    --num-steps 240 --ppo-epochs 2 --eval-size 100 --modes "$arm"
done

# 2. H100 4K -> 32K scaling sweep + scoring-pass harvest benchmark
modal run --detach scripts/run_modal.py --stage sweep --gpu h100 --model Qwen/Qwen3-8B --iters 3
modal run --detach scripts/run_modal.py --stage bench --gpu h100 --model Qwen/Qwen3-8B \
  --seq-len 32768 --rho 0.20 --measure-scoring-fusion

# 3. Real SWE-bench Lite gradient fidelity (A100 80GB)
modal run --detach scripts/run_modal.py --stage swebench --gpu a100 \
  --model Qwen/Qwen3-4B --context-len 8192 --rho 0.20
```
