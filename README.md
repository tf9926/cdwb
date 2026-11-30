# CDWB: Causal Decision-Window Backprop

PyTorch and Triton drop-in library for selective token-graph backpropagation in long-context LLM post-training (Full-FT, LoRA, SFT, and RL/GRPO). CDWB keeps the forward pass 100% dense—leaving `state_dict()` and `save_pretrained()` bit-for-bit standard dense checkpoints for vLLM/SGLang export—while restricting backward activation storage and gradient flow to a per-layer top-down nested causal cone driven by attention mass from supervised tokens $S$.

**Key verified H100 80GB (`NVIDIA H100 80GB HBM3`) results:**
- **`16K–64K` Full-FT & LoRA scaling vs. `torch.compile` dense (`Qwen/Qwen3-8B`, BF16):** Single-pass online CDWB (`cdwb_online_nested_u_ckpt_stream`) delivers **2.09x–2.84x** step speedup for Full-FT and **1.83x–2.36x** for LoRA `r=32` at `32K–64K` against the fastest surviving dense baseline (`dense_full_ckpt_compiled` with chunked linear CE; both `dense_partial_ckpt_50` and `dense_partial_ckpt_50_compiled` OOM at `32K/64K`), while cutting peak activation VRAM above static weights by **3.5x–7.7x** (`181/181` H100 CUDA/Triton parity tests passed).
- **Real `32K–64K` multi-turn `SWE-smith` agent-trajectory SFT:** At `64K` (`mean_T = 50,440`, `11.5%` assistant tokens, `Qwen3-8B` LoRA), CDWB runs **1.86x faster** at **23.07 GiB vs. 50.64 GiB** peak allocated VRAM (**~5.3x** less activation VRAM) and recovers **98.3% of Assistant NLL** and **98.6% of Edit-Turn NLL** context-path gain over `prefix_stopgrad`, matching or beating dense on downstream tool-call exact match (`0.281` vs. `0.250`), file-localization Recall@1 (`0.391`), and Python AST validity (`0.353`). On `32K` **Full-FT** (`Qwen3-4B`, `_FP32MasterAdamW`), CDWB delivers **2.13x end-to-end speedup** (`249.2s` vs. `531.0s`) and recovers ~47–50% of Assistant NLL, Edit-Turn NLL, and downstream `loc@1` using only `+5.6%` extra prefix budget above `|S| = 15.1%`.
- **3-seed `<=12K` SWE-bench gold-patch SFT (`Qwen/Qwen3-8B` LoRA, seeds `42, 43, 44`):** Runs **1.47x faster** than `dense_full_ckpt` (8.44 vs. 12.41 min; 1.52x with `expandable_segments:True`) and **1.27x faster with 2.83x less peak VRAM** than optimal 50%-checkpointed dense (10.73 min, 59.94 GiB vs. 21.21 GiB), while recovering **80.3%** of the dense context-path Patch NLL gain over `prefix_stopgrad` (beating residual-norm TokenDrop proxy `12.4%` and random TokenTune proxy `15.1%` on 3/3 seeds).

> All tracked H100/H200/A100 JSON artifacts live under [`results/modal_verified/`](results/modal_verified/). From a clean clone, run `python scripts/verify_readme_tables.py` (CPU-only, ~3s) to recompute the v0.1 paired CIs and verify provenance signatures and eval-ID ordering.

---

## 3-Line Drop-In Quickstart

Works with Qwen2, Qwen3, Llama-3, and Mistral for both **Full-FT** and **LoRA** (`cdwb.lora` or HuggingFace `peft`), adds zero modules/parameters/buffers to `state_dict()`, and automatically bypasses itself under `torch.no_grad()` / `model.generate()` and on short or high-supervision batches:

```python
from cdwb import CDWBConfig, enable_cdwb, disable_cdwb

model = enable_cdwb(model, CDWBConfig(budget_ratio=0.15))
loss = model(input_ids=input_ids, labels=labels).loss
loss.backward()
# When done, export a 100% standard dense checkpoint for vLLM / SGLang:
disable_cdwb(model)
model.save_pretrained("./exported-dense-model")
```

See [`docs/dropin_api.md`](docs/dropin_api.md) for full documentation, including:
- **HuggingFace `Trainer` / TRL `SFTTrainer`:** `wrap_hf_trainer(trainer, config)` and `CDWBTrainerMixin` (exact `labels != -100` causal shift, `num_items_in_batch` scaling, automatic dense fallback, and `cdwb/active_ratio` + `cdwb/peak_vram_gb` logging).
- **RL (GRPO / PPO / verl):** `CDWBRLHook`, `cdwb_grpo_policy_loss`, and `cdwb_policy_backward_context` (applies CDWB strictly to the trainable policy backward pass on multi-turn assistant action masks while leaving rollout generation and `compute_reference_logprobs` untouched).

---

## Method

In long-context coding and agent trajectories (8K–64K tokens), supervised positions $S$ (patch tokens, assistant turns, or high-entropy decision tokens) typically make up ~5–15% of the sequence, yet standard loss-masked training caches activations and backpropagates through all $T$ tokens.

CDWB keeps the forward pass dense while detaching keys and values outside a per-layer top-down nested causal cone:
$$S \subseteq U_{L-1} \subseteq U_{L-2} \subseteq \dots \subseteq U_0 \subseteq \{0, \dots, T-1\}, \qquad \frac{1}{L}\sum_{\ell=0}^{L-1}\frac{|U_\ell|}{T} \approx \rho$$
In a Pre-LN Transformer with loss supported on $S$ and K/V detached outside $U_\ell$, top-down nesting ($U_{\ell+1} \subseteq U_\ell$) is sufficient to guarantee exact inactive-token gradient isolation ($\partial \mathcal{L} / \partial h_\ell[U_\ell^c] = 0$) at every layer $\ell \in [0, L-1]$. Per-layer budgets are allocated with a greedy upper-concave-hull prefix heuristic (`cdwb.selection.build_nested_causal_cone`) that stays tight around $S$ in upper layers and widens in lower layers where attention paths fan out.

During training, CDWB pairs **single-pass online attention-mass harvesting** (or epoch-0 cached masks) with **selective active-token U-checkpointing** (`u_checkpointing`, forward tokenwise MLP chunking, and chunked/fused selective linear cross-entropy) plus **fused Triton sparse-KV attention backward** (`resident_fp8` or async `stream_cpu` host-offloaded KV, with rectangular `dkv` kernels and optional `recompute_o_active`).

---

## Results

### 1. `16K / 32K / 64K` Full-FT & LoRA Scaling vs. `torch.compile` Dense (`Qwen/Qwen3-8B`, BF16, Pinned `H100 80GB`)

All CUDA/Triton parity and integration tests passed on pinned `NVIDIA H100 80GB HBM3` (`181/181` passed across `test_perf_32k.py`, `test_kernels_and_packed_ops.py`, `test_hf_patch.py`, `test_dropin_api.py`, `test_traj_data.py`; `104.85s`, source: [`stage_a_parity_summary.json`](results/modal_verified/stage_a_32k_64k_h100/stage_a_parity_summary.json)).

![H100 16K-64K Full-FT Scaling vs. torch.compile Dense](assets/scaling_32k_64k_fullft_h100.png)

Median step latency (`ms`) and peak allocated GPU VRAM (`GiB`) over 4 timed iterations (batch=1, 6-turn scattered `S` at `8%`, chunked linear CE `chunk=1024`, `fwd_chunk_size=8192`; sources: [`fullft/scaling_sweep.json`](results/modal_verified/stage_a_32k_64k_h100/Qwen_Qwen3-8B_fullft_multiturn/scaling_sweep.json) and [`lora_r32/scaling_sweep.json`](results/modal_verified/stage_a_32k_64k_h100/Qwen_Qwen3-8B_lora_r32_multiturn/scaling_sweep.json)). Speedups are reported against `dense_full_ckpt_compiled` (the fastest surviving dense baseline at `32K` and `64K`):

#### Full Fine-Tuning (`Qwen/Qwen3-8B`, BF16; ~30.5 GiB static weights + grads)

| Mode | `T = 16,384` | `T = 32,768` | `T = 65,536` |
|---|---|---|---|
| `dense_nockpt` / `dense_partial_ckpt_50` | OOM (`78.32 / 78.33 GiB`) | OOM (`77.99 / 77.92 GiB`) | OOM (`78.04 / 77.86 GiB`) |
| `dense_partial_ckpt_50_compiled` | 1,786.9 ms \| 63.63 GiB | OOM (`77.81 GiB`) | OOM (`78.07 GiB`) |
| `dense_full_ckpt` | 2,536.7 ms \| 33.51 GiB | 6,317.2 ms \| 37.93 GiB | 17,416.0 ms \| 51.69 GiB |
| `dense_full_ckpt_compiled` *(best 32K/64K dense)* | 1,977.7 ms (1.00x) \| 32.48 GiB | 5,184.8 ms (1.00x) \| 35.96 GiB | 15,230.2 ms (1.00x) \| 47.84 GiB |
| `cdwb_online_nested_u_ckpt_stream` *(1-pass, `rho=0.20`)* | 1,079.0 ms (**1.83x**) \| 31.06 GiB | 2,484.3 ms (**2.09x**) \| 32.15 GiB | 6,477.5 ms (**2.35x**) \| 35.41 GiB |
| `cdwb_online_nested_u_ckpt_stream` *(1-pass, `rho=0.10`)* | **913.7 ms** (**2.16x**) \| 31.05 GiB | **1,972.5 ms** (**2.63x**) \| 31.60 GiB | **5,368.6 ms** (**2.84x**) \| 33.96 GiB |
| `cdwb_nested_u_ckpt_stream` *(cached mask, `rho=0.20 / 0.10`)* | 1,035.6 / 789.8 ms (1.91x / 2.50x) \| 31.05 / 31.05 GiB | 2,328.6 / 1,861.2 ms (2.23x / 2.79x) \| 32.01 / 31.58 GiB | 6,201.6 / 4,947.6 ms (2.46x / 3.08x) \| 34.85 / 32.65 GiB |

#### LoRA (`Qwen/Qwen3-8B`, BF16 base + FP32 `r=32`; ~15.6 GiB static base + adapters)

| Mode | `T = 16,384` | `T = 32,768` | `T = 65,536` |
|---|---|---|---|
| `dense_nockpt` | OOM (`78.21 GiB`) | OOM (`77.67 GiB`) | OOM (`77.87 GiB`) |
| `dense_partial_ckpt_50_compiled` | 1,627.3 ms \| 58.48 GiB | OOM (`77.63 GiB`) | OOM (`78.16 GiB`) |
| `dense_full_ckpt` | 2,610.7 ms \| 24.23 GiB | 6,456.3 ms \| 32.87 GiB | 17,719.1 ms \| 50.16 GiB |
| `dense_full_ckpt_compiled` *(best 32K/64K dense)* | 1,836.3 ms (1.00x) \| 25.73 GiB | 4,909.6 ms (1.00x) \| 35.87 GiB | 14,625.5 ms (1.00x) \| 56.16 GiB |
| `cdwb_online_nested_u_ckpt_stream` *(1-pass, `rho=0.20`)* | 1,196.4 ms (1.53x) \| 18.22 GiB | 2,689.1 ms (**1.83x**) \| 19.36 GiB | 7,020.3 ms (**2.08x**) \| 22.89 GiB |
| `cdwb_online_nested_u_ckpt_stream` *(1-pass, `rho=0.10`)* | 1,196.9 ms (1.53x) \| 18.22 GiB | 2,594.4 ms (**1.89x**) \| 19.20 GiB | 6,443.8 ms (**2.27x**) \| 21.42 GiB |
| `cdwb_online_nested_u_ckpt_stream_recomp_o` *(1-pass, `rho=0.10`)* | **1,009.8 ms** (**1.82x**) \| **18.14 GiB** | **2,339.5 ms** (**2.10x**) \| **19.06 GiB** | **6,184.7 ms** (**2.36x**) \| **20.90 GiB** |
| `cdwb_nested_u_ckpt_stream` *(cached mask, `rho=0.20 / 0.10`)* | 1,113.8 / 939.4 ms (1.65x / 1.95x) \| 19.93 / 19.04 GiB | 2,595.4 / 2,261.5 ms (1.89x / 2.17x) \| 22.63 / 20.86 GiB | 6,579.8 / 5,409.4 ms (2.22x / 2.70x) \| 26.78 / 23.24 GiB |

*Activation VRAM & host offload note:* At `T = 65,536`, single-pass `cdwb_online_nested_u_ckpt_stream` reduces peak activation VRAM above static weights from `~17.3 GiB` to `4.9 / 3.5 GiB` (**3.5x–5.0x**) on Full-FT and from `~40.6 GiB` to `7.3 / 5.8 GiB` (**5.6x–7.0x**; **7.7x** with `recomp_o` at `5.3 GiB`) on LoRA vs. `dense_full_ckpt_compiled`. Single-pass online streaming stages `22.50 GiB` (32K) / `45.00 GiB` (64K) in pinned host RAM (`13.50 / 27.00 GiB` with `recomp_o`), whereas cached-mask `cdwb_nested_u_ckpt_stream` uses only `3.60 / 7.20 GiB` host RAM (`rho=0.20`).

---

### 2. Real `32K–64K` Multi-Turn `SWE-smith` Agent Trajectory SFT & Downstream Eval (Pinned `H100 80GB`)

Trained on resolved multi-turn trajectories from [`SWE-bench/SWE-smith-trajectories`](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories) (`split="xml"`, strictly repo- and instance-disjoint train/eval splits with scattered assistant-only causal-shifted loss masks; all artifacts archived under [`results/modal_verified/stage_b_agent_traj_h100/`](results/modal_verified/stage_b_agent_traj_h100/)). Downstream generation eval (`scripts/eval_agent_traj.py`) measures deterministic greedy tool-call exact match (`tool_exact`), file-localization Recall@1 (`loc@1`), and Python AST validity (`ast_valid`) on held-out trajectories.

#### 2a. `64K` Stress Probe (`Qwen/Qwen3-8B` LoRA `r=32`, `16` train / `16` eval, 1 epoch, `mean_T = 50,440`, `asst_frac = 11.5%`, `kv_storage = stream_cpu`, seed `42`)

| Arm | Asst NLL ↓ | Edit NLL ↓ | Asst Acc ↑ | `tool_exact` ↑ | `loc@1` ↑ | `ast_valid` ↑ | Loop Wall (s) | Peak Alloc (GiB) | Context-Path Recovery (Asst / Edit) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pre_eval` (untrained) | 0.5643 | 0.4286 | 91.82% | — | — | — | — | — | — |
| `dense_full_ckpt` | **0.2696** | **0.2219** | 92.21% | 0.250 | **0.391** | **0.353** | 201.2 (1.00x) | 50.64 | 100% / 100% |
| `cdwb_nested_cached_u_ckpt` (`rho = 0.20`) | 0.2700 | 0.2221 | 92.19% | **0.281** | **0.391** | **0.353** | **108.2 (1.86x)** | **23.07** | **98.3% / 98.6%** |
| `prefix_stopgrad_u_ckpt` (`U = S`, `11.5%`) | 0.2895 | 0.2364 | **92.26%** | 0.188 | 0.375 | 0.294 | 75.4 (2.67x) | 24.76 | 0% / 0% (ref) |

Paired 95% CIs (`n = 16` eval trajectories, `n_loc = 32`, `n_edit = 17`): `prefix_stopgrad - dense` loses `+0.0198 [+0.0110, +0.0287]` Asst NLL and `+0.0145 [+0.0084, +0.0206]` Edit NLL, whereas `cdwb - dense` is `+0.0003 [+0.0000, +0.0007]` Asst NLL and `+0.0002 [-0.0000, +0.0005]` Edit NLL (**98.3% / 98.6%** context-path recovery) at **~5.3x less activation VRAM** (`~6.5 GiB` vs. `~34.0 GiB` above ~16.6 GiB static weights/adapters).

#### 2b. `32K` Full Fine-Tuning (`Qwen/Qwen3-4B` BF16 + `_FP32MasterAdamW`, `64` train / `32` eval, 2 epochs, `mean_T = 28,101`, `asst_frac = 15.1%`, `kv_storage = resident_fp8`, seed `42`)

| Arm | Asst NLL ↓ | Edit NLL ↓ | Asst Acc ↑ | `tool_exact` ↑ | `loc@1` ↑ | `ast_valid` ↑ | Loop Wall (s) | Peak Alloc (GiB) | Context-Path Recovery (Asst / Edit / `loc@1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pre_eval` (untrained) | 0.6302 | 0.5015 | 90.40% | — | — | — | — | — | — |
| `dense_full_ckpt` | **0.2790** | **0.2610** | **92.19%** | **0.500** | **0.398** | **0.062** | 531.0 (1.00x) | 65.42 | 100% / 100% / 100% |
| `cdwb_nested_cached_u_ckpt` (`rho = 0.207`, `+5.6%` prefix) | 0.2837 | 0.2648 | 92.11% | 0.438 | 0.367 | **0.062** | **249.2 (2.13x)** | 73.73* | **48.8% / 47.3% / 50.0%** |
| `prefix_stopgrad_u_ckpt` (`U = S`, `15.1%`) | 0.2881 | 0.2683 | 91.96% | 0.438 | 0.336 | 0.000 | 202.8 (2.62x) | 62.15 | 0% / 0% / 0% (ref) |

*Note: `32K` Full-FT ran with `kv_storage="resident_fp8"` (holding FP8 inactive KV on GPU across 36 layers, giving `73.73 GiB` peak alloc on 80 GB H100); switching to `stream_cpu` as in the `64K` run drops GPU peak below dense. With only `+5.6%` extra prefix budget beyond `|S| = 15.1%`, CDWB cuts end-to-end Full-FT wall time by **2.13x** while recovering ~47–50% of the context-path gap on Asst NLL, Edit NLL, and downstream `loc@1`.*

#### 2c. `32K` LoRA 5-Arm (`Qwen/Qwen3-8B` LoRA `r=32`, `96` train / `32` eval, 2 epochs, `mean_T = 28,265`, `asst_frac = 15.5%`, `kv_storage = resident_fp8`, seed `42`)

| Arm | Asst NLL ↓ | Edit NLL ↓ | Asst Acc ↑ | `tool_exact` ↑ | `loc@1` ↑ | `ast_valid` ↑ | Loop Wall (s) | Speedup vs. `dense_full_ckpt` / `dense_compiled_fused` | Peak Alloc (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pre_eval` (untrained) | 0.5998 | 0.4641 | 90.97% | — | — | — | — | — | — |
| `dense_full_ckpt` | 0.2387 | 0.2185 | 92.51% | 0.531 | 0.438 | 0.000 | 1,023.0 | 1.00x / 0.78x | 33.82 |
| `dense_compiled_fused` *(per-layer `torch.compile`)* | **0.2376** | **0.2176** | **92.54%** | **0.625** | **0.469** | **0.125** | 799.9 | 1.28x / 1.00x | 36.82 |
| `cdwb_nested_cached_u_ckpt` (`rho = 0.204`) | 0.2388 | 0.2185 | 92.51% | 0.531 | 0.406 | 0.000 | **454.1** | **2.25x / 1.76x** *(1.60x vs. TokenDrop)* | 38.98 |
| `tokendrop_global_u_ckpt` (`rho = 0.204`) | 0.2385 | 0.2187 | 92.52% | 0.531 | 0.375 | 0.000 | 724.6 | 1.41x / 1.10x | 24.91 |
| `prefix_stopgrad_u_ckpt` (`U = S`, `15.5%`) | 0.2388 | 0.2190 | 92.52% | 0.531 | 0.406 | 0.000 | 404.4 | 2.53x / 1.98x | 24.91 |

*Honest regime note:* On `32K` LoRA where supervised assistant spans already cover `15.5%` of the sequence across ~29 interleaved turns, `prefix_stopgrad_u_ckpt` barely separates from `dense_full_ckpt` on NLL (`+0.00014 [-0.00082, +0.00110]`), so this cell primarily validates wall-clock speedup (**2.25x** vs. `dense_full_ckpt`, **1.76x** vs. `dense_compiled_fused`, **1.60x** vs. `tokendrop_global`) and parity with `dense_full_ckpt` (`0.2388` vs. `0.2387` Asst NLL, `0.2185` vs. `0.2185` Edit NLL). By contrast, `prefix_stopgrad` degrades significantly under **`32K` Full-FT** (`+0.00902`), **`64K` LoRA** (`+0.01984`, `11.5%` supervised), and **`<=12K` SWE-bench gold-patch SFT** (`+0.0047`, `4.91%` supervised), where CDWB's attention-mass nested cones deliver large, consistent context-path recovery.

---

### 3. Real SWE-bench Gold-Patch SFT (`Qwen/Qwen3-8B`, `<=12K`, H100 80GB)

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

### 4. Scoring-Pass Harvest & v0.1 `4K -> 32K` Microbenchmark (`Qwen/Qwen3-8B`, BF16, H100 80GB)

![H100 4K to 32K Scaling Sweep](assets/scaling_sweep_h100_qwen3_8b.png)

v0.1 synthetic-token microbenchmark step latency and peak VRAM (medians over 3 timed iters, batch=1, from [`scaling_sweep.json`](results/modal_verified/scaling_sweep.json)):

| Mode (`Qwen/Qwen3-8B`, BF16, H100) | `T = 16,384` (`rho = 0.20`) | `T = 32,768` (`rho = 0.20`) | `T = 32,768` (`rho = 0.10`) |
|---|---|---|---|
| `dense_nockpt` | OOM (78.23 GiB) | OOM (77.99 GiB) | OOM (77.99 GiB) |
| `dense_full_ckpt` | 2,591.1 ms \| 33.51 GiB | 6,481.6 ms \| 37.93 GiB | 6,481.6 ms \| 37.93 GiB |
| `cdwb_u_ckpt_resident` (`resident_fp8`) | 1,155.2 ms (2.24x) \| 31.05 GiB | 2,783.3 ms (2.33x) \| 31.57 GiB | 2,229.2 ms (2.91x) \| 31.57 GiB |
| `cdwb_u_ckpt_stream` (`stream_cpu`) | **1,136.4 ms** (2.28x) \| 31.05 GiB | **2,744.7 ms** (2.36x, 4.08x bwd) \| 31.57 GiB | **2,186.2 ms** (2.96x, 7.44x bwd) \| 31.57 GiB |

*(In the separate 5-iter standalone 16K run [`bench_h100_Qwen_Qwen3-8B_16384_rho0.2.json`](results/modal_verified/bench_h100_Qwen_Qwen3-8B_16384_rho0.2.json), mean step times are 2,572.1 ms dense full-ckpt vs. 1,143.3 ms resident and 1,130.1 ms stream.)*

Fused 1-hop anchor harvesting during a GRPO scoring pass (`harvest_during_scoring_pass`, 1 backbone forward, 0 B Q/K cache, `0.00e+00` observed max diff on `old_log_probs` and `entropy` for pre-supplied `S`; medians from [`bench_h100_Qwen_Qwen3-8B_16384_rho0.2_nested_fusion.json`](results/modal_verified/bench_h100_Qwen_Qwen3-8B_16384_rho0.2_nested_fusion.json) and [`bench_h100_Qwen_Qwen3-8B_32768_rho0.2_nested_fusion.json`](results/modal_verified/bench_h100_Qwen_Qwen3-8B_32768_rho0.2_nested_fusion.json)):

| Config & Mode (`rho = 0.20`) | Incremental Harvest | `Dense / (Sparse + incr)` | `(Dense + score) / (Sparse + fused score)` | Peak VRAM (GiB) | Saved GPU Activations (GiB) |
|---|---:|---:|---:|---:|---:|
| 16K shared resident | +35.29 ms | 2.18x | 1.61x | 31.04 | 3.24 |
| 16K nested stream (synthetic ramp proj.) | +35.29 ms | 1.73x | 1.42x | 31.07 | 2.26 |
| 32K shared stream | +108.68 ms | 2.29x | 1.68x | 31.57 | 4.62 |
| 32K nested stream (synthetic ramp proj.) | +108.68 ms | 2.19x | 1.65x | 32.48 | 4.52 |

---

### 5. Gradient Fidelity Diagnostics (`Qwen/Qwen3-4B`, A100 80GB, Exact Hook Reference)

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

## Related Work Positioning

| Method | Selection Signal | Where Backward Is Sparsified | Layer Structure & Gradient Isolation | Forward / Export | Key Distinction |
|---|---|---|---|---|---|
| **TokenTune** ([arXiv:2501.18824](https://arxiv.org/abs/2501.18824)) | Data/attention-agnostic subset token selection | Token subset across transformer blocks | Uniform/subset selection; does not trace causal attention credit from $S$ | Dense forward; standard weights | Random-token proxy (`random_u`, $\rho=0.20$) recovers 15.1% of context-path gain on 3-seed SWE-bench SFT. |
| **TokenDrop** (ICML) | Forward residual-update norm ($\|h_{\ell+1}-h_\ell\|$) with cumulative/lazy scheduling | Backward skipped on low-update tokens | Forward-update salience; not conditioned on supervised positions $S$ | Dense forward; standard weights | Residual-norm proxy (`tokendrop_global`, $\rho=0.20$) recovers 12.4% on 3-seed SWE-bench SFT; CDWB runs 1.60x faster at 32K LoRA. |
| **TokenSeek** (ICLR) | Instance-aware attention + gradient token importance | Token ditching for activation memory reduction | Per-instance retention; no top-down nested causal cones or sparse-KV Flash backward | Drop-in fine-tuning plugin | Targets instance-aware memory reduction via token ditching rather than nested causal-cone isolation + sparse-KV Triton backward. |
| **LazyFlash** ([arXiv:2610.31911](https://arxiv.org/abs/2610.31911)) | Attention-output gradient norm ($\|dO\|$) per query block + importance sampling | Tiled FlashAttention backward only | Query-block skipping inside attention backward; MLP/projection activations stay dense | Forward-dense; standard vLLM export | Speeds up attention backward alone (complementary to CDWB); does not prune MLP/norm/projection activation storage or build cross-layer cones. |
| **CDWB** *(this library)* | Reverse-depth-weighted incoming attention mass from supervised tokens $S$ | **Both** sparse-KV Flash backward **and** packed-`U` MLP/QKV/norm U-checkpointing | Top-down nested causal cone $S \subseteq U_{L-1} \subseteq \dots \subseteq U_0$ with exact `0.0` gradient on $U_\ell^c$ | 100% dense forward; zero-artifact `state_dict` for vLLM / SGLang | **2.09x–2.84x** Full-FT & **1.83x–2.36x** LoRA speedup vs. `torch.compile` dense at 32K–64K; **98.3%** (64K) and **80.3%** (3-seed 12K) context-path recovery. |

---

## What the Results Support vs. Limitations & Next Steps

**Supported by verified pinned-H100 runs:**
- **32K–64K Full-FT & LoRA scaling vs. strong compiled dense:** At `32K` and `64K`, 50%-checkpointed dense (`dense_partial_ckpt_50` and `dense_partial_ckpt_50_compiled`) OOMs on 80 GB H100. Against `dense_full_ckpt_compiled` + chunked linear CE, single-pass online CDWB achieves **2.09x–2.84x** Full-FT and **1.83x–2.36x** LoRA speedups with **3.5x–7.7x** lower peak activation VRAM.
- **Multi-turn long-context SFT & downstream generation:** At `64K` (`mean_T = 50,440`, `11.5%` assistant tokens), CDWB cuts wall time by **1.86x** and peak allocated VRAM from `50.64 -> 23.07 GiB` while recovering **98.3% / 98.6%** of dense Assistant / Edit-Turn NLL context-path gain and matching/beating dense on greedy `tool_exact`, `loc@1`, and `ast_valid`. On `32K` Full-FT (`Qwen3-4B`), CDWB runs **2.13x faster** and recovers ~47–50% of Asst NLL, Edit NLL, and `loc@1` with only `+5.6%` extra prefix budget above `|S|`.
- **3-seed `<=12K` SWE-bench LoRA replication:** CDWB recovers **80.3%** of context-path Patch NLL gain over `prefix_stopgrad` (beating residual-norm and random proxies on 3/3 seeds) at **1.47x** vs. `dense_full_ckpt` and **1.27x** + **2.83x less peak VRAM** vs. `dense_partial_ckpt_50`.

**Honest limitations & next steps:**
- **High-supervision LoRA regime (`32K` LoRA, `asst_frac = 15.5%`):** When LoRA is trained on densely interleaved multi-turn transcripts (`~29` turns, `15.5%` supervised), `prefix_stopgrad` barely separates from dense on NLL, though CDWB still provides `2.25x` vs. `dense_full_ckpt` and `1.76x` vs. `dense_compiled_fused`. Context-path quality gains are largest when `|S|/T` is small (`<=12%`) or under Full-FT.
- **Multi-seed 64K & containerized SWE-bench `% Resolved`:** Stage B `32K/64K` runs are single-seed (`42`, `n = 16–32` eval trajectories) and evaluate greedy tool/localization/AST metrics rather than Docker-containerized SWE-bench `% Resolved`.
- **End-to-end long-context RLVR (vLLM + GRPO):** `cdwb/integrations/rl_hook.py` and `harvest_during_scoring_pass` are tested locally and on H100 parity; large-scale multi-epoch GRPO runs paired with a vLLM rollout engine remain next.

---

## Package Layout

- `cdwb/api.py` — Drop-in public API (`CDWBConfig`, `enable_cdwb`, `disable_cdwb`, `cdwb_context`, `inspect_model_for_cdwb`, exact causal shift & chunked selective CE).
- `cdwb/integrations/` — Drop-in ecosystem integrations: `hf_trainer.py` (`CDWBTrainerMixin`, `wrap_hf_trainer`) and `rl_hook.py` (`CDWBRLHook`, `cdwb_grpo_policy_loss`, `cdwb_policy_backward_context`, `compute_reference_logprobs`).
- `cdwb/hf_patch.py` — Reversible HuggingFace patcher (`CDWBPackedContext` with U-checkpointing, single-pass online harvest, forward MLP chunking, and per-layer nested cones), `harvest_anchor_mass_streaming`, and `harvest_during_scoring_pass`.
- `cdwb/kernels/` — Tiled float32 PyTorch references and `@triton.jit` CUDA kernels (`harvest_anchors.py`, `sparse_flash_bwd.py`, `fused_ops.py`, `stream_prefetch.py`).
- `cdwb/packed_ops.py` — Dense-forward, packed-`U`-backward autograd ops (`CDWBPackedLinear`, `CDWBPackedRMSNorm`, `CDWBPackedSwiGLU`, chunked/Liger `cdwb_selective_ce_loss`, `configure_partial_checkpointing`).
- `cdwb/selection.py` — `select_decision_tokens`, `select_active_set`, and `build_nested_causal_cone`.
- `cdwb/traj_data.py` — Public multi-turn coding-agent trajectory loaders (`SWE-smith`, `nebius`, `OpenHands`, `R2E-Gym`), repo-disjoint splits, and scattered assistant-only causal-shifted masks.
- `cdwb/hooks.py`, `cdwb/lora.py`, `cdwb/metrics.py`, `cdwb/gradstats.py` — Exact KV-detach reference hooks, float32 LoRA adapters, gradient fidelity diagnostics, and streaming statistics.
- `docs/dropin_api.md` — Drop-in API guide for Full-FT, LoRA, HF Trainer/TRL, and GRPO/verl RL.

---

## Installation & Verification

Requires Python >= 3.10, PyTorch >= 2.5, and Transformers >= 4.51.

```bash
git clone https://github.com/tf9926/cdwb.git
cd cdwb
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,modal]"

# Full unit test suite
pytest

# Recompute v0.1 reported metrics and check provenance hashes/IDs (CPU-only, ~3s)
python scripts/verify_readme_tables.py
```

---

## Reproducing GPU Runs (`scripts/run_modal.py`)

Authenticate Modal once via `modal setup`, then run on pinned `H100!`:

```bash
# 1. Stage A.1: H100 CUDA/Triton parity suite (181 tests)
modal run scripts/run_modal.py --stage stage-a-parity

# 2. Stage A.2: 16K / 32K / 64K Full-FT & LoRA scaling vs. torch.compile dense
modal run scripts/run_modal.py --stage stage-a-scaling \
  --model Qwen/Qwen3-8B --seq-lens 16384,32768,65536 --rhos 0.10,0.20 --full-ft --iters 4
modal run scripts/run_modal.py --stage stage-a-scaling \
  --model Qwen/Qwen3-8B --seq-lens 16384,32768,65536 --rhos 0.10,0.20 --lora-rank 32 --iters 4

# 3. Stage B: 32K / 64K multi-turn SWE-smith agent trajectory SFT + downstream eval
modal run scripts/run_modal.py --stage stage-b-traj-parallel \
  --model Qwen/Qwen3-8B --length-bucket 32k --dataset swe-smith \
  --max-train 96 --max-eval 32 --epochs 2 --seed 42 --run-eval
modal run scripts/run_modal.py --stage stage-b-traj-parallel \
  --model Qwen/Qwen3-4B --full-ft --length-bucket 32k --dataset swe-smith \
  --max-train 64 --max-eval 32 --epochs 2 --seed 42 --run-eval \
  --arms dense_full_ckpt,cdwb_nested_cached_u_ckpt,prefix_stopgrad_u_ckpt
modal run scripts/run_modal.py --stage stage-b-traj-parallel \
  --model Qwen/Qwen3-8B --length-bucket 64k --dataset swe-smith \
  --max-train 16 --max-eval 16 --epochs 1 --seed 42 --run-eval \
  --kv-storage stream_cpu --arms dense_full_ckpt,cdwb_nested_cached_u_ckpt,prefix_stopgrad_u_ckpt

# 4. v0.1 <=12K SWE-bench gold-patch SFT (4-arm parallel)
modal run --detach scripts/run_modal.py --stage swebench-sft-parallel \
  --gpu h100 --model Qwen/Qwen3-8B --seq-len 12288 --rho 0.20 \
  --num-steps 240 --ppo-epochs 2 --eval-size 100
```
