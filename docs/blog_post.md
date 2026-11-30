# How Much Backward Compute Do Long Coding Trajectories Actually Need?

If you have fine-tuned a coding or tool-use agent on 32K–64K multi-turn trajectories, you have seen the same imbalance: your loss mask typically supervises **5% to 15%** of the tokens (assistant turns, tool calls, diff hunks), yet standard PyTorch training stores activations and runs full backward passes across all 100% of the sequence—mostly repository file dumps, grep output, and pytest tracebacks.

On an 80 GB (`79.19 GiB`) H100 running `Qwen3-8B` in BF16 at 32K or 64K, that activation footprint hits a hard memory wall. Uncheckpointed dense forward+backward blows past 80 GB (`78.32 GiB` peak allocated before crashing at `16K`, and `97.18 GiB` on H200 even at `<=12K`). In our tested configurations, 50%-layer gradient checkpointing with `torch.compile` (`dense_partial_ckpt_50_compiled`) survives `16K` (`63.63 GiB`) but OOMs at `32K` (`77.81 GiB`) and `64K` (`78.07 GiB`), leaving full-layer activation checkpointing as the surviving dense baseline at batch size 1.

The obvious shortcut is: *"Why not detach the prefix and only backprop through the supervised tokens?"*

We tested that (`prefix_stopgrad`, active set $U = S$). It is fast, and in low-supervision or full-fine-tuning regimes it hurts held-out NLL. On 3-seed `<=12K` SWE-bench gold-patch SFT (`4.91%` patch tokens), detaching the prefix degrades held-out Patch NLL by `+0.0047` and Edit-Line NLL by `+0.0051`. On a 4-optimizer-step `64K` `SWE-smith` probe (`11.5%` assistant tokens), `prefix_stopgrad` trails dense by `+0.01984` Assistant NLL and `+0.01452` Edit-Turn NLL. On `32K` Full-FT (`15.1%` assistant tokens), it trails dense by `+0.00902` Assistant NLL. In those settings, the model benefits from gradient flow back through part of the read context—not just predicting tokens given frozen prefix states.

The second obvious idea is selective backprop using token-agnostic heuristics: keep $S$ plus a prefix budget chosen uniformly at random (our local TokenTune-style proxy, `random_u`) or by largest forward residual-update norm $\|h_{\ell+1} - h_\ell\|$ (our local TokenDrop-style proxy, `resnorm_global`, internal key `tokendrop_global_u_ckpt`). Head-to-head across 3 seeds on pinned H100 SWE-bench SFT at $\rho=0.20$, **on held-out Patch NLL, random and residual-norm selection recovered 15.1% and 12.4% of the gap** between `prefix_stopgrad` and dense—neither is statistically distinguishable from detaching 100% of the prefix on Patch NLL, and neither improved Edit-Line NLL.

**CDWB (Causal Decision-Window Backprop) v0.2.0** ([github.com/tf9926/cdwb](https://github.com/tf9926/cdwb)) leaves the forward pass unchanged (100% dense) and restricts backward activation storage and gradient flow to a **per-layer top-down nested causal cone** selected using 1-hop incoming attention mass from $S$. At the $\rho = 0.20$ budget used in our quality runs:

- **3-seed `<=12K` SWE-bench gold-patch SFT (`Qwen3-8B` LoRA):** CDWB recovers **80.3%** of dense context-path Patch NLL gain (`+0.0009` vs. dense, beating both local proxies on `3/3` seeds), while retaining a `+0.0030` Edit-Line NLL gap (`40.6%` Edit-Line recovery), at **1.47x** vs. `dense_full_ckpt` and **1.18x** matched seed-42 speedup (`2.82x` less peak VRAM) vs. `dense_partial_ckpt_50`.
- **32K–64K scaling vs. `torch.compile` dense (`Qwen3-8B`, $\rho=0.20$):** Single-pass online CDWB delivers **2.09x–2.35x** Full-FT forward+backward speedup (without optimizer state) and **1.83x–2.08x** LoRA `r=32` speedup against `dense_full_ckpt_compiled` + chunked linear CE, reducing estimated peak GPU allocation above static state by **3.5x–5.6x** at 64K while staging `22.50–45.00 GiB` (`13.50–27.00 GiB` with `recomp_o`) in pinned host RAM.
- **Real `32K` Full-FT (`Qwen3-4B`) and `64K` 4-step LoRA probe (`Qwen3-8B`) on `SWE-smith`:** **2.13x** end-to-end speedup on `32K` Full-FT (`48.8%` Asst NLL recovery) and **1.86x** loop speedup on the 4-optimizer-step `64K` LoRA probe (`+0.00034` Asst NLL vs. dense, `23.07` vs. `50.64 GiB` peak allocated GPU, `58.69` vs. `52.36 GiB` peak reserved).

---

## Intuition & Mechanism: Nested Causal Cones

Trace how gradients propagate backward through an $L$-layer Pre-LN Transformer when the loss only touches supervised tokens $S$:

```text
  Loss on S (5–15% assistant / patch tokens)
                 │
                 ▼
  Layer L-1:  [  S  ]  U_{L-1}   (tight around S)
               /   \
  Layer L-2: [   U_{L-2}   ]     (adds 1-hop context S attended to)
             /       \
     ...    /         \
  Layer 0: [     U_0     ]       (widest base of cone; still << T)
  ──────────────────────────────────────────────────────────────────────
  Inactive tokens U_l^c:
    • Forward:  100% dense (unchanged logits & KV context)
    • Backward: K/V detached outside U_l ==> dL/dh_l[U_l^c] == 0.0
    • Storage (known-mask packed mode):
        U-Checkpointing caches [B, |U_l|, D] hidden states on GPU
        (+ inactive KV in FP8 on GPU or 3.6–7.2 GiB pinned host RAM)
    • Storage (single-pass online mode):
        Mask is finalized at layer L-1, so forward stages full-length
        [B, T, D] hidden states, K, V (and optionally O) to pinned host
        RAM (22.5–45.0 GiB at 32K–64K; 13.5–27.0 GiB with recomp_o),
        while keeping LSE on device; backward slices active [B, |U_l|, D]
```

Picking per-layer masks independently or bottom-up breaks gradient isolation: if token $j$ is active at layer $\ell+1$ but dropped at layer $\ell$, residual-stream gradients can leak into inactive tokens (`0.237`–`0.425` leak in our A100 diagnostics). CDWB enforces a **top-down nested causal cone**:

$$S \subseteq U_{L-1} \subseteq U_{L-2} \subseteq \dots \subseteq U_0 \subseteq \{0, \dots, T-1\}, \qquad \frac{1}{L}\sum_{\ell=0}^{L-1}\frac{|U_\ell|}{T} \approx \rho$$

Under fixed masks, tokenwise norms/MLPs, loss supported on $S$, and keys/values detached outside $U_\ell$, top-down nesting ($U_{\ell+1} \subseteq U_\ell$) is sufficient to guarantee exact `0.0` hidden-state gradient on $U_\ell^c$ at every layer. Note what this does and does not say: CDWB is a **biased gradient estimator with exact support isolation**. Support isolation guarantees inactive tokens need no tokenwise backward recomputation, while gradient quality depends on the selector choosing high-credit context tokens.

Three systems pieces implement this on H100 at 32K–64K:

1. **Single-pass online harvesting (`cdwb_online_nested_u_ckpt_stream`)**: Instead of a separate `no_grad` selection pass, a tiled Triton kernel harvests 1-hop incoming attention mass from $S$ directly from post-RoPE $(Q, K, \text{LSE})$ *inside* the training forward pass (reusing LSE on device without a second normalization pass, while still evaluating selected Q–K dot products at $O(H_q |S| T d_h)$ per layer; measured incremental harvest cost is `+35.29 ms` at 16K and `+108.68 ms` at 32K). Because the final masks are not known until layer $L-1$ completes, online mode asynchronously stages full-length `[B, T, D]` hidden states, K, V, and optionally O to pinned host RAM (`22.50 GiB` at 32K, `45.00 GiB` at 64K) while retaining LSE on device. At layer $L-1$, `build_nested_causal_cone` runs a greedy upper-concave-hull (MCKP-LP) heuristic over reverse-depth-weighted attention mass. Optional `recompute_o_active=True` avoids staging `O`, cutting pinned host RAM from `45.00` to `27.00 GiB` at 64K.
2. **Known-mask packed-`U` U-Checkpointing + async host KV streaming**: When masks are already known (e.g., epoch-0 cached masks on epoch 2+, or supplied masks), each layer caches only `[B, |U_l|, D]` hidden inputs directly on GPU, chunks the forward tokenwise MLP (`fwd_chunk_size=8192`) and selective `lm_head` CE (`chunk=1024`), and stores inactive KV either in FP8 on GPU (`resident_fp8`, introducing FP8 quantization error in `dQ`) or asynchronously in pinned host RAM (`stream_cpu`, `3.60 / 7.20 GiB` at 32K/64K for $\rho=0.20$).
3. **Rectangular Triton sparse-KV backward (`_cdwb_flash_bwd_dkv_rect_kernel`)**: In a nested cone, the active query set at layer $\ell$ is $U_{\ell+1}$, a subset of the active KV set $U_\ell$. Our rectangular Triton `dKV` kernel accepts separate query and key index sets `(Q in U_{l+1}, KV in U_l)` with `searchsorted` causal bounds so zero-`dO` queries are skipped, while `dQ` reads full-sequence K/V only for active queries $U_{\ell+1}$. All CUDA/Triton kernels pass `181/181` parity tests on pinned H100 (`104.85s`) plus `588` local unit tests.

---

## Pinned-H100 Scaling: 16K to 64K vs. `torch.compile` Dense

We benchmarked `Qwen/Qwen3-8B` (BF16, 36 layers, GQA 32/8, batch=1, random token IDs, 6-turn synthetic scattered `S` at `8%`, selective chunked linear CE `chunk=1024` on both dense and CDWB, 1 warmup + 4 timed iterations) on pinned `NVIDIA H100 80GB HBM3` (`79.19 GiB` usable HBM).

> **Important scope notes on this benchmark:**
> - **Full-FT measures forward+backward only, without optimizer state** (`~30.5 GiB` static weights + grads; adding `_FP32MasterAdamW` at `10 B/param` would require `~76 GiB` extra for 8B, exceeding a single 80 GB GPU).
> - **Headline speedups are reported at $\rho = 0.20$**, the budget used in every quality experiment. We list $\rho = 0.10$ separately as a systems operating point with **no quality evaluation**.
> - **Supplied-mask rows** (`cdwb_nested_u_ckpt_stream` and flat-`U` `cdwb_u_ckpt_stream`) use a pre-built synthetic linearly ramped cone rather than cached epoch-0 attention masks, and flat-`U` runs at virtually the same speed as nested-`U` (`6,179.3 ms` vs. `6,201.6 ms` at 64K Full-FT $\rho=0.20$).
> - Dense baselines use stock HuggingFace SDPA + `torch.compile` + chunked CE (no FlashAttention-3, Liger fused CE, or dense host activation offload).

![H100 16K-64K Full-FT Scaling vs. torch.compile Dense](../assets/scaling_32k_64k_fullft_h100.png)

Every `dense_nockpt` and eager `dense_partial_ckpt_50` run OOMed at 16K, 32K, and 64K (`77.86–78.33 GiB`). Compiled 50%-checkpointing (`dense_partial_ckpt_50_compiled`) survived 16K (`63.63 GiB`, making it the fastest dense baseline at `16K`) and OOMed at 32K (`77.81 GiB`) and 64K (`78.07 GiB`). Against `dense_full_ckpt_compiled` at 32K–64K (and noting the true best dense comparator at 16K):

| Mode (`Qwen3-8B` Full-FT fwd+bwd, no optimizer; ~30.5 GiB static) | `T = 16,384` | `T = 32,768` | `T = 65,536` | Pinned Host (32K / 64K) |
|---|---|---|---|---:|
| `dense_partial_ckpt_50_compiled` *(best 16K dense)* | 1,786.9 ms \| 63.63 GiB | OOM (`77.81 GiB`) | OOM (`78.07 GiB`) | 0.00 / 0.00 GiB |
| `dense_full_ckpt` | 2,536.7 ms \| 33.51 GiB | 6,317.2 ms \| 37.93 GiB | 17,416.0 ms \| 51.69 GiB | 0.00 / 0.00 GiB |
| `dense_full_ckpt_compiled` *(best 32K/64K dense)* | 1,977.7 ms (1.00x) \| 32.48 GiB | 5,184.8 ms (1.00x) \| 35.96 GiB | 15,230.2 ms (1.00x) \| 47.84 GiB | 0.00 / 0.00 GiB |
| **`cdwb_online_nested_u_ckpt_stream` *(1-pass, `rho=0.20`)*** | 1,079.0 ms (**1.66x** vs p50 / 1.83x vs full) \| 31.06 GiB | **2,484.3 ms (2.09x)** \| 32.15 GiB | **6,477.5 ms (2.35x)** \| 35.41 GiB | 22.50 / 45.00 GiB |
| `cdwb_online_nested_u_ckpt_stream_recomp_o` *(1-pass, `rho=0.20`)* | 1,157.1 ms (1.54x / 1.71x) \| 31.06 GiB | 2,555.3 ms (2.03x) \| 32.09 GiB | 7,090.3 ms (2.15x) \| 35.55 GiB | 13.50 / 27.00 GiB |
| `cdwb_nested_u_ckpt_stream` *(supplied mask, `rho=0.20`)* | 1,035.6 ms (1.73x / 1.91x) \| 31.05 GiB | 2,328.6 ms (2.23x) \| 32.01 GiB | 6,201.6 ms (2.46x) \| 34.85 GiB | 3.60 / 7.20 GiB |
| `cdwb_u_ckpt_stream` *(flat-`U` supplied mask, `rho=0.20`)* | 1,046.0 ms (1.71x / 1.89x) \| 31.04 GiB | 2,301.4 ms (2.25x) \| 31.57 GiB | 6,179.3 ms (2.46x) \| 33.12 GiB | 3.60 / 7.20 GiB |
| `cdwb_online_nested_u_ckpt_stream` *(1-pass, `rho=0.10`, no quality eval)* | 913.7 ms (1.96x / 2.16x) \| 31.05 GiB | 1,972.5 ms (2.63x) \| 31.60 GiB | 5,368.6 ms (2.84x) \| 33.96 GiB | 22.50 / 45.00 GiB |

At **64K Full-FT ($\rho = 0.20$)**, single-pass online CDWB achieves **2.35x** speedup (`6,477.5 ms` vs. `15,230.2 ms`) and lowers measured GPU peak allocation from `47.84` to `35.41 GiB` (**3.5x** lower estimated peak allocation above ~30.5 GiB static state: `~17.3` to `4.9 GiB`), at the cost of `45.00 GiB` pinned host staging (`27.00 GiB` with `recomp_o` at `2.15x`).

On **LoRA `r=32`** (~15.6 GiB static base + adapters) at **$\rho = 0.20$**, single-pass online CDWB achieves **1.36x** at `16K` against true best dense `dense_partial_ckpt_50_compiled` (`1,196.4` vs. `1,627.3 ms`; `1.53x` vs. `dense_full_ckpt_compiled`), **1.83x** at `32K` (`2,689.1` vs. `4,909.6 ms`), and **2.08x** at `64K` (`7,020.3` vs. `14,625.5 ms`), dropping measured GPU peak allocation from `56.16` to `22.89 GiB` (**2.45x** total GPU peak, **5.6x** lower estimated peak allocation above ~15.6 GiB static state: `~40.6` to `7.3 GiB`) while staging `45.00 GiB` in pinned host RAM (`27.00 GiB` with `recomp_o` at `1.93x` / `7,574.6 ms`). At $\rho = 0.10$ (no quality eval), online LoRA reaches `2.27x` (`6,443.8 ms`, `21.42 GiB` GPU, `45.00 GiB` host) and `2.36x` with `recomp_o` (`6,184.7 ms`, `20.90 GiB` GPU, `27.00 GiB` host). Pre-supplied masks at $\rho = 0.20$ reach `2.46x` Full-FT (`6,201.6 ms`) and `2.22x` LoRA (`6,579.8 ms`) with `7.20 GiB` host RAM; flat-`U` matches nested speed (`6,179.3 ms` Full-FT, `6,543.6 ms` LoRA).

---

## Real Multi-Turn Training (32K–64K `SWE-smith`) & 3-Seed SWE-bench

We trained on resolved multi-turn trajectories from `SWE-bench/SWE-smith-trajectories` (repo- and instance-disjoint splits, scattered assistant-only causal-shifted masks) and evaluated held-out NLL plus deterministic greedy generation (`tool_exact` = tool-name exact match, `loc@1` = file-localization Recall@1, `ast_valid` = Python AST validity).

### 3-Seed `<=12K` SWE-bench Gold-Patch SFT (`Qwen3-8B` LoRA, seeds `42, 43, 44`)

![SWE-bench Gold-Patch SFT Results](../assets/swebench_rft_results.png)

Our strongest quality comparison is the 3-seed replication on 240 gold patches (`mean_T = 9,740`, `4.91%` supervised) evaluated on 100 repo-disjoint `SWE-bench_Lite` PRs across 15 pinned-H100 runs (`rho = 0.20`):

- **Patch NLL & Edit-Line NLL:** CDWB recovers **80.3%** of dense's context-path Patch NLL gain over `prefix_stopgrad` (`0.6698` vs. `0.6688` dense / `0.6735` stopgrad; `cdwb - dense = +0.0009 [-0.0001, +0.0019]`), beating local `resnorm_global` (`12.4%`, `68/100` PRs) and `random_u` (`15.1%`, `69/100` PRs) on **3/3 seeds**. On Edit-Line NLL, CDWB retains a **`+0.0030 [+0.0002, +0.0060]`** gap to dense (`0.6738` vs. `0.6707` dense / `0.6758` stopgrad; `40.6%` context-path recovery), still outperforming `resnorm_global` (`0.6771`) and `random_u` (`0.6761`).
- **Speed & VRAM:** CDWB ran **1.47x faster** than `dense_full_ckpt` across 3 seeds (`8.44` vs. `12.41 min`; `1.52x` on seeds 43–44 with `expandable_segments:True`). Against `dense_partial_ckpt_50` (measured on seed 42; 33%-ckpt OOMed at step 12), the matched seed-42 comparison is **1.18x faster** (`643.53s / 544.48s`) with **2.82x less peak allocated VRAM** (`59.94` vs. `21.26 GiB`).

### 64K `SWE-smith` 4-Optimizer-Step Probe (`Qwen3-8B` LoRA `r=32`, `mean_T = 50,440`, `11.5%` assistant tokens)

To probe real 64K multi-turn training under a tight self-funded budget, we ran `16` train / `16` eval trajectories for `1` epoch with `grad_accum = 4`—that is **4 optimizer updates** (`seed 42`, `kv_storage = stream_cpu`), against eager `dense_full_ckpt`:

| Arm (`stream_cpu`, 4 opt steps, seed 42) | Asst NLL ↓ | Edit NLL ↓ | Asst Acc ↑ | Tool Name ↑ | Exact Action ↑ | `loc@1` ↑ | `ast_valid` ↑ | Wall (s) | Peak Alloc / Reserved (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_full_ckpt` | **0.2696** | **0.2219** | 92.21% | 8/32 (0.250) | 2/32 | 0.391 | 6/17 (0.353) | 201.2 (1.00x) | 50.64 / **52.36** |
| `cdwb_nested_cached_u_ckpt` (`rho=0.20`) | 0.2700 | 0.2221 | 92.19% | 9/32 (0.281) | 2/32 | 0.391 | 6/17 (0.353) | **108.2 (1.86x)** | **23.07** / 58.69 |
| `prefix_stopgrad_u_ckpt` (`U=S`) | 0.2895 | 0.2364 | **92.26%** | 6/32 (0.188) | 2/32 | 0.375 | 5/17 (0.294) | 75.4 (2.67x) | 24.76 / 41.58 |

What this 4-step probe shows—and what it does not:

- **NLL & loop speed:** CDWB cuts training-loop wall time by **1.86x** against eager `dense_full_ckpt` and stays within **`+0.00034` Assistant NLL** (`[+0.000004, +0.00068]` across `n = 16` held-out trajectories) of dense, closing **98.3%** of the `0.01984` Assistant NLL gap (`98.6%` of the `0.01452` Edit-Turn gap) between `prefix_stopgrad` and dense. Because assistant token accuracy is flat across arms (`92.21% / 92.19% / 92.26%`) and training ran for only 4 updates, this measures early-descent fidelity rather than converged long-horizon quality.
- **Downstream turns:** Tool-name exact match was **`9/32` vs. `8/32`** for dense (paired 95% CI **`[-3.25, +9.50]` pp**), exact full actions (including arguments) were **`2/32` vs. `2/32`**, localization Recall@1 was `0.391` for both, and AST validity was `6/17` for both—statistically indistinguishable at this sample size.
- **Allocated vs. reserved VRAM:** Peak **allocated** GPU memory fell from `50.64` to `23.07 GiB` (`~5.3x` lower above ~16.6 GiB static state), but peak **reserved** GPU memory was higher for CDWB (`58.69 GiB` vs. `52.36 GiB` for dense) due to PyTorch allocator fragmentation under variable-length active packing and staging. If you are sizing GPU capacity from `nvidia-smi`, plan around both numbers.

### 32K Full-FT (`Qwen3-4B`, `mean_T = 28,101`, `15.1%` assistant tokens)

Full-FT in BF16 at peak `lr = 2e-5` (linear warmup starting at `1e-5` on step 1) hit standard BF16 precision rounding: small AdamW updates fell below half a BF16 ULP (`~1.2e-4` at weight scale `~0.05`) and rounded back to the previous BF16 weight. We used `_FP32MasterAdamW` (FP32 master weights + BF16 first moment + FP32 second moment = `10 B/param`, chunked in 4M-element slices so even `lm_head` caps scratch at 64 MB).

Across `64` train / `32` eval trajectories (2 epochs, `32` optimizer steps, `kv_storage = resident_fp8`), CDWB (`rho = 0.207`, adding **`+5.6 percentage points`** of total token-layer slots above `|S| = 15.1%`, or **`+37%` relative to `|S|`**) ran **2.13x faster** than `dense_full_ckpt` (`249.2s` vs. `531.0s`; `prefix_stopgrad` took `202.8s`). It recovered **48.8%** of Assistant NLL (`0.2837` vs. `0.2790` dense / `0.2881` stopgrad; remaining gap to dense **`+0.00462 [+0.00330, +0.00594]`**), **47.3%** of Edit-Turn NLL (`0.2648` vs. `0.2610` / `0.2683`), and **50.0%** of `loc@1` (`0.367` vs. `0.398` / `0.336`, a 1-of-32-turn difference; `tool_exact` tied stopgrad at `0.438`, `ast_valid` was `1/16` for both CDWB and dense vs. `0/16` stopgrad). Under `resident_fp8`, CDWB used more GPU VRAM than dense (`73.73` vs. `65.42 GiB` peak allocated; `75.47` vs. `68.13 GiB` reserved); `stream_cpu` was not measured in this 32K Full-FT run.

### Where It Doesn't Help: `32K` LoRA (`Qwen3-8B`, `15.5%` assistant tokens)

On our 5-arm `32K` LoRA run (`96` train / `32` eval, 2 epochs, `mean_T = 28,265`, `15.5%` supervised across ~29 interleaved turns, `resident_fp8`), `prefix_stopgrad` and CDWB produced essentially identical Assistant NLL (`0.2388` vs. `0.2388`, and `0.2387` for eager `dense_full_ckpt`; `prefix_stopgrad - dense = +0.00014 [-0.00082, +0.00110]`). In this workload, buying the extra causal cone had no demonstrated Assistant NLL benefit, and `prefix_stopgrad` was faster and smaller than CDWB (**`404.4s` and `24.91 GiB`** allocated vs. **`454.1s` and `38.98 GiB`** for CDWB).

Two additional measurement details from that 5-arm run are worth highlighting:
- **Dense-vs-dense noise floor:** Two mathematically equivalent dense arms (`dense_compiled_fused` vs. eager `dense_full_ckpt`) differed by **`-0.0011 [-0.0014, -0.0008]`** Assistant NLL—larger than the `+0.00034` CDWB-to-dense gap in the 4-step 64K probe.
- **No speedup over our local `resnorm_global` proxy's training step:** Although CDWB finished in `454.1s` vs. `724.6s` total wall time for `resnorm_global` (`tokendrop_global_u_ckpt`), that entire difference came from our local proxy running a separate `285.5s` backbone norm pass; on `fwd_bwd_opt` time alone, `resnorm_global` was `438.6s` vs. `453.6s` for CDWB. CDWB still beat `dense_full_ckpt` (`1,023.0s`, **2.25x**) and `dense_compiled_fused` (`799.9s`, **1.76x**), but where `prefix_stopgrad` already matches dense, `prefix_stopgrad` is simpler and faster.

---

## Basic Drop-In API (Pure vLLM Export)

CDWB adds **zero modules, parameters, or buffers** to your model, bypasses itself under `torch.no_grad()` / `model.generate()`, and exports standard HuggingFace weights for vLLM or SGLang:

```python
from cdwb import CDWBConfig, enable_cdwb, disable_cdwb

# Note: default CDWBConfig() uses kv_storage="resident_fp8" and runs a
# separate no_grad selection pass before the training forward pass.
model = enable_cdwb(model, CDWBConfig(budget_ratio=0.20))
loss = model(input_ids=input_ids, labels=labels).loss
loss.backward()

# Export a standard dense checkpoint for vLLM / SGLang:
disable_cdwb(model)
model.save_pretrained("./exported-dense-model")
```

To reproduce the **single-pass online streaming** mode benchmarked at 32K–64K (no separate selection pass, async pinned-host staging, and chunked forward MLP + selective linear CE), use `CDWBPackedContext` with `online_select_ratio` and `kv_storage="stream_cpu"` directly (as in `scripts/benchmark_kernels.py`):

```python
from cdwb.hf_patch import CDWBPackedContext
from cdwb.packed_ops import cdwb_selective_ce_loss

with CDWBPackedContext(
    model,
    pos_s=supervised_positions,       # 1D LongTensor of causal-shifted loss positions
    kv_storage="stream_cpu",          # async pinned-host staging
    u_checkpointing=True,             # active-only backward recomputation
    online_select_ratio=0.20,         # single-pass 1-hop harvest + nested cone at layer L-1
    online_nested=True,
    fwd_chunk_size=8192,              # cap 32K-64K forward MLP peak VRAM
    recompute_o_active=False,         # set True to cut 64K pinned host RAM 45 -> 27 GiB
):
    h = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
    loss = cdwb_selective_ce_loss(
        h, model.lm_head.weight, targets, supervised_positions, chunk_size=1024
    )
    loss.backward()
```

CDWB supports Qwen2, Qwen3 (with QK-Norm), Llama-3, and Mistral for Full-FT and LoRA (`cdwb.lora` or HuggingFace `peft`), and ships with `wrap_hf_trainer` / `CDWBTrainerMixin` for HF `Trainer` / TRL `SFTTrainer` plus `CDWBRLHook` for GRPO/PPO/verl policy updates (`harvest_during_scoring_pass` harvests 1-hop scores during an existing scoring forward pass).

---

## What's Next

All of v0.2.0—588 local tests, 181/181 pinned-H100 parity tests, 16K–64K scaling sweeps, 3-seed SWE-bench replication, and 32K–64K `SWE-smith` runs—was built on `$73.86` of self-funded Modal H100 compute, with every raw JSON archived in `results/modal_verified/`.

Key next milestones:

1. **Long-horizon SFT and end-to-end RLVR (vLLM + GRPO):** Moving past the 4-step 64K probe into multi-hundred-step SFT and GRPO with live vLLM rollouts.
2. **Stronger systems & sparse baselines:** Benchmarking against FlashAttention-3, Liger fused linear CE / tokenwise kernels, matched dense host-activation offload, an $S$-plus-local-window selector, and direct implementations of TokenSeek / LazyFlash.
3. **Cross-architecture scaling and containerized SWE-bench Verified `% Resolved`:** Validating on **Llama-3** (8B/70B) and **14B–32B** models with multi-seed 64K runs and full Docker unit-test execution.

Code, kernels, and raw H100 JSON logs are live at [github.com/tf9926/cdwb](https://github.com/tf9926/cdwb).
