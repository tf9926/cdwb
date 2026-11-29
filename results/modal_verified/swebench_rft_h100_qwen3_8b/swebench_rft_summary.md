# SWE-bench Gold-Patch SFT (<=12K LoRA: CDWB Nested Cone vs Dense / Global ResNorm Proxy / Random-U)

- **Verdict:** `PASS` (all preconditions hold and every criterion passed)
- **Model:** `Qwen/Qwen3-8B` (LoRA r=32, alpha=64.0, lr=0.0001, epochs=2, grad_accum=4, max_seq_len=12288, target_ratio=0.2)
- **Datasets:** train=`princeton-nlp/SWE-bench_bm25_13K` (n=240) -> held-out eval=`princeton-nlp/SWE-bench_Lite_bm25_13K` (n=100 PRs across 12 repos)
- **Provenance:** identical SHA-256 `initial_signature` (`083938cb14e0be89...`), identical `eval_instance_ids` & `pre_eval` verified across 4 containers.

## Held-Out Performance & End-to-End Efficiency

| Arm | Active Ratio | Patch NLL ↓ | Patch PPL ↓ | Edit-Line NLL ↓ | Patch Acc ↑ | Edit Acc ↑ | Wall (min) | E2E Speedup | Fwd/Bwd Speedup | Peak VRAM (GiB) | MaxInactG |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pre_eval` | — | 0.9322 | 2.54 | 0.8601 | 80.36% | 82.11% | — | — | — | — | — |
| `dense_full_ckpt` | 1.000 | 0.6681 | 1.95 | 0.6698 | 83.00% | 82.94% | 12.37 | 1.00x | 1.00x | 23.09 | — |
| `cdwb_nested_u_ckpt` | 0.200 | 0.6691 | 1.95 | 0.6725 | 82.86% | 83.00% | 10.25 | 1.21x | 1.95x | 21.26 | 0.0e+00 |
| `tokendrop_global_u_ckpt` | 0.200 | 0.6722 | 1.96 | 0.6768 | 82.82% | 82.79% | 9.49 | 1.30x | 2.08x | 21.26 | 0.0e+00 |
| `random_u_u_ckpt` | 0.200 | 0.6731 | 1.96 | 0.6774 | 82.76% | 82.70% | 6.04 | 2.05x | 2.06x | 21.25 | 0.0e+00 |

## Paired Arm Comparisons (95% Conservative Bootstrap/t Envelope CIs over Held-Out PRs)

| Comparison (A - B) | Patch NLL Δ (↓ better) | Edit-Line NLL Δ (↓ better) | Patch Acc Δ (↑ better) | Edit-Line Acc Δ (↑ better) | Patch NLL Wins |
|---|---:|---:|---:|---:|---:|
| `cdwb_nested_u_ckpt_minus_dense_full_ckpt` | +0.0011 [-0.0002, +0.0024] | +0.0026 [-0.0008, +0.0062] | -0.136pp [-0.245, -0.026] | +0.05pp [-0.18, +0.30] | 43/100 |
| `cdwb_nested_u_ckpt_minus_tokendrop_global_u_ckpt` | -0.0030 [-0.0049, -0.0012] | -0.0043 [-0.0076, -0.0011] | +0.039pp [-0.095, +0.170] | +0.21pp [-0.22, +0.66] | 58/100 |
| `cdwb_nested_u_ckpt_minus_random_u_u_ckpt` | -0.0040 [-0.0061, -0.0019] | -0.0050 [-0.0080, -0.0019] | +0.106pp [-0.050, +0.262] | +0.30pp [-0.22, +0.84] | 63/100 |
| `tokendrop_global_u_ckpt_minus_dense_full_ckpt` | +0.0041 [+0.0021, +0.0062] | +0.0069 [+0.0026, +0.0113] | -0.174pp [-0.320, -0.029] | -0.16pp [-0.57, +0.26] | 34/100 |
| `random_u_u_ckpt_minus_dense_full_ckpt` | +0.0051 [+0.0029, +0.0073] | +0.0076 [+0.0032, +0.0122] | -0.241pp [-0.404, -0.083] | -0.24pp [-0.75, +0.26] | 35/100 |
| `tokendrop_global_u_ckpt_minus_random_u_u_ckpt` | -0.0010 [-0.0021, +0.0002] | -0.0007 [-0.0030, +0.0017] | +0.067pp [-0.038, +0.173] | +0.09pp [-0.19, +0.38] | 52/100 |

## Gate Verdict

```text
=== SWE-bench Gold-Patch SFT (<=12K LoRA: CDWB Nested Cone vs Dense / Global ResNorm Proxy / Random-U): PASS ===
Reason: all preconditions hold and every criterion passed
Preconditions:
  [ok] all trainable parameters are float32 -- dense_full_ckpt=True, cdwb_nested_u_ckpt=True, tokendrop_global_u_ckpt=True, random_u_u_ckpt=True
  [ok] all arms started from identical weights (SHA-256 initial_signature) -- verified identical SHA-256 signature (083938cb14e0be89...) across 4 arm(s)
  [ok] optimizer moved trainable weights on step 1 (>= 0.5) -- dense_full_ckpt=1.000, cdwb_nested_u_ckpt=1.000, tokendrop_global_u_ckpt=1.000, random_u_u_ckpt=1.000
  [ok] exact detach isolation on all sparse arms (max_inactive_hidden_grad <= 0) -- cdwb_nested_u_ckpt=0.00e+00, tokendrop_global_u_ckpt=0.00e+00, random_u_u_ckpt=0.00e+00
  [ok] all sparse arms matched to target active ratio rho=0.2 (tol=0.015) -- cdwb_nested_u_ckpt=0.2000, tokendrop_global_u_ckpt=0.2000, random_u_u_ckpt=0.2000
  [ok] dense_full_ckpt significantly improved held-out Patch NLL over pre_eval (95% CI < 0) -- paired diff -0.2642 [-0.2806, -0.2477] (pre 0.9322 -> dense 0.6681, n=100)
Criteria:
  [PASS] cdwb_nested_u_ckpt beats tokendrop_global_u_ckpt on held-out Patch NLL (lower is better): value=-0.003039, 95% CI [-0.004854, -0.001223], threshold=0 -- paired diff -0.0030 [-0.0049, -0.0012] (cdwb 0.6691 vs tokendrop_global_u_ckpt 0.6722, wins 58/100)
  [PASS] cdwb_nested_u_ckpt beats tokendrop_global_u_ckpt on held-out Edit-Line NLL (lower is better): value=-0.004291, 95% CI [-0.007567, -0.001091], threshold=0 -- paired diff -0.0043 [-0.0076, -0.0011] (cdwb 0.6725 vs tokendrop_global_u_ckpt 0.6768, wins 62/100)
  [PASS] cdwb_nested_u_ckpt beats random_u_u_ckpt on held-out Patch NLL (lower is better): value=-0.004017, 95% CI [-0.006086, -0.001948], threshold=0 -- paired diff -0.0040 [-0.0061, -0.0019] (cdwb 0.6691 vs random_u_u_ckpt 0.6731, wins 63/100)
  [PASS] cdwb_nested_u_ckpt beats random_u_u_ckpt on held-out Edit-Line NLL (lower is better): value=-0.004958, 95% CI [-0.008038, -0.001936], threshold=0 -- paired diff -0.0050 [-0.0080, -0.0019] (cdwb 0.6725 vs random_u_u_ckpt 0.6774, wins 67/100)
Notes:
  - Comparison vs dense_full_ckpt (cdwb_nested_u_ckpt - dense_full_ckpt): Patch NLL +0.0011 [-0.0002, +0.0024] (99.6% of dense gain recovered); Edit-Line NLL +0.0026 [-0.0008, +0.0062] (98.6% recovered); Patch Acc -0.136pp [-0.245, -0.026]; Edit-Line Acc +0.05pp [-0.18, +0.30].
  - End-to-end efficiency (cdwb_nested_u_ckpt vs dense_full_ckpt): 1.21x wall-clock speedup (1.95x fwd+bwd+opt, selection=38.0% of wall time, VRAM 21.26 GiB (+1873 MiB saved vs dense)).
  - Held-out evaluation covers 100 real SWE-bench PRs across 12 repo(s).
Status rule: any failed (or unchecked) precondition -> INCONCLUSIVE; else any FAIL criterion -> FAIL; else any INCONCLUSIVE criterion -> INCONCLUSIVE; else PASS (a verdict with no criteria is INCONCLUSIVE, never PASS).
```
