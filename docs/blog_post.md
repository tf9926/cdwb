# Which Prompt Tokens Need a Backward Pass?

Our SWE-bench fine-tuning examples averaged 9,740 tokens, and roughly one token in twenty belonged to the code patch. Most tokens came from BM25-retrieved files and the issue text that never entered the loss. Dense training still backpropagates through the whole sequence, and it gets worse with length: on an 80 GB H100, uncheckpointed Qwen3-8B is already out of memory at 16K, and even compiled 50%-layer checkpointing dies at 32K, leaving full-layer checkpointing as the fastest dense setup we tested at 32K and 64K.

We tried the cheapest training loop we could think of: let Qwen3-8B (LoRA, r=32) read the whole example in the forward pass, then cut gradients everywhere except the positions predicting the patch. Across three training seeds on 240 SWE-bench gold patches (evaluated on 100 repo-disjoint Lite PRs), training dropped from 12.41 minutes to 5.35 minutes. Held-out patch negative log-likelihood (NLL, lower is better) got worse by 0.0047 (from 0.6688 to 0.6735), and edit-line NLL got worse by 0.0051.

Could we buy that loss back by differentiating through a small slice of the prompt?

## Random and residual-norm heuristics barely helped

We tested two simple selectors that bring total active tokens to 20% of the sequence while keeping all supervised positions active: uniform random extra context (a local TokenTune-style stand-in) and keeping the context tokens with the largest forward residual updates (a local residual-norm stand-in, without TokenDrop's cumulative/lazy scheduling).

Across the same three SWE-bench seeds, random extra context recovered 15.1% of the 0.0047 patch-NLL gap between stop-grad and dense training, and residual-norm top-k recovered 12.4%. Neither was statistically separable from detaching the entire prompt on patch NLL, and both had slightly worse mean edit-line NLL than stop-grad.

Our guess is that when only 5% of tokens carry loss, generic forward salience has no way to tell whether a loud token in a file dump actually influenced the patch. A token can trigger a big hidden-state update because it sits in an unusual file header or stack trace that the patch never touches.

## Following attention backward

At each layer, the transformer already computes attention weights from the patch-predicting positions $S$ to every earlier token. In [CDWB (Causal Decision-Window Backprop)](https://github.com/tf9926/cdwb), we leave the forward pass dense and add up how much 1-hop attention mass the positions in $S$ place on each earlier token at each layer.

There is a structural constraint. Suppose position 400 is active at layer 20. The residual connection can carry its gradient straight back to position 400 at layer 19, even if layer 19's selector tried to drop it. In our A100 gradient-fidelity diagnostics on Qwen3-4B, bottom-up or unconstrained masks leaked gradients of 0.10 to 0.43 max norm onto tokens they tried to drop.

So we choose the active sets from the top down. Once a position enters the active set, it stays active in every layer below:

$$S \subseteq U_{L-1} \subseteq U_{L-2} \subseteq \dots \subseteq U_0 \subseteq \{0, \dots, T-1\}$$

We budget 20% of token-layer slots on average across layers ($\rho = 0.20$). Because keys and values outside $U_\ell$ are detached and $U_{\ell+1} \subseteq U_\ell$, every dropped token gets an exact 0.0 hidden-state gradient. This is a biased estimator: dropped tokens receive zero gradient with no importance-sampling rescaling, so everything rides on attention picking the right context. What support isolation buys is the right to skip backward norms, QKV projections, and SwiGLU MLPs on the other 80% of tokens.

On the three-seed SWE-bench benchmark at $\rho = 0.20$ (with masks cached from epoch 0), CDWB closed 80.3% of the 0.0047 patch-NLL gap (0.6698 vs. 0.6688 dense and 0.6735 stop-grad) and beat both local proxies on all three seeds, in 8.44 minutes versus 12.41 for dense and 5.35 for stop-grad. On edited lines the estimate was weaker: 40.6% gap closure, with a +0.0030 remaining gap to dense and a paired interval against stop-grad that crosses zero. On seed 42, checkpointing half the dense layers (59.9 GiB peak) narrows CDWB's speedup to 1.18x.

![SWE-bench 3-seed Patch NLL and wall time](../assets/swebench_3seed_h100.png)

## Making it fast at 32K and 64K

Running a separate forward pass just to harvest attention scores gives back most of the speedup (on the original uncached SWE-bench run, forward+backward+optimizer was 1.95x faster, while total loop time was only 1.21x). To avoid a second forward pass, a tiled Triton kernel computes the incoming 1-hop attention mass from $S$ during the training forward pass itself, reusing attention's log-sum-exp normalizer.

That creates a memory trade-off. Because the nested cone is not finalized until layer $L - 1$ finishes, we cannot discard inactive hidden states on the fly during forward. At 64K, single-pass online mode stages 45.0 GiB of full-length activations in pinned host RAM (22.5 GiB at 32K, or 13.5 / 27.0 GiB if we recompute active attention outputs in backward). During backward, we asynchronously fetch each layer's staged tensors back onto the GPU and gather the active rows there. Active queries in $U_{\ell+1}$ still read full causal keys and values for `dQ`, while a rectangular Triton kernel computes `dK` and `dV` only over active query-key pairs $(U_{\ell+1} \times U_\ell)$. Both dense and CDWB use selective chunked cross-entropy over supervised positions only.

![H100 16K to 64K full fine-tuning scaling](../assets/scaling_32k_64k_fullft_h100.png)

Below are median step times over 4 iterations (batch size 1, synthetic inputs with 8% supervised positions, Qwen3-8B BF16, forward+backward without optimizer steps) on one H100 80 GB. Dense is the fastest configuration we tested that fits: compiled 50%-layer checkpointing at 16K, and compiled full-layer checkpointing at 32K and 64K (where 50%-layer checkpointing OOMs).

| Setup | Best dense (compiled) | CDWB (online streaming, $\rho = 0.20$) | Speedup |
|---|---|---|---:|
| Full FT, 16K | 1.79 s, 63.6 GiB GPU | 1.08 s, 31.1 GiB GPU + 11.3 GiB host | 1.66x |
| Full FT, 32K | 5.18 s, 36.0 GiB GPU | 2.48 s, 32.2 GiB GPU + 22.5 GiB host | 2.09x |
| Full FT, 64K | 15.23 s, 47.8 GiB GPU | 6.48 s, 35.4 GiB GPU + 45.0 GiB host | 2.35x |
| LoRA r=32, 16K | 1.63 s, 58.5 GiB GPU | 1.20 s, 18.2 GiB GPU + 11.3 GiB host | 1.36x |
| LoRA r=32, 32K | 4.91 s, 35.9 GiB GPU | 2.69 s, 19.4 GiB GPU + 22.5 GiB host | 1.83x |
| LoRA r=32, 64K | 14.63 s, 56.2 GiB GPU | 7.02 s, 22.9 GiB GPU + 45.0 GiB host | 2.08x |

Adding AdamW with FP32 master weights for 8B parameters does not fit alongside full-FT weights and gradients on one 80 GB card. Also, with supplied synthetic masks at 64K (which drop host staging to 7.2 GiB), a flat 20% active set runs as fast as the nested cone (6.18 s vs. 6.20 s), so nesting costs nothing in speed; whether it helps quality rests on a single seed (-0.0011 patch NLL, CI touching zero).

## Real multi-turn trajectories

Synthetic timing sweeps tell you whether the kernels work, not whether the method is worth using on real agent transcripts. We ran three single-seed experiments on multi-turn trajectories from SWE-smith (eager fully checkpointed dense as the shared reference, plus a compiled dense arm on 32K LoRA):

| Run (SWE-smith, seed 42) | Wall: dense / CDWB / stop-grad | Assistant NLL: dense / CDWB / stop-grad | Peak GPU alloc: dense / CDWB / stop-grad |
|---|---|---|---|
| 32K LoRA, Qwen3-8B (96 train, 15.5% loss) | 1023 / 454 / 404 s *(800 s compiled)* | 0.2387 / 0.2388 / 0.2388 *(0.2376 compiled)* | 33.8 / 39.0 / 24.9 GiB |
| 32K full FT, Qwen3-4B (64 train, 15.1% loss) | 531 / 249 / 203 s | 0.2790 / 0.2837 / 0.2881 | 65.4 / 73.7 / 62.2 GiB |
| 64K LoRA, Qwen3-8B (16 train, 4 steps, 11.5% loss) | 201 / 108 / 75 s | 0.2696 / 0.2700 / 0.2895 | 50.6 / 23.1 / 24.8 GiB |

On our 32K LoRA transcripts, we would just use stop-grad. Dense (eager), CDWB, and stop-grad all landed at 0.2387 to 0.2388 assistant NLL, while stop-grad finished in 404 s and used 24.9 GiB versus 454 s and 39.0 GiB for CDWB. Also, our two mathematically identical dense arms (compiled vs. eager) differed by 0.0011 assistant NLL, which is larger than several of the small NLL differences we report.

On 32K full fine-tuning with Qwen3-4B, the choice was harder. Adding 5.6 percentage points of token-layer slots above the supervised set (20.7% total) ran 2.13x faster than dense and closed 48.8% of the assistant-NLL gap between stop-grad and dense (47.3% on edit turns), while keeping inactive KV in FP8 on GPU meant CDWB peaked higher in GPU memory than dense (73.7 vs. 65.4 GiB).

One practical debugging aside from that 32K full-FT run: naive BF16 AdamW at peak lr = 2e-5 (1e-5 on warmup step 1) failed our first-step weight-movement check because updates fell below half a BF16 ULP and rounded straight back to the previous weight. Switching to FP32 master weights with a BF16 first moment and FP32 second moment (10 bytes per parameter) fixed it.

At 64K (length bucket up to 65,536; mean 50.4K tokens, 16 trajectories, 4 optimizer updates, CPU KV streaming), CDWB ran 1.86x faster than eager dense, landed 0.00034 higher in assistant NLL (0.2700 vs. 0.2696 dense and 0.2895 stop-grad), and cut peak allocated GPU memory from 50.6 to 23.1 GiB. Peak reserved GPU memory was still higher for CDWB (58.7 vs. 52.4 GiB), so size capacity around both counters.

## Trying it and what we still don't know

The basic wrapper in [github.com/tf9926/cdwb](https://github.com/tf9926/cdwb) runs a separate no-grad selection pass and keeps inactive KV in FP8 on GPU (it preserves standard HuggingFace checkpoints for full FT, and standard LoRA adapters that merge cleanly for vLLM/SGLang):

```python
from cdwb import CDWBConfig, enable_cdwb, disable_cdwb

model = enable_cdwb(model, CDWBConfig(budget_ratio=0.20))

# Batch size 1, unpadded; set ignored positions in labels to -100.
optimizer.zero_grad(set_to_none=True)
loss = model(input_ids=input_ids, labels=labels).loss
loss.backward()
optimizer.step()

disable_cdwb(model)
```

For the single-pass 32K and 64K streaming context, HuggingFace Trainer/TRL wrappers, or the GRPO policy-backward hook, see the [API guide](dropin_api.md). Full benchmark tables, paired 95% CIs, gradient-fidelity diagnostics (A100), three SWE-bench control arms that landed on H200, and related-work comparisons (TokenTune, TokenDrop, TokenSeek, LazyFlash) are in [docs/benchmarks.md](benchmarks.md), raw JSONs live in [results/modal_verified](../results/modal_verified), and the full write-up is in [paper/main.tex](../paper/main.tex).

After four updates at 64K, both dense and CDWB got 2 of 32 held-out actions exactly right. The open question is whether that loss gap turns into pass@1 gains after a few hundred updates: does CDWB solve more held-out SWE-bench issues on the first try than stop-grad?
