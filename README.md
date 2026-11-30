# CDWB

CDWB (Causal Decision-Window Backprop) speeds up long-context LLM fine-tuning when only a small fraction of tokens contribute to the loss, such as a code patch after a long prompt or assistant turns in an agent trajectory. It runs the transformer forward pass densely on every token, then uses attention from the supervised positions to pick a budgeted, nested subset of context tokens per layer that receive gradients in backward. CDWB preserves the model's checkpoint format: full fine-tuning exports directly as a standard dense HuggingFace checkpoint for vLLM or SGLang, and LoRA weights export once adapters are merged.

On one H100 80 GB, a synthetic 64K-token Qwen3-8B forward+backward step at rho = 0.20 (20% of tokens receive gradients, averaged over layers) drops from 15.23 s with compiled, fully checkpointed dense training to 6.48 s for full fine-tuning, and from 14.63 s to 7.02 s for LoRA r=32. Gradients are biased, and single-pass online mode stages 22.5 to 45.0 GiB of activations in pinned host RAM.

![H100 16K to 64K full fine-tuning scaling](assets/scaling_32k_64k_fullft_h100.png)

## Quickstart

Python >= 3.10, PyTorch >= 2.5, Transformers >= 4.51. Benchmarked on Qwen3; Qwen2, Llama-3, and Mistral (with sliding-window attention and attention dropout disabled) use the same patch path for full fine-tuning and LoRA (`cdwb.lora` or `peft`).

```bash
git clone https://github.com/tf9926/cdwb.git
cd cdwb
uv venv && source .venv/bin/activate
uv pip install -e .
```

```python
from cdwb import CDWBConfig, enable_cdwb, disable_cdwb

model = enable_cdwb(model, CDWBConfig(budget_ratio=0.20))

# Expects one unpadded sequence (batch size 1); set ignored positions to -100.
# Falls back to dense below 2,048 tokens or above 45% supervised tokens.
optimizer.zero_grad(set_to_none=True)
loss = model(input_ids=input_ids, labels=labels).loss
loss.backward()
optimizer.step()

disable_cdwb(model)  # restores the standard Hugging Face forward pass
```

For vLLM or SGLang, follow the [dense export examples for full fine-tuning, PEFT, and native LoRA](docs/dropin_api.md#exporting-a-standalone-checkpoint).

The default wrapper runs a separate `no_grad` pass to select tokens and keeps inactive KV in FP8 on GPU. The synthetic 32K and 64K step-time benchmarks use the single-pass streaming context: see [Single-pass training at 32K-64K](docs/dropin_api.md#single-pass-training-at-32k-64k).

## Benchmarks

All runs below are on one NVIDIA H100 80 GB (79.19 GiB) at rho = 0.20. Raw JSON logs are in [results/modal_verified](results/modal_verified).

### Step time

Qwen3-8B in BF16, batch size 1, synthetic inputs with 8% supervised positions, median of 4 timed forward+backward iterations without optimizer steps. Dense uses per-layer `torch.compile`, full activation checkpointing, and chunked cross-entropy over supervised positions only. This was the fastest dense setup tested that fit at 32K and 64K, since 50%-checkpointed dense OOMs at both lengths. Memory columns show peak allocated GPU memory plus pinned host staging.

| Setup | Dense (compiled full ckpt) | CDWB (online `stream_cpu`) | Speedup |
|---|---|---|---:|
| Full FT, 32K | 5.18 s, 36.0 GiB | 2.48 s, 32.2 + 22.5 GiB host | 2.09x |
| Full FT, 64K | 15.23 s, 47.8 GiB | 6.48 s, 35.4 + 45.0 GiB host | 2.35x |
| LoRA r=32, 32K | 4.91 s, 35.9 GiB | 2.69 s, 19.4 + 22.5 GiB host | 1.83x |
| LoRA r=32, 64K | 14.63 s, 56.2 GiB | 7.02 s, 22.9 + 45.0 GiB host | 2.08x |

AdamW with FP32 master weights for 8B parameters does not fit next to full-FT weights and gradients on a single 80 GB H100. Giving compiled dense training pinned CPU activation offload (75%, 50%, or 0% checkpointing, excluding parameters) was slower than GPU full-layer checkpointing at every length: at 64K, full FT slowed from 15.23 s to 21.34–34.99 s (92.7–305.8 GiB host) and LoRA from 14.63 s to 17.44–23.35 s, because PCIe traffic costs more than H100 recomputation.

### Held-out loss

SWE-bench gold-patch SFT on Qwen3-8B LoRA, contexts up to 12K (4.9% supervised), trained on 240 PRs and evaluated on 100 repo-disjoint Lite PRs, averaged over 3 training seeds:

| Backward pass | Patch NLL | Edit-line NLL | Wall (min) | Peak GPU |
|---|---:|---:|---:|---:|
| Dense (full ckpt) | 0.6688 | 0.6707 | 12.41 | 23.1 GiB |
| CDWB (epoch-0 cached) | 0.6698 | 0.6738 | 8.44 | 21.2 GiB |
| Head+tail window (50/50) | 0.6710 | 0.6740 | 5.66 | 21.2 GiB |
| Local window (recency) | 0.6717 | 0.6751 | 5.79 | 21.2 GiB |
| Random extra context (local proxy) | 0.6728 | 0.6761 | 6.06 | 21.2 GiB |
| Residual-norm top-k (local proxy) | 0.6730 | 0.6771 | 9.53 | 21.2 GiB |
| Loss tokens only | 0.6735 | 0.6758 | 5.35 | 20.7 GiB |

CDWB closes 80.3% of the held-out patch-NLL gap (0.0047 NLL total) between "loss tokens only" and dense, beating head+tail window (54.8%, paired 95% CI [-0.0023, -0.0002]), local recency window (39.0%), random extra context (15.1%), and our residual-norm stand-in (12.4%) on 3/3 seeds (random and residual-norm are local proxies on CDWB's runtime, not the published TokenTune or TokenDrop implementations). On edit lines, CDWB trails fully checkpointed dense by +0.0030 NLL (40.6% gap closure) and is statistically tied with head+tail window (0.6740 in 5.66 min with no selection pass). On seed 42, checkpointing half the dense layers (59.9 GiB peak) narrows CDWB's speedup to 1.18x.

SWE-smith multi-turn trajectories, one seed per row, compared against eager fully checkpointed dense:

| Run | Wall: dense / CDWB / loss-only | Assistant NLL: dense / CDWB / loss-only |
|---|---|---|
| 32K full FT, Qwen3-4B (64 train, 15.1% loss) | 531 / 249 / 203 s | 0.2790 / 0.2837 / 0.2881 |
| 64K LoRA, Qwen3-8B (16 train, 4 opt steps, 11.5% loss) | 201 / 108 / 75 s | 0.2696 / 0.2700 / 0.2895 |
| 32K LoRA, Qwen3-8B (96 train, 15.5% loss) | 1023 / 454 / 404 s | 0.2387 / 0.2388 / 0.2388 |

In the 32K LoRA run, a compiled dense arm also ran in 800 s at 0.2376 assistant NLL (1.76x for CDWB), while loss-tokens-only matched CDWB's 0.2388 NLL in 404 s and 24.9 GiB (vs. 454 s and 39.0 GiB). For that kind of workload, try stopping gradients on the context first.

## Caveats

- In the 32K full-FT SWE-smith run, CDWB kept KV in FP8 on GPU and used more GPU memory than dense (73.7 vs. 65.4 GiB peak allocated).
- In the 64K LoRA probe (`stream_cpu`), peak allocated GPU memory fell from 50.6 to 23.1 GiB, but peak reserved GPU memory was higher for CDWB (58.7 vs. 52.4 GiB), and both CDWB and dense produced 2/32 exact actions after 4 optimizer updates.
- Dropped context tokens receive exact zero gradient without importance-sampling rescaling, so parameter gradients are biased.
- No head-to-head benchmarks yet against FlashAttention-3, Liger Kernel, TokenSeek, or LazyFlash, and our dense CPU offload baseline uses a default-stream per-node hook rather than a custom multi-stream prefetch ring. We have not measured Docker SWE-bench resolve rate.

## More

- [Full benchmark tables, CIs, ablations, and Modal commands](docs/benchmarks.md)
- [Drop-in API, Trainer/TRL, and RL hooks](docs/dropin_api.md)
- [Engineering write-up](docs/blog_post.md) and [preprint source](paper/main.tex) ([Overleaf/arXiv zip](paper/cdwb_arxiv_upload.zip))

```bash
pytest                                  # CPU suite (needs `.[dev]`; CUDA/Triton parity runs on GPU)
python scripts/verify_readme_tables.py  # recomputes SWE-bench CIs and checks provenance (~3s)
```

Apache-2.0. See [LICENSE](LICENSE).
