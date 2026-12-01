# CDWB Drop-In Python API & Ecosystem Integrations

Causal Decision-Window Backprop (CDWB) keeps the forward pass 100% dense and restricts backward activation storage and gradient flow to a top-down nested causal cone $S \subseteq U_{L-1} \subseteq \dots \subseteq U_0$ driven by attention mass from supervised tokens $S$.

CDWB preserves the checkpoint format of the model it wraps. Full fine-tuning produces dense Hugging Face weights. A standalone dense LoRA export includes the learned adapter updates merged into the base weights.

---

## 3-Line Quickstart

```python
from cdwb import CDWBConfig, enable_cdwb, disable_cdwb

model = enable_cdwb(model, CDWBConfig(budget_ratio=0.20))
loss = model(input_ids=input_ids, labels=labels).loss
loss.backward()
```

CDWB automatically bypasses itself during `torch.no_grad()`, `model.generate()`, and KV-cached decoding.

---

## Exporting a standalone checkpoint

After the final optimizer step, choose the block for your training mode. Each block produces a dense `transformers` model. The LoRA examples assume ordinary floating-point decoder projections and finalize the model in place. Save a separate adapter checkpoint first if you plan to resume adapter training.

> **BF16 LoRA merge precision caveat:** When training FP32 LoRA adapters on a BF16 base model, merging directly into BF16 base weights (even via `(base.float() + delta).to(bfloat16)`) can round away small updates below BF16's half-ULP (~1.2e-4 at weight scale ~0.05). For zero merge loss, either serve adapters unmerged natively (`vllm serve ... --enable-lora` / SGLang `--enable-lora`), export merged weights in `torch.float16` (8x finer half-ULP) or `torch.float32`, or run an adapter-vs-merged logit parity check via `merge_and_detach_lora(..., verify_sample_input=sample_ids)`.

**Full fine-tuning** *(note: BF16 Full-FT requires FP32 master weights such as `_FP32MasterAdamW`)*

```python
from cdwb import disable_cdwb

disable_cdwb(model)
dense_model = model
```

**PEFT LoRA** with one trained, active adapter

```python
from cdwb import disable_cdwb

disable_cdwb(model)
# Prefer unmerged adapter serving (--enable-lora) or FP16/FP32 merge if BF16 deltas are small.
dense_model = model.merge_and_unload(safe_merge=True)
```

**Native LoRA** from `cdwb.lora.attach_lora` with its default projection targets

```python
import torch
from cdwb import disable_cdwb
from cdwb.lora import merge_and_detach_lora

disable_cdwb(model)
report = merge_and_detach_lora(
    model,
    target_dtype=torch.float16,       # or torch.float32; None keeps base dtype & warns on BF16 truncation
    verify_sample_input=sample_ids,   # optional: returns max_logit_diff
)
dense_model = model
```

Save the merged or fully fine-tuned model and its tokenizer to a fresh directory. The exported model loads through the standard Transformers API.

```python
from transformers import AutoModelForCausalLM

export_dir = "./exported-dense-model"
dense_model.save_pretrained(export_dir)
tokenizer.save_pretrained(export_dir)
reloaded = AutoModelForCausalLM.from_pretrained(export_dir, torch_dtype="auto")
```

---

## Supported Architectures & Training Modes

- **Decoder-only CausalLMs:** Qwen2, Qwen3 (with QK-Norm), Llama (Llama-3), and Mistral (with `sliding_window=None` and `attention_dropout=0.0`).
- **Full Fine-Tuning (Full-FT):** All base parameters with `requires_grad=True`.
- **LoRA:** Works transparently with both `cdwb.lora.attach_lora` and HuggingFace `peft` (`PeftModelForCausalLM`). Call `inspect_model_for_cdwb(model)` to verify architecture compatibility and inspect detected adapter mode.

```python
from cdwb import CDWBConfig, cdwb_context, inspect_model_for_cdwb

info = inspect_model_for_cdwb(model)
print(info.model_type, info.num_layers, info.adapter_mode)

with cdwb_context(model, CDWBConfig(budget_ratio=0.15, cache_masks=True)):
    for batch in dataloader:
        optimizer.zero_grad(set_to_none=True)
        out = model(input_ids=batch["input_ids"], labels=batch["labels"])
        out.loss.backward()
        optimizer.step()
```

### Key `CDWBConfig` Defaults & Automatic Dense Fallback

| Knob | Default | Behavior |
|---|---:|---|
| `budget_ratio` | `0.20` | Target mean active-token fraction $\rho = \frac{1}{L}\sum_\ell |U_\ell|/T$. |
| `selector` | `"attention"` | Selection strategy: `"attention"` (1-hop attention mass), `"head_tail"` (zero-pass 50/50 head+tail window), `"local"` (zero-pass recency window), or `"stopgrad"` (`U = S`). |
| `online_select` | `False` | When `True` (with `selector="attention"` and `ckpt_active=True`), harvests 1-hop attention mass in a single forward pass (`online_select_ratio`) instead of two-pass selection. |
| `nested` | `True` | Allocates top-down nested causal cones $S \subseteq U_{L-1} \subseteq \dots \subseteq U_0$ (`build_nested_causal_cone`). |
| `cached_activations` | `True` | Caches active attention outputs (`o[U_q]`, `lse[U_q]`) or packed-`U` op activations; never recomputes dense $O(T^2)$ attention. |
| `ckpt_active` | `True` | Layer-level U-checkpointing (`u_checkpointing=True`): saves only `[B, |U_l|, D]` inputs and recomputes active-token projections/MLP in backward. Replaces HF full-layer gradient checkpointing. |
| `min_seq_len` | `2048` | Sequences with $T < \text{min\_seq\_len}$ automatically run standard dense forward/backward. |
| `fallback_dense_when_high_supervision` | `0.45` | Batches with $|S|/T > 0.45$ (or $|S| = 0$) automatically fall back to dense. |
| `kv_storage` | `"resident_fp8"` | Inactive KV storage for sparse-KV attention backward: `"resident_fp8"`, `"exact"`, or `"stream_cpu"`. |
| `selective_lm_head` | `True` | Projects `lm_head` strictly on supervised positions $S$ instead of materializing `[B, T, V]` logits. |
| `lm_head_chunk_size` | `512` | Chunks selective `lm_head` + FP32 CE over `|S|` (delegating to `cdwb_selective_ce_loss`) to avoid multi-GB FP32 logit spikes at 32K–64K. |
| `cache_masks` | `False` | Optionally caches selected active masks across epochs keyed by `(input_ids, pos_s)`. |

**Causal label shift alignment:** Standard HuggingFace `labels` (`[1, T]`, with `-100` on prompt and tool-output tokens) are shifted identically to `ForCausalLMLoss` (`shift_labels = pad(labels, (0, 1), -100)[:, 1:]`), so hidden-state position $t \in [0, T-2]$ predicts `labels[:, t + 1]`. Both single-turn suffixes and scattered multi-turn assistant spans are supported directly.

---

## HuggingFace `Trainer` & TRL `SFTTrainer`

### Option A: Wrap an existing trainer instance

```python
from trl import SFTTrainer
from cdwb import CDWBConfig, wrap_hf_trainer, unwrap_hf_trainer

trainer = SFTTrainer(model=model, args=training_args, train_dataset=dataset)
wrap_hf_trainer(trainer, CDWBConfig(budget_ratio=0.15))
trainer.train()
unwrap_hf_trainer(trainer)
```

### Option B: Subclass via `CDWBTrainerMixin`

```python
from trl import SFTTrainer
from cdwb import CDWBConfig, CDWBTrainerMixin

class CDWBSFTTrainer(CDWBTrainerMixin, SFTTrainer):
    pass

trainer = CDWBSFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    cdwb_config=CDWBConfig(budget_ratio=0.15),
    cdwb_log_every=10,
)
trainer.train()
```

Both paths:
- Extract supervised positions from `labels != -100` (respecting causal shift and `num_items_in_batch` gradient-accumulation normalization).
- Fall back gracefully to dense on short, padded, multi-batch (`B > 1`), or high-supervision batches.
- Log `cdwb/active_ratio`, `cdwb/supervision_ratio`, `cdwb/used_cdwb`, `cdwb/fallback_rate`, and `cdwb/peak_vram_gb` via `trainer.log(...)`.
- Preserve the trainer's checkpoint format in `save_model()`. For a standalone LoRA export, follow [Exporting a standalone checkpoint](#exporting-a-standalone-checkpoint).

---

## RL Integration (GRPO / PPO / verl)

For long-context multi-turn rollouts where assistant actions are interleaved with prompts and tool outputs, `cdwb.integrations.rl_hook` applies CDWB **only to the trainable policy backward pass** while leaving rollout generation and reference log-probs completely untouched:

```python
from cdwb import (
    CDWBConfig,
    CDWBRLHook,
    compute_reference_logprobs,
)

rl_hook = CDWBRLHook(CDWBConfig(budget_ratio=0.15))

# 1. Frozen dense reference log-probs strictly on assistant action tokens (no [1, T, V] logits)
ref_lp = compute_reference_logprobs(ref_model, token_ids, action_mask)

# 2. One no_grad scoring pass -> old_log_probs + entropies + CDWB nested cone (0 B QK cache)
scored = rl_hook.score_rollout(policy_model, token_ids, action_mask)

# 3. Policy update(s) with CDWB sparse backward (reuses scored mask across PPO/GRPO epochs)
for _ in range(ppo_epochs):
    optimizer.zero_grad(set_to_none=True)
    step = rl_hook.compute_grpo_loss(
        policy_model,
        token_ids,
        action_mask,
        advantages=group_advantage,
        old_log_probs=scored.old_log_probs,
        ref_log_probs=ref_lp,
        clip_eps=0.2,
        kl_coef=0.04,
        precomputed_mask=scored,
    )
    step.loss.backward()
    optimizer.step()
```

For custom **verl** / policy-loss loops, use `cdwb_policy_backward_context`:

```python
from cdwb import cdwb_policy_backward_context

with cdwb_policy_backward_context(policy_model, token_ids, action_mask, config=cfg) as info:
    hidden = policy_model.model(input_ids=token_ids, use_cache=False).last_hidden_state
    pi_log_probs = info.selective_log_probs(hidden)  # [1, |S|], differentiable
    loss = custom_verl_loss(pi_log_probs, old_lp, advantages)
    loss.backward()
```

`action_mask` accepts either token-aligned `[1, T]` masks (automatically shifted by 1 so position $t$ predicts `token_ids[:, t + 1]`) or already-shifted `[1, T - 1]` masks.

---

## Positioning vs. Related Selective-Backprop Methods

| Method | Selection Signal | Where Backward Is Sparsified | Layer Structure & Gradient Isolation | Forward / Export | Key Distinction |
|---|---|---|---|---|---|
| **TokenTune** ([arXiv:2501.18824](https://arxiv.org/abs/2501.18824)) | Data/attention-agnostic subset token selection | Token subset across transformer blocks | Uniform/subset token selection; does not trace causal attention credit from $S$ | Dense forward; standard weights | In 3-seed Qwen3-8B SWE-bench SFT ($\rho=0.20$), a random-token proxy (`random_u`) recovers 15.1% of dense context-path NLL gain over `prefix_stopgrad`. |
| **TokenDrop** (ICML) | Forward residual-update magnitude ($\|h_{\ell+1}-h_\ell\|$) with cumulative/lazy scheduling | Backward skipped on low-update tokens | Forward-update salience; not conditioned on supervised tokens $S$ | Dense forward; standard weights | In 3-seed Qwen3-8B SWE-bench SFT ($\rho=0.20$), a global residual-norm proxy (`tokendrop_global`) recovers 12.4% of context-path gain over `prefix_stopgrad`. |
| **TokenSeek** (ICLR) | Instance-aware attention + gradient token importance | Token ditching for activation memory reduction | Per-instance token retention; does not enforce top-down nested causal cones with sparse-KV Flash backward | Drop-in fine-tuning plugin | Targets instance-aware memory reduction via token ditching rather than nested causal-cone KV-detach isolation + sparse-KV Triton backward. |
| **LazyFlash** ([arXiv:2610.31911](https://arxiv.org/abs/2610.31911)) | Attention-output gradient norm ($\|dO\|$) per query block + importance sampling | Tiled FlashAttention backward only | Query-block skipping inside attention backward; MLP/norm/projection activations remain dense | Forward-dense; standard vLLM export | Accelerates attention backward only (complementary to CDWB); does not prune MLP/projection activation storage or build cross-layer causal cones. |
| **CDWB** (this library) | Reverse-depth-weighted incoming attention mass from supervised tokens $S$ | **Both** sparse-KV Flash backward **and** packed-`U` MLP/QKV/norm U-checkpointing | Top-down nested causal cone $S \subseteq U_{L-1} \subseteq \dots \subseteq U_0$ with exact `0.0` gradient on $U_\ell^c$ | 100% dense forward; zero-artifact `state_dict` for vLLM / SGLang | Recovers **80.3%** of dense context-path Patch NLL gain over `prefix_stopgrad` on 3-seed Qwen3-8B SWE-bench SFT ($\rho=0.20$), with 1.47x wall-clock speedup vs. full-ckpt dense and 1.18x matched seed-42 speedup + 2.82x lower peak VRAM vs. 50%-ckpt dense. |

*Note: SWE-bench comparisons against `tokendrop_global` and `random_u` refer to the local residual-norm and random proxies benchmarked under CDWB's U-checkpointing runtime in `docs/benchmarks.md`, not the official TokenDrop or TokenTune codebases.*


---

## Single-Pass Training at 32K-64K

The default `enable_cdwb` wrapper runs a separate `no_grad` pass to select tokens and keeps inactive KV in `resident_fp8` on GPU. The synthetic 32K and 64K H100 step-time benchmarks use `CDWBPackedContext` directly so token selection happens inside the single training forward pass (`online_select_ratio`) and activations stage asynchronously to pinned host RAM (`kv_storage="stream_cpu"`):

```python
from cdwb import extract_supervised_positions, inspect_model_for_cdwb
from cdwb.hf_patch import CDWBPackedContext
from cdwb.packed_ops import cdwb_selective_ce_loss

# For full fine-tuning or LoRA on decoder projections with a standard LM head.
base = inspect_model_for_cdwb(model).base_lm

# input_ids, labels: shape [1, T], unpadded. Ignore tokens have label == -100.
# Returns causal-shifted supervised indices and aligned [1, T] targets.
supervised_positions, targets = extract_supervised_positions(labels=labels)

optimizer.zero_grad(set_to_none=True)
with CDWBPackedContext(
    base,
    pos_s=supervised_positions,
    kv_storage="stream_cpu",
    u_checkpointing=True,
    online_select_ratio=0.20,
    online_nested=True,
    fwd_chunk_size=8192,
    recompute_o_active=False,  # True cuts 64K pinned host staging from 45 to 27 GiB
):
    h = base.model(input_ids=input_ids, use_cache=False).last_hidden_state
    loss = cdwb_selective_ce_loss(
        h, base.lm_head.weight, targets, supervised_positions, chunk_size=1024
    )
    loss.backward()
optimizer.step()
```
