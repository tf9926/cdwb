"""Comprehensive tests for CDWB's drop-in public API, HF Trainer/SFTTrainer integration,
and RL (GRPO/PPO/verl) policy-gradient hooks on Qwen3, Qwen2, Llama-3, and Mistral tiny models.
"""

from __future__ import annotations

import copy
import inspect
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    Trainer,
)

from cdwb import (
    CDWBConfig,
    CDWBRLHook,
    CDWBTrainerMixin,
    align_action_mask,
    cdwb_context,
    cdwb_grpo_policy_loss,
    cdwb_policy_backward_context,
    cdwb_step_context,
    clear_cdwb_mask_cache,
    compute_reference_logprobs,
    compute_selective_causal_lm_loss,
    disable_cdwb,
    enable_cdwb,
    extract_supervised_positions,
    get_cdwb_config,
    get_cdwb_stats,
    get_trainer_cdwb_metrics,
    inspect_model_for_cdwb,
    is_cdwb_enabled,
    score_rollout_and_harvest_mask,
    unwrap_hf_trainer,
    wrap_hf_trainer,
)
from cdwb.hooks import CDWBContext, verify_inactive_grad_zero
from cdwb.lora import attach_lora, lora_disabled, lora_parameters


# ======================================================================================
# Tiny Model Fixtures (Qwen3, Qwen2, Llama-3, Mistral, and Minimal PEFT Wrapper)
# ======================================================================================


def _make_tiny_qwen3(seed: int = 0, *, tie_word_embeddings: bool = False) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=192,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        attention_dropout=0.0,
        tie_word_embeddings=tie_word_embeddings,
    )
    return Qwen3ForCausalLM(cfg)


def _make_tiny_llama3(seed: int = 1, *, tie_word_embeddings: bool = False) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=192,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=256,
        attention_dropout=0.0,
        tie_word_embeddings=tie_word_embeddings,
    )
    return LlamaForCausalLM(cfg)


def _make_tiny_qwen2(seed: int = 2) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=192,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=256,
        attention_dropout=0.0,
        tie_word_embeddings=False,
    )
    return Qwen2ForCausalLM(cfg)


def _make_tiny_mistral(seed: int = 3, *, sliding_window: int | None = None) -> MistralForCausalLM:
    torch.manual_seed(seed)
    cfg = MistralConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=192,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=256,
        attention_dropout=0.0,
        sliding_window=sliding_window,
        tie_word_embeddings=False,
    )
    return MistralForCausalLM(cfg)


def _make_model(arch: str, seed: int = 0) -> nn.Module:
    if arch == "qwen3":
        return _make_tiny_qwen3(seed=seed)
    if arch == "llama3":
        return _make_tiny_llama3(seed=seed)
    if arch == "qwen2":
        return _make_tiny_qwen2(seed=seed)
    if arch == "mistral":
        return _make_tiny_mistral(seed=seed, sliding_window=None)
    raise ValueError(f"Unknown arch={arch!r}")


class _MockPeftLoraLinear(nn.Module):
    """Minimal duck-typed PEFT LoraLinear (tests PEFT compatibility without requiring `peft`)."""

    def __init__(self, base_layer: nn.Linear, r: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(base_layer.in_features, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, base_layer.out_features, bias=False)})
        nn.init.normal_(self.lora_A["default"].weight, std=0.05)
        nn.init.normal_(self.lora_B["default"].weight, std=0.05)
        self.scaling = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + self.scaling * self.lora_B["default"](self.lora_A["default"](x))


class _MockPeftModelForCausalLM(nn.Module):
    """Minimal duck-typed PeftModelForCausalLM wrapping a HuggingFace CausalLM."""

    def __init__(self, base_lm: nn.Module) -> None:
        super().__init__()
        for p in base_lm.parameters():
            p.requires_grad_(False)
        for layer in base_lm.model.layers:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                lin = getattr(layer.self_attn, attr)
                setattr(layer.self_attn, attr, _MockPeftLoraLinear(lin, r=4, alpha=8.0))
        self.peft_config = {"default": {"r": 4, "lora_alpha": 8.0}}
        self.base_model = nn.Module()
        self.base_model.model = base_lm

    def get_base_model(self) -> nn.Module:
        return self.base_model.model

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.base_model.model(*args, **kwargs)


def _make_multiturn_labels(input_ids: torch.Tensor, spans: list[tuple[int, int]]) -> torch.Tensor:
    labels = torch.full_like(input_ids, -100)
    for start, end in spans:
        labels[:, start:end] = input_ids[:, start:end]
    return labels


# ======================================================================================
# 1. Config Validation & Architecture Introspection Tests
# ======================================================================================


def test_cdwb_config_defaults_and_validation() -> None:
    cfg = CDWBConfig()
    assert cfg.budget_ratio == pytest.approx(0.20)
    assert cfg.selector == "attention"
    assert cfg.online_select is False
    assert cfg.nested is True
    assert cfg.cached_activations is True
    assert cfg.ckpt_active is True
    assert cfg.min_seq_len == 2048
    assert cfg.fallback_dense_when_high_supervision == pytest.approx(0.45)
    assert isinstance(cfg.to_dict(), dict)

    with pytest.raises(ValueError, match="budget_ratio"):
        CDWBConfig(budget_ratio=0.0)
    with pytest.raises(ValueError, match="budget_ratio"):
        CDWBConfig(budget_ratio=1.5)
    with pytest.raises(ValueError, match="min_seq_len"):
        CDWBConfig(min_seq_len=-1)
    with pytest.raises(ValueError, match="fallback_dense_when_high_supervision"):
        CDWBConfig(fallback_dense_when_high_supervision=0.0)
    with pytest.raises(ValueError, match="kv_storage"):
        CDWBConfig(kv_storage="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="backend"):
        CDWBConfig(backend="invalid")
    with pytest.raises(ValueError, match="selector"):
        CDWBConfig(selector="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="online_select"):
        CDWBConfig(online_select=True, ckpt_active=False)


@pytest.mark.parametrize("arch", ["qwen3", "llama3", "qwen2", "mistral"])
def test_inspect_model_supports_major_decoder_architectures(arch: str) -> None:
    model = _make_model(arch, seed=10)
    info = inspect_model_for_cdwb(model)
    assert info.num_layers == 3
    assert info.hidden_size == 64
    assert info.num_attention_heads == 8
    assert info.num_key_value_heads == 2
    assert info.adapter_mode == "full_ft"
    assert info.is_peft_wrapped is False
    assert info.has_qk_norm is (arch == "qwen3")


def test_inspect_model_detects_lora_peft_and_rejects_invalid_configs() -> None:
    # cdwb.lora detection
    m_lora = _make_tiny_qwen3(seed=1)
    attach_lora(m_lora, rank=4, alpha=8.0)
    assert inspect_model_for_cdwb(m_lora).adapter_mode == "cdwb_lora"

    # PEFT wrapper detection
    m_peft = _MockPeftModelForCausalLM(_make_tiny_llama3(seed=2))
    peft_info = inspect_model_for_cdwb(m_peft)
    assert peft_info.adapter_mode == "peft_lora"
    assert peft_info.is_peft_wrapped is True
    assert peft_info.num_layers == 3

    # Unsupported architecture gives helpful message
    with pytest.raises(ValueError, match="Unsupported architecture"):
        inspect_model_for_cdwb(nn.Sequential(nn.Linear(8, 8)))

    # Sliding window rejected with remediation hint
    m_sw = _make_tiny_mistral(seed=4, sliding_window=16)
    with pytest.raises(ValueError, match="sliding_window"):
        inspect_model_for_cdwb(m_sw)

    # Non-zero attention dropout rejected with remediation hint
    m_drop = _make_tiny_llama3(seed=5)
    m_drop.model.layers[0].self_attn.attention_dropout = 0.1
    with pytest.raises(ValueError, match="attention_dropout"):
        inspect_model_for_cdwb(m_drop)


# ======================================================================================
# 2. Enable / Train / Disable Round-Trip & State-Dict / vLLM Export Purity
# ======================================================================================


@pytest.mark.parametrize("arch", ["qwen3", "llama3"])
@pytest.mark.parametrize("mode", ["full_ft", "cdwb_lora", "peft_lora"])
def test_enable_train_disable_roundtrip_and_state_dict_purity(
    arch: str,
    mode: str,
    tmp_path: Path,
) -> None:
    """Verify enable_cdwb -> train -> disable_cdwb leaves __dict__, forward, state_dict, and
    save_pretrained() 100% bit-for-bit pure for standard dense vLLM/SGLang export.
    """
    base_model = _make_model(arch, seed=42)
    if mode == "cdwb_lora":
        attach_lora(base_model, rank=4, alpha=8.0)
        model: nn.Module = base_model
    elif mode == "peft_lora":
        model = _MockPeftModelForCausalLM(base_model)
    else:
        model = base_model

    target_mod = base_model
    orig_dict_keys = set(target_mod.__dict__.keys())
    orig_forward = target_mod.forward
    orig_state_keys = list(model.state_dict().keys())
    orig_state_meta = {k: (tuple(v.shape), v.dtype) for k, v in model.state_dict().items()}
    orig_module_types = {n: type(m) for n, m in model.named_modules()}

    cfg = CDWBConfig(
        budget_ratio=0.25,
        nested=True,
        cached_activations=True,
        ckpt_active=True,
        min_seq_len=32,
        kv_storage="exact",
        backend="ref",
    )

    ret = enable_cdwb(model, cfg)
    assert ret is model
    assert is_cdwb_enabled(model) is True
    assert get_cdwb_config(model) is not None

    # Double-enable rejected cleanly
    with pytest.raises(RuntimeError, match="already enabled"):
        enable_cdwb(model, cfg)

    # Even WHILE enabled, state_dict and module tree have ZERO CDWB artifacts!
    assert list(model.state_dict().keys()) == orig_state_keys
    assert {n: type(m) for n, m in model.named_modules()} == orig_module_types

    # Train one step on scattered multi-turn spans (total 12/96 = 12.5% supervised)
    torch.manual_seed(123)
    input_ids = torch.randint(0, 128, (1, 96))
    labels = _make_multiturn_labels(input_ids, [(24, 30), (70, 76)])

    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    opt.zero_grad(set_to_none=True)
    out = model(input_ids=input_ids, labels=labels)
    assert out.loss is not None
    assert torch.isfinite(out.loss)
    out.loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
    assert any(float(g.abs().max().item()) > 0.0 for g in grads)
    opt.step()

    stats = get_cdwb_stats(model)
    assert stats is not None
    assert stats.steps_total == 1
    assert stats.steps_cdwb == 1
    assert stats.last_step is not None
    assert stats.last_step.used_cdwb is True
    assert stats.last_step.num_supervised == 12
    assert 0.12 <= stats.last_step.active_ratio <= 0.35

    # Disable restores exact original object state
    disable_cdwb(model)
    assert is_cdwb_enabled(model) is False
    assert get_cdwb_stats(model) is None
    # Idempotent disable
    disable_cdwb(model)

    assert set(target_mod.__dict__.keys()) == orig_dict_keys
    assert target_mod.forward == orig_forward
    assert list(model.state_dict().keys()) == orig_state_keys
    for k, v in model.state_dict().items():
        assert (tuple(v.shape), v.dtype) == orig_state_meta[k]
    assert {n: type(m) for n, m in model.named_modules()} == orig_module_types

    # For Full-FT, verify HF save_pretrained() -> from_pretrained() round-trip is bit-for-bit pure
    if mode == "full_ft":
        export_dir = tmp_path / f"export_{arch}"
        model.save_pretrained(export_dir)
        reloaded = AutoModelForCausalLM.from_pretrained(export_dir)
        assert list(reloaded.state_dict().keys()) == orig_state_keys
        for k, orig_t in model.state_dict().items():
            assert torch.equal(reloaded.state_dict()[k], orig_t), f"Mismatch on exported tensor {k}"


def test_cdwb_context_manager_cleans_up_on_exception_and_bypasses_no_grad() -> None:
    model = _make_tiny_qwen3(seed=7)
    input_ids = torch.randint(0, 128, (1, 64))
    labels = _make_multiturn_labels(input_ids, [(40, 48)])

    with torch.no_grad():
        ref_out = model(input_ids=input_ids, labels=labels)

    cfg = CDWBConfig(budget_ratio=0.25, min_seq_len=32, kv_storage="exact", backend="ref")
    with pytest.raises(RuntimeError, match="boom"):
        with cdwb_context(model, cfg):
            assert is_cdwb_enabled(model) is True
            # no_grad inference / eval bypasses CDWB completely and is bit-identical
            with torch.no_grad():
                eval_out = model(input_ids=input_ids, labels=labels)
            torch.testing.assert_close(eval_out.logits, ref_out.logits, atol=0.0, rtol=0.0)
            torch.testing.assert_close(eval_out.loss, ref_out.loss, atol=0.0, rtol=0.0)
            assert get_cdwb_stats(model).steps_total == 0  # bypassed eval does not count as train step
            raise RuntimeError("boom")

    assert is_cdwb_enabled(model) is False


# ======================================================================================
# 3. Causal Label Shift Alignment, Exact Loss Parity & Inactive Gradient Isolation
# ======================================================================================


def test_causal_label_shift_alignment_and_selective_ce_parity() -> None:
    """Verify exact HF ForCausalLMLoss alignment (including labels[0] ignored, multi-turn spans,
    and num_items_in_batch gradient-accumulation scaling).
    """
    model = _make_tiny_llama3(seed=19)
    torch.manual_seed(21)
    seq_len = 64
    input_ids = torch.randint(0, 128, (1, seq_len))

    # Deliberately set labels[0, 0] != -100 to verify causal shift ignores token 0 just like HF!
    labels = _make_multiturn_labels(input_ids, [(0, 1), (10, 15), (45, 52)])
    pos_s, shift_labels = extract_supervised_positions(labels, seq_len=seq_len)

    # Hidden state t predicts labels[:, t + 1]:
    # span (0, 1) -> NOT predicted by any hidden state!
    # span (10, 15) -> hidden states 9, 10, 11, 12, 13
    # span (45, 52) -> hidden states 44, 45, 46, 47, 48, 49, 50
    expected_pos = torch.tensor([9, 10, 11, 12, 13, 44, 45, 46, 47, 48, 49, 50], dtype=torch.long)
    assert torch.equal(pos_s, expected_pos)
    assert shift_labels is not None
    assert int(shift_labels[0, -1].item()) == -100

    # Compare selective CE (chunked with small chunk_size=4) against native HF ForCausalLMLoss
    hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
    full_logits = model.lm_head(hidden)
    hf_loss_mean = model.loss_function(logits=full_logits, labels=labels, vocab_size=model.config.vocab_size)
    sel_loss_mean = compute_selective_causal_lm_loss(hidden, model.lm_head, shift_labels, pos_s, chunk_size=4)
    torch.testing.assert_close(sel_loss_mean, hf_loss_mean, atol=1e-5, rtol=1e-5)

    # Verify chunked gradient parity for both nn.Linear and wrapped lm_head (with num_items_in_batch)
    num_items = torch.tensor(37, dtype=torch.long)
    h_ref = hidden.detach().clone().requires_grad_(True)
    h_chk = hidden.detach().clone().requires_grad_(True)
    model.lm_head.zero_grad(set_to_none=True)
    hf_loss_acc = model.loss_function(
        logits=model.lm_head(h_ref), labels=labels, vocab_size=model.config.vocab_size, num_items_in_batch=num_items
    )
    hf_loss_acc.backward()
    w_grad_ref = model.lm_head.weight.grad.detach().clone()

    model.lm_head.zero_grad(set_to_none=True)
    sel_loss_acc = compute_selective_causal_lm_loss(
        h_chk, model.lm_head, shift_labels, pos_s, num_items_in_batch=num_items, chunk_size=4
    )
    sel_loss_acc.backward()
    torch.testing.assert_close(sel_loss_acc.detach(), hf_loss_acc.detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h_chk.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(model.lm_head.weight.grad, w_grad_ref, atol=1e-5, rtol=1e-5)

    # Also test chunked path on a non-nn.Linear wrapped lm_head
    class _WrappedHead(nn.Module):
        def __init__(self, inner: nn.Linear) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.inner(x)

    wrapped_head = _WrappedHead(copy.deepcopy(model.lm_head))
    h_wrap = hidden.detach().clone().requires_grad_(True)
    wrap_loss = compute_selective_causal_lm_loss(
        h_wrap, wrapped_head, shift_labels, pos_s, num_items_in_batch=num_items, chunk_size=4
    )
    wrap_loss.backward()
    torch.testing.assert_close(wrap_loss.detach(), hf_loss_acc.detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h_wrap.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(wrapped_head.inner.weight.grad, w_grad_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("arch", ["qwen3", "llama3"])
def test_enable_cdwb_full_budget_matches_dense_hf_loss_and_gradients(arch: str) -> None:
    """At budget_ratio=1.0 with kv_storage='exact', enable_cdwb matches dense HF loss & all grads."""
    model_dense = _make_model(arch, seed=31)
    model_cdwb = copy.deepcopy(model_dense)

    torch.manual_seed(32)
    input_ids = torch.randint(0, 128, (1, 72))
    labels = _make_multiturn_labels(input_ids, [(18, 24), (54, 62)])

    # Dense reference
    out_dense = model_dense(input_ids=input_ids, labels=labels)
    out_dense.loss.backward()

    # CDWB at rho=1.0 (exact)
    cfg = CDWBConfig(
        budget_ratio=1.0,
        nested=True,
        min_seq_len=32,
        kv_storage="exact",
        backend="ref",
    )
    with cdwb_context(model_cdwb, cfg):
        out_cdwb = model_cdwb(input_ids=input_ids, labels=labels)
        out_cdwb.loss.backward()

    torch.testing.assert_close(out_cdwb.loss.detach(), out_dense.loss.detach(), atol=1e-5, rtol=1e-5)
    for (n, p_d), (_, p_c) in zip(model_dense.named_parameters(), model_cdwb.named_parameters()):
        assert p_d.grad is not None and p_c.grad is not None, f"Missing grad for {n}"
        torch.testing.assert_close(p_c.grad, p_d.grad, atol=1e-4, rtol=1e-4, msg=f"Grad mismatch on {arch} {n}")


def test_enable_cdwb_exact_zero_inactive_grad_and_mask_cache() -> None:
    model = _make_tiny_qwen3(seed=55)
    torch.manual_seed(56)
    input_ids = torch.randint(0, 128, (1, 80))
    labels = _make_multiturn_labels(input_ids, [(20, 24), (60, 66)])

    # Test cache_masks=True hits on repeated batch and produces identical loss
    cfg = CDWBConfig(
        budget_ratio=0.25,
        nested=True,
        min_seq_len=32,
        kv_storage="exact",
        backend="ref",
        cache_masks=True,
    )
    with cdwb_context(model, cfg):
        model.zero_grad(set_to_none=True)
        out1 = model(input_ids=input_ids, labels=labels)
        out1.loss.backward()
        g1 = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        st1 = get_cdwb_stats(model)
        assert st1 is not None and st1.last_step is not None
        assert st1.last_step.mask_cache_hit is False

        model.zero_grad(set_to_none=True)
        out2 = model(input_ids=input_ids, labels=labels)
        out2.loss.backward()
        st2 = get_cdwb_stats(model)
        assert st2 is not None and st2.last_step is not None
        assert st2.last_step.mask_cache_hit is True
        assert st2.mask_cache_hits == 1
        torch.testing.assert_close(out2.loss.detach(), out1.loss.detach(), atol=1e-6, rtol=1e-6)
        for n, g_prev in g1.items():
            torch.testing.assert_close(dict(model.named_parameters())[n].grad, g_prev, atol=1e-6, rtol=1e-6)

        assert clear_cdwb_mask_cache(model) == 1

    # Also verify exact 0.0 inactive hidden grad isolation under CDWBContext reference mode
    pos_s, _ = extract_supervised_positions(labels, seq_len=80)
    from cdwb import select_cdwb_active_masks

    cone, _ = select_cdwb_active_masks(model, input_ids, pos_s, cfg)
    model.zero_grad(set_to_none=True)
    with CDWBContext(model, active_mask_per_layer=cone, record_hidden_grads=True) as ref_ctx:
        out_ref = model(input_ids=input_ids, labels=labels)
        out_ref.loss.backward()
    for l_idx in range(cone.shape[0]):
        is_zero, max_inact = verify_inactive_grad_zero({l_idx: ref_ctx.hidden_grads[l_idx]}, cone[l_idx])
        assert is_zero and max_inact == 0.0


# ======================================================================================
# 4. Automatic Dense Fallback Behavior
# ======================================================================================


def test_graceful_dense_fallbacks_short_high_supervision_padded_and_multibatch() -> None:
    model = _make_tiny_llama3(seed=61)
    cfg = CDWBConfig(
        budget_ratio=0.20,
        min_seq_len=64,
        fallback_dense_when_high_supervision=0.45,
        kv_storage="exact",
        backend="ref",
    )

    with cdwb_context(model, cfg):
        # 1. Short sequence (T=32 < min_seq_len=64) -> dense fallback
        short_ids = torch.randint(0, 128, (1, 32))
        short_lbl = _make_multiturn_labels(short_ids, [(24, 30)])
        out_short = model(input_ids=short_ids, labels=short_lbl)
        out_short.loss.backward()
        st = get_cdwb_stats(model)
        assert st is not None and st.last_step is not None
        assert st.last_step.used_cdwb is False
        assert st.last_step.fallback_reason == "seq_len<64"
        assert st.last_step.active_ratio == 1.0

        # 2. High supervision (60/80 = 75% > 45%) -> dense fallback
        long_ids = torch.randint(0, 128, (1, 80))
        dense_lbl = _make_multiturn_labels(long_ids, [(10, 70)])
        out_hi = model(input_ids=long_ids, labels=dense_lbl)
        out_hi.loss.backward()
        assert st.last_step.used_cdwb is False
        assert st.last_step.fallback_reason == "high_supervision"
        assert st.last_step.active_ratio == 1.0

        # 3. Padded attention_mask (zeros present) -> dense fallback
        sparse_lbl = _make_multiturn_labels(long_ids, [(60, 70)])
        padded_mask = torch.ones((1, 80), dtype=torch.long)
        padded_mask[:, :8] = 0
        out_pad = model(input_ids=long_ids, attention_mask=padded_mask, labels=sparse_lbl)
        out_pad.loss.backward()
        assert st.last_step.used_cdwb is False
        assert st.last_step.fallback_reason == "padded_attention_mask"

        # 4. Multi-batch (B=2) -> dense fallback
        ids_b2 = torch.randint(0, 128, (2, 80))
        lbl_b2 = _make_multiturn_labels(ids_b2, [(60, 70)])
        out_b2 = model(input_ids=ids_b2, labels=lbl_b2)
        out_b2.loss.backward()
        assert st.last_step.used_cdwb is False
        assert st.last_step.fallback_reason == "batch_size>1"

        # 5. Unpadded all-ones attention_mask + sparse labels + T>=64 -> CDWB ACTIVE!
        unpadded_mask = torch.ones((1, 80), dtype=torch.long)
        out_ok = model(input_ids=long_ids, attention_mask=unpadded_mask, labels=sparse_lbl)
        out_ok.loss.backward()
        assert st.last_step.used_cdwb is True
        assert st.last_step.fallback_reason is None
        assert st.last_step.active_ratio < 0.5
        assert st.steps_total == 5
        assert st.steps_cdwb == 1
        assert st.steps_fallback == 4

    # Strict mode raises when fallback disabled
    strict_cfg = CDWBConfig(min_seq_len=32, fallback_on_padded=False, fallback_on_multi_batch=False, backend="ref")
    with cdwb_context(model, strict_cfg):
        with pytest.raises(ValueError, match="batch_size=1"):
            model(input_ids=torch.randint(0, 128, (2, 64)), labels=torch.full((2, 64), -100))
        bad_mask = torch.ones((1, 64), dtype=torch.long)
        bad_mask[:, 0] = 0
        with pytest.raises(ValueError, match="padded"):
            model(input_ids=torch.randint(0, 128, (1, 64)), attention_mask=bad_mask, labels=torch.full((1, 64), -100))


# ======================================================================================
# 5. HuggingFace Trainer / TRL SFTTrainer Integration Tests
# ======================================================================================


class _MinimalHFTrainer:
    """Minimal HF Trainer / TRL SFTTrainer-compatible base class (no `accelerate` dependency)."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.logged: list[dict[str, float]] = []

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        outputs = model(**inputs)
        loss = outputs.loss
        return (loss, outputs) if return_outputs else loss

    def log(self, logs: dict[str, float]) -> None:
        self.logged.append(dict(logs))

    def save_model(self, output_dir: str | None = None, _internal_call: bool = False) -> None:
        assert output_dir is not None
        self.model.save_pretrained(output_dir)


def test_hf_trainer_compute_loss_signature_compatible() -> None:
    hf_params = list(inspect.signature(Trainer.compute_loss).parameters.keys())
    mixin_params = list(inspect.signature(CDWBTrainerMixin.compute_loss).parameters.keys())
    assert mixin_params == hf_params


def test_cdwb_trainer_mixin_and_wrap_hf_trainer(tmp_path: Path) -> None:
    # A. Mixin style
    class _CDWBTestTrainer(CDWBTrainerMixin, _MinimalHFTrainer):
        pass

    model_a = _make_tiny_qwen3(seed=71)
    cfg = CDWBConfig(
        budget_ratio=0.25,
        min_seq_len=64,
        fallback_dense_when_high_supervision=0.45,
        kv_storage="exact",
        backend="ref",
    )
    trainer_a = _CDWBTestTrainer(model=model_a, cdwb_config=cfg, cdwb_log_every=1)
    assert is_cdwb_enabled(model_a) is True

    # Step 1: sparse long sequence -> CDWB active
    ids_long = torch.randint(0, 128, (1, 96))
    lbl_sparse = _make_multiturn_labels(ids_long, [(30, 36), (80, 86)])
    loss1 = trainer_a.compute_loss(model_a, {"input_ids": ids_long, "labels": lbl_sparse})
    loss1.backward()
    assert len(trainer_a.logged) == 1
    assert trainer_a.logged[0]["cdwb/used_cdwb"] == 1.0
    assert trainer_a.logged[0]["cdwb/active_ratio"] < 0.5
    assert "cdwb/peak_vram_gb" in trainer_a.logged[0]

    # Step 2: short sequence -> dense fallback logged cleanly
    ids_short = torch.randint(0, 128, (1, 32))
    lbl_short = _make_multiturn_labels(ids_short, [(20, 26)])
    loss2, out2 = trainer_a.compute_loss(
        model_a, {"input_ids": ids_short, "labels": lbl_short}, return_outputs=True
    )
    loss2.backward()
    assert out2.logits is not None
    assert trainer_a.logged[1]["cdwb/used_cdwb"] == 0.0
    assert trainer_a.logged[1]["cdwb/active_ratio"] == 1.0
    assert trainer_a.logged[1]["cdwb/fallback_rate"] == pytest.approx(0.5)

    # save_model exports pure dense checkpoint and keeps CDWB enabled afterwards
    save_dir_a = tmp_path / "trainer_mixin_export"
    trainer_a.save_model(str(save_dir_a))
    assert is_cdwb_enabled(model_a) is True
    reloaded_a = AutoModelForCausalLM.from_pretrained(save_dir_a)
    assert list(reloaded_a.state_dict().keys()) == list(model_a.state_dict().keys())
    trainer_a.disable_cdwb()
    assert is_cdwb_enabled(model_a) is False

    # B. wrap_hf_trainer / unwrap_hf_trainer style
    model_b = _make_tiny_llama3(seed=72)
    trainer_b = _MinimalHFTrainer(model_b)
    orig_cl = trainer_b.compute_loss
    wrap_hf_trainer(trainer_b, cfg, log_every=1)
    assert is_cdwb_enabled(model_b) is True

    loss_b = trainer_b.compute_loss(
        model_b,
        {"input_ids": ids_long, "labels": lbl_sparse},
        num_items_in_batch=torch.tensor(24),
    )
    loss_b.backward()
    metrics_b = get_trainer_cdwb_metrics(trainer_b)
    assert len(metrics_b) == 1
    assert metrics_b[0]["cdwb/used_cdwb"] == 1.0
    assert len(trainer_b.logged) == 1

    save_dir_b = tmp_path / "trainer_wrap_export"
    trainer_b.save_model(str(save_dir_b))
    reloaded_b = AutoModelForCausalLM.from_pretrained(save_dir_b)
    assert list(reloaded_b.state_dict().keys()) == list(model_b.state_dict().keys())

    unwrap_hf_trainer(trainer_b)
    assert is_cdwb_enabled(model_b) is False
    assert trainer_b.compute_loss == orig_cl


# ======================================================================================
# 6. RL Hook Tests (GRPO / PPO / verl Multi-Turn Action Masking & Untouched Reference)
# ======================================================================================


def test_rl_action_mask_alignment_token_vs_shifted() -> None:
    ids = torch.randint(0, 128, (1, 64))
    # Multi-turn rollout: prompt [0..19], turn1 [20..25], tool output [26..49], turn2 [50..56], trailing [57..63]
    action_mask = torch.zeros((1, 64), dtype=torch.bool)
    action_mask[:, 20:26] = True
    action_mask[:, 50:57] = True

    pos_from_tok, shifted = align_action_mask(ids, action_mask, mask_is_shifted=False)
    pos_from_shifted, _ = align_action_mask(ids, action_mask[:, 1:], mask_is_shifted=True)
    assert torch.equal(pos_from_tok, pos_from_shifted)
    assert shifted.shape == (63,)
    # Predicting token j uses hidden state j - 1
    expected = torch.cat([torch.arange(19, 25), torch.arange(49, 56)])
    assert torch.equal(pos_from_tok, expected)


@pytest.mark.parametrize("arch", ["qwen3", "llama3"])
def test_rl_grpo_policy_loss_and_untouched_reference_model(arch: str) -> None:
    """Verify GRPO policy backward with CDWB:
    1. Reference logprobs match exact dense log_softmax and never touch/mutate ref_model.
    2. Fused scoring+harvest produces exact old_log_probs and valid nested cone S <= U_{L-1} <= ... <= U_0.
    3. Policy loss at rho=1.0 matches dense GRPO loss & gradients exactly.
    4. Policy loss at rho=0.25 updates policy_model cleanly while ref_model stays 100% untouched.
    """
    policy = _make_model(arch, seed=81)
    ref_model = copy.deepcopy(policy)
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_snapshot = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}

    torch.manual_seed(82)
    seq_len = 80
    token_ids = torch.randint(0, 128, (1, seq_len))
    action_mask = torch.zeros((1, seq_len), dtype=torch.bool)
    action_mask[:, 22:28] = True  # Turn 1 assistant actions
    action_mask[:, 62:68] = True  # Turn 2 assistant actions

    # 1. Reference log-probs match dense log_softmax exactly & ref_model untouched
    ref_lp = compute_reference_logprobs(ref_model, token_ids, action_mask, head_chunk=4)
    pos_s, _ = align_action_mask(token_ids, action_mask)
    with torch.no_grad():
        dense_logits = ref_model(input_ids=token_ids, use_cache=False).logits[:, :-1, :].float()
        dense_lp_all = F.log_softmax(dense_logits, dim=-1).gather(-1, token_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        dense_lp_s = dense_lp_all.index_select(1, pos_s)
    torch.testing.assert_close(ref_lp, dense_lp_s, atol=1e-5, rtol=1e-5)
    assert is_cdwb_enabled(ref_model) is False

    # 2. Fused scoring + harvest pass
    cfg = CDWBConfig(budget_ratio=0.25, nested=True, min_seq_len=32, kv_storage="exact", backend="ref")
    rl_hook = CDWBRLHook(cfg, cache_rollout_masks=True)
    scored = rl_hook.score_rollout(policy, token_ids, action_mask)
    assert scored.used_cdwb is True
    assert scored.active_mask_per_layer is not None
    torch.testing.assert_close(scored.old_log_probs, dense_lp_s, atol=1e-5, rtol=1e-5)
    # Verify top-down nesting S <= U_{L-1} <= ... <= U_0
    cone = scored.active_mask_per_layer
    assert bool(cone[-1, pos_s].all().item())
    for l_idx in range(cone.shape[0] - 1):
        assert not bool((cone[l_idx + 1] & ~cone[l_idx]).any().item())

    # 3. Exact parity check at budget_ratio=1.0 vs manual dense GRPO loss
    policy_dense = copy.deepcopy(policy)
    policy_full = copy.deepcopy(policy)
    adv = torch.linspace(-1.0, 1.0, steps=int(pos_s.numel()))

    # Manual dense GRPO + Schulman k3 KL
    logits_d = policy_dense(input_ids=token_ids, use_cache=False).logits[:, :-1, :].float()
    pi_lp_d = F.log_softmax(logits_d, dim=-1).gather(-1, token_ids[:, 1:].unsqueeze(-1)).squeeze(-1).index_select(1, pos_s)
    ratio_d = torch.exp((pi_lp_d - scored.old_log_probs).clamp(-20.0, 20.0))
    surr_d = -torch.minimum(ratio_d * adv.unsqueeze(0), ratio_d.clamp(0.8, 1.2) * adv.unsqueeze(0)).mean()
    delta_d = (ref_lp - pi_lp_d).clamp(-20.0, 20.0)
    kl_d = (torch.exp(delta_d) - delta_d - 1.0).mean()
    loss_d = surr_d + 0.05 * kl_d
    loss_d.backward()

    cfg_full = CDWBConfig(budget_ratio=1.0, nested=True, min_seq_len=32, kv_storage="exact", backend="ref")
    res_full = cdwb_grpo_policy_loss(
        policy_full,
        token_ids,
        action_mask,
        advantages=adv,
        old_log_probs=scored.old_log_probs,
        ref_log_probs=ref_lp,
        config=cfg_full,
        clip_eps=0.2,
        kl_coef=0.05,
    )
    res_full.loss.backward()
    torch.testing.assert_close(res_full.loss.detach(), loss_d.detach(), atol=1e-5, rtol=1e-5)
    for (n, p_d), (_, p_c) in zip(policy_dense.named_parameters(), policy_full.named_parameters()):
        torch.testing.assert_close(p_c.grad, p_d.grad, atol=1e-4, rtol=1e-4, msg=f"RL grad mismatch on {arch} {n}")

    # 4. Sparse CDWB multi-epoch PPO update via CDWBRLHook (cache hit on epoch 2!)
    opt = torch.optim.SGD(policy.parameters(), lr=1e-2)
    for epoch in range(2):
        opt.zero_grad(set_to_none=True)
        step = rl_hook.compute_grpo_loss(
            policy,
            token_ids,
            action_mask,
            advantages=1.5,
            old_log_probs=scored.old_log_probs,
            ref_log_probs=ref_lp,
            clip_eps=0.2,
            kl_coef=0.04,
        )
        assert step.used_cdwb is True
        assert step.kl_mean is not None
        assert step.clip_fraction is not None
        step.loss.backward()
        opt.step()

    assert rl_hook.stats.steps_total == 2
    assert rl_hook.stats.mask_cache_hits == 2  # both epochs reused the mask cached by score_rollout()
    assert is_cdwb_enabled(policy) is False  # RL hook leaves policy model completely unpatched!
    # ref_model weights & grads remain 100% untouched
    for k, v in ref_model.state_dict().items():
        assert torch.equal(v, ref_snapshot[k])
    assert all(p.grad is None for p in ref_model.parameters())


def test_rl_policy_backward_context_verl_style_and_lora_shared_ref() -> None:
    """Test verl-style custom loss inside cdwb_policy_backward_context + LoRA shared-weight ref."""
    model = _make_tiny_qwen3(seed=91)
    attach_lora(model, rank=4, alpha=8.0)

    token_ids = torch.randint(0, 128, (1, 72))
    action_mask = torch.zeros((1, 72), dtype=torch.bool)
    action_mask[:, 56:64] = True

    # Shared-weight reference via lora_disabled(model)
    with lora_disabled(model):
        ref_lp = compute_reference_logprobs(model, token_ids, action_mask)
    assert ref_lp.shape == (1, 8)

    cfg = CDWBConfig(budget_ratio=0.25, nested=True, min_seq_len=32, kv_storage="exact", backend="ref")
    model.zero_grad(set_to_none=True)
    with cdwb_policy_backward_context(model, token_ids, action_mask, config=cfg) as info:
        assert info.used_cdwb is True
        assert info.active_ratio < 0.5
        hidden = model.model(input_ids=token_ids, use_cache=False).last_hidden_state
        pi_lp = info.selective_log_probs(hidden)
        loss = -(pi_lp * 0.75).mean()
        loss.backward()

    adapter_grads = [p.grad for p in lora_parameters(model) if p.grad is not None]
    assert len(adapter_grads) > 0
    assert any(float(g.abs().max().item()) > 0.0 for g in adapter_grads)

    # Short rollout triggers clean dense fallback inside policy context
    short_ids = torch.randint(0, 128, (1, 24))
    short_mask = torch.zeros((1, 24), dtype=torch.bool)
    short_mask[:, 16:20] = True
    with cdwb_policy_backward_context(model, short_ids, short_mask, config=cfg) as short_info:
        assert short_info.used_cdwb is False
        assert short_info.fallback_reason == "seq_len<32"
        assert short_info.active_ratio == 1.0


def test_cdwb_step_context_allows_custom_loss_without_labels() -> None:
    model = _make_tiny_qwen3(seed=95)
    cfg = CDWBConfig(budget_ratio=0.25, min_seq_len=32, kv_storage="exact", backend="ref")
    input_ids = torch.randint(0, 128, (1, 64))
    sup_mask = torch.zeros(64, dtype=torch.bool)
    sup_mask[48:56] = True

    with cdwb_context(model, cfg):
        with cdwb_step_context(model, supervised_mask=sup_mask):
            out = model(input_ids=input_ids)
            loss = out.logits[:, sup_mask, :].pow(2).mean()
            loss.backward()
        st = get_cdwb_stats(model)
        assert st is not None and st.last_step is not None
        assert st.last_step.used_cdwb is True
        assert st.last_step.num_supervised == 8


@pytest.mark.parametrize("arch", ["qwen3", "llama3"])
def test_tied_embeddings_and_hf_gradient_checkpointing_interplay(arch: str, tmp_path: Path) -> None:
    model = (
        _make_tiny_qwen3(seed=101, tie_word_embeddings=True)
        if arch == "qwen3"
        else _make_tiny_llama3(seed=101, tie_word_embeddings=True)
    )
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable()
        assert model.is_activation_checkpointing is True
    else:
        model.gradient_checkpointing_enable()
        assert model.is_gradient_checkpointing is True

    input_ids = torch.randint(0, 128, (1, 72))
    labels = _make_multiturn_labels(input_ids, [(16, 22), (56, 62)])

    # With default ckpt_active=True, CDWB temporarily replaces HF full-layer ckpt cleanly
    cfg = CDWBConfig(budget_ratio=0.25, ckpt_active=True, min_seq_len=32, kv_storage="resident_fp8", backend="ref")
    with cdwb_context(model, cfg):
        out = model(input_ids=input_ids, labels=labels)
        out.loss.backward()
        if hasattr(model, "is_activation_checkpointing"):
            assert model.is_activation_checkpointing is True
        else:
            assert model.is_gradient_checkpointing is True
        assert model.model.embed_tokens.weight.grad is not None
        assert float(model.model.embed_tokens.weight.grad.abs().max().item()) > 0.0

    # With ckpt_active=False (both cached_activations=True and False) while HF grad ckpt is active -> clear ValueError
    for cached_act in (True, False):
        cfg_bad = CDWBConfig(
            budget_ratio=0.25,
            ckpt_active=False,
            cached_activations=cached_act,
            min_seq_len=32,
            backend="ref",
        )
        with cdwb_context(model, cfg_bad):
            with pytest.raises(ValueError, match="gradient_checkpointing"):
                model(input_ids=input_ids, labels=labels)

    export_dir = tmp_path / f"tied_{arch}"
    model.save_pretrained(export_dir)
    reloaded = AutoModelForCausalLM.from_pretrained(export_dir)
    assert list(reloaded.state_dict().keys()) == list(model.state_dict().keys())


@pytest.mark.parametrize(
    "nested,num_hops,ckpt_active,cached_activations,kv_storage",
    [
        (False, 1, True, True, "exact"),
        (False, 2, True, True, "resident_fp8"),
        (True, 1, False, True, "exact"),
        (True, 1, False, False, "exact"),
        (True, 1, True, True, "stream_cpu"),
    ],
)
def test_cdwb_config_mode_matrix_and_parity_with_reference_hooks(
    nested: bool,
    num_hops: int,
    ckpt_active: bool,
    cached_activations: bool,
    kv_storage: str,
) -> None:
    model = _make_tiny_qwen3(seed=107)
    torch.manual_seed(108)
    input_ids = torch.randint(0, 128, (1, 72))
    labels = _make_multiturn_labels(input_ids, [(18, 22), (58, 64)])
    cfg = CDWBConfig(
        budget_ratio=0.30,
        nested=nested,
        num_hops=num_hops,
        ckpt_active=ckpt_active,
        cached_activations=cached_activations,
        kv_storage=kv_storage,  # type: ignore[arg-type]
        min_seq_len=32,
        backend="ref",
    )

    with cdwb_context(model, cfg):
        model.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, labels=labels)
        out.loss.backward()
        st = get_cdwb_stats(model)
        assert st is not None and st.last_step is not None
        assert st.last_step.used_cdwb is True
        grads_api = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # For exact storage, verify parameter gradients match CDWBContext KV-detach reference (0.0 inactive grad)
    if kv_storage == "exact":
        from cdwb import select_cdwb_active_masks

        pos_s, _ = extract_supervised_positions(labels, seq_len=72)
        sel_mask, _ = select_cdwb_active_masks(model, input_ids, pos_s, cfg)
        model.zero_grad(set_to_none=True)
        ctx_kwargs = {"active_mask_per_layer": sel_mask} if sel_mask.ndim == 2 else {"active_mask": sel_mask}
        with CDWBContext(model, record_hidden_grads=True, **ctx_kwargs) as ref_ctx:
            out_ref = model(input_ids=input_ids, labels=labels)
            out_ref.loss.backward()
        torch.testing.assert_close(out.loss.detach(), out_ref.loss.detach(), atol=1e-5, rtol=1e-5)
        for n, g_api in grads_api.items():
            g_ref = dict(model.named_parameters())[n].grad
            assert g_ref is not None
            torch.testing.assert_close(g_api, g_ref, atol=1e-4, rtol=1e-4, msg=f"Parity mismatch on {n}")
        if sel_mask.ndim == 2:
            for l_idx in range(sel_mask.shape[0]):
                ok, max_g = verify_inactive_grad_zero({l_idx: ref_ctx.hidden_grads[l_idx]}, sel_mask[l_idx])
                assert ok and max_g == 0.0
        else:
            ok, max_g = verify_inactive_grad_zero(ref_ctx.hidden_grads, sel_mask)
            assert ok and max_g == 0.0


def test_rl_hook_edge_cases_empty_high_sup_and_adv_shapes() -> None:
    model = _make_tiny_llama3(seed=111)
    token_ids = torch.randint(0, 128, (1, 64))
    cfg = CDWBConfig(
        budget_ratio=0.25,
        min_seq_len=32,
        fallback_dense_when_high_supervision=0.45,
        kv_storage="exact",
        backend="ref",
    )

    # Empty action mask -> clean zero loss + fallback
    empty_mask = torch.zeros((1, 64), dtype=torch.bool)
    res_empty = cdwb_grpo_policy_loss(model, token_ids, empty_mask, advantages=1.0, config=cfg)
    assert res_empty.used_cdwb is False
    assert res_empty.fallback_reason == "empty_action_mask"
    assert float(res_empty.loss.item()) == 0.0

    # High supervision action mask (50/64 = 78% > 45%) -> dense fallback
    hi_mask = torch.zeros((1, 64), dtype=torch.bool)
    hi_mask[:, 10:60] = True
    res_hi = cdwb_grpo_policy_loss(model, token_ids, hi_mask, advantages=torch.ones(1, 64), config=cfg)
    assert res_hi.used_cdwb is False
    assert res_hi.fallback_reason == "high_supervision"
    assert res_hi.active_ratio == 1.0
    res_hi.loss.backward()

    # Valid sparse mask with [1, T-1] per-token advantages and REINFORCE (old_log_probs=None)
    sp_mask = torch.zeros((1, 64), dtype=torch.bool)
    sp_mask[:, 48:56] = True
    model.zero_grad(set_to_none=True)
    res_sp = cdwb_grpo_policy_loss(model, token_ids, sp_mask, advantages=torch.full((1, 63), 0.5), config=cfg)
    assert res_sp.used_cdwb is True
    assert res_sp.clip_fraction is None
    res_sp.loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in model.parameters())

    # Dense fallback in score_rollout_and_harvest_mask must compute TRUE per-token entropies (never zeros!)
    from cdwb.selection import safe_categorical_entropy

    short_ids = torch.randint(0, 128, (1, 24))
    short_mask = torch.zeros((1, 24), dtype=torch.bool)
    short_mask[:, 12:20] = True
    fb_bundle = score_rollout_and_harvest_mask(model, short_ids, short_mask, config=cfg, head_chunk=3)
    assert fb_bundle.used_cdwb is False
    assert fb_bundle.fallback_reason == "seq_len<32"
    with torch.no_grad():
        ref_logits = model(input_ids=short_ids, use_cache=False).logits[:, :-1, :].float()
        ref_ent_all = safe_categorical_entropy(ref_logits)
        ref_ent_s = ref_ent_all.index_select(1, fb_bundle.pos_s)
        ref_lp_s = F.log_softmax(ref_logits, dim=-1).gather(-1, short_ids[:, 1:].unsqueeze(-1)).squeeze(-1).index_select(1, fb_bundle.pos_s)
    assert float(fb_bundle.entropies.min().item()) > 0.0
    torch.testing.assert_close(fb_bundle.entropies, ref_ent_s, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fb_bundle.old_log_probs, ref_lp_s, atol=1e-5, rtol=1e-5)

