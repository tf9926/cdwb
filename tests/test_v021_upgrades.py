"""Unit tests for CDWB v0.2.1 drop-in API selectors, online_select, and safe LoRA merge."""

from __future__ import annotations

import copy
import warnings

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from cdwb import (
    CDWBConfig,
    disable_cdwb,
    enable_cdwb,
    get_cdwb_stats,
    merge_and_detach_lora,
    select_head_tail_window_mask,
    select_local_window_mask,
    select_stopgrad_mask,
)
from cdwb.lora import attach_lora, lora_modules


def _tiny_qwen3(seed: int = 7, dtype: torch.dtype = torch.float32) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        attention_dropout=0.0,
        tie_word_embeddings=False,
    )
    return Qwen3ForCausalLM(cfg).to(dtype=dtype)


def test_positional_and_stopgrad_mask_selectors() -> None:
    seq_len = 100
    pos_s = torch.arange(80, 90, dtype=torch.long)

    sg = select_stopgrad_mask(seq_len, pos_s)
    assert sg.shape == (seq_len,)
    assert int(sg.sum().item()) == 10
    assert bool(sg[pos_s].all().item())

    loc = select_local_window_mask(seq_len, pos_s, target_ratio=0.20)
    assert int(loc.sum().item()) == 20
    assert bool(loc[pos_s].all().item())
    assert bool(loc[70:80].all().item())
    assert not bool(loc[90:].any().item())

    ht = select_head_tail_window_mask(seq_len, pos_s, target_ratio=0.20)
    assert int(ht.sum().item()) == 20
    assert bool(ht[pos_s].all().item())
    assert bool(ht[:5].all().item())
    assert bool(ht[75:80].all().item())
    assert not bool(ht[90:].any().item())


@pytest.mark.parametrize("selector", ["attention", "head_tail", "local", "stopgrad"])
def test_dropin_api_selectors_and_forward_loss_parity(selector: str) -> None:
    torch.manual_seed(11)
    model_dense = _tiny_qwen3(seed=11)
    model_cdwb = copy.deepcopy(model_dense)

    input_ids = torch.randint(0, 128, (1, 64), dtype=torch.long)
    labels = torch.full_like(input_ids, -100)
    labels[:, 54:] = input_ids[:, 54:]

    dense_loss = model_dense(input_ids=input_ids, labels=labels).loss

    cfg = CDWBConfig(
        budget_ratio=0.25,
        selector=selector,  # type: ignore[arg-type]
        min_seq_len=16,
        kv_storage="exact",
        backend="ref",
    )
    enable_cdwb(model_cdwb, cfg)
    out = model_cdwb(input_ids=input_ids, labels=labels)
    out.loss.backward()
    stats = get_cdwb_stats(model_cdwb)
    assert stats is not None and stats.last_step is not None
    assert stats.last_step.used_cdwb is True
    assert torch.allclose(out.loss.detach(), dense_loss.detach(), atol=1e-4, rtol=1e-4)
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model_cdwb.parameters())
    disable_cdwb(model_cdwb)


def test_dropin_api_online_select_single_pass() -> None:
    torch.manual_seed(13)
    model_dense = _tiny_qwen3(seed=13)
    model_online = copy.deepcopy(model_dense)

    input_ids = torch.randint(0, 128, (1, 64), dtype=torch.long)
    labels = torch.full_like(input_ids, -100)
    labels[:, 54:] = input_ids[:, 54:]

    dense_loss = model_dense(input_ids=input_ids, labels=labels).loss

    cfg = CDWBConfig(
        budget_ratio=0.25,
        selector="attention",
        online_select=True,
        nested=True,
        min_seq_len=16,
        kv_storage="exact",
        backend="ref",
    )
    enable_cdwb(model_online, cfg)
    out = model_online(input_ids=input_ids, labels=labels)
    out.loss.backward()
    stats = get_cdwb_stats(model_online)
    assert stats is not None and stats.last_step is not None
    assert stats.last_step.used_cdwb is True
    assert torch.allclose(out.loss.detach(), dense_loss.detach(), atol=1e-4, rtol=1e-4)
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model_online.parameters())
    disable_cdwb(model_online)


def test_merge_and_detach_lora_warns_on_bf16_truncation_and_preserves_fp32() -> None:
    # 1. Tiny FP32 delta merged into BF16 triggers half-ULP truncation warning.
    model_bf16 = _tiny_qwen3(seed=21, dtype=torch.bfloat16)
    attach_lora(model_bf16, rank=4, alpha=8.0, seed=21)
    with torch.no_grad():
        for _, m in lora_modules(model_bf16):
            m.base.weight.fill_(0.05)
            m.lora_A.fill_(1e-2)
            m.lora_B.fill_(1e-3)  # scaling=2, rank=4 -> delta = 2 * 4 * 1e-5 = 8e-5 < BF16 half-ULP (~1.2e-4)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep_bf16 = merge_and_detach_lora(model_bf16, target_dtype=None, warn_bf16_truncation=True)
    assert rep_bf16["merged_count"] > 0
    assert rep_bf16["truncated_delta_frac"] > 0.90
    assert any("half-ULP truncation" in str(w.message) for w in caught)
    assert len(lora_modules(model_bf16)) == 0

    # 2. Exporting to float32 preserves tiny deltas with zero truncation and matches adapter logits.
    model_fp32_out = _tiny_qwen3(seed=22, dtype=torch.bfloat16)
    attach_lora(model_fp32_out, rank=4, alpha=8.0, seed=22)
    with torch.no_grad():
        for _, m in lora_modules(model_fp32_out):
            m.lora_A.normal_(0.0, 0.05)
            m.lora_B.normal_(0.0, 0.01)
    sample_ids = torch.randint(0, 128, (1, 16), dtype=torch.long)

    rep_fp32 = merge_and_detach_lora(
        model_fp32_out,
        target_dtype=torch.float32,
        verify_sample_input=sample_ids,
    )
    assert rep_fp32["merged_count"] > 0
    assert rep_fp32["truncated_delta_frac"] == 0.0
    assert rep_fp32["max_logit_diff"] is not None
    assert rep_fp32["max_logit_diff"] < 1e-2
    assert len(lora_modules(model_fp32_out)) == 0


def test_triton_launch_config_avoids_sm80_smem_spill_and_bf16_ieee() -> None:
    from cdwb.kernels.sparse_flash_bwd import _select_triton_launch_config

    dev = torch.device("cpu")
    # Hopper (SM90): keeps fast 128x64 3-stage BF16 pipeline without "ieee"
    bm, bn, nw, ns, prec = _select_triton_launch_config(dev, torch.bfloat16, 128, kernel="dq", cc_override=(9, 0))
    assert (bm, bn, nw, ns, prec) == (64, 128, 4, 3, "tf32")

    # Ampere (SM80): caps BLOCK_N=64 and num_stages=2 to avoid 164 KB SMEM / register spill
    bm, bn, nw, ns, prec = _select_triton_launch_config(dev, torch.bfloat16, 128, kernel="dq", cc_override=(8, 0))
    assert (bm, bn, nw, ns, prec) == (64, 64, 4, 2, "tf32")

    # dkv on SM80 also caps num_stages=2
    bm, bn, nw, ns, prec = _select_triton_launch_config(dev, torch.bfloat16, 128, kernel="dkv", cc_override=(8, 0))
    assert (bm, bn, nw, ns, prec) == (64, 64, 4, 2, "tf32")

    # FP32 retains "ieee" exactness
    bm, bn, nw, ns, prec = _select_triton_launch_config(dev, torch.float32, 128, kernel="dq", cc_override=(9, 0))
    assert (bm, bn, nw, ns, prec) == (64, 64, 4, 2, "ieee")
