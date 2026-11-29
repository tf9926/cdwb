"""Tests for the GRPO pilot (`scripts/run_grpo_pilot.py`) and LoRA adapters (`cdwb/lora.py`).

Everything runs on CPU with tiny randomly initialised models and a synthetic token-level task;
nothing is downloaded. Real-model / GPU behaviour is NOT covered here.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cdwb.gate_stats import FAIL, INCONCLUSIVE, PASS, paired_binary_comparison
from cdwb.hooks import (
    CDWBContext,
    _detach_inactive,
    extract_layer_attentions_for_queries,
    verify_inactive_grad_zero,
)
from cdwb.lora import (
    DEFAULT_LORA_TARGETS,
    LoRALinear,
    attach_lora,
    count_lora_parameters,
    detach_lora,
    load_lora_state_dict,
    lora_disabled,
    lora_modules,
    lora_parameters,
    lora_state_dict,
    planned_lora_parameter_count,
    reset_lora,
)
from cdwb.rollouts import sample_group
from cdwb.selection import select_decision_tokens

REPO_ROOT = Path(__file__).resolve().parent.parent
# The override exists only so that mutated copies of the script can be run against these tests.
SCRIPT = Path(os.environ.get("CDWB_GRPO_PILOT_SCRIPT", REPO_ROOT / "scripts" / "run_grpo_pilot.py"))


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location("cdwb_grpo_pilot_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gp = _load_script()
CPU = torch.device("cpu")
SEQ_LEN = 24
VOCAB = 64


def _args(tmp_path: Path, *extra: str) -> Any:
    return gp.parse_args(["--tiny-debug", "--output-dir", str(tmp_path), "--n-boot", "400", *extra])


def _tiny(arch: str = "qwen2", seed: int = 0, vocab: int = VOCAB) -> torch.nn.Module:
    return gp.build_tiny_model(seed, CPU, vocab, arch)


def _randomize_lora_b(model: torch.nn.Module, scale: float = 0.05, seed: int = 0) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _name, mod in lora_modules(model):
            mod.lora_B.copy_(torch.randn(mod.lora_B.shape, generator=gen) * scale)


def _ids(seed: int = 0, seq_len: int = SEQ_LEN, vocab: int = VOCAB) -> torch.Tensor:
    return torch.randint(0, vocab, (1, seq_len), generator=torch.Generator().manual_seed(seed))


DECISIONS = torch.tensor([20, 22])
ACTIVE = [3, 10, 19, 20, 21, 22]


def _mask(seq_len: int = SEQ_LEN) -> torch.Tensor:
    mask = torch.zeros(seq_len, dtype=torch.bool)
    mask[ACTIVE] = True
    return mask


def _loss_on_s(logits: torch.Tensor) -> torch.Tensor:
    """A loss supported only on the decision tokens (subset of the active set)."""
    return logits[0, DECISIONS].logsumexp(-1).sum() + logits[0, DECISIONS, 5].sum()


def _adapter_grads(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}


# ======================================================================================
# LoRA: correctness and transparency to the CDWB hooks
# ======================================================================================

@pytest.mark.parametrize("arch", ["qwen2", "qwen3"])
def test_lora_zero_init_is_exact_identity_and_only_adapters_train(arch: str) -> None:
    model = _tiny(arch)
    ids = _ids()
    with torch.no_grad():
        base_logits = model(input_ids=ids).logits.clone()
    planned = planned_lora_parameter_count(model, rank=4)
    names = attach_lora(model, rank=4, alpha=8.0, seed=1)
    assert len(names) == 3 * len(DEFAULT_LORA_TARGETS)  # 3 layers x 7 projections
    assert count_lora_parameters(model) == planned
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, base_logits)  # B = 0 -> exact base function
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.endswith(("lora_A", "lora_B")) for n in trainable)
    assert all(p.dtype == torch.float32 for p in lora_parameters(model))
    wrapper = model.model.layers[0].self_attn.k_proj
    assert isinstance(wrapper, LoRALinear)
    assert wrapper.out_features == wrapper.base.out_features and wrapper.in_features == wrapper.base.in_features
    assert wrapper.weight is wrapper.base.weight
    with pytest.raises(ValueError):
        attach_lora(model, rank=4)  # already attached


@pytest.mark.parametrize("arch", ["qwen2", "qwen3"])
def test_cdwb_is_transparent_to_lora_adapters(arch: str) -> None:
    """Non-zero adapters: forward bit-identical under CDWBContext, inactive hidden grads exactly 0,
    and an all-True mask reproduces the dense adapter gradients."""
    model = _tiny(arch)
    ids = _ids()
    with torch.no_grad():
        base_logits = model(input_ids=ids).logits.clone()
    attach_lora(model, rank=4, alpha=8.0, seed=1)
    _randomize_lora_b(model)
    mask = _mask()

    model.zero_grad()
    dense_logits = model(input_ids=ids).logits
    assert float((dense_logits.detach() - base_logits).abs().max()) > 1e-3  # the adapter path is live
    _loss_on_s(dense_logits).backward()
    dense = _adapter_grads(model)
    assert dense and all(float(g.abs().max()) > 0 for n, g in dense.items() if n.endswith("lora_A"))

    model.zero_grad()
    with CDWBContext(model, mask, record_hidden_grads=True) as ctx:
        cdwb_logits = model(input_ids=ids).logits
        _loss_on_s(cdwb_logits).backward()
    assert torch.equal(cdwb_logits, dense_logits)  # bit-identical forward
    is_zero, max_inactive = verify_inactive_grad_zero(ctx.hidden_grads, mask, atol=0.0)
    assert is_zero and max_inactive == 0.0 and len(ctx.hidden_grads) == 3
    cdwb = _adapter_grads(model)
    assert max(float((cdwb[n] - dense[n]).abs().max()) for n in dense) > 1e-4  # truncation is real

    # Control: without the detach (all-True mask) the same "inactive" positions DO carry gradient.
    model.zero_grad()
    all_true = torch.ones(SEQ_LEN, dtype=torch.bool)
    with CDWBContext(model, all_true, record_hidden_grads=True) as ctx_all:
        _loss_on_s(model(input_ids=ids).logits).backward()
    leaked, max_dense_inactive = verify_inactive_grad_zero(ctx_all.hidden_grads, mask, atol=0.0)
    assert not leaked and max_dense_inactive > 1e-6
    full = _adapter_grads(model)
    assert set(full) == set(dense)
    for name in dense:
        assert torch.equal(full[name], dense[name]), name  # all-True mask == dense gradients


def test_detaching_only_the_base_linear_would_leak_through_the_adapter() -> None:
    """Negative control for the design: if the detach saw `base(x)` instead of the wrapper output
    (base + adapter), inactive tokens would still receive gradient through the adapter path."""
    model = _tiny("qwen2")
    ids = _ids()
    attach_lora(model, rank=4, alpha=8.0, seed=1)
    _randomize_lora_b(model)
    mask = _mask()
    handles = []
    for layer in model.model.layers:
        for name in ("k_proj", "v_proj"):
            base = getattr(layer.self_attn, name).base
            handles.append(base.register_forward_hook(lambda _m, _i, out: _detach_inactive(out, mask, layout="BTD")))
    try:
        with CDWBContext(model, torch.ones(SEQ_LEN, dtype=torch.bool), record_hidden_grads=True) as ctx:
            _loss_on_s(model(input_ids=ids).logits).backward()
    finally:
        for h in handles:
            h.remove()
    is_zero, max_inactive = verify_inactive_grad_zero(ctx.hidden_grads, mask, atol=0.0)
    assert not is_zero and max_inactive > 1e-8


@pytest.mark.parametrize("arch", ["qwen2", "qwen3"])
def test_attention_extraction_uses_adapted_projections(arch: str) -> None:
    """`extract_layer_attentions_for_queries` on the wrapped model equals the model with the
    adapters MERGED into the weights, and differs from the base model."""
    model = _tiny(arch)
    ids = _ids()
    base_attn = extract_layer_attentions_for_queries(model, ids, query_indices=DECISIONS, head_reduce="mean")
    attach_lora(model, rank=4, alpha=8.0, seed=1)
    _randomize_lora_b(model, scale=0.2)
    lora_attn = extract_layer_attentions_for_queries(
        model, ids, query_indices=DECISIONS, head_reduce="mean", query_chunk_size=1
    )
    merged = copy.deepcopy(model)
    with torch.no_grad():
        for _name, mod in lora_modules(merged):
            mod.base.weight.add_(mod.delta_weight())
    assert detach_lora(merged) == 3 * len(DEFAULT_LORA_TARGETS)
    assert not lora_modules(merged)
    merged_attn = extract_layer_attentions_for_queries(merged, ids, query_indices=DECISIONS, head_reduce="mean")
    assert len(lora_attn) == 3 and tuple(lora_attn[0].shape) == (1, 2, SEQ_LEN)
    for a, b in zip(lora_attn, merged_attn):
        assert torch.allclose(a, b, atol=1e-5)
    assert max(float((a - b).abs().max()) for a, b in zip(lora_attn[1:], base_attn[1:])) > 1e-4
    with torch.no_grad():
        assert torch.allclose(model(input_ids=ids).logits, merged(input_ids=ids).logits, atol=1e-4)


def test_lora_disable_reset_and_state_dict_roundtrip() -> None:
    model = _tiny("qwen2")
    ids = _ids()
    with torch.no_grad():
        base_logits = model(input_ids=ids).logits.clone()
    attach_lora(model, rank=4, alpha=8.0, seed=3)
    init_state = lora_state_dict(model)
    _randomize_lora_b(model)
    with torch.no_grad():
        adapted = model(input_ids=ids).logits.clone()
        with lora_disabled(model):
            assert torch.equal(model(input_ids=ids).logits, base_logits)  # reference policy = base
        assert torch.equal(model(input_ids=ids).logits, adapted)  # flags restored
    trained_state = lora_state_dict(model)
    reset_lora(model, seed=3)
    again = lora_state_dict(model)
    assert all(torch.equal(again[k], init_state[k]) for k in init_state)  # deterministic re-init
    reset_lora(model, seed=4)
    other = lora_state_dict(model)
    assert any(not torch.equal(other[k], init_state[k]) for k in init_state if k.endswith("lora_A"))
    load_lora_state_dict(model, trained_state)
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, adapted)
    with pytest.raises(ValueError):
        load_lora_state_dict(model, {"nope": torch.zeros(1)})


@pytest.mark.parametrize("arch", ["qwen2", "qwen3"])
def test_lora_cdwb_gradients_survive_activation_checkpointing(arch: str) -> None:
    """Body-level forward + checkpointing (the script's training path) gives the same CDWB adapter
    gradients as the plain model-level forward, with exact isolation."""
    model = _tiny(arch)
    ids = _ids()
    attach_lora(model, rank=4, alpha=8.0, seed=1)
    _randomize_lora_b(model)
    mask = _mask()
    model.zero_grad()
    with CDWBContext(model, mask) as _ctx:
        plain_logits = model(input_ids=ids).logits
        _loss_on_s(plain_logits).backward()
    plain = _adapter_grads(model)

    model.activation_checkpointing_enable()
    model.train()
    model.zero_grad()
    with CDWBContext(model.model, mask, record_hidden_grads=True, hidden_grad_reduce="token_norm") as ctx:
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        logits = model.lm_head(hidden)
        _loss_on_s(logits).backward()  # backward inside the context
    assert torch.equal(logits, plain_logits)
    assert verify_inactive_grad_zero(ctx.hidden_grads, mask, atol=0.0) == (True, 0.0)
    assert len(ctx.hidden_grads) == 3
    ckpt = _adapter_grads(model)
    for name in plain:
        assert torch.allclose(ckpt[name], plain[name], atol=1e-7), name


def test_lora_on_bf16_base_trains_float32_adapters() -> None:
    """Frozen bf16 base + float32 adapters (the GPU configuration, here on CPU)."""
    model = _tiny("qwen3").to(torch.bfloat16)
    attach_lora(model, rank=4, alpha=8.0, seed=1)
    _randomize_lora_b(model)
    ids = _ids()
    mask = _mask()
    with CDWBContext(model, mask, record_hidden_grads=True, hidden_grad_reduce="token_norm") as ctx:
        logits = model(input_ids=ids).logits
        assert logits.dtype == torch.bfloat16
        _loss_on_s(logits.float()).backward()
    assert verify_inactive_grad_zero(ctx.hidden_grads, mask, atol=0.0)[0]
    for p in lora_parameters(model):
        assert p.dtype == torch.float32 and p.grad is not None and p.grad.dtype == torch.float32
        assert bool(torch.isfinite(p.grad).all())
    assert any(float(p.grad.abs().max()) > 0 for p in lora_parameters(model))
    assert all(p.dtype == torch.bfloat16 for p in model.parameters() if not p.requires_grad)
    assert gp.assert_trainable_float32(model) == count_lora_parameters(model)


def test_lora_float32_compute_matches_default_on_float32_base() -> None:
    a, b = _tiny("qwen2"), _tiny("qwen2")
    attach_lora(a, rank=4, seed=1)
    attach_lora(b, rank=4, seed=1, compute_in_float32=True)
    _randomize_lora_b(a)
    _randomize_lora_b(b)
    ids = _ids()
    with torch.no_grad():
        assert torch.allclose(a(input_ids=ids).logits, b(input_ids=ids).logits, atol=1e-6)


# ======================================================================================
# "The optimizer actually moved the weights" guard
# ======================================================================================

def _one_adamw_step(param: torch.nn.Parameter, lr: float, forward_dtype: torch.dtype | None = None) -> dict[str, Any]:
    gen = torch.Generator().manual_seed(1)
    monitor = gp.WeightChangeMonitor([("w", param)], forward_dtype=forward_dtype)
    opt = torch.optim.AdamW([param], lr=lr, weight_decay=0.0)
    param.grad = torch.randn(param.shape, generator=gen).to(param.dtype)
    monitor.observe_grads()
    monitor.before_step()
    opt.step()
    return monitor.after_step()


def test_weight_guard_fires_on_bf16_trainable_parameters_and_passes_on_float32() -> None:
    values = torch.randn(20_000, generator=torch.Generator().manual_seed(0)) * 0.02
    bad = _one_adamw_step(torch.nn.Parameter(values.to(torch.bfloat16)), lr=1e-5)
    ok_bad, detail = gp.check_weights_moved(bad, 0.5)
    assert bad["frac_changed_given_grad"] < 0.4 and not ok_bad, detail  # bf16 swallows the update
    good = _one_adamw_step(torch.nn.Parameter(values.clone()), lr=1e-5)
    ok_good, _ = gp.check_weights_moved(good, 0.5)
    assert good["frac_changed_given_grad"] > 0.99 and ok_good
    assert good["rel_update_norm"] == pytest.approx(1e-5 / 0.02, rel=0.2)


def test_weight_guard_uses_forward_precision() -> None:
    """Float32 master weights on the bf16 grid (a bf16 checkpoint) under a bf16-rounding forward:
    the stored values move but the values the forward sees mostly do not -> guard fails."""
    values = (torch.randn(20_000, generator=torch.Generator().manual_seed(0)) * 0.02).to(torch.bfloat16).float()
    stats = _one_adamw_step(torch.nn.Parameter(values.clone()), lr=1e-5, forward_dtype=torch.bfloat16)
    assert stats["frac_changed_given_grad"] > 0.99
    assert stats["frac_changed_given_grad_forward"] < 0.4
    assert not gp.check_weights_moved(stats, 0.5)[0]
    stats32 = _one_adamw_step(torch.nn.Parameter(values.clone()), lr=1e-5, forward_dtype=None)
    assert gp.check_weights_moved(stats32, 0.5)[0]


def test_weight_guard_handles_no_step_zero_lr_and_missing_gradients() -> None:
    assert gp.check_weights_moved(None, 0.5) == (False, "no optimizer step was taken")
    param = torch.nn.Parameter(torch.randn(100))
    zero_lr = _one_adamw_step(param, lr=0.0)
    assert zero_lr["frac_changed_given_grad"] == 0.0 and not gp.check_weights_moved(zero_lr, 0.5)[0]
    monitor = gp.WeightChangeMonitor([("w", torch.nn.Parameter(torch.randn(10)))])
    monitor.before_step()
    no_grad_stats = monitor.after_step()
    assert no_grad_stats["frac_changed_given_grad"] is None
    assert not gp.check_weights_moved(no_grad_stats, 0.5)[0]
    # large tensors are sub-sampled, small ones watched completely
    big = gp.WeightChangeMonitor([("big", torch.nn.Parameter(torch.zeros(300_000)))], max_elems_per_tensor=1000)
    assert big.num_watched == 1000 and big.total_elements == 300_000


def test_assert_trainable_float32_rejects_low_precision_trainables() -> None:
    model = _tiny("qwen2").to(torch.bfloat16)
    with pytest.raises(RuntimeError, match="not float32"):
        gp.assert_trainable_float32(model)
    assert gp.assert_trainable_float32(_tiny("qwen2")) > 0


def test_run_aborts_when_the_optimizer_cannot_move_the_weights(tmp_path: Path) -> None:
    args = _args(tmp_path, "--num-steps", "2", "--lr", "0", "--modes", "grpo_80_20", "--eval-size", "4")
    with pytest.raises(gp.WeightsDidNotMoveError):
        gp.run(args)
    data = json.loads((tmp_path / gp.RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert data["complete"] is False and data["error"]["type"] == "WeightsDidNotMoveError"
    assert "verdict" not in data
    assert gp.main(["--tiny-debug", "--output-dir", str(tmp_path), "--num-steps", "2", "--lr", "0",
                    "--modes", "grpo_80_20", "--eval-size", "4"]) == 3


def test_full_mode_with_bf16_rounded_forward_is_caught(tmp_path: Path) -> None:
    """Float32 master weights under a bf16-autocast forward at lr 1e-5 (the reviewed failure mode
    in its mixed-precision form): the stored weights all move, but most of them do not change at
    the precision the forward uses, so the guard aborts. A float32 forward passes."""
    common = ("--num-steps", "2", "--train-mode", "full", "--lr", "1e-5", "--modes", "grpo_80_20", "--eval-size", "4")
    with pytest.raises(gp.WeightsDidNotMoveError, match="forward precision"):
        gp.run(_args(tmp_path, *common, "--amp", "bf16"))
    data = json.loads((tmp_path / gp.RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert data["precision"]["forward_param_dtype"] == "torch.bfloat16" and data["complete"] is False
    # Not aborting (threshold 0) shows the two numbers behind the decision.
    lenient = gp.run(_args(tmp_path, *common, "--amp", "bf16", "--min-weight-change-frac", "0"))
    first = lenient["runs"]["grpo_80_20"]["weight_change_first_step"]
    assert first["frac_changed_given_grad"] > 0.99 and first["frac_changed_given_grad_forward"] < 0.4
    moved = [p for p in lenient["verdict"]["preconditions"] if "moved the weights" in p["name"]][0]
    assert moved["passed"] is True  # the user-set threshold 0 is honoured and recorded in the detail
    # Default for full mode (--amp auto) is a float32 forward: every element with gradient moves.
    res = gp.run(_args(tmp_path, *common))
    first32 = res["runs"]["grpo_80_20"]["weight_change_first_step"]
    assert res["precision"]["autocast"] is None and res["precision"]["forward_param_dtype"] == "torch.float32"
    assert first32["ok"] is True and first32["frac_changed_given_grad_forward"] > 0.99
    assert first32["rel_update_norm"] > 0


# ======================================================================================
# Policy bundle: modes, identical starts, memory-based mode choice
# ======================================================================================

@pytest.mark.parametrize("mode", ["full", "lora"])
def test_reset_restores_identical_initial_weights(tmp_path: Path, mode: str) -> None:
    args = _args(tmp_path, "--train-mode", mode)
    bundle = gp.setup_policy(_tiny("qwen2"), None, CPU, mode, args)
    bundle.reset(7)
    start = [p.detach().clone() for _, p in gp.trainable_named_parameters(bundle.model)]
    sig = gp.WeightChangeMonitor(gp.trainable_named_parameters(bundle.model)).initial_signature()
    with torch.no_grad():
        for _, p in gp.trainable_named_parameters(bundle.model):
            p.add_(torch.randn_like(p) * 0.1)  # "training"
    moved = gp.WeightChangeMonitor(gp.trainable_named_parameters(bundle.model)).initial_signature()
    assert not gp.signatures_equal(sig, moved)
    bundle.reset(7)
    for a, (_, p) in zip(start, gp.trainable_named_parameters(bundle.model)):
        assert torch.equal(a, p)
    again = gp.WeightChangeMonitor(gp.trainable_named_parameters(bundle.model)).initial_signature()
    assert gp.signatures_equal(sig, again)
    if mode == "lora":
        assert bundle.ref_model is None  # reference = adapters off, no second copy of the weights
        assert all(not p.requires_grad for n, p in bundle.model.named_parameters() if "lora_" not in n)
        bundle.reset(8)
        other = gp.WeightChangeMonitor(gp.trainable_named_parameters(bundle.model)).initial_signature()
        assert not gp.signatures_equal(sig, other)  # the adapter init depends on the seed
    else:
        assert bundle.ref_model is not None and bundle.ref_model is not bundle.model  # exactly two copies
        assert all(not p.requires_grad for p in bundle.ref_model.parameters())
    assert all(p.dtype == torch.float32 for _, p in gp.trainable_named_parameters(bundle.model))


def test_reference_policy_is_the_initial_policy_in_both_modes(tmp_path: Path) -> None:
    ids = _ids()
    positions = torch.arange(SEQ_LEN - 1)
    for mode in ("full", "lora"):
        args = _args(tmp_path, "--train-mode", mode)
        model = _tiny("qwen2")
        with torch.no_grad():
            base_lp = F.log_softmax(model(input_ids=ids).logits[0, :-1], dim=-1).gather(-1, ids[0, 1:, None]).squeeze(-1)
        bundle = gp.setup_policy(model, None, CPU, mode, args)
        with torch.no_grad():
            for _, p in gp.trainable_named_parameters(bundle.model):
                p.add_(torch.randn_like(p) * 0.05)
        cur_lp, _ = gp.score_positions(bundle, bundle.body, bundle.head, ids, positions=positions)
        assert float((cur_lp - base_lp).abs().max()) > 1e-3  # the policy moved
        with bundle.reference() as (ref_body, ref_head):
            ref_lp, _ = gp.score_positions(bundle, ref_body, ref_head, ids, positions=positions)
        assert torch.allclose(ref_lp, base_lp, atol=1e-5)  # the reference did not
        again, _ = gp.score_positions(bundle, bundle.body, bundle.head, ids, positions=positions)
        assert torch.equal(again, cur_lp)  # adapters re-enabled after the reference scope


def test_train_mode_choice_and_amp_resolution() -> None:
    model = _tiny("qwen2")
    kwargs = dict(device=CPU, seq_len=64, group_size=4, rollout_batch_size=None, top_frac=0.1, lora_rank=4,
                  lora_targets=DEFAULT_LORA_TARGETS, amp="auto", grad_checkpointing=False, headroom=0.8)
    roomy = gp.estimate_memory(model, device_total_bytes=8 * 1024 ** 3, **kwargs)
    tight = gp.estimate_memory(model, device_total_bytes=1024 ** 2, **kwargs)  # 1 MiB "device"
    assert roomy["full_fits"] is True and tight["full_fits"] is False and roomy["measured"] is False
    assert roomy["full"]["model_state_gib"] > roomy["lora"]["model_state_gib"]
    assert roomy["n_lora_params"] == planned_lora_parameter_count(model, rank=4)
    assert gp.choose_train_mode("auto", roomy) == "full"
    assert gp.choose_train_mode("auto", tight) == "lora"
    assert gp.choose_train_mode("lora", roomy) == "lora"
    with pytest.raises(RuntimeError, match="does not fit"):
        gp.choose_train_mode("full", tight)
    assert gp.choose_train_mode("full", tight, skip_memory_check=True) == "full"
    ckpt = gp.estimate_memory(model, device_total_bytes=8 * 1024 ** 3, **{**kwargs, "grad_checkpointing": True})
    assert ckpt["lora"]["training_activations_gib"] < roomy["lora"]["training_activations_gib"]
    cuda = torch.device("cuda")
    assert gp.resolve_amp("auto", cuda, "lora") is True
    assert gp.resolve_amp("auto", cuda, "full") is False  # float32 forward for float32 master weights
    assert gp.resolve_amp("auto", CPU, "lora") is False
    assert gp.resolve_amp("bf16", CPU, "full") is True and gp.resolve_amp("off", cuda, "lora") is False


def test_grad_checkpointing_is_refused_with_active_dropout(tmp_path: Path) -> None:
    model = _tiny("qwen2")
    model.config.attention_dropout = 0.1
    args = _args(tmp_path, "--grad-checkpointing")
    with pytest.raises(ValueError, match="dropout"):
        gp.setup_policy(model, None, CPU, "full", args)
    assert gp.active_dropout_sources(_tiny("qwen2")) == []


# ======================================================================================
# Scoring, decision tokens, loss
# ======================================================================================

def test_chunked_scoring_matches_full_logits_and_library_decision_tokens(tmp_path: Path) -> None:
    args = _args(tmp_path, "--head-chunk", "5")
    model = _tiny("qwen3")
    ids = _ids(seq_len=40)
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0]
    log_probs = F.log_softmax(logits[:-1].float(), dim=-1)
    want_lp = log_probs.gather(-1, ids[0, 1:, None]).squeeze(-1)
    want_ent = -(log_probs.exp() * log_probs).sum(-1)
    bundle = gp.setup_policy(model, None, CPU, "full", args)
    assert gp.verify_head_split(bundle, ids) < 1e-5
    lp, ent = gp.score_positions(bundle, bundle.body, bundle.head, ids, want_entropy=True)
    assert lp.dtype == torch.float32 and tuple(lp.shape) == (39,)
    assert torch.allclose(lp, want_lp, atol=1e-5) and torch.allclose(ent, want_ent, atol=1e-5)
    sub = torch.tensor([3, 17, 38])
    lp_sub, none = gp.score_positions(bundle, bundle.body, bundle.head, ids, positions=sub)
    assert none is None and torch.allclose(lp_sub, want_lp[sub], atol=1e-5)
    for top_frac, start in ((0.1, 8), (0.5, 20), (1.0, 0), (0.05, 38)):
        mine = gp.select_decision_positions(ent, top_frac, start)
        lib = select_decision_tokens(logits[:-1], top_frac=top_frac, response_start=start)
        assert torch.equal(mine, lib)
    assert gp.select_decision_positions(ent, 0.1, 39).numel() == 0


def _prepared_items(tmp_path: Path, arm: str, mode: str = "full", extra: tuple[str, ...] = ()) -> tuple[Any, Any, list[Any], list[Any]]:
    args = _args(tmp_path, "--train-mode", mode, "--tiny-vocab-size", "16", "--max-new-tokens", "12",
                 "--top-frac", "0.3", "--kl-coef", "0.05", *extra)
    args.lr = 1e-3
    train, _evals = gp.make_tiny_tasks(4, 4, seed=0, vocab_size=16, num_targets=2)
    bundle = gp.setup_policy(_tiny("qwen2", vocab=16), None, CPU, mode, args)
    bundle.reset(0)
    if mode == "lora":
        _randomize_lora_b(bundle.model)
    rollouts = []
    for k, task in enumerate(train):
        group = sample_group(bundle.model, None, task, 6, max_new_tokens=12, seed=100 + k, eos_token_ids=[1])
        rollouts.extend(group.rollouts)
    items = []
    for i, r in enumerate(rollouts):
        r.advantage = 1.0 if i % 2 == 0 else -0.7
        item = gp.prepare_rollout(bundle, r, arm, args, sel_seed=i)
        if item is not None:
            items.append((r, item))
    return args, bundle, [r for r, _ in items], [it for _, it in items]


def test_no_padding_and_no_prompt_tokens_reach_the_loss(tmp_path: Path) -> None:
    """Variable-length EOS-terminated rollouts: every loss target is a generated token of the
    unpadded sequence, nothing follows the EOS, and S is a subset of U."""
    _args_, _bundle, rollouts, items = _prepared_items(tmp_path, "cdwb")
    lengths = {r.seq_len for r in rollouts}
    assert len(lengths) > 1, "the test needs rollouts of different lengths"
    assert any(r.finish_reason == "eos" for r in rollouts) and any(r.finish_reason == "length" for r in rollouts)
    for r, item in zip(rollouts, items):
        ids = r.input_ids
        seq_len, prompt_len = int(ids.shape[1]), int(r.response_start)
        assert tuple(ids.shape) == (1, seq_len) and seq_len == prompt_len + r.response_len
        response = ids[0, prompt_len:].tolist()
        if r.finish_reason == "eos":
            assert response[-1] == 1 and 1 not in response[:-1]  # cut AT the first EOS, nothing after
        else:
            assert 1 not in response and len(response) == 12
        assert item.input_ids is ids  # the loss sees exactly the unpadded rollout tensor
        assert int(item.s_idx.min()) >= prompt_len - 1 and int(item.s_idx.max()) <= seq_len - 2
        target_positions = item.s_idx + 1
        assert int(target_positions.min()) >= prompt_len and int(target_positions.max()) <= seq_len - 1
        assert torch.equal(item.targets, ids[0, target_positions])
        assert item.active_mask is not None and tuple(item.active_mask.shape) == (seq_len,)
        assert bool(item.active_mask[item.s_idx].all())
        assert item.old_lp.dtype == torch.float32 and item.ref_lp is not None
        assert bool(torch.isfinite(item.old_lp).all())


@pytest.mark.parametrize("arm", ["grpo_80_20", "cdwb", "random_u"])
def test_rollout_loss_matches_a_naive_full_logits_implementation(tmp_path: Path, arm: str) -> None:
    args, bundle, _rollouts, items = _prepared_items(tmp_path, arm)
    item = items[0]
    params = [p for _, p in gp.trainable_named_parameters(bundle.model)]
    bundle.model.zero_grad()
    stats = gp.rollout_loss_backward(bundle, item, args, scale=0.5, check_isolation=item.active_mask is not None)
    mine = [p.grad.detach().clone() for p in params]
    assert stats["max_abs_log_ratio"] < 1e-5  # old log-probs come from the same weights
    if item.active_mask is not None:
        assert stats["max_inactive_grad"] == 0.0

    def _naive() -> torch.Tensor:
        logits = bundle.model(input_ids=item.input_ids, use_cache=False).logits[0]
        lp = F.log_softmax(logits[:-1].float(), dim=-1).gather(-1, item.input_ids[0, 1:, None]).squeeze(-1)
        cur = lp[item.s_idx]
        ratio = torch.exp(cur - item.old_lp)
        adv = item.advantage
        pg = -torch.minimum(ratio * adv, torch.clamp(ratio, 1 - args.clip_eps, 1 + args.clip_eps) * adv).mean()
        d = item.ref_lp - cur
        return (pg + args.kl_coef * (torch.exp(d) - d - 1.0).mean()) * 0.5

    bundle.model.zero_grad()
    if item.active_mask is None:
        loss = _naive()
        loss.backward()
    else:
        with CDWBContext(bundle.model, item.active_mask):
            loss = _naive()
            loss.backward()
    assert float(loss.detach()) == pytest.approx(stats["loss"], abs=1e-6)
    for a, p in zip(mine, params):
        assert torch.allclose(a, p.grad, atol=1e-6)
    assert any(float(g.abs().max()) > 0 for g in mine)


def test_prepare_rollout_scores_with_current_policy_and_reference_policy(tmp_path: Path) -> None:
    """LoRA mode with non-zero adapters: `old_lp` comes from the adapted (current) policy, `ref_lp`
    from the same model with adapters off, and they differ."""
    _args_, bundle, rollouts, items = _prepared_items(tmp_path, "cdwb", mode="lora")
    assert bundle.ref_model is None
    for r, item in zip(rollouts[:4], items[:4]):
        ids = r.input_ids
        with torch.no_grad():
            cur = F.log_softmax(bundle.model(input_ids=ids).logits[0, :-1], dim=-1)
            with lora_disabled(bundle.model):
                ref = F.log_softmax(bundle.model(input_ids=ids).logits[0, :-1], dim=-1)
        tgt = ids[0, 1:, None]
        cur_lp, ref_lp = cur.gather(-1, tgt).squeeze(-1), ref.gather(-1, tgt).squeeze(-1)
        assert torch.allclose(item.old_lp, cur_lp[item.s_idx], atol=1e-5)
        assert torch.allclose(item.ref_lp, ref_lp[item.s_idx], atol=1e-5)
        assert float((item.old_lp - item.ref_lp).abs().max()) > 1e-4
        # S = highest-entropy positions of the CURRENT policy among response-predicting positions
        ent = -(cur.exp() * cur).sum(-1)
        start = r.response_start - 1
        k = item.s_idx.numel()
        assert k == max(1, math.ceil(0.3 * (ent.numel() - start)))
        assert float(ent[item.s_idx].min()) >= float(torch.topk(ent[start:], k).values.min()) - 1e-5


def test_selection_statistics_are_consistent(tmp_path: Path) -> None:
    for arm in ("cdwb", "random_u", "grpo_80_20"):
        _a, _b, rollouts, items = _prepared_items(tmp_path, arm, extra=("--target-ratio", "0.5"))
        for r, item in zip(rollouts, items):
            sel = item.selection
            total = sel["frac_u_decision"] + sel["frac_u_window"] + sel["frac_u_anchor"] + sel["frac_u_random"]
            if arm == "grpo_80_20":
                assert item.active_mask is None and sel["active_ratio"] == 1.0
                continue
            assert total == pytest.approx(1.0, abs=1e-9)
            assert sel["active_ratio"] == pytest.approx(float(item.active_mask.double().mean()), abs=1e-9)
            assert sel["active_ratio"] == pytest.approx(0.5, abs=0.08)
            if arm == "random_u":
                assert sel["frac_u_window"] == 0.0 and sel["frac_u_anchor"] == 0.0
            else:
                assert sel["frac_u_random"] == 0.0


# ======================================================================================
# Data
# ======================================================================================

def test_tiny_tasks_are_disjoint_and_training_on_math500_is_refused(tmp_path: Path) -> None:
    train, evals = gp.make_tiny_tasks(40, 30, seed=3, vocab_size=16, num_targets=2)
    assert len(train) == 40 and len(evals) == 30
    assert all(t.split == "train" for t in train) and all(t.split == "test" for t in evals)
    prompts = [t.prompt_ids for t in train + evals]
    assert len(set(prompts)) == 70
    assert all(t.target_token in (10, 11) and t.prompt_ids[2] == t.target_token for t in train + evals)
    with pytest.raises(ValueError):
        gp.make_tiny_tasks(10_000, 10, seed=0, vocab_size=16, num_targets=1)
    args = gp.parse_args(["--dataset", "math500", "--output-dir", str(tmp_path)])
    with pytest.raises(ValueError, match="evaluation-only"):
        gp.load_data(args)  # raises before any dataset access


# ======================================================================================
# Verdict logic (pure function, synthetic outcomes)
# ======================================================================================

def _fake_run(frac_moved: float = 1.0, n_groups: int = 40, n_degenerate: int = 8, ratio: float = 0.25,
              isolation: bool = True) -> dict[str, Any]:
    stats = {"frac_changed_given_grad": frac_moved, "frac_changed_given_grad_forward": frac_moved,
             "frac_changed": frac_moved, "rel_update_norm": 0.01, "forward_dtype": None}
    n_signal = n_groups - n_degenerate
    return {
        "weight_change_first_step": dict(stats),
        "weight_change_final": dict(stats),
        "rollouts": {"n_groups": n_groups, "n_degenerate_groups": n_degenerate, "n_signal_groups": n_signal,
                     "frac_signal_groups": n_signal / n_groups},
        "mean_active_ratio": ratio,
        "isolation_check": {"checked": isolation, "max_inactive_grad": 0.0},
    }


def _bernoulli(n: int, p: float, seed: int) -> list[bool]:
    return [bool(x) for x in np.random.default_rng(seed).random(n) < p]


def _flip(values: list[bool], frac: float, seed: int) -> list[bool]:
    rng = np.random.default_rng(seed)
    return [(not v) if rng.random() < frac else v for v in values]


def _verdict(tmp_path: Path, pre: list[bool], post: dict[str, list[bool]], *, extra: tuple[str, ...] = (),
             runs: dict[str, dict[str, Any]] | None = None, median_len: float = 2000.0,
             waive: bool = False) -> tuple[Any, dict[str, Any]]:
    args = _args(tmp_path, *extra)
    args.allow_short_regime = waive
    args.train_mode_resolved = "lora"
    regime = gp.regime_summary([median_len] * 10, 0.0, args)
    arm_runs = {arm: {0: (runs or {}).get(arm, _fake_run(ratio=1.0 if arm == "grpo_80_20" else 0.25))} for arm in post}
    n = len(pre)
    return gp.build_verdict(
        item_ids=[f"item-{i}" for i in range(n)], pre_correct=pre, post_correct={a: {0: c} for a, c in post.items()},
        arm_runs=arm_runs, regime=regime, args=args, trainable_float32=True, identical_start=True,
    )


def _precondition(verdict: Any, fragment: str) -> Any:
    matches = [p for p in verdict.preconditions if fragment in p.name]
    assert len(matches) == 1, [p.name for p in verdict.preconditions]
    return matches[0]


def test_verdict_is_inconclusive_when_the_dense_baseline_did_not_learn(tmp_path: Path) -> None:
    n = 3000
    pre = _bernoulli(n, 0.5, 0)
    dense = _flip(pre, 0.02, 1)  # same accuracy as before training, up to noise
    post = {"grpo_80_20": dense, "cdwb": list(dense), "random_u": _bernoulli(n, 0.2, 2)}
    verdict, _extras = _verdict(tmp_path, pre, post, extra=("--ni-margin", "0.05"))
    assert verdict.status == INCONCLUSIVE
    assert _precondition(verdict, "dense baseline improved").passed is False
    # the criteria on their own would look like a pass: that is exactly the vacuous case
    assert [c.status for c in verdict.criteria] == [PASS, PASS]
    assert "dense baseline improved" in verdict.reason


def test_verdict_passes_only_when_the_intervals_support_it(tmp_path: Path) -> None:
    n = 3000
    pre = _bernoulli(n, 0.3, 0)
    dense = _bernoulli(n, 0.6, 1)
    cdwb = _flip(dense, 0.01, 2)
    random_u = _bernoulli(n, 0.4, 3)
    post = {"grpo_80_20": dense, "cdwb": cdwb, "random_u": random_u}
    verdict, extras = _verdict(tmp_path, pre, post, extra=("--ni-margin", "0.05"))
    assert verdict.status == PASS, verdict.format()
    assert extras["scope"].startswith("long-rollout regime")
    power = extras["power"]["cdwb_vs_grpo_80_20"]
    assert power["used_ni_margin"] == 0.05 and power["spec_ni_margin"] == 0.005
    assert power["eval_items_needed_for_spec_bar"] > n  # the spec bar is not resolved by this run
    assert any("differs from the default" in note for note in verdict.notes)
    json.dumps(verdict.to_dict(), allow_nan=False)

    # Same data against the spec's 0.5-point bar: not resolvable at this size -> never PASS.
    spec_verdict, _ = _verdict(tmp_path, pre, post)
    assert spec_verdict.status == INCONCLUSIVE
    assert spec_verdict.criteria[0].status == INCONCLUSIVE

    # Identical outcomes on a small evaluation set must not pass a tight bar vacuously.
    small = 200
    same = _bernoulli(small, 0.6, 5)
    tiny_verdict, _ = _verdict(tmp_path, _bernoulli(small, 0.1, 4),
                               {"grpo_80_20": same, "cdwb": list(same), "random_u": _bernoulli(small, 0.2, 6)})
    assert tiny_verdict.criteria[0].status == INCONCLUSIVE and tiny_verdict.status == INCONCLUSIVE


def test_verdict_fails_when_cdwb_is_clearly_worse(tmp_path: Path) -> None:
    n = 3000
    pre = _bernoulli(n, 0.3, 0)
    post = {"grpo_80_20": _bernoulli(n, 0.6, 1), "cdwb": _bernoulli(n, 0.4, 2), "random_u": _bernoulli(n, 0.4, 3)}
    verdict, _ = _verdict(tmp_path, pre, post, extra=("--ni-margin", "0.05"))
    assert verdict.status == FAIL
    assert verdict.criteria[0].status == FAIL


def test_verdict_preconditions_block_a_pass(tmp_path: Path) -> None:
    n = 3000
    pre = _bernoulli(n, 0.3, 0)
    dense = _bernoulli(n, 0.6, 1)
    post = {"grpo_80_20": dense, "cdwb": _flip(dense, 0.01, 2), "random_u": _bernoulli(n, 0.4, 3)}
    extra = ("--ni-margin", "0.05")

    stuck = {"cdwb": _fake_run(frac_moved=0.1)}
    v, _ = _verdict(tmp_path, pre, post, extra=extra, runs=stuck)
    assert v.status == INCONCLUSIVE and _precondition(v, "moved the weights").passed is False

    no_signal = {"cdwb": _fake_run(n_groups=40, n_degenerate=38)}
    v, _ = _verdict(tmp_path, pre, post, extra=extra, runs=no_signal)
    assert v.status == INCONCLUSIVE and _precondition(v, "reward variance").passed is False
    assert "38 of 40 groups degenerate" in _precondition(v, "reward variance").detail

    mismatched = {"random_u": _fake_run(ratio=0.40)}
    v, _ = _verdict(tmp_path, pre, post, extra=extra, runs=mismatched)
    assert v.status == INCONCLUSIVE and _precondition(v, "active ratio matched").passed is False

    unchecked = {"cdwb": _fake_run(isolation=False)}
    v, _ = _verdict(tmp_path, pre, post, extra=extra, runs=unchecked)
    assert v.status == INCONCLUSIVE and _precondition(v, "isolation").passed is False

    # only the dense arm: no criteria -> INCONCLUSIVE, never PASS
    v, _ = _verdict(tmp_path, pre, {"grpo_80_20": dense}, extra=extra)
    assert v.status == INCONCLUSIVE and not v.criteria


def test_regime_precondition_and_explicit_waiver(tmp_path: Path) -> None:
    n = 3000
    pre = _bernoulli(n, 0.3, 0)
    dense = _bernoulli(n, 0.6, 1)
    post = {"grpo_80_20": dense, "cdwb": _flip(dense, 0.01, 2), "random_u": _bernoulli(n, 0.4, 3)}
    extra = ("--ni-margin", "0.05")
    short, extras = _verdict(tmp_path, pre, post, extra=extra, median_len=200.0, waive=False)
    assert short.status == INCONCLUSIVE
    assert _precondition(short, "long-rollout regime").passed is False
    assert "not waived" in extras["scope"]
    waived, extras = _verdict(tmp_path, pre, post, extra=extra, median_len=200.0, waive=True)
    assert waived.status == PASS
    assert "WAIVED" in _precondition(waived, "long-rollout regime").name
    assert extras["scope"].startswith("SHORT ROLLOUTS ONLY")
    assert any("SHORT ROLLOUTS ONLY" in note for note in waived.notes)
    args = _args(tmp_path)
    args.allow_short_regime = False
    assert gp.regime_summary([2000.0, 3000.0], 0.0, args)["long_rollout_regime"] is True
    assert gp.regime_summary([], None, args)["long_rollout_regime"] is False


def test_pooled_paired_ci_is_conservative_across_seeds() -> None:
    n = 400
    ids = [f"i{i}" for i in range(n)]
    base = _bernoulli(n, 0.5, 0)
    cand = _flip(base, 0.1, 1)
    single, info = gp.pooled_paired_ci([cand], [base], ids, n_boot=400)
    ref = paired_binary_comparison(cand, base, n_boot=400, seed=0).diff_conservative
    assert (single.lo, single.hi) == pytest.approx((ref.lo, ref.hi))
    assert info["n_seeds"] == 1 and info["n_items"] == n
    cand2 = _flip(base, 0.1, 2)
    pooled, info2 = gp.pooled_paired_ci([cand, cand2], [base, base], ids, n_boot=400)
    widths = [hi - lo for lo, hi in info2["per_seed_ci"]]
    assert (pooled.hi - pooled.lo) >= max(widths) - 1e-12  # more seeds never shrink the interval
    assert pooled.lo <= pooled.estimate <= pooled.hi
    same, _ = gp.pooled_paired_ci([base, base], [base, base], ids, n_boot=400)
    assert same.hi - same.lo > 0.0  # identical outcomes do not collapse to a zero-width interval
    empty, _ = gp.pooled_paired_ci([], [], ids)
    assert math.isnan(empty.lo)


# ======================================================================================
# End-to-end runs on the tiny model
# ======================================================================================

LEARNABLE = ("--tiny-vocab-size", "16", "--tiny-num-targets", "2", "--group-size", "8", "--max-new-tokens", "4",
             "--top-frac", "0.5", "--kl-coef", "0", "--synthetic-parity-shaping", "0", "--eval-size", "64")


def test_end_to_end_dense_arm_learns_on_held_out_tasks(tmp_path: Path) -> None:
    """The training loop must LEARN, not merely run: on a synthetic task whose rule ("emit a
    target token") generalises across prompts, 40 dense GRPO batches with the pure binary verified
    reward raise greedy accuracy on prompts never seen in training."""
    args = _args(tmp_path, *LEARNABLE, "--modes", "grpo_80_20", "--num-steps", "40", "--lr", "3e-3", "--seed", "0")
    res = gp.run(args)
    run = res["runs"]["grpo_80_20"]
    pre, post = res["pre_eval"]["accuracy"], run["post_eval_accuracy"]
    assert res["pre_eval"]["n"] == 64 and res["data"]["disjoint_checked"] is True
    assert pre <= 0.15 and post - pre >= 0.25, (pre, post)
    learned = [p for p in res["verdict"]["preconditions"] if "dense baseline improved" in p["name"]]
    assert learned[0]["passed"] is True  # the gain's confidence interval excludes zero
    gain = res["comparisons"]["grpo_80_20_vs_pretraining"]
    assert gain["ci"][0] > 0.0 and gain["estimate"] == pytest.approx(post - pre)
    # sampled training reward rose too, and real (non-degenerate) groups drove the updates
    early = np.mean([s["pass_at_1"] for s in run["steps"][:8]])
    late = np.mean([s["pass_at_1"] for s in run["steps"][-8:]])
    assert late > early + 0.2
    assert 0 < run["rollouts"]["n_degenerate_groups"] < run["rollouts"]["n_groups"]
    assert run["num_optimizer_steps"] == sum(1 for s in run["steps"] if s["updated"])
    assert res["verdict"]["status"] == INCONCLUSIVE  # only one arm: nothing was compared
    assert res["complete"] is True


def test_end_to_end_three_arms_lora_bookkeeping(tmp_path: Path) -> None:
    args = _args(tmp_path, "--train-mode", "lora", "--lora-rank", "4", "--num-steps", "3", "--group-size", "4",
                 "--max-new-tokens", "16", "--target-ratio", "0.5", "--top-frac", "0.25", "--save-rollouts")
    res = gp.run(args)
    data = json.loads((tmp_path / gp.RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert data["complete"] is True and data["train_mode"] == "lora"
    assert data["precision"]["trainable_dtype"] == "float32" and data["precision"]["loss_dtype"] == "float32"
    assert data["precision"]["lora"]["num_adapter_parameters"] == data["precision"]["num_trainable_elements"]
    assert "adapter parameters" in data["precision"]["limitation"]
    assert set(data["runs"]) == set(gp.ARMS)
    assert len(data["pre_eval"]["correct"]) == 16 == len(data["pre_eval"]["task_ids"])
    first_rewards = set()
    for arm in gp.ARMS:
        run = data["runs"][arm]
        assert len(run["post_eval"]["correct"]) == 16 and run["post_eval"]["task_ids"] == data["pre_eval"]["task_ids"]
        for key in ("mode", "mean_reward_final", "pass_at_1_final", "mean_active_ratio", "total_sec", "steps"):
            assert key in run  # keys of the previous results format are still there
        timing = run["timing"]
        assert timing["rollout_sec"] > 0 and timing["learn_sec"] > 0 and timing["score_sec"] > 0
        assert timing["train_sec"] == pytest.approx(timing["rollout_sec"] + timing["learner_total_sec"], abs=1e-2)
        first = run["weight_change_first_step"]
        assert first["ok"] is True and first["frac_changed_given_grad"] > 0.99
        # LoRA: on the very first step only B has a gradient (B = 0 makes dL/dA = 0)
        assert 0.3 < first["frac_changed"] < 0.7 and 0.3 < first["frac_with_grad"] < 0.7
        assert run["weight_change_final"]["frac_changed"] > 0.9  # afterwards A moves as well
        assert run["ppo"]["max_abs_log_ratio_first_epoch"] < 1e-4  # ratio == 1 with one epoch
        assert run["rollouts"]["response_len"]["n"] == 3 * 4
        assert (tmp_path / f"rollouts_seed42_{arm}.jsonl").exists()
        first_rewards.add(round(run["steps"][0]["mean_reward"], 9))
        if arm == "grpo_80_20":
            assert run["mean_active_ratio"] == 1.0 and run["isolation_check"]["checked"] is False
        else:
            assert run["mean_active_ratio"] == pytest.approx(0.5, abs=0.05)
            assert run["isolation_check"] == {"checked": True, "max_inactive_grad": 0.0, "layers_checked": 3, "atol": 0.0}
    # identical initial weights + common random numbers: the first batch is identical in all arms
    assert len(first_rewards) == 1
    sel = data["regime"]["selection_by_arm"]
    assert sel["cdwb"]["frac_u_window"] + sel["cdwb"]["frac_u_anchor"] + sel["cdwb"]["frac_u_decision"] == pytest.approx(1.0)
    assert sel["random_u"]["frac_u_random"] > 0 and sel["random_u"]["frac_u_anchor"] == 0.0
    names = {p["name"]: p["passed"] for p in data["verdict"]["preconditions"]}
    assert names["all arms started from identical weights"] is True
    assert names["optimizer actually moved the weights"] is True
    assert data["verdict"]["status"] == INCONCLUSIVE and res["_verdict_exit_code"] == 2
    assert data["regime"]["waived"] is True and data["verdict_scope"].startswith("SHORT ROLLOUTS ONLY")
    assert len(data["verdict"]["criteria"]) == 2
    assert data["power"]["cdwb_vs_grpo_80_20"]["eval_items_needed_for_spec_bar"] > 16
    assert data["memory_estimate"]["measured"] is False


def test_multi_epoch_ratio_is_real_and_multi_seed_results_are_kept(tmp_path: Path) -> None:
    args = _args(tmp_path, "--ppo-epochs", "3", "--num-steps", "2", "--seeds", "1,2", "--modes", "grpo_80_20,cdwb",
                 "--grad-checkpointing", "--eval-size", "8")
    res = gp.run(args)
    assert set(res["seeds"]) == {"1", "2"} and res["precision"]["module_train_mode"] is True
    for seed in ("1", "2"):
        for arm in ("grpo_80_20", "cdwb"):
            run = res["seeds"][seed]["runs"][arm]
            updated = [s for s in run["steps"] if s["updated"]]
            assert run["num_optimizer_steps"] == 3 * len(updated) > 0
            for s in updated:
                assert s["max_abs_log_ratio_first_epoch"] < 1e-4  # same weights -> ratio 1
                assert s["max_abs_log_ratio_last_epoch"] > 1e-3  # after two updates the ratio is real
    cmp = res["comparisons"]["cdwb_vs_grpo_80_20"]
    assert cmp["n_seeds"] == 2 and cmp["n_items"] == 8 and len(cmp["per_seed_diff"]) == 2
    assert main_exit_code(tmp_path) == 2


CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is false %}"
    "{{ '<think>\\n\\n</think>\\n\\n' }}"
    "{%- endif %}"
    "{%- endif %}"
)


def _save_local_checkpoint(directory: Path) -> int:
    """A tiny random Qwen2 checkpoint + an in-memory byte-level BPE tokenizer, saved locally."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=256 + 3 + 60,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        show_progress=False,
    )
    tok.train_from_iterator(["Problem: what is 6 times 7?\nSolution: The answer is \\boxed{42}.\n[END]\n"] * 50, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(str(directory))
    model = gp.build_tiny_model(0, CPU, len(fast), "qwen2")
    model.config.eos_token_id = fast.eos_token_id
    model.config.pad_token_id = fast.pad_token_id
    model.generation_config.eos_token_id = fast.eos_token_id
    model.generation_config.pad_token_id = fast.pad_token_id
    model.save_pretrained(str(directory))
    return len(fast)


@pytest.mark.parametrize("kind", ["base", "chat"])
def test_text_path_with_local_checkpoint_and_jsonl_reports_no_signal_honestly(tmp_path: Path, kind: str) -> None:
    """The non-synthetic path (AutoModel / AutoTokenizer from a local directory, JSONL train / eval
    files, few-shot or chat prompts, stop strings, text verification). A random model never
    produces a correct boxed answer, so every group is degenerate: no optimizer step is taken and
    the verdict must be INCONCLUSIVE with the failing preconditions named, not a crash or a PASS."""
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    _save_local_checkpoint(ckpt)
    train_file, eval_file = tmp_path / "train.jsonl", tmp_path / "eval.jsonl"
    train_file.write_text("".join(json.dumps({"question": f"What is {i} plus {i}?", "answer": str(2 * i)}) + "\n"
                                  for i in range(1, 5)), encoding="utf-8")
    eval_file.write_text("".join(json.dumps({"question": f"What is {i} times 3?", "answer": str(3 * i)}) + "\n"
                                 for i in range(1, 4)), encoding="utf-8")
    out = tmp_path / "out"
    args = gp.parse_args([
        "--model", str(ckpt), "--model-kind", kind, "--dataset", "jsonl", "--train-jsonl", str(train_file),
        "--eval-dataset", "jsonl", "--eval-jsonl", str(eval_file), "--eval-size", "3", "--eval-batch-size", "2",
        "--num-steps", "2", "--group-size", "2", "--max-new-tokens", "6", "--train-mode", "lora", "--lora-rank", "2",
        "--modes", "grpo_80_20,cdwb", "--n-boot", "200", "--device", "cpu", "--output-dir", str(out),
    ])
    res = gp.run(args)
    assert res["train_mode"] == "lora" and res["data"]["train_source"] == "jsonl" and res["data"]["n_eval_tasks"] == 3
    assert res["data"]["eval_split"] == "test" and res["pre_eval"]["n"] == 3 and res["pre_eval"]["accuracy"] == 0.0
    assert res["regime"]["waived"] is False  # no implicit waiver outside --tiny-debug
    for arm in ("grpo_80_20", "cdwb"):
        run = res["runs"][arm]
        assert run["num_optimizer_steps"] == 0 and run["weight_change_first_step"] is None
        assert run["rollouts"]["n_degenerate_groups"] == run["rollouts"]["n_groups"] == 2
        assert run["rollouts"]["frac_no_answer"] == 1.0
        assert run["rollouts"]["seq_len"]["min"] > run["rollouts"]["response_len"]["max"]  # prompt + response
    verdict = res["verdict"]
    assert verdict["status"] == INCONCLUSIVE
    failed = {p["name"] for p in verdict["preconditions"] if p["passed"] is not True}
    assert any("moved the weights" in n for n in failed)
    assert any("reward variance" in n for n in failed)
    assert any("long-rollout regime" in n for n in failed)
    assert any("dense baseline improved" in n for n in failed)


def main_exit_code(tmp_path: Path) -> int:
    return gp.main(["--tiny-debug", "--output-dir", str(tmp_path / "exit"), "--num-steps", "1", "--eval-size", "4",
                    "--n-boot", "200", "--exit-code-from-verdict"])


def test_cli_smoke_command_still_works(tmp_path: Path) -> None:
    """The exact command of the pre-existing smoke test, run from the repo root."""
    out_dir = tmp_path / "smoke"
    cmd = [sys.executable, "scripts/run_grpo_pilot.py", "--tiny-debug", "--num-steps", "2", "--group-size", "2",
           "--max-new-tokens", "12", "--output-dir", str(out_dir)]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads((out_dir / "grpo_pilot_results.json").read_text(encoding="utf-8"))
    assert isinstance(data, dict) and data["complete"] is True
    assert data["verdict"]["status"] in (PASS, FAIL, INCONCLUSIVE)
    assert "INCONCLUSIVE" in proc.stdout and "PASS ===" not in proc.stdout


@pytest.mark.parametrize("arch", ["qwen2", "qwen3"])
@pytest.mark.parametrize("train_mode", ["lora", "full"])
def test_grpo_pilot_packed_kernels_and_u_ckpt_exact_grad_parity(
    arch: str, train_mode: str, tmp_path: Path
) -> None:
    """`rollout_loss_backward` with `--packed-kernels` and `--packed-u-checkpointing` must produce
    identical parameter gradients and active sets to `CDWBContext` for both LoRA and full fine-tuning.
    """
    from cdwb.lora import lora_parameters

    device = torch.device("cpu")
    args_ref = gp.parse_args([
        "--tiny-debug", "--tiny-arch", arch, "--train-mode", train_mode, "--lora-rank", "4",
        "--num-steps", "2", "--group-size", "2", "--max-new-tokens", "12", "--output-dir", str(tmp_path / "ref"),
    ])
    model = gp.build_tiny_model(seed=7, device=device, vocab_size=args_ref.tiny_vocab_size, arch=arch)
    bundle = gp.setup_policy(model, None, device, train_mode, args_ref)
    if train_mode == "lora":
        with torch.no_grad():
            for p in lora_parameters(bundle.model):
                p.normal_(0.0, 0.05)

    torch.manual_seed(99)
    ids = torch.randint(0, args_ref.tiny_vocab_size, (1, 24), device=device)
    rollout = gp.Rollout(
        input_ids=ids, response_start=8, task_id="t0", reward=1.0,
        correct=True, advantage=1.0, finish_reason="length", response_text="",
    )

    # Active-set selection parity: select_active_for_arm (reference vs --packed-kernels)
    args_pk = gp.parse_args([
        "--tiny-debug", "--tiny-arch", arch, "--train-mode", train_mode, "--lora-rank", "4",
        "--packed-kernels", "--packed-backend", "ref", "--output-dir", str(tmp_path / "pk"),
    ])
    args_uc = gp.parse_args([
        "--tiny-debug", "--tiny-arch", arch, "--train-mode", train_mode, "--lora-rank", "4",
        "--packed-u-checkpointing", "--packed-kv-storage", "stream_cpu", "--packed-backend", "ref",
        "--output-dir", str(tmp_path / "uc"),
    ])
    item_ref = gp.prepare_rollout(bundle, rollout, "cdwb", args_ref, sel_seed=11)
    item_pk = gp.prepare_rollout(bundle, rollout, "cdwb", args_pk, sel_seed=11)
    assert item_ref is not None and item_pk is not None
    assert item_ref.active_mask is not None and item_pk.active_mask is not None
    assert torch.equal(item_pk.active_mask, item_ref.active_mask)

    # Gradient parity & isolation check across CDWBContext, packed-exact, and U-ckpt stream_cpu
    def _run_bwd(a: gp.argparse.Namespace) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        bundle.model.zero_grad(set_to_none=True)
        st = gp.rollout_loss_backward(bundle, item_ref, a, scale=1.0, check_isolation=True)
        grads = {
            n: p.grad.detach().clone()
            for n, p in gp.trainable_named_parameters(bundle.model)
            if p.grad is not None
        }
        return grads, st

    g_ref, st_ref = _run_bwd(args_ref)
    g_pk, st_pk = _run_bwd(args_pk)
    g_uc, st_uc = _run_bwd(args_uc)

    assert st_pk["max_inactive_grad"] == 0.0 and st_pk["isolation_layers_checked"] == 3
    assert st_uc["max_inactive_grad"] == 0.0 and st_uc["isolation_layers_checked"] == 3
    assert abs(st_pk["loss"] - st_ref["loss"]) < 1e-6
    assert abs(st_uc["loss"] - st_ref["loss"]) < 1e-6
    assert set(g_pk) == set(g_ref) == set(g_uc)
    for name in g_ref:
        torch.testing.assert_close(g_pk[name], g_ref[name], atol=1e-4, rtol=1e-4, msg=f"packed {arch}/{train_mode} {name}")
        torch.testing.assert_close(g_uc[name], g_ref[name], atol=1e-4, rtol=1e-4, msg=f"uckpt {arch}/{train_mode} {name}")


def test_grpo_pilot_tiny_debug_packed_and_u_ckpt_end_to_end(tmp_path: Path) -> None:
    """End-to-end `--tiny-debug --train-mode lora` runs with `--packed-kernels` and
    `--packed-u-checkpointing --packed-kv-storage stream_cpu` must match the `CDWBContext`
    reference run and record packed-kernel provenance.
    """
    common = [
        "--tiny-debug", "--tiny-arch", "qwen3", "--train-mode", "lora", "--lora-rank", "4",
        "--num-steps", "2", "--group-size", "2", "--max-new-tokens", "10", "--eval-size", "4",
        "--n-boot", "200", "--modes", "cdwb,random_u",
    ]
    res_ref = gp.run(gp.parse_args(common + ["--output-dir", str(tmp_path / "ref")]))
    res_pk = gp.run(gp.parse_args(common + ["--packed-kernels", "--packed-backend", "ref", "--output-dir", str(tmp_path / "pk")]))
    res_uc = gp.run(gp.parse_args(common + [
        "--packed-u-checkpointing", "--packed-kv-storage", "stream_cpu", "--packed-backend", "ref",
        "--output-dir", str(tmp_path / "uc"),
    ]))

    assert res_ref["packed_kernels"]["enabled"] is False
    assert res_pk["packed_kernels"]["enabled"] is True and res_pk["packed_kernels"]["u_checkpointing"] is False
    assert res_uc["packed_kernels"]["enabled"] is True and res_uc["packed_kernels"]["u_checkpointing"] is True
    assert res_uc["packed_kernels"]["kv_storage"] == "stream_cpu"

    for arm in ("cdwb", "random_u"):
        assert res_pk["runs"][arm]["isolation_check"]["max_inactive_grad"] == 0.0
        assert res_uc["runs"][arm]["isolation_check"]["max_inactive_grad"] == 0.0
        assert abs(res_pk["runs"][arm]["mean_reward_final"] - res_ref["runs"][arm]["mean_reward_final"]) < 1e-6
        assert abs(res_uc["runs"][arm]["mean_reward_final"] - res_ref["runs"][arm]["mean_reward_final"]) < 1e-6


def test_grpo_pilot_grad_ckpt_plus_packed_kernels_auto_enables_u_ckpt_without_double_offload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Passing `--grad-checkpointing --packed-kernels` must auto-enable `packed_u_checkpointing=True`
    so HF activation checkpointing does not double-run dense attention or double-offload `stream_cpu`
    (`prefetcher.num_offloads == num_layers`, never `2 * num_layers`).
    """
    from cdwb.hf_patch import CDWBPackedContext

    args = gp.parse_args([
        "--tiny-debug", "--tiny-arch", "qwen3", "--train-mode", "lora", "--lora-rank", "4",
        "--grad-checkpointing", "--packed-kernels", "--packed-kv-storage", "stream_cpu",
        "--packed-backend", "ref", "--output-dir", str(tmp_path / "gc_pk"),
    ])
    assert args.packed_u_checkpointing is True

    device = torch.device("cpu")
    model = gp.build_tiny_model(seed=13, device=device, vocab_size=args.tiny_vocab_size, arch="qwen3")
    bundle = gp.setup_policy(model, None, device, "lora", args)
    torch.manual_seed(37)
    ids = torch.randint(0, args.tiny_vocab_size, (1, 24), device=device)
    rollout = gp.Rollout(
        input_ids=ids, response_start=8, task_id="t0", reward=1.0,
        correct=True, advantage=1.0, finish_reason="length", response_text="",
    )
    item = gp.prepare_rollout(bundle, rollout, "cdwb", args, sel_seed=5)
    assert item is not None and item.active_mask is not None

    seen_contexts: list[CDWBPackedContext] = []
    orig_ctx_cls = gp.CDWBPackedContext

    def _recording_ctx(*c_args: Any, **c_kwargs: Any) -> CDWBPackedContext:
        ctx = orig_ctx_cls(*c_args, **c_kwargs)
        seen_contexts.append(ctx)
        return ctx

    monkeypatch.setattr(gp, "CDWBPackedContext", _recording_ctx)
    bundle.model.zero_grad(set_to_none=True)
    st = gp.rollout_loss_backward(bundle, item, args, scale=1.0, check_isolation=True)
    assert st["max_inactive_grad"] == 0.0
    assert len(seen_contexts) == 1
    ctx = seen_contexts[0]
    assert ctx.u_checkpointing is True
    assert ctx.prefetcher is not None
    assert ctx.prefetcher.num_offloads == len(bundle.body.layers) == 3
    assert ctx.prefetcher.current_host_bytes == 0


def test_pre_eval_only_and_pre_eval_json_reuse_and_mismatch_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--pre-eval-only` writes `pre_eval.json` and exits 0; `--pre-eval-json` skips pre-training
    `evaluate()`, verifies exact `eval_item_ids` + `initial_signature` + settings, matches an
    unsplit run, and rejects any tampering or config mismatch.
    """
    common = [
        "--tiny-debug", "--tiny-arch", "qwen3", "--train-mode", "lora", "--lora-rank", "4",
        "--num-steps", "2", "--group-size", "2", "--max-new-tokens", "10", "--eval-size", "6",
        "--n-boot", "200", "--seed", "42",
    ]
    # Mutually exclusive flags rejected
    with pytest.raises(ValueError, match="mutually exclusive"):
        gp.parse_args(common + ["--pre-eval-only", "--pre-eval-json", str(tmp_path / "x.json")])

    # 1. --pre-eval-only writes pre_eval.json and exits 0 (even with --exit-code-from-verdict)
    pre_dir = tmp_path / "pre_only"
    rc = gp.main(common + ["--pre-eval-only", "--exit-code-from-verdict", "--output-dir", str(pre_dir)])
    assert rc == 0
    pre_path = pre_dir / gp.PRE_EVAL_FILENAME
    assert pre_path.is_file()
    assert not (pre_dir / gp.RESULTS_FILENAME).exists()
    pre_data = json.loads(pre_path.read_text(encoding="utf-8"))
    for key in (
        "eval_item_ids", "pre_correct", "pre_eval", "initial_signature",
        "model", "eval_dataset", "eval_size", "eval_seed", "eval_max_new_tokens",
        "enable_thinking", "model_kind",
    ):
        assert key in pre_data
    assert len(pre_data["eval_item_ids"]) == 6
    assert len(pre_data["pre_correct"]) == 6
    assert isinstance(pre_data["initial_signature"]["sha256"], str)
    assert len(pre_data["initial_signature"]["sha256"]) == 64

    # 2. Baseline single-arm run without --pre-eval-json
    base_dir = tmp_path / "base_cdwb"
    res_base = gp.run(gp.parse_args(common + ["--modes", "cdwb", "--output-dir", str(base_dir)]))

    # 3. Reusing --pre-eval-json skips pre-eval call to run_evaluation (only 1 call: post_eval)
    eval_calls = 0
    orig_run_eval = gp.run_evaluation

    def _counting_eval(*e_args: Any, **e_kwargs: Any):
        nonlocal eval_calls
        eval_calls += 1
        return orig_run_eval(*e_args, **e_kwargs)

    monkeypatch.setattr(gp, "run_evaluation", _counting_eval)
    reuse_dir = tmp_path / "reuse_cdwb"
    res_reuse = gp.run(gp.parse_args(common + [
        "--modes", "cdwb", "--pre-eval-json", str(pre_path), "--output-dir", str(reuse_dir),
    ]))
    assert eval_calls == 1, f"expected only post_eval call, got {eval_calls}"

    # Verify exact parity & cross-container provenance fields
    assert res_reuse["eval_item_ids"] == res_base["eval_item_ids"] == pre_data["eval_item_ids"]
    assert res_reuse["pre_correct"] == res_base["pre_correct"] == pre_data["pre_correct"]
    assert res_reuse["initial_signature"] == res_base["initial_signature"] == pre_data["initial_signature"]
    assert res_reuse["initial_signatures_by_seed"]["42"] == pre_data["initial_signature"]
    assert res_reuse["runs"]["cdwb"]["initial_signature"] == pre_data["initial_signature"]
    assert res_reuse["runs"]["cdwb"]["post_correct"] == res_base["runs"]["cdwb"]["post_correct"]
    assert res_reuse["runs"]["cdwb"]["post_eval_accuracy"] == res_base["runs"]["cdwb"]["post_eval_accuracy"]
    assert isinstance(res_reuse["runs"]["cdwb"]["response_lens"], list)
    assert res_reuse["pre_eval"]["reused_from"] == str(pre_path)

    # 4. Tampering / mismatch checks must fail loudly
    bad_ids_path = tmp_path / "bad_ids.json"
    bad_ids = copy.deepcopy(pre_data)
    bad_ids["eval_item_ids"][0] = "tampered-id"
    bad_ids_path.write_text(json.dumps(bad_ids), encoding="utf-8")
    with pytest.raises(ValueError, match="eval_item_ids mismatch"):
        gp.run(gp.parse_args(common + ["--modes", "cdwb", "--pre-eval-json", str(bad_ids_path), "--output-dir", str(tmp_path / "t1")]))

    bad_sig_path = tmp_path / "bad_sig.json"
    bad_sig = copy.deepcopy(pre_data)
    bad_sig["initial_signature"]["sha256"] = "0" * 64
    bad_sig_path.write_text(json.dumps(bad_sig), encoding="utf-8")
    with pytest.raises(ValueError, match="initial_signature mismatch"):
        gp.run(gp.parse_args(common + ["--modes", "cdwb", "--pre-eval-json", str(bad_sig_path), "--output-dir", str(tmp_path / "t2")]))

    # Different seed changes LoRA A init -> initial_signature mismatch
    with pytest.raises(ValueError, match="initial_signature mismatch"):
        gp.run(gp.parse_args([
            "--tiny-debug", "--tiny-arch", "qwen3", "--train-mode", "lora", "--lora-rank", "4",
            "--num-steps", "2", "--group-size", "2", "--max-new-tokens", "10", "--eval-size", "6",
            "--n-boot", "200", "--seed", "99", "--modes", "cdwb",
            "--pre-eval-json", str(pre_path), "--output-dir", str(tmp_path / "t3"),
        ]))

    # Mismatched eval_max_new_tokens
    with pytest.raises(ValueError, match="eval_max_new_tokens"):
        gp.run(gp.parse_args(common + [
            "--eval-max-new-tokens", "14", "--modes", "cdwb",
            "--pre-eval-json", str(pre_path), "--output-dir", str(tmp_path / "t4"),
        ]))


def test_tokendrop_global_arm_causal_selection_isolation_and_packed_parity(tmp_path: Path) -> None:
    """`tokendrop_global` must be accepted as an optional 4th arm (keeping default `--modes` at the
    3 core arms), enforce causal-only `t <= max(S)` + `S <= U` + matched `|U|/T`, pass detach
    isolation, and match bit-for-bit across `CDWBContext` and `--packed-u-checkpointing`.
    """
    default_args = gp.parse_args(["--tiny-debug", "--output-dir", str(tmp_path / "def")])
    assert tuple(default_args.arm_list) == ("grpo_80_20", "cdwb", "random_u")
    assert "tokendrop_global" in gp.ALL_ARMS

    # Direct unit test of _select_tokendrop_global causal-only and S-containment invariants
    device = torch.device("cpu")
    args_sel = gp.parse_args(["--tiny-debug", "--tiny-arch", "qwen3", "--train-mode", "lora", "--lora-rank", "4",
                              "--output-dir", str(tmp_path / "sel")])
    model = gp.build_tiny_model(seed=5, device=device, vocab_size=args_sel.tiny_vocab_size, arch="qwen3")
    bundle = gp.setup_policy(model, None, device, "lora", args_sel)
    torch.manual_seed(11)
    ids = torch.randint(0, args_sel.tiny_vocab_size, (1, 32), device=device)
    s_idx = torch.tensor([12, 18, 22], dtype=torch.long, device=device)
    td_res = gp._select_tokendrop_global(bundle, ids, s_idx, target_ratio=0.25, causal_only=True)
    assert bool(td_res.active_mask[s_idx.cpu()].all().item())
    # No token strictly after max(S) = 22 may be active
    assert not bool(td_res.active_mask[23:].any().item())
    assert int(td_res.active_indices.numel()) == int(round(0.25 * 32))
    assert abs(td_res.active_ratio - 0.25) < 1e-6

    # End-to-end 2-arm (cdwb + tokendrop_global) parity between CDWBContext and packed U-ckpt + fast-decode
    common = [
        "--tiny-debug", "--tiny-arch", "qwen3", "--train-mode", "lora", "--lora-rank", "4",
        "--num-steps", "2", "--group-size", "2", "--max-new-tokens", "10", "--eval-size", "4",
        "--n-boot", "200", "--modes", "cdwb,tokendrop_global",
    ]
    res_ref = gp.run(gp.parse_args(common + ["--output-dir", str(tmp_path / "td_ref")]))
    res_pk = gp.run(gp.parse_args(common + [
        "--packed-u-checkpointing", "--packed-kv-storage", "stream_cpu", "--packed-backend", "ref",
        "--fast-decode", "--output-dir", str(tmp_path / "td_pk"),
    ]))

    assert res_pk["fast_decode"] is True
    assert res_ref["runs"]["tokendrop_global"]["isolation_check"]["max_inactive_grad"] == 0.0
    assert res_pk["runs"]["tokendrop_global"]["isolation_check"]["max_inactive_grad"] == 0.0
    assert abs(
        res_pk["runs"]["tokendrop_global"]["mean_reward_final"]
        - res_ref["runs"]["tokendrop_global"]["mean_reward_final"]
    ) < 1e-6
    assert abs(
        res_pk["runs"]["tokendrop_global"]["mean_active_ratio"]
        - res_ref["runs"]["tokendrop_global"]["mean_active_ratio"]
    ) < 1e-6
    assert res_pk["runs"]["tokendrop_global"]["post_correct"] == res_ref["runs"]["tokendrop_global"]["post_correct"]
    assert "cdwb_vs_tokendrop_global" in res_pk["comparisons"]



