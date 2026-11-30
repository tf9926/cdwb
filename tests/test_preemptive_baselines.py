"""Unit tests for preemptive baselines: local_window, head_tail_window, and dense CPU offload."""

from __future__ import annotations

import gc
import json
import weakref
from pathlib import Path

import pytest
import torch

from scripts import benchmark_kernels as bk
from scripts import train_swebench_rft as rft


def test_select_local_window_mask_exact_trailing_causal_window() -> None:
    seq_len = 100
    pos_s = torch.tensor([85, 86, 87, 88, 89], dtype=torch.long)
    mask = rft.select_local_window_mask(
        seq_len, pos_s, target_ratio=0.20, device=torch.device("cpu")
    )
    assert mask.shape == (seq_len,)
    assert mask.dtype == torch.bool
    assert int(mask.sum().item()) == 20
    assert bool(mask[pos_s].all().item())
    assert bool(mask[70:85].all().item())
    assert not bool(mask[:70].any().item())
    assert not bool(mask[90:].any().item())


def test_select_head_tail_window_mask_exact_split() -> None:
    seq_len = 100
    pos_s = torch.tensor([85, 86, 87, 88, 89], dtype=torch.long)
    mask = rft.select_head_tail_window_mask(
        seq_len, pos_s, target_ratio=0.20, device=torch.device("cpu")
    )
    assert int(mask.sum().item()) == 20
    assert bool(mask[pos_s].all().item())
    # rem_budget = 15 -> k_head = 7 ([0..6]), k_tail = 8 ([77..84])
    assert bool(mask[:7].all().item())
    assert not bool(mask[7:77].any().item())
    assert bool(mask[77:85].all().item())
    assert not bool(mask[90:].any().item())


def test_select_head_tail_window_mask_noncontiguous_s() -> None:
    seq_len = 40
    pos_s = torch.tensor([10, 11, 30, 31], dtype=torch.long)
    mask = rft.select_head_tail_window_mask(
        seq_len, pos_s, target_ratio=0.25, device=torch.device("cpu")
    )
    assert int(mask.sum().item()) == 10
    assert bool(mask[pos_s].all().item())
    # rem_budget = 6 -> k_head = 3 ([0, 1, 2]), k_tail = 3 ([27, 28, 29])
    assert bool(mask[:3].all().item())
    assert bool(mask[27:30].all().item())
    assert not bool(mask[32:].any().item())


@pytest.mark.parametrize("arm", ["local_window_u_ckpt", "head_tail_window_u_ckpt"])
def test_window_arms_end_to_end_tiny_debug(tmp_path: Path, arm: str) -> None:
    common = [
        "--tiny-debug",
        "--tiny-arch", "qwen3",
        "--num-train", "4",
        "--num-eval", "4",
        "--max-seq-len", "256",
        "--min-seq-len", "32",
        "--max-patch-frac", "0.35",
        "--epochs", "1",
        "--grad-accum", "2",
        "--target-ratio", "0.45",
        "--seed", "42",
    ]
    pre_dir = tmp_path / f"pre_{arm}"
    assert rft.main(common + ["--pre-eval-only", "--output-dir", str(pre_dir)]) == 0
    pre_path = pre_dir / "pre_eval.json"

    arm_dir = tmp_path / arm
    rc = rft.main(
        common + ["--arm", arm, "--pre-eval-json", str(pre_path), "--output-dir", str(arm_dir)]
    )
    assert rc == 0
    doc = json.loads((arm_dir / f"swebench_rft_arm_{arm}.json").read_text(encoding="utf-8"))
    assert doc["complete"] is True
    assert doc["max_inactive_hidden_grad"] == 0.0
    assert abs(doc["mean_active_ratio"] - 0.45) <= 0.02
    assert doc["train_stats"]["select_backbone_sec"] == 0.0
    assert doc["first_step_moved_frac"] >= 0.5


def test_activation_cpu_offload_exact_grads_and_cap() -> None:
    """Exercise pack, unpack, param exclusion, HOST_CAP, and leak-free abort on CPU."""
    torch.manual_seed(0)
    mod = torch.nn.Sequential(
        torch.nn.Linear(32, 32, bias=False),
        torch.nn.SiLU(),
        torch.nn.Linear(32, 32, bias=False),
    )
    x = torch.randn(8, 32, requires_grad=True)

    # Reference dense gradients
    y_ref = (mod(x) ** 2).sum()
    y_ref.backward()
    ref_x_grad = x.grad.detach().clone()
    ref_w0_grad = mod[0].weight.grad.detach().clone()
    ref_w2_grad = mod[2].weight.grad.detach().clone()

    # Offloaded forward+backward (min_offload_bytes=1 forces activation offload on CPU)
    x.grad = None
    mod.zero_grad(set_to_none=True)
    ctx = bk._ActivationCPUOffload(
        mod,
        pin_memory=False,
        min_offload_bytes=1,
        max_host_bytes=10 * 1024 * 1024,
        measure_saved=True,
        offload_cpu_for_test=True,
    )
    with ctx:
        h = mod[0](x)
        # Re-use h in two branches to verify deduplication of repeated saves
        y = (mod[2](mod[1](h)) + mod[2](h)).sum()
    assert ctx._peak_host_bytes > 0
    assert ctx.cpu_offload_bytes == ctx._peak_host_bytes
    # Ensure model parameter weights (32*32*4 = 4096 B each, 8192 B total) were NOT offloaded:
    # 4 saved activations of shape (8, 32) fp32 = 4 * 1024 = 4096 B total.
    assert ctx._peak_host_bytes == 4096
    y.backward()
    assert ctx._live_host_bytes == 0

    # Check exact numerical parity on a simple single-branch pass
    x.grad = None
    mod.zero_grad(set_to_none=True)
    ctx2 = bk._ActivationCPUOffload(
        mod,
        pin_memory=False,
        min_offload_bytes=1,
        max_host_bytes=10 * 1024 * 1024,
        measure_saved=False,
        offload_cpu_for_test=True,
    )
    with ctx2:
        y2 = (mod(x) ** 2).sum()
    y2.backward()
    assert torch.allclose(x.grad, ref_x_grad, atol=1e-6)
    assert torch.allclose(mod[0].weight.grad, ref_w0_grad, atol=1e-6)
    assert torch.allclose(mod[2].weight.grad, ref_w2_grad, atol=1e-6)

    # Verify HOST_CAP fires cleanly and leaves no leaked graph cycle on abort
    def _run_aborted_forward() -> weakref.ReferenceType:
        z = torch.randn(8, 32, requires_grad=True)
        z_ref = weakref.ref(z)
        tight_ctx = bk._ActivationCPUOffload(
            mod,
            pin_memory=False,
            min_offload_bytes=1,
            max_host_bytes=512,  # smaller than one 1024-byte activation
            measure_saved=False,
            offload_cpu_for_test=True,
        )
        with pytest.raises(bk._HostOffloadOOMError):
            with tight_ctx:
                _ = mod(z)
        return z_ref

    z_ref = _run_aborted_forward()
    gc.collect()
    assert z_ref() is None


def test_dense_cpu_offload_modes_in_benchmark_and_sweep() -> None:
    from scripts import sweep_scaling as ss

    for mode in bk.DENSE_CPU_OFFLOAD_MODES:
        assert mode in bk.DENSE_HF_MODES
        assert mode in bk.ALL_HF_MODES
        assert mode in ss.DENSE_MODES


def test_dense_cpu_offload_tiny_qwen3_smoke() -> None:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        attention_dropout=0.0,
    )
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg).eval()
    seq_len = 32
    input_ids = torch.randint(0, 128, (1, seq_len))
    targets = torch.randint(0, 128, (1, seq_len))
    pos_s = torch.arange(24, 32, dtype=torch.long)
    pos_u = torch.arange(16, 32, dtype=torch.long)

    for mode in bk.DENSE_CPU_OFFLOAD_MODES:
        res = bk.benchmark_hf_mode(
            model,
            input_ids,
            targets,
            pos_u,
            pos_s,
            mode_name=mode,
            warmup=1,
            iters=1,
            backend="ref",
            ce_chunk_size=16,
            use_liger=False,
        )
        assert res["status"] == "ok", res
        assert res["step_median_ms"] is not None and res["step_median_ms"] > 0
