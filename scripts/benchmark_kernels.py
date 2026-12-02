#!/usr/bin/env python3
"""Micro-benchmark & saved-activation profiler for CDWB kernels and packed-U blocks.

Design notes for apples-to-apples systems profiling:
  - All HF modes execute in matched `model.train()` mode (with zero dropout verified upfront).
  - Uninstrumented warmup & timed iterations run FIRST (so OOM capacity measurements reflect
    uninstrumented execution, and OOM phase is explicitly recorded).
  - Saved-storage measurement (`track_saved_activation_bytes`) runs in a separate pass outside
    timing so Python autograd hooks never distort latency.
  - Per-iteration latency samples, median, mean, and std are recorded alongside hardware,
    software, git commit, and model-config provenance.
  - Optional `--measure-selection` benchmarks `select_active_set_fast` (1-hop & 2-hop) wall-clock
    separately so precomputed-`U` step speedups and selection cost are reported side by side.

Usage:
    python scripts/benchmark_kernels.py --tiny-debug --hf-qwen3
    python scripts/benchmark_kernels.py --model Qwen/Qwen3-8B --device cuda --dtype bf16 \
        --seq-len 16384 --rho 0.20 --iters 5 --measure-selection --output-json outputs/bench_16k.json
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from cdwb.hf_patch import (
    CDWBPackedContext,
    harvest_during_scoring_pass,
    score_hidden_chunked,
    select_active_set_fast,
)
from cdwb.hooks import get_decoder_layers
from cdwb.kernels import CDWBStreamPrefetcher, TRITON_AVAILABLE
from cdwb.lora import DEFAULT_LORA_TARGETS, attach_lora
from cdwb.packed_ops import (
    CDWBDecoderBlock,
    cdwb_selective_ce_loss,
    configure_partial_checkpointing,
    has_liger_fused_ce,
    track_saved_activation_bytes,
)

DENSE_HF_MODES: tuple[str, ...] = (
    "dense_nockpt",
    "dense_full_ckpt",
    "dense_partial_ckpt_50",
    "dense_full_ckpt_compiled",
    "dense_partial_ckpt_50_compiled",
    "dense_nockpt_compiled",
    "dense_partial_ckpt_75_cpu_offload_compiled",
    "dense_partial_ckpt_50_cpu_offload_compiled",
    "dense_nockpt_cpu_offload_compiled",
)

DENSE_CPU_OFFLOAD_MODES: tuple[str, ...] = (
    "dense_partial_ckpt_75_cpu_offload_compiled",
    "dense_partial_ckpt_50_cpu_offload_compiled",
    "dense_nockpt_cpu_offload_compiled",
)

HF_MODES: tuple[str, ...] = (
    "dense_nockpt",
    "dense_full_ckpt",
    "dense_partial_ckpt_50",
    "cdwb_exact",
    "cdwb_resident_fp8",
    "cdwb_stream_cpu",
    "cdwb_u_ckpt_resident",
    "cdwb_u_ckpt_stream",
    "cdwb_nested_u_ckpt_fp8",
    "cdwb_nested_u_ckpt_stream",
    "cdwb_nested_u_ckpt_stream_recomp_o",
    "cdwb_online_nested_u_ckpt_stream",
    "cdwb_online_nested_u_ckpt_stream_recomp_o",
)

ALL_HF_MODES: tuple[str, ...] = (
    *HF_MODES,
    "dense_full_ckpt_compiled",
    "dense_partial_ckpt_50_compiled",
    "dense_nockpt_compiled",
    *DENSE_CPU_OFFLOAD_MODES,
    "prefix_stopgrad_u_ckpt_stream",
    "prefix_stopgrad_u_ckpt_fp8",
)


class _HostOffloadOOMError(RuntimeError):
    """Raised when activation CPU offload exceeds the configured host-RAM safety cap."""


def _detect_host_offload_cap_bytes(fraction: float = 0.65, fallback_gib: float = 48.0) -> int:
    """Derive a safe pinned-host offload cap from Linux cgroup limits or /proc/meminfo."""
    candidates: list[int] = []
    # cgroup v2 limit
    for p in (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")):
        try:
            raw = p.read_text(encoding="utf-8").strip()
            if raw.isdigit():
                val = int(raw)
                if 1024**3 <= val < (1 << 50):  # ignore sentinel "unlimited" values
                    candidates.append(val)
        except OSError:
            pass
    # /proc/meminfo MemAvailable
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                if kb > 0:
                    candidates.append(kb * 1024)
                break
    except OSError:
        pass
    if not candidates:
        return int(fallback_gib * (1024**3))
    return max(2 * (1024**3), int(min(candidates) * fraction))


class _ActivationCPUOffload(torch.autograd.graph.saved_tensors_hooks):
    """Activation-only pinned host CPU offload hook (excludes model parameters & tiny buffers).

    Unlike naive `torch.autograd.graph.save_on_cpu(pin_memory=True)` (which also copies all
    saved `nn.Parameter` weights to host and back), this keeps parameters and small metadata
    tensors (`< min_offload_bytes`) resident on GPU, detaches all returned tensors to prevent
    reference-cycle leaks on abort, and enforces a cgroup-derived host-RAM safety cap (`HOST_CAP`)
    to avoid container SIGKILLs.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        pin_memory: bool = True,
        min_offload_bytes: int = 1024 * 1024,
        max_host_bytes: int | None = None,
        measure_saved: bool = False,
        offload_cpu_for_test: bool = False,
    ) -> None:
        param_ptrs: set[int] = set()
        for p in model.parameters():
            param_ptrs.add(int(p.untyped_storage().data_ptr()))

        self.max_host_bytes = (
            int(max_host_bytes) if max_host_bytes is not None else _detect_host_offload_cap_bytes()
        )
        self.device_bytes = 0
        self.cpu_offload_bytes = 0
        self._live_host_bytes = 0
        self._peak_host_bytes = 0
        seen_gpu_ptrs: set[int] = set()

        def pack_hook(tensor: torch.Tensor):
            if tensor.numel() == 0 or tensor.is_sparse:
                return (False, tensor.detach())
            if tensor.device.type != "cuda" and not offload_cpu_for_test:
                return (False, tensor.detach())
            st = tensor.untyped_storage()
            ptr = int(st.data_ptr())
            if isinstance(tensor, nn.Parameter) or ptr in param_ptrs:
                return (False, tensor.detach())
            nbytes = int(tensor.numel() * tensor.element_size())
            if nbytes < min_offload_bytes:
                if measure_saved and ptr not in seen_gpu_ptrs:
                    seen_gpu_ptrs.add(ptr)
                    self.device_bytes += int(st.nbytes())
                return (False, tensor.detach())

            if self._live_host_bytes + nbytes > self.max_host_bytes:
                raise _HostOffloadOOMError(
                    f"Activation CPU offload exceeded host cap "
                    f"({(self._live_host_bytes + nbytes) / 1024**3:.2f} GiB > "
                    f"{self.max_host_bytes / 1024**3:.2f} GiB)"
                )

            use_pin = bool(pin_memory and tensor.device.type == "cuda")
            t_det = tensor.detach()
            if any(s == 0 for s in t_det.stride()):
                # Preserve exact broadcast strides for torch.compile backward without copying.
                return (False, t_det)
            try:
                packed = torch.empty_like(
                    t_det,
                    device="cpu",
                    pin_memory=use_pin,
                    memory_format=torch.preserve_format,
                )
            except RuntimeError as exc:
                raise _HostOffloadOOMError(f"Pinned host allocation failed: {exc}") from exc
            packed.copy_(t_det, non_blocking=use_pin)
            self._live_host_bytes += nbytes
            if self._live_host_bytes > self._peak_host_bytes:
                self._peak_host_bytes = self._live_host_bytes
            if measure_saved:
                self.cpu_offload_bytes += nbytes
            return (True, (tensor.device, packed, nbytes))

        def unpack_hook(saved):
            is_offloaded, payload = saved
            if not is_offloaded:
                return payload
            dev, packed, nbytes = payload
            self._live_host_bytes = max(0, self._live_host_bytes - nbytes)
            use_pin = bool(pin_memory and dev.type == "cuda")
            out = torch.empty_like(packed, device=dev, memory_format=torch.preserve_format)
            out.copy_(packed, non_blocking=use_pin)
            return out

        super().__init__(pack_hook, unpack_hook)


def build_ramped_nested_pos_u(
    seq_len: int,
    num_layers: int,
    pos_s: torch.Tensor,
    rho: float,
    device: torch.device,
) -> list[torch.Tensor]:
    """Construct exact monotone top-down nested causal cones `S ⊆ U_{L-1} ⊆ ... ⊆ U_0`
    ramping linearly from `|S| / T` at top layer `L - 1` to `min(1, 2*rho - |S|/T)` at layer `0`
    so that `mean_l(|U_l| / T) ≈ rho`.
    """
    s_cpu = torch.unique(pos_s.detach().to(device="cpu", dtype=torch.long), sorted=True)
    n_s = int(s_cpu.numel())
    target_avg = max(n_s, min(seq_len, int(round(float(rho) * seq_len))))

    if num_layers <= 1:
        k_vals = [target_avg]
    else:
        k_top = n_s
        k_bot = min(seq_len, max(n_s, 2 * target_avg - n_s))
        k_vals = [
            max(n_s, min(seq_len, int(round(k_top + ((num_layers - 1 - l_idx) / (num_layers - 1)) * (k_bot - k_top)))))
            for l_idx in range(num_layers)
        ]
        # Enforce monotone non-increasing sizes k_0 >= k_1 >= ... >= k_{L-1}
        for l_idx in range(num_layers - 2, -1, -1):
            if k_vals[l_idx] < k_vals[l_idx + 1]:
                k_vals[l_idx] = k_vals[l_idx + 1]

    in_s = torch.zeros(seq_len, dtype=torch.bool)
    if n_s > 0:
        in_s[s_cpu] = True
    non_s = torch.nonzero(~in_s, as_tuple=False).squeeze(-1)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(0)
    perm = non_s[torch.randperm(int(non_s.numel()), generator=gen)] if non_s.numel() > 0 else non_s

    per_layer: list[torch.Tensor] = []
    for k_l in k_vals:
        extra_n = max(0, min(int(perm.numel()), k_l - n_s))
        if extra_n > 0:
            u_l = torch.sort(torch.cat([s_cpu, perm[:extra_n]], dim=0)).values
        else:
            u_l = s_cpu
        per_layer.append(u_l.to(device=device, dtype=torch.long))
    return per_layer


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _assert_zero_dropout(model: nn.Module) -> None:
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Dropout) and getattr(mod, "p", 0.0) > 0.0:
            raise ValueError(
                f"Benchmark requires zero dropout for apples-to-apples checkpointing comparison; "
                f"found {name}.p={mod.p}"
            )
    cfg = getattr(model, "config", None)
    if cfg is not None and getattr(cfg, "attention_dropout", 0.0) > 0.0:
        raise ValueError(f"Benchmark requires attention_dropout=0.0, got {cfg.attention_dropout}")


def _git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or None
    except Exception:
        return None


def _latency_summary(samples: list[float]) -> dict[str, Any]:
    mean_v = sum(samples) / len(samples)
    med_v = statistics.median(samples)
    std_v = statistics.stdev(samples) if len(samples) >= 2 else 0.0
    return {
        "mean": round(mean_v, 2),
        "median": round(med_v, 2),
        "std": round(std_v, 2),
        "samples": [round(x, 2) for x in samples],
    }


def _collect_environment(device: torch.device, model: nn.Module | None = None) -> dict[str, Any]:
    import transformers

    triton_ver = None
    if TRITON_AVAILABLE:
        try:
            import triton

            triton_ver = getattr(triton, "__version__", "installed")
        except Exception:
            triton_ver = "unknown"

    env: dict[str, Any] = {
        "device": str(device),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "triton_available": TRITON_AVAILABLE,
        "triton_version": triton_ver,
        "liger_fused_ce_available": has_liger_fused_ce(),
        "git_commit": _git_commit(),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        env["gpu_name"] = props.name
        env["gpu_total_gb"] = round(props.total_memory / 1e9, 2)
        env["gpu_cc"] = f"{props.major}.{props.minor}"
    if model is not None:
        cfg = getattr(model, "config", None)
        if cfg is not None:
            env["hf_attn_implementation"] = getattr(cfg, "_attn_implementation", None)
            env["model_config"] = {
                "model_type": getattr(cfg, "model_type", None),
                "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
                "hidden_size": getattr(cfg, "hidden_size", None),
                "intermediate_size": getattr(cfg, "intermediate_size", None),
                "num_attention_heads": getattr(cfg, "num_attention_heads", None),
                "num_key_value_heads": getattr(cfg, "num_key_value_heads", None),
                "vocab_size": getattr(cfg, "vocab_size", None),
            }
    return env


def benchmark_hf_mode(
    model: nn.Module,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    pos_u: torch.Tensor,
    pos_s: torch.Tensor,
    mode_name: str,
    warmup: int,
    iters: int,
    backend: str,
    *,
    ce_chunk_size: int | None = None,
    use_liger: bool = False,
    fwd_chunk_size: int | None = 8192,
) -> dict[str, Any]:
    """Benchmark a HuggingFace CausalLM across dense baselines (no-ckpt, full-ckpt, partial-ckpt,
    torch.compile + fused/chunked CE) and CDWBPackedContext modes (packed-U, U-ckpt, nested,
    recompute-O, and single-pass online harvest).
    """
    device = input_ids.device
    seq_len = int(input_ids.shape[1])
    active_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
    active_mask[pos_u] = True
    _assert_zero_dropout(model)

    is_compiled_dense = mode_name in (
        "dense_full_ckpt_compiled",
        "dense_partial_ckpt_50_compiled",
        "dense_nockpt_compiled",
        *DENSE_CPU_OFFLOAD_MODES,
    )
    is_cpu_offload_dense = mode_name in DENSE_CPU_OFFLOAD_MODES
    is_dense = mode_name in DENSE_HF_MODES
    rho_eff = float(pos_u.numel()) / max(1, seq_len)

    # Precompute nested cones once outside timed iterations (matching active_mask precomputation).
    nested_pos_u: list[torch.Tensor] | None = None
    if mode_name in (
        "cdwb_nested_u_ckpt_fp8",
        "cdwb_nested_u_ckpt_stream",
        "cdwb_nested_u_ckpt_stream_recomp_o",
    ):
        n_layers = len(get_decoder_layers(model))
        nested_pos_u = build_ramped_nested_pos_u(seq_len, n_layers, pos_s, rho_eff, device)

    def _configure_ckpt_for_mode() -> None:
        if mode_name in (
            "dense_full_ckpt",
            "dense_full_ckpt_compiled",
        ):
            configure_partial_checkpointing(model, 1.0)
        elif mode_name == "dense_partial_ckpt_75_cpu_offload_compiled":
            configure_partial_checkpointing(model, 0.75)
        elif mode_name in (
            "dense_partial_ckpt_50",
            "dense_partial_ckpt_50_compiled",
            "dense_partial_ckpt_50_cpu_offload_compiled",
        ):
            configure_partial_checkpointing(model, 0.50)
        else:
            configure_partial_checkpointing(model, 0.0)
        # Keep ALL modes in matched train() mode (zero dropout already verified above).
        model.train()

    # For compiled dense baselines, compile individual decoder layers and restore originals on exit.
    saved_layer_forwards: list[tuple[nn.Module, Any]] = []
    if is_compiled_dense:
        layers = get_decoder_layers(model)
        for lyr in layers:
            saved_layer_forwards.append((lyr, lyr.forward))
            lyr.forward = torch.compile(lyr.forward, fullgraph=False)  # type: ignore[method-assign]

    eff_ce_chunk = ce_chunk_size
    eff_use_liger = use_liger
    if is_compiled_dense:
        eff_use_liger = True
        if eff_ce_chunk is None:
            eff_ce_chunk = 1024

    def _run_once(measure_saved: bool) -> tuple[float, float, int, int]:
        model.zero_grad(set_to_none=True)
        _configure_ckpt_for_mode()

        dev_bytes = 0
        cpu_bytes = 0

        if is_dense:
            _sync(device)
            t0 = time.perf_counter()
            if is_cpu_offload_dense:
                offload_ctx = _ActivationCPUOffload(
                    model,
                    pin_memory=(device.type == "cuda"),
                    measure_saved=measure_saved,
                )
                with offload_ctx:
                    h = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
                    loss = cdwb_selective_ce_loss(
                        h,
                        model.lm_head.weight,
                        targets,
                        pos_s,
                        chunk_size=eff_ce_chunk,
                        use_liger=eff_use_liger,
                    )
                if measure_saved:
                    dev_bytes = offload_ctx.device_bytes
                    cpu_bytes = offload_ctx._peak_host_bytes
            elif measure_saved:
                with track_saved_activation_bytes(exclude_params=model, primary_device=device) as mem:
                    h = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
                    loss = cdwb_selective_ce_loss(
                        h,
                        model.lm_head.weight,
                        targets,
                        pos_s,
                        chunk_size=eff_ce_chunk,
                        use_liger=eff_use_liger,
                    )
                dev_bytes, cpu_bytes = mem.device_bytes, mem.cpu_offload_bytes
            else:
                h = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
                loss = cdwb_selective_ce_loss(
                    h,
                    model.lm_head.weight,
                    targets,
                    pos_s,
                    chunk_size=eff_ce_chunk,
                    use_liger=eff_use_liger,
                )
            _sync(device)
            t1 = time.perf_counter()
            loss.backward()
        else:
            # (kv_storage, u_ckpt, is_nested, recompute_o_active, is_online)
            mode_cfg: dict[str, tuple[str, bool, bool, bool, bool]] = {
                "cdwb_exact": ("exact", False, False, False, False),
                "cdwb_resident_fp8": ("resident_fp8", False, False, False, False),
                "cdwb_stream_cpu": ("stream_cpu", False, False, False, False),
                "cdwb_u_ckpt_resident": ("resident_fp8", True, False, False, False),
                "cdwb_u_ckpt_stream": ("stream_cpu", True, False, False, False),
                "cdwb_nested_u_ckpt_fp8": ("resident_fp8", True, True, False, False),
                "cdwb_nested_u_ckpt_stream": ("stream_cpu", True, True, False, False),
                "cdwb_nested_u_ckpt_stream_recomp_o": ("stream_cpu", True, True, True, False),
                "cdwb_online_nested_u_ckpt_stream": ("stream_cpu", True, True, False, True),
                "cdwb_online_nested_u_ckpt_stream_recomp_o": ("stream_cpu", True, True, True, True),
                "prefix_stopgrad_u_ckpt_stream": ("stream_cpu", True, False, False, False),
                "prefix_stopgrad_u_ckpt_fp8": ("resident_fp8", True, False, False, False),
            }
            if mode_name not in mode_cfg:
                raise ValueError(f"Unknown mode_name={mode_name!r}")
            kv_storage, u_ckpt, is_nested, recomp_o, is_online = mode_cfg[mode_name]
            if mode_name.startswith("prefix_stopgrad_"):
                sg_mask = torch.zeros(int(input_ids.shape[1]), dtype=torch.bool, device=device)
                sg_mask[pos_s] = True
                ctx_mgr = CDWBPackedContext(
                    model,
                    sg_mask,
                    pos_s=pos_s,
                    kv_storage=kv_storage,  # type: ignore[arg-type]
                    backend=backend,
                    u_checkpointing=u_ckpt,
                    fwd_chunk_size=fwd_chunk_size,
                    recompute_o_active=recomp_o,
                )
            elif is_online:
                ctx_mgr = CDWBPackedContext(
                    model,
                    pos_s=pos_s,
                    kv_storage=kv_storage,  # type: ignore[arg-type]
                    backend=backend,
                    u_checkpointing=u_ckpt,
                    fwd_chunk_size=fwd_chunk_size,
                    recompute_o_active=recomp_o,
                    online_select_ratio=rho_eff,
                    online_nested=is_nested,
                )
            elif is_nested:
                assert nested_pos_u is not None
                ctx_mgr = CDWBPackedContext(
                    model,
                    pos_u_per_layer=nested_pos_u,
                    pos_s=pos_s,
                    kv_storage=kv_storage,  # type: ignore[arg-type]
                    backend=backend,
                    u_checkpointing=u_ckpt,
                    fwd_chunk_size=fwd_chunk_size,
                    recompute_o_active=recomp_o,
                )
            else:
                ctx_mgr = CDWBPackedContext(
                    model,
                    active_mask,
                    kv_storage=kv_storage,  # type: ignore[arg-type]
                    backend=backend,
                    u_checkpointing=u_ckpt,
                    fwd_chunk_size=fwd_chunk_size,
                    recompute_o_active=recomp_o,
                )
            _sync(device)
            t0 = time.perf_counter()
            with ctx_mgr as ctx:
                if measure_saved:
                    with track_saved_activation_bytes(
                        exclude_params=model, primary_device=device, prefetcher=ctx.prefetcher
                    ) as mem:
                        h = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
                        loss = cdwb_selective_ce_loss(
                            h,
                            model.lm_head.weight,
                            targets,
                            pos_s,
                            chunk_size=eff_ce_chunk,
                            use_liger=eff_use_liger,
                        )
                    dev_bytes, cpu_bytes = mem.device_bytes, mem.cpu_offload_bytes
                else:
                    h = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
                    loss = cdwb_selective_ce_loss(
                        h,
                        model.lm_head.weight,
                        targets,
                        pos_s,
                        chunk_size=eff_ce_chunk,
                        use_liger=eff_use_liger,
                    )
                _sync(device)
                t1 = time.perf_counter()
                loss.backward()

        _sync(device)
        t2 = time.perf_counter()
        return (t1 - t0) * 1e3, (t2 - t1) * 1e3, dev_bytes, cpu_bytes

    oom_info: dict[str, Any] | None = None
    phase = "uninstrumented_warmup"
    if device.type == "cuda":
        _cleanup_cuda(device)
        torch.cuda.reset_peak_memory_stats(device)
        start_mb = torch.cuda.memory_allocated(device) / 1e6
        print(f"  [start] {mode_name}: allocated={start_mb:.0f}MB", flush=True)

    try:
        # 1. Uninstrumented warmup FIRST so capacity/OOM checks never depend on autograd hooks.
        for _ in range(warmup):
            _run_once(measure_saved=False)
        model.zero_grad(set_to_none=True)
        _cleanup_cuda(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        # 2. Uninstrumented timed iterations.
        phase = "uninstrumented_timed"
        fwd_ms_list, bwd_ms_list, step_ms_list = [], [], []
        for _ in range(iters):
            f_ms, b_ms, _, _ = _run_once(measure_saved=False)
            fwd_ms_list.append(f_ms)
            bwd_ms_list.append(b_ms)
            step_ms_list.append(f_ms + b_ms)

        peak_cuda_mb = (
            torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
        )
        model.zero_grad(set_to_none=True)
        _cleanup_cuda(device)

        # 3. Dedicated saved-storage measurement pass (outside timing).
        phase = "saved_probe"
        _, _, dev_bytes, cpu_bytes = _run_once(measure_saved=True)
        model.zero_grad(set_to_none=True)
        _cleanup_cuda(device)

        fwd_stats = _latency_summary(fwd_ms_list)
        bwd_stats = _latency_summary(bwd_ms_list)
        step_stats = _latency_summary(step_ms_list)
        return {
            "mode": mode_name,
            "status": "ok",
            "fwd_ms": fwd_stats["mean"],
            "bwd_ms": bwd_stats["mean"],
            "step_ms": step_stats["mean"],
            "step_median_ms": step_stats["median"],
            "step_std_ms": step_stats["std"],
            "fwd_ms_samples": fwd_stats["samples"],
            "bwd_ms_samples": bwd_stats["samples"],
            "step_ms_samples": step_stats["samples"],
            "saved_device_mb": round(dev_bytes / 1e6, 3),
            "saved_cpu_offload_mb": round(cpu_bytes / 1e6, 3),
            "peak_cuda_mb": round(peak_cuda_mb, 2),
        }
    except _HostOffloadOOMError as exc:
        peak_oom_mb = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
        print(f"  [HOST_CAP] {mode_name} (phase={phase}): {exc}", flush=True)
        traceback.clear_frames(exc.__traceback__)
        oom_info = {
            "mode": mode_name,
            "status": "HOST_CAP",
            "oom_phase": phase,
            "error": str(exc),
            "fwd_ms": None,
            "bwd_ms": None,
            "step_ms": None,
            "step_median_ms": None,
            "step_std_ms": None,
            "saved_device_mb": None,
            "saved_cpu_offload_mb": None,
            "peak_cuda_mb": round(peak_oom_mb, 2),
        }
    except (torch.cuda.OutOfMemoryError, MemoryError) as exc:
        peak_oom_mb = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
        cur_oom_mb = torch.cuda.memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
        tb_tail = "".join(traceback.format_tb(exc.__traceback__)[-5:])
        print(
            f"  [OOM] {mode_name} (phase={phase}): cur={cur_oom_mb:.0f}MB peak={peak_oom_mb:.0f}MB | {exc}\n{tb_tail}",
            flush=True,
        )
        traceback.clear_frames(exc.__traceback__)
        oom_info = {
            "mode": mode_name,
            "status": "OOM",
            "oom_phase": phase,
            "error": str(exc),
            "fwd_ms": None,
            "bwd_ms": None,
            "step_ms": None,
            "step_median_ms": None,
            "step_std_ms": None,
            "saved_device_mb": None,
            "saved_cpu_offload_mb": None,
            "peak_cuda_mb": round(peak_oom_mb, 2),
        }
    finally:
        if saved_layer_forwards:
            for lyr, orig_fwd in saved_layer_forwards:
                lyr.forward = orig_fwd  # type: ignore[method-assign]
            try:
                torch._dynamo.reset()
            except Exception:
                pass
        configure_partial_checkpointing(model, 0.0)

    # Cleanup OUTSIDE `except` so `exc.__traceback__` has already been released.
    model.zero_grad(set_to_none=True)
    _cleanup_cuda(device)
    assert oom_info is not None
    return oom_info


def benchmark_hf_selection(
    model: nn.Module,
    input_ids: torch.Tensor,
    pos_s: torch.Tensor,
    rho: float,
    window_size: int,
    backend: str,
    iters: int,
) -> dict[str, Any]:
    """Measure wall-clock cost of `select_active_set_fast` (1-hop and 2-hop) separately."""
    device = input_ids.device
    out: dict[str, Any] = {}
    for hops in (1, 2):
        # Warmup
        _ = select_active_set_fast(
            model,
            input_ids,
            pos_s,
            window_size=window_size,
            target_ratio=rho,
            num_hops=hops,
            backend=backend,
        )
        _sync(device)
        samples: list[float] = []
        achieved_ratio = 0.0
        for _ in range(iters):
            _sync(device)
            t0 = time.perf_counter()
            res = select_active_set_fast(
                model,
                input_ids,
                pos_s,
                window_size=window_size,
                target_ratio=rho,
                num_hops=hops,
                backend=backend,
            )
            _sync(device)
            samples.append((time.perf_counter() - t0) * 1e3)
            achieved_ratio = float(res.active_ratio)
        stats = _latency_summary(samples)
        stats["achieved_ratio"] = round(achieved_ratio, 4)
        out[f"{hops}hop"] = stats
    _cleanup_cuda(device)
    return out


def benchmark_hf_scoring_fusion(
    model: nn.Module,
    input_ids: torch.Tensor,
    pos_s: torch.Tensor,
    rho: float,
    window_size: int,
    backend: str,
    iters: int,
    warmup: int = 1,
    head_chunk: int = 256,
) -> dict[str, Any]:
    """Measure exact incremental wall-clock cost of fused `harvest_during_scoring_pass` (1-hop,
    streaming zero-cache with rollout-time `S`) vs a matched bare GRPO scoring pass
    (`old_log_probs` + `entropies` via chunked float32 `lm_head`).
    """
    device = input_ids.device
    _assert_zero_dropout(model)
    if hasattr(model, "activation_checkpointing_disable"):
        model.activation_checkpointing_disable()
    elif hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.train()

    @torch.no_grad()
    def _run_bare_scoring() -> tuple[torch.Tensor, torch.Tensor]:
        hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state[0]
        return score_hidden_chunked(hidden, model.lm_head, input_ids, head_chunk=head_chunk)

    @torch.no_grad()
    def _run_fused_scoring():
        return harvest_during_scoring_pass(
            model,
            input_ids,
            decision_indices=pos_s,
            window_size=window_size,
            target_ratio=rho,
            num_hops=1,
            head_chunk=head_chunk,
            backend=backend,
        )

    # Warmup & numerical parity check between bare scoring and fused scoring
    lp_bare, ent_bare = _run_bare_scoring()
    res_fused = _run_fused_scoring()
    for _ in range(max(0, warmup - 1)):
        _ = _run_bare_scoring()
        _ = _run_fused_scoring()
    _sync(device)

    lp_max_diff = float((lp_bare - res_fused.old_log_probs).abs().max().item())
    ent_max_diff = float((ent_bare - res_fused.entropies).abs().max().item())
    del lp_bare, ent_bare, res_fused

    bare_samples: list[float] = []
    fused_samples: list[float] = []
    backbone_harvest_samples: list[float] = []
    lm_head_samples: list[float] = []
    selection_samples: list[float] = []
    achieved_ratio = 0.0
    qk_cache_bytes = -1
    backbone_fwd_count = 0
    harvest_mode = ""

    # Interleave bare and fused measurements per iteration to avoid GPU clock/thermal drift bias.
    for _ in range(iters):
        _sync(device)
        t0 = time.perf_counter()
        _ = _run_bare_scoring()
        _sync(device)
        bare_samples.append((time.perf_counter() - t0) * 1e3)

        _sync(device)
        t1 = time.perf_counter()
        res = _run_fused_scoring()
        _sync(device)
        fused_samples.append((time.perf_counter() - t1) * 1e3)
        backbone_harvest_samples.append(float(res.timing_ms["backbone_plus_harvest_ms"]))
        lm_head_samples.append(float(res.timing_ms["lm_head_ms"]))
        selection_samples.append(float(res.timing_ms["selection_ms"]))
        achieved_ratio = float(res.active_set.active_ratio)
        qk_cache_bytes = int(res.qk_cache_bytes)
        backbone_fwd_count = int(res.backbone_forward_count)
        harvest_mode = str(res.harvest_mode)

    bare_stats = _latency_summary(bare_samples)
    fused_stats = _latency_summary(fused_samples)
    _cleanup_cuda(device)
    return {
        "scoring_only": bare_stats,
        "scoring_plus_1hop": {
            **fused_stats,
            "harvest_mode": harvest_mode,
            "backbone_forward_count": backbone_fwd_count,
            "qk_cache_bytes": qk_cache_bytes,
            "achieved_ratio": round(achieved_ratio, 4),
            "backbone_plus_harvest_median_ms": round(statistics.median(backbone_harvest_samples), 2),
            "lm_head_median_ms": round(statistics.median(lm_head_samples), 2),
            "selection_median_ms": round(statistics.median(selection_samples), 2),
        },
        "incremental_1hop_mean_ms": round(fused_stats["mean"] - bare_stats["mean"], 2),
        "incremental_1hop_median_ms": round(fused_stats["median"] - bare_stats["median"], 2),
        "old_lp_max_abs_diff": lp_max_diff,
        "entropy_max_abs_diff": ent_max_diff,
    }


def benchmark_mode(
    blocks: nn.ModuleList,
    lm_head: nn.Linear,
    x_template: torch.Tensor,
    targets: torch.Tensor,
    pos_u: torch.Tensor,
    pos_s: torch.Tensor,
    mode_name: str,
    warmup: int,
    iters: int,
    backend: str,
) -> dict[str, Any]:
    device = x_template.device
    all_params = list(blocks.parameters()) + list(lm_head.parameters())
    nested_pos_u: list[torch.Tensor] | None = None
    if mode_name == "cdwb_nested_u_ckpt_stream":
        rho_eff = float(pos_u.numel()) / max(1, int(x_template.shape[1]))
        nested_pos_u = build_ramped_nested_pos_u(
            int(x_template.shape[1]), len(blocks), pos_s, rho_eff, device
        )

    def _clear_grads() -> None:
        for p in all_params:
            p.grad = None

    def _run_once(measure_saved: bool) -> tuple[float, float, int, int]:
        _clear_grads()
        x = x_template.detach().clone().requires_grad_(True)
        prefetcher = (
            CDWBStreamPrefetcher(device=device)
            if mode_name in ("cdwb_stream_cpu", "cdwb_u_ckpt_stream", "cdwb_nested_u_ckpt_stream")
            else None
        )

        def _forward_body() -> torch.Tensor:
            h = x
            if mode_name == "dense_nockpt":
                for blk in blocks:
                    h = blk(h, pos_u=None, mode="dense")
            elif mode_name == "dense_full_ckpt":
                for blk in blocks:
                    h = checkpoint(lambda inp, b=blk: b(inp, pos_u=None, mode="dense"), h, use_reentrant=False)
            elif mode_name == "cdwb_exact":
                for blk in blocks:
                    h = blk(h, pos_u=pos_u, mode="cdwb_packed", kv_storage="exact", backend=backend)
            elif mode_name == "cdwb_resident_fp8":
                for blk in blocks:
                    h = blk(h, pos_u=pos_u, mode="cdwb_packed", kv_storage="resident_fp8", backend=backend)
            elif mode_name == "cdwb_stream_cpu":
                for blk in blocks:
                    h = blk(
                        h,
                        pos_u=pos_u,
                        mode="cdwb_packed",
                        kv_storage="stream_cpu",
                        backend=backend,
                        prefetcher=prefetcher,
                    )
            elif mode_name == "cdwb_u_ckpt_resident":
                for blk in blocks:
                    h = blk(
                        h,
                        pos_u=pos_u,
                        mode="cdwb_packed",
                        kv_storage="resident_fp8",
                        backend=backend,
                        u_checkpointing=True,
                    )
            elif mode_name == "cdwb_u_ckpt_stream":
                for blk in blocks:
                    h = blk(
                        h,
                        pos_u=pos_u,
                        mode="cdwb_packed",
                        kv_storage="stream_cpu",
                        backend=backend,
                        prefetcher=prefetcher,
                        u_checkpointing=True,
                    )
            elif mode_name == "cdwb_nested_u_ckpt_stream":
                assert nested_pos_u is not None
                num_blks = len(blocks)
                for l_idx, blk in enumerate(blocks):
                    pos_q_l = nested_pos_u[l_idx + 1] if (l_idx + 1 < num_blks) else pos_s
                    h = blk(
                        h,
                        pos_u=nested_pos_u[l_idx],
                        pos_q=pos_q_l,
                        mode="cdwb_packed",
                        kv_storage="stream_cpu",
                        backend=backend,
                        prefetcher=prefetcher,
                        u_checkpointing=True,
                    )
            else:
                raise ValueError(f"Unknown mode_name={mode_name!r}")
            return cdwb_selective_ce_loss(h, lm_head.weight, targets, pos_s)

        dev_bytes = 0
        cpu_bytes = 0
        _sync(device)
        t0 = time.perf_counter()
        if measure_saved:
            with track_saved_activation_bytes(
                exclude_params=[blocks, lm_head], primary_device=device, prefetcher=prefetcher
            ) as mem:
                loss = _forward_body()
            dev_bytes, cpu_bytes = mem.device_bytes, mem.cpu_offload_bytes
        else:
            loss = _forward_body()
        _sync(device)
        t1 = time.perf_counter()
        loss.backward()
        _sync(device)
        t2 = time.perf_counter()
        return (t1 - t0) * 1e3, (t2 - t1) * 1e3, dev_bytes, cpu_bytes

    oom_info: dict[str, Any] | None = None
    phase = "uninstrumented_warmup"
    try:
        for _ in range(warmup):
            _run_once(measure_saved=False)
        _clear_grads()
        _cleanup_cuda(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        phase = "uninstrumented_timed"
        fwd_ms_list, bwd_ms_list, step_ms_list = [], [], []
        for _ in range(iters):
            f_ms, b_ms, _, _ = _run_once(measure_saved=False)
            fwd_ms_list.append(f_ms)
            bwd_ms_list.append(b_ms)
            step_ms_list.append(f_ms + b_ms)

        peak_cuda_mb = (
            torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
        )
        _clear_grads()
        _cleanup_cuda(device)

        phase = "saved_probe"
        _, _, dev_bytes, cpu_bytes = _run_once(measure_saved=True)
        _clear_grads()
        _cleanup_cuda(device)

        fwd_stats = _latency_summary(fwd_ms_list)
        bwd_stats = _latency_summary(bwd_ms_list)
        step_stats = _latency_summary(step_ms_list)
        return {
            "mode": mode_name,
            "status": "ok",
            "fwd_ms": fwd_stats["mean"],
            "bwd_ms": bwd_stats["mean"],
            "step_ms": step_stats["mean"],
            "step_median_ms": step_stats["median"],
            "step_std_ms": step_stats["std"],
            "fwd_ms_samples": fwd_stats["samples"],
            "bwd_ms_samples": bwd_stats["samples"],
            "step_ms_samples": step_stats["samples"],
            "saved_device_mb": round(dev_bytes / 1e6, 3),
            "saved_cpu_offload_mb": round(cpu_bytes / 1e6, 3),
            "peak_cuda_mb": round(peak_cuda_mb, 2),
        }
    except _HostOffloadOOMError as exc:
        peak_oom_mb = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
        print(f"  [HOST_CAP] {mode_name} (phase={phase}): {exc}", flush=True)
        traceback.clear_frames(exc.__traceback__)
        oom_info = {
            "mode": mode_name,
            "status": "HOST_CAP",
            "oom_phase": phase,
            "error": str(exc),
            "fwd_ms": None,
            "bwd_ms": None,
            "step_ms": None,
            "step_median_ms": None,
            "step_std_ms": None,
            "saved_device_mb": None,
            "saved_cpu_offload_mb": None,
            "peak_cuda_mb": round(peak_oom_mb, 2),
        }
    except (torch.cuda.OutOfMemoryError, MemoryError) as exc:
        peak_oom_mb = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
        traceback.clear_frames(exc.__traceback__)
        oom_info = {
            "mode": mode_name,
            "status": "OOM",
            "oom_phase": phase,
            "error": str(exc),
            "fwd_ms": None,
            "bwd_ms": None,
            "step_ms": None,
            "step_median_ms": None,
            "step_std_ms": None,
            "saved_device_mb": None,
            "saved_cpu_offload_mb": None,
            "peak_cuda_mb": round(peak_oom_mb, 2),
        }

    _clear_grads()
    _cleanup_cuda(device)
    assert oom_info is not None
    return oom_info


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark CDWB kernels & packed-U ops")
    parser.add_argument("--tiny-debug", action="store_true", help="Fast CPU smoke benchmark")
    parser.add_argument(
        "--hf-qwen3",
        action="store_true",
        help="Benchmark a HuggingFace Qwen3ForCausalLM via CDWBPackedContext",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional pretrained HF CausalLM ID (e.g. Qwen/Qwen3-8B) for GPU profiling",
    )
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or 'cuda'")
    parser.add_argument("--dtype", type=str, default="fp32", choices=["fp32", "bf16"])
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-kv-heads", type=int, default=2)
    parser.add_argument("--intermediate-size", type=int, default=768)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--rho", type=float, default=0.20)
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "triton", "ref"])
    parser.add_argument(
        "--measure-selection",
        action="store_true",
        help="Also time select_active_set_fast (1-hop & 2-hop) on the HF model path",
    )
    parser.add_argument(
        "--measure-scoring-fusion",
        action="store_true",
        help="Measure incremental latency of fused scoring_pass + 1-hop anchor harvesting vs bare scoring_pass",
    )
    parser.add_argument(
        "--head-chunk",
        type=int,
        default=256,
        help="Chunk size for lm_head scoring in --measure-scoring-fusion",
    )
    parser.add_argument(
        "--modes",
        type=str,
        default=None,
        help="Optional comma-separated subset of modes to run (default: all HF_MODES).",
    )
    parser.add_argument(
        "--train-mode",
        type=str,
        default="full_ft",
        choices=["full_ft", "lora"],
        help="Train all parameters ('full_ft') or attach float32 LoRA adapters ('lora').",
    )
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=float, default=64.0)
    parser.add_argument("--tiny-arch", type=str, default="qwen3", choices=["qwen3", "llama3"])
    parser.add_argument(
        "--ce-chunk-size",
        type=int,
        default=1024,
        help="Chunk size for selective linear cross-entropy (0 disables chunking).",
    )
    parser.add_argument(
        "--use-liger",
        action="store_true",
        help="Use Liger fused linear CE when installed (else chunked CE fallback).",
    )
    parser.add_argument(
        "--fwd-chunk-size",
        type=int,
        default=8192,
        help="Sequence chunk size for U-ckpt forward MLP/norm (0 disables chunking).",
    )
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    if args.tiny_debug:
        args.num_layers = 2
        args.hidden_size = 128
        args.num_heads = 8
        args.num_kv_heads = 2
        args.intermediate_size = 384
        args.vocab_size = 256
        args.seq_len = 128
        args.warmup = 1
        args.iters = 2

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    torch.manual_seed(0)
    m_u = max(1, int(round(args.rho * args.seq_len)))
    # Next-token scoring/loss positions lie in [0, T - 2] (token T - 1 has no next-token target).
    max_valid_pos = max(0, args.seq_len - 2)
    pos_u = torch.linspace(0, max_valid_pos, steps=min(m_u, max_valid_pos + 1), device=device).long().unique()
    pos_s = pos_u[-max(1, min(int(pos_u.numel()), m_u // 4)) :]

    all_modes = list(ALL_HF_MODES)
    if args.modes:
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        unknown = [m for m in modes if m not in all_modes]
        if unknown or not modes:
            raise ValueError(f"Unknown --modes {unknown!r}; expected subset of {all_modes}")
    else:
        modes = list(HF_MODES)
    ce_chunk = int(args.ce_chunk_size) if int(args.ce_chunk_size) > 0 else None
    fwd_chunk = int(args.fwd_chunk_size) if int(args.fwd_chunk_size) > 0 else None
    selection_timing: dict[str, Any] | None = None
    scoring_fusion_timing: dict[str, Any] | None = None
    effective_cfg: dict[str, Any] = {
        "device": str(device),
        "dtype": args.dtype,
        "train_mode": args.train_mode,
        "seq_len": args.seq_len,
        "rho": args.rho,
        "num_active": int(pos_u.numel()),
        "num_decision": int(pos_s.numel()),
        "warmup": args.warmup,
        "iters": args.iters,
        "backend": args.backend,
        "ce_chunk_size": ce_chunk,
        "use_liger": bool(args.use_liger),
        "fwd_chunk_size": fwd_chunk,
    }

    if args.model is not None or args.hf_qwen3:
        if args.model is not None:
            from transformers import AutoModelForCausalLM

            try:
                model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
            vocab = int(model.config.vocab_size)
            label = f"HF model={args.model}"
            effective_cfg["model"] = args.model
        elif args.tiny_arch == "llama3":
            from transformers import LlamaConfig, LlamaForCausalLM

            cfg = LlamaConfig(
                vocab_size=args.vocab_size,
                hidden_size=args.hidden_size,
                intermediate_size=args.intermediate_size,
                num_hidden_layers=args.num_layers,
                num_attention_heads=args.num_heads,
                num_key_value_heads=args.num_kv_heads,
                head_dim=args.hidden_size // args.num_heads,
                max_position_embeddings=max(512, args.seq_len + 16),
                attention_dropout=0.0,
                tie_word_embeddings=False,
            )
            model = LlamaForCausalLM(cfg).to(device=device, dtype=dtype)
            vocab = args.vocab_size
            label = f"HF LlamaForCausalLM (layers={args.num_layers}, hidden={args.hidden_size})"
            effective_cfg["hf_llama3_synthetic"] = True
        else:
            from transformers import Qwen3Config, Qwen3ForCausalLM

            cfg = Qwen3Config(
                vocab_size=args.vocab_size,
                hidden_size=args.hidden_size,
                intermediate_size=args.intermediate_size,
                num_hidden_layers=args.num_layers,
                num_attention_heads=args.num_heads,
                num_key_value_heads=args.num_kv_heads,
                head_dim=args.hidden_size // args.num_heads,
                max_position_embeddings=max(512, args.seq_len + 16),
                attention_dropout=0.0,
                tie_word_embeddings=False,
            )
            model = Qwen3ForCausalLM(cfg).to(device=device, dtype=dtype)
            vocab = args.vocab_size
            label = f"HF Qwen3ForCausalLM (layers={args.num_layers}, hidden={args.hidden_size})"
            effective_cfg["hf_qwen3_synthetic"] = True

        if args.train_mode == "lora":
            attach_lora(
                model,
                rank=int(args.lora_rank),
                alpha=float(args.lora_alpha),
                targets=DEFAULT_LORA_TARGETS,
                seed=0,
                adapter_dtype=torch.float32,
                freeze_base=True,
            )
            effective_cfg["lora_rank"] = int(args.lora_rank)
            effective_cfg["lora_alpha"] = float(args.lora_alpha)

        env = _collect_environment(device, model=model)
        input_ids = torch.randint(0, vocab, (1, args.seq_len), device=device)
        targets = torch.randint(0, vocab, (1, args.seq_len), device=device)

        print(
            f"=== CDWB Kernel & Packed-U Benchmark ({label} | {args.train_mode}) ===\n"
            f"device={device} gpu={env.get('gpu_name', 'n/a')} dtype={args.dtype} "
            f"triton={TRITON_AVAILABLE} liger={env.get('liger_fused_ce_available')} backend={args.backend} "
            f"hf_attn={env.get('hf_attn_implementation')}\n"
            f"T={args.seq_len} |U|={pos_u.numel()} ({pos_u.numel()/args.seq_len:.2f}) |S|={pos_s.numel()} "
            f"warmup={args.warmup} iters={args.iters} ce_chunk={ce_chunk} fwd_chunk={fwd_chunk}\n"
        )
        results = [
            benchmark_hf_mode(
                model,
                input_ids,
                targets,
                pos_u,
                pos_s,
                m,
                args.warmup,
                args.iters,
                args.backend,
                ce_chunk_size=ce_chunk,
                use_liger=bool(args.use_liger),
                fwd_chunk_size=fwd_chunk,
            )
            for m in modes
        ]
        if args.measure_selection:
            selection_timing = benchmark_hf_selection(
                model, input_ids, pos_s, args.rho, args.window_size, args.backend, max(2, min(args.iters, 3))
            )
        if args.measure_scoring_fusion:
            scoring_fusion_timing = benchmark_hf_scoring_fusion(
                model,
                input_ids,
                pos_s,
                args.rho,
                args.window_size,
                args.backend,
                iters=max(2, args.iters),
                warmup=args.warmup,
                head_chunk=args.head_chunk,
            )
    else:
        blocks = nn.ModuleList(
            [
                CDWBDecoderBlock(
                    args.hidden_size, args.num_heads, args.num_kv_heads, args.intermediate_size
                )
                for _ in range(args.num_layers)
            ]
        ).to(device=device, dtype=dtype)
        lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False).to(device=device, dtype=dtype)
        env = _collect_environment(device, model=None)
        effective_cfg.update(
            {
                "num_layers": args.num_layers,
                "hidden_size": args.hidden_size,
                "num_heads": args.num_heads,
                "num_kv_heads": args.num_kv_heads,
                "intermediate_size": args.intermediate_size,
                "vocab_size": args.vocab_size,
            }
        )

        x_template = torch.randn(1, args.seq_len, args.hidden_size, device=device, dtype=dtype)
        targets = torch.randint(0, args.vocab_size, (1, args.seq_len), device=device)

        print(
            f"=== CDWB Kernel & Packed-U Benchmark ===\n"
            f"device={device} dtype={args.dtype} triton={TRITON_AVAILABLE} backend={args.backend}\n"
            f"layers={args.num_layers} hidden={args.hidden_size} heads={args.num_heads}/{args.num_kv_heads} "
            f"ff={args.intermediate_size} T={args.seq_len} |U|={pos_u.numel()} ({pos_u.numel()/args.seq_len:.2f})\n"
        )
        results = [
            benchmark_mode(
                blocks, lm_head, x_template, targets, pos_u, pos_s, m, args.warmup, args.iters, args.backend
            )
            for m in modes
        ]

    print(
        f"{'Mode':<26} {'Fwd(ms)':>9} {'Bwd(ms)':>9} {'Step(ms)':>10} {'Std(ms)':>8} "
        f"{'Saved(MB)':>11} {'Peak(MB)':>10} {'Offload(MB)':>12}"
    )
    for r in results:
        if r["status"] != "ok":
            print(
                f"{r['mode']:<26} {'OOM':>9} {'OOM':>9} {'OOM':>10} {'-':>8} "
                f"{'-':>11} {str(r.get('peak_cuda_mb') or '-'):>10} {'-':>12}"
            )
            continue
        print(
            f"{r['mode']:<26} {r['fwd_ms']:>9.2f} {r['bwd_ms']:>9.2f} {r['step_ms']:>10.2f} "
            f"{r['step_std_ms']:>8.2f} {r['saved_device_mb']:>11.2f} {r['peak_cuda_mb']:>10.2f} "
            f"{r['saved_cpu_offload_mb']:>12.2f}"
        )

    if selection_timing is not None:
        print("\n=== Active-Set Selection Timing (`select_active_set_fast`, separate from step time) ===")
        for k, v in selection_timing.items():
            print(
                f"  {k}: mean={v['mean']:.2f}ms median={v['median']:.2f}ms std={v['std']:.2f}ms "
                f"achieved_ratio={v['achieved_ratio']:.4f}"
            )

    if scoring_fusion_timing is not None:
        so = scoring_fusion_timing["scoring_only"]
        sf = scoring_fusion_timing["scoring_plus_1hop"]
        print("\n=== Scoring-Pass 1-Hop Fusion Timing (`harvest_during_scoring_pass` vs bare scoring) ===")
        print(f"  scoring_only     : mean={so['mean']:.2f}ms median={so['median']:.2f}ms std={so['std']:.2f}ms")
        print(
            f"  scoring_plus_1hop: mean={sf['mean']:.2f}ms median={sf['median']:.2f}ms std={sf['std']:.2f}ms "
            f"| mode={sf['harvest_mode']} fwds={sf['backbone_forward_count']} qk_cache={sf['qk_cache_bytes']}B "
            f"achieved_ratio={sf['achieved_ratio']:.4f}"
        )
        print(
            f"  incremental_1hop : mean={scoring_fusion_timing['incremental_1hop_mean_ms']:+.2f}ms "
            f"median={scoring_fusion_timing['incremental_1hop_median_ms']:+.2f}ms "
            f"(old_lp_diff={scoring_fusion_timing['old_lp_max_abs_diff']:.2e}, "
            f"ent_diff={scoring_fusion_timing['entropy_max_abs_diff']:.2e})"
        )

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "environment": env,
            "config": effective_cfg,
            "results": results,
        }
        if selection_timing is not None:
            payload["selection_timing"] = selection_timing
        if scoring_fusion_timing is not None:
            payload["scoring_fusion_timing"] = scoring_fusion_timing
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"\nSaved JSON -> {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
