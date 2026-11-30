#!/usr/bin/env python3
"""H100 (T x rho) scaling sweep harness, break-even analyzer, and plotter for CDWB.

Sweeps sequence lengths (default: 4096, 8192, 16384, 32768) and target active ratios
(default: 0.10, 0.20, 0.30) across dense baselines (`dense_nockpt`, `dense_full_ckpt`) and
CDWB packed-U modes (`cdwb_exact`, `cdwb_resident_fp8`, `cdwb_stream_cpu`, plus any U-ckpt
modes present in `scripts/benchmark_kernels.py`), alongside `select_active_set_fast` (1-hop
and 2-hop) timing.

Design properties:
  - Fixed decision-token set `S` per sequence length `T` (`|S| = round(top_frac * T)`,
    strictly `S ⊆ U` for every `rho >= top_frac`) so dense baselines are 100% matched across
    `rho` and only benchmarked once per `(T, |S|)`.
  - Clean per-cell OOM handling for both training modes and selection passes, with incremental
    strict-JSON (`allow_nan=False`) checkpoints after every cell.
  - Exact compute-amortized PPO-epoch speedup & break-even analysis for K = 1, 2, 4 epochs
    across standalone 1-hop, standalone 2-hop, scoring-pass fused 1-hop (zero extra forward),
    and scoring-pass fused 2-hop (1 extra forward).
  - 2-panel scaling figure (`scaling_sweep.png`) + `--plot-only` regeneration mode.

Usage:
    # Fast CPU smoke test
    python scripts/sweep_scaling.py --tiny-debug --output-dir outputs/debug_sweep

    # Full H100 scaling sweep
    python scripts/sweep_scaling.py --model Qwen/Qwen3-8B --device cuda --dtype bf16 \
        --seq-lens 4096,8192,16384,32768 --rhos 0.10,0.20,0.30 \
        --iters 5 --warmup 1 --output-dir outputs/h100_sweep_qwen3_8b

    # Re-plot from saved JSON without GPU
    python scripts/sweep_scaling.py --plot-only outputs/h100_sweep_qwen3_8b/scaling_sweep.json
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import re
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from cdwb.lora import DEFAULT_LORA_TARGETS, attach_lora
from scripts import benchmark_kernels as bk

SCHEMA_VERSION = 2
RESULTS_FILENAME = "scaling_sweep.json"
PLOT_FILENAME = "scaling_sweep.png"

DENSE_MODES = (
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
CANONICAL_CDWB_MODES = ("cdwb_exact", "cdwb_resident_fp8", "cdwb_stream_cpu")
CANONICAL_MODES = ("dense_nockpt", "dense_full_ckpt", *CANONICAL_CDWB_MODES)


# ======================================================================================
# Helpers: strict JSON, mode discovery, matched S/U construction
# ======================================================================================


def _json_safe(obj: Any) -> Any:
    """Recursively convert to strict-JSON-safe objects (NaN / Inf -> None)."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_json_safe(payload), f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def _parse_int_list(raw: str, name: str) -> list[int]:
    vals = [int(x.strip()) for x in str(raw).split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"--{name} must contain positive integers, got {raw!r}")
    return list(dict.fromkeys(vals))


def _parse_float_list(raw: str, name: str) -> list[float]:
    vals = [float(x.strip()) for x in str(raw).split(",") if x.strip()]
    if not vals or any(not (0.0 < v <= 1.0) for v in vals):
        raise ValueError(f"--{name} must contain floats in (0, 1], got {raw!r}")
    return list(dict.fromkeys(vals))


def detect_available_hf_modes(benchmark_mod: Any = bk) -> list[str]:
    """Discover supported HF benchmark modes, gracefully picking up any U-ckpt modes.

    Prefers explicit mode lists exported by `benchmark_kernels.py` when present; falls back
    to scanning `benchmark_hf_mode` source for full mode identifiers (excluding trailing-`_`
    prefix literals such as `"cdwb_u_ckpt_"`).
    """
    found: list[str] = list(CANONICAL_MODES)

    explicit_found = False
    for attr in ("HF_MODES", "SUPPORTED_HF_MODES", "DEFAULT_HF_MODES", "MODES", "DEFAULT_MODES"):
        val = getattr(benchmark_mod, attr, None)
        if isinstance(val, (list, tuple)) and val:
            explicit_found = True
            for item in val:
                if isinstance(item, str) and not item.endswith("_") and item not in found:
                    found.append(item)

    fn = getattr(benchmark_mod, "benchmark_hf_mode", None)
    if fn is not None and not explicit_found:
        try:
            src = inspect.getsource(fn)
            for match in re.findall(r"""['"]((?:cdwb|dense)_[a-z0-9_]*[a-z0-9])['"]""", src):
                if match not in found:
                    found.append(match)
        except (OSError, TypeError):
            pass
    elif fn is not None:
        # Still pick up concrete dictionary/equality mode literals not ending in '_'.
        try:
            src = inspect.getsource(fn)
            for match in re.findall(r"""['"]((?:cdwb|dense)_[a-z0-9_]*[a-z0-9])['"]""", src):
                if match not in found:
                    found.append(match)
        except (OSError, TypeError):
            pass

    return found


def build_matched_positions(
    seq_len: int,
    rho: float,
    top_frac: float,
    device: torch.device,
    *,
    s_pattern: str = "suffix",
    num_turns: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct `(pos_u, pos_s)` with `pos_s ⊆ pos_u`, `|pos_u| == round(rho * T)`, and
    `pos_s` invariant across all `rho >= top_frac`.

    `s_pattern`:
      - `"suffix"` (default): decision tokens `S` placed uniformly across `[T // 2, T - 1]`.
      - `"multiturn"`: scattered multi-turn assistant spans (`num_turns` contiguous assistant blocks
        interleaved with long tool/observation turns across `[0, T - 1]`), matching real agent SFT.
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if s_pattern not in ("suffix", "multiturn"):
        raise ValueError(f"Unknown s_pattern={s_pattern!r}; expected 'suffix' or 'multiturn'")
    m_u = max(1, min(seq_len, int(round(float(rho) * seq_len))))
    m_s_target = max(1, min(seq_len, int(round(float(top_frac) * seq_len))))
    m_s = min(m_s_target, m_u)

    if s_pattern == "multiturn":
        turns = max(1, min(int(num_turns), m_s))
        span_len = max(1, m_s // turns)
        rem = m_s - span_len * turns
        spans: list[torch.Tensor] = []
        # Place `turns` assistant spans evenly spaced across the trajectory with long tool gaps.
        stride = max(1, seq_len // (turns + 1))
        for t_idx in range(turns):
            this_len = span_len + (1 if t_idx < rem else 0)
            start = min(seq_len - this_len, max(0, (t_idx + 1) * stride - this_len // 2))
            spans.append(torch.arange(start, start + this_len, dtype=torch.long))
        pos_s = torch.unique(torch.cat(spans), sorted=True)
        if pos_s.numel() < m_s:
            in_s = torch.zeros(seq_len, dtype=torch.bool)
            in_s[pos_s] = True
            avail = (~in_s).nonzero(as_tuple=False).squeeze(-1)
            extra_needed = m_s - int(pos_s.numel())
            pos_s = torch.sort(torch.cat([pos_s, avail[-extra_needed:]])).values
        elif pos_s.numel() > m_s:
            pos_s = pos_s[:m_s]
    else:
        resp_start = max(0, min(seq_len - m_s, seq_len // 2))
        pos_s = torch.linspace(resp_start, seq_len - 1, steps=m_s, device="cpu").round().long().unique(sorted=True)
        if pos_s.numel() < m_s:
            in_s = torch.zeros(seq_len, dtype=torch.bool)
            in_s[pos_s] = True
            avail = torch.arange(resp_start, seq_len, dtype=torch.long)
            avail = avail[~in_s[avail]]
            extra_needed = m_s - int(pos_s.numel())
            pos_s = torch.sort(torch.cat([pos_s, avail[-extra_needed:]])).values

    need_extra = m_u - int(pos_s.numel())
    if need_extra > 0:
        in_s = torch.zeros(seq_len, dtype=torch.bool)
        in_s[pos_s] = True
        pool = (~in_s).nonzero(as_tuple=False).squeeze(-1)
        pick_idx = torch.linspace(0, pool.numel() - 1, steps=need_extra).round().long().unique(sorted=True)
        if pick_idx.numel() < need_extra:
            picked_mask = torch.zeros(pool.numel(), dtype=torch.bool)
            picked_mask[pick_idx] = True
            rem = (~picked_mask).nonzero(as_tuple=False).squeeze(-1)
            pick_idx = torch.sort(torch.cat([pick_idx, rem[: need_extra - int(pick_idx.numel())]])).values
        pos_u = torch.sort(torch.cat([pos_s, pool[pick_idx]])).values
    else:
        pos_u = pos_s.clone()

    return pos_u.to(device=device), pos_s.to(device=device)


# ======================================================================================
# Compute-amortized speedup & break-even analytics
# ======================================================================================


def _step_ms(entry: Optional[dict[str, Any]], use_median: bool = True) -> Optional[float]:
    if not entry or entry.get("status") != "ok":
        return None
    key = "step_median_ms" if use_median else "step_ms"
    val = entry.get(key)
    if val is None:
        val = entry.get("step_ms")
    if val is None or not math.isfinite(float(val)) or float(val) <= 0.0:
        return None
    return float(val)


def _selection_ms(sel_timing: Optional[dict[str, Any]], key: str) -> Optional[float]:
    if not sel_timing or sel_timing.get("status") == "OOM":
        return None
    block = sel_timing.get(key)
    if not isinstance(block, dict):
        return None
    val = block.get("median", block.get("mean"))
    if val is None or not math.isfinite(float(val)) or float(val) < 0.0:
        return None
    return float(val)


def compute_amortized_analysis(
    base_entry: Optional[dict[str, Any]],
    cdwb_entry: Optional[dict[str, Any]],
    selection_timing: Optional[dict[str, Any]],
    ppo_epochs_list: Sequence[int] = (1, 2, 4),
    learner_fractions: Sequence[float] = (0.25, 0.40, 0.60),
) -> dict[str, Any]:
    """Compute precomputed-U speedup, K-epoch amortized speedups, and exact break-even K*.

    Definitions (using median step latency to filter iter-0 compilation/allocator jitter):
      - `t_base`: dense_full_ckpt step time (ms)
      - `t_cdwb`: CDWB mode step time (ms)
      - `t_sel`:  selection overhead paid ONCE per rollout batch before `K` PPO epochs (ms)
      - Amortized CDWB step time over `K` PPO epochs: `t_cdwb + t_sel / K`
      - Amortized learner speedup: `S_amort(K) = t_base / (t_cdwb + t_sel / K)`
      - Continuous break-even `K*` (where `S_amort(K*) = 1`):
            `K* = t_sel / (t_base - t_cdwb)`  if `t_base > t_cdwb`, else `None` (no break-even).
      - Smallest integer `K >= 1` achieving strict speedup (`S_amort(K) > 1`):
            `1` if `K* == 0`, else `floor(K*) + 1`.
    """
    t_base = _step_ms(base_entry, use_median=True)
    t_cdwb = _step_ms(cdwb_entry, use_median=True)
    if t_base is None or t_cdwb is None:
        return {
            "available": False,
            "reason": "baseline or CDWB mode did not complete (OOM or unsupported)",
        }

    bwd_base = base_entry.get("bwd_ms") if base_entry else None
    bwd_cdwb = cdwb_entry.get("bwd_ms") if cdwb_entry else None
    fwd_base = base_entry.get("fwd_ms") if base_entry else None
    raw_bwd_speedup = (
        float(bwd_base) / float(bwd_cdwb)
        if (bwd_base is not None and bwd_cdwb is not None and float(bwd_cdwb) > 0.0)
        else None
    )

    t_1hop = _selection_ms(selection_timing, "1hop")
    t_2hop = _selection_ms(selection_timing, "2hop")

    # Honest incremental harvesting overhead when fused into the mandatory GRPO scoring pass:
    # `select_active_set_fast(1hop)` runs 1 backbone forward + harvest hooks, so incremental
    # overhead above the mandatory scoring forward is `max(0, t_1hop - fwd_base)`.
    inc_1hop: Optional[float] = None
    if t_1hop is not None and fwd_base is not None and math.isfinite(float(fwd_base)):
        inc_1hop = max(0.0, t_1hop - float(fwd_base))

    strategies: dict[str, Optional[float]] = {
        "precomputed_u_ceiling": 0.0,
        "scoring_fused_1hop": inc_1hop,
        "scoring_fused_2hop_qkcache": (2.0 * inc_1hop) if inc_1hop is not None else None,
        "scoring_fused_2hop_no_qkcache": (
            max(0.0, t_2hop - float(fwd_base))
            if (t_2hop is not None and fwd_base is not None and math.isfinite(float(fwd_base)))
            else (max(0.0, t_2hop - t_1hop) if (t_1hop is not None and t_2hop is not None) else None)
        ),
        "1hop": t_1hop,
        "2hop": t_2hop,
    }

    per_strategy: dict[str, Any] = {}
    delta = t_base - t_cdwb
    for strat_name, t_sel in strategies.items():
        if t_sel is None:
            per_strategy[strat_name] = {"available": False}
            continue
        if delta > 0.0:
            k_star = t_sel / delta
            k_int = 1 if k_star == 0.0 else int(math.floor(k_star)) + 1
        else:
            k_star = None
            k_int = None

        speedup_by_k: dict[str, float] = {}
        amort_ms_by_k: dict[str, float] = {}
        e2e_by_k: dict[str, dict[str, float]] = {}
        for k in ppo_epochs_list:
            kf = float(k)
            amort_ms = t_cdwb + t_sel / kf
            sp = t_base / amort_ms
            speedup_by_k[str(k)] = round(sp, 4)
            amort_ms_by_k[str(k)] = round(amort_ms, 2)
            e2e_by_k[str(k)] = {
                f"f={f:g}": round(1.0 / ((1.0 - f) + f / sp), 4) for f in learner_fractions
            }

        per_strategy[strat_name] = {
            "available": True,
            "selection_ms": round(t_sel, 2),
            "break_even_k": round(k_star, 4) if k_star is not None else None,
            "break_even_k_int": k_int,
            "speedup_by_k": speedup_by_k,
            "amortized_step_ms_by_k": amort_ms_by_k,
            "e2e_throughput_gain_by_k": e2e_by_k,
        }

    return {
        "available": True,
        "base_step_median_ms": round(t_base, 2),
        "cdwb_step_median_ms": round(t_cdwb, 2),
        "raw_step_speedup": round(t_base / t_cdwb, 4),
        "raw_bwd_speedup": round(raw_bwd_speedup, 4) if raw_bwd_speedup is not None else None,
        "strategies": per_strategy,
    }


def _safe_benchmark_hf_selection(
    model: nn.Module,
    input_ids: torch.Tensor,
    pos_s: torch.Tensor,
    rho: float,
    window_size: int,
    backend: str,
    iters: int,
) -> dict[str, Any]:
    """Run `benchmark_hf_selection` with clean CUDA OOM protection and fresh peak-memory stats."""
    device = input_ids.device
    if device.type == "cuda":
        bk._cleanup_cuda(device)
        torch.cuda.reset_peak_memory_stats(device)
    oom_payload: Optional[dict[str, Any]] = None
    try:
        res = bk.benchmark_hf_selection(
            model=model,
            input_ids=input_ids,
            pos_s=pos_s,
            rho=rho,
            window_size=window_size,
            backend=backend,
            iters=iters,
        )
        return {"status": "ok", **res}
    except torch.cuda.OutOfMemoryError as exc:
        peak_mb = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
        traceback.clear_frames(exc.__traceback__)
        oom_payload = {
            "status": "OOM",
            "error": str(exc),
            "peak_cuda_mb": round(peak_mb, 2),
        }
    model.zero_grad(set_to_none=True)
    bk._cleanup_cuda(device)
    assert oom_payload is not None
    return oom_payload


def _safe_benchmark_hf_mode(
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
    ce_chunk_size: Optional[int] = None,
    use_liger: bool = False,
    fwd_chunk_size: Optional[int] = 8192,
) -> dict[str, Any]:
    """Wrap `benchmark_hf_mode` to gracefully record unsupported mode names without aborting."""
    try:
        return bk.benchmark_hf_mode(
            model=model,
            input_ids=input_ids,
            targets=targets,
            pos_u=pos_u,
            pos_s=pos_s,
            mode_name=mode_name,
            warmup=warmup,
            iters=iters,
            backend=backend,
            ce_chunk_size=ce_chunk_size,
            use_liger=use_liger,
            fwd_chunk_size=fwd_chunk_size,
        )
    except ValueError as exc:
        if "Unknown mode_name" in str(exc):
            return {
                "mode": mode_name,
                "status": "unsupported",
                "error": str(exc),
                "fwd_ms": None,
                "bwd_ms": None,
                "step_ms": None,
                "step_median_ms": None,
                "step_std_ms": None,
                "saved_device_mb": None,
                "saved_cpu_offload_mb": None,
                "peak_cuda_mb": None,
            }
        raise


# ======================================================================================
# Sweep runner
# ======================================================================================


def _build_model(args: argparse.Namespace, device: torch.device, dtype: torch.dtype, max_seq_len: int) -> tuple[nn.Module, int, str]:
    if args.model is not None:
        from transformers import AutoModelForCausalLM

        try:
            model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
        vocab = int(model.config.vocab_size)
        label = args.model
    elif getattr(args, "tiny_arch", "qwen3") == "llama3":
        from transformers import LlamaConfig, LlamaForCausalLM

        cfg = LlamaConfig(
            vocab_size=args.vocab_size,
            hidden_size=args.hidden_size,
            intermediate_size=args.intermediate_size,
            num_hidden_layers=args.num_layers,
            num_attention_heads=args.num_heads,
            num_key_value_heads=args.num_kv_heads,
            head_dim=args.hidden_size // args.num_heads,
            max_position_embeddings=max(512, max_seq_len + 64),
            attention_dropout=0.0,
            tie_word_embeddings=False,
        )
        model = LlamaForCausalLM(cfg).to(device=device, dtype=dtype)
        vocab = int(args.vocab_size)
        label = f"Llama3-synthetic(L={args.num_layers},d={args.hidden_size})"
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
            max_position_embeddings=max(512, max_seq_len + 64),
            attention_dropout=0.0,
            tie_word_embeddings=False,
        )
        model = Qwen3ForCausalLM(cfg).to(device=device, dtype=dtype)
        vocab = int(args.vocab_size)
        label = f"Qwen3-synthetic(L={args.num_layers},d={args.hidden_size})"

    train_mode = getattr(args, "train_mode", "full_ft")
    if train_mode == "lora":
        attach_lora(
            model,
            rank=int(getattr(args, "lora_rank", 32)),
            alpha=float(getattr(args, "lora_alpha", 64.0)),
            targets=DEFAULT_LORA_TARGETS,
            seed=int(args.seed),
            adapter_dtype=torch.float32,
            freeze_base=True,
        )
        label = f"{label}[lora-r{int(getattr(args, 'lora_rank', 32))}]"
    else:
        for p in model.parameters():
            p.requires_grad_(True)
        label = f"{label}[full-ft]"
    return model, vocab, label


def run_scaling_sweep(args: argparse.Namespace) -> dict[str, Any]:
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    seq_lens = _parse_int_list(args.seq_lens, "seq-lens")
    rhos = _parse_float_list(args.rhos, "rhos")
    ppo_epochs_list = _parse_int_list(args.ppo_epochs_list, "ppo-epochs-list")

    detected_modes = detect_available_hf_modes(bk)
    if args.modes:
        requested = [m.strip() for m in args.modes.split(",") if m.strip()]
        modes = list(dict.fromkeys(requested))
    else:
        modes = list(detected_modes)
        if getattr(args, "include_compiled_baselines", False):
            for cm_dense in ("dense_full_ckpt_compiled", "dense_partial_ckpt_50_compiled"):
                if cm_dense not in modes:
                    modes.insert(2, cm_dense)

    dense_modes = [m for m in modes if m in DENSE_MODES]
    cdwb_modes = [m for m in modes if m not in DENSE_MODES]
    ce_chunk_raw = getattr(args, "ce_chunk_size", 1024)
    ce_chunk = int(ce_chunk_raw) if (ce_chunk_raw is not None and int(ce_chunk_raw) > 0) else None
    use_liger = bool(getattr(args, "use_liger", False))
    fwd_chunk_raw = getattr(args, "fwd_chunk_size", 8192)
    fwd_chunk = int(fwd_chunk_raw) if (fwd_chunk_raw is not None and int(fwd_chunk_raw) > 0) else None
    s_pattern = str(getattr(args, "s_pattern", "suffix"))
    num_turns = int(getattr(args, "num_turns", 6))
    train_mode = str(getattr(args, "train_mode", "full_ft"))

    model, vocab_size, model_label = _build_model(args, device, dtype, max(seq_lens))
    env = bk._collect_environment(device, model=model)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / RESULTS_FILENAME

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": env,
        "config": {
            "model": model_label,
            "train_mode": train_mode,
            "tiny_debug": bool(args.tiny_debug),
            "device": str(device),
            "dtype": args.dtype,
            "backend": args.backend,
            "seq_lens": seq_lens,
            "rhos": rhos,
            "top_frac": float(args.top_frac),
            "s_pattern": s_pattern,
            "num_turns": num_turns,
            "ce_chunk_size": ce_chunk,
            "use_liger": use_liger,
            "fwd_chunk_size": fwd_chunk,
            "window_size": int(args.window_size),
            "warmup": int(args.warmup),
            "iters": int(args.iters),
            "selection_iters": int(args.selection_iters),
            "measure_selection": bool(not args.skip_selection),
            "ppo_epochs_list": ppo_epochs_list,
            "detected_modes": detected_modes,
            "modes": modes,
            "dense_modes": dense_modes,
            "cdwb_modes": cdwb_modes,
        },
        "baselines": {},
        "cells": [],
        "grid": {},
    }

    print(
        f"=== CDWB Scaling Sweep ({model_label}) ===\n"
        f"device={device} gpu={env.get('gpu_name', 'cpu')} dtype={args.dtype} backend={args.backend} "
        f"train_mode={train_mode} s_pattern={s_pattern} ce_chunk={ce_chunk} liger={use_liger}\n"
        f"seq_lens={seq_lens} rhos={rhos} top_frac={args.top_frac} modes={modes}\n",
        flush=True,
    )

    # Cache dense baselines per (seq_len, m_s) so they run once per T when S is matched across rho.
    baseline_cache: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}

    for seq_len in seq_lens:
        torch.manual_seed(int(args.seed) + seq_len)
        input_ids = torch.randint(0, vocab_size, (1, seq_len), device=device)
        targets = torch.randint(0, vocab_size, (1, seq_len), device=device)
        t_key = str(seq_len)
        report["grid"][t_key] = {}

        for rho in rhos:
            r_key = f"{rho:g}"
            pos_u, pos_s = build_matched_positions(
                seq_len, rho, args.top_frac, device, s_pattern=s_pattern, num_turns=num_turns
            )
            m_u = int(pos_u.numel())
            m_s = int(pos_s.numel())
            achieved_rho = m_u / float(seq_len)

            print(
                f"\n--- Cell T={seq_len}, rho={rho:g} (|U|={m_u}, achieved={achieved_rho:.4f}, |S|={m_s}) ---",
                flush=True,
            )

            cache_key = (seq_len, m_s)
            if cache_key not in baseline_cache:
                base_res: dict[str, dict[str, Any]] = {}
                for dm in dense_modes:
                    base_res[dm] = _safe_benchmark_hf_mode(
                        model,
                        input_ids,
                        targets,
                        pos_u,
                        pos_s,
                        dm,
                        args.warmup,
                        args.iters,
                        args.backend,
                        ce_chunk_size=ce_chunk,
                        use_liger=use_liger,
                        fwd_chunk_size=fwd_chunk,
                    )
                baseline_cache[cache_key] = base_res
                report["baselines"].setdefault(t_key, base_res)
            else:
                base_res = baseline_cache[cache_key]

            mode_results: dict[str, dict[str, Any]] = dict(base_res)
            for cm in cdwb_modes:
                mode_results[cm] = _safe_benchmark_hf_mode(
                    model,
                    input_ids,
                    targets,
                    pos_u,
                    pos_s,
                    cm,
                    args.warmup,
                    args.iters,
                    args.backend,
                    ce_chunk_size=ce_chunk,
                    use_liger=use_liger,
                    fwd_chunk_size=fwd_chunk,
                )

            sel_timing: Optional[dict[str, Any]] = None
            if not args.skip_selection:
                sel_timing = _safe_benchmark_hf_selection(
                    model=model,
                    input_ids=input_ids,
                    pos_s=pos_s,
                    rho=rho,
                    window_size=args.window_size,
                    backend=args.backend,
                    iters=args.selection_iters,
                )

            base_ref = mode_results.get("dense_full_ckpt")
            partial_ref = mode_results.get("dense_partial_ckpt_50")
            # Fastest non-OOM dense baseline in this cell (including compiled / partial ckpt).
            best_dense_name: Optional[str] = None
            best_dense_entry: Optional[dict[str, Any]] = None
            best_dense_ms: Optional[float] = None
            for dm in dense_modes:
                ent = mode_results.get(dm)
                ms = _step_ms(ent, use_median=True)
                if ms is not None and (best_dense_ms is None or ms < best_dense_ms):
                    best_dense_ms = ms
                    best_dense_name = dm
                    best_dense_entry = ent

            amortized: dict[str, Any] = {}
            amortized_partial: dict[str, Any] = {}
            amortized_best: dict[str, Any] = {}
            for cm in cdwb_modes:
                # Online single-pass modes already include selection inside step_median_ms.
                cm_sel = None if cm.startswith("cdwb_online_") else sel_timing
                amortized[cm] = compute_amortized_analysis(
                    base_entry=base_ref,
                    cdwb_entry=mode_results.get(cm),
                    selection_timing=cm_sel,
                    ppo_epochs_list=ppo_epochs_list,
                )
                if partial_ref is not None:
                    amortized_partial[cm] = compute_amortized_analysis(
                        base_entry=partial_ref,
                        cdwb_entry=mode_results.get(cm),
                        selection_timing=cm_sel,
                        ppo_epochs_list=ppo_epochs_list,
                    )
                if best_dense_entry is not None:
                    amortized_best[cm] = compute_amortized_analysis(
                        base_entry=best_dense_entry,
                        cdwb_entry=mode_results.get(cm),
                        selection_timing=cm_sel,
                        ppo_epochs_list=ppo_epochs_list,
                    )

            cell = {
                "seq_len": seq_len,
                "rho": float(rho),
                "num_active": m_u,
                "num_decision": m_s,
                "achieved_rho": round(achieved_rho, 4),
                "best_dense_baseline": best_dense_name,
                "results": mode_results,
                "selection_timing": sel_timing,
                "amortized_vs_dense_full_ckpt": amortized,
                "amortized_vs_dense_partial_ckpt_50": amortized_partial,
                "amortized_vs_best_dense": amortized_best,
            }
            report["cells"].append(cell)
            report["grid"][t_key][r_key] = cell

            _print_cell_summary(cell, ppo_epochs_list)
            _write_json_atomic(json_path, report)

        del input_ids, targets
        bk._cleanup_cuda(device)

    print(f"\nSaved scaling sweep JSON -> {json_path}", flush=True)
    return report


def _print_cell_summary(cell: dict[str, Any], ppo_epochs_list: Sequence[int]) -> None:
    print(
        f"  {'Mode':<22} {'Status':<8} {'StepMed(ms)':>12} {'Bwd(ms)':>9} {'Saved(MB)':>10} {'Peak(MB)':>10}",
        flush=True,
    )
    for m, r in cell["results"].items():
        if r.get("status") != "ok":
            peak = r.get("peak_cuda_mb")
            peak_s = f"{peak:.1f}" if peak is not None else "-"
            print(f"  {m:<22} {r.get('status', 'ERR'):<8} {'-':>12} {'-':>9} {'-':>10} {peak_s:>10}", flush=True)
            continue
        print(
            f"  {m:<22} {'ok':<8} {r['step_median_ms']:>12.2f} {r['bwd_ms']:>9.2f} "
            f"{r['saved_device_mb']:>10.2f} {r['peak_cuda_mb']:>10.2f}",
            flush=True,
        )
    sel = cell.get("selection_timing")
    if isinstance(sel, dict) and sel.get("status") == "ok":
        h1 = sel.get("1hop", {}).get("median")
        h2 = sel.get("2hop", {}).get("median")
        print(f"  Selection median: 1-hop={h1}ms, 2-hop={h2}ms", flush=True)
    for cm, am in cell.get("amortized_vs_dense_full_ckpt", {}).items():
        if not am.get("available"):
            continue
        strats = am["strategies"]
        s1 = strats.get("1hop", {})
        s2 = strats.get("2hop", {})
        k_str = ", ".join(
            f"K={k}:{s1.get('speedup_by_k', {}).get(str(k), 'n/a')}x" for k in ppo_epochs_list
        ) if s1.get("available") else "n/a"
        print(
            f"  [{cm}] raw={am['raw_step_speedup']:.2f}x | 1-hop K*={s1.get('break_even_k')} ({k_str}) | "
            f"2-hop K*={s2.get('break_even_k')}",
            flush=True,
        )


# ======================================================================================
# 2-panel scaling plotter
# ======================================================================================


def _format_seq_tick(t: int) -> str:
    if t >= 1024 and t % 1024 == 0:
        return f"{t // 1024}K"
    return str(t)


def _pick_primary_cdwb_mode(
    report: dict[str, Any],
    requested: Optional[str],
    ref_rho: Optional[float] = None,
) -> str:
    cdwb_modes = list(report.get("config", {}).get("cdwb_modes", CANONICAL_CDWB_MODES))
    if requested and requested in cdwb_modes:
        return requested
    preferred_order = ["cdwb_exact", "cdwb_resident_fp8", "cdwb_stream_cpu"] + [
        m for m in cdwb_modes if m not in CANONICAL_CDWB_MODES
    ]
    cells = report.get("cells", [])
    if ref_rho is not None:
        ref_cells = [c for c in cells if abs(float(c.get("rho", -1.0)) - float(ref_rho)) < 1e-6]
        if ref_cells:
            cells = ref_cells

    # Prefer the CDWB mode that succeeds at the most sequence lengths (and highest max T),
    # breaking ties by `preferred_order` so e.g. `cdwb_stream_cpu` or U-ckpt is chosen if
    # `cdwb_exact` OOMs at 32K.
    best_mode = cdwb_modes[0] if cdwb_modes else "cdwb_exact"
    best_score = (-1, -1, -len(preferred_order))
    for rank, m in enumerate(preferred_order):
        if m not in cdwb_modes:
            continue
        ok_ts = [int(c["seq_len"]) for c in cells if c.get("results", {}).get(m, {}).get("status") == "ok"]
        score = (len(ok_ts), max(ok_ts) if ok_ts else -1, -rank)
        if score > best_score:
            best_score = score
            best_mode = m
    return best_mode


def _pick_ref_rho(rhos: Sequence[float], target: float = 0.20) -> float:
    return min(rhos, key=lambda r: abs(float(r) - target))


def plot_scaling_sweep(
    report: dict[str, Any],
    out_path: Path,
    primary_mode: Optional[str] = None,
    ref_rho: float = 0.20,
) -> Path:
    """Render a 2-panel scaling figure (`scaling_sweep.png`).

    Panel A: Step Speedup vs Sequence Length T & active ratio rho (vs `dense_full_ckpt`),
             showing precomputed-U / fused scoring-pass curves across rho and K=1,2,4
             PPO-epoch amortized selection curves (1-hop & 2-hop) at reference rho.
    Panel B: Peak CUDA Memory (GB) vs Sequence Length T across all modes (with OOM markers),
             gracefully switching to Saved Activation Memory (MB) when run on CPU.
    """
    cfg = report.get("config", {})
    env = report.get("environment", {})
    seq_lens: list[int] = sorted(int(t) for t in cfg.get("seq_lens", []))
    rhos: list[float] = sorted(float(r) for r in cfg.get("rhos", []))
    ppo_epochs_list: list[int] = sorted(int(k) for k in cfg.get("ppo_epochs_list", [1, 2, 4]))
    grid: dict[str, dict[str, Any]] = report.get("grid", {})

    if not seq_lens or not rhos:
        raise ValueError("Report contains no seq_lens or rhos to plot.")

    chosen_rho = _pick_ref_rho(rhos, ref_rho)
    chosen_rho_key = f"{chosen_rho:g}"
    chosen_mode = _pick_primary_cdwb_mode(report, primary_mode, ref_rho=chosen_rho)

    # Determine whether real CUDA peak memory was measured.
    has_cuda_peak = any(
        (res.get("peak_cuda_mb") or 0.0) > 0.0
        for cell in report.get("cells", [])
        for res in cell.get("results", {}).values()
    )

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, (ax_sp, ax_mem) = plt.subplots(1, 2, figsize=(14.0, 5.4))

    # ---- Panel A: Step Speedup vs T & rho + K=1,2,4 amortized curves --------------------
    rho_palette = ["#0072B2", "#009E73", "#E69F00", "#CC79A7", "#56B4E9"]
    for idx, rho in enumerate(rhos):
        r_key = f"{rho:g}"
        xs, ys = [], []
        for t in seq_lens:
            cell = grid.get(str(t), {}).get(r_key)
            am = (cell or {}).get("amortized_vs_dense_full_ckpt", {}).get(chosen_mode, {})
            if am.get("available") and am.get("raw_step_speedup") is not None:
                xs.append(t)
                ys.append(float(am["raw_step_speedup"]))
        if xs:
            ax_sp.plot(
                xs,
                ys,
                marker="o",
                linewidth=2.3,
                markersize=6.5,
                color=rho_palette[idx % len(rho_palette)],
                label=f"{chosen_mode} (ρ={rho:g}, precomputed-U / K=∞)",
            )

    # Overlay K=1,2,4 amortized 1-hop and 2-hop curves at chosen_rho.
    k_styles = {
        1: (":", "s", "#D55E00"),
        2: ("--", "^", "#CC79A7"),
        4: ("-.", "D", "#332288"),
    }
    break_even_notes: list[str] = []
    for strat_key, strat_label, alpha_v in (("1hop", "1-hop", 0.90), ("2hop", "2-hop", 0.72)):
        for k in ppo_epochs_list:
            xs, ys = [], []
            for t in seq_lens:
                cell = grid.get(str(t), {}).get(chosen_rho_key)
                am = (cell or {}).get("amortized_vs_dense_full_ckpt", {}).get(chosen_mode, {})
                st = am.get("strategies", {}).get(strat_key, {}) if am.get("available") else {}
                sp = st.get("speedup_by_k", {}).get(str(k)) if st.get("available") else None
                if sp is not None:
                    xs.append(t)
                    ys.append(float(sp))
            if xs:
                ls, mk, col = k_styles.get(k, ("--", "v", "#666666"))
                # Show all K for 1-hop, and K=1,2 for 2-hop to keep legend crisp and readable.
                if strat_key == "1hop" or k in (1, 2):
                    ax_sp.plot(
                        xs,
                        ys,
                        linestyle=ls,
                        marker=mk,
                        linewidth=1.5 if strat_key == "1hop" else 1.25,
                        markersize=5.0,
                        alpha=alpha_v,
                        color=col if strat_key == "1hop" else "#777777",
                        label=f"Amortized {strat_label} (ρ={chosen_rho:g}, K={k})",
                    )

    # Summarize break-even K* at largest available T for chosen_rho.
    for t in reversed(seq_lens):
        cell = grid.get(str(t), {}).get(chosen_rho_key)
        am = (cell or {}).get("amortized_vs_dense_full_ckpt", {}).get(chosen_mode, {})
        if am.get("available"):
            s1 = am.get("strategies", {}).get("1hop", {})
            s2 = am.get("strategies", {}).get("2hop", {})
            k1 = s1.get("break_even_k")
            k2 = s2.get("break_even_k")
            if k1 is not None or k2 is not None:
                k1_s = f"{k1:.2f}" if k1 is not None else "∞"
                k2_s = f"{k2:.2f}" if k2 is not None else "∞"
                break_even_notes.append(f"Break-even @ T={_format_seq_tick(t)}, ρ={chosen_rho:g}:\n1-hop K*={k1_s}, 2-hop K*={k2_s}")
            break

    ax_sp.axhline(1.0, color="#444444", linestyle="--", linewidth=1.1, label="Break-even (1.0×)")
    if len(seq_lens) >= 2 and min(seq_lens) > 0:
        ax_sp.set_xscale("log", base=2)
    ax_sp.set_xticks(seq_lens)
    ax_sp.set_xticklabels([_format_seq_tick(t) for t in seq_lens])
    ax_sp.set_xlabel("Sequence Length T (tokens)")
    ax_sp.set_ylabel("Step Speedup vs dense_full_ckpt (×)")
    ax_sp.set_title(f"(a) Learner Step Speedup & PPO-Epoch Amortization\n[{cfg.get('model', 'model')}]")
    ax_sp.grid(True, which="both", alpha=0.25)
    ax_sp.legend(loc="best", frameon=True, framealpha=0.9)
    if break_even_notes:
        ax_sp.text(
            0.03,
            0.97,
            "\n".join(break_even_notes),
            transform=ax_sp.transAxes,
            va="top",
            ha="left",
            fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC", "alpha": 0.92},
        )

    # ---- Panel B: Peak CUDA Memory (or Saved Activation Memory on CPU) vs T ------------
    mode_colors = {
        "dense_nockpt": "#D55E00",
        "dense_full_ckpt": "#333333",
        "cdwb_exact": "#0072B2",
        "cdwb_resident_fp8": "#009E73",
        "cdwb_stream_cpu": "#CC79A7",
    }
    mode_markers = {
        "dense_nockpt": "x",
        "dense_full_ckpt": "s",
        "cdwb_exact": "o",
        "cdwb_resident_fp8": "^",
        "cdwb_stream_cpu": "D",
    }
    extra_palette = ["#E69F00", "#56B4E9", "#882255", "#44AA99"]
    all_modes: list[str] = list(cfg.get("modes", CANONICAL_MODES))

    gpu_total_gb = env.get("gpu_total_gb")
    extra_idx = 0
    for mode in all_modes:
        xs_ok, ys_ok = [], []
        xs_oom, ys_oom = [], []
        for t in seq_lens:
            cell = grid.get(str(t), {}).get(chosen_rho_key)
            r = (cell or {}).get("results", {}).get(mode)
            if not r:
                continue
            status = r.get("status")
            if status == "ok":
                if has_cuda_peak:
                    val = float(r["peak_cuda_mb"]) / 1000.0
                else:
                    val = float(r.get("saved_device_mb") or 0.0)
                xs_ok.append(t)
                ys_ok.append(val)
            elif status == "OOM":
                peak = r.get("peak_cuda_mb")
                y_oom = (float(peak) / 1000.0) if (peak is not None and has_cuda_peak) else (float(gpu_total_gb) if gpu_total_gb else 80.0)
                xs_oom.append(t)
                ys_oom.append(y_oom)

        color = mode_colors.get(mode)
        if color is None:
            color = extra_palette[extra_idx % len(extra_palette)]
            extra_idx += 1
        marker = mode_markers.get(mode, "P")
        ls = "--" if mode.startswith("dense_") else "-"

        if xs_ok:
            ax_mem.plot(
                xs_ok,
                ys_ok,
                linestyle=ls,
                marker=marker,
                linewidth=2.1,
                markersize=6.2,
                color=color,
                label=mode,
            )
        if xs_oom:
            ax_mem.scatter(
                xs_oom,
                ys_oom,
                marker="X",
                s=95,
                color="#B2182B",
                zorder=6,
                label=f"{mode} (OOM)" if not xs_ok else None,
            )
            for xo, yo in zip(xs_oom, ys_oom):
                ax_mem.annotate(
                    f"{mode}\nOOM",
                    xy=(xo, yo),
                    xytext=(4, -14),
                    textcoords="offset points",
                    fontsize=7.5,
                    color="#B2182B",
                    fontweight="bold",
                )

    if has_cuda_peak and gpu_total_gb:
        ax_mem.axhline(
            float(gpu_total_gb),
            color="#B2182B",
            linestyle=":",
            linewidth=1.2,
            label=f"GPU Capacity ({float(gpu_total_gb):.1f} GB)",
        )

    if len(seq_lens) >= 2 and min(seq_lens) > 0:
        ax_mem.set_xscale("log", base=2)
    ax_mem.set_xticks(seq_lens)
    ax_mem.set_xticklabels([_format_seq_tick(t) for t in seq_lens])
    ax_mem.set_xlabel("Sequence Length T (tokens)")
    if has_cuda_peak:
        ax_mem.set_ylabel("Peak CUDA Allocated Memory (GB)")
        ax_mem.set_title(f"(b) Peak CUDA Memory vs Sequence Length (ρ={chosen_rho:g})")
    else:
        ax_mem.set_ylabel("Saved Activation Storage (MB) [CPU smoke]")
        ax_mem.set_title(f"(b) Saved Activation Memory vs T (ρ={chosen_rho:g}, CPU smoke)")
    ax_mem.grid(True, which="both", alpha=0.25)
    ax_mem.legend(loc="best", frameon=True, framealpha=0.9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ======================================================================================
# CLI
# ======================================================================================


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="CDWB H100 scaling sweep (T x rho) + PPO-epoch break-even analyzer + plotter.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--plot-only", type=str, default=None, help="Regenerate scaling_sweep.png from an existing JSON.")
    p.add_argument("--tiny-debug", action="store_true", help="Fast CPU smoke sweep on a tiny Qwen3/Llama-3 model.")
    p.add_argument("--tiny-arch", type=str, default="qwen3", choices=["qwen3", "llama3"], help="Synthetic model arch when --model is None.")
    p.add_argument("--model", type=str, default=None, help="HF CausalLM ID (e.g. Qwen/Qwen3-8B, meta-llama/Meta-Llama-3-8B). Default: synthetic.")
    p.add_argument("--train-mode", type=str, default="full_ft", choices=["full_ft", "lora"], help="Benchmark Full-FT or LoRA adapters.")
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=float, default=64.0)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--backend", type=str, default="auto", choices=["auto", "triton", "ref"])
    p.add_argument("--seq-lens", type=str, default="16384,32768,65536", help="Comma-separated sequence lengths T.")
    p.add_argument("--rhos", type=str, default="0.10,0.20,0.30", help="Comma-separated target active ratios rho.")
    p.add_argument("--top-frac", type=float, default=0.05, help="Fixed decision-token fraction |S|/T.")
    p.add_argument("--s-pattern", type=str, default="suffix", choices=["suffix", "multiturn"], help="Placement of supervised tokens S.")
    p.add_argument("--num-turns", type=int, default=6, help="Number of scattered assistant turns when --s-pattern=multiturn.")
    p.add_argument("--ce-chunk-size", type=int, default=1024, help="Selective CE chunk size (0 disables).")
    p.add_argument("--use-liger", action="store_true", help="Use Liger fused linear CE when installed (else chunked CE).")
    p.add_argument("--fwd-chunk-size", type=int, default=8192, help="U-ckpt forward MLP/norm chunk size (0 disables).")
    p.add_argument("--include-compiled-baselines", action="store_true", help="Include torch.compile + fused CE dense baselines.")
    p.add_argument("--window-size", type=int, default=32, help="Local causal window radius W for selection timing.")
    p.add_argument("--ppo-epochs-list", type=str, default="1,2,4", help="PPO epochs K for amortized speedup curves.")
    p.add_argument("--modes", type=str, default=None, help="Comma-separated modes (default: auto-detect including U-ckpt).")
    p.add_argument("--primary-mode", type=str, default=None, help="Primary CDWB mode for Panel A speedup curves.")
    p.add_argument("--ref-rho", type=float, default=0.20, help="Reference rho for amortized curves and Panel B memory.")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--selection-iters", type=int, default=3)
    p.add_argument("--skip-selection", action="store_true", help="Skip select_active_set_fast timing.")
    p.add_argument("--seed", type=int, default=0)
    # Synthetic Qwen3 dimensions (used when --model is None)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--num-kv-heads", type=int, default=2)
    p.add_argument("--intermediate-size", type=int, default=384)
    p.add_argument("--vocab-size", type=int, default=256)
    p.add_argument("--output-dir", type=str, default="outputs/scaling_sweep")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.plot_only:
        src = Path(args.plot_only)
        report = json.loads(src.read_text(encoding="utf-8"))
        out_dir = Path(args.output_dir) if args.output_dir != "outputs/scaling_sweep" else src.parent
        plot_path = plot_scaling_sweep(
            report,
            out_dir / PLOT_FILENAME,
            primary_mode=args.primary_mode,
            ref_rho=args.ref_rho,
        )
        print(f"Saved scaling sweep plot -> {plot_path}", flush=True)
        return 0

    if args.tiny_debug:
        args.model = None
        args.device = "cpu"
        args.dtype = "fp32"
        args.backend = "ref"
        if args.seq_lens in ("4096,8192,16384,32768", "16384,32768,65536"):
            args.seq_lens = "64,128"
        args.window_size = min(args.window_size, 8)
        args.warmup = 1
        args.iters = 2
        args.selection_iters = 2

    report = run_scaling_sweep(args)
    plot_path = plot_scaling_sweep(
        report,
        Path(args.output_dir) / PLOT_FILENAME,
        primary_mode=args.primary_mode,
        ref_rho=args.ref_rho,
    )
    print(f"Saved scaling sweep plot -> {plot_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
