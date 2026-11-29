#!/usr/bin/env python3
"""Offline Gradient-Fidelity and Selection Ablation Toolkit for CDWB.

Implements and evaluates three diagnostics on any `grad_fidelity_results.json`
+ `rollouts.jsonl` (and includes a self-contained `--tiny-debug` CPU smoke mode):

  (a) Fused Scoring-Pass Anchor Harvesting (`harvest_during_scoring_pass`):
      Harvests 1-hop (and optionally 2-hop) anchor mass + token entropies + old log-probs
      inside the single pre-update scoring forward pass (no extra backbone forward):
        - When rollout-time `decision_indices` (S) are passed in (already available from
          sampling), 1-hop anchor mass is harvested on-the-fly inside attention hooks with
          O(1) extra cache memory (zero Q/K storage).
        - When `decision_indices` is omitted (or `num_hops >= 2`), post-RoPE `(Q, K)` are
          intercepted without extra projections during the single scoring pass, harvested
          once S is selected from `lm_head` entropies, and freed immediately.
      Verified for numerical parity against `cdwb.hf_patch.select_active_set_fast`.

  (b) Layer-Adaptive `U_l` vs Shared `U` Diagnostic + Residual-Norm Proxy Baseline:
      Measures per-layer attention-mass concentration, cross-layer Jaccard overlap, and
      compares four budget-matched (`mean(rho_l) == rho`) active-set schemes:
        1. `shared_u` (standard CDWB shared U across all layers)
        2. `tokendrop_resnorm` (local forward residual-update norm baseline)
        3. `nested_causal_cone_ul` (top-down nested causal cones `S ⊆ U_{L-1} ⊆ ... ⊆ U_0`,
           preserving exact `dL/dh_l[U_l^c] == 0` through residual skip connections)
        4. `unconstrained_adaptive_ul` (water-filling attention-mass upper bound)
      Optionally measures exact parameter-gradient cosine & inactive-grad isolation via
      per-layer KV-detach hooks.

  (c) Mean-Gradient Bias vs MC Variance / Critical Batch Size & Selection Pareto Plot:
      Loads `grad_fidelity_results.json` + optional timing JSON (`scaling_sweep.json` or
      `benchmark_kernels.py` JSON), emits a Markdown + JSON summary table, and plots a
      3-panel figure (`cdwb_ablations_pareto.png`) contrasting `1-hop`, `2-hop`, and
      fused scoring-pass selection across K=1,2,4 epochs.

Usage:
    # Self-contained CPU smoke test & parity check
    python scripts/analyze_cdwb_ablations.py --tiny-debug --output-dir outputs/debug_ablations

    # Offline analysis of gradient-fidelity results + H100 timings
    python scripts/analyze_cdwb_ablations.py \
        --fidelity-json outputs/modal/fidelity_a100_.../grad_fidelity_results.json \
        --rollouts-jsonl outputs/modal/fidelity_a100_.../rollouts.jsonl \
        --timing-json outputs/modal/bench_h100_Qwen_Qwen3-8B_16384_rho0.2.json \
        --output-dir outputs/ablations
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cdwb.hf_patch import select_active_set_fast
from cdwb.hooks import (
    _apply_rotary_emb,
    _get_rotary_cos_sin,
    _infer_head_counts,
    _infer_head_dim,
    get_decoder_layers,
)
from cdwb.kernels.harvest_anchors import cdwb_harvest_anchors
from cdwb.metrics import compute_grad_fidelity
from cdwb.rollouts import Rollout, read_rollouts_jsonl
from cdwb.selection import (
    ActiveSetResult,
    _reverse_depth_weights,
    _solve_monotone_prefix_budget,
    build_nested_causal_cone,
    safe_categorical_entropy,
    select_active_set,
)

# Verified Stage 1 H100 Qwen/Qwen3-8B T=16384 BF16 rho=0.20 fallback timings (ms)
DEFAULT_STAGE1_H100_TIMINGS: dict[str, Any] = {
    "source": "Stage 1 H100 Qwen/Qwen3-8B T=16384 BF16 rho=0.20 (fallback default)",
    "dense_full_ckpt_ms": 2617.22,
    "dense_full_ckpt_fwd_ms": 643.68,
    "cdwb_exact_ms": 1292.85,
    "selection_1hop_ms": 723.73,
    "selection_2hop_ms": 1441.12,
    "qk_cache_gb_note": "Deferred Q/K cache: ~6.04 GB (Qwen3-8B @ 16K BF16), ~12.08 GB (@ 32K BF16) unless offloaded to CPU",
}


# ======================================================================================
# Strict JSON helper
# ======================================================================================


def _json_safe(obj: Any) -> Any:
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


def _split_body_head(model: nn.Module) -> tuple[nn.Module, nn.Module]:
    body = getattr(model, "model", None) or getattr(model, "base_model", None)
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else getattr(model, "lm_head", None)
    if body is None or body is model or head is None or not hasattr(head, "weight"):
        raise NotImplementedError(
            f"{type(model).__name__} must expose a separate backbone (`model`/`base_model`) and `lm_head`."
        )
    return body, head


def _select_decision_positions(entropies: torch.Tensor, top_frac: float, start: int) -> torch.Tensor:
    n_total = int(entropies.shape[0])
    start_clamped = max(0, min(int(start), n_total))
    n = n_total - start_clamped
    if n <= 0 or top_frac <= 0.0:
        return torch.empty(0, dtype=torch.long, device=entropies.device)
    k = max(1, min(n, int(math.ceil(float(top_frac) * n))))
    top = torch.topk(entropies[start_clamped:], k=k, largest=True, sorted=False).indices
    return torch.sort(top + start_clamped).values.to(dtype=torch.long)


# ======================================================================================
# Part (a): Zero-Cost Scoring-Pass Anchor Harvesting
# ======================================================================================


@dataclass
class ScoringPassHarvestResult:
    """Outputs produced in ONE `no_grad` GRPO scoring forward pass (zero extra forwards)."""

    old_log_probs: torch.Tensor        # [T - 1] float32 next-token log-probs
    entropies: torch.Tensor            # [T - 1] float32 Shannon entropies
    decision_indices: torch.Tensor     # [|S|] sorted long positions in [0, T - 1)
    active_set: ActiveSetResult        # CDWB ActiveSetResult (S ⊆ U)
    per_layer_hop1_mass: torch.Tensor  # [L, T] float32 unweighted hop-1 attention mass from S
    weighted_hop1_mass: torch.Tensor   # [L, T] float32 reverse-depth-weighted hop-1 mass
    harvest_mode: str                  # "streaming_zero_cache" or "deferred_qk_cache"
    backbone_forward_count: int        # Always 1
    qk_cache_bytes: int                # 0 in streaming_zero_cache mode
    timing_ms: dict[str, float]


@torch.no_grad()
def harvest_during_scoring_pass(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    decision_indices: Optional[torch.Tensor] = None,
    top_frac: float = 0.05,
    response_start: int = 0,
    window_size: int = 32,
    target_ratio: float = 0.20,
    num_hops: int = 1,
    depth_power: float = 1.0,
    head_chunk: int = 256,
    cache_device: Optional[torch.device | str] = None,
    backend: str = "auto",
) -> ScoringPassHarvestResult:
    """Harvest anchor mass + token entropies + old log-probs in ONE backbone forward pass.

    Two zero-extra-backbone-forward modes:
      1. `streaming_zero_cache` (`decision_indices` provided AND `num_hops == 1`):
         Uses rollout-time `decision_indices` `S` (already known from rollout generation!) to
         run `cdwb_harvest_anchors` on-the-fly inside each layer's attention hook during the
         single `old_log_probs` scoring forward pass. Extra Q/K cache memory is strictly 0 bytes.
      2. `deferred_qk_cache` (`decision_indices is None` OR `num_hops >= 2`):
         Intercepts already-projected, post-RoPE `(q_states, k_states)` per layer during the
         single scoring forward pass (zero extra Q/K projections, zero 4D attention masks),
         computes `old_log_probs` and `entropies` via chunked float32 `lm_head`, determines `S`
         if not provided, harvests 1-hop (and 2-hop if requested) from cached `(Q, K)`, and
         immediately frees the cache.
    """
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"harvest_during_scoring_pass expects input_ids [1, T], got {tuple(input_ids.shape)}")

    device = input_ids.device
    seq_len = int(input_ids.shape[1])
    if seq_len < 2:
        raise ValueError(f"input_ids must have length >= 2 for next-token scoring, got {seq_len}")

    body, head = _split_body_head(model)
    layers = get_decoder_layers(model)
    num_layers = len(layers)
    layer_weights = _reverse_depth_weights(num_layers, depth_power, device)

    s_provided: Optional[torch.Tensor] = None
    if decision_indices is not None:
        raw_s = decision_indices.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        if raw_s.numel() > 0:
            s_min = int(raw_s.min().item())
            s_max = int(raw_s.max().item())
            if s_min < 0 or s_max >= seq_len - 1:
                raise ValueError(
                    f"harvest_during_scoring_pass expects decision_indices in [0, {seq_len - 2}] "
                    f"(next-token scoring positions matching old_log_probs of length T-1={seq_len - 1}); "
                    f"got min={s_min}, max={s_max} for seq_len={seq_len}."
                )
        s_provided = torch.unique(raw_s, sorted=True).to(device=device, dtype=torch.long)

    streaming = (s_provided is not None) and (int(num_hops) == 1)
    harvest_mode = "streaming_zero_cache" if streaming else "deferred_qk_cache"

    # In deferred 1-hop mode, if response_start > 0 we only ever query positions >= max(response_start - 1, 0).
    q_offset = 0
    if (not streaming) and int(num_hops) == 1 and int(response_start) > 0:
        q_offset = max(0, min(seq_len - 1, int(response_start) - 1))

    target_cache_dev = torch.device(cache_device) if cache_device is not None else device

    per_layer_unweighted = torch.zeros((num_layers, seq_len), dtype=torch.float32, device=device)
    per_layer_weighted = torch.zeros((num_layers, seq_len), dtype=torch.float32, device=device)
    cached_qk: list[Optional[tuple[torch.Tensor, torch.Tensor, float]]] = [None] * num_layers
    qk_cache_bytes = 0
    backbone_forward_count = 0

    handles: list[torch.utils.hooks.RemovableHandle] = []
    layer_scratch: list[dict[str, Any]] = [{} for _ in range(num_layers)]

    def _count_backbone(_mod: nn.Module, _args: tuple[Any, ...]) -> None:
        nonlocal backbone_forward_count
        backbone_forward_count += 1

    def _register_layer_hooks(layer_idx: int, attn_mod: nn.Module) -> None:
        if getattr(attn_mod, "sliding_window", None) is not None:
            raise NotImplementedError(
                f"Layer {layer_idx} uses sliding_window={attn_mod.sliding_window}; not supported."
            )
        head_dim = _infer_head_dim(model, attn_mod)
        num_q_heads, num_kv_heads = _infer_head_counts(model, attn_mod, head_dim)
        scale = float(getattr(attn_mod, "scaling", 1.0 / math.sqrt(head_dim)))
        scratch = layer_scratch[layer_idx]

        def _attn_pre(_m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden_states = args[0] if len(args) > 0 else kwargs["hidden_states"]
            scratch.clear()
            scratch["cos_sin"] = _get_rotary_cos_sin(model, attn_mod, hidden_states, kwargs)

        q_norm = getattr(attn_mod, "q_norm", None)
        k_norm = getattr(attn_mod, "k_norm", None)
        q_target = q_norm if isinstance(q_norm, nn.Module) else attn_mod.q_proj
        k_target = k_norm if isinstance(k_norm, nn.Module) else attn_mod.k_proj

        def _q_hook(_m: nn.Module, _inp: tuple[Any, ...], out: torch.Tensor) -> None:
            if out.ndim == 4:
                q_4d = out.detach().transpose(1, 2)
            else:
                q_4d = out.detach().view(1, seq_len, num_q_heads, head_dim).transpose(1, 2)
            scratch["q"] = q_4d

        def _k_hook(_m: nn.Module, _inp: tuple[Any, ...], out: torch.Tensor) -> None:
            if out.ndim == 4:
                k_4d = out.detach().transpose(1, 2)
            else:
                k_4d = out.detach().view(1, seq_len, num_kv_heads, head_dim).transpose(1, 2)
            scratch["k"] = k_4d

        def _attn_post(_m: nn.Module, _inp: tuple[Any, ...], _out: Any) -> None:
            nonlocal qk_cache_bytes
            q_states: torch.Tensor = scratch.pop("q")
            k_states: torch.Tensor = scratch.pop("k")
            cos_sin = scratch.pop("cos_sin", None)

            if cos_sin is not None:
                cos, sin = cos_sin
                if cos.ndim == 2:
                    cos = cos.unsqueeze(0)
                    sin = sin.unsqueeze(0)
                k_states = _apply_rotary_emb(k_states, cos, sin)
                if streaming:
                    assert s_provided is not None
                    if s_provided.numel() > 0:
                        q_sub = _apply_rotary_emb(
                            q_states.index_select(2, s_provided),
                            cos.index_select(1, s_provided),
                            sin.index_select(1, s_provided),
                        )
                    else:
                        q_sub = q_states[:, :, :0, :]
                elif q_offset > 0:
                    q_slice = q_states[:, :, q_offset:, :]
                    q_states = _apply_rotary_emb(q_slice, cos[:, q_offset:, :], sin[:, q_offset:, :])
                else:
                    q_states = _apply_rotary_emb(q_states, cos, sin)
            else:
                if streaming:
                    assert s_provided is not None
                    q_sub = q_states.index_select(2, s_provided) if s_provided.numel() > 0 else q_states[:, :, :0, :]
                elif q_offset > 0:
                    q_states = q_states[:, :, q_offset:, :]

            if streaming:
                assert s_provided is not None
                if s_provided.numel() > 0:
                    mass_unw = cdwb_harvest_anchors(
                        q_sub=q_sub,
                        k_all=k_states,
                        query_pos=s_provided,
                        lse=None,
                        sm_scale=scale,
                        layer_weight=1.0,
                        query_weights=None,
                        backend=backend,
                    ).squeeze(0)
                    per_layer_unweighted[layer_idx] = mass_unw
                    per_layer_weighted[layer_idx] = mass_unw * float(layer_weights[layer_idx].item())
                del q_sub, q_states, k_states
            else:
                q_store = q_states.to(device=target_cache_dev).contiguous()
                k_store = k_states.to(device=target_cache_dev).contiguous()
                qk_cache_bytes += int(q_store.numel() * q_store.element_size() + k_store.numel() * k_store.element_size())
                cached_qk[layer_idx] = (q_store, k_store, scale)
                del q_states, k_states

        handles.append(attn_mod.register_forward_pre_hook(_attn_pre, with_kwargs=True))
        handles.append(q_target.register_forward_hook(_q_hook))
        handles.append(k_target.register_forward_hook(_k_hook))
        handles.append(attn_mod.register_forward_hook(_attn_post))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    try:
        handles.append(body.register_forward_pre_hook(_count_backbone))
        for idx, layer in enumerate(layers):
            _register_layer_hooks(idx, layer.self_attn)
        hidden = body(input_ids=input_ids, use_cache=False).last_hidden_state[0]  # [T, d]
    finally:
        for h in handles:
            h.remove()
        layer_scratch.clear()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t1 = time.perf_counter()

    # Chunked float32 lm_head scoring (never materializes [T, V] logits).
    n_pos = seq_len - 1
    old_lp = torch.empty(n_pos, dtype=torch.float32, device=device)
    entropies = torch.empty(n_pos, dtype=torch.float32, device=device)
    targets = input_ids[0, 1:]
    chunk = max(1, int(head_chunk))
    with torch.autocast(device_type=device.type, enabled=False):
        head_w = head.weight.float()
        head_b = head.bias.float() if getattr(head, "bias", None) is not None else None
        for a in range(0, n_pos, chunk):
            b = min(a + chunk, n_pos)
            logits_c = F.linear(hidden[a:b].float(), head_w, head_b)
            log_probs_c = F.log_softmax(logits_c, dim=-1)
            old_lp[a:b] = log_probs_c.gather(-1, targets[a:b, None]).squeeze(-1)
            entropies[a:b] = safe_categorical_entropy(logits_c)
    del hidden

    if s_provided is not None:
        s_idx = s_provided
    else:
        s_idx = _select_decision_positions(entropies, top_frac=top_frac, start=max(int(response_start) - 1, 0))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t2 = time.perf_counter()

    # Construct active set U using harvested mass (no additional backbone forwards).
    if streaming:
        total_w = per_layer_weighted.sum(dim=0)

        def _streaming_mass_fn(
            _q_idx: torch.Tensor,
            _qw: Optional[torch.Tensor],
            _pl_qw: Optional[torch.Tensor],
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return total_w, per_layer_weighted

        active = select_active_set(
            seq_len=seq_len,
            decision_indices=s_idx,
            attn_weights=None,
            window_size=window_size,
            target_ratio=target_ratio,
            num_hops=1,
            depth_power=depth_power,
            mode="cdwb",
            prompt_end=response_start,
            mass_query_fn=_streaming_mass_fn,
        )
    else:
        hop1_recorded = False

        def _cached_mass_fn(
            q_idx: torch.Tensor,
            qw: Optional[torch.Tensor],
            pl_qw: Optional[torch.Tensor],
        ) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal hop1_recorded
            q_dev = q_idx.to(device=device, dtype=torch.long)
            pl_scores = torch.zeros((num_layers, seq_len), dtype=torch.float32, device=device)
            if q_dev.numel() == 0:
                return torch.zeros(seq_len, dtype=torch.float32, device=device), pl_scores

            qw_norm: Optional[torch.Tensor] = None
            if pl_qw is None and qw is not None:
                qw_f = qw.to(device=device, dtype=torch.float32)
                s_val = float(qw_f.sum().item())
                qw_norm = (qw_f / s_val) if s_val > 0.0 else torch.full_like(qw_f, 1.0 / max(1, qw_f.numel()))
            pl_qw_dev = pl_qw.to(device=device, dtype=torch.float32) if pl_qw is not None else None

            for ell in range(num_layers):
                entry = cached_qk[ell]
                assert entry is not None
                q_all_l, k_all_l, scale_l = entry
                q_rel = q_dev - q_offset
                if int(q_rel.min().item()) < 0:
                    raise RuntimeError(
                        f"Query index below q_offset={q_offset} in cached_qk; use num_hops>=2 or response_start=0."
                    )
                q_sub_l = q_all_l.index_select(2, q_rel.to(device=q_all_l.device)).to(device=device)
                k_dev_l = k_all_l.to(device=device)

                if pl_qw_dev is not None:
                    lw = 1.0
                    qw_layer = pl_qw_dev[ell]
                else:
                    lw = float(layer_weights[ell].item())
                    qw_layer = qw_norm

                if (not hop1_recorded) and (pl_qw_dev is None) and (qw_norm is None):
                    mass_unw = cdwb_harvest_anchors(
                        q_sub=q_sub_l,
                        k_all=k_dev_l,
                        query_pos=q_dev,
                        lse=None,
                        sm_scale=scale_l,
                        layer_weight=1.0,
                        query_weights=None,
                        backend=backend,
                    ).squeeze(0)
                    per_layer_unweighted[ell] = mass_unw
                    pl_scores[ell] = mass_unw * lw
                    per_layer_weighted[ell] = pl_scores[ell]
                else:
                    pl_scores[ell] = cdwb_harvest_anchors(
                        q_sub=q_sub_l,
                        k_all=k_dev_l,
                        query_pos=q_dev,
                        lse=None,
                        sm_scale=scale_l,
                        layer_weight=lw,
                        query_weights=qw_layer,
                        backend=backend,
                    ).squeeze(0)
            if not hop1_recorded and pl_qw_dev is None and qw_norm is None:
                hop1_recorded = True
            return pl_scores.sum(dim=0), pl_scores

        try:
            active = select_active_set(
                seq_len=seq_len,
                decision_indices=s_idx,
                attn_weights=None,
                window_size=window_size,
                target_ratio=target_ratio,
                num_hops=num_hops,
                depth_power=depth_power,
                mode="cdwb",
                prompt_end=response_start,
                mass_query_fn=_cached_mass_fn,
            )
        finally:
            cached_qk.clear()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t3 = time.perf_counter()

    if backbone_forward_count != 1:
        raise RuntimeError(f"Expected exactly 1 backbone forward, observed {backbone_forward_count}")

    return ScoringPassHarvestResult(
        old_log_probs=old_lp,
        entropies=entropies,
        decision_indices=s_idx,
        active_set=active,
        per_layer_hop1_mass=per_layer_unweighted,
        weighted_hop1_mass=per_layer_weighted,
        harvest_mode=harvest_mode,
        backbone_forward_count=backbone_forward_count,
        qk_cache_bytes=qk_cache_bytes,
        timing_ms={
            "backbone_fwd_ms": round((t1 - t0) * 1e3, 3),
            "lm_head_score_ms": round((t2 - t1) * 1e3, 3),
            "anchor_harvest_ms": round((t3 - t2) * 1e3, 3),
            "total_ms": round((t3 - t0) * 1e3, 3),
        },
    )


@torch.no_grad()
def verify_scoring_pass_parity(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    top_frac: float = 0.10,
    response_start: int = 0,
    window_size: int = 8,
    target_ratio: float = 0.25,
    depth_power: float = 1.0,
    backend: str = "ref",
) -> dict[str, Any]:
    """Verify exact numerical parity of `harvest_during_scoring_pass` vs `select_active_set_fast`."""
    device = input_ids.device

    # Reference logits / entropies / old_lp from a clean forward.
    body, head = _split_body_head(model)
    h_ref = body(input_ids=input_ids, use_cache=False).last_hidden_state[0]
    with torch.autocast(device_type=device.type, enabled=False):
        logits_ref = F.linear(
            h_ref[:-1].float(),
            head.weight.float(),
            head.bias.float() if getattr(head, "bias", None) is not None else None,
        )
        lp_ref = F.log_softmax(logits_ref, dim=-1).gather(-1, input_ids[0, 1:, None]).squeeze(-1)
        ent_ref = safe_categorical_entropy(logits_ref)
    s_ref = _select_decision_positions(ent_ref, top_frac=top_frac, start=max(int(response_start) - 1, 0))

    # 1. Streaming zero-cache 1-hop (S passed from rollout-time entropies).
    res_stream = harvest_during_scoring_pass(
        model,
        input_ids,
        decision_indices=s_ref,
        top_frac=top_frac,
        response_start=response_start,
        window_size=window_size,
        target_ratio=target_ratio,
        num_hops=1,
        depth_power=depth_power,
        backend=backend,
    )
    ref_1hop = select_active_set_fast(
        model,
        input_ids,
        s_ref,
        window_size=window_size,
        target_ratio=target_ratio,
        num_hops=1,
        depth_power=depth_power,
        prompt_end=response_start,
        backend=backend,
    )

    # 2. Deferred Q/K-cache 1-hop (S discovered inside scoring pass).
    res_def1 = harvest_during_scoring_pass(
        model,
        input_ids,
        decision_indices=None,
        top_frac=top_frac,
        response_start=response_start,
        window_size=window_size,
        target_ratio=target_ratio,
        num_hops=1,
        depth_power=depth_power,
        backend=backend,
    )

    # 3. Deferred Q/K-cache 2-hop (no extra backbone forwards).
    res_def2 = harvest_during_scoring_pass(
        model,
        input_ids,
        decision_indices=None,
        top_frac=top_frac,
        response_start=response_start,
        window_size=window_size,
        target_ratio=target_ratio,
        num_hops=2,
        depth_power=depth_power,
        backend=backend,
    )
    ref_2hop = select_active_set_fast(
        model,
        input_ids,
        s_ref,
        window_size=window_size,
        target_ratio=target_ratio,
        num_hops=2,
        depth_power=depth_power,
        prompt_end=response_start,
        backend=backend,
    )

    def _jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
        sa = set(a.detach().cpu().tolist())
        sb = set(b.detach().cpu().tolist())
        if not sa and not sb:
            return 1.0
        return len(sa & sb) / float(len(sa | sb))

    return {
        "seq_len": int(input_ids.shape[1]),
        "num_decision": int(s_ref.numel()),
        "streaming_1hop": {
            "harvest_mode": res_stream.harvest_mode,
            "backbone_forward_count": res_stream.backbone_forward_count,
            "qk_cache_bytes": res_stream.qk_cache_bytes,
            "max_old_lp_diff": float((res_stream.old_log_probs - lp_ref).abs().max().item()),
            "max_entropy_diff": float((res_stream.entropies - ent_ref).abs().max().item()),
            "active_exact_match": bool(torch.equal(res_stream.active_set.active_indices, ref_1hop.active_indices)),
            "active_jaccard": _jaccard(res_stream.active_set.active_indices, ref_1hop.active_indices),
            "timing_ms": res_stream.timing_ms,
        },
        "deferred_1hop": {
            "harvest_mode": res_def1.harvest_mode,
            "backbone_forward_count": res_def1.backbone_forward_count,
            "qk_cache_bytes": res_def1.qk_cache_bytes,
            "max_old_lp_diff": float((res_def1.old_log_probs - lp_ref).abs().max().item()),
            "max_entropy_diff": float((res_def1.entropies - ent_ref).abs().max().item()),
            "decision_exact_match": bool(torch.equal(res_def1.decision_indices, s_ref)),
            "active_exact_match": bool(torch.equal(res_def1.active_set.active_indices, ref_1hop.active_indices)),
            "active_jaccard": _jaccard(res_def1.active_set.active_indices, ref_1hop.active_indices),
            "max_mass_diff_vs_streaming": float(
                (res_def1.per_layer_hop1_mass - res_stream.per_layer_hop1_mass).abs().max().item()
            ),
            "timing_ms": res_def1.timing_ms,
        },
        "deferred_2hop": {
            "harvest_mode": res_def2.harvest_mode,
            "backbone_forward_count": res_def2.backbone_forward_count,
            "qk_cache_bytes": res_def2.qk_cache_bytes,
            "max_old_lp_diff": float((res_def2.old_log_probs - lp_ref).abs().max().item()),
            "max_entropy_diff": float((res_def2.entropies - ent_ref).abs().max().item()),
            "active_exact_match": bool(torch.equal(res_def2.active_set.active_indices, ref_2hop.active_indices)),
            "active_jaccard": _jaccard(res_def2.active_set.active_indices, ref_2hop.active_indices),
            "timing_ms": res_def2.timing_ms,
        },
    }


# `_solve_monotone_prefix_budget` and `build_nested_causal_cone` are imported from `cdwb.selection`.


# ======================================================================================
# TokenDrop (ICML 2026) Residual-Norm Baseline Helper
# ======================================================================================


@dataclass
class TokenDropResult:
    """Output of the TokenDrop (ICML 2026) forward residual-update norm selector."""

    global_active_set: ActiveSetResult    # Shared U matched to |U| = round(rho * T), S ⊆ U
    bottom_up_layer_masks: torch.Tensor   # [L, T] bool, bottom-up cumulative U_0 ⊆ ... ⊆ U_{L-1}
    resnorm_scores: torch.Tensor          # [L, T] float32 per-layer ||h_{l+1} - h_l||_2
    mean_layer_ratio: float


@torch.no_grad()
def select_tokendrop_resnorm(
    model: nn.Module,
    input_ids: torch.Tensor,
    decision_indices: torch.Tensor,
    *,
    target_ratio: float = 0.20,
    causal_only: bool = True,
) -> TokenDropResult:
    """TokenDrop (ICML 2026) baseline selecting active tokens by forward residual-update norm
    `Delta_l[t] = ||h_{l+1}[t] - h_l[t]||_2`.

    Produces both:
      - `global_active_set`: shared `U` of size `round(target_ratio * T)` containing `S`,
        selecting remaining tokens with highest layer-normalized mean residual update norm.
      - `bottom_up_layer_masks`: TokenDrop's bottom-up cumulative per-layer schedule
        (`U_0 ⊆ U_1 ⊆ ... ⊆ U_{L-1}`, with `S ⊆ U_l` so loss tokens always stay active and
        mean active ratio matched to `target_ratio`).
    """
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"select_tokendrop_resnorm expects input_ids [1, T], got {tuple(input_ids.shape)}")

    device = input_ids.device
    seq_len = int(input_ids.shape[1])
    layers = get_decoder_layers(model)
    num_layers = len(layers)

    s_clean = torch.unique(
        decision_indices.to(device=device, dtype=torch.long)[
            (decision_indices >= 0) & (decision_indices < seq_len)
        ],
        sorted=True,
    )
    target_budget = max(int(s_clean.numel()), min(seq_len, int(round(float(target_ratio) * seq_len))))

    resnorms = torch.zeros((num_layers, seq_len), dtype=torch.float32, device=device)
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(layer_idx: int):
        def _fwd_hook(_mod: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            h_in = inputs[0]
            h_out = output[0] if isinstance(output, tuple) else output
            delta = (h_out.detach().float() - h_in.detach().float()).norm(dim=-1).squeeze(0)
            resnorms[layer_idx] = delta

        return _fwd_hook

    try:
        for idx, layer in enumerate(layers):
            handles.append(layer.register_forward_hook(_make_hook(idx)))
        backbone = getattr(model, "model", None)
        if isinstance(backbone, nn.Module):
            backbone(input_ids=input_ids, use_cache=False)
        else:
            model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    # Layer-normalized residual update score so late layers with larger norms don't dominate.
    layer_means = resnorms.mean(dim=1, keepdim=True).clamp(min=1e-8)
    normed = resnorms / layer_means
    agg_score = normed.mean(dim=0)  # [T]

    eligible = torch.ones(seq_len, dtype=torch.bool, device=device)
    eligible[s_clean] = False
    if causal_only and s_clean.numel() > 0:
        max_s = int(s_clean.max().item())
        if max_s + 1 < seq_len:
            eligible[max_s + 1 :] = False

    rem_budget = max(0, target_budget - int(s_clean.numel()))
    num_elig = int(eligible.sum().item())
    if rem_budget > 0 and num_elig > 0:
        k_pick = min(rem_budget, num_elig)
        masked = torch.where(eligible, agg_score, torch.full_like(agg_score, -1.0))
        picked = torch.topk(masked, k=k_pick, largest=True, sorted=False).indices
        active_idx = torch.sort(torch.cat([s_clean, picked])).values
    else:
        picked = torch.empty(0, dtype=torch.long, device=device)
        active_idx = s_clean.clone()

    global_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
    global_mask[active_idx] = True
    global_res = ActiveSetResult(
        decision_indices=s_clean,
        window_indices=torch.empty(0, dtype=torch.long, device=device),
        anchor_indices=torch.sort(picked).values,
        active_indices=active_idx,
        active_mask=global_mask,
        active_ratio=float(active_idx.numel()) / float(seq_len),
    )

    # Bottom-up cumulative per-layer masks (U_0 ⊆ U_1 ⊆ ... ⊆ U_{L-1}) matched to total budget L * target_budget.
    bu_masks = torch.zeros((num_layers, seq_len), dtype=torch.bool, device=device)
    bu_masks[:, s_clean] = True
    total_extra_slots = num_layers * rem_budget
    if total_extra_slots > 0 and num_elig > 0:
        cand_idx = eligible.nonzero(as_tuple=False).squeeze(-1)
        # Reversing layer axis turns suffix [start..L-1] into prefix [0..len-1].
        cand_rev = torch.flip(normed[:, cand_idx], dims=[0])
        suffix_len = _solve_monotone_prefix_budget(cand_rev, total_extra_slots)  # [C]
        layer_idx = torch.arange(num_layers, device=device).unsqueeze(1)  # [L, 1]
        active_cand = layer_idx >= (num_layers - suffix_len.unsqueeze(0))  # [L, C]
        bu_masks[:, cand_idx] = active_cand

    mean_ratio = float(bu_masks.float().mean().item()) if seq_len > 0 else 0.0
    return TokenDropResult(
        global_active_set=global_res,
        bottom_up_layer_masks=bu_masks,
        resnorm_scores=resnorms,
        mean_layer_ratio=mean_ratio,
    )


# ======================================================================================
# Part (b): Layer-Adaptive U_l vs Shared U Diagnostic (+ Nested Causal Cone)
# ======================================================================================


# `build_nested_causal_cone` is defined in `cdwb.selection` and re-exported here for compatibility.


def build_unconstrained_adaptive_masks(
    per_layer_prob: torch.Tensor,
    decision_indices: torch.Tensor,
    target_ratio: float,
    layer_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact water-filling oracle `U_l` (`[L, T]` bool) maximizing captured mass subject to
    `mean_l(|U_l| / T) == target_ratio` and `S ⊆ U_l` (NO residual nesting constraint).
    """
    num_layers, seq_len = per_layer_prob.shape
    device = per_layer_prob.device
    s_clean = torch.unique(
        decision_indices.to(device=device, dtype=torch.long)[
            (decision_indices >= 0) & (decision_indices < seq_len)
        ],
        sorted=True,
    )
    target_budget = max(int(s_clean.numel()), min(seq_len, int(round(float(target_ratio) * seq_len))))

    masks = torch.zeros((num_layers, seq_len), dtype=torch.bool, device=device)
    masks[:, s_clean] = True

    rem_slots = num_layers * max(0, target_budget - int(s_clean.numel()))
    if rem_slots <= 0 or s_clean.numel() == 0:
        return masks

    max_s = int(s_clean.max().item())
    eligible = torch.ones((num_layers, seq_len), dtype=torch.bool, device=device)
    eligible[:, s_clean] = False
    if max_s + 1 < seq_len:
        eligible[:, max_s + 1 :] = False

    lw = (
        layer_weights.to(device=device, dtype=torch.float32).view(num_layers, 1)
        if layer_weights is not None
        else torch.full((num_layers, 1), 1.0 / max(1, num_layers), dtype=torch.float32, device=device)
    )
    scores = torch.where(
        eligible,
        per_layer_prob.to(device=device, dtype=torch.float32) * lw,
        torch.full((num_layers, seq_len), -1.0, dtype=torch.float32, device=device),
    )
    k_pick = min(rem_slots, int(eligible.sum().item()))
    flat_idx = torch.topk(scores.reshape(-1), k=k_pick, largest=True, sorted=False).indices
    l_idx = flat_idx // seq_len
    t_idx = flat_idx % seq_len
    masks[l_idx, t_idx] = True
    return masks


class PerLayerKVDetachContext:
    """Lightweight per-layer KV-detach context (`active_masks: [L, T]`) for verifying exact
    parameter gradients and inactive hidden-grad isolation of layer-adaptive `U_l` schedules.
    """

    def __init__(self, model: nn.Module, active_masks: torch.Tensor, record_hidden_grads: bool = True) -> None:
        self.model = model
        self.active_masks = active_masks.detach().to(dtype=torch.bool)
        self.record_hidden_grads = record_hidden_grads
        self.hidden_grads: dict[int, torch.Tensor] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def _detach_kv(self, tensor: torch.Tensor, mask_1d: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() or not tensor.requires_grad:
            return tensor
        m = mask_1d.to(device=tensor.device)
        if tensor.ndim == 3:
            m_bc = m.view(1, -1, 1)
        elif tensor.ndim == 4:
            m_bc = m.view(1, -1, 1, 1)
        else:
            raise ValueError(f"Unsupported tensor rank {tensor.ndim} in PerLayerKVDetachContext")
        return torch.where(m_bc, tensor, tensor.detach())

    def __enter__(self) -> "PerLayerKVDetachContext":
        layers = get_decoder_layers(self.model)
        if self.active_masks.shape[0] != len(layers):
            raise ValueError(f"active_masks has {self.active_masks.shape[0]} layers, model has {len(layers)}")
        self.hidden_grads = {}
        for idx, layer in enumerate(layers):
            mask_l = self.active_masks[idx]
            attn = layer.self_attn
            for attr in ("k_proj", "v_proj", "k_norm"):
                mod = getattr(attn, attr, None)
                if isinstance(mod, nn.Module):
                    def _make_kv(ml: torch.Tensor):
                        def _h(_m: nn.Module, _in: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
                            return self._detach_kv(out, ml)
                        return _h
                    self._handles.append(mod.register_forward_hook(_make_kv(mask_l)))
            if self.record_hidden_grads:
                def _make_gh(l_i: int):
                    def _gh(_m: nn.Module, _in: tuple[Any, ...], out: Any) -> Any:
                        h = out[0] if isinstance(out, tuple) else out
                        if isinstance(h, torch.Tensor) and h.requires_grad:
                            def _save(g: torch.Tensor) -> None:
                                self.hidden_grads[l_i] = g.detach().float().norm(dim=-1)
                            h.register_hook(_save)
                        return out
                    return _gh
                self._handles.append(layer.register_forward_hook(_make_gh(idx)))
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def _verify_per_layer_isolation(hidden_grads: Mapping[int, torch.Tensor], masks: torch.Tensor) -> float:
    max_inact = 0.0
    for l_idx, g_norm in hidden_grads.items():
        g_1d = g_norm.squeeze(0) if g_norm.ndim == 2 else g_norm
        inact = ~masks[l_idx].to(device=g_1d.device)
        if bool(inact.any().item()):
            val = float(g_1d[inact].abs().max().item())
            max_inact = max(max_inact, val)
    return max_inact


def _selective_nll_grads(
    model: nn.Module,
    input_ids: torch.Tensor,
    decision_indices: torch.Tensor,
    layer_masks: Optional[torch.Tensor] = None,
    *,
    offload_grads_to_cpu: bool = False,
    enable_grad_checkpointing: bool = False,
) -> tuple[dict[str, torch.Tensor], Optional[float]]:
    """Run one selective-CE backward pass (exact or per-layer KV-detached) and return gradients.

    When `enable_grad_checkpointing=True` and `offload_grads_to_cpu=True` (enabled automatically
    on CUDA for large models), gradient checkpointing is armed during the backward pass and
    gradient snapshots are moved to CPU so 6+ scheme evaluations fit cleanly on 4B@4K-8K.
    """
    model.zero_grad(set_to_none=True)
    body, head = _split_body_head(model)
    targets = input_ids[0, decision_indices + 1]

    was_training = model.training
    ckpt_enabled = False
    if enable_grad_checkpointing:
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            ckpt_enabled = True
        elif hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            ckpt_enabled = True
        if ckpt_enabled:
            model.train(True)

    max_inact: Optional[float] = None
    try:
        if layer_masks is None:
            h = body(input_ids=input_ids, use_cache=False).last_hidden_state[0]
            logits = head(h.index_select(0, decision_indices)).float()
            loss = F.cross_entropy(logits, targets)
            loss.backward()
        else:
            with PerLayerKVDetachContext(model, layer_masks, record_hidden_grads=True) as ctx:
                h = body(input_ids=input_ids, use_cache=False).last_hidden_state[0]
                logits = head(h.index_select(0, decision_indices)).float()
                loss = F.cross_entropy(logits, targets)
                loss.backward()
            max_inact = _verify_per_layer_isolation(ctx.hidden_grads, layer_masks)

        grads = {
            n: (p.grad.detach().to(device="cpu").clone() if offload_grads_to_cpu else p.grad.detach().clone())
            for n, p in model.named_parameters()
            if p.grad is not None
        }
    finally:
        model.zero_grad(set_to_none=True)
        if ckpt_enabled:
            if hasattr(model, "activation_checkpointing_disable"):
                model.activation_checkpointing_disable()
            elif hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()
        model.train(was_training)
        if input_ids.device.type == "cuda":
            torch.cuda.empty_cache()

    return grads, max_inact


def analyze_layer_adaptive_active_sets(
    per_layer_mass: torch.Tensor,
    decision_indices: torch.Tensor,
    shared_active_mask: torch.Tensor,
    *,
    target_ratio: float = 0.20,
    depth_power: float = 1.0,
    tokendrop_result: Optional[TokenDropResult] = None,
    model: Optional[nn.Module] = None,
    input_ids: Optional[torch.Tensor] = None,
    eval_grad_cosine: bool = False,
) -> dict[str, Any]:
    """Quantify per-layer attention-mass concentration, cross-layer Jaccard overlap, and
    budget-matched (`mean(rho_l) == rho`) Shared-U vs Layer-Adaptive `U_l` vs TokenDrop.
    """
    num_layers, seq_len = per_layer_mass.shape
    device = per_layer_mass.device
    s_clean = torch.unique(decision_indices.to(device=device, dtype=torch.long), sorted=True)
    max_s = int(s_clean.max().item()) if s_clean.numel() > 0 else seq_len - 1
    causal_len = max(1, max_s + 1)

    # Normalize each layer's incoming mass to a proper probability distribution p_l over keys.
    mass_f = per_layer_mass.detach().float().clamp(min=0.0)
    row_sums = mass_f.sum(dim=1, keepdim=True).clamp(min=1e-12)
    prob = mass_f / row_sums  # [L, T]
    layer_w = _reverse_depth_weights(num_layers, depth_power, device)

    # 1. Per-layer concentration stats & uniform-budget per-layer top-rho sets.
    target_budget = max(int(s_clean.numel()), min(seq_len, int(round(float(target_ratio) * seq_len))))
    rem_budget = max(0, target_budget - int(s_clean.numel()))
    eligible = torch.ones(seq_len, dtype=torch.bool, device=device)
    eligible[s_clean] = False
    if max_s + 1 < seq_len:
        eligible[max_s + 1 :] = False
    num_elig = int(eligible.sum().item())

    layer_stats: list[dict[str, Any]] = []
    per_layer_unif_masks = torch.zeros((num_layers, seq_len), dtype=torch.bool, device=device)
    per_layer_unif_anchors: list[set[int]] = []

    log_causal = math.log(max(2, causal_len))
    for ell in range(num_layers):
        p = prob[ell]
        pos = p > 0
        ent = float((-(p[pos] * p[pos].log())).sum().item()) if bool(pos.any().item()) else 0.0
        eff_support = math.exp(ent)
        norm_ent = ent / log_causal

        m_l = torch.zeros(seq_len, dtype=torch.bool, device=device)
        m_l[s_clean] = True
        if rem_budget > 0 and num_elig > 0:
            k_pick = min(rem_budget, num_elig)
            masked = torch.where(eligible, p, torch.full_like(p, -1.0))
            picked = torch.topk(masked, k=k_pick, largest=True, sorted=False).indices
            m_l[picked] = True
            per_layer_unif_anchors.append(set(picked.detach().cpu().tolist()))
        else:
            per_layer_unif_anchors.append(set())
        per_layer_unif_masks[ell] = m_l

        layer_stats.append(
            {
                "layer": ell,
                "entropy_nats": round(ent, 4),
                "normalized_entropy": round(norm_ent, 4),
                "effective_support_tokens": round(eff_support, 2),
                "mass_on_S": round(float(p[s_clean].sum().item()), 4),
                "mass_captured_shared_u": round(float(p[shared_active_mask.to(device)].sum().item()), 4),
                "mass_captured_own_top_rho": round(float(p[m_l].sum().item()), 4),
            }
        )

    # 2. Cross-layer Jaccard overlap matrix (both full U_l and anchor-only A_l excluding S).
    jaccard_full = np.eye(num_layers, dtype=np.float64)
    jaccard_anchor = np.eye(num_layers, dtype=np.float64)
    for i in range(num_layers):
        mi = per_layer_unif_masks[i]
        ai = per_layer_unif_anchors[i]
        for j in range(i + 1, num_layers):
            mj = per_layer_unif_masks[j]
            inter = float((mi & mj).sum().item())
            union = float((mi | mj).sum().item())
            jf = inter / union if union > 0 else 1.0
            jaccard_full[i, j] = jaccard_full[j, i] = jf

            aj = per_layer_unif_anchors[j]
            u_a = len(ai | aj)
            ja = (len(ai & aj) / float(u_a)) if u_a > 0 else 1.0
            jaccard_anchor[i, j] = jaccard_anchor[j, i] = ja

    off_diag_mask = ~np.eye(num_layers, dtype=bool)
    mean_off_full = float(jaccard_full[off_diag_mask].mean()) if num_layers > 1 else 1.0
    mean_off_anchor = float(jaccard_anchor[off_diag_mask].mean()) if num_layers > 1 else 1.0
    adj_full = float(np.mean([jaccard_full[i, i + 1] for i in range(num_layers - 1)])) if num_layers > 1 else 1.0
    adj_anchor = float(np.mean([jaccard_anchor[i, i + 1] for i in range(num_layers - 1)])) if num_layers > 1 else 1.0

    third = max(1, num_layers // 3)
    early_vs_late_anchor = (
        float(jaccard_anchor[:third, -third:].mean()) if num_layers >= 2 else 1.0
    )

    # 3. Build budget-matched schemes (mean_l(|U_l| / T) == target_ratio).
    shared_masks = shared_active_mask.to(device=device, dtype=torch.bool).unsqueeze(0).expand(num_layers, seq_len).clone()
    nested_cone_masks = build_nested_causal_cone(prob, s_clean, target_ratio=target_ratio, layer_weights=layer_w)
    unconstrained_masks = build_unconstrained_adaptive_masks(prob, s_clean, target_ratio=target_ratio, layer_weights=layer_w)

    schemes: dict[str, torch.Tensor] = {
        "shared_u": shared_masks,
        "nested_causal_cone_ul": nested_cone_masks,
        "unconstrained_adaptive_ul": unconstrained_masks,
    }
    if tokendrop_result is not None:
        td_shared = tokendrop_result.global_active_set.active_mask.to(device=device).unsqueeze(0).expand(num_layers, seq_len).clone()
        schemes["tokendrop_resnorm_shared"] = td_shared
        schemes["tokendrop_resnorm_bottom_up"] = tokendrop_result.bottom_up_layer_masks.to(device=device)

    exact_grads: Optional[dict[str, torch.Tensor]] = None
    use_grad_ckpt = bool(
        model is not None and input_ids is not None and (
            input_ids.device.type == "cuda"
            or sum(p.numel() for p in model.parameters()) > 50_000_000
        )
    )
    if eval_grad_cosine and model is not None and input_ids is not None and s_clean.numel() > 0:
        exact_grads, _ = _selective_nll_grads(
            model,
            input_ids,
            s_clean,
            layer_masks=None,
            offload_grads_to_cpu=False,
            enable_grad_checkpointing=use_grad_ckpt,
        )

    scheme_reports: dict[str, Any] = {}
    for name, l_masks in schemes.items():
        per_l_rho = [round(float(l_masks[ell].float().mean().item()), 4) for ell in range(num_layers)]
        per_l_cap = [round(float(prob[ell][l_masks[ell]].sum().item()), 4) for ell in range(num_layers)]
        unweighted_cap = float(np.mean(per_l_cap))
        weighted_cap = float(sum(float(layer_w[ell].item()) * per_l_cap[ell] for ell in range(num_layers)))

        # Check top-down nesting U_0 ⊇ U_1 ⊇ ... ⊇ U_{L-1} (required for exact residual-stream isolation).
        is_top_down_nested = all(
            bool((l_masks[ell] | ~l_masks[ell + 1]).all().item()) for ell in range(num_layers - 1)
        )

        entry: dict[str, Any] = {
            "mean_rho": round(float(np.mean(per_l_rho)), 4),
            "per_layer_rho": per_l_rho,
            "per_layer_mass_captured": per_l_cap,
            "mean_mass_captured": round(unweighted_cap, 4),
            "reverse_depth_weighted_mass_captured": round(weighted_cap, 4),
            "top_down_nested": is_top_down_nested,
        }
        if exact_grads is not None and model is not None and input_ids is not None:
            approx_grads, max_inact = _selective_nll_grads(
                model,
                input_ids,
                s_clean,
                layer_masks=l_masks,
                offload_grads_to_cpu=False,
                enable_grad_checkpointing=use_grad_ckpt,
            )
            fid = compute_grad_fidelity(exact_grads, approx_grads)
            del approx_grads
            entry["grad_cosine"] = round(float(fid["cosine"]), 6)
            entry["grad_rel_l2"] = round(float(fid["rel_l2"]), 6)
            entry["max_inactive_hidden_grad"] = float(max_inact) if max_inact is not None else None
        scheme_reports[name] = entry

    shared_w_cap = scheme_reports["shared_u"]["reverse_depth_weighted_mass_captured"]
    nested_w_cap = scheme_reports["nested_causal_cone_ul"]["reverse_depth_weighted_mass_captured"]
    uncon_w_cap = scheme_reports["unconstrained_adaptive_ul"]["reverse_depth_weighted_mass_captured"]

    return {
        "num_layers": num_layers,
        "seq_len": seq_len,
        "target_ratio": float(target_ratio),
        "per_layer_concentration": layer_stats,
        "cross_layer_jaccard": {
            "mean_off_diag_full_U": round(mean_off_full, 4),
            "mean_off_diag_anchors_only": round(mean_off_anchor, 4),
            "adjacent_layers_full_U": round(adj_full, 4),
            "adjacent_layers_anchors_only": round(adj_anchor, 4),
            "early_vs_late_anchors_only": round(early_vs_late_anchor, 4),
            "matrix_anchors_only": [[round(float(x), 4) for x in row] for row in jaccard_anchor.tolist()],
        },
        "schemes": scheme_reports,
        "mass_capture_gain_vs_shared": {
            "nested_causal_cone_delta": round(nested_w_cap - shared_w_cap, 4),
            "unconstrained_oracle_delta": round(uncon_w_cap - shared_w_cap, 4),
        },
        "residual_nesting_note": (
            "In Pre-LN Transformers, residual skip connections carry dL/dh_{l+1} straight to layer l; "
            "therefore exact inactive-gradient isolation (dL/dh_l[U_l^c] == 0) requires top-down nesting "
            "S ⊆ U_{L-1} ⊆ ... ⊆ U_0 (`nested_causal_cone_ul`), whereas `unconstrained_adaptive_ul` "
            "and bottom-up TokenDrop violate residual isolation on layers where U_l fails to cover U_{l+1}."
        ),
    }


# ======================================================================================
# Part (c): Mean-Gradient Bias vs MC Variance / Critical Batch Size & Pareto Analysis
# ======================================================================================


def load_timing_profile(timing_json: Optional[Path]) -> dict[str, Any]:
    """Load H100/GPU step and selection timings from either `benchmark_kernels.py` or `sweep_scaling.py` JSON."""
    if timing_json is None or not timing_json.is_file():
        return dict(DEFAULT_STAGE1_H100_TIMINGS)

    data = json.loads(timing_json.read_text(encoding="utf-8"))
    # Case 1: benchmark_kernels.py output
    if "results" in data and isinstance(data["results"], list):
        by_mode = {r["mode"]: r for r in data["results"] if isinstance(r, dict) and "mode" in r}
        base = by_mode.get("dense_full_ckpt", {})
        cdwb = by_mode.get("cdwb_exact", {})
        sel = data.get("selection_timing", {})
        if base.get("status") == "ok" and cdwb.get("status") == "ok":
            return {
                "source": str(timing_json),
                "dense_full_ckpt_ms": float(base.get("step_median_ms") or base["step_ms"]),
                "dense_full_ckpt_fwd_ms": float(base.get("fwd_ms") or 0.0) if base.get("fwd_ms") is not None else None,
                "cdwb_exact_ms": float(cdwb.get("step_median_ms") or cdwb["step_ms"]),
                "selection_1hop_ms": float(sel.get("1hop", {}).get("median", DEFAULT_STAGE1_H100_TIMINGS["selection_1hop_ms"])),
                "selection_2hop_ms": float(sel.get("2hop", {}).get("median", DEFAULT_STAGE1_H100_TIMINGS["selection_2hop_ms"])),
                "qk_cache_gb_note": DEFAULT_STAGE1_H100_TIMINGS["qk_cache_gb_note"],
            }

    # Case 2: sweep_scaling.py output (pick largest seq_len with rho closest to 0.20)
    if "cells" in data and isinstance(data["cells"], list) and data["cells"]:
        ok_cells = [
            c for c in data["cells"]
            if c.get("results", {}).get("dense_full_ckpt", {}).get("status") == "ok"
            and c.get("results", {}).get("cdwb_exact", {}).get("status") == "ok"
        ]
        if ok_cells:
            ok_cells.sort(key=lambda c: (int(c["seq_len"]), -abs(float(c["rho"]) - 0.20)))
            best = ok_cells[-1]
            sel = best.get("selection_timing") or {}
            base_best = best["results"]["dense_full_ckpt"]
            return {
                "source": f"{timing_json} (T={best['seq_len']}, rho={best['rho']})",
                "dense_full_ckpt_ms": float(base_best["step_median_ms"]),
                "dense_full_ckpt_fwd_ms": float(base_best["fwd_ms"]) if base_best.get("fwd_ms") is not None else None,
                "cdwb_exact_ms": float(best["results"]["cdwb_exact"]["step_median_ms"]),
                "selection_1hop_ms": float(sel.get("1hop", {}).get("median", 0.0)),
                "selection_2hop_ms": float(sel.get("2hop", {}).get("median", 0.0)),
                "qk_cache_gb_note": DEFAULT_STAGE1_H100_TIMINGS["qk_cache_gb_note"],
                "by_rho": {
                    f"{float(c['rho']):g}": {
                        "dense_full_ckpt_ms": float(c["results"]["dense_full_ckpt"]["step_median_ms"]),
                        "dense_full_ckpt_fwd_ms": (
                            float(c["results"]["dense_full_ckpt"]["fwd_ms"])
                            if c["results"]["dense_full_ckpt"].get("fwd_ms") is not None
                            else None
                        ),
                        "cdwb_exact_ms": float(c["results"]["cdwb_exact"]["step_median_ms"]),
                        "selection_1hop_ms": float((c.get("selection_timing") or {}).get("1hop", {}).get("median", 0.0)),
                        "selection_2hop_ms": float((c.get("selection_timing") or {}).get("2hop", {}).get("median", 0.0)),
                    }
                    for c in ok_cells if int(c["seq_len"]) == int(best["seq_len"])
                },
            }

    return dict(DEFAULT_STAGE1_H100_TIMINGS)


def summarize_fidelity_and_pareto(
    fidelity_data: dict[str, Any],
    timing_profile: dict[str, Any],
    ppo_epochs_list: Sequence[int] = (1, 2, 4),
    one_hop_fidelity_delta: float = -0.008,
) -> dict[str, Any]:
    """Extract Mean-Gradient Bias vs MC Variance / Critical Batch Size table and Selection Pareto frontier.

    Notes on 1-hop vs 2-hop fidelity:
      Stage 2 (`Qwen/Qwen3-4B`, T=8192, rho=0.20) measured `cdwb_2hop` All-4B-Param Cos = 0.9485
      vs `cdwb_1hop` = 0.9407 (delta = -0.0078, Fact-Grad Cos identical at 0.9996). If the
      fidelity JSON does not separately contain a `cdwb_1hop` mode, we project the 1-hop /
      zero-cost scoring-pass 1-hop points using `one_hop_fidelity_delta` (clearly flagged
      `projected_from_2hop=True`). If `cdwb_1hop` IS present in `agg`, we use it directly.
    """
    agg = fidelity_data.get("agg", {})
    ml = fidelity_data.get("mean_level", {})
    modes = list(fidelity_data.get("modes", list(agg.keys())))
    ratios = [float(r) for r in fidelity_data.get("ratios", [])]
    if not ratios and modes:
        ratios = sorted(float(r) for r in agg.get(modes[0], {}).keys())

    signal = ml.get("signal", {}) if ml.get("available") else {}
    rows: list[dict[str, Any]] = []
    for mode in modes:
        for r in ratios:
            r_key = str(r)
            e = agg.get(mode, {}).get(r_key, {})
            if e.get("n", 0) == 0:
                continue
            cfg_key = f"{mode}@{r:g}"
            ml_cfg = ml.get("configs", {}).get(cfg_key, {}) if ml.get("available") else {}
            if "error" in ml_cfg:
                ml_cfg = {}
            mse = ml_cfg.get("mse", {})
            crit = mse.get("critical_batch_size", {}) if mse.get("available") else {}

            crit_summary: dict[str, Any] = {}
            for m_key, c_entry in crit.items():
                unb = set(c_entry.get("unbounded", []))
                crit_summary[m_key] = {
                    "point": "unbounded" if "groups_per_step_point" in unb else c_entry.get("groups_per_step_point"),
                    "conservative": (
                        "unbounded"
                        if "groups_per_step_conservative" in unb
                        else c_entry.get("groups_per_step_conservative")
                    ),
                }

            ci_cos = e.get("cosine", {}).get("ci", [None, None])
            rows.append(
                {
                    "config": cfg_key,
                    "mode": mode,
                    "target_ratio": r,
                    "achieved_ratio": e.get("active_ratio_mean"),
                    "n_rollouts": e.get("n"),
                    "n_groups": e.get("n_groups"),
                    "cosine_mean": e.get("cosine_mean"),
                    "cosine_ci": ci_cos,
                    "rel_l2_mean": e.get("rel_l2_mean"),
                    "leak_mean": e.get("leak_mean"),
                    "rel_bias_unbiased": ml_cfg.get("rel_bias_unbiased"),
                    "rel_bias_naive": ml_cfg.get("rel_bias_naive"),
                    "rel_bias_upper": ml_cfg.get("rel_bias_upper"),
                    "cosine_of_means_unbiased": ml_cfg.get("cosine_of_means_unbiased"),
                    "bias_to_var_ratio": ml_cfg.get("bias_to_var_ratio"),
                    "bias_to_var_ratio_upper": ml_cfg.get("bias_to_var_ratio_upper"),
                    "bias_distinguishable_from_zero": ml_cfg.get("bias_distinguishable_from_zero"),
                    "critical_batch_size": crit_summary,
                }
            )

    # Build Pareto points: (fidelity cosine, amortized learner speedup) aligned with `sweep_scaling.py`.
    # Incremental hook/harvest cost on top of the mandatory GRPO scoring forward pass is estimated as
    # `inc_1hop = max(0, t_1hop - t_base_fwd)` (e.g. ~80 ms on H100 Qwen3-8B @ 16K).
    t_base_default = float(timing_profile["dense_full_ckpt_ms"])
    t_base_fwd_default = timing_profile.get("dense_full_ckpt_fwd_ms")
    t_cdwb_default = float(timing_profile["cdwb_exact_ms"])
    t_1hop_default = float(timing_profile["selection_1hop_ms"])
    t_2hop_default = float(timing_profile["selection_2hop_ms"])
    by_rho_timing = timing_profile.get("by_rho", {})

    pareto_points: list[dict[str, Any]] = []
    for r in ratios:
        r_key = str(r)
        cdwb_e = agg.get("cdwb", {}).get(r_key, {})
        if cdwb_e.get("n", 0) == 0:
            continue
        cos_2hop = float(cdwb_e["cosine_mean"])
        cdwb_1hop_e = agg.get("cdwb_1hop", {}).get(r_key, {})
        if cdwb_1hop_e.get("n", 0) > 0:
            cos_1hop = float(cdwb_1hop_e["cosine_mean"])
            projected = False
        else:
            cos_1hop = max(0.0, min(1.0, cos_2hop + float(one_hop_fidelity_delta)))
            projected = True

        # Approximate step scaling with rho if only single-rho timing is available:
        # linear interpolation of backward time around rho=0.20 when per-rho timings are absent.
        tr = by_rho_timing.get(f"{r:g}")
        if tr is not None:
            t_base = float(tr["dense_full_ckpt_ms"])
            t_base_fwd = tr.get("dense_full_ckpt_fwd_ms")
            t_cdwb = float(tr["cdwb_exact_ms"])
            t_1h = float(tr["selection_1hop_ms"])
            t_2h = float(tr["selection_2hop_ms"])
        else:
            t_base = t_base_default
            t_base_fwd = t_base_fwd_default
            # Rough rho-adjusted step time (forward ~61% of cdwb_exact at rho=0.20, backward scales with rho)
            fwd_est = 0.61 * t_cdwb_default
            bwd_est = 0.39 * t_cdwb_default * (r / 0.20)
            t_cdwb = fwd_est + bwd_est
            t_1h = t_1hop_default
            t_2h = t_2hop_default

        if t_base_fwd is not None and math.isfinite(float(t_base_fwd)):
            inc_1h = max(0.0, t_1h - float(t_base_fwd))
            t_fused_2h_no_cache = max(0.0, t_2h - float(t_base_fwd))
        else:
            # Conservative fallback when dense forward time wasn't recorded: ~11% of 1-hop is harvest overhead.
            inc_1h = 0.11 * t_1h
            t_fused_2h_no_cache = max(0.0, t_2h - t_1h) + inc_1h
        t_fused_2h_qkcache = 2.0 * inc_1h

        strategies = [
            ("precomputed_u_ceiling", cos_2hop, 0.0, False, None),
            ("scoring_fused_1hop", cos_1hop, inc_1h, projected, "0 GB Q/K cache (streaming with rollout S)"),
            (
                "scoring_fused_2hop_qkcache",
                cos_2hop,
                t_fused_2h_qkcache,
                False,
                timing_profile.get("qk_cache_gb_note"),
            ),
            ("scoring_fused_2hop_no_qkcache", cos_2hop, t_fused_2h_no_cache, False, "0 GB Q/K cache (1 extra fwd for hop-2)"),
            ("standalone_1hop", cos_1hop, t_1h, projected, None),
            ("standalone_2hop", cos_2hop, t_2h, False, None),
        ]
        for strat, cos_v, t_sel, is_proj, mem_note in strategies:
            for k in ppo_epochs_list:
                sp = t_base / (t_cdwb + t_sel / float(k))
                pareto_points.append(
                    {
                        "strategy": strat,
                        "rho": r,
                        "ppo_epochs": int(k),
                        "cosine": round(cos_v, 4),
                        "amortized_speedup": round(sp, 4),
                        "selection_ms": round(t_sel, 2),
                        "projected_from_2hop": is_proj,
                        "memory_note": mem_note,
                    }
                )

        # Include baselines (no_anchor, random) at zero selection cost for context.
        for base_mode in ("no_anchor", "random"):
            be = agg.get(base_mode, {}).get(r_key, {})
            if be.get("n", 0) > 0:
                pareto_points.append(
                    {
                        "strategy": base_mode,
                        "rho": r,
                        "ppo_epochs": 1,
                        "cosine": round(float(be["cosine_mean"]), 4),
                        "amortized_speedup": round(t_base / t_cdwb, 4),
                        "selection_ms": 0.0,
                        "projected_from_2hop": False,
                    }
                )

    return {
        "mean_level_interpretable": bool(ml.get("interpretable", False)),
        "mean_level_status_reason": ml.get("status_reason"),
        "signal": {
            "num_units": signal.get("num_units"),
            "signal_sq_unbiased": signal.get("signal_sq_unbiased"),
            "mc_var_of_mean": signal.get("mc_var_of_mean"),
            "nsr_of_mean": signal.get("nsr_of_mean"),
            "signal_distinguishable_from_zero": signal.get("signal_distinguishable_from_zero"),
        },
        "timing_profile": timing_profile,
        "summary_table": rows,
        "pareto_points": pareto_points,
    }


def format_markdown_summary(report: dict[str, Any]) -> str:
    lines: list[str] = ["# CDWB Offline Ablation & Pareto Summary", ""]

    if "scoring_pass_parity" in report and report["scoring_pass_parity"]:
        sp = report["scoring_pass_parity"]
        s1 = sp["streaming_1hop"]
        d1 = sp["deferred_1hop"]
        d2 = sp["deferred_2hop"]
        lines.extend(
            [
                "## (a) Zero-Cost Scoring-Pass Anchor Harvesting Parity",
                "",
                "| Mode | Backbone Fwds | Q/K Cache (MB) | Exact `U` Match | Jaccard vs `select_active_set_fast` | Max `old_lp` Diff | Total (ms) |",
                "|---|---:|---:|:---:|---:|---:|---:|",
                f"| Streaming 1-hop (rollout `S`) | {s1['backbone_forward_count']} | {s1['qk_cache_bytes']/1e6:.3f} | {s1['active_exact_match']} | {s1['active_jaccard']:.4f} | {s1['max_old_lp_diff']:.2e} | {s1['timing_ms']['total_ms']:.2f} |",
                f"| Deferred Q/K-cache 1-hop | {d1['backbone_forward_count']} | {d1['qk_cache_bytes']/1e6:.3f} | {d1['active_exact_match']} | {d1['active_jaccard']:.4f} | {d1['max_old_lp_diff']:.2e} | {d1['timing_ms']['total_ms']:.2f} |",
                f"| Deferred Q/K-cache 2-hop | {d2['backbone_forward_count']} | {d2['qk_cache_bytes']/1e6:.3f} | {d2['active_exact_match']} | {d2['active_jaccard']:.4f} | {d2['max_old_lp_diff']:.2e} | {d2['timing_ms']['total_ms']:.2f} |",
                "",
            ]
        )

    if "layer_adaptive" in report and report["layer_adaptive"]:
        la = report["layer_adaptive"]
        jac = la["cross_layer_jaccard"]
        lines.extend(
            [
                "## (b) Layer-Adaptive `U_l` vs Shared `U` & TokenDrop (ICML 2026) Baseline",
                "",
                f"- Cross-layer anchor Jaccard: mean off-diag = **{jac['mean_off_diag_anchors_only']:.3f}**, "
                f"adjacent = **{jac['adjacent_layers_anchors_only']:.3f}**, "
                f"early-vs-late = **{jac['early_vs_late_anchors_only']:.3f}**.",
                "",
                "| Scheme | Mean ρ | Weighted Mass Captured | Top-Down Nested | Grad Cosine | Max Inactive `|dL/dh|` |",
                "|---|---:|---:|:---:|---:|---:|",
            ]
        )
        for name, sc in la["schemes"].items():
            gc_s = f"{sc['grad_cosine']:.4f}" if "grad_cosine" in sc else "n/a"
            mi_s = f"{sc['max_inactive_hidden_grad']:.2e}" if sc.get("max_inactive_hidden_grad") is not None else "n/a"
            lines.append(
                f"| `{name}` | {sc['mean_rho']:.4f} | {sc['reverse_depth_weighted_mass_captured']:.4f} | "
                f"{sc['top_down_nested']} | {gc_s} | {mi_s} |"
            )
        lines.append("")

    if "fidelity_pareto" in report and report["fidelity_pareto"]:
        fp = report["fidelity_pareto"]
        sig = fp["signal"]
        lines.extend(
            [
                "## (c) Mean-Gradient Bias vs MC Variance & Critical Batch Size",
                "",
                f"- Interpretable mean-level stats: `{fp['mean_level_interpretable']}` ({fp.get('mean_level_status_reason')})",
                f"- Exact signal units: `{sig.get('num_units')}`, NSR of mean: `{sig.get('nsr_of_mean')}`",
                "",
                "| Config | Achieved ρ | Per-Rollout Cos | Per-Rollout RelL2 | Mean RelBias (unb) | Cos of Means | `N*(M=1.25)` Point / Cons. | `N*(M=1.5)` Point / Cons. |",
                "|---|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for row in fp["summary_table"]:
            def _f(v: Any, d: int = 4) -> str:
                if v is None:
                    return "n/a"
                if isinstance(v, str):
                    return v
                return f"{float(v):.{d}f}"

            c125 = row["critical_batch_size"].get("1.25", {})
            c150 = row["critical_batch_size"].get("1.5", {})
            lines.append(
                f"| `{row['config']}` | {_f(row['achieved_ratio'], 3)} | {_f(row['cosine_mean'])} | "
                f"{_f(row['rel_l2_mean'])} | {_f(row['rel_bias_unbiased'])} | {_f(row['cosine_of_means_unbiased'])} | "
                f"{_f(c125.get('point'), 1)} / {_f(c125.get('conservative'), 1)} | "
                f"{_f(c150.get('point'), 1)} / {_f(c150.get('conservative'), 1)} |"
            )
        lines.append("")

    return "\n".join(lines)


# ======================================================================================
# 3-Panel Publication Plotter
# ======================================================================================


def plot_ablations(report: dict[str, Any], out_path: Path) -> Path:
    """Render a 3-panel Pareto & ablation summary figure (`cdwb_ablations_pareto.png`)."""
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    ax_par, ax_bias, ax_lay = axes

    fp = report.get("fidelity_pareto")
    la = report.get("layer_adaptive")

    # ---- Panel (a): Selection Pareto Frontier (Cosine vs Amortized Learner Speedup) ---
    if fp and fp.get("pareto_points"):
        pts = fp["pareto_points"]
        # Pick reference rho closest to 0.20 for clean K=1,2,4 comparison, and also plot rho sweep for zero-cost.
        rhos_avail = sorted({float(p["rho"]) for p in pts})
        ref_rho = min(rhos_avail, key=lambda r: abs(r - 0.20))

        strat_cfg = {
            "precomputed_u_ceiling": ("Precomputed-U upper bound (t_sel=0)", "#000000", "*"),
            "scoring_fused_2hop_qkcache": ("Scoring-fused 2-hop (Q/K cache, K=1,2,4)", "#0072B2", "o"),
            "scoring_fused_1hop": ("Scoring-fused 1-hop (0 cache, K=1,2,4)", "#009E73", "s"),
            "standalone_1hop": ("Standalone 1-hop (K=1,2,4)", "#E69F00", "^"),
            "standalone_2hop": ("Standalone 2-hop (K=1,2,4)", "#D55E00", "D"),
            "no_anchor": ("No-anchor baseline", "#888888", "x"),
            "random": ("Random-U baseline", "#CC79A7", "P"),
        }
        for strat, (label, color, marker) in strat_cfg.items():
            sub = [p for p in pts if p["strategy"] == strat and abs(float(p["rho"]) - ref_rho) < 1e-6]
            if not sub:
                continue
            sub.sort(key=lambda p: int(p["ppo_epochs"]))
            # Deduplicate identical speedup points for zero-overhead strategies
            if strat in ("precomputed_u_ceiling", "no_anchor", "random"):
                sub = [sub[0]]
            is_proj = any(bool(p.get("projected_from_2hop")) for p in sub)
            disp_label = f"{label} (projected)" if is_proj else label
            xs = [float(p["amortized_speedup"]) for p in sub]
            ys = [float(p["cosine"]) for p in sub]
            if len(xs) > 1:
                ax_par.plot(
                    xs,
                    ys,
                    linestyle=":" if is_proj else "--",
                    color=color,
                    linewidth=1.5,
                    alpha=0.85,
                )
            if is_proj and marker not in ("x", "+"):
                ax_par.scatter(
                    xs,
                    ys,
                    facecolors="none",
                    edgecolors=color,
                    linewidths=1.8,
                    marker=marker,
                    s=72,
                    label=disp_label,
                    zorder=5,
                )
            else:
                ax_par.scatter(
                    xs,
                    ys,
                    color=color,
                    marker=marker,
                    s=95 if marker == "*" else 68,
                    label=disp_label,
                    zorder=5,
                )
            if len(xs) > 1:
                for p in sub:
                    ax_par.annotate(
                        f"K={p['ppo_epochs']}",
                        xy=(p["amortized_speedup"], p["cosine"]),
                        xytext=(3, 5),
                        textcoords="offset points",
                        fontsize=7.2,
                        color=color,
                    )

        ax_par.axvline(1.0, color="#555555", linestyle=":", linewidth=1.1, label="Break-even (1.0×)")
        ax_par.set_xlabel("Amortized Learner Speedup vs dense_full_ckpt (×)")
        ax_par.set_ylabel("Per-Rollout Gradient Cosine")
        ax_par.set_title(f"(a) Fidelity–Speedup Pareto (ρ={ref_rho:g})")
        ax_par.grid(True, alpha=0.25)
        ax_par.legend(loc="lower left", frameon=True, framealpha=0.9)
    else:
        ax_par.text(0.5, 0.5, "No fidelity JSON loaded", ha="center", va="center", transform=ax_par.transAxes)
        ax_par.set_title("(a) Fidelity–Speedup Pareto")

    # ---- Panel (b): Mean-Gradient Bias vs Per-Rollout Rel-L2 ---------------------------
    if fp and fp.get("summary_table"):
        rows = fp["summary_table"]
        modes = list(dict.fromkeys(r["mode"] for r in rows))
        palette = {"cdwb": "#0072B2", "no_anchor": "#E69F00", "window_zero": "#009E73", "random": "#CC79A7"}
        for mode in modes:
            sub = sorted([r for r in rows if r["mode"] == mode], key=lambda r: float(r["target_ratio"]))
            xs = [float(r["achieved_ratio"]) for r in sub if r["achieved_ratio"] is not None]
            pr = [float(r["rel_l2_mean"]) for r in sub if r["rel_l2_mean"] is not None]
            mb = [
                float(r["rel_bias_unbiased"]) if r.get("rel_bias_unbiased") is not None else float(r["rel_bias_naive"])
                for r in sub
                if (r.get("rel_bias_unbiased") is not None or r.get("rel_bias_naive") is not None)
            ]
            col = palette.get(mode, "#444444")
            if len(xs) == len(pr) and xs:
                ax_bias.plot(xs, pr, linestyle="--", marker="o", linewidth=1.5, color=col, alpha=0.75, label=f"{mode} per-rollout")
            if len(xs) == len(mb) and xs:
                ax_bias.plot(xs, mb, linestyle="-", marker="^", linewidth=2.2, color=col, label=f"{mode} mean-grad bias")

        title = "(b) Mean-Grad Bias (solid) vs Per-Rollout RelL2 (dashed)"
        if not fp.get("mean_level_interpretable", True):
            title += "\n[synthetic advantages: plumbing only]"
        ax_bias.set_title(title, fontsize=9.8)
        ax_bias.set_xlabel("Achieved Active Ratio |U| / T")
        ax_bias.set_ylabel("Relative L2 Error / Bias")
        ax_bias.grid(True, alpha=0.25)
        ax_bias.legend(loc="best", fontsize=7.5, frameon=True, framealpha=0.9)
    else:
        ax_bias.text(0.5, 0.5, "No mean-level stats", ha="center", va="center", transform=ax_bias.transAxes)
        ax_bias.set_title("(b) Mean-Grad Bias vs Per-Rollout RelL2")

    # ---- Panel (c): Layer-Adaptive U_l Budget Profile & Mass Capture ------------------
    if la and la.get("schemes"):
        n_l = int(la["num_layers"])
        layers_x = list(range(n_l))
        sc = la["schemes"]
        if "nested_causal_cone_ul" in sc:
            ax_lay.plot(
                layers_x,
                sc["nested_causal_cone_ul"]["per_layer_rho"],
                marker="o",
                linewidth=2.2,
                color="#0072B2",
                label=f"Nested cone ρ_l (cap={sc['nested_causal_cone_ul']['reverse_depth_weighted_mass_captured']:.3f})",
            )
        if "unconstrained_adaptive_ul" in sc:
            ax_lay.plot(
                layers_x,
                sc["unconstrained_adaptive_ul"]["per_layer_rho"],
                marker="s",
                linestyle="--",
                linewidth=1.8,
                color="#009E73",
                label=f"Unconstrained ρ_l (cap={sc['unconstrained_adaptive_ul']['reverse_depth_weighted_mass_captured']:.3f})",
            )
        if "tokendrop_resnorm_bottom_up" in sc:
            ax_lay.plot(
                layers_x,
                sc["tokendrop_resnorm_bottom_up"]["per_layer_rho"],
                marker="D",
                linestyle=":",
                linewidth=1.8,
                color="#D55E00",
                label=f"TokenDrop BU ρ_l (cap={sc['tokendrop_resnorm_bottom_up']['reverse_depth_weighted_mass_captured']:.3f})",
            )
        ax_lay.axhline(
            float(la["target_ratio"]),
            color="#333333",
            linestyle="-.",
            linewidth=1.3,
            label=f"Shared U (ρ={la['target_ratio']:g}, cap={sc['shared_u']['reverse_depth_weighted_mass_captured']:.3f})",
        )
        jac = la["cross_layer_jaccard"]["mean_off_diag_anchors_only"]
        ax_lay.set_xlabel("Transformer Layer Index ℓ")
        ax_lay.set_ylabel("Layer Active Ratio ρ_ℓ = |U_ℓ| / T")
        ax_lay.set_title(f"(c) Layer-Adaptive Budget Profile\n(Mean Cross-Layer Anchor Jaccard={jac:.2f})")
        ax_lay.grid(True, alpha=0.25)
        ax_lay.legend(loc="best", fontsize=7.5, frameon=True, framealpha=0.9)
    else:
        ax_lay.text(0.5, 0.5, "Run with --model or --tiny-debug\nfor layer-adaptive diagnostic", ha="center", va="center", transform=ax_lay.transAxes)
        ax_lay.set_title("(c) Layer-Adaptive U_l Profile")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ======================================================================================
# Tiny-debug synthetic runner & CLI
# ======================================================================================


def _build_tiny_qwen3(seed: int = 0) -> nn.Module:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=192,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        attention_dropout=0.0,
        tie_word_embeddings=False,
    )
    return Qwen3ForCausalLM(cfg).eval()


def run_tiny_debug_suite(out_dir: Path) -> dict[str, Any]:
    """Run all three ablation modules end-to-end on CPU using a tiny Qwen3 model + synthetic Stage 3 JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model = _build_tiny_qwen3(seed=0)
    torch.manual_seed(123)
    input_ids = torch.randint(0, 128, (1, 80), dtype=torch.long)

    # (a) Zero-cost scoring-pass parity test
    parity = verify_scoring_pass_parity(
        model,
        input_ids,
        top_frac=0.10,
        response_start=20,
        window_size=6,
        target_ratio=0.25,
        backend="ref",
    )

    # (b) Layer-adaptive U_l vs Shared U vs ResNorm proxy (with exact gradient cosine verification)
    harvest = harvest_during_scoring_pass(
        model,
        input_ids,
        decision_indices=None,
        top_frac=0.10,
        response_start=20,
        window_size=6,
        target_ratio=0.25,
        num_hops=1,
        backend="ref",
    )
    tokendrop = select_tokendrop_resnorm(
        model,
        input_ids,
        harvest.decision_indices,
        target_ratio=0.25,
    )
    layer_diag = analyze_layer_adaptive_active_sets(
        per_layer_mass=harvest.per_layer_hop1_mass,
        decision_indices=harvest.decision_indices,
        shared_active_mask=harvest.active_set.active_mask,
        target_ratio=0.25,
        tokendrop_result=tokendrop,
        model=model,
        input_ids=input_ids,
        eval_grad_cosine=True,
    )

    # (c) Generate a tiny eval_grad_fidelity JSON in out_dir/tiny_fidelity and analyze it.
    from scripts import eval_grad_fidelity as egf

    tiny_fid_dir = out_dir / "tiny_fidelity"
    egf_rc = egf.main(["--tiny-debug", "--quiet", "--output-dir", str(tiny_fid_dir)])
    if egf_rc != 0:
        raise RuntimeError(f"eval_grad_fidelity --tiny-debug failed with rc={egf_rc}")
    fid_json = json.loads((tiny_fid_dir / egf.RESULTS_FILENAME).read_text(encoding="utf-8"))
    timing_prof = load_timing_profile(None)
    fid_pareto = summarize_fidelity_and_pareto(fid_json, timing_prof)

    report = {
        "mode": "tiny_debug",
        "scoring_pass_parity": parity,
        "layer_adaptive": layer_diag,
        "fidelity_pareto": fid_pareto,
    }
    _write_json_atomic(out_dir / "ablation_report.json", report)
    md = format_markdown_summary(report)
    (out_dir / "ablation_summary.md").write_text(md, encoding="utf-8")
    plot_ablations(report, out_dir / "cdwb_ablations_pareto.png")
    print(md, flush=True)
    print(f"Saved ablation report + plot -> {out_dir}", flush=True)
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="CDWB Stage 3 & New-Research Offline Ablation Toolkit.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--tiny-debug", action="store_true", help="Self-contained CPU smoke test of parts (a), (b), (c).")
    p.add_argument("--fidelity-json", type=str, default=None, help="Path to grad_fidelity_results.json (Stage 3).")
    p.add_argument("--rollouts-jsonl", type=str, default=None, help="Optional path to rollouts.jsonl.")
    p.add_argument("--timing-json", type=str, default=None, help="Optional benchmark_kernels.py or sweep_scaling.py JSON.")
    p.add_argument("--model", type=str, default=None, help="Optional HF model ID for Parts (a)+(b) on rollouts.jsonl.")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--max-rollouts", type=int, default=8, help="Max rollouts from rollouts.jsonl for Parts (a)+(b).")
    p.add_argument("--rho", type=float, default=0.20)
    p.add_argument("--top-frac", type=float, default=0.05)
    p.add_argument("--window-size", type=int, default=32)
    p.add_argument("--eval-grad-cosine", action="store_true", help="Run exact vs per-layer KV-detach grad cosine in Part (b).")
    p.add_argument("--output-dir", type=str, default="outputs/cdwb_ablations")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.tiny_debug:
        run_tiny_debug_suite(out_dir)
        return 0

    report: dict[str, Any] = {"mode": "offline_analysis"}

    if args.fidelity_json:
        fid_data = json.loads(Path(args.fidelity_json).read_text(encoding="utf-8"))
        timing_prof = load_timing_profile(Path(args.timing_json) if args.timing_json else None)
        report["fidelity_pareto"] = summarize_fidelity_and_pareto(fid_data, timing_prof)

    if args.model and args.rollouts_jsonl:
        from transformers import AutoModelForCausalLM

        device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else (args.device if args.device != "auto" else "cpu"))
        dtype = torch.bfloat16 if (args.dtype == "bf16" and device.type == "cuda") else torch.float32
        try:
            model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()

        all_rollouts: list[Rollout] = read_rollouts_jsonl(args.rollouts_jsonl, device=device)
        sig_rollouts = [ro for ro in all_rollouts if abs(float(getattr(ro, "advantage", 0.0))) > 0.0]
        rollouts = (sig_rollouts or all_rollouts)[: args.max_rollouts]
        if rollouts:
            r0 = rollouts[0]
            report["scoring_pass_parity"] = verify_scoring_pass_parity(
                model,
                r0.input_ids,
                top_frac=args.top_frac,
                response_start=int(r0.response_start),
                window_size=args.window_size,
                target_ratio=args.rho,
                backend="auto",
            )
            per_r_diags = []
            for r_idx, ro in enumerate(rollouts):
                h_res = harvest_during_scoring_pass(
                    model,
                    ro.input_ids,
                    top_frac=args.top_frac,
                    response_start=int(ro.response_start),
                    window_size=args.window_size,
                    target_ratio=args.rho,
                    num_hops=1,
                    backend="auto",
                )
                td_res = select_tokendrop_resnorm(model, ro.input_ids, h_res.decision_indices, target_ratio=args.rho)
                diag = analyze_layer_adaptive_active_sets(
                    per_layer_mass=h_res.per_layer_hop1_mass,
                    decision_indices=h_res.decision_indices,
                    shared_active_mask=h_res.active_set.active_mask,
                    target_ratio=args.rho,
                    tokendrop_result=td_res,
                    model=model if args.eval_grad_cosine else None,
                    input_ids=ro.input_ids if args.eval_grad_cosine else None,
                    eval_grad_cosine=bool(args.eval_grad_cosine),
                )
                per_r_diags.append(diag)
                if args.eval_grad_cosine:
                    sc = diag["schemes"]
                    print(
                        f"  [ablation {r_idx + 1}/{len(rollouts)}] T={int(ro.input_ids.shape[1])} "
                        f"shared={sc['shared_u'].get('grad_cosine')} "
                        f"nested={sc['nested_causal_cone_ul'].get('grad_cosine')} "
                        f"td_shared={sc.get('tokendrop_resnorm_shared', {}).get('grad_cosine')} "
                        f"td_bu={sc.get('tokendrop_resnorm_bottom_up', {}).get('grad_cosine')}",
                        flush=True,
                    )
            report["layer_adaptive"] = per_r_diags[0]
            if len(per_r_diags) > 1:
                multi: dict[str, Any] = {
                    "n_rollouts": len(per_r_diags),
                    "mean_cross_layer_anchor_jaccard": round(
                        float(np.mean([d["cross_layer_jaccard"]["mean_off_diag_anchors_only"] for d in per_r_diags])), 4
                    ),
                    "mean_weighted_mass_by_scheme": {
                        k: round(float(np.mean([d["schemes"][k]["reverse_depth_weighted_mass_captured"] for d in per_r_diags])), 4)
                        for k in per_r_diags[0]["schemes"]
                    },
                }
                if args.eval_grad_cosine:
                    multi["mean_grad_cosine_by_scheme"] = {
                        k: round(float(np.mean([d["schemes"][k]["grad_cosine"] for d in per_r_diags if "grad_cosine" in d["schemes"][k]])), 4)
                        for k in per_r_diags[0]["schemes"]
                    }
                    multi["mean_grad_rel_l2_by_scheme"] = {
                        k: round(float(np.mean([d["schemes"][k]["grad_rel_l2"] for d in per_r_diags if "grad_rel_l2" in d["schemes"][k]])), 4)
                        for k in per_r_diags[0]["schemes"]
                    }
                    multi["max_inactive_hidden_grad_by_scheme"] = {
                        k: float(max(d["schemes"][k]["max_inactive_hidden_grad"] for d in per_r_diags if d["schemes"][k].get("max_inactive_hidden_grad") is not None))
                        for k in per_r_diags[0]["schemes"]
                    }
                report["layer_adaptive_multi_rollout"] = multi

    _write_json_atomic(out_dir / "ablation_report.json", report)
    md = format_markdown_summary(report)
    (out_dir / "ablation_summary.md").write_text(md, encoding="utf-8")
    plot_ablations(report, out_dir / "cdwb_ablations_pareto.png")
    print(md, flush=True)
    print(f"Saved ablation report + plot -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
