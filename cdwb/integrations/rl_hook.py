"""Drop-in RL (GRPO / PPO / DAPO / verl) policy-gradient backward integration for CDWB.

Designed for long-context multi-turn agent rollouts where prompt and tool-output tokens make up
80–95% of the sequence and only assistant action tokens receive policy-gradient loss:

- Applies CDWB strictly to the trainable **policy** backward pass.
- Leaves rollout generation (`model.generate()`) and **reference log-prob** computation 100%
  standard dense and untouched.
- Never materializes `[B, T, V]` logits during policy loss or reference scoring.
- Supports both one-call GRPO/PPO loss (`cdwb_grpo_policy_loss`) and a low-level context manager
  (`cdwb_policy_backward_context`) for custom verl / TRL GRPOTrainer loops, plus fused single-pass
  scoring+harvest (`score_rollout_and_harvest_mask`) for multi-epoch (`mu > 1`) updates.
"""

from __future__ import annotations

import copy
import hashlib
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from cdwb.api import (
    CDWBConfig,
    CDWBRuntimeStats,
    CDWBStepStats,
    _build_packed_context,
    _current_peak_vram_gb,
    _get_backbone_and_lm_head,
    _unwrap_model,
    inspect_model_for_cdwb,
    select_cdwb_active_masks,
)
from cdwb.hf_patch import harvest_during_scoring_pass
from cdwb.hooks import get_decoder_layers
from cdwb.selection import _reverse_depth_weights, build_nested_causal_cone, safe_categorical_entropy

__all__ = [
    "CDWBPolicyStepResult",
    "CDWBRLHook",
    "CDWBRolloutContextInfo",
    "RolloutHarvestBundle",
    "align_action_mask",
    "cdwb_grpo_policy_loss",
    "cdwb_policy_backward_context",
    "compute_reference_logprobs",
    "compute_selective_logprobs",
    "score_rollout_and_harvest_mask",
]


@dataclass
class RolloutHarvestBundle:
    """Outputs of a single `no_grad` scoring + CDWB anchor-harvest pass for an RL rollout."""

    pos_s: torch.Tensor
    old_log_probs: torch.Tensor
    entropies: torch.Tensor
    active_mask: Optional[torch.Tensor]
    active_mask_per_layer: Optional[torch.Tensor]
    active_ratio: float
    supervision_ratio: float
    used_cdwb: bool
    fallback_reason: Optional[str] = None


@dataclass
class CDWBRolloutContextInfo:
    """Metadata and selective log-prob helper yielded by `cdwb_policy_backward_context`."""

    pos_s: torch.Tensor
    used_cdwb: bool
    active_ratio: float
    supervision_ratio: float
    fallback_reason: Optional[str]
    active_mask: Optional[torch.Tensor]
    active_mask_per_layer: Optional[torch.Tensor]
    _base_lm: nn.Module
    _token_ids: torch.Tensor

    def selective_log_probs(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Differentiably compute next-token log-probs `[1, |S|]` strictly on `pos_s`."""
        return compute_selective_logprobs(self._base_lm, hidden_states, self._token_ids, self.pos_s)


@dataclass
class CDWBPolicyStepResult:
    """Result returned by `cdwb_grpo_policy_loss` (call `.loss.backward()` to run CDWB backward)."""

    loss: torch.Tensor
    policy_log_probs: torch.Tensor
    pos_s: torch.Tensor
    active_ratio: float
    supervision_ratio: float
    used_cdwb: bool
    fallback_reason: Optional[str] = None
    kl_mean: Optional[float] = None
    clip_fraction: Optional[float] = None
    active_mask: Optional[torch.Tensor] = None
    active_mask_per_layer: Optional[torch.Tensor] = None


# ======================================================================================
# Mask Alignment & Selective Log-Prob Utilities
# ======================================================================================


def align_action_mask(
    token_ids: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    mask_is_shifted: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align a rollout assistant `action_mask` to next-token prediction positions `[0, T - 2]`.

    Args:
        token_ids: Rollout token IDs of shape `[1, T]` or `[T]` (`T >= 2`).
        action_mask: Bool or 0/1 mask identifying assistant action tokens (prompt and tool outputs
            are `0`/`False`). Accepts either:
              - Token-aligned shape `[1, T]` / `[T]`: shifted by 1 (`action_mask[..., 1:]`) so
                prediction position `t` corresponds to generating `token_ids[..., t + 1]`.
              - Already-shifted shape `[1, T - 1]` / `[T - 1]`: aligned directly to next-token
                logits/hidden states at positions `[0, T - 2]`.
        mask_is_shifted: Optional explicit disambiguator (`True` requires length `T - 1`;
            `False` requires length `T`).

    Returns:
        `(pos_s, shifted_mask_1d)` where `pos_s` is a sorted unique 1D `LongTensor` in `[0, T - 2]`
        and `shifted_mask_1d` is a 1D `BoolTensor` of shape `[T - 1]`.
    """
    ids = token_ids.unsqueeze(0) if token_ids.ndim == 1 else token_ids
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError(f"Expected rollout token_ids of shape [1, T] or [T], got {tuple(token_ids.shape)}.")
    seq_len = int(ids.shape[1])
    if seq_len < 2:
        raise ValueError(f"Rollout token_ids must have length >= 2, got {seq_len}.")

    mask = action_mask.detach()
    if mask.ndim == 2:
        if mask.shape[0] != 1:
            raise ValueError(
                f"Expected batch_size=1 action_mask, got shape {tuple(action_mask.shape)}."
            )
        mask = mask.squeeze(0)
    if mask.ndim != 1:
        raise ValueError(f"action_mask must be 1D or [1, L], got shape {tuple(action_mask.shape)}.")

    m_len = int(mask.shape[0])
    if mask_is_shifted is True:
        if m_len != seq_len - 1:
            raise ValueError(
                f"mask_is_shifted=True expects action_mask length T-1={seq_len - 1}, got {m_len}."
            )
        shifted_1d = mask.to(device=ids.device, dtype=torch.bool)
    elif mask_is_shifted is False:
        if m_len != seq_len:
            raise ValueError(
                f"mask_is_shifted=False expects action_mask length T={seq_len}, got {m_len}."
            )
        shifted_1d = mask[1:].to(device=ids.device, dtype=torch.bool)
    else:
        if m_len == seq_len:
            shifted_1d = mask[1:].to(device=ids.device, dtype=torch.bool)
        elif m_len == seq_len - 1:
            shifted_1d = mask.to(device=ids.device, dtype=torch.bool)
        else:
            raise ValueError(
                f"action_mask length {m_len} must match T={seq_len} (token-aligned) or "
                f"T-1={seq_len - 1} (shifted)."
            )

    pos_s = torch.nonzero(shifted_1d, as_tuple=False).squeeze(-1).to(dtype=torch.long)
    return pos_s, shifted_1d


def _slice_aligned_vector(
    tensor: Union[float, int, torch.Tensor],
    pos_s: torch.Tensor,
    seq_len: int,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    """Slice a scalar, `[|S|]`, `[T-1]`, or `[T]` tensor onto `pos_s` with shape `[1, |S|]`."""
    n_s = int(pos_s.numel())
    if not torch.is_tensor(tensor):
        return torch.full((1, n_s), float(tensor), dtype=torch.float32, device=device)

    t = tensor.to(device=device, dtype=torch.float32)
    if t.ndim == 0:
        return t.view(1, 1).expand(1, n_s)
    if t.ndim == 2:
        if t.shape[0] != 1:
            raise ValueError(f"{name} must have batch_size=1, got shape {tuple(tensor.shape)}.")
        t = t.squeeze(0)
    if t.ndim != 1:
        raise ValueError(f"{name} must be scalar, 1D, or [1, L], got shape {tuple(tensor.shape)}.")

    length = int(t.shape[0])
    if length == n_s:
        return t.unsqueeze(0)
    if length == seq_len - 1:
        return t.index_select(0, pos_s).unsqueeze(0)
    if length == seq_len:
        return t[1:].index_select(0, pos_s).unsqueeze(0)
    raise ValueError(
        f"{name} length {length} does not match |S|={n_s}, T-1={seq_len - 1}, or T={seq_len}."
    )


def compute_selective_logprobs(
    model: nn.Module,
    hidden_states: torch.Tensor,
    token_ids: torch.Tensor,
    pos_s: torch.Tensor,
    *,
    head_chunk: Optional[int] = None,
) -> torch.Tensor:
    """Compute next-token log-probs `log pi(token_ids[:, t + 1] | ...)` strictly on `pos_s`.

    Never materializes `[1, T, V]` logits. Output shape is `[1, |S|]` in float32.
    """
    base_lm, _ = _unwrap_model(model)
    _, lm_head = _get_backbone_and_lm_head(base_lm)
    if lm_head is None:
        raise NotImplementedError(f"{type(base_lm).__name__} does not expose an output lm_head.")

    ids = token_ids.unsqueeze(0) if token_ids.ndim == 1 else token_ids
    pos = pos_s.to(device=hidden_states.device, dtype=torch.long)
    n_s = int(pos.numel())
    if n_s == 0:
        return (hidden_states.sum() * 0.0).view(1, 1)[:, :0].float()

    targets_s = ids[:, 1:].to(device=hidden_states.device).index_select(1, pos)  # [1, |S|]
    h_s = hidden_states.index_select(1, pos)  # [1, |S|, D]

    dev_type = h_s.device.type
    if not torch.is_autocast_enabled(dev_type):
        head_weight = getattr(lm_head, "weight", None)
        if isinstance(head_weight, torch.Tensor) and head_weight.dtype != h_s.dtype:
            h_s = h_s.to(dtype=head_weight.dtype)

    if head_chunk is not None and head_chunk > 0 and n_s > head_chunk:
        chunks: list[torch.Tensor] = []
        for start in range(0, n_s, int(head_chunk)):
            end = min(n_s, start + int(head_chunk))
            logits_c = lm_head(h_s[:, start:end, :]).float()
            lp_c = F.log_softmax(logits_c, dim=-1)
            chunks.append(lp_c.gather(-1, targets_s[:, start:end].unsqueeze(-1)).squeeze(-1))
        return torch.cat(chunks, dim=1)

    logits_s = lm_head(h_s).float()  # [1, |S|, V]
    log_probs_s = F.log_softmax(logits_s, dim=-1)
    return log_probs_s.gather(-1, targets_s.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def _compute_reference_logprobs_and_entropies(
    ref_model: nn.Module,
    token_ids: torch.Tensor,
    pos_s: torch.Tensor,
    *,
    head_chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact chunked float32 `(log_probs, entropies)` of shape `[1, |S|]` under `no_grad`."""
    ids = token_ids.unsqueeze(0) if token_ids.ndim == 1 else token_ids
    n_s = int(pos_s.numel())
    if n_s == 0:
        empty = torch.empty((1, 0), dtype=torch.float32, device=ids.device)
        return empty, empty.clone()

    base_lm, _ = _unwrap_model(ref_model)
    body, lm_head = _get_backbone_and_lm_head(base_lm)
    if lm_head is None:
        raise NotImplementedError(f"{type(base_lm).__name__} does not expose an output lm_head.")

    if body is not base_lm:
        hidden = body(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
    else:
        out = ref_model(input_ids=ids, use_cache=False, output_hidden_states=True, return_dict=True)
        hidden = out.hidden_states[-1]

    pos = pos_s.to(device=hidden.device, dtype=torch.long)
    targets_s = ids[:, 1:].to(device=hidden.device).index_select(1, pos)  # [1, |S|]
    h_s = hidden.index_select(1, pos)  # [1, |S|, D]

    dev_type = h_s.device.type
    if not torch.is_autocast_enabled(dev_type):
        head_weight = getattr(lm_head, "weight", None)
        if isinstance(head_weight, torch.Tensor) and head_weight.dtype != h_s.dtype:
            h_s = h_s.to(dtype=head_weight.dtype)

    chunk = max(1, int(head_chunk)) if head_chunk and head_chunk > 0 else n_s
    lp_chunks: list[torch.Tensor] = []
    ent_chunks: list[torch.Tensor] = []
    for start in range(0, n_s, chunk):
        end = min(n_s, start + chunk)
        logits_c = lm_head(h_s[:, start:end, :]).float()  # [1, C, V]
        log_probs_c = F.log_softmax(logits_c, dim=-1)
        lp_chunks.append(log_probs_c.gather(-1, targets_s[:, start:end].unsqueeze(-1)).squeeze(-1))
        ent_chunks.append(safe_categorical_entropy(logits_c))
    return torch.cat(lp_chunks, dim=1), torch.cat(ent_chunks, dim=1)


@torch.no_grad()
def compute_reference_logprobs(
    ref_model: nn.Module,
    token_ids: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    head_chunk: int = 256,
    mask_is_shifted: Optional[bool] = None,
) -> torch.Tensor:
    """Compute frozen dense reference log-probs `[1, |S|]` strictly on assistant action tokens.

    Runs completely under `torch.no_grad()` without patching or mutating `ref_model`.
    """
    ids = token_ids.unsqueeze(0) if token_ids.ndim == 1 else token_ids
    pos_s, _ = align_action_mask(ids, action_mask, mask_is_shifted=mask_is_shifted)
    if pos_s.numel() == 0:
        return torch.empty((1, 0), dtype=torch.float32, device=ids.device)

    base_lm, _ = _unwrap_model(ref_model)
    body, _ = _get_backbone_and_lm_head(base_lm)
    if body is not base_lm:
        hidden = body(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
    else:
        out = ref_model(input_ids=ids, use_cache=False, output_hidden_states=True, return_dict=True)
        hidden = out.hidden_states[-1]
    return compute_selective_logprobs(base_lm, hidden, ids, pos_s, head_chunk=head_chunk)


# ======================================================================================
# Fused Scoring + Harvest Pass & Policy Backward Context
# ======================================================================================


def _check_rl_fallback(
    seq_len: int,
    pos_s: torch.Tensor,
    config: CDWBConfig,
) -> Optional[str]:
    if seq_len < config.min_seq_len:
        return f"seq_len<{config.min_seq_len}"
    if pos_s.numel() == 0:
        return "empty_action_mask"
    sup_ratio = float(pos_s.numel()) / float(seq_len)
    if sup_ratio > config.fallback_dense_when_high_supervision:
        return "high_supervision"
    return None


@torch.no_grad()
def score_rollout_and_harvest_mask(
    policy_model: nn.Module,
    token_ids: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    config: Optional[CDWBConfig] = None,
    mask_is_shifted: Optional[bool] = None,
    head_chunk: int = 256,
) -> RolloutHarvestBundle:
    """Run ONE `no_grad` scoring pass to obtain `old_log_probs`, `entropies`, and the CDWB mask.

    Uses `harvest_during_scoring_pass` (`0 B` QK cache, 1 backbone pass) so multi-epoch GRPO/PPO
    updates (`mu >= 1`) pay zero extra backbone forward for CDWB mask selection.
    """
    cfg = copy.copy(config) if config is not None else CDWBConfig()
    ids = token_ids.unsqueeze(0) if token_ids.ndim == 1 else token_ids
    seq_len = int(ids.shape[1])
    pos_s, _ = align_action_mask(ids, action_mask, mask_is_shifted=mask_is_shifted)
    sup_ratio = float(pos_s.numel()) / float(seq_len)

    base_lm, _ = _unwrap_model(policy_model)
    fallback_reason = _check_rl_fallback(seq_len, pos_s, cfg)

    if fallback_reason is not None:
        old_lp, ent = _compute_reference_logprobs_and_entropies(
            base_lm, ids, pos_s, head_chunk=head_chunk
        )
        return RolloutHarvestBundle(
            pos_s=pos_s,
            old_log_probs=old_lp,
            entropies=ent,
            active_mask=None,
            active_mask_per_layer=None,
            active_ratio=1.0,
            supervision_ratio=sup_ratio,
            used_cdwb=False,
            fallback_reason=fallback_reason,
        )

    inspect_model_for_cdwb(policy_model)
    harvest = harvest_during_scoring_pass(
        base_lm,
        ids,
        decision_indices=pos_s,
        window_size=cfg.window_size,
        target_ratio=cfg.budget_ratio,
        num_hops=1 if cfg.nested else cfg.num_hops,
        depth_power=cfg.depth_power,
        head_chunk=head_chunk,
        backend=cfg.backend,
    )
    old_lp_s = harvest.old_log_probs.index_select(0, pos_s).unsqueeze(0)
    ent_s = harvest.entropies.index_select(0, pos_s).unsqueeze(0)

    if cfg.nested:
        num_layers = len(get_decoder_layers(base_lm))
        layer_weights = _reverse_depth_weights(num_layers, cfg.depth_power, ids.device)
        cone = build_nested_causal_cone(
            harvest.per_layer_hop1_mass,
            pos_s,
            target_ratio=cfg.budget_ratio,
            layer_weights=layer_weights,
        )
        rho = float(cone.float().mean().item())
        return RolloutHarvestBundle(
            pos_s=pos_s,
            old_log_probs=old_lp_s,
            entropies=ent_s,
            active_mask=None,
            active_mask_per_layer=cone,
            active_ratio=rho,
            supervision_ratio=sup_ratio,
            used_cdwb=True,
            fallback_reason=None,
        )

    return RolloutHarvestBundle(
        pos_s=pos_s,
        old_log_probs=old_lp_s,
        entropies=ent_s,
        active_mask=harvest.active_set.active_mask,
        active_mask_per_layer=None,
        active_ratio=float(harvest.active_set.active_ratio),
        supervision_ratio=sup_ratio,
        used_cdwb=True,
        fallback_reason=None,
    )


def _resolve_rl_masks(
    base_lm: nn.Module,
    ids: torch.Tensor,
    pos_s: torch.Tensor,
    cfg: CDWBConfig,
    precomputed_mask: Optional[Union[torch.Tensor, RolloutHarvestBundle]],
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], float]:
    if isinstance(precomputed_mask, RolloutHarvestBundle):
        return (
            precomputed_mask.active_mask,
            precomputed_mask.active_mask_per_layer,
            float(precomputed_mask.active_ratio),
        )
    if isinstance(precomputed_mask, torch.Tensor):
        m = precomputed_mask.to(device=ids.device, dtype=torch.bool)
        if m.ndim == 2:
            return None, m, float(m.float().mean().item())
        if m.ndim == 1:
            return m, None, float(m.float().mean().item())
        raise ValueError(f"precomputed_mask must be 1D [T] or 2D [L, T], got shape {tuple(m.shape)}.")

    selected, rho = select_cdwb_active_masks(base_lm, ids, pos_s, cfg)
    if selected.ndim == 2:
        return None, selected, rho
    return selected, None, rho


@contextmanager
def cdwb_policy_backward_context(
    policy_model: nn.Module,
    token_ids: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    config: Optional[CDWBConfig] = None,
    precomputed_mask: Optional[Union[torch.Tensor, RolloutHarvestBundle]] = None,
    mask_is_shifted: Optional[bool] = None,
) -> Iterator[CDWBRolloutContextInfo]:
    """Apply CDWB exclusively to `policy_model`'s forward/backward pass for one RL rollout.

    Leaves reference models, rollout generation, and `policy_model.state_dict()` untouched.
    Keep `loss.backward()` inside the `with` block when HF gradient checkpointing is active or
    when `ckpt_active=False`.
    """
    cfg = copy.copy(config) if config is not None else CDWBConfig()
    ids = token_ids.unsqueeze(0) if token_ids.ndim == 1 else token_ids
    seq_len = int(ids.shape[1])
    pos_s, _ = align_action_mask(ids, action_mask, mask_is_shifted=mask_is_shifted)
    sup_ratio = float(pos_s.numel()) / float(seq_len)

    base_lm, _ = _unwrap_model(policy_model)
    fallback_reason = _check_rl_fallback(seq_len, pos_s, cfg)
    if fallback_reason is not None or (
        isinstance(precomputed_mask, RolloutHarvestBundle) and not precomputed_mask.used_cdwb
    ):
        reason = (
            precomputed_mask.fallback_reason
            if isinstance(precomputed_mask, RolloutHarvestBundle) and not precomputed_mask.used_cdwb
            else fallback_reason
        )
        yield CDWBRolloutContextInfo(
            pos_s=pos_s,
            used_cdwb=False,
            active_ratio=1.0,
            supervision_ratio=sup_ratio,
            fallback_reason=reason,
            active_mask=None,
            active_mask_per_layer=None,
            _base_lm=base_lm,
            _token_ids=ids,
        )
        return

    inspect_model_for_cdwb(policy_model)
    active_mask, active_mask_per_layer, rho = _resolve_rl_masks(
        base_lm, ids, pos_s, cfg, precomputed_mask
    )
    ctx = _build_packed_context(
        base_lm,
        active_mask=active_mask,
        active_mask_per_layer=active_mask_per_layer,
        pos_s=pos_s,
        config=cfg,
    )
    info = CDWBRolloutContextInfo(
        pos_s=pos_s,
        used_cdwb=True,
        active_ratio=rho,
        supervision_ratio=sup_ratio,
        fallback_reason=None,
        active_mask=active_mask,
        active_mask_per_layer=active_mask_per_layer,
        _base_lm=base_lm,
        _token_ids=ids,
    )
    with ctx:
        yield info


def cdwb_grpo_policy_loss(
    policy_model: nn.Module,
    token_ids: torch.Tensor,
    action_mask: torch.Tensor,
    advantages: Union[float, int, torch.Tensor],
    *,
    old_log_probs: Optional[torch.Tensor] = None,
    ref_log_probs: Optional[torch.Tensor] = None,
    config: Optional[CDWBConfig] = None,
    clip_eps: float = 0.2,
    clip_eps_high: Optional[float] = None,
    kl_coef: float = 0.0,
    precomputed_mask: Optional[Union[torch.Tensor, RolloutHarvestBundle]] = None,
    mask_is_shifted: Optional[bool] = None,
) -> CDWBPolicyStepResult:
    """Compute a differentiable GRPO / PPO / DAPO policy-gradient loss with CDWB on `policy_model`.

    - Runs the backbone forward inside `cdwb_policy_backward_context` and projects `lm_head`
      strictly on assistant action positions `pos_s` (no `[1, T, V]` logits).
    - When `old_log_probs` is provided, computes the clipped PPO/GRPO surrogate objective
      (`-min(r * A, clip(r, 1 - clip_eps, 1 + clip_eps_high) * A)`).
    - When `old_log_probs` is `None`, computes the on-policy REINFORCE surrogate `-log_pi * A`.
    - When `ref_log_probs` is provided and `kl_coef > 0`, adds the unbiased Schulman k3 KL
      penalty `kl_coef * (exp(log_ref - log_pi) - (log_ref - log_pi) - 1)` on `pos_s`.
    """
    cfg = copy.copy(config) if config is not None else CDWBConfig()
    ids = token_ids.unsqueeze(0) if token_ids.ndim == 1 else token_ids
    seq_len = int(ids.shape[1])
    base_lm, _ = _unwrap_model(policy_model)
    body, _ = _get_backbone_and_lm_head(base_lm)

    with cdwb_policy_backward_context(
        policy_model,
        ids,
        action_mask,
        config=cfg,
        precomputed_mask=precomputed_mask,
        mask_is_shifted=mask_is_shifted,
    ) as ctx_info:
        if body is not base_lm:
            hidden = body(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
        else:
            out = base_lm(input_ids=ids, use_cache=False, output_hidden_states=True, return_dict=True)
            hidden = out.hidden_states[-1]

        pos_s = ctx_info.pos_s
        if pos_s.numel() == 0:
            zero_loss = hidden.sum() * 0.0
            return CDWBPolicyStepResult(
                loss=zero_loss,
                policy_log_probs=torch.empty((1, 0), dtype=torch.float32, device=ids.device),
                pos_s=pos_s,
                active_ratio=ctx_info.active_ratio,
                supervision_ratio=ctx_info.supervision_ratio,
                used_cdwb=ctx_info.used_cdwb,
                fallback_reason=ctx_info.fallback_reason,
                active_mask=ctx_info.active_mask,
                active_mask_per_layer=ctx_info.active_mask_per_layer,
            )

        pi_lp = ctx_info.selective_log_probs(hidden)  # [1, |S|] float32
        adv_s = _slice_aligned_vector(advantages, pos_s, seq_len, pi_lp.device, "advantages")

        clip_frac: Optional[float] = None
        if old_log_probs is not None:
            old_lp_s = _slice_aligned_vector(
                old_log_probs.detach(), pos_s, seq_len, pi_lp.device, "old_log_probs"
            )
            log_ratio = (pi_lp - old_lp_s).clamp(min=-20.0, max=20.0)
            ratio = torch.exp(log_ratio)
            eps_lo = float(clip_eps)
            eps_hi = float(clip_eps if clip_eps_high is None else clip_eps_high)
            clipped_ratio = torch.clamp(ratio, 1.0 - eps_lo, 1.0 + eps_hi)
            surr1 = ratio * adv_s
            surr2 = clipped_ratio * adv_s
            pg_loss = -torch.minimum(surr1, surr2).mean()
            with torch.no_grad():
                clip_frac = float(((ratio < 1.0 - eps_lo) | (ratio > 1.0 + eps_hi)).float().mean().item())
        else:
            pg_loss = -(pi_lp * adv_s).mean()

        kl_mean: Optional[float] = None
        total_loss = pg_loss
        if ref_log_probs is not None and float(kl_coef) > 0.0:
            ref_lp_s = _slice_aligned_vector(
                ref_log_probs.detach(), pos_s, seq_len, pi_lp.device, "ref_log_probs"
            )
            delta = (ref_lp_s - pi_lp).clamp(min=-20.0, max=20.0)
            kl_per_tok = torch.exp(delta) - delta - 1.0
            kl_term = kl_per_tok.mean()
            kl_mean = float(kl_term.detach().item())
            total_loss = total_loss + float(kl_coef) * kl_term

        return CDWBPolicyStepResult(
            loss=total_loss,
            policy_log_probs=pi_lp,
            pos_s=pos_s,
            active_ratio=ctx_info.active_ratio,
            supervision_ratio=ctx_info.supervision_ratio,
            used_cdwb=ctx_info.used_cdwb,
            fallback_reason=ctx_info.fallback_reason,
            kl_mean=kl_mean,
            clip_fraction=clip_frac,
            active_mask=ctx_info.active_mask,
            active_mask_per_layer=ctx_info.active_mask_per_layer,
        )


class CDWBRLHook:
    """Stateful helper for GRPO / PPO / verl trainers managing per-rollout mask caching and stats."""

    def __init__(
        self,
        config: Optional[CDWBConfig] = None,
        *,
        cache_rollout_masks: bool = True,
        max_cache_entries: int = 1024,
    ) -> None:
        self.config = copy.copy(config) if config is not None else CDWBConfig()
        self.cache_rollout_masks = bool(cache_rollout_masks)
        self.max_cache_entries = max(0, int(max_cache_entries))
        self.stats = CDWBRuntimeStats()
        self._mask_cache: OrderedDict[bytes, torch.Tensor] = OrderedDict()

    def _rollout_key(self, token_ids: torch.Tensor, pos_s: torch.Tensor) -> bytes:
        h = hashlib.blake2b(digest_size=16)
        h.update(token_ids.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy().tobytes())
        h.update(b"|")
        h.update(pos_s.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy().tobytes())
        return h.digest()

    def clear_cache(self) -> int:
        n = len(self._mask_cache)
        self._mask_cache.clear()
        return n

    def score_rollout(
        self,
        policy_model: nn.Module,
        token_ids: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        mask_is_shifted: Optional[bool] = None,
        head_chunk: int = 256,
    ) -> RolloutHarvestBundle:
        bundle = score_rollout_and_harvest_mask(
            policy_model,
            token_ids,
            action_mask,
            config=self.config,
            mask_is_shifted=mask_is_shifted,
            head_chunk=head_chunk,
        )
        if self.cache_rollout_masks and self.max_cache_entries > 0 and bundle.used_cdwb:
            mask_to_store = (
                bundle.active_mask_per_layer
                if bundle.active_mask_per_layer is not None
                else bundle.active_mask
            )
            if mask_to_store is not None:
                key = self._rollout_key(token_ids, bundle.pos_s)
                self._mask_cache[key] = mask_to_store.detach().to(device="cpu", dtype=torch.bool)
                while len(self._mask_cache) > self.max_cache_entries:
                    self._mask_cache.popitem(last=False)
        return bundle

    @contextmanager
    def policy_context(
        self,
        policy_model: nn.Module,
        token_ids: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        precomputed_mask: Optional[Union[torch.Tensor, RolloutHarvestBundle]] = None,
        mask_is_shifted: Optional[bool] = None,
    ) -> Iterator[CDWBRolloutContextInfo]:
        ids = token_ids.unsqueeze(0) if token_ids.ndim == 1 else token_ids
        pos_s, _ = align_action_mask(ids, action_mask, mask_is_shifted=mask_is_shifted)
        key = self._rollout_key(ids, pos_s) if self.cache_rollout_masks else None
        cached = (
            self._mask_cache.get(key)
            if (precomputed_mask is None and key is not None)
            else None
        )
        mask_arg = precomputed_mask if precomputed_mask is not None else cached
        with cdwb_policy_backward_context(
            policy_model,
            ids,
            action_mask,
            config=self.config,
            precomputed_mask=mask_arg,
            mask_is_shifted=mask_is_shifted,
        ) as info:
            if (
                self.cache_rollout_masks
                and self.max_cache_entries > 0
                and cached is None
                and key is not None
                and info.used_cdwb
            ):
                m = info.active_mask_per_layer if info.active_mask_per_layer is not None else info.active_mask
                if m is not None:
                    self._mask_cache[key] = m.detach().to(device="cpu", dtype=torch.bool)
                    while len(self._mask_cache) > self.max_cache_entries:
                        self._mask_cache.popitem(last=False)
            self.stats.record(
                CDWBStepStats(
                    used_cdwb=info.used_cdwb,
                    fallback_reason=info.fallback_reason,
                    seq_len=int(ids.shape[1]),
                    batch_size=1,
                    num_supervised=int(info.pos_s.numel()),
                    supervision_ratio=info.supervision_ratio,
                    active_ratio=info.active_ratio,
                    mask_cache_hit=cached is not None,
                    peak_vram_gb=_current_peak_vram_gb(ids.device),
                )
            )
            yield info

    def compute_grpo_loss(
        self,
        policy_model: nn.Module,
        token_ids: torch.Tensor,
        action_mask: torch.Tensor,
        advantages: Union[float, int, torch.Tensor],
        *,
        old_log_probs: Optional[torch.Tensor] = None,
        ref_log_probs: Optional[torch.Tensor] = None,
        clip_eps: float = 0.2,
        clip_eps_high: Optional[float] = None,
        kl_coef: float = 0.0,
        precomputed_mask: Optional[Union[torch.Tensor, RolloutHarvestBundle]] = None,
        mask_is_shifted: Optional[bool] = None,
    ) -> CDWBPolicyStepResult:
        ids = token_ids.unsqueeze(0) if token_ids.ndim == 1 else token_ids
        pos_s, _ = align_action_mask(ids, action_mask, mask_is_shifted=mask_is_shifted)
        key = self._rollout_key(ids, pos_s) if self.cache_rollout_masks else None
        cached = (
            self._mask_cache.get(key)
            if (precomputed_mask is None and key is not None)
            else None
        )
        mask_arg = precomputed_mask if precomputed_mask is not None else cached
        result = cdwb_grpo_policy_loss(
            policy_model,
            ids,
            action_mask,
            advantages,
            old_log_probs=old_log_probs,
            ref_log_probs=ref_log_probs,
            config=self.config,
            clip_eps=clip_eps,
            clip_eps_high=clip_eps_high,
            kl_coef=kl_coef,
            precomputed_mask=mask_arg,
            mask_is_shifted=mask_is_shifted,
        )
        if (
            self.cache_rollout_masks
            and self.max_cache_entries > 0
            and cached is None
            and key is not None
            and result.used_cdwb
        ):
            m = result.active_mask_per_layer if result.active_mask_per_layer is not None else result.active_mask
            if m is not None:
                self._mask_cache[key] = m.detach().to(device="cpu", dtype=torch.bool)
                while len(self._mask_cache) > self.max_cache_entries:
                    self._mask_cache.popitem(last=False)
        self.stats.record(
            CDWBStepStats(
                used_cdwb=result.used_cdwb,
                fallback_reason=result.fallback_reason,
                seq_len=int(ids.shape[1]),
                batch_size=1,
                num_supervised=int(result.pos_s.numel()),
                supervision_ratio=result.supervision_ratio,
                active_ratio=result.active_ratio,
                mask_cache_hit=cached is not None,
                peak_vram_gb=_current_peak_vram_gb(ids.device),
            )
        )
        return result
