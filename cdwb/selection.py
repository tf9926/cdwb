"""Token and active-set selection algorithms for Causal Decision-Window Backprop (CDWB).

Implements:
- Decision-token localization (`select_decision_tokens`) via token-level Shannon entropy
  (optionally combined with KL shift scores).
- Reverse-depth-weighted, multi-hop causal active-set construction (`select_active_set`)
  supporting `cdwb`, `no_anchor`, `window_zero`, and `random` modes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch
import torch.nn.functional as F

VALID_MODES = ("cdwb", "no_anchor", "window_zero", "random")


@dataclass
class ActiveSetResult:
    """Result of active-set selection for a single rollout sequence of length T.

    Attributes:
        decision_indices: Sorted 1D LongTensor of decision tokens S (loss support).
        window_indices: Sorted 1D LongTensor of local causal window tokens around S.
        anchor_indices: Sorted 1D LongTensor of attention-selected anchor tokens A.
        active_indices: Sorted 1D LongTensor of all active tokens U (always satisfies S ⊆ U).
        active_mask: 1D BoolTensor of shape [T] where True indicates token ∈ U.
        active_ratio: Fraction |U| / T in [0.0, 1.0].
    """

    decision_indices: torch.Tensor
    window_indices: torch.Tensor
    anchor_indices: torch.Tensor
    active_indices: torch.Tensor
    active_mask: torch.Tensor
    active_ratio: float


def safe_categorical_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Compute Shannon entropy H(p) in float32 using the `0 * log(0) = 0` convention.

    Rejects rows that do not define a valid categorical distribution (NaN, +inf, or all -inf).
    """
    with torch.autocast(device_type=logits.device.type, enabled=False):
        x = logits.float()
        if x.shape[-1] == 0:
            raise ValueError("Logits vocabulary dimension must be non-empty.")
        if bool(torch.isnan(x).any().item()) or bool(torch.isposinf(x).any().item()):
            raise ValueError("Logits contain NaN or +inf; cannot compute valid entropy.")
        if bool(torch.isneginf(x).all(dim=-1).any().item()):
            raise ValueError("Logits contain an all -inf row; undefined distribution.")
        log_probs = F.log_softmax(x, dim=-1)
        probs = log_probs.exp()
        # Mask non-finite log_probs BEFORE multiplication so backward through -inf logits stays finite.
        safe_log_probs = torch.where(probs > 0.0, log_probs, torch.zeros_like(log_probs))
        return (-(probs * safe_log_probs)).sum(dim=-1).clamp(min=0.0)


def select_decision_tokens(
    logits: torch.Tensor,
    top_frac: float = 0.05,
    kl_scores: Optional[torch.Tensor] = None,
    response_start: int = 0,
) -> torch.Tensor:
    """Select high-entropy (and optionally high-KL) decision tokens S in [response_start, T).

    Args:
        logits: Model logits of shape [T, V] or [1, T, V].
        top_frac: Fraction of response tokens to select (in (0, 1]).
        kl_scores: Optional per-token KL divergence scores (in nats) of shape [T] or [1, T].
            When provided, decision priority is `entropy + kl_scores`.
        response_start: Start index of the generated response (prompt tokens < response_start
            are excluded from S, though they remain eligible as anchors A).

    Returns:
        Sorted 1D LongTensor of unique decision token indices S.
    """
    if logits.ndim == 3:
        if logits.shape[0] != 1:
            raise ValueError(
                f"select_decision_tokens expects [T, V] or [1, T, V], got {tuple(logits.shape)}"
            )
        logits_2d = logits.squeeze(0)
    elif logits.ndim == 2:
        logits_2d = logits
    else:
        raise ValueError(
            f"select_decision_tokens expects 2D or 3D logits, got {logits.ndim}D"
        )

    seq_len = logits_2d.shape[0]
    device = logits_2d.device
    start = max(0, min(int(response_start), seq_len))
    resp_len = seq_len - start

    if resp_len <= 0 or top_frac <= 0.0:
        return torch.empty(0, dtype=torch.long, device=device)

    # Compute Shannon entropy in float32 with 0 * log(0) = 0 convention.
    scores = safe_categorical_entropy(logits_2d)

    if kl_scores is not None:
        kl = kl_scores.squeeze(0) if kl_scores.ndim == 2 and kl_scores.shape[0] == 1 else kl_scores
        if kl.ndim != 1 or kl.shape[0] != seq_len:
            raise ValueError(
                f"kl_scores must have shape [{seq_len}] or [1, {seq_len}], got {tuple(kl_scores.shape)}"
            )
        scores = scores + kl.to(device=device, dtype=scores.dtype)

    k = max(1, min(resp_len, int(math.ceil(top_frac * resp_len))))
    resp_scores = scores[start:]
    topk_rel = torch.topk(resp_scores, k=k, largest=True, sorted=False).indices
    decision_indices = torch.sort(topk_rel + start).values.to(dtype=torch.long)
    return decision_indices


def _normalize_attn_tensor(attn: torch.Tensor, seq_len: int) -> torch.Tensor:
    """Normalize a single layer's attention tensor to 3D float32 shape [H, Q, T].

    H may be 1 (head-averaged attention, e.g. from
    `extract_layer_attentions_for_queries(..., head_reduce="mean")`); no copy is made when the
    input is already a float32 `[H, Q, T]` tensor.
    """
    if attn.ndim == 4:
        if attn.shape[0] != 1:
            raise ValueError(
                f"Expected batch size 1 for 4D attention weights, got {tuple(attn.shape)}"
            )
        attn_3d = attn.squeeze(0)
    elif attn.ndim == 3:
        attn_3d = attn
    else:
        raise ValueError(
            f"Expected 3D [H, Q, T] or 4D [1, H, Q, T] attention tensor, got {tuple(attn.shape)}"
        )

    if attn_3d.shape[-1] != seq_len:
        raise ValueError(
            f"Attention key dimension {attn_3d.shape[-1]} does not match seq_len={seq_len}"
        )
    return attn_3d.detach().float()


def _reverse_depth_weights(num_layers: int, depth_power: float, device: torch.device) -> torch.Tensor:
    """Compute reverse-depth layer weights w_l ∝ ((l + 1) / L)^depth_power."""
    if num_layers <= 0:
        return torch.empty(0, dtype=torch.float32, device=device)
    levels = torch.arange(1, num_layers + 1, dtype=torch.float32, device=device) / float(num_layers)
    weights = levels.pow(float(depth_power))
    total = weights.sum()
    if total > 0:
        weights = weights / total
    else:
        weights = torch.full((num_layers,), 1.0 / num_layers, dtype=torch.float32, device=device)
    return weights


def _build_causal_windows(
    seq_len: int,
    decision_indices: torch.Tensor,
    window_size: int,
) -> torch.Tensor:
    """Build sorted unique union of local causal windows [max(0, t - W), t] for t in S."""
    device = decision_indices.device
    if decision_indices.numel() == 0 or seq_len <= 0:
        return torch.empty(0, dtype=torch.long, device=device)

    w = max(0, int(window_size))
    if w == 0:
        return torch.unique(decision_indices, sorted=True)

    offsets = torch.arange(-w, 1, dtype=torch.long, device=device)
    grid = decision_indices[:, None] + offsets[None, :]
    valid = grid[(grid >= 0) & (grid < seq_len)]
    return torch.unique(valid, sorted=True)


def _causal_distance_to_decisions(
    seq_len: int,
    decision_indices: torch.Tensor,
) -> torch.Tensor:
    """For each j in [0, T), compute min_{t in S, t >= j} (t - j), or +inf if j > max(S)."""
    device = decision_indices.device
    dist = torch.full((seq_len,), float("inf"), dtype=torch.float32, device=device)
    if decision_indices.numel() == 0:
        return dist

    s_sorted = torch.unique(decision_indices, sorted=True)
    positions = torch.arange(seq_len, dtype=torch.long, device=device)
    # searchsorted gives index of smallest t in s_sorted with t >= j.
    idx = torch.searchsorted(s_sorted, positions, right=False)
    valid = idx < s_sorted.numel()
    dist[valid] = (s_sorted[idx[valid]] - positions[valid]).float()
    return dist


def _fit_windows_to_budget(
    seq_len: int,
    decision_indices: torch.Tensor,
    window_indices: torch.Tensor,
    budget: int,
    expand_if_short: bool = False,
) -> torch.Tensor:
    """Truncate (or optionally expand) local causal windows to match `budget` while keeping S."""
    device = decision_indices.device
    budget = max(int(decision_indices.numel()), min(seq_len, int(budget)))

    if window_indices.numel() == budget:
        return window_indices

    dist = _causal_distance_to_decisions(seq_len, decision_indices)

    if window_indices.numel() > budget:
        # Keep decision_indices (distance 0) + closest causal predecessors in window_indices.
        cand_dist = dist[window_indices]
        # Tie-break by higher token index (more recent tokens).
        score = -cand_dist + 1e-6 * (window_indices.float() / max(1, seq_len))
        # Guarantee decision_indices are always kept.
        is_dec = torch.isin(window_indices, decision_indices)
        score = torch.where(is_dec, torch.full_like(score, float("inf")), score)
        top_idx = torch.topk(score, k=budget, largest=True, sorted=False).indices
        return torch.sort(window_indices[top_idx]).values

    if not expand_if_short:
        return window_indices

    # Expand causal windows to closest causal predecessors j <= max(S) not yet included.
    finite_mask = torch.isfinite(dist)
    avail = finite_mask.nonzero(as_tuple=False).squeeze(-1)
    if avail.numel() <= window_indices.numel():
        return window_indices

    target_k = min(budget, int(avail.numel()))
    cand_dist = dist[avail]
    score = -cand_dist + 1e-6 * (avail.float() / max(1, seq_len))
    is_win = torch.isin(avail, window_indices)
    score = torch.where(is_win, torch.full_like(score, float("inf")), score)
    top_idx = torch.topk(score, k=target_k, largest=True, sorted=False).indices
    return torch.sort(avail[top_idx]).values


def _score_incoming_attention(
    attn_layers: Sequence[torch.Tensor],
    layer_weights: torch.Tensor,
    query_tokens: torch.Tensor,
    query_weights: Optional[torch.Tensor],
    seq_len: int,
    compact_query_map: Optional[dict[int, int]],
    per_layer_query_weights: Optional[torch.Tensor] = None,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Compute reverse-depth-weighted incoming attention mass from `query_tokens` to all keys.

    Supports both full `[H, T, T]` attention tensors and compact `[H, |Q|, T]` tensors
    (mapped via `compact_query_map`). Returns `(total_scores [T], per_layer_scores [L, T])`,
    or `(None, None)` if none of `query_tokens` are present in a compact representation.

    When `per_layer_query_weights` of shape `[L, |Q|]` is provided (used by Hop-2+ causal
    layer-path contraction), layer `l` weights each query `q` by the cumulative mass that
    arrived at `q` from strictly upper layers `r > l`, matching reverse-mode autograd.
    """
    if len(attn_layers) == 0 or query_tokens.numel() == 0:
        return None, None

    device = attn_layers[0].device
    num_layers = len(attn_layers)
    q_list = query_tokens.detach().cpu().tolist()

    if compact_query_map is not None:
        rows = []
        keep_pos = []
        for idx_pos, tok in enumerate(q_list):
            row = compact_query_map.get(int(tok))
            if row is not None:
                rows.append(row)
                keep_pos.append(idx_pos)
        if not rows:
            return None, None
        row_idx = torch.tensor(rows, dtype=torch.long, device=device)
        keep_idx = torch.tensor(keep_pos, dtype=torch.long, device=device)
        if per_layer_query_weights is not None:
            pl_qw = per_layer_query_weights.to(device=device, dtype=torch.float32)[:, keep_idx]
            qw = None
        elif query_weights is not None:
            qw = query_weights.to(device=device, dtype=torch.float32)[keep_idx]
            pl_qw = None
        else:
            qw = None
            pl_qw = None
    else:
        row_idx = query_tokens.to(device=device, dtype=torch.long)
        pl_qw = (
            per_layer_query_weights.to(device=device, dtype=torch.float32)
            if per_layer_query_weights is not None
            else None
        )
        qw = (
            query_weights.to(device=device, dtype=torch.float32)
            if (query_weights is not None and pl_qw is None)
            else None
        )

    if qw is not None:
        qw_sum = qw.sum()
        if qw_sum > 0:
            qw = qw / qw_sum
        else:
            qw = torch.full_like(qw, 1.0 / max(1, qw.numel()))

    per_layer_scores = torch.zeros((num_layers, seq_len), dtype=torch.float32, device=device)
    total_scores = torch.zeros(seq_len, dtype=torch.float32, device=device)
    for ell, attn in enumerate(attn_layers):
        # attn: [H, Q, T] -> head-averaged [|row_idx|, T]
        head_mean = attn[:, row_idx, :].mean(dim=0)
        if pl_qw is not None:
            w_q = pl_qw[ell]
            layer_mass = (w_q[:, None] * head_mean).sum(dim=0)
            per_layer_scores[ell] = layer_mass
            total_scores = total_scores + layer_mass
        elif qw is not None:
            layer_mass = (qw[:, None] * head_mean).sum(dim=0)
            weighted = layer_weights[ell] * layer_mass
            per_layer_scores[ell] = weighted
            total_scores = total_scores + weighted
        else:
            layer_mass = head_mean.sum(dim=0)
            weighted = layer_weights[ell] * layer_mass
            per_layer_scores[ell] = weighted
            total_scores = total_scores + weighted

    return total_scores, per_layer_scores


def select_active_set(
    seq_len: int,
    decision_indices: torch.Tensor,
    attn_weights: Optional[Sequence[torch.Tensor]] = None,
    window_size: int = 32,
    target_ratio: float = 0.20,
    num_hops: int = 2,
    depth_power: float = 1.0,
    mode: str = "cdwb",
    prompt_end: int = 0,
    seed: int = 0,
    query_indices: Optional[torch.Tensor] = None,
    attn_query_fn: Optional[Callable[[torch.Tensor], Sequence[torch.Tensor]]] = None,
    mass_query_fn: Optional[
        Callable[
            [torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
            tuple[torch.Tensor, torch.Tensor],
        ]
    ] = None,
) -> ActiveSetResult:
    """Construct the global active token set U = (∪ [t_k - W, t_k]) ∪ A for CDWB.

    Supports both full attention tensors (`[H, T, T]` or `[1, H, T, T]`) and compact
    query-subset tensors (`[H, |Q|, T]` or `[1, H, |Q|, T]`). When using compact attention
    tensors with `num_hops >= 2`, pass `attn_query_fn(hop_queries) -> Sequence[Tensor]`
    to score Hop-2+ queries without materializing full `[H, T, T]` matrices; otherwise
    multi-hop gracefully falls back to 1-hop scoring.

    Head axis: anchor scoring only ever uses the MEAN over heads of each layer's attention
    (`attn[:, rows, :].mean(dim=0)`), so head-averaged tensors with a singleton head axis,
    `[1, T, T]` / `[1, |Q|, T]` (or `[1, 1, |Q|, T]`), select the same sets as per-head tensors
    (up to float32 summation order in the head mean) while being H times smaller. Use
    `cdwb.hooks.extract_layer_attentions_for_queries(..., head_reduce="mean")` for
    `attn_weights` and inside `attn_query_fn` at real-model scale (per-head tensors for all
    layers do not fit in memory at T >= 4096 on a 36-layer / 32-head model).

    Args:
        seq_len: Total sequence length T.
        decision_indices: 1D LongTensor of decision tokens S.
        attn_weights: Optional sequence of L attention tensors (`[H, T, T]` or `[H, |Q|, T]`;
            H may be 1 for head-averaged attention, see above).
        window_size: Local causal window radius W around each decision token.
        target_ratio: Target active token fraction |U| / T in (0, 1].
        num_hops: Number of attention anchor expansion hops (1 or 2+).
        depth_power: Exponent p in reverse-depth layer weighting w_l ∝ ((l+1)/L)^p.
        mode: One of {"cdwb", "no_anchor", "window_zero", "random"}.
        prompt_end: Optional end index of prompt prefix [0, prompt_end).
        seed: Deterministic seed used by `mode="random"`.
        query_indices: Optional 1D LongTensor giving token positions corresponding to axis 1
            when `attn_weights` uses compact `[H, |Q|, T]` format. Defaults to `decision_indices`
            when `|Q| == len(decision_indices)`.
        attn_query_fn: Optional callable returning compact `[H, |Q|, T]` (or head-averaged
            `[1, |Q|, T]`) attention weights for newly discovered hop anchors, with rows in the
            order of the query tensor it is given (for memory-safe multi-hop at 8K–16K lengths).

    Returns:
        ActiveSetResult containing `decision_indices`, `window_indices`, `anchor_indices`,
        `active_indices`, `active_mask` (1D bool `[T]`), and `active_ratio`.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode={mode!r}; expected one of {VALID_MODES}")

    if seq_len < 0:
        raise ValueError(f"seq_len must be non-negative, got {seq_len}")

    device = decision_indices.device
    if seq_len == 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return ActiveSetResult(
            decision_indices=empty,
            window_indices=empty,
            anchor_indices=empty,
            active_indices=empty,
            active_mask=torch.zeros(0, dtype=torch.bool, device=device),
            active_ratio=0.0,
        )

    s_clean = decision_indices.to(dtype=torch.long)
    s_clean = s_clean[(s_clean >= 0) & (s_clean < seq_len)]
    s_clean = torch.unique(s_clean, sorted=True)

    target_budget = int(round(float(target_ratio) * seq_len))
    target_budget = max(int(s_clean.numel()), min(seq_len, target_budget))

    # Fast path: full sequence active.
    if target_budget >= seq_len:
        all_idx = torch.arange(seq_len, dtype=torch.long, device=device)
        return ActiveSetResult(
            decision_indices=s_clean,
            window_indices=all_idx if mode in ("cdwb", "no_anchor") else s_clean.clone(),
            anchor_indices=torch.empty(0, dtype=torch.long, device=device),
            active_indices=all_idx,
            active_mask=torch.ones(seq_len, dtype=torch.bool, device=device),
            active_ratio=1.0,
        )

    empty = torch.empty(0, dtype=torch.long, device=device)

    # Mode 1: random baseline (S + deterministic uniform random tokens up to target_budget).
    if mode == "random":
        remaining = target_budget - int(s_clean.numel())
        if remaining > 0:
            in_s = torch.zeros(seq_len, dtype=torch.bool, device=device)
            in_s[s_clean] = True
            pool = (~in_s).nonzero(as_tuple=False).squeeze(-1)
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed))
            perm = torch.randperm(pool.numel(), generator=gen)[:remaining]
            rand_extra = pool[perm.to(device=device)]
            active_idx = torch.sort(torch.cat([s_clean, rand_extra])).values
        else:
            active_idx = s_clean.clone()
        mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
        mask[active_idx] = True
        return ActiveSetResult(
            decision_indices=s_clean,
            window_indices=empty,
            anchor_indices=empty,
            active_indices=active_idx,
            active_mask=mask,
            active_ratio=float(active_idx.numel()) / float(seq_len),
        )

    # Mode 2: no_anchor baseline (local causal windows only, truncated/expanded cleanly).
    if mode == "no_anchor":
        raw_win = _build_causal_windows(seq_len, s_clean, window_size)
        win_idx = _fit_windows_to_budget(
            seq_len=seq_len,
            decision_indices=s_clean,
            window_indices=raw_win,
            budget=target_budget,
            expand_if_short=True,
        )
        active_idx = torch.unique(torch.cat([s_clean, win_idx]), sorted=True)
        mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
        mask[active_idx] = True
        return ActiveSetResult(
            decision_indices=s_clean,
            window_indices=win_idx,
            anchor_indices=empty,
            active_indices=active_idx,
            active_mask=mask,
            active_ratio=float(active_idx.numel()) / float(seq_len),
        )

    # Modes 3 & 4: `cdwb` (windows + anchors) and `window_zero` (S + anchors only).
    has_attn_source = (attn_weights is not None and len(attn_weights) > 0) or (mass_query_fn is not None)
    if mode == "window_zero":
        win_idx = s_clean.clone()
    else:
        raw_win = _build_causal_windows(seq_len, s_clean, window_size)
        if has_attn_source:
            # Ensure windows do not completely starve the anchor budget when W is large.
            max_win_budget = target_budget
            if raw_win.numel() >= target_budget and target_budget > s_clean.numel():
                max_win_budget = max(int(s_clean.numel()), int(math.floor(0.6 * target_budget)))
            win_idx = _fit_windows_to_budget(
                seq_len=seq_len,
                decision_indices=s_clean,
                window_indices=raw_win,
                budget=max_win_budget,
                expand_if_short=False,
            )
        else:
            win_idx = _fit_windows_to_budget(
                seq_len=seq_len,
                decision_indices=s_clean,
                window_indices=raw_win,
                budget=target_budget,
                expand_if_short=False,
            )

    anchor_budget = max(0, target_budget - int(win_idx.numel()))
    anchor_idx = empty

    if anchor_budget > 0:
        occupied = torch.zeros(seq_len, dtype=torch.bool, device=device)
        occupied[win_idx] = True

        if has_attn_source and s_clean.numel() > 0:
            if mass_query_fn is not None:
                norm_layers: list[torch.Tensor] = []
                attn_device = device
                layer_w = torch.empty(0, dtype=torch.float32, device=device)
                compact_map: Optional[dict[int, int]] = None
                effective_hops = max(1, int(num_hops))
            else:
                assert attn_weights is not None
                norm_layers = [_normalize_attn_tensor(a, seq_len) for a in attn_weights]
                attn_device = norm_layers[0].device
                layer_w = _reverse_depth_weights(len(norm_layers), depth_power, attn_device)

                # Determine whether attn_weights is full [H, T, T] or compact [H, |Q|, T].
                q_dim = norm_layers[0].shape[1]
                compact_map = None
                if q_dim != seq_len:
                    if query_indices is not None:
                        q_toks = query_indices.detach().cpu().tolist()
                        if len(q_toks) != q_dim:
                            raise ValueError(
                                f"query_indices length {len(q_toks)} != attn query dim {q_dim}"
                            )
                        compact_map = {int(tok): r for r, tok in enumerate(q_toks)}
                    elif q_dim == int(s_clean.numel()):
                        compact_map = {int(tok): r for r, tok in enumerate(s_clean.detach().cpu().tolist())}
                    else:
                        raise ValueError(
                            f"Compact attn_weights has query dim {q_dim} != seq_len ({seq_len}) "
                            f"and != len(decision_indices) ({int(s_clean.numel())}); pass query_indices."
                        )

                hops = max(1, int(num_hops))
                # Check if multi-hop queries can be evaluated (full attn or attn_query_fn provided).
                can_multihop = (compact_map is None) or (attn_query_fn is not None)
                effective_hops = hops if can_multihop else 1

            # Allocate anchor budget across hops (split evenly, giving remainder to earlier hops).
            hop_budgets = []
            rem_b = anchor_budget
            for h_idx in range(effective_hops):
                slots_left = effective_hops - h_idx
                hb = int(math.ceil(rem_b / slots_left)) if rem_b > 0 else 0
                hop_budgets.append(hb)
                rem_b -= hb

            collected_anchors: list[torch.Tensor] = []
            cur_queries = s_clean
            cur_q_weights: Optional[torch.Tensor] = None
            cur_pl_weights: Optional[torch.Tensor] = None
            cur_layers = norm_layers
            cur_compact_map = compact_map
            occupied_attn = occupied.to(device=attn_device)
            cached_hop1_mass: Optional[torch.Tensor] = None

            for hop_i, hb in enumerate(hop_budgets):
                if hb <= 0 or cur_queries.numel() == 0:
                    break

                if mass_query_fn is not None:
                    mass, per_layer_mass = mass_query_fn(cur_queries, cur_q_weights, cur_pl_weights)
                    if mass is not None:
                        mass = mass.to(device=attn_device, dtype=torch.float32)
                    if per_layer_mass is not None:
                        per_layer_mass = per_layer_mass.to(device=attn_device, dtype=torch.float32)
                else:
                    if hop_i > 0 and compact_map is not None and attn_query_fn is not None:
                        raw_hop = attn_query_fn(cur_queries)
                        cur_layers = [_normalize_attn_tensor(a, seq_len) for a in raw_hop]
                        cur_compact_map = {
                            int(tok): r for r, tok in enumerate(cur_queries.detach().cpu().tolist())
                        }

                    mass, per_layer_mass = _score_incoming_attention(
                        attn_layers=cur_layers,
                        layer_weights=layer_w,
                        query_tokens=cur_queries,
                        query_weights=cur_q_weights,
                        seq_len=seq_len,
                        compact_query_map=cur_compact_map,
                        per_layer_query_weights=cur_pl_weights,
                    )
                if mass is None or per_layer_mass is None:
                    break
                if hop_i == 0:
                    cached_hop1_mass = mass

                # Restrict to causal predecessors of current queries that are not yet occupied.
                max_q = int(cur_queries.max().item())
                eligible = ~occupied_attn
                if max_q + 1 < seq_len:
                    eligible = eligible.clone()
                    eligible[max_q + 1 :] = False

                num_elig = int(eligible.sum().item())
                if num_elig == 0:
                    break

                k_pick = min(hb, num_elig)
                masked_mass = torch.where(
                    eligible, mass, torch.full_like(mass, -1.0)
                )
                top_vals, top_idx = torch.topk(masked_mass, k=k_pick, largest=True, sorted=True)
                # Keep only strictly positive mass when available; otherwise fill remaining budget.
                pos_mask = top_vals > 0
                if pos_mask.any():
                    picked = top_idx[pos_mask]
                    picked_vals = top_vals[pos_mask]
                else:
                    picked = top_idx
                    picked_vals = torch.ones_like(top_vals)

                collected_anchors.append(picked.to(device=device, dtype=torch.long))
                occupied_attn[picked] = True
                cur_queries = picked.to(device=device, dtype=torch.long)
                cur_q_weights = picked_vals

                # Reverse-mode layer-causal contraction for next hop: mass arriving at picked
                # anchor q in upper layers r > ell propagates to q's attention at lower layer ell.
                # If no upper-layer mass exists (or L <= 1), layer-causal propagation has terminated:
                # stop multi-hop expansion instead of dropping layer constraints, and let unused
                # anchor budget backfill from valid Hop-1 mass below.
                num_l = per_layer_mass.shape[0]
                if num_l <= 1:
                    break
                picked_pl = per_layer_mass[:, picked]  # [L, |picked|]
                cum_upper = torch.zeros_like(picked_pl)
                for ell in range(num_l - 1):
                    cum_upper[ell] = picked_pl[ell + 1 :].sum(dim=0)
                tot_upper = float(cum_upper.sum().item())
                if tot_upper <= 0.0:
                    break
                cur_pl_weights = cum_upper / tot_upper

            # If early hops left unused anchor budget (e.g., few positive Hop-2 keys), backfill from Hop 1.
            if collected_anchors:
                anchor_idx = torch.unique(torch.cat(collected_anchors), sorted=True)
            still_needed = anchor_budget - int(anchor_idx.numel())
            if still_needed > 0:
                if cached_hop1_mass is not None:
                    hop1_mass: Optional[torch.Tensor] = cached_hop1_mass
                elif mass_query_fn is not None:
                    hop1_mass, _ = mass_query_fn(s_clean, None, None)
                    hop1_mass = hop1_mass.to(device=attn_device, dtype=torch.float32)
                else:
                    hop1_mass, _ = _score_incoming_attention(
                        attn_layers=norm_layers,
                        layer_weights=layer_w,
                        query_tokens=s_clean,
                        query_weights=None,
                        seq_len=seq_len,
                        compact_query_map=compact_map,
                    )
                if hop1_mass is not None:
                    max_s = int(s_clean.max().item())
                    eligible = ~occupied_attn
                    if max_s + 1 < seq_len:
                        eligible = eligible.clone()
                        eligible[max_s + 1 :] = False
                    num_elig = int(eligible.sum().item())
                    if num_elig > 0:
                        k_fill = min(still_needed, num_elig)
                        masked_mass = torch.where(
                            eligible, hop1_mass, torch.full_like(hop1_mass, -1.0)
                        )
                        extra = torch.topk(masked_mass, k=k_fill, largest=True, sorted=False).indices
                        anchor_idx = torch.unique(
                            torch.cat([anchor_idx, extra.to(device=device, dtype=torch.long)]),
                            sorted=True,
                        )
        elif prompt_end > 0:
            # Fallback when attention weights are unavailable: anchor on prompt prefix [0, prompt_end).
            p_end = min(seq_len, int(prompt_end))
            p_cand = torch.arange(p_end, dtype=torch.long, device=device)
            p_cand = p_cand[~occupied[p_cand]]
            if p_cand.numel() > 0:
                anchor_idx = p_cand[:anchor_budget]

    active_idx = torch.unique(torch.cat([s_clean, win_idx, anchor_idx]), sorted=True)
    mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
    mask[active_idx] = True

    return ActiveSetResult(
        decision_indices=s_clean,
        window_indices=win_idx,
        anchor_indices=anchor_idx,
        active_indices=active_idx,
        active_mask=mask,
        active_ratio=float(active_idx.numel()) / float(seq_len),
    )


def _solve_monotone_prefix_budget(
    scores_lc: torch.Tensor,
    total_slots: int,
) -> torch.Tensor:
    """Upper-concave-hull greedy heuristic for monotone prefix lengths `end[c] in [0, L]`.

    Given `scores_lc` of shape `[L, C]` (non-negative marginal value of activating candidate `c`
    at layers `0..L-1`), selects integer prefix lengths `end[c] in {0, ..., L}` with
    `sum_c end[c] <= total_slots` to approximately maximize
    `sum_{c} sum_{l < end[c]} scores_lc[l, c]`.

    Note: Because prefix lengths are discrete and segments can span multiple layers, this
    slope-ordered concave-hull allocator is a fast `O(L^2 * C + (L * C) log(L * C))` heuristic
    (not guaranteed integer-optimal on arbitrary non-concave score profiles), while strictly
    enforcing the budget constraint and monotone prefix structure.
    """
    import numpy as np

    num_layers, num_cand = scores_lc.shape
    if total_slots <= 0 or num_layers == 0 or num_cand == 0:
        return torch.zeros(num_cand, dtype=torch.long, device=scores_lc.device)

    sc_cpu = scores_lc.detach().to(device="cpu", dtype=torch.float64)
    psum = torch.cat([torch.zeros((1, num_cand), dtype=torch.float64), sc_cpu.cumsum(dim=0)], dim=0)  # [L+1, C]

    cur = torch.zeros(num_cand, dtype=torch.long)
    ar_c = torch.arange(num_cand, dtype=torch.long)
    all_slopes: list[torch.Tensor] = []
    all_cands: list[torch.Tensor] = []
    all_nexts: list[torch.Tensor] = []
    all_costs: list[torch.Tensor] = []

    for _ in range(num_layers):
        active_mask = cur < num_layers
        if not bool(active_mask.any().item()):
            break
        act_c = ar_c[active_mask]
        act_cur = cur[active_mask]
        base_val = psum[act_cur, act_c]  # [A]

        best_rate = torch.full((act_c.numel(),), -1.0, dtype=torch.float64)
        best_next = act_cur.clone()
        for k in range(1, num_layers + 1):
            valid = k > act_cur
            if not bool(valid.any().item()):
                continue
            cost = (k - act_cur).to(dtype=torch.float64).clamp(min=1.0)
            rate = torch.where(valid, (psum[k, act_c] - base_val) / cost, torch.full_like(best_rate, -2.0))
            better = rate > best_rate
            best_rate = torch.where(better, rate, best_rate)
            best_next = torch.where(better, torch.full_like(best_next, k), best_next)

        costs = best_next - act_cur
        all_slopes.append(best_rate)
        all_cands.append(act_c)
        all_nexts.append(best_next)
        all_costs.append(costs)
        cur[act_c] = best_next

    if not all_slopes:
        return torch.zeros(num_cand, dtype=torch.long, device=scores_lc.device)

    slopes_cat = torch.cat(all_slopes)
    cands_cat = torch.cat(all_cands)
    nexts_cat = torch.cat(all_nexts)
    costs_cat = torch.cat(all_costs)

    order = np.lexsort((nexts_cat.numpy(), -slopes_cat.numpy()))
    order_t = torch.from_numpy(order)
    cands_s = cands_cat[order_t]
    nexts_s = nexts_cat[order_t]
    costs_s = costs_cat[order_t]

    cum_costs = costs_s.cumsum(dim=0)
    n_fit = int(torch.searchsorted(cum_costs, torch.tensor(total_slots, dtype=torch.long), right=True).item())

    end_layer = torch.zeros(num_cand, dtype=torch.long)
    if n_fit > 0:
        end_layer.scatter_reduce_(0, cands_s[:n_fit], nexts_s[:n_fit], reduce="amax", include_self=True)

    used = int(end_layer.sum().item())
    rem = int(total_slots) - used
    if rem > 0 and n_fit < costs_s.numel():
        c_arr = cands_s[n_fit:].tolist()
        n_arr = nexts_s[n_fit:].tolist()
        k_arr = costs_s[n_fit:].tolist()
        end_list = end_layer.tolist()
        for ci, ni, ki in zip(c_arr, n_arr, k_arr):
            if rem <= 0:
                break
            cur_e = end_list[ci]
            if ni > cur_e and (ni - cur_e) == ki and ki <= rem:
                end_list[ci] = ni
                rem -= ki
        if rem > 0:
            rem_cand = [ci for ci in range(num_cand) if end_list[ci] < num_layers]
            rem_cand.sort(key=lambda ci: float(sc_cpu[end_list[ci], ci].item()), reverse=True)
            for ci in rem_cand:
                if rem <= 0:
                    break
                end_list[ci] += 1
                rem -= 1
        end_layer = torch.tensor(end_list, dtype=torch.long)

    return end_layer.to(device=scores_lc.device)


def build_nested_causal_cone(
    per_layer_prob: torch.Tensor,
    decision_indices: torch.Tensor,
    target_ratio: float,
    layer_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build Top-Down Nested Causal Cone masks `U_l` (`[L, T]` bool) satisfying:
        S ⊆ U_{L-1} ⊆ U_{L-2} ⊆ ... ⊆ U_0
    with exact mean budget `mean_l(|U_l| / T) == round(target_ratio * T) / T` (when enough
    causal candidates `<= max(S)` exist).

    Sufficient structural gradient-isolation guarantee:
      In a Pre-LN Transformer `h_{l+1} = h_l + Attn_l + MLP_l` with loss supported on `S`
      and attention K/V detached outside `U_l`, the top-down nesting condition
      `S ⊆ U_{L-1} ⊆ ... ⊆ U_0` is sufficient to guarantee `dL/dh_l[U_l^c] == 0` structurally
      at every layer `l`. Top layers stay compact around `S`, freeing active-token budget for
      lower layers where multi-layer attention paths widen.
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
    eligible = torch.ones(seq_len, dtype=torch.bool, device=device)
    eligible[s_clean] = False
    if max_s + 1 < seq_len:
        eligible[max_s + 1 :] = False
    cand_idx = eligible.nonzero(as_tuple=False).squeeze(-1)
    if cand_idx.numel() == 0:
        return masks

    lw = (
        layer_weights.to(device=device, dtype=torch.float32).view(num_layers, 1)
        if layer_weights is not None
        else torch.full((num_layers, 1), 1.0 / max(1, num_layers), dtype=torch.float32, device=device)
    )
    weighted = (per_layer_prob.to(device=device, dtype=torch.float32) * lw)[:, cand_idx]  # [L, C]
    end_layer = _solve_monotone_prefix_budget(weighted, rem_slots)  # [C]
    layer_idx = torch.arange(num_layers, device=device).unsqueeze(1)  # [L, 1]
    masks[:, cand_idx] = layer_idx < end_layer.unsqueeze(0)
    return masks


def select_stopgrad_mask(
    seq_len: int,
    pos_s: torch.Tensor,
    *,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Prefix stop-gradient active mask `U = S` (zero extra context tokens, zero selection pass)."""
    target_dev = device if device is not None else pos_s.device
    s_raw = pos_s.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    s_cpu = torch.unique(s_raw[(s_raw >= 0) & (s_raw < seq_len)], sorted=True)
    mask = torch.zeros(seq_len, dtype=torch.bool)
    mask[s_cpu] = True
    return mask.to(device=target_dev)


def select_local_window_mask(
    seq_len: int,
    pos_s: torch.Tensor,
    *,
    target_ratio: float,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Deterministic causal recency/local-window active mask `U >= S` with `|U| = round(target_ratio * T)`.

    Keeps all supervised positions `S` plus the most recent causal non-`S` context positions
    (`t <= max(S)`) immediately preceding the supervised region (zero selection pass).
    """
    target_dev = device if device is not None else pos_s.device
    s_raw = pos_s.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    s_cpu = torch.unique(s_raw[(s_raw >= 0) & (s_raw < seq_len)], sorted=True)
    target_budget = max(int(s_cpu.numel()), min(seq_len, int(round(float(target_ratio) * seq_len))))
    mask = torch.zeros(seq_len, dtype=torch.bool)
    mask[s_cpu] = True

    eligible = torch.ones(seq_len, dtype=torch.bool)
    eligible[s_cpu] = False
    if s_cpu.numel() > 0:
        max_s = int(s_cpu[-1].item())
        if max_s + 1 < seq_len:
            eligible[max_s + 1 :] = False

    cand = eligible.nonzero(as_tuple=False).reshape(-1)
    rem_budget = max(0, target_budget - int(s_cpu.numel()))
    if rem_budget > 0 and cand.numel() > 0:
        k_pick = min(rem_budget, int(cand.numel()))
        mask[cand[-k_pick:]] = True
    return mask.to(device=target_dev)


def select_head_tail_window_mask(
    seq_len: int,
    pos_s: torch.Tensor,
    *,
    target_ratio: float,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Deterministic 50/50 head+tail causal window active mask `U >= S` with `|U| = round(target_ratio * T)`.

    Keeps all supervised positions `S` plus an even split of the earliest causal context positions
    (prompt head / problem statement) and most recent causal context positions (recency tail),
    with zero attention-harvesting pass.
    """
    target_dev = device if device is not None else pos_s.device
    s_raw = pos_s.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    s_cpu = torch.unique(s_raw[(s_raw >= 0) & (s_raw < seq_len)], sorted=True)
    target_budget = max(int(s_cpu.numel()), min(seq_len, int(round(float(target_ratio) * seq_len))))
    mask = torch.zeros(seq_len, dtype=torch.bool)
    mask[s_cpu] = True

    eligible = torch.ones(seq_len, dtype=torch.bool)
    eligible[s_cpu] = False
    if s_cpu.numel() > 0:
        max_s = int(s_cpu[-1].item())
        if max_s + 1 < seq_len:
            eligible[max_s + 1 :] = False

    cand = eligible.nonzero(as_tuple=False).reshape(-1)
    rem_budget = max(0, target_budget - int(s_cpu.numel()))
    n_cand = int(cand.numel())
    if rem_budget > 0 and n_cand > 0:
        if rem_budget >= n_cand:
            mask[cand] = True
        else:
            k_head = rem_budget // 2
            k_tail = rem_budget - k_head
            if k_head > 0:
                mask[cand[:k_head]] = True
            if k_tail > 0:
                mask[cand[-k_tail:]] = True
    return mask.to(device=target_dev)
