"""Gradient-fidelity, attention-leak, propagation-gain, and NSR diagnostics for CDWB.

Implements:
- `compute_grad_fidelity`: global and per-layer gradient cosine similarity & relative L2 error
  (CPU-dict version; see `cdwb.gradstats.grad_fidelity_on_device` for the on-device version).
- `compute_adjoint_weighted_leak`: adjoint-weighted tail attention leak ε̃_l from attention
  tensors; `compute_adjoint_weighted_leak_from_tail_mass`: the same quantity from the streaming
  `[H, |U|]` tail mass (`cdwb.hooks.extract_inactive_attention_mass`).
- `compute_max_attention_leak` / `compute_max_attention_leak_from_tail_mass`: worst-case
  max_{i in U, h} tail attention leak for comparison.
- `head_sensitivity_weight_norm_proxy`: weight-norm proxy for per-head sensitivity constants C_{l,h}.
- `estimate_propagation_gain`: Rademacher VJP probe giving a lower bound on the Pre-LN
  restricted propagation gain Γ_{l -> m}.
- `compute_rlvr_nsr_crossover`: RLVR batch NSR and compute-normalized MSE dominance criterion
  from a relative bias of the mean gradient; `compute_mean_level_mse_ratio`: the same criterion
  from mean-level quantities directly (preferred; pairs with `cdwb.gradstats`).
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import torch

_LAYER_IDX_PATTERN = re.compile(r"(?:^|\.)(?:layers|h|blocks|layer)\.(\d+)(?:\.|$)")


def _parse_layer_index(param_name: str) -> Optional[int]:
    """Extract integer Transformer layer index from common HuggingFace/PyTorch param names."""
    match = _LAYER_IDX_PATTERN.search(param_name)
    if match is None:
        return None
    return int(match.group(1))


def _finalize_fidelity(dot: float, ex_sq: float, ap_sq: float, diff_sq: float) -> dict[str, float]:
    """Turn accumulated <g, ĝ>, ||g||², ||ĝ||², ||g - ĝ||² into cosine / rel-L2 / norms.

    Conventions for degenerate cases:
    - Any non-finite accumulator (NaN or inf) -> cosine=nan, rel_l2=nan (never masked as 1/0).
    - Both zero -> cosine 1, rel_l2 0.
    - Exact zero only -> cosine 0, rel_l2 inf.
    - Approx zero only -> cosine 0, rel_l2 = ||g - ĝ|| / ||g|| (= 1).
    """
    if not (
        math.isfinite(dot)
        and math.isfinite(ex_sq)
        and math.isfinite(ap_sq)
        and math.isfinite(diff_sq)
    ):
        def _safe_norm(sq: float) -> float:
            if math.isnan(sq) or sq < 0.0:
                return float("nan")
            return float(math.sqrt(sq))

        return {
            "cosine": float("nan"),
            "rel_l2": float("nan"),
            "exact_norm": _safe_norm(ex_sq),
            "approx_norm": _safe_norm(ap_sq),
            "diff_norm": _safe_norm(diff_sq),
        }

    ex_n = math.sqrt(max(0.0, ex_sq))
    ap_n = math.sqrt(max(0.0, ap_sq))
    diff_n = math.sqrt(max(0.0, diff_sq))
    if ex_n == 0.0 and ap_n == 0.0:
        cos = 1.0
        rel = 0.0
    elif ex_n == 0.0 or ap_n == 0.0:
        cos = 0.0
        rel = float("inf") if ex_n == 0.0 else diff_n / ex_n
    else:
        cos = max(-1.0, min(1.0, dot / (ex_n * ap_n)))
        rel = diff_n / ex_n
    return {
        "cosine": float(cos),
        "rel_l2": float(rel),
        "exact_norm": float(ex_n),
        "approx_norm": float(ap_n),
        "diff_norm": float(diff_n),
    }


def compute_grad_fidelity(
    exact_grads: Mapping[str, Optional[torch.Tensor]],
    approx_grads: Mapping[str, Optional[torch.Tensor]],
) -> dict[str, Any]:
    """Compare exact full-BP parameter gradients against CDWB approximate gradients.

    Computes global and per-layer cosine similarity and relative L2 error in float64
    without concatenating full parameter vectors.

    Args:
        exact_grads: Mapping from parameter name to exact gradient tensor.
        approx_grads: Mapping from parameter name to approximate gradient tensor.

    Returns:
        Dict with keys:
          - `cosine`: global cosine similarity in [-1, 1].
          - `rel_l2`: global relative L2 error ||g - g_hat||_2 / ||g||_2.
          - `exact_norm`, `approx_norm`, `diff_norm`: global L2 norms.
          - `per_layer`: dict[int, dict[str, float]] with per-layer `cosine`, `rel_l2`,
            `exact_norm`, and `approx_norm`.
    """
    global_dot = 0.0
    global_exact_sq = 0.0
    global_approx_sq = 0.0
    global_diff_sq = 0.0

    # Per-layer accumulators: layer_idx -> [dot, exact_sq, approx_sq, diff_sq]
    layer_acc: dict[int, list[float]] = {}

    all_names = list(exact_grads.keys())
    for name in approx_grads.keys():
        if name not in exact_grads:
            all_names.append(name)

    for name in all_names:
        g_ex = exact_grads.get(name)
        g_ap = approx_grads.get(name)
        if g_ex is None and g_ap is None:
            continue

        if g_ex is None:
            g_ap_f = g_ap.detach().to(dtype=torch.float64)
            g_ex_f = torch.zeros_like(g_ap_f)
        elif g_ap is None:
            g_ex_f = g_ex.detach().to(dtype=torch.float64)
            g_ap_f = torch.zeros_like(g_ex_f)
        else:
            g_ex_f = g_ex.detach().to(dtype=torch.float64)
            g_ap_f = g_ap.detach().to(device=g_ex_f.device, dtype=torch.float64)

        dot = float((g_ex_f * g_ap_f).sum().item())
        ex_sq = float((g_ex_f * g_ex_f).sum().item())
        ap_sq = float((g_ap_f * g_ap_f).sum().item())
        diff = g_ex_f - g_ap_f
        diff_sq = float((diff * diff).sum().item())

        global_dot += dot
        global_exact_sq += ex_sq
        global_approx_sq += ap_sq
        global_diff_sq += diff_sq

        layer_idx = _parse_layer_index(name)
        if layer_idx is not None:
            acc = layer_acc.setdefault(layer_idx, [0.0, 0.0, 0.0, 0.0])
            acc[0] += dot
            acc[1] += ex_sq
            acc[2] += ap_sq
            acc[3] += diff_sq

    global_stats = _finalize_fidelity(global_dot, global_exact_sq, global_approx_sq, global_diff_sq)
    per_layer = {
        idx: _finalize_fidelity(*layer_acc[idx])
        for idx in sorted(layer_acc.keys())
    }

    return {
        **global_stats,
        "per_layer": per_layer,
    }


def _extract_active_tail_mass(
    attn: torch.Tensor,
    active_mask: torch.Tensor,
) -> torch.Tensor:
    """Return per-(head, active-query) attention mass routed to inactive keys U^c: shape [H, |U|]."""
    mask_1d = active_mask.squeeze(0) if active_mask.ndim == 2 and active_mask.shape[0] == 1 else active_mask
    if mask_1d.ndim != 1:
        raise ValueError(f"active_mask must be 1D [T] or [1, T], got {tuple(active_mask.shape)}")
    mask_1d = mask_1d.to(dtype=torch.bool)
    seq_len = int(mask_1d.shape[0])

    if attn.ndim == 4:
        if attn.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for 4D attention, got {tuple(attn.shape)}")
        attn_3d = attn.squeeze(0)
    elif attn.ndim == 3:
        attn_3d = attn
    else:
        raise ValueError(f"Expected 3D [H, Q, T] or 4D [1, H, Q, T] attn, got {tuple(attn.shape)}")

    if attn_3d.shape[-1] != seq_len:
        raise ValueError(
            f"Attention key dim {attn_3d.shape[-1]} != active_mask length {seq_len}"
        )

    device = attn_3d.device
    mask_dev = mask_1d.to(device=device)
    active_idx = mask_dev.nonzero(as_tuple=False).squeeze(-1)
    inactive_mask = ~mask_dev
    num_active = int(active_idx.numel())

    if num_active == 0 or not inactive_mask.any():
        return torch.zeros((attn_3d.shape[0], num_active), dtype=torch.float32, device=device)

    q_dim = attn_3d.shape[1]
    if q_dim == seq_len:
        attn_u = attn_3d[:, active_idx, :]
    elif q_dim == num_active:
        attn_u = attn_3d
    else:
        raise ValueError(
            f"Attention query dim {q_dim} must match seq_len ({seq_len}) or |U| ({num_active})"
        )

    return attn_u[:, :, inactive_mask].detach().float().sum(dim=-1)


def _leak_from_tail_mass_single(
    tail_mass: torch.Tensor,
    ell: int,
    hidden_grads: Mapping[int, torch.Tensor],
    seq_len: int,
    active_idx: torch.Tensor,
    head_sensitivities: Optional[Sequence[Optional[torch.Tensor]]],
) -> float:
    """ε̃_l for one layer from its `[H, |U|]` tail mass (shared core of both leak entry points)."""
    num_active = int(active_idx.numel())
    num_heads = tail_mass.shape[0]
    device = tail_mass.device

    if num_active == 0 or num_heads == 0:
        return 0.0

    # Head sensitivity weights C_{l,h}.
    c_h: Optional[torch.Tensor] = None
    if head_sensitivities is not None and ell < len(head_sensitivities):
        c_h = head_sensitivities[ell]
    if c_h is None:
        c_vec = torch.ones(num_heads, dtype=torch.float32, device=device)
    else:
        c_vec = c_h.detach().to(device=device, dtype=torch.float32).reshape(-1).clamp(min=0.0)
        if c_vec.numel() != num_heads:
            raise ValueError(
                f"head_sensitivities[{ell}] has {c_vec.numel()} entries, expected {num_heads}"
            )

    # Active token adjoint norms ||ĝ_i^{(l)}||_2.
    g_tensor = hidden_grads.get(ell)
    if g_tensor is None:
        g_norms = torch.ones(num_active, dtype=torch.float32, device=device)
    else:
        g_det = g_tensor.detach().to(device=device, dtype=torch.float32)
        if g_det.ndim == 3:
            if g_det.shape[0] != 1:
                raise ValueError(
                    f"Expected batch size 1 for hidden_grads[{ell}], got {tuple(g_det.shape)}"
                )
            g_det = g_det.squeeze(0)
        if g_det.shape[0] == seq_len:
            g_u = g_det[active_idx.to(device=device)]
        elif g_det.shape[0] == num_active:
            g_u = g_det
        else:
            raise ValueError(
                f"hidden_grads[{ell}] length {g_det.shape[0]} != seq_len ({seq_len}) "
                f"and != |U| ({num_active})"
            )
        g_norms = g_u.norm(dim=-1)

    denom = float((c_vec.sum() * g_norms.sum()).item())
    if denom <= 0.0:
        return 0.0

    numer = float((c_vec[:, None] * g_norms[None, :] * tail_mass).sum().item())
    return max(0.0, min(1.0, numer / denom))


def _squeeze_active_mask(active_mask: torch.Tensor) -> torch.Tensor:
    mask_1d = active_mask.squeeze(0) if active_mask.ndim == 2 and active_mask.shape[0] == 1 else active_mask
    return mask_1d.to(dtype=torch.bool)


def compute_adjoint_weighted_leak(
    attn_weights: Sequence[torch.Tensor],
    hidden_grads: Mapping[int, torch.Tensor],
    active_mask: torch.Tensor,
    head_sensitivities: Optional[Sequence[Optional[torch.Tensor]]] = None,
) -> list[float]:
    """Compute the adjoint-weighted tail attention leak ε̃_l per layer.

    Implements:
        ε̃_l = (Σ_{i in U, h} C_{l,h} ||ĝ_i^{(l)}||_2 Σ_{j in U^c} A_{ij}^{(l,h)})
              / ((Σ_h C_{l,h}) Σ_{i in U} ||ĝ_i^{(l)}||_2)

    Handles both `[H, T, T]` (or `[1, H, T, T]`) and compact `[H, |U|, T]` attention tensors.
    This entry point needs per-head attention rows for every layer in memory at once
    (`L * H * |U| * T` floats); at real-model scale use
    `cdwb.hooks.extract_inactive_attention_mass` +
    `compute_adjoint_weighted_leak_from_tail_mass`, which returns the same numbers.
    About `head_sensitivities` (C_{l,h}): ideally C_{l,h} is the Lipschitz-type sensitivity of
    head h of layer l (bounding how strongly a perturbation of that head's attention-weighted
    values moves the layer output via the O/V circuit). The default (`None`) uses C_{l,h} = 1
    for every head, turning ε̃_l into a descriptive adjoint-norm-weighted average of the tail
    mass over heads under uniform head weighting. `head_sensitivity_weight_norm_proxy(model)`
    provides a cheap weight-norm proxy (also NOT an exact Lipschitz constant).

    When `hidden_grads` has no entry for a layer, adjoint norms default to 1 (unweighted).

    Args:
        attn_weights: Sequence of L per-layer attention tensors.
        hidden_grads: Mapping from layer index l -> hidden gradient tensor `[T, d]`, `[1, T, d]`,
            or `[|U|, d]` (d may be 1 when per-token norms were recorded with
            `CDWBContext(hidden_grad_reduce="token_norm")`).
        active_mask: 1D bool mask `[T]` (or `[1, T]`) indicating active set U.
        head_sensitivities: Optional sequence of per-layer head sensitivity vectors `C_{l,h}` of
            shape `[H]`. Defaults to uniform `1.0` across heads (see note above).

    Returns:
        List of L floats containing ε̃_l ∈ [0, 1] for each layer l = 0..L-1.
    """
    mask_1d = _squeeze_active_mask(active_mask)
    seq_len = int(mask_1d.shape[0])
    active_idx_cpu = mask_1d.nonzero(as_tuple=False).squeeze(-1)

    leaks: list[float] = []
    for ell, attn in enumerate(attn_weights):
        tail_mass = _extract_active_tail_mass(attn, mask_1d)  # [H, |U|]
        leaks.append(
            _leak_from_tail_mass_single(
                tail_mass, ell, hidden_grads, seq_len, active_idx_cpu, head_sensitivities
            )
        )
    return leaks


def _check_tail_mass(tail: torch.Tensor, ell: int, num_active: int) -> torch.Tensor:
    if tail.ndim == 3 and tail.shape[0] == 1:
        tail = tail.squeeze(0)
    if tail.ndim != 2:
        raise ValueError(
            f"tail_mass[{ell}] must have shape [H, |U|] (or [1, H, |U|]), got {tuple(tail.shape)}"
        )
    if tail.shape[1] != num_active:
        raise ValueError(
            f"tail_mass[{ell}] has {tail.shape[1]} query columns but the active set has "
            f"{num_active} tokens; tail mass must be computed for exactly the active queries "
            "in ascending position order."
        )
    return tail.detach().float()


def compute_adjoint_weighted_leak_from_tail_mass(
    tail_mass: Sequence[torch.Tensor],
    hidden_grads: Mapping[int, torch.Tensor],
    active_mask: torch.Tensor,
    head_sensitivities: Optional[Sequence[Optional[torch.Tensor]]] = None,
) -> list[float]:
    """Adjoint-weighted leak ε̃_l per layer from PRECOMPUTED tail mass (streaming-friendly).

    Same definition, conventions and return value as `compute_adjoint_weighted_leak`; the only
    difference is the input: instead of attention tensors, pass for each layer the `[H, |U|]`
    attention mass that each ACTIVE query (ascending position order) puts on inactive keys,
        tail_mass[l][h, r] = Σ_{j in U^c} A^{(l,h)}_{u_r, j},
    as returned by `cdwb.hooks.extract_inactive_attention_mass(model, input_ids, active_mask)`.
    Given the tail mass that `compute_adjoint_weighted_leak` derives internally from attention
    tensors, the result is identical (both call the same core routine).

    `head_sensitivities=None` means uniform C_{l,h} = 1 (descriptive uniform head weighting,
    not an exact Lipschitz sensitivity constant); see `compute_adjoint_weighted_leak`.

    Args:
        tail_mass: Sequence of L float tensors `[H, |U|]` (or `[1, H, |U|]`).
        hidden_grads: Mapping layer index -> `[T, d]`, `[1, T, d]` or `[|U|, d]` hidden gradients
            (d may be 1 for recorded per-token norms).
        active_mask: 1D bool mask `[T]` (or `[1, T]`).
        head_sensitivities: Optional per-layer `[H]` vectors C_{l,h} (default uniform, see note).

    Returns:
        List of L floats ε̃_l ∈ [0, 1].
    """
    mask_1d = _squeeze_active_mask(active_mask)
    seq_len = int(mask_1d.shape[0])
    active_idx_cpu = mask_1d.nonzero(as_tuple=False).squeeze(-1)
    num_active = int(active_idx_cpu.numel())

    leaks: list[float] = []
    for ell, tail in enumerate(tail_mass):
        tail_2d = _check_tail_mass(tail, ell, num_active)
        leaks.append(
            _leak_from_tail_mass_single(
                tail_2d, ell, hidden_grads, seq_len, active_idx_cpu, head_sensitivities
            )
        )
    return leaks


def compute_max_attention_leak(
    attn_weights: Sequence[torch.Tensor],
    active_mask: torch.Tensor,
) -> list[float]:
    """Compute the naive unweighted worst-case tail attention leak max_{i in U, h} Σ_{j in U^c} A_{ij}."""
    mask_1d = _squeeze_active_mask(active_mask)

    max_leaks: list[float] = []
    for attn in attn_weights:
        tail_mass = _extract_active_tail_mass(attn, mask_1d)
        if tail_mass.numel() == 0:
            max_leaks.append(0.0)
        else:
            max_leaks.append(float(tail_mass.max().item()))
    return max_leaks


def compute_max_attention_leak_from_tail_mass(
    tail_mass: Sequence[torch.Tensor],
    active_mask: torch.Tensor,
) -> list[float]:
    """`compute_max_attention_leak` from precomputed `[H, |U|]` tail mass (see the `_from_tail_mass` leak)."""
    mask_1d = _squeeze_active_mask(active_mask)
    num_active = int(mask_1d.sum().item())
    max_leaks: list[float] = []
    for ell, tail in enumerate(tail_mass):
        tail_2d = _check_tail_mass(tail, ell, num_active)
        max_leaks.append(float(tail_2d.max().item()) if tail_2d.numel() > 0 else 0.0)
    return max_leaks


def head_sensitivity_weight_norm_proxy(model: torch.nn.Module) -> list[torch.Tensor]:
    """Weight-norm proxy for per-head attention sensitivities C_{l,h} (descriptive proxy, not an exact Lipschitz constant).

    For every decoder layer l and query head h it returns
        C̃_{l,h} = ||W_O^{(l)}[:, head h block]||_2 * ||W_V^{(l)}[kv-head g(h) block, :]||_2,
    the product of the spectral (operator 2-) norms of the slice of the output projection that
    reads head h and of the value projection that feeds it. With grouped-query attention the
    value projection has `H_kv` heads shared by `H / H_kv` query heads each, and
    `g(h) = h // (H / H_kv)` (HF `repeat_kv` = repeat-interleave).

    Why it is only a proxy: it upper-bounds the linear O∘V map of head h acting on the
    post-LayerNorm stream (`||W_O,h W_V,g|| <= ||W_O,h|| ||W_V,g||`), but ignores the input
    RMSNorm Jacobian, the magnitude of the values actually attended to, and everything
    downstream of the residual stream, all of which enter the true Lipschitz constant. Use it to
    check how sensitive the leak diagnostic is to the uniform-head default, not as a certified
    bound.

    Requires attention modules with `o_proj` and `v_proj` linear layers (Qwen2/Qwen3/Llama).

    Returns:
        List of length L of float32 CPU tensors of shape `[H]` (H = number of query heads).
    """
    from cdwb.hooks import _infer_head_counts, _infer_head_dim, get_decoder_layers

    out: list[torch.Tensor] = []
    for layer_idx, layer in enumerate(get_decoder_layers(model)):
        attn = getattr(layer, "self_attn", None)
        if attn is None or not hasattr(attn, "o_proj") or not hasattr(attn, "v_proj"):
            raise ValueError(
                f"Layer {layer_idx}: head_sensitivity_weight_norm_proxy needs self_attn.o_proj and "
                "self_attn.v_proj."
            )
        head_dim = _infer_head_dim(model, attn)
        num_q, num_kv = _infer_head_counts(model, attn, head_dim)
        n_rep = num_q // num_kv
        with torch.no_grad():
            w_o = attn.o_proj.weight.detach().float()  # [D, H * d_h]
            w_v = attn.v_proj.weight.detach().float()  # [H_kv * d_h, D]
            if w_o.shape[1] != num_q * head_dim or w_v.shape[0] != num_kv * head_dim:
                raise ValueError(
                    f"Layer {layer_idx}: unexpected o_proj/v_proj shapes {tuple(w_o.shape)} / "
                    f"{tuple(w_v.shape)} for H={num_q}, H_kv={num_kv}, d_h={head_dim}."
                )
            o_blocks = w_o.reshape(w_o.shape[0], num_q, head_dim).permute(1, 0, 2)  # [H, D, d_h]
            v_blocks = w_v.reshape(num_kv, head_dim, w_v.shape[1])  # [H_kv, d_h, D]
            o_norms = torch.linalg.matrix_norm(o_blocks, ord=2)  # [H]
            v_norms = torch.linalg.matrix_norm(v_blocks, ord=2)  # [H_kv]
            v_per_q = v_norms.repeat_interleave(n_rep)  # [H]
            out.append((o_norms * v_per_q).cpu())
    return out


def _token_12_norm(x: torch.Tensor) -> torch.Tensor:
    """Compute token-L1 / feature-L2 norm ||x||_{1,2} = Σ_t ||x_t||_2."""
    return x.float().norm(dim=-1).sum()


def estimate_propagation_gain(
    layer_fn_or_outputs: Union[
        tuple[torch.Tensor, torch.Tensor],
        Sequence[torch.Tensor],
        Callable[[torch.Tensor], torch.Tensor],
    ],
    active_mask: torch.Tensor,
    num_probes: int = 8,
    sample_input: Optional[torch.Tensor] = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Probe a LOWER bound on the restricted multi-layer VJP propagation gain Γ_{l -> m}.

    The target operator norm is the restricted propagation gain
        Γ_{l -> m} = || (∏_{r=m+1}^{l-1} J_r^T) P_{U^c} ||_{(1,2) -> (1,2)}
                   = sup_{v supported on U^c, v != 0}  ||J^T v||_{1,2} / ||v||_{1,2},
    a supremum over ALL probe directions. This function evaluates the ratio
    `||J^T v||_{1,2} / ||v||_{1,2}` only for `num_probes` random Rademacher (±1) vectors `v`
    supported on the inactive tokens `~active_mask`. Every such ratio is <= Γ, so:

      * `max_gain` (max over probes) is a LOWER bound on Γ, and usually a loose one: random
        probes do not find the worst-case direction, and for the (1,2) norm the supremum is
        attained by concentrating mass on a single token, which dense ±1 probes never do.
      * `mean_gain` (mean over probes) is a "typical random direction" gain, an even smaller
        lower bound. It is NOT an estimate of the operator norm.

    Consequently these numbers cannot certify the theorem's bound from above; they can only show
    that the true gain is at least this large. An upper bound would need e.g. power iteration on
    the appropriate dual-norm problem, which is not implemented here.

    Supported `layer_fn_or_outputs` inputs:
      1. Tuple `(h_upper, h_lower)` of autograd-connected tensors of shape `[T, d]` or `[B, T, d]`.
      2. Sequence `[h_0, h_1, ..., h_L]` of autograd-connected layer hidden states (probes the
         gain from top state `h_L` back to each earlier layer `h_m`).
      3. Callable `fn(x) -> y` together with `sample_input`.

    Returns:
        Single pair / callable: dict with `mean_gain`, `max_gain` (both lower bounds, see above),
        `std_gain`, `probes` (per-probe ratios), and `gain_lower_bound` (= `max_gain`, the
        tightest lower bound available from these probes).
        Sequence of states: dict with `mean_gain` (mean over layers of per-layer probe means),
        `max_gain` (max over layers and probes), `per_layer_gain` (probe MEAN per lower layer m),
        `per_layer_max_gain` (probe MAX per lower layer m; the tightest per-layer lower bound),
        and `gain_lower_bound` (= `max_gain`).
        Every dict also carries `is_lower_bound: True`.
    """
    mask_1d = active_mask.squeeze(0) if active_mask.ndim == 2 and active_mask.shape[0] == 1 else active_mask
    mask_1d = mask_1d.to(dtype=torch.bool)
    inactive_mask = ~mask_1d

    def _probe_pair(h_upper: torch.Tensor, h_lower: torch.Tensor, probe_seed: int) -> dict[str, Any]:
        if not inactive_mask.any():
            return {
                "mean_gain": 0.0,
                "max_gain": 0.0,
                "std_gain": 0.0,
                "probes": [0.0] * num_probes,
                "gain_lower_bound": 0.0,
                "is_lower_bound": True,
            }

        device = h_upper.device
        dtype = h_upper.dtype
        inact = inactive_mask.to(device=device)
        # Broadcast mask to [..., T, 1].
        mask_bc = inact.view(*([1] * (h_upper.ndim - 2)), inact.shape[0], 1)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(probe_seed))

        ratios: list[float] = []
        for _ in range(max(1, int(num_probes))):
            # Rademacher ±1 probe strictly supported on U^c.
            rad = (torch.randint(0, 2, h_upper.shape, generator=gen, dtype=torch.int8) * 2 - 1).to(
                device=device, dtype=dtype
            )
            probe = rad * mask_bc.to(dtype=dtype)
            in_norm = float(_token_12_norm(probe).item())
            if in_norm <= 0.0:
                ratios.append(0.0)
                continue

            grad_lower = torch.autograd.grad(
                outputs=h_upper,
                inputs=h_lower,
                grad_outputs=probe,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if grad_lower is None:
                ratios.append(0.0)
            else:
                out_norm = float(_token_12_norm(grad_lower).item())
                ratios.append(out_norm / in_norm)

        t_ratios = torch.tensor(ratios, dtype=torch.float64)
        return {
            "mean_gain": float(t_ratios.mean().item()),
            "max_gain": float(t_ratios.max().item()),
            "std_gain": float(t_ratios.std(unbiased=False).item()),
            "probes": ratios,
            "gain_lower_bound": float(t_ratios.max().item()),
            "is_lower_bound": True,
        }

    if callable(layer_fn_or_outputs):
        if sample_input is None:
            raise ValueError("sample_input must be provided when layer_fn_or_outputs is callable")
        x_in = sample_input.detach().clone().requires_grad_(True)
        y_out = layer_fn_or_outputs(x_in)
        return _probe_pair(y_out, x_in, seed)

    if isinstance(layer_fn_or_outputs, tuple) and len(layer_fn_or_outputs) == 2:
        h_upper, h_lower = layer_fn_or_outputs
        if isinstance(h_upper, torch.Tensor) and isinstance(h_lower, torch.Tensor):
            return _probe_pair(h_upper, h_lower, seed)

    # Sequence of layer hidden states [h_0, h_1, ..., h_L].
    states = list(layer_fn_or_outputs)
    if len(states) < 2:
        raise ValueError("estimate_propagation_gain requires at least 2 layer states")

    top_state = states[-1]
    per_layer_gain: dict[int, float] = {}
    per_layer_max_gain: dict[int, float] = {}
    all_means: list[float] = []
    all_maxes: list[float] = []

    for m in range(len(states) - 1):
        res_m = _probe_pair(top_state, states[m], seed + m * 1009)
        per_layer_gain[m] = res_m["mean_gain"]
        per_layer_max_gain[m] = res_m["max_gain"]
        all_means.append(res_m["mean_gain"])
        all_maxes.append(res_m["max_gain"])

    return {
        "mean_gain": float(sum(all_means) / len(all_means)),
        "max_gain": float(max(all_maxes)),
        "per_layer_gain": per_layer_gain,
        "per_layer_max_gain": per_layer_max_gain,
        "gain_lower_bound": float(max(all_maxes)),
        "is_lower_bound": True,
    }


def compute_rlvr_nsr_crossover(
    batch_grads: Sequence[torch.Tensor],
    rel_bias: float,
    speedup_factors: Sequence[float] = (1.5, 2.0, 2.4, 2.6),
) -> dict[str, Any]:
    """Evaluate the RLVR variance-vs-bias compute-normalized MSE dominance criterion on batch gradients.

    Given N per-rollout / per-group stochastic policy gradients g_1, ..., g_N:
      - Signal norm S = ||mean(g)||_2
      - Batch Monte-Carlo variance σ_MC^2 = (1 / (N * (N - 1))) Σ_i ||g_i - mean(g)||_2^2
        (the variance of the MEAN of N samples, trace of the covariance)
      - Noise-to-signal ratio NSR = σ_MC / S
      - Compute-normalized MSE ratio at throughput gain M:
            MSE_CDWB(M) / MSE_FullBP = (rel_bias / NSR)^2 + 1 / M
        so CDWB strictly lowers gradient MSE per unit of compute iff:
            rel_bias < sqrt(1 - 1 / M) * NSR.

    WHAT `rel_bias` MUST BE. This criterion compares the bias of the EXPECTED gradient with the
    variance of the batch mean, so `rel_bias` must be the relative bias OF THE MEAN gradient,

        rel_bias = || mean_i (g_i - ĝ_i) ||_2 / || mean_i g_i ||_2 ,

    where ĝ_i is the approximate (CDWB) gradient of rollout i. It is NOT the mean of the
    per-rollout relative errors mean_i( ||g_i - ĝ_i|| / ||g_i|| ).
    Use `cdwb.gradstats.GradStatsAccumulator` to estimate the mean-level quantities and
    `compute_mean_level_mse_ratio` to evaluate the criterion from them directly.

    Further caveats of this legacy helper:
      - `signal_norm` here is the norm of the SAMPLE mean, which is biased upward by σ_MC^2 in
        the square (E||ḡ||² = ||E g||² + σ_MC^2), so `nsr` is biased DOWN and capped near 1 when
        the true signal is small. `GradStatsAccumulator` reports the bias-corrected estimate.
      - It stacks all N full gradients in float64 (N x P x 8 bytes): only usable for small models.
      - `speedup_factors` (M) must be END-TO-END sample-throughput gains (samples of gradient
        signal per unit wall-clock/compute, including rollout generation), not learner-step
        speedups. See `compute_mean_level_mse_ratio`.
    """
    n = len(batch_grads)
    if n == 0:
        raise ValueError("batch_grads must be non-empty")

    flat = torch.stack([g.detach().to(dtype=torch.float64).reshape(-1) for g in batch_grads], dim=0)
    mean_g = flat.mean(dim=0)
    signal_norm = float(mean_g.norm(p=2).item())

    if n >= 2:
        centered = flat - mean_g.unsqueeze(0)
        sample_var = float((centered * centered).sum(dim=-1).sum().item() / float(n - 1))
        mc_var = sample_var / float(n)
    else:
        mc_var = 0.0

    mc_std = math.sqrt(max(0.0, mc_var))
    if signal_norm > 1e-12:
        nsr = mc_std / signal_norm
    elif mc_std > 0.0:
        nsr = float("inf")
    else:
        nsr = float("nan")

    bias_sq = (float(rel_bias) * signal_norm) ** 2
    mean_res = compute_mean_level_mse_ratio(bias_sq=bias_sq, mc_var=mc_var, throughput_gains=speedup_factors)
    bias_to_var_ratio = float(mean_res["bias_to_var_ratio"])

    speedup_report: dict[float, dict[str, Any]] = {}
    for m_raw in speedup_factors:
        m = float(m_raw)
        entry = mean_res["per_gain"][m]
        mse_ratio = float(entry["mse_ratio"])
        threshold = math.sqrt(max(0.0, 1.0 - 1.0 / m)) * nsr if math.isfinite(nsr) else float("nan")
        speedup_report[m] = {
            "crossover_threshold": float(threshold),
            "cdwb_dominates": bool(entry["approx_dominates"]),
            "mse_ratio": mse_ratio,
            "mse_reduction_pct": float((1.0 - mse_ratio) * 100.0) if math.isfinite(mse_ratio) else float("nan"),
        }

    return {
        "num_samples": n,
        "signal_norm": float(signal_norm),
        "mc_std": float(mc_std),
        "mc_var": float(mc_var),
        "nsr": float(nsr),
        "rel_bias": float(rel_bias),
        "bias_to_var_ratio": float(bias_to_var_ratio),
        "speedups": speedup_report,
    }


def compute_mean_level_mse_ratio(
    bias_sq: float,
    mc_var: float,
    throughput_gains: Sequence[float] = (1.1, 1.2, 1.3, 1.5, 2.0),
    approx_mc_var: Optional[float] = None,
    num_units_measured: Optional[int] = None,
    num_units_train: Optional[int] = None,
) -> dict[str, Any]:
    """Compute-normalized MSE ratio from MEAN-LEVEL bias and variance quantities.

    Model. With a fixed compute budget the exact estimator averages N independent units (rollouts
    or GRPO groups) and is unbiased: `MSE_exact = mc_var`, the Monte-Carlo variance of the mean
    of N units. The approximate estimator has bias b = E[g] - E[ĝ] and, being M times cheaper
    per unit END TO END, averages M*N units: `MSE_approx(M) = ||b||² + approx_mc_var / M`. Hence

        ratio(M) = MSE_approx(M) / MSE_exact = bias_sq / mc_var + (approx_mc_var / mc_var) / M
                 = bias_sq / mc_var + 1 / M          (when approx_mc_var is None, i.e. assumed
                                                      equal to mc_var)

    and the approximation wins (ratio < 1) iff `bias_sq / mc_var < 1 - 1/M` (for equal variances).
    Note that `1/M` alone bounds the best case: even with zero bias the ratio is 1/M.

    Inputs must be mean-level (use `cdwb.gradstats.GradStatsAccumulator`):
      * `bias_sq` = || E[g] - E[ĝ] ||², the squared bias of the MEAN gradient. Pass a
        bias-corrected estimate (the squared norm of a sample mean overestimates by its own
        sampling variance) and, for a conservative verdict, also evaluate at an upper confidence
        limit. Negative inputs (possible for bias-corrected estimates) are clamped to 0 and
        flagged in `bias_sq_clamped`.
      * `mc_var` = variance of the mean of N exact unit gradients, summed over coordinates
        (`(1/(N(N-1))) Σ_i ||g_i - ḡ||²`). IT DEPENDS ON N. The ratio is only meaningful at the
        batch size used in training: if `mc_var` was measured on `num_units_measured` units but
        training averages `num_units_train` units per step, pass both and the variances are
        rescaled by `num_units_measured / num_units_train` (assumes i.i.d. units). A larger
        training batch shrinks `mc_var` and makes a fixed bias matter MORE.

    `throughput_gains` (M) MUST be the END-TO-END sample-throughput gain: how many more
    units of training data per unit wall-clock (or compute) the whole RLVR loop processes with the
    approximation. It is NOT the learner backward/step speedup. In RLVR the wall-clock is
    typically dominated by rollout generation, which CDWB does not accelerate, so by Amdahl's law
    a learner-only speedup s on a learner fraction f gives M = 1 / ((1 - f) + f / s): e.g. a
    2.5x learner speedup with the learner at 15-40% of wall-clock is only M ≈ 1.1-1.3 end to
    end. Use `end_to_end_throughput_gain` to convert.

    Args:
        bias_sq: Squared bias of the mean gradient (>= 0 after clamping).
        mc_var: MC variance of the mean exact gradient at the measured batch size (> 0).
        throughput_gains: End-to-end throughput gains M > 0 to evaluate.
        approx_mc_var: Optional MC variance of the mean APPROXIMATE gradient (same batch size as
            `mc_var`). Default: assumed equal to `mc_var`.
        num_units_measured, num_units_train: Optional pair to rescale variances to the training
            batch size (both or neither).

    Returns:
        Dict with `bias_sq` (clamped), `bias_sq_clamped`, `mc_var` and `approx_mc_var` (after
        rescaling), `var_rescale`, `bias_to_var_ratio` (= bias_sq / mc_var), and `per_gain`:
        `{M: {"mse_ratio", "approx_dominates" (mse_ratio < 1), "variance_term"
        (= approx_mc_var / mc_var / M), "max_bias_to_var_for_dominance" (= 1 - variance_term)}}`.
        With `mc_var == 0`: ratio is `variance_term` if `bias_sq == 0` else `inf`.
    """
    if (num_units_measured is None) != (num_units_train is None):
        raise ValueError("Pass both num_units_measured and num_units_train, or neither.")
    var_rescale = 1.0
    if num_units_measured is not None and num_units_train is not None:
        if num_units_measured <= 0 or num_units_train <= 0:
            raise ValueError("num_units_measured and num_units_train must be positive.")
        var_rescale = float(num_units_measured) / float(num_units_train)

    mc_var_f = float(mc_var) * var_rescale
    if not math.isfinite(mc_var_f) or mc_var_f < 0.0:
        raise ValueError(f"mc_var must be finite and non-negative, got {mc_var}.")
    approx_var_f = mc_var_f if approx_mc_var is None else float(approx_mc_var) * var_rescale
    if not math.isfinite(approx_var_f) or approx_var_f < 0.0:
        raise ValueError(f"approx_mc_var must be finite and non-negative, got {approx_mc_var}.")

    bias_raw = float(bias_sq)
    if math.isnan(bias_raw):
        raise ValueError("bias_sq is NaN.")
    clamped = bias_raw < 0.0
    bias_f = max(0.0, bias_raw)

    if mc_var_f > 0.0:
        bias_to_var = bias_f / mc_var_f
        var_rel = approx_var_f / mc_var_f
    else:
        # Baseline MSE is 0: when approx MSE is also 0 (bias_f == 0 and approx_var_f == 0),
        # the ratio 0/0 is undefined and neither method strictly dominates.
        bias_to_var = float("nan") if bias_f == 0.0 else float("inf")
        var_rel = float("nan") if approx_var_f == 0.0 else float("inf")

    per_gain: dict[float, dict[str, Any]] = {}
    for m_raw in throughput_gains:
        m = float(m_raw)
        if not m > 0.0:
            raise ValueError(f"throughput gain M must be positive, got {m_raw}.")
        if mc_var_f > 0.0:
            variance_term = var_rel / m
            mse_ratio = bias_to_var + variance_term
            approx_mse = bias_f + approx_var_f / m
            dominates = bool(approx_mse < mc_var_f)
            max_b2v = float(1.0 - variance_term)
        else:
            approx_mse = bias_f + approx_var_f / m
            if approx_mse == 0.0:
                variance_term = float("nan")
                mse_ratio = float("nan")
                max_b2v = float("nan")
            else:
                variance_term = float("nan") if approx_var_f == 0.0 else float("inf")
                mse_ratio = float("inf")
                max_b2v = float("-inf") if approx_var_f > 0.0 else float("nan")
            dominates = False
        per_gain[m] = {
            "mse_ratio": float(mse_ratio),
            "approx_dominates": dominates,
            "variance_term": float(variance_term),
            "max_bias_to_var_for_dominance": max_b2v,
        }

    return {
        "bias_sq": float(bias_f),
        "bias_sq_clamped": bool(clamped),
        "mc_var": float(mc_var_f),
        "approx_mc_var": float(approx_var_f),
        "var_rescale": float(var_rescale),
        "bias_to_var_ratio": float(bias_to_var),
        "per_gain": per_gain,
    }


def end_to_end_throughput_gain(learner_speedup: float, learner_fraction: float) -> float:
    """Amdahl conversion from a learner-step speedup to an END-TO-END throughput gain M.

    If the learner (forward + backward + optimizer) takes a fraction `learner_fraction` of the
    baseline wall-clock per unit of data and the approximation makes only the learner
    `learner_speedup` times faster (rollout generation, reward verification, etc. unchanged),

        M = 1 / ((1 - learner_fraction) + learner_fraction / learner_speedup).

    Example: learner_speedup=2.5 with learner_fraction in [0.15, 0.40] gives M in [1.10, 1.32].
    `learner_fraction` must be MEASURED for the actual pipeline; it is an input, not something
    this library knows.
    """
    s = float(learner_speedup)
    f = float(learner_fraction)
    if not s > 0.0:
        raise ValueError(f"learner_speedup must be positive, got {learner_speedup}.")
    if not 0.0 <= f <= 1.0:
        raise ValueError(f"learner_fraction must be in [0, 1], got {learner_fraction}.")
    return 1.0 / ((1.0 - f) + f / s)
