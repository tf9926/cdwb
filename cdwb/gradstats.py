"""Streaming gradient statistics whose memory does not grow with model size (beyond one copy).

The fidelity evaluation scripts need, on a multi-billion-parameter model:

1. per-rollout fidelity of an approximate gradient against the exact one (cosine, relative L2,
   globally and per layer) -> `snapshot_grads_on_device` + `grad_fidelity_on_device`;
2. cross-rollout MEAN-level statistics (norm of the mean exact gradient, Monte-Carlo variance of
   that mean, noise-to-signal ratio, bias of the mean approximate gradient, cosine between mean
   gradients) -> `GradientSketcher` + `GradStatsAccumulator`.

What is exact and what is estimated
-----------------------------------
* `grad_fidelity_on_device` is EXACT up to float64 summation rounding: every element of the
  stored reference and of the live `.grad` enters the sums, in float64. (If the reference was
  stored in a narrower dtype than the gradient it was taken from, that cast is of course lossy;
  storing it in the gradient's own dtype loses nothing.)
* `GradientSketcher(mode="exact")` is the identity map (the full flattened float64 gradient), so
  every accumulator statistic is then an exact function of the gradients it was given.
* `GradientSketcher(mode="countsketch")` is a random linear map S: R^P -> R^k. Inner products and
  squared norms of sketches are UNBIASED estimates of those of the full gradients, with the
  variance given in the `GradientSketcher` docstring (relative std of a squared norm <=
  sqrt(2/k)). Everything the accumulator reports is then computed "in sketch space": it is the
  exact statistic of the sketched vectors `S g_i`, and the sketched population's squared norms
  equal the true ones up to that relative error.
* Independently of sketching, all cross-rollout numbers are SAMPLE estimates from G independent
  units (rollouts or groups). In particular the squared norm of a sample mean is biased upward
  by the variance of that mean; the accumulator reports the bias-corrected (U-statistic)
  estimate with a jackknife standard error and says when it is not distinguishable from zero.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Callable, Hashable, Iterable, Iterator, Mapping, Optional, Sequence, Union

import torch
import torch.nn as nn

from cdwb.metrics import _finalize_fidelity, _parse_layer_index

ParamFilter = Callable[[str, nn.Parameter], bool]

_MASK64 = (1 << 64) - 1


def _to_signed64(x: int) -> int:
    """Reinterpret an unsigned 64-bit integer as a two's-complement signed int64 value."""
    x &= _MASK64
    return x - (1 << 64) if x >= (1 << 63) else x


# MurmurHash3 fmix64 multipliers, as signed int64.
_FMIX_M1 = _to_signed64(0xFF51AFD7ED558CCD)
_FMIX_M2 = _to_signed64(0xC4CEB9FE1A85EC53)
_LOW31 = (1 << 31) - 1


def _accum_dtype(device: torch.device) -> torch.dtype:
    """float64 everywhere except MPS (which has no float64)."""
    return torch.float32 if device.type == "mps" else torch.float64


def iter_trainable_params(
    model: nn.Module,
    param_filter: Optional[ParamFilter] = None,
) -> Iterator[tuple[str, nn.Parameter]]:
    """Yield `(name, param)` for parameters with `requires_grad` (in `named_parameters()` order).

    Tied weights appear once (PyTorch de-duplicates shared parameters). `param_filter(name, param)`
    can restrict the set further (return True to keep).
    """
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param_filter is not None and not param_filter(name, param):
            continue
        yield name, param


def snapshot_grads_on_device(
    model: nn.Module,
    dtype: Optional[torch.dtype] = None,
    steal: bool = False,
    param_filter: Optional[ParamFilter] = None,
) -> dict[str, torch.Tensor]:
    """Keep the model's current `.grad` as a reference WITHOUT moving it off the device.

    Args:
        model: Model whose parameters hold the gradient to keep (after `loss.backward()`).
        dtype: dtype of the stored reference. `None` keeps each gradient's own dtype (lossless;
            for a bf16 model that is bf16, i.e. 2 bytes per parameter).
        steal: If False (default) each gradient is cloned (one extra copy while both exist).
            If True the `.grad` tensors themselves are taken (zero-copy when the dtype matches)
            and `param.grad` is set to None, so the next `backward()` allocates fresh ones.
        param_filter: Optional `(name, param) -> bool` to restrict the parameter set.

    Returns:
        Dict name -> gradient tensor on the parameter's device, shape of the parameter.
        Parameters whose `.grad` is None are omitted (treated as zero by the fidelity routine).

    Memory: one gradient-sized copy of the model in `dtype` stays on the device for as long as
    the returned dict is alive (e.g. ~8 GB for 4e9 parameters in bf16, ~16 GB in float32).
    """
    out: dict[str, torch.Tensor] = {}
    for name, param in iter_trainable_params(model, param_filter):
        grad = param.grad
        if grad is None:
            continue
        target = grad.dtype if dtype is None else dtype
        if steal:
            out[name] = grad.detach() if grad.dtype == target else grad.detach().to(dtype=target)
            param.grad = None
        else:
            out[name] = grad.detach().to(dtype=target, copy=True)
    return out


def _pair_sums_chunked(
    ref: Optional[torch.Tensor],
    cur: Optional[torch.Tensor],
    chunk_elems: int,
) -> tuple[float, float, float, float]:
    """Return (<ref, cur>, ||ref||², ||cur||², ||ref - cur||²) in float64, chunk by chunk.

    Either tensor may be None (treated as zeros). Temporaries: at most three float64 vectors of
    `chunk_elems` elements on the tensors' device.
    """
    base = ref if ref is not None else cur
    assert base is not None
    device = base.device
    acc_dtype = _accum_dtype(device)
    acc = torch.zeros(4, dtype=acc_dtype, device=device)
    ref_flat = ref.detach().reshape(-1) if ref is not None else None
    cur_flat = cur.detach().reshape(-1) if cur is not None else None
    n = base.numel()
    for start in range(0, n, chunk_elems):
        stop = min(n, start + chunk_elems)
        a = ref_flat[start:stop].to(acc_dtype) if ref_flat is not None else None
        # Only the current chunk is moved if the two gradients live on different devices.
        b = cur_flat[start:stop].to(device=device, dtype=acc_dtype) if cur_flat is not None else None
        if a is not None and b is not None:
            acc[0] += torch.dot(a, b)
            acc[1] += torch.dot(a, a)
            acc[2] += torch.dot(b, b)
            d = a - b  # new temporary: `a` may alias the stored reference (never modified)
            acc[3] += torch.dot(d, d)
            del d
        elif a is not None:
            sq = torch.dot(a, a)
            acc[1] += sq
            acc[3] += sq
        elif b is not None:
            sq = torch.dot(b, b)
            acc[2] += sq
            acc[3] += sq
    dot, ex_sq, ap_sq, diff_sq = (float(v) for v in acc.tolist())
    return dot, ex_sq, ap_sq, diff_sq


def grad_fidelity_on_device(
    reference: Mapping[str, torch.Tensor],
    current: Union[nn.Module, Mapping[str, Optional[torch.Tensor]]],
    chunk_elems: int = 1 << 22,
    param_filter: Optional[ParamFilter] = None,
) -> dict[str, Any]:
    """Fidelity of the model's live `.grad` against a stored reference, computed on the device.

    Returns the same numbers as `cdwb.metrics.compute_grad_fidelity(reference, current_grads)`
    (EXACT, float64 accumulation) without copying full gradients to the CPU: each parameter is
    processed in flat chunks of `chunk_elems` elements, each chunk is upcast to float64 on its
    own device, and only four scalars per parameter are transferred.

    Args:
        reference: name -> reference ("exact") gradient, e.g. from `snapshot_grads_on_device`,
            on the parameters' devices, any float dtype. The tensors are not modified.
        current: Either the model (its live `param.grad` after the approximate backward is used,
            for parameters with `requires_grad`), or a mapping name -> gradient tensor.
        chunk_elems: Elements per chunk. Peak temporary memory is 3 * 8 * chunk_elems bytes
            (~100 MB at the default 2**22), independent of parameter and model size.
        param_filter: Only used when `current` is a module (restricts the parameter set; names in
            `reference` that the filter rejects are ignored as well).

    Missing gradients: a parameter present on only one side (or whose `.grad` is None) counts as
    zeros on the other side, exactly like `compute_grad_fidelity`. A name in `reference` that is
    not a parameter of the model at all raises `KeyError`. IMPORTANT: call
    `model.zero_grad(set_to_none=True)` before the approximate backward; a stale `.grad` left
    over from a previous backward would be compared (or accumulated into) silently.

    Returns:
        Dict with `cosine`, `rel_l2`, `exact_norm`, `approx_norm`, `diff_norm` (global), the raw
        float64 sums `dot`, `exact_sq`, `approx_sq`, `diff_sq`, `num_elements`, and
        `per_layer`: {layer index -> same five metrics plus the four raw sums}, where the layer
        index is parsed from the parameter name (parameters outside decoder layers, e.g.
        embeddings and the final norm, only enter the global numbers).
    """
    if chunk_elems <= 0:
        raise ValueError(f"chunk_elems must be positive, got {chunk_elems}.")

    cur_map: dict[str, Optional[torch.Tensor]] = {}
    names: list[str] = []
    if isinstance(current, nn.Module):
        params = dict(current.named_parameters())
        for name in reference.keys():
            if name not in params:
                raise KeyError(f"Reference gradient {name!r} is not a parameter of the model.")
        for name, param in params.items():
            if param_filter is not None and not param_filter(name, param):
                continue
            if not param.requires_grad and name not in reference:
                continue
            cur_map[name] = param.grad
            names.append(name)
    else:
        names = list(reference.keys())
        for name, grad in current.items():
            cur_map[name] = grad
            if name not in reference:
                names.append(name)

    totals = [0.0, 0.0, 0.0, 0.0]
    layer_acc: dict[int, list[float]] = {}
    num_elements = 0
    for name in names:
        ref = reference.get(name)
        cur = cur_map.get(name)
        if ref is None and cur is None:
            continue
        if ref is not None and cur is not None and ref.numel() != cur.numel():
            raise ValueError(
                f"Gradient size mismatch for {name!r}: reference {tuple(ref.shape)} vs "
                f"current {tuple(cur.shape)}."
            )
        sums = _pair_sums_chunked(ref, cur, int(chunk_elems))
        num_elements += int((ref if ref is not None else cur).numel())
        for i in range(4):
            totals[i] += sums[i]
        layer_idx = _parse_layer_index(name)
        if layer_idx is not None:
            acc = layer_acc.setdefault(layer_idx, [0.0, 0.0, 0.0, 0.0])
            for i in range(4):
                acc[i] += sums[i]

    def _pack(vals: Sequence[float]) -> dict[str, float]:
        res = _finalize_fidelity(*vals)
        res.update(
            {
                "dot": float(vals[0]),
                "exact_sq": float(vals[1]),
                "approx_sq": float(vals[2]),
                "diff_sq": float(vals[3]),
            }
        )
        return res

    result: dict[str, Any] = _pack(totals)
    result["num_elements"] = num_elements
    result["per_layer"] = {idx: _pack(layer_acc[idx]) for idx in sorted(layer_acc)}
    return result


# --------------------------------------------------------------------------------------------
# Gradient sketching
# --------------------------------------------------------------------------------------------


def _fmix64_(x: torch.Tensor) -> torch.Tensor:
    """In-place MurmurHash3 64-bit finalizer on an int64 tensor (wrapping arithmetic)."""
    x.bitwise_xor_(torch.bitwise_and(x >> 33, _LOW31))  # logical shift via arithmetic shift + mask
    x.mul_(_FMIX_M1)
    x.bitwise_xor_(torch.bitwise_and(x >> 33, _LOW31))
    x.mul_(_FMIX_M2)
    x.bitwise_xor_(torch.bitwise_and(x >> 33, _LOW31))
    return x


def _param_hash_keys(seed: int, name: str) -> tuple[int, int]:
    """Derive (odd multiplier, offset) as signed int64 from `(seed, parameter name)`.

    Uses BLAKE2b (not Python's salted `hash`), so the keys are identical across processes,
    machines and devices.
    """
    digest = hashlib.blake2b(f"{int(seed)}\x00{name}".encode("utf-8"), digest_size=16).digest()
    mult = int.from_bytes(digest[:8], "little") | 1
    offset = int.from_bytes(digest[8:], "little")
    return _to_signed64(mult), _to_signed64(offset)


class GradientSketcher:
    """Deterministic, seeded linear sketch of a gradient, computed on device from live `.grad`.

    `mode="countsketch"` (default): a count-sketch S: R^P -> R^k. Every scalar gradient element
    e = (parameter name, flat index i) gets a bucket b(e) in [0, k) and a sign s(e) in {-1, +1};

        sketch[j] = sum over elements e with b(e) == j of  s(e) * g[e].

    Buckets and signs are NOT stored. They are regenerated on the fly from a stateless integer
    hash: `x = fmix64(i * a + c)` (MurmurHash3 finalizer, wrapping int64 arithmetic), where the
    odd multiplier `a` and offset `c` are derived from `(seed, parameter name)` with BLAKE2b;
    sign = lowest bit of x, bucket = (x >> 1, as a non-negative 62-bit number) mod k. The result
    therefore depends only on `(seed, k, parameter name, element index)`: it is independent of
    chunking, of the device, and of which other parameters exist.

    Estimator. For vectors x, y in R^P (sketched with the SAME seed and k), over the random hash:

        E[ <Sx, Sy> ] = <x, y>,                         E[ ||Sx||² ] = ||x||²,
        Var[ <Sx, Sy> ] = ( ||x||² ||y||² + <x, y>² - 2 Σ_e x_e² y_e² ) / k
                       <= ( ||x||² ||y||² + <x, y>² ) / k,
        Var[ ||Sx||² ]  = 2 ( ||x||⁴ - Σ_e x_e⁴ ) / k   <=  2 ||x||⁴ / k.

    So a squared norm has relative standard deviation <= sqrt(2/k) (0.55% at k = 2**16, 0.28% at
    k = 2**18), the inner product of two nearly orthogonal vectors has absolute standard deviation
    ~ ||x|| ||y|| / sqrt(k) (i.e. a cosine near 0 is resolved to ~1/sqrt(k)), and a cosine near 1
    is resolved much better because the sketch is LINEAR: `S(x - y) = Sx - Sy`, so the squared
    norm of a difference (or of any linear combination, e.g. a mean over rollouts or a mean
    bias) is again estimated with relative std <= sqrt(2/k) of ITSELF, however small it is
    relative to ||x||. These formulas hold for an ideal hash (4-wise independent signs, pairwise
    independent buckets); the fmix64-based hash is assumed, and empirically tested, to behave
    like one. The errors of different statistics computed from the same sketches are correlated
    (one S is shared), but each is unbiased.

    `mode="exact"`: the "sketch" is the full flattened gradient (float64, parameters concatenated
    in `named_parameters()` order). No randomness; for small models and tests. Guarded by
    `exact_max_elems` to avoid allocating a multi-GB vector by accident.

    Args:
        k: Number of buckets (count-sketch dimension). Default 2**16; 2**16-2**18 is the intended
            range. Each stored sketch is `8 * k` bytes.
        seed: Hash seed. Sketches are only comparable when made with the same `(seed, k, mode)`.
        mode: `"countsketch"` or `"exact"`.
        chunk_elems: Elements hashed per step. Peak temporary memory on the gradient's device is
            about `40 * chunk_elems` bytes (a few int64 / float64 vectors), ~170 MB at 2**22.
        exact_max_elems: Upper limit on the number of elements in exact mode.
    """

    def __init__(
        self,
        k: int = 1 << 16,
        seed: int = 0,
        mode: str = "countsketch",
        chunk_elems: int = 1 << 22,
        exact_max_elems: int = 50_000_000,
    ) -> None:
        if mode not in ("countsketch", "exact"):
            raise ValueError(f"mode must be 'countsketch' or 'exact', got {mode!r}.")
        if int(k) <= 0:
            raise ValueError(f"k must be positive, got {k}.")
        if int(chunk_elems) <= 0:
            raise ValueError(f"chunk_elems must be positive, got {chunk_elems}.")
        self.k = int(k)
        self.seed = int(seed)
        self.mode = mode
        self.chunk_elems = int(chunk_elems)
        self.exact_max_elems = int(exact_max_elems)

    # -- metadata -----------------------------------------------------------------------------
    @property
    def is_exact(self) -> bool:
        return self.mode == "exact"

    @property
    def rel_std_sq_norm(self) -> float:
        """Upper bound sqrt(2/k) on the relative std of a sketched squared norm (0 in exact mode)."""
        return 0.0 if self.is_exact else math.sqrt(2.0 / self.k)

    def describe(self) -> dict[str, Any]:
        """JSON-friendly description (store it next to results computed from these sketches)."""
        return {
            "mode": self.mode,
            "k": None if self.is_exact else self.k,
            "seed": self.seed,
            "rel_std_sq_norm": self.rel_std_sq_norm,
            "abs_std_cosine_orthogonal": 0.0 if self.is_exact else 1.0 / math.sqrt(self.k),
        }

    @staticmethod
    def inner_product_variance_bound(x_sq: float, y_sq: float, dot: float, k: int) -> float:
        """Upper bound (||x||²||y||² + <x,y>²) / k on Var[<Sx, Sy>] for a count-sketch with k buckets."""
        return (float(x_sq) * float(y_sq) + float(dot) ** 2) / float(k)

    # -- hashing ------------------------------------------------------------------------------
    def element_hash(
        self,
        name: str,
        start: int,
        stop: int,
        device: Union[torch.device, str] = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Buckets and signs of flat elements `[start, stop)` of parameter `name`.

        Returns `(bucket int64 [n] in [0, k), negative bool [n])`, where `negative[i]` True means
        sign -1. Deterministic in `(seed, k, name, index)`; nothing is cached.
        """
        mult, offset = _param_hash_keys(self.seed, name)
        x = torch.arange(int(start), int(stop), dtype=torch.int64, device=device)
        x.mul_(mult).add_(offset)
        _fmix64_(x)
        negative = torch.bitwise_and(x, 1).to(torch.bool)
        x = torch.bitwise_and(x >> 1, (1 << 62) - 1)
        if self.k & (self.k - 1) == 0:
            bucket = x.bitwise_and_(self.k - 1)
        else:
            bucket = x.remainder_(self.k)
        return bucket, negative

    # -- sketching ----------------------------------------------------------------------------
    def _sketch_one(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        """Count-sketch of one tensor: float64 `[k]` on the tensor's device."""
        device = tensor.device
        acc_dtype = _accum_dtype(device)
        local = torch.zeros(self.k, dtype=acc_dtype, device=device)
        flat = tensor.detach().reshape(-1)
        n = flat.numel()
        for start in range(0, n, self.chunk_elems):
            stop = min(n, start + self.chunk_elems)
            bucket, negative = self.element_hash(name, start, stop, device)
            vals = flat[start:stop].to(acc_dtype)
            vals = torch.where(negative, -vals, vals)
            local.index_add_(0, bucket, vals)
            del bucket, negative, vals
        return local

    def sketch_named(
        self,
        named_tensors: Union[Mapping[str, Optional[torch.Tensor]], Iterable[tuple[str, Optional[torch.Tensor]]]],
        out_device: Union[torch.device, str, None] = "cpu",
    ) -> torch.Tensor:
        """Sketch a collection of named tensors (e.g. a gradient dict) into one vector.

        Args:
            named_tensors: Mapping or iterable of `(name, tensor)`; `None` tensors count as zeros
                (in exact mode a `None` entry is an error because its size is unknown).
            out_device: Device of the returned sketch (default "cpu"); `None` keeps it on the
                device of the first tensor.

        Returns:
            Float64 vector: `[k]` (countsketch) or `[P]` (exact, concatenation in iteration order).
            The map is linear: the sketch of a sum is the sum of sketches.
        """
        items = named_tensors.items() if isinstance(named_tensors, Mapping) else named_tensors

        if self.is_exact:
            parts: list[torch.Tensor] = []
            total = 0
            for name, tensor in items:
                if tensor is None:
                    raise ValueError(
                        f"Exact-mode sketch needs a tensor for {name!r} (got None); use "
                        "`sketch_grads`, which substitutes zeros of the parameter's shape."
                    )
                total += tensor.numel()
                if total > self.exact_max_elems:
                    raise ValueError(
                        f"Exact-mode sketch would exceed exact_max_elems={self.exact_max_elems} "
                        "elements; use mode='countsketch' for large models."
                    )
                dev = tensor.device if out_device is None else out_device
                parts.append(tensor.detach().reshape(-1).to(device=dev, dtype=torch.float64))
            if not parts:
                return torch.zeros(0, dtype=torch.float64, device=out_device or "cpu")
            return torch.cat(parts)

        acc: Optional[torch.Tensor] = None
        for name, tensor in items:
            if tensor is None:
                continue
            local = self._sketch_one(name, tensor)
            if acc is None:
                acc = local
            else:
                acc += local.to(device=acc.device, dtype=acc.dtype)
        if acc is None:
            acc = torch.zeros(self.k, dtype=torch.float64)
        if out_device is not None:
            acc = acc.to(out_device)
        return acc.to(torch.float64) if acc.device.type != "mps" else acc

    def sketch_grads(
        self,
        model: nn.Module,
        param_filter: Optional[ParamFilter] = None,
        out_device: Union[torch.device, str, None] = "cpu",
    ) -> torch.Tensor:
        """Sketch the model's live `.grad` (parameters with `requires_grad`; `None` grads = zeros).

        The full gradient is never copied or concatenated in countsketch mode: each parameter's
        `.grad` is read in chunks on its own device and folded into a `[k]` float64 vector.

        Returns:
            Float64 `[k]` (countsketch) or `[P]` (exact) on `out_device`.
        """
        def _gen() -> Iterator[tuple[str, Optional[torch.Tensor]]]:
            for name, param in iter_trainable_params(model, param_filter):
                grad = param.grad
                if grad is None and self.is_exact:
                    grad = torch.zeros_like(param)
                yield name, grad

        return self.sketch_named(_gen(), out_device=out_device)


# --------------------------------------------------------------------------------------------
# Cross-rollout statistics
# --------------------------------------------------------------------------------------------


def mean_sq_norm_stats(units: torch.Tensor, z: float = 2.0) -> dict[str, Any]:
    """Squared norm of the mean of G i.i.d. vectors, naive and bias-corrected.

    Let u_1..u_G (rows of `units`, shape `[G, k]`) be i.i.d. with mean μ and covariance Σ, and
    ū their sample mean. Then

        E ||ū||² = ||μ||² + tr(Σ) / G,

    so the naive `||ū||²` OVERESTIMATES ||μ||² by exactly the Monte-Carlo variance of the mean.
    Reported:

      * `mean_sq_naive`  = ||ū||²                       (biased upward)
      * `var_of_mean`    = V̂ = Σ_i ||u_i - ū||² / (G (G - 1))   (unbiased for tr(Σ)/G; G >= 2)
      * `mean_sq_unbiased` = ||ū||² - V̂ = Σ_{i != j} <u_i, u_j> / (G (G - 1))
                                                        (unbiased U-statistic for ||μ||²; it can be
                                                        NEGATIVE when μ is small relative to noise)
      * `mean_sq_se`     = jackknife standard error of `mean_sq_unbiased` (delete-one-unit; G >= 3;
                           tends to be slightly conservative for U-statistics)
      * `mean_sq_upper` / `mean_sq_lower` = `mean_sq_unbiased` ± z * `mean_sq_se`
      * `distinguishable_from_zero` = `mean_sq_unbiased > z * mean_sq_se`. When False, the data
        cannot tell ||μ|| apart from 0 at roughly the z-sigma level (normal approximation; with
        few units or heavy-tailed gradients treat it as indicative, not as an exact test).

    Quantities that need more units than available are `None`.

    Args:
        units: `[G, k]` tensor (any float dtype; computed in float64).
        z: Width of the confidence band in standard errors (default 2).
    """
    if units.ndim != 2:
        raise ValueError(f"units must have shape [G, k], got {tuple(units.shape)}.")
    g = int(units.shape[0])
    if g == 0:
        raise ValueError("mean_sq_norm_stats needs at least one unit.")
    u = units.to(torch.float64)
    gram = u @ u.T  # [G, G]
    return _mean_sq_stats_from_gram(gram, z)


def _mean_sq_stats_from_gram(gram: torch.Tensor, z: float) -> dict[str, Any]:
    g = int(gram.shape[0])
    total = float(gram.sum().item())
    trace = float(torch.diagonal(gram).sum().item())
    mean_sq_naive = total / (g * g)
    out: dict[str, Any] = {
        "num_units": g,
        "mean_sq_naive": mean_sq_naive,
        "var_of_mean": None,
        "mean_sq_unbiased": None,
        "mean_sq_se": None,
        "mean_sq_upper": None,
        "mean_sq_lower": None,
        "distinguishable_from_zero": False,
        "z": float(z),
    }
    if g < 2:
        return out
    off = total - trace  # sum over i != j of <u_i, u_j>
    var_of_mean = (trace - total / g) / (g * (g - 1))
    out["var_of_mean"] = max(0.0, var_of_mean)
    unbiased = off / (g * (g - 1))
    out["mean_sq_unbiased"] = unbiased
    if g < 3:
        return out
    row = gram.sum(dim=1)
    diag = torch.diagonal(gram)
    # Delete-one U-statistics: pairs (j, l), j != l, both != i.
    loo = (off - 2.0 * (row - diag)) / ((g - 1) * (g - 2))
    se = math.sqrt(max(0.0, float(((loo - loo.mean()) ** 2).sum().item()) * (g - 1) / g))
    out["mean_sq_se"] = se
    out["mean_sq_upper"] = unbiased + z * se
    out["mean_sq_lower"] = unbiased - z * se
    out["distinguishable_from_zero"] = bool(unbiased > z * se)
    return out


def _safe_sqrt(x: Optional[float]) -> Optional[float]:
    if x is None:
        return None
    return math.sqrt(x) if x > 0.0 else 0.0


class GradStatsAccumulator:
    """Streaming cross-rollout gradient statistics from sketches, keyed by configuration name.

    Feed one sketch per (configuration, rollout): the exact gradient under `exact_name`
    (default "exact") and each approximation under its own name (e.g. "cdwb@0.20"). All
    sketches must come from the same `GradientSketcher` (same seed, k, mode).

    Units and groups. Statistics treat UNITS as i.i.d. draws. Without `group`, each rollout is
    a unit. With `group` (e.g. the GRPO group / prompt id, whose rollouts share a baseline and are
    therefore not independent), the unit is the group and its vector is the MEAN of the member
    rollouts' sketches. The "mean gradient" is the unweighted mean over units; with equal group
    sizes this equals the mean over all rollouts (with unequal sizes it does not: groups are
    weighted equally; `group_size_min/max` are reported so this is visible).

    Storage. One running-sum vector per (configuration, unit): `8 * k` bytes each (float64),
    on `storage_device`. Nothing scales with the number of model parameters. Example: 64 units x
    13 configurations x k = 2**16 is ~0.44 GB; with k = 2**18 it is ~1.7 GB (use
    `storage_dtype=torch.float32` to halve, at ~1e-7 relative rounding).

    Reported statistics (see `signal_stats` and `bias_stats`): every squared quantity comes as a
    naive value, a bias-corrected value (U-statistic), a jackknife standard error, and a flag
    saying whether it is distinguishable from zero. What is exact vs. estimated:
      * In sketch mode "exact" the numbers are exact functions of the supplied gradients.
      * In "countsketch" mode they are exact functions of the SKETCHED gradients; squared norms
        of the sketched population agree with the true ones to relative std <= sqrt(2/k)
        (pass `sketcher=` so this is recorded in the report).
      * In both modes they are finite-sample estimates over units; the standard errors only
        capture unit-to-unit sampling variability (computed on the sketched vectors, so any
        variance inflation caused by sketching is included).

    Statistical resolution (what a run can and cannot resolve). For a bias-corrected squared
    norm (signal² or bias²) whose true value is small compared with the corresponding Monte-Carlo
    variance of the mean V̂, the standard error is approximately

        SE ≈ sqrt(2) * V̂ * sqrt(1 / r_eff + 1 / k),

    where r_eff = tr(Σ)² / tr(Σ²) is the effective rank of the unit covariance and the `1/k`
    term is the price of count-sketching (absent in exact mode). So (i) relative to V̂ the
    resolution does NOT improve with more units once it is at this floor -- more units shrink V̂
    itself; (ii) a sketch with k buckets cannot resolve squared quantities below about
    `z * sqrt(2/k) * V̂` (1.1% of V̂ at k = 2**16, z = 2). The reported jackknife standard errors
    already include both terms; in simulations with isotropic noise the jackknife overestimated
    the true standard deviation by roughly 1.2-1.6x (conservative). `min_detectable_bias_sq` /
    `min_detectable_bias_to_var` in `bias_stats` state the resulting resolution explicitly.

    Args:
        exact_name: Name of the reference (exact-gradient) configuration.
        sketcher: Optional `GradientSketcher` used to produce the sketches (only its description
            is stored, for the report).
        storage_device: Device for stored unit sums (default "cpu").
        storage_dtype: dtype for stored unit sums (default float64).
    """

    def __init__(
        self,
        exact_name: str = "exact",
        sketcher: Optional[GradientSketcher] = None,
        storage_device: Union[torch.device, str] = "cpu",
        storage_dtype: torch.dtype = torch.float64,
    ) -> None:
        self.exact_name = exact_name
        self.sketch_info: Optional[dict[str, Any]] = sketcher.describe() if sketcher is not None else None
        self.storage_device = torch.device(storage_device)
        self.storage_dtype = storage_dtype
        # config -> unit key -> running sum of member sketches
        self._sums: dict[str, dict[Hashable, torch.Tensor]] = {}
        # config -> unit key -> list of member rollout ids (insertion order)
        self._members: dict[str, dict[Hashable, list[Hashable]]] = {}
        self._rollouts: dict[str, set[Hashable]] = {}
        self._dim: Optional[int] = None

    # -- ingestion ----------------------------------------------------------------------------
    def add(
        self,
        config: str,
        sketch: torch.Tensor,
        rollout_id: Hashable,
        group: Optional[Hashable] = None,
    ) -> None:
        """Add the sketch of one rollout's gradient under configuration `config`.

        Args:
            config: Configuration name (e.g. "exact", "cdwb@0.20").
            sketch: 1-D sketch from `GradientSketcher.sketch_grads` (any device; it is copied to
                the storage device/dtype).
            rollout_id: Hashable id of the rollout; must be unique within a configuration and the
                same across configurations so that exact/approximate gradients are paired.
            group: Optional hashable unit id (GRPO group). None -> the rollout is its own unit.

        Raises:
            ValueError: duplicate `(config, rollout_id)`, wrong shape, or non-finite values
                (a NaN/inf gradient must not be silently averaged in).
        """
        if sketch.ndim != 1:
            raise ValueError(f"sketch must be 1-D, got shape {tuple(sketch.shape)}.")
        if self._dim is None:
            self._dim = int(sketch.shape[0])
        elif int(sketch.shape[0]) != self._dim:
            raise ValueError(
                f"Sketch dimension {int(sketch.shape[0])} != {self._dim} of previously added sketches."
            )
        if not bool(torch.isfinite(sketch).all().item()):
            raise ValueError(
                f"Non-finite values in sketch for config={config!r}, rollout_id={rollout_id!r}."
            )
        seen = self._rollouts.setdefault(config, set())
        if rollout_id in seen:
            raise ValueError(f"Rollout {rollout_id!r} was already added for config {config!r}.")
        seen.add(rollout_id)

        unit: Hashable = ("rollout", rollout_id) if group is None else ("group", group)
        vec = sketch.detach().to(device=self.storage_device, dtype=self.storage_dtype)
        sums = self._sums.setdefault(config, {})
        members = self._members.setdefault(config, {})
        if unit in sums:
            sums[unit] += vec
        else:
            sums[unit] = vec.clone()
            members[unit] = []
        members[unit].append(rollout_id)

    # -- inspection ---------------------------------------------------------------------------
    def configs(self) -> list[str]:
        """Configuration names in insertion order."""
        return list(self._sums.keys())

    def num_units(self, config: str) -> int:
        return len(self._sums.get(config, {}))

    def num_rollouts(self, config: str) -> int:
        return len(self._rollouts.get(config, ()))

    def unit_keys(self, config: str) -> list[Hashable]:
        if config not in self._sums:
            raise KeyError(f"Unknown config {config!r}; have {self.configs()}.")
        return list(self._sums[config].keys())

    def unit_matrix(self, config: str, unit_keys: Optional[Sequence[Hashable]] = None) -> torch.Tensor:
        """Unit vectors (group means) of `config` as a float64 `[G, k]` tensor on the storage device."""
        keys = self.unit_keys(config) if unit_keys is None else list(unit_keys)
        sums = self._sums[config]
        members = self._members[config]
        if not keys:
            return torch.zeros((0, self._dim or 0), dtype=torch.float64, device=self.storage_device)
        rows = [sums[key].to(torch.float64) / float(len(members[key])) for key in keys]
        return torch.stack(rows, dim=0)

    def _group_sizes(self, config: str) -> tuple[int, int]:
        sizes = [len(v) for v in self._members[config].values()]
        return (min(sizes), max(sizes)) if sizes else (0, 0)

    # -- statistics ---------------------------------------------------------------------------
    def signal_stats(self, config: Optional[str] = None, z: float = 2.0) -> dict[str, Any]:
        """Signal / noise of the mean gradient of one configuration (default: the exact one).

        With unit vectors u_1..u_G (see class docstring), ū their mean, μ = E[u]:

          * `signal_sq_naive` = ||ū||²; `signal_norm_naive` = ||ū||   (upward biased, see
            `mean_sq_norm_stats`)
          * `mc_var_of_mean` = V̂ = Σ||u_i - ū||² / (G(G-1)): Monte-Carlo variance of the mean of
            THESE G units (trace of covariance / G); `mc_std_of_mean` = sqrt(V̂).
            `per_unit_var` = G * V̂ is the variance of a single unit. To get the variance of the
            mean at another batch size N, use `per_unit_var / N`.
          * `signal_sq_unbiased` = ||ū||² - V̂ (unbiased for ||μ||², may be negative),
            `signal_sq_se`, `signal_sq_lower`, `signal_sq_upper`, and
            `signal_distinguishable_from_zero` (= unbiased > z * se). `signal_norm_unbiased` is
            sqrt(max(0, signal_sq_unbiased)).
          * `nsr_of_mean` = sqrt(V̂ / signal_sq_unbiased): noise-to-signal ratio of the G-unit mean
            (None when `signal_sq_unbiased <= 0`, i.e. the NSR is unbounded as far as the data
            can tell). `nsr_of_mean_naive` = sqrt(V̂ / ||ū||²) uses the biased signal and is
            therefore biased DOWN (it cannot be much above 1 even if the true signal is zero).
            `nsr_of_mean_lower` = sqrt(V̂ / signal_sq_upper) is a z-sigma lower confidence bound.
            `nsr_per_unit` = sqrt(G) * `nsr_of_mean`.

        Entries are None when there are too few units (variance needs G >= 2, standard errors
        G >= 3).
        """
        name = self.exact_name if config is None else config
        units = self.unit_matrix(name)
        if units.shape[0] == 0:
            raise ValueError(f"No sketches were added for config {name!r}.")
        base = mean_sq_norm_stats(units, z=z)
        g = base["num_units"]
        v = base["var_of_mean"]
        unb = base["mean_sq_unbiased"]
        upper = base["mean_sq_upper"]
        size_min, size_max = self._group_sizes(name)

        nsr = None
        nsr_naive = None
        nsr_lower = None
        if v is not None:
            if unb is not None and unb > 0.0:
                nsr = math.sqrt(v / unb)
            if base["mean_sq_naive"] > 0.0:
                nsr_naive = math.sqrt(v / base["mean_sq_naive"])
            if upper is not None and upper > 0.0:
                nsr_lower = math.sqrt(v / upper)

        return {
            "config": name,
            "num_units": g,
            "num_rollouts": self.num_rollouts(name),
            "group_size_min": size_min,
            "group_size_max": size_max,
            "signal_sq_naive": base["mean_sq_naive"],
            "signal_norm_naive": math.sqrt(max(0.0, base["mean_sq_naive"])),
            "mc_var_of_mean": v,
            "mc_std_of_mean": _safe_sqrt(v),
            "per_unit_var": None if v is None else v * g,
            "signal_sq_unbiased": unb,
            "signal_norm_unbiased": _safe_sqrt(unb),
            "signal_sq_se": base["mean_sq_se"],
            "signal_sq_lower": base["mean_sq_lower"],
            "signal_sq_upper": upper,
            "signal_distinguishable_from_zero": base["distinguishable_from_zero"],
            "nsr_of_mean": nsr,
            "nsr_of_mean_naive": nsr_naive,
            "nsr_of_mean_lower": nsr_lower,
            "nsr_per_unit": None if nsr is None else nsr * math.sqrt(g),
            "z": float(z),
        }

    def _paired_units(self, config: str, reference: str) -> tuple[torch.Tensor, torch.Tensor]:
        for name in (config, reference):
            if name not in self._sums:
                raise KeyError(f"Unknown config {name!r}; have {self.configs()}.")
        mem_c = {k: frozenset(v) for k, v in self._members[config].items()}
        mem_r = {k: frozenset(v) for k, v in self._members[reference].items()}
        if mem_c != mem_r:
            only_c = sorted(map(repr, set(mem_c) - set(mem_r)))[:5]
            only_r = sorted(map(repr, set(mem_r) - set(mem_c)))[:5]
            raise ValueError(
                f"Configs {config!r} and {reference!r} do not cover the same rollouts/units "
                f"(units only in {config!r}: {only_c}; only in {reference!r}: {only_r}; or the same "
                "units with different member rollouts). Mean-level bias needs paired gradients."
            )
        keys = self.unit_keys(reference)
        return self.unit_matrix(config, keys), self.unit_matrix(reference, keys)

    def bias_stats(self, config: str, reference: Optional[str] = None, z: float = 2.0) -> dict[str, Any]:
        """Bias of the MEAN gradient of `config` relative to the reference (exact) configuration.

        With paired unit vectors u_i (reference) and û_i (`config`), d_i = u_i - û_i:

          * `bias_sq_naive` = ||mean_i d_i||², `bias_norm_naive` its square root, and
            `rel_bias_naive` = ||mean_i(u_i - û_i)|| / ||mean_i u_i||: the plug-in values. BOTH
            numerator and denominator are upward biased by sampling noise (the numerator by the
            MC variance of mean(d), the denominator by that of mean(u)), so the ratio can be off
            in either direction.
          * `bias_var_of_mean` = MC variance of mean(d); `bias_sq_unbiased` = `bias_sq_naive` -
            `bias_var_of_mean` (unbiased for ||E d||², may be negative); `bias_sq_se` (jackknife);
            `bias_sq_upper` / `bias_sq_lower` = unbiased ± z*se;
            `bias_distinguishable_from_zero` = unbiased > z*se;
            `min_detectable_bias_sq` = z*se: roughly the smallest squared bias this sample could
            have told apart from zero (the statistical resolution of the bias measurement).
          * `rel_bias_unbiased` = sqrt(max(0, bias_sq_unbiased) / signal_sq_unbiased) and
            `rel_bias_upper` = sqrt(max(0, bias_sq_upper) / signal_sq_lower) (None when the
            relevant signal estimate is not positive, i.e. the reference signal itself is not
            resolved: then a RELATIVE bias cannot be stated).
          * `bias_to_var_ratio` = max(0, bias_sq_unbiased) / V̂_ref and `bias_to_var_ratio_upper`
            = max(0, bias_sq_upper) / V̂_ref, where V̂_ref is the reference `mc_var_of_mean` at
            the SAME number of units. This is the `bias_sq / mc_var` term of
            `cdwb.metrics.compute_mean_level_mse_ratio` (which also explains rescaling to the
            training batch size). `min_detectable_bias_to_var` = z*se / V̂_ref.
          * `approx_mc_var_of_mean`: MC variance of the mean of the approximate gradient.
          * `cosine_of_means_naive` = <ū, mean û> / (||ū|| ||mean û||) (plug-in; noise pulls it
            toward a value determined by the shared noise, not toward the truth) and
            `cosine_of_means_unbiased` = cross U-statistic Σ_{i != j} <u_i, û_j> / (G(G-1))
            divided by sqrt(signal_sq_unbiased(ref) * signal_sq_unbiased(config)); None unless
            both unbiased signals are positive. It is a ratio of unbiased estimates (consistent,
            not itself unbiased) and can fall outside [-1, 1] when the signals are poorly
            resolved.

        Raises:
            ValueError: if the two configurations do not cover exactly the same rollouts/units.
        """
        ref_name = self.exact_name if reference is None else reference
        approx_units, ref_units = self._paired_units(config, ref_name)
        if ref_units.shape[0] == 0:
            raise ValueError(f"No sketches were added for config {ref_name!r}.")
        g = int(ref_units.shape[0])
        diff_units = ref_units - approx_units

        d_stats = mean_sq_norm_stats(diff_units, z=z)
        r_stats = mean_sq_norm_stats(ref_units, z=z)
        a_stats = mean_sq_norm_stats(approx_units, z=z)

        bias_naive = d_stats["mean_sq_naive"]
        bias_unb = d_stats["mean_sq_unbiased"]
        bias_se = d_stats["mean_sq_se"]
        bias_upper = d_stats["mean_sq_upper"]
        v_ref = r_stats["var_of_mean"]
        sig_naive = r_stats["mean_sq_naive"]
        sig_unb = r_stats["mean_sq_unbiased"]
        sig_lower = r_stats["mean_sq_lower"]

        rel_naive = math.sqrt(bias_naive / sig_naive) if sig_naive > 0.0 else None
        rel_unb = None
        if bias_unb is not None and sig_unb is not None and sig_unb > 0.0:
            rel_unb = math.sqrt(max(0.0, bias_unb) / sig_unb)
        rel_upper = None
        if bias_upper is not None and sig_lower is not None and sig_lower > 0.0:
            rel_upper = math.sqrt(max(0.0, bias_upper) / sig_lower)

        ratio = None
        ratio_upper = None
        min_det_ratio = None
        if v_ref is not None and v_ref > 0.0:
            if bias_unb is not None:
                ratio = max(0.0, bias_unb) / v_ref
            if bias_upper is not None:
                ratio_upper = max(0.0, bias_upper) / v_ref
            if bias_se is not None:
                min_det_ratio = z * bias_se / v_ref

        # Cosine between mean gradients.
        mean_ref = ref_units.mean(dim=0)
        mean_apx = approx_units.mean(dim=0)
        dot_naive = float(torch.dot(mean_ref, mean_apx).item())
        apx_naive = a_stats["mean_sq_naive"]
        cos_naive = None
        if sig_naive > 0.0 and apx_naive > 0.0:
            cos_naive = max(-1.0, min(1.0, dot_naive / math.sqrt(sig_naive * apx_naive)))
        cos_unb = None
        if g >= 2:
            cross = ref_units @ approx_units.T  # [G, G]
            cross_off = float(cross.sum().item()) - float(torch.diagonal(cross).sum().item())
            dot_unb = cross_off / (g * (g - 1))
            apx_unb = a_stats["mean_sq_unbiased"]
            if sig_unb is not None and apx_unb is not None and sig_unb > 0.0 and apx_unb > 0.0:
                cos_unb = dot_unb / math.sqrt(sig_unb * apx_unb)

        return {
            "config": config,
            "reference": ref_name,
            "num_units": g,
            "bias_sq_naive": bias_naive,
            "bias_norm_naive": math.sqrt(max(0.0, bias_naive)),
            "bias_var_of_mean": d_stats["var_of_mean"],
            "bias_sq_unbiased": bias_unb,
            "bias_norm_unbiased": _safe_sqrt(bias_unb),
            "bias_sq_se": bias_se,
            "bias_sq_lower": d_stats["mean_sq_lower"],
            "bias_sq_upper": bias_upper,
            "bias_distinguishable_from_zero": d_stats["distinguishable_from_zero"],
            "min_detectable_bias_sq": None if bias_se is None else z * bias_se,
            "rel_bias_naive": rel_naive,
            "rel_bias_unbiased": rel_unb,
            "rel_bias_upper": rel_upper,
            "bias_to_var_ratio": ratio,
            "bias_to_var_ratio_upper": ratio_upper,
            "min_detectable_bias_to_var": min_det_ratio,
            "reference_mc_var_of_mean": v_ref,
            "approx_mc_var_of_mean": a_stats["var_of_mean"],
            "approx_signal_sq_naive": apx_naive,
            "approx_signal_sq_unbiased": a_stats["mean_sq_unbiased"],
            "cosine_of_means_naive": cos_naive,
            "cosine_of_means_unbiased": cos_unb,
            "z": float(z),
        }

    def report(self, z: float = 2.0) -> dict[str, Any]:
        """Full JSON-friendly report: `{"exact_name", "sketch", "signal", "configs": {name: bias_stats}}`.

        `signal` is `signal_stats(exact_name)`; `configs` has one `bias_stats` entry per
        non-reference configuration. A configuration that is not paired with the reference
        (different rollouts) gets `{"error": "..."}` instead of numbers.
        """
        if self.exact_name not in self._sums:
            raise ValueError(f"No sketches were added for the reference config {self.exact_name!r}.")
        out: dict[str, Any] = {
            "exact_name": self.exact_name,
            "sketch": self.sketch_info,
            "sketch_dim": self._dim,
            "signal": self.signal_stats(self.exact_name, z=z),
            "configs": {},
        }
        for name in self.configs():
            if name == self.exact_name:
                continue
            try:
                out["configs"][name] = self.bias_stats(name, z=z)
            except ValueError as err:
                out["configs"][name] = {"error": str(err)}
        return out

    # -- persistence --------------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        """Plain-python/tensor state (for `torch.save`), so a long run can be resumed."""
        return {
            "exact_name": self.exact_name,
            "sketch_info": self.sketch_info,
            "dim": self._dim,
            "sums": {c: dict(units) for c, units in self._sums.items()},
            "members": {c: {u: list(m) for u, m in units.items()} for c, units in self._members.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore state produced by `state_dict` (replaces the current contents)."""
        self.exact_name = state["exact_name"]
        self.sketch_info = state.get("sketch_info")
        self._dim = state.get("dim")
        self._sums = {
            c: {u: t.to(device=self.storage_device, dtype=self.storage_dtype) for u, t in units.items()}
            for c, units in state["sums"].items()
        }
        self._members = {c: {u: list(m) for u, m in units.items()} for c, units in state["members"].items()}
        self._rollouts = {
            c: {rid for members in units.values() for rid in members} for c, units in self._members.items()
        }
