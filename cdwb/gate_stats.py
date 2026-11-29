"""Statistical inference and verdict helpers shared by the evaluation scripts.

Uses NumPy and the Python standard library only (no SciPy dependency).

Why this module exists
----------------------
A gate script that prints point estimates and leaves the pass/fail call to the reader
can "pass" a bar the experiment cannot resolve (e.g. "within 0.5 accuracy points" judged
on 80 binary outcomes, where the standard error is above 5 points). Every helper here is
built so a script can emit a three-way verdict:

    PASS          the confidence interval clears the bar,
    FAIL          the confidence interval is entirely on the wrong side of the bar,
    INCONCLUSIVE  the interval straddles the bar, or the run is not interpretable at all
                  (a precondition failed, there is no data, the interval is undefined).

Contents
--------
- Normal / Student-t quantiles without scipy: `normal_ppf`, `normal_cdf`, `student_t_cdf`,
  `student_t_ppf`.
- `ConfidenceInterval`: the common return type of every interval function.
- Binary outcomes: `wilson_interval`, `mcnemar_exact`, `bonett_price_interval`,
  `newcombe_unpaired_diff_interval`, `paired_binary_comparison` (-> `PairedBinaryResult`).
- Real-valued per-item metrics: `mean_ci`, `paired_diff_ci` (optionally clustered).
- Rank correlation: `rankdata_average`, `spearman_rho`, `spearman_ci`.
- Decisions: `noninferiority_decision`, `superiority_decision`, `threshold_decision`,
  `overall_status`.
- Power: `n_required_unpaired_binary`, `mdd_unpaired_binary`, `n_required_paired_binary`,
  `mdd_paired_binary`, `n_required_mean`, `mdd_mean`, `mdd_from_se`,
  `binary_resolution_note`.
- Verdict structure: `Precondition`, `Criterion`, `GateVerdict`.

Conventions
-----------
- Differences are always (candidate - baseline) with "higher is better"; negate the metric
  first if lower is better.
- All intervals are two-sided at level `confidence`. A non-inferiority decision made with
  a two-sided 95% interval is therefore a one-sided test at 2.5%.
- Error policy. Arguments that are wrong regardless of the data (negative counts, alpha
  outside (0, 1), unknown method names, mismatched lengths) raise `ValueError`.
  Data-dependent degeneracy (no items, a single cluster, NaN values, constant inputs) never
  raises: it yields NaN bounds, and every decision function maps a non-finite bound to
  INCONCLUSIVE. A gate therefore cannot crash at the end of a long GPU run because the
  data came out degenerate, and it cannot PASS on an undefined interval either.
- Every resampling routine takes `seed` (int or `numpy.random.Generator`) and is
  deterministic for a fixed integer seed.
- No multiple-comparison correction is applied anywhere. A gate that reports k criteria
  at 95% each has a family-wise error rate above 5%; say so in the verdict notes if k is
  large.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any, Hashable, Optional, Sequence, Union

import numpy as np

__all__ = [
    "PASS",
    "FAIL",
    "INCONCLUSIVE",
    "STATUSES",
    "STATUS_RULE",
    "ConfidenceInterval",
    "PairedBinaryResult",
    "Precondition",
    "Criterion",
    "GateVerdict",
    "normal_ppf",
    "normal_cdf",
    "student_t_cdf",
    "student_t_ppf",
    "wilson_interval",
    "mcnemar_exact",
    "bonett_price_interval",
    "newcombe_unpaired_diff_interval",
    "paired_binary_comparison",
    "mean_ci",
    "paired_diff_ci",
    "rankdata_average",
    "spearman_rho",
    "spearman_ci",
    "noninferiority_decision",
    "superiority_decision",
    "threshold_decision",
    "overall_status",
    "n_required_unpaired_binary",
    "mdd_unpaired_binary",
    "n_required_paired_binary",
    "mdd_paired_binary",
    "n_required_mean",
    "mdd_mean",
    "mdd_from_se",
    "binary_resolution_note",
]

PASS = "PASS"
FAIL = "FAIL"
INCONCLUSIVE = "INCONCLUSIVE"
STATUSES: tuple[str, ...] = (PASS, FAIL, INCONCLUSIVE)

STATUS_RULE = (
    "any failed (or unchecked) precondition -> INCONCLUSIVE; else any FAIL criterion -> FAIL; "
    "else any INCONCLUSIVE criterion -> INCONCLUSIVE; else PASS "
    "(a verdict with no criteria is INCONCLUSIVE, never PASS)"
)

SeedLike = Union[int, np.random.Generator, None]
IntervalLike = Union["ConfidenceInterval", Sequence[float]]

# Upper bound on the number of elements of one bootstrap index matrix (bounds peak memory
# at roughly 8 bytes * this for the indices plus the same again for the gathered values).
_BOOT_CHUNK_ELEMS = 2_000_000

_STD_NORMAL = NormalDist()


# --------------------------------------------------------------------------------------
# Distribution helpers (no scipy)
# --------------------------------------------------------------------------------------


def normal_ppf(p: float) -> float:
    """Quantile function of the standard normal. `p` must lie strictly inside (0, 1)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"normal_ppf requires 0 < p < 1, got {p!r}")
    return _STD_NORMAL.inv_cdf(p)


def normal_cdf(x: float) -> float:
    """CDF of the standard normal."""
    return _STD_NORMAL.cdf(x)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz algorithm)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for a, b > 0 and 0 <= x <= 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: float) -> float:
    """CDF of Student's t distribution with `df` > 0 degrees of freedom."""
    if not df > 0:
        raise ValueError(f"student_t_cdf requires df > 0, got {df!r}")
    if math.isnan(t):
        return math.nan
    if math.isinf(t):
        return 1.0 if t > 0 else 0.0
    tail = 0.5 * _betainc(0.5 * df, 0.5, df / (df + t * t))
    return 1.0 - tail if t > 0 else tail


def student_t_ppf(p: float, df: float) -> float:
    """Quantile function of Student's t distribution (bisection on `student_t_cdf`).

    Accurate to about 1e-10 in t. `p` must lie strictly inside (0, 1) and `df` > 0.
    """
    if not (0.0 < p < 1.0):
        raise ValueError(f"student_t_ppf requires 0 < p < 1, got {p!r}")
    if not df > 0:
        raise ValueError(f"student_t_ppf requires df > 0, got {df!r}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -student_t_ppf(1.0 - p, df)
    lo, hi = 0.0, max(1.0, normal_ppf(p))
    while student_t_cdf(hi, df) < p:
        lo, hi = hi, hi * 2.0
        if hi > 1e300:
            return math.inf
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------------------
# Small internal utilities
# --------------------------------------------------------------------------------------


def _check_confidence(confidence: float) -> float:
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must lie strictly inside (0, 1), got {confidence!r}")
    return float(confidence)


def _check_alpha_power(alpha: float, power: float) -> None:
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly inside (0, 1), got {alpha!r}")
    if not (0.0 < power < 1.0):
        raise ValueError(f"power must lie strictly inside (0, 1), got {power!r}")


def _z_alpha_beta(alpha: float, power: float, two_sided: bool) -> tuple[float, float]:
    _check_alpha_power(alpha, power)
    z_a = normal_ppf(1.0 - alpha / 2.0 if two_sided else 1.0 - alpha)
    z_b = normal_ppf(power)
    return z_a, z_b


def _rng(seed: SeedLike) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def _jsonable(x: Any) -> Any:
    """Convert to strict-JSON-safe python objects (non-finite floats become None)."""
    if x is None or isinstance(x, (str, bool)):
        return x
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        xf = float(x)
        return xf if math.isfinite(xf) else None
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_jsonable(v) for v in x.tolist()]
    if hasattr(x, "to_dict"):
        return _jsonable(x.to_dict())
    return str(x)


def _fmt(x: Optional[float], digits: int = 4) -> str:
    if x is None:
        return "n/a"
    xf = float(x)
    if math.isnan(xf):
        return "nan"
    if math.isinf(xf):
        return "inf" if xf > 0 else "-inf"
    return f"{xf:.{digits}g}"


def _factorize(groups: Sequence[Hashable]) -> tuple[np.ndarray, int]:
    """Map arbitrary hashable group ids to codes 0..G-1 (first-appearance order)."""
    codes: dict[Hashable, int] = {}
    inv = np.empty(len(groups), dtype=np.int64)
    for i, g in enumerate(groups):
        if isinstance(g, np.generic):
            g = g.item()
        inv[i] = codes.setdefault(g, len(codes))
    return inv, len(codes)


def _as_group_list(groups: Optional[Sequence[Hashable]], n: int) -> Optional[list[Hashable]]:
    if groups is None:
        return None
    g = list(groups.tolist()) if isinstance(groups, np.ndarray) else list(groups)
    if len(g) != n:
        raise ValueError(f"groups has length {len(g)} but there are {n} items")
    return g


def _as_bounds(ci: IntervalLike) -> tuple[float, float]:
    if isinstance(ci, ConfidenceInterval):
        return float(ci.lo), float(ci.hi)
    lo, hi = ci  # type: ignore[misc]
    return float(lo), float(hi)


# --------------------------------------------------------------------------------------
# ConfidenceInterval
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfidenceInterval:
    """A point estimate with a two-sided confidence interval.

    Attributes:
        estimate: point estimate (NaN if there was no usable data).
        lo, hi: interval bounds. NaN when the interval is undefined (no data, or fewer
            than two independent resampling units); decision functions then return
            INCONCLUSIVE.
        confidence: nominal two-sided coverage, e.g. 0.95.
        method: short label of how the interval was computed.
        n: number of items that entered the estimate (after any NaN omission).
        n_units: number of independent units (clusters if `groups` was given, else `n`).
            A percentile bootstrap over fewer than about 10 units is anti-conservative;
            that is why `mean_ci` defaults to `method="conservative"`.
        se: standard error of the estimate where the method provides one, else None.
        n_dropped: number of non-finite items removed under `nan_policy="omit"`.
    """

    estimate: float
    lo: float
    hi: float
    confidence: float = 0.95
    method: str = ""
    n: int = 0
    n_units: int = 0
    se: Optional[float] = None
    n_dropped: int = 0

    @property
    def is_finite(self) -> bool:
        """True when estimate and both bounds are finite numbers."""
        return math.isfinite(self.estimate) and math.isfinite(self.lo) and math.isfinite(self.hi)

    @property
    def is_degenerate(self) -> bool:
        """True when the interval has zero width (all resampling units identical).

        A zero-width interval is a statement about the sample, not about the population;
        gates should treat it with suspicion (it is what two accidentally identical
        systems produce).
        """
        return self.is_finite and self.lo == self.hi

    @property
    def half_width(self) -> float:
        """Half the interval width (NaN if the bounds are undefined)."""
        return 0.5 * (self.hi - self.lo)

    def as_tuple(self) -> tuple[float, float]:
        """`(lo, hi)`."""
        return (self.lo, self.hi)

    def to_dict(self) -> dict[str, Any]:
        """Strict-JSON-safe dict (non-finite floats become None)."""
        return _jsonable(
            {
                "estimate": self.estimate,
                "lo": self.lo,
                "hi": self.hi,
                "confidence": self.confidence,
                "method": self.method,
                "n": self.n,
                "n_units": self.n_units,
                "se": self.se,
                "n_dropped": self.n_dropped,
            }
        )

    def __str__(self) -> str:
        units = f", units={self.n_units}" if self.n_units != self.n else ""
        return (
            f"{_fmt(self.estimate)} [{_fmt(self.lo)}, {_fmt(self.hi)}] "
            f"({100.0 * self.confidence:g}% {self.method}, n={self.n}{units})"
        )


def _nan_interval(
    confidence: float, method: str, *, estimate: float = math.nan, n: int = 0, n_units: int = 0,
    n_dropped: int = 0,
) -> ConfidenceInterval:
    return ConfidenceInterval(
        estimate=estimate, lo=math.nan, hi=math.nan, confidence=confidence, method=method,
        n=n, n_units=n_units, se=None, n_dropped=n_dropped,
    )


# --------------------------------------------------------------------------------------
# Binary outcomes
# --------------------------------------------------------------------------------------


def _wilson_bounds(successes: float, n: float, z: float) -> tuple[float, float]:
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    lo = 0.0 if successes == 0 else max(0.0, center - half)
    hi = 1.0 if successes == n else min(1.0, center + half)
    return lo, hi


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> ConfidenceInterval:
    """Wilson score interval for a binomial proportion (no continuity correction).

    Assumes the `n` trials are independent. For clustered binary outcomes (several
    rollouts of the same prompt) use `mean_ci(outcomes, groups=...)` instead.

    Args:
        successes: number of successes, 0 <= successes <= n.
        n: number of trials. `n == 0` returns an all-NaN interval (never raises).
        confidence: two-sided coverage in (0, 1).

    Returns:
        `ConfidenceInterval` with `estimate = successes / n`, `method = "wilson"`,
        `se = sqrt(p (1 - p) / n)`.
    """
    confidence = _check_confidence(confidence)
    successes, n = int(successes), int(n)
    if n < 0 or successes < 0 or successes > n:
        raise ValueError(f"need 0 <= successes <= n, got successes={successes}, n={n}")
    if n == 0:
        return _nan_interval(confidence, "wilson")
    z = normal_ppf(0.5 + confidence / 2.0)
    lo, hi = _wilson_bounds(successes, n, z)
    p = successes / n
    return ConfidenceInterval(
        estimate=p, lo=lo, hi=hi, confidence=confidence, method="wilson", n=n, n_units=n,
        se=math.sqrt(p * (1.0 - p) / n),
    )


def mcnemar_exact(n_candidate_only: int, n_baseline_only: int) -> float:
    """Exact two-sided McNemar test p-value from the two discordant counts.

    Under H0 (equal marginal accuracy) the number of candidate-only successes among the
    `b + c` discordant pairs is Binomial(b + c, 1/2). The p-value is
    `min(1, 2 * P(X <= min(b, c)))`, computed with exact integer arithmetic.

    Args:
        n_candidate_only: b, items the candidate got right and the baseline got wrong.
        n_baseline_only: c, items the baseline got right and the candidate got wrong.

    Returns:
        p-value in (0, 1]. Returns 1.0 when there are no discordant pairs.
    """
    b, c = int(n_candidate_only), int(n_baseline_only)
    if b < 0 or c < 0:
        raise ValueError(f"discordant counts must be non-negative, got {b}, {c}")
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    term = 1  # C(m, 0); updated by the exact recurrence C(m, i+1) = C(m, i) (m - i) / (i + 1)
    tail = 1
    for i in range(k):
        term = term * (m - i) // (i + 1)
        tail += term
    # Exact integer ratio -> float; 2 * tail / 2**m exceeds 1 only when b == c.
    return float(min(1.0, (2 * tail) / (1 << m)))


def bonett_price_interval(
    n_candidate_only: int, n_baseline_only: int, n: int, confidence: float = 0.95
) -> ConfidenceInterval:
    """Bonett-Price adjusted Wald interval for a difference of paired proportions.

    With b = candidate-only successes, c = baseline-only successes out of `n` pairs:
    `p12 = (b + 1) / (n + 2)`, `p21 = (c + 1) / (n + 2)` and the interval is
    `(p12 - p21) +/- z * sqrt((p12 + p21 - (p12 - p21)^2) / (n + 2))`, clipped to [-1, 1].

    Unlike a bootstrap it does NOT collapse to zero width when there are no discordant
    pairs, which is exactly the case in which two systems are accidentally identical.
    Assumes independent pairs (no cluster handling).

    Returns:
        `ConfidenceInterval` for (candidate - baseline) accuracy. `estimate` is the raw
        difference `(b - c) / n` (the interval is centred on the shrunk estimate).
    """
    confidence = _check_confidence(confidence)
    b, c, n = int(n_candidate_only), int(n_baseline_only), int(n)
    if b < 0 or c < 0 or n < 0 or b + c > n:
        raise ValueError(f"need b, c >= 0 and b + c <= n, got b={b}, c={c}, n={n}")
    if n == 0:
        return _nan_interval(confidence, "bonett-price")
    z = normal_ppf(0.5 + confidence / 2.0)
    p12 = (b + 1.0) / (n + 2.0)
    p21 = (c + 1.0) / (n + 2.0)
    d = p12 - p21
    se = math.sqrt(max(0.0, p12 + p21 - d * d) / (n + 2.0))
    return ConfidenceInterval(
        estimate=(b - c) / n, lo=max(-1.0, d - z * se), hi=min(1.0, d + z * se),
        confidence=confidence, method="bonett-price", n=n, n_units=n, se=se,
    )


def newcombe_unpaired_diff_interval(
    successes_candidate: int,
    n_candidate: int,
    successes_baseline: int,
    n_baseline: int,
    confidence: float = 0.95,
) -> ConfidenceInterval:
    """Newcombe hybrid-score interval for a difference of two INDEPENDENT proportions.

    Use this only when candidate and baseline were evaluated on different items; when
    they share items use `paired_binary_comparison`, which is much tighter.

    Returns:
        `ConfidenceInterval` for `p_candidate - p_baseline` (`n` = total items,
        `n_units` = the smaller arm). All-NaN if either arm is empty.
    """
    confidence = _check_confidence(confidence)
    k1, n1, k2, n2 = int(successes_candidate), int(n_candidate), int(successes_baseline), int(n_baseline)
    if min(k1, n1, k2, n2) < 0 or k1 > n1 or k2 > n2:
        raise ValueError("need 0 <= successes <= n for both arms")
    if n1 == 0 or n2 == 0:
        return _nan_interval(confidence, "newcombe-unpaired")
    z = normal_ppf(0.5 + confidence / 2.0)
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = _wilson_bounds(k1, n1, z)
    l2, u2 = _wilson_bounds(k2, n2, z)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return ConfidenceInterval(
        estimate=d, lo=max(-1.0, lo), hi=min(1.0, hi), confidence=confidence,
        method="newcombe-unpaired", n=n1 + n2, n_units=min(n1, n2),
        se=math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2),
    )


def _as_binary(x: Sequence[Any], name: str) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    arr = arr.astype(np.float64)
    if not np.all((arr == 0.0) | (arr == 1.0)):
        raise ValueError(f"{name} must contain only binary outcomes (0/1 or False/True)")
    return arr


@dataclass(frozen=True)
class PairedBinaryResult:
    """Result of `paired_binary_comparison` (candidate vs baseline on the same items).

    Attributes:
        n: number of paired items.
        acc_candidate, acc_baseline: per-system accuracy intervals — Wilson intervals when
            `groups is None`, or cluster-aware conservative `mean_ci` intervals (bounded in
            `[0, 1]`) when `groups` is provided.
        diff: (candidate - baseline) accuracy with the seeded paired (cluster) bootstrap
            percentile interval.
        diff_analytic: analytic interval for the same difference — Bonett-Price when
            `groups is None`, or cluster-unit Bonett-Price unioned with cluster Student-t when
            `groups` is provided — widened to the exact one-sided Clopper-Pearson boundary
            `1 - ((1 - confidence)/2)^(1 / n_units)` whenever a discordant cell is zero so
            rare/zero discordance cannot certify non-inferiority above the nominal one-sided
            error rate `(1 - confidence)/2`.
        diff_conservative: union of `diff` and `diff_analytic` (smallest lo, largest hi).
            USE THIS ONE FOR GATE DECISIONS: protects against both bootstrap zero-width
            collapse and intra-cluster correlation.
        n_both_correct, n_candidate_only, n_baseline_only, n_both_wrong: the 2x2 table.
        discordant_rate: `(n_candidate_only + n_baseline_only) / n`.
        discordant_rate_upper: upper bound on the discordant rate — Wilson upper bound on `n`
            when `groups is None`, or cluster-unit upper bound on `n_units` clusters when
            `groups` is provided.
        mcnemar_p: exact two-sided McNemar p-value when `groups is None`; `NaN` when `groups`
            is provided because exact McNemar assumes independent pairs.
    """

    n: int
    acc_candidate: ConfidenceInterval
    acc_baseline: ConfidenceInterval
    diff: ConfidenceInterval
    diff_analytic: ConfidenceInterval
    diff_conservative: ConfidenceInterval
    n_both_correct: int
    n_candidate_only: int
    n_baseline_only: int
    n_both_wrong: int
    discordant_rate: float
    discordant_rate_upper: float
    mcnemar_p: float

    def to_dict(self) -> dict[str, Any]:
        """Strict-JSON-safe dict."""
        return _jsonable(
            {
                "n": self.n,
                "acc_candidate": self.acc_candidate.to_dict(),
                "acc_baseline": self.acc_baseline.to_dict(),
                "diff": self.diff.to_dict(),
                "diff_analytic": self.diff_analytic.to_dict(),
                "diff_conservative": self.diff_conservative.to_dict(),
                "n_both_correct": self.n_both_correct,
                "n_candidate_only": self.n_candidate_only,
                "n_baseline_only": self.n_baseline_only,
                "n_both_wrong": self.n_both_wrong,
                "discordant_rate": self.discordant_rate,
                "discordant_rate_upper": self.discordant_rate_upper,
                "mcnemar_p": self.mcnemar_p,
            }
        )


def paired_binary_comparison(
    candidate: Sequence[Any],
    baseline: Sequence[Any],
    *,
    groups: Optional[Sequence[Hashable]] = None,
    confidence: float = 0.95,
    n_boot: int = 10_000,
    seed: SeedLike = 0,
) -> PairedBinaryResult:
    """Compare two systems evaluated on the SAME items with binary outcomes.

    Args:
        candidate: shape [n], 0/1 or bool; outcome of the candidate system on item i.
        baseline: shape [n], 0/1 or bool; outcome of the baseline on the same item i.
        groups: optional shape [n] hashable ids; items sharing an id (e.g. several samples
            of one prompt) are resampled together in the bootstrap.
        confidence: two-sided coverage of every interval.
        n_boot: number of bootstrap replicates.
        seed: int or `numpy.random.Generator`; a fixed int gives identical results.

    Returns:
        `PairedBinaryResult`. Use `.diff_conservative` for gate decisions (see the class
        docstring). With `n == 0` every interval is NaN and `mcnemar_p` is 1.0.
    """
    confidence = _check_confidence(confidence)
    cand = _as_binary(candidate, "candidate")
    base = _as_binary(baseline, "baseline")
    if cand.size != base.size:
        raise ValueError(f"candidate has {cand.size} items but baseline has {base.size}")
    n = int(cand.size)
    n11 = int(np.sum((cand == 1) & (base == 1)))
    n10 = int(np.sum((cand == 1) & (base == 0)))
    n01 = int(np.sum((cand == 0) & (base == 1)))
    n00 = n - n11 - n10 - n01

    diff_boot = mean_ci(
        cand - base, groups=groups, confidence=confidence, method="bootstrap", n_boot=n_boot, seed=seed
    )
    est_diff = (n10 - n01) / n if n > 0 else float("nan")
    n_units = diff_boot.n_units if groups is not None else n
    # Exact one-sided Clopper-Pearson boundary width for 0 observed losses/wins across n_units
    # independent units at one-sided level alpha/2 = (1 - confidence)/2:
    # P(0 events | p = cp_zero) = (1 - cp_zero)^n_units = alpha/2.
    cp_zero = (
        1.0 - ((1.0 - confidence) / 2.0) ** (1.0 / n_units)
        if n_units > 0
        else float("nan")
    )

    if groups is None:
        diff_an = bonett_price_interval(n10, n01, n, confidence)
        if diff_an.is_finite and math.isfinite(cp_zero):
            lo_adj = max(-1.0, min(diff_an.lo, est_diff - cp_zero)) if n01 == 0 else diff_an.lo
            hi_adj = min(1.0, max(diff_an.hi, est_diff + cp_zero)) if n10 == 0 else diff_an.hi
            if lo_adj != diff_an.lo or hi_adj != diff_an.hi:
                diff_an = ConfidenceInterval(
                    estimate=diff_an.estimate,
                    lo=lo_adj,
                    hi=hi_adj,
                    confidence=confidence,
                    method="bonett-price+cp-boundary",
                    n=n,
                    n_units=n,
                    se=diff_an.se,
                )
        an_label = diff_an.method
    else:
        # Cluster-aware analytical floor: scale discordant counts to the number of independent
        # clusters G, union with cluster Student-t, and enforce exact Clopper-Pearson zero-event
        # boundary on G independent clusters so intra-cluster duplication cannot manufacture precision.
        if n == 0 or n_units <= 0:
            diff_an = _nan_interval(confidence, "cluster-bonett-price", n=n, n_units=n_units)
        else:
            z = normal_ppf(0.5 + confidence / 2.0)
            b_eff = float(n_units) * (n10 / n)
            c_eff = float(n_units) * (n01 / n)
            p12 = (b_eff + 1.0) / (n_units + 2.0)
            p21 = (c_eff + 1.0) / (n_units + 2.0)
            d_adj = p12 - p21
            se_bp = math.sqrt(max(0.0, p12 + p21 - d_adj * d_adj) / (n_units + 2.0))
            lo_an = max(-1.0, d_adj - z * se_bp)
            hi_an = min(1.0, d_adj + z * se_bp)
            se_an = se_bp
            if n_units >= 2:
                diff_t = mean_ci(cand - base, groups=groups, confidence=confidence, method="t")
                if diff_t.is_finite:
                    lo_an = max(-1.0, min(lo_an, diff_t.lo))
                    hi_an = min(1.0, max(hi_an, diff_t.hi))
                    if diff_t.se is not None:
                        se_an = max(se_an, diff_t.se)
            if n01 == 0 and math.isfinite(cp_zero):
                lo_an = max(-1.0, min(lo_an, est_diff - cp_zero))
            if n10 == 0 and math.isfinite(cp_zero):
                hi_an = min(1.0, max(hi_an, est_diff + cp_zero))
            diff_an = ConfidenceInterval(
                estimate=est_diff,
                lo=lo_an,
                hi=hi_an,
                confidence=confidence,
                method="cluster-bonett-price",
                n=n,
                n_units=n_units,
                se=se_an,
            )
        an_label = "cluster-bonett-price"

    if diff_boot.is_finite and diff_an.is_finite:
        ses = [s for s in (diff_boot.se, diff_an.se) if s is not None]
        diff_cons = ConfidenceInterval(
            estimate=diff_boot.estimate, lo=min(diff_boot.lo, diff_an.lo), hi=max(diff_boot.hi, diff_an.hi),
            confidence=confidence, method=f"union({diff_boot.method}, {an_label})", n=n,
            n_units=diff_boot.n_units, se=max(ses) if ses else None,
        )
    else:
        diff_cons = _nan_interval(
            confidence, f"union({diff_boot.method}, {an_label})", estimate=diff_boot.estimate, n=n,
            n_units=diff_boot.n_units,
        )

    if groups is None:
        disc = wilson_interval(n10 + n01, n, confidence)
        disc_rate = disc.estimate
        disc_upper = max(disc.hi, cp_zero) if (n10 + n01 == 0 and n > 0 and math.isfinite(cp_zero)) else disc.hi
        acc_cand = wilson_interval(n11 + n10, n, confidence)
        acc_base = wilson_interval(n11 + n01, n, confidence)
        mcnemar_p = mcnemar_exact(n10, n01)
    else:
        disc_rate = (n10 + n01) / n if n > 0 else float("nan")
        if n == 0 or n_units <= 0:
            disc_upper = float("nan")
            acc_cand = _nan_interval(confidence, "cluster-mean", n=n, n_units=n_units)
            acc_base = _nan_interval(confidence, "cluster-mean", n=n, n_units=n_units)
        else:
            # Cluster-level discordance upper bound using the fraction of clusters containing
            # any discordant pair (and exact Clopper-Pearson zero floor on n_units clusters).
            g_arr = np.asarray(list(groups), dtype=object)
            any_disc_clusters = 0
            for g_id in dict.fromkeys(g_arr.tolist()):
                idx_g = g_arr == g_id
                if bool(np.any(cand[idx_g] != base[idx_g])):
                    any_disc_clusters += 1
            disc_w = wilson_interval(any_disc_clusters, n_units, confidence)
            disc_upper = max(disc_w.hi, cp_zero) if any_disc_clusters == 0 else disc_w.hi

            def _cluster_prop_ci(arr: np.ndarray) -> ConfidenceInterval:
                ci_m = mean_ci(arr, groups=groups, confidence=confidence, method="conservative", n_boot=n_boot, seed=seed)
                if not ci_m.is_finite:
                    return ci_m
                return ConfidenceInterval(
                    estimate=ci_m.estimate,
                    lo=max(0.0, ci_m.lo),
                    hi=min(1.0, ci_m.hi),
                    confidence=confidence,
                    method=ci_m.method,
                    n=n,
                    n_units=n_units,
                    se=ci_m.se,
                )

            acc_cand = _cluster_prop_ci(cand)
            acc_base = _cluster_prop_ci(base)
        # Exact McNemar assumes independent paired observations and is invalid under clustering.
        mcnemar_p = float("nan")

    return PairedBinaryResult(
        n=n,
        acc_candidate=acc_cand,
        acc_baseline=acc_base,
        diff=diff_boot,
        diff_analytic=diff_an,
        diff_conservative=diff_cons,
        n_both_correct=n11,
        n_candidate_only=n10,
        n_baseline_only=n01,
        n_both_wrong=n00,
        discordant_rate=disc_rate,
        discordant_rate_upper=disc_upper,
        mcnemar_p=mcnemar_p,
    )


# --------------------------------------------------------------------------------------
# Means of real-valued per-item metrics (optionally clustered)
# --------------------------------------------------------------------------------------

_MEAN_METHODS = ("conservative", "bootstrap", "t")
_NAN_POLICIES = ("propagate", "omit", "raise")


def _bootstrap_ratio_means(
    sums: np.ndarray, counts: np.ndarray, n_boot: int, rng: np.random.Generator
) -> np.ndarray:
    """Bootstrap replicates of sum(values) / sum(counts) resampling whole units.

    Args:
        sums: [G] per-unit sum of values.
        counts: [G] per-unit number of items.

    Returns:
        [n_boot] replicate means. Index matrices are generated in chunks so that peak
        memory stays bounded for large G.
    """
    g = int(sums.size)
    out = np.empty(n_boot, dtype=np.float64)
    chunk = max(1, min(n_boot, _BOOT_CHUNK_ELEMS // max(g, 1)))
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        idx = rng.integers(0, g, size=(b, g))
        out[start : start + b] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return out


def mean_ci(
    values: Sequence[float],
    *,
    groups: Optional[Sequence[Hashable]] = None,
    confidence: float = 0.95,
    method: str = "conservative",
    n_boot: int = 10_000,
    seed: SeedLike = 0,
    nan_policy: str = "propagate",
) -> ConfidenceInterval:
    """Confidence interval for the mean of a per-item real-valued metric.

    The estimand is the plain mean over items. If `groups` is given, items sharing a
    group id are treated as one correlated cluster (e.g. rollouts of the same prompt):
    the bootstrap resamples whole clusters, and the t interval uses the between-cluster
    variance of the ratio estimator sum(values) / sum(cluster sizes).

    Args:
        values: shape [n] real values (flattened if not 1-D).
        groups: optional shape [n] hashable cluster ids.
        confidence: two-sided coverage in (0, 1).
        method:
            - "bootstrap": seeded percentile (cluster) bootstrap. Anti-conservative with
              fewer than about 10 units.
            - "t": Student-t interval with (units - 1) degrees of freedom on the
              cluster-robust standard error. Assumes roughly normal unit means.
            - "conservative" (default): union of the two (smallest lo, largest hi). Costs
              almost nothing when units are many and protects the small-unit case.
        n_boot: number of bootstrap replicates.
        seed: int or `numpy.random.Generator`; a fixed int gives identical results.
        nan_policy: what to do with non-finite values.
            - "propagate" (default): the result has NaN estimate and bounds, so every
              decision built on it is INCONCLUSIVE. Nothing is dropped silently.
            - "omit": drop them (and their group ids); the count is in `.n_dropped`.
            - "raise": `ValueError`.

    Returns:
        `ConfidenceInterval`. Bounds are NaN (estimate kept) when there are fewer than two
        units, because one unit carries no information about sampling variability.
    """
    confidence = _check_confidence(confidence)
    if method not in _MEAN_METHODS:
        raise ValueError(f"method must be one of {_MEAN_METHODS}, got {method!r}")
    if nan_policy not in _NAN_POLICIES:
        raise ValueError(f"nan_policy must be one of {_NAN_POLICIES}, got {nan_policy!r}")
    if int(n_boot) < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot!r}")
    n_boot = int(n_boot)

    x = np.asarray(values, dtype=np.float64).reshape(-1)
    glist = _as_group_list(groups, int(x.size))
    label = method if glist is None else f"cluster-{method}"

    finite = np.isfinite(x)
    n_dropped = 0
    if not bool(finite.all()):
        if nan_policy == "raise":
            raise ValueError(f"{int((~finite).sum())} non-finite value(s) in input")
        if nan_policy == "propagate":
            n_units = int(x.size) if glist is None else _factorize(glist)[1]
            return _nan_interval(confidence, label, n=int(x.size), n_units=n_units)
        n_dropped = int((~finite).sum())
        x = x[finite]
        if glist is not None:
            glist = [g for g, keep in zip(glist, finite.tolist()) if keep]

    n = int(x.size)
    if n == 0:
        return _nan_interval(confidence, label, n_dropped=n_dropped)

    if glist is None:
        sums, counts, n_units = x, np.ones(n, dtype=np.float64), n
    else:
        inv, n_units = _factorize(glist)
        sums = np.bincount(inv, weights=x, minlength=n_units).astype(np.float64)
        counts = np.bincount(inv, minlength=n_units).astype(np.float64)

    est = float(x.mean())
    if n_units < 2:
        return _nan_interval(confidence, label, estimate=est, n=n, n_units=n_units, n_dropped=n_dropped)

    alpha = 1.0 - confidence
    lo_t = hi_t = se_t = math.nan
    lo_b = hi_b = se_b = math.nan
    if method in ("t", "conservative"):
        resid = (sums - est * counts) / float(counts.mean())
        se_t = float(resid.std(ddof=1)) / math.sqrt(n_units)
        tq = student_t_ppf(1.0 - alpha / 2.0, n_units - 1)
        lo_t, hi_t = est - tq * se_t, est + tq * se_t
    if method in ("bootstrap", "conservative"):
        reps = _bootstrap_ratio_means(sums, counts, n_boot, _rng(seed))
        lo_b, hi_b = (float(v) for v in np.quantile(reps, [alpha / 2.0, 1.0 - alpha / 2.0]))
        se_b = float(reps.std(ddof=1)) if n_boot > 1 else math.nan

    if method == "t":
        lo, hi, se = lo_t, hi_t, se_t
    elif method == "bootstrap":
        lo, hi, se = lo_b, hi_b, se_b
    else:
        lo, hi = min(lo_t, lo_b), max(hi_t, hi_b)
        se = max(se_t, se_b) if math.isfinite(se_b) else se_t
    return ConfidenceInterval(
        estimate=est, lo=lo, hi=hi, confidence=confidence, method=label, n=n, n_units=n_units,
        se=se if math.isfinite(se) else None, n_dropped=n_dropped,
    )


def paired_diff_ci(
    candidate: Sequence[float],
    baseline: Sequence[float],
    *,
    groups: Optional[Sequence[Hashable]] = None,
    confidence: float = 0.95,
    method: str = "conservative",
    n_boot: int = 10_000,
    seed: SeedLike = 0,
    nan_policy: str = "propagate",
) -> ConfidenceInterval:
    """Confidence interval for mean(candidate_i - baseline_i) over paired items.

    Both inputs have shape [n] and item i of each refers to the same rollout / prompt.
    All other arguments behave exactly as in `mean_ci` (an item is non-finite if either
    member of the pair is).
    """
    a = np.asarray(candidate, dtype=np.float64).reshape(-1)
    b = np.asarray(baseline, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        raise ValueError(f"candidate has {a.size} items but baseline has {b.size}")
    with np.errstate(invalid="ignore"):
        d = a - b
    return mean_ci(
        d, groups=groups, confidence=confidence, method=method, n_boot=n_boot, seed=seed, nan_policy=nan_policy
    )


# --------------------------------------------------------------------------------------
# Spearman rank correlation
# --------------------------------------------------------------------------------------


def rankdata_average(x: Sequence[float]) -> np.ndarray:
    """Ranks 1..n of a 1-D array; tied values all receive the average of their ranks."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sx = arr[order]
    is_new = np.concatenate(([True], sx[1:] != sx[:-1]))
    starts = np.flatnonzero(is_new)
    ends = np.append(starts[1:], n)
    avg_rank = 0.5 * (starts + ends - 1) + 1.0
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = avg_rank[np.cumsum(is_new) - 1]
    return ranks


def _spearman_finite(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return math.nan
    rx = rankdata_average(x)
    ry = rankdata_average(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = math.sqrt(float(rx @ rx) * float(ry @ ry))
    if denom == 0.0:
        return math.nan
    return float(max(-1.0, min(1.0, float(rx @ ry) / denom)))


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation with ties handled by average ranks.

    Computed as the Pearson correlation of the average ranks (the tie-correct definition).

    Args:
        x, y: shape [n] each.

    Returns:
        rho in [-1, 1]; NaN if n < 2, if either input is constant, or if any value is
        non-finite.
    """
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    b = np.asarray(y, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        raise ValueError(f"x has {a.size} items but y has {b.size}")
    if not (bool(np.isfinite(a).all()) and bool(np.isfinite(b).all())):
        return math.nan
    return _spearman_finite(a, b)


def spearman_ci(
    x: Sequence[float],
    y: Sequence[float],
    *,
    groups: Optional[Sequence[Hashable]] = None,
    confidence: float = 0.95,
    n_boot: int = 2_000,
    seed: SeedLike = 0,
    nan_policy: str = "propagate",
) -> ConfidenceInterval:
    """Spearman rank correlation with a seeded, deliberately conservative bootstrap interval.

    Pairs (x_i, y_i) are resampled with replacement; with `groups`, whole clusters of
    pairs are resampled together.

    Bootstrap replicates of a rank correlation are biased towards zero (a resample holds
    fewer distinct units, and duplicated units create ties), strongly so when |rho| is
    near 1 or units are few: the plain percentile interval can then exclude the estimate
    itself. The reported interval is therefore the union of the percentile interval and
    the bias-corrected (BC) percentile interval, extended if necessary to contain the
    estimate. It is at least as wide as either and never lies entirely on one side of rho.

    Args:
        x, y: shape [n] each.
        groups: optional shape [n] hashable cluster ids.
        confidence: two-sided coverage.
        n_boot: number of bootstrap replicates (each one re-ranks, so this is a Python
            loop: about 2000 replicates of a few thousand pairs takes well under a second).
        seed: int or `numpy.random.Generator`.
        nan_policy: "propagate" (default; any non-finite pair gives an all-NaN result),
            "omit" (drop such pairs, counted in `.n_dropped`) or "raise".

    Returns:
        `ConfidenceInterval` with `estimate = rho`. Bounds are NaN when there are fewer
        than 3 units, when rho itself is undefined, or when more than 10% of the bootstrap
        replicates were undefined (a resample with a constant column), since the surviving
        replicates would then be a biased sample. The interval is approximate for small
        n; treat intervals from fewer than about 10 units as indicative only.
    """
    confidence = _check_confidence(confidence)
    if nan_policy not in _NAN_POLICIES:
        raise ValueError(f"nan_policy must be one of {_NAN_POLICIES}, got {nan_policy!r}")
    if int(n_boot) < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot!r}")
    n_boot = int(n_boot)
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    b = np.asarray(y, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        raise ValueError(f"x has {a.size} items but y has {b.size}")
    glist = _as_group_list(groups, int(a.size))
    label = "spearman-bootstrap-bc" if glist is None else "spearman-cluster-bootstrap-bc"

    finite = np.isfinite(a) & np.isfinite(b)
    n_dropped = 0
    if not bool(finite.all()):
        if nan_policy == "raise":
            raise ValueError(f"{int((~finite).sum())} non-finite pair(s) in input")
        if nan_policy == "propagate":
            n_units = int(a.size) if glist is None else _factorize(glist)[1]
            return _nan_interval(confidence, label, n=int(a.size), n_units=n_units)
        n_dropped = int((~finite).sum())
        a, b = a[finite], b[finite]
        if glist is not None:
            glist = [g for g, keep in zip(glist, finite.tolist()) if keep]

    n = int(a.size)
    if n == 0:
        return _nan_interval(confidence, label, n_dropped=n_dropped)
    rho = _spearman_finite(a, b)
    if glist is None:
        n_units = n
        members: Optional[list[np.ndarray]] = None
    else:
        inv, n_units = _factorize(glist)
        order = np.argsort(inv, kind="mergesort")
        bounds = np.searchsorted(inv[order], np.arange(n_units + 1))
        members = [order[bounds[k] : bounds[k + 1]] for k in range(n_units)]
    if n_units < 3 or not math.isfinite(rho):
        return _nan_interval(confidence, label, estimate=rho, n=n, n_units=n_units, n_dropped=n_dropped)

    rng = _rng(seed)
    reps = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        pick = rng.integers(0, n_units, size=n_units)
        idx = pick if members is None else np.concatenate([members[k] for k in pick.tolist()])
        reps[i] = _spearman_finite(a[idx], b[idx])
    ok = np.isfinite(reps)
    if float(ok.mean()) < 0.9:
        return _nan_interval(confidence, label, estimate=rho, n=n, n_units=n_units, n_dropped=n_dropped)
    alpha = 1.0 - confidence
    vals = reps[ok]
    lo_p, hi_p = (float(v) for v in np.quantile(vals, [alpha / 2.0, 1.0 - alpha / 2.0]))
    # Bias-corrected (BC) percentiles: z0 measures how far the bootstrap median sits from rho.
    below = (float(np.sum(vals < rho)) + 0.5 * float(np.sum(vals == rho))) / vals.size
    below = min(max(below, 0.5 / vals.size), 1.0 - 0.5 / vals.size)
    z0 = normal_ppf(below)
    zq = normal_ppf(1.0 - alpha / 2.0)
    lo_bc, hi_bc = (
        float(v) for v in np.quantile(vals, [normal_cdf(2.0 * z0 - zq), normal_cdf(2.0 * z0 + zq)])
    )
    lo, hi = min(lo_p, lo_bc, rho), max(hi_p, hi_bc, rho)
    se = float(vals.std(ddof=1)) if vals.size > 1 else None
    return ConfidenceInterval(
        estimate=rho, lo=lo, hi=hi, confidence=confidence, method=label, n=n, n_units=n_units,
        se=se, n_dropped=n_dropped,
    )


# --------------------------------------------------------------------------------------
# Decisions
# --------------------------------------------------------------------------------------


def noninferiority_decision(ci: IntervalLike, margin: float) -> str:
    """Three-way non-inferiority decision from the CI of (candidate - baseline).

    Higher is better. The candidate is non-inferior if it is worse than the baseline by
    less than `margin`.

    Args:
        ci: `ConfidenceInterval` or `(lo, hi)` for (candidate - baseline).
        margin: non-negative tolerance in the metric's own units (0.005 = half an
            accuracy point when accuracies are fractions).

    Returns:
        PASS if `lo > -margin`; FAIL if `hi < -margin`; otherwise INCONCLUSIVE (the
        interval contains `-margin`, or a bound is non-finite). With a two-sided 95%
        interval the PASS branch is a one-sided test at 2.5%.
    """
    margin = float(margin)
    if not margin >= 0.0:
        raise ValueError(f"margin must be >= 0, got {margin!r}")
    lo, hi = _as_bounds(ci)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return INCONCLUSIVE
    if lo > -margin:
        return PASS
    if hi < -margin:
        return FAIL
    return INCONCLUSIVE


def superiority_decision(ci: IntervalLike, min_gap: float = 0.0) -> str:
    """Three-way superiority decision from the CI of (candidate - baseline).

    Args:
        ci: `ConfidenceInterval` or `(lo, hi)` for (candidate - baseline), higher is better.
        min_gap: required advantage in the metric's own units (0 = "strictly better").

    Returns:
        PASS if `lo > min_gap`; FAIL if `hi < min_gap`; otherwise INCONCLUSIVE (including
        any non-finite bound).
    """
    return threshold_decision(ci, float(min_gap), direction="above")


def threshold_decision(ci: IntervalLike, threshold: float, direction: str = "above") -> str:
    """Three-way decision for an absolute bar on a single quantity.

    Args:
        ci: `ConfidenceInterval` or `(lo, hi)` of the quantity.
        threshold: the bar.
        direction: "above" when the quantity must exceed the bar (e.g. cosine > 0.9),
            "below" when it must stay under it (e.g. relative error < 0.3).

    Returns:
        direction "above": PASS if `lo > threshold`, FAIL if `hi < threshold`;
        direction "below": PASS if `hi < threshold`, FAIL if `lo > threshold`;
        otherwise INCONCLUSIVE (the interval contains the bar, or a bound is non-finite).
    """
    if direction not in ("above", "below"):
        raise ValueError(f"direction must be 'above' or 'below', got {direction!r}")
    threshold = float(threshold)
    lo, hi = _as_bounds(ci)
    if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(threshold)):
        return INCONCLUSIVE
    if direction == "above":
        if lo > threshold:
            return PASS
        if hi < threshold:
            return FAIL
    else:
        if hi < threshold:
            return PASS
        if lo > threshold:
            return FAIL
    return INCONCLUSIVE


def overall_status(preconditions_passed: Sequence[Any], criterion_statuses: Sequence[str]) -> str:
    """The explicit gate status rule (see `STATUS_RULE`).

    Args:
        preconditions_passed: one entry per precondition; only the literal `True` (or a
            numpy True) counts as passed. `False` and `None` ("could not be checked")
            both count as failed.
        criterion_statuses: one of PASS / FAIL / INCONCLUSIVE per criterion.

    Returns:
        1. INCONCLUSIVE if any precondition is not passed (regardless of the criteria:
           a run that is not interpretable can neither pass nor fail);
        2. else FAIL if any criterion is FAIL;
        3. else INCONCLUSIVE if any criterion is INCONCLUSIVE;
        4. else INCONCLUSIVE if there are no criteria at all (nothing was tested, so a
           PASS would be vacuous);
        5. else PASS.
    """
    statuses = list(criterion_statuses)
    for s in statuses:
        if s not in STATUSES:
            raise ValueError(f"criterion status must be one of {STATUSES}, got {s!r}")
    if any(not _is_true(p) for p in preconditions_passed):
        return INCONCLUSIVE
    if any(s == FAIL for s in statuses):
        return FAIL
    if any(s == INCONCLUSIVE for s in statuses):
        return INCONCLUSIVE
    if not statuses:
        return INCONCLUSIVE
    return PASS


def _is_true(x: Any) -> bool:
    return isinstance(x, (bool, np.bool_)) and bool(x)


def _coerce_passed(passed: Any) -> tuple[Optional[bool], str]:
    """Strictly coerce a precondition flag to True / False / None, plus a problem note."""
    if passed is None:
        return None, ""
    if isinstance(passed, (bool, np.bool_)):
        return bool(passed), ""
    item = getattr(passed, "item", None)
    if callable(item):
        try:
            value = item()
        except Exception:  # noqa: BLE001 - e.g. a multi-element tensor
            value = None
        if isinstance(value, (bool, np.bool_)):
            return bool(value), ""
    return None, f"precondition flag was a {type(passed).__name__}, not a bool; treated as not checked"


# --------------------------------------------------------------------------------------
# Power helpers
# --------------------------------------------------------------------------------------

_DIRECTIONS = ("worst", "increase", "decrease")


def _n_unpaired_cont(p1: float, p2: float, z_a: float, z_b: float) -> float:
    """Continuous per-arm n for H0: p1 == p2 (pooled-variance normal approximation)."""
    pbar = 0.5 * (p1 + p2)
    num = z_a * math.sqrt(2.0 * pbar * (1.0 - pbar)) + z_b * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    return num * num / ((p1 - p2) ** 2)


def _unpaired_alternatives(p_baseline: float, diff: float, direction: str) -> list[float]:
    """Feasible candidate proportions at distance `diff` from the baseline."""
    alts: list[float] = []
    if direction in ("worst", "increase") and p_baseline + diff <= 1.0 + 1e-12:
        alts.append(min(1.0, p_baseline + diff))
    if direction in ("worst", "decrease") and p_baseline - diff >= -1e-12:
        alts.append(max(0.0, p_baseline - diff))
    return alts


def n_required_unpaired_binary(
    diff: float,
    p_baseline: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
    direction: str = "worst",
) -> float:
    """Items PER ARM needed to detect an accuracy difference between two independent arms.

    Normal approximation with pooled variance under H0 (Fleiss, no continuity correction):
    `n = (z_a sqrt(2 pbar qbar) + z_b sqrt(p1 q1 + p2 q2))^2 / diff^2`,
    `pbar = (p1 + p2) / 2`. Textbook check: 0.10 vs 0.15 at two-sided alpha 0.05 and
    power 0.80 needs 686 per arm.

    Read as a non-inferiority requirement, the same number is approximately the n at
    which a two-sided (1 - alpha) interval excludes a margin of size `diff` with
    probability `power` when the true difference is zero.

    Args:
        diff: absolute difference to resolve, as a fraction (0.005 = half a point), > 0.
        p_baseline: baseline accuracy in [0, 1].
        alpha, power, two_sided: test level, target power, sidedness.
        direction: "increase" (candidate = baseline + diff), "decrease", or "worst"
            (default: the larger n of the feasible directions).

    Returns:
        Integral-valued float (already rounded up). NaN if no feasible alternative exists
        (e.g. `diff` larger than the room on both sides of `p_baseline`); the function
        does not raise on data-dependent inputs.
    """
    z_a, z_b = _z_alpha_beta(alpha, power, two_sided)
    if direction not in _DIRECTIONS:
        raise ValueError(f"direction must be one of {_DIRECTIONS}, got {direction!r}")
    diff, p_baseline = float(diff), float(p_baseline)
    if not (math.isfinite(diff) and diff > 0.0 and 0.0 <= p_baseline <= 1.0):
        return math.nan
    alts = _unpaired_alternatives(p_baseline, diff, direction)
    if not alts:
        return math.nan
    return float(max(math.ceil(_n_unpaired_cont(p_baseline, p2, z_a, z_b) - 1e-9) for p2 in alts))


def mdd_unpaired_binary(
    n_per_arm: int,
    p_baseline: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
    direction: str = "worst",
) -> float:
    """Minimum detectable accuracy difference between two independent arms of size n.

    Inverse of `n_required_unpaired_binary` (same formula, solved for `diff` by bisection).

    Args:
        n_per_arm: items in each arm.
        p_baseline: baseline accuracy in [0, 1].
        alpha, power, two_sided: test level, target power, sidedness.
        direction: "increase", "decrease" or "worst". With "worst" the result is the
            larger of the directions in which a difference is detectable at all; a
            direction with no detectable difference (e.g. a decrease from a 3% baseline
            at small n) is skipped rather than reported as infinite.

    Returns:
        Difference as a fraction in (0, 1]. `inf` if no difference is detectable in any
        requested direction (including `n_per_arm <= 0`); NaN if `p_baseline` is not in
        [0, 1].
    """
    z_a, z_b = _z_alpha_beta(alpha, power, two_sided)
    if direction not in _DIRECTIONS:
        raise ValueError(f"direction must be one of {_DIRECTIONS}, got {direction!r}")
    p = float(p_baseline)
    if not (0.0 <= p <= 1.0):
        return math.nan
    n = float(n_per_arm)
    if not n > 0:
        return math.inf
    found: list[float] = []
    signs = {"worst": (1.0, -1.0), "increase": (1.0,), "decrease": (-1.0,)}[direction]
    for sign in signs:
        d_max = (1.0 - p) if sign > 0 else p
        if d_max <= 0.0 or _n_unpaired_cont(p, p + sign * d_max, z_a, z_b) > n:
            continue
        lo, hi = 0.0, d_max
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if _n_unpaired_cont(p, p + sign * mid, z_a, z_b) > n:
                lo = mid
            else:
                hi = mid
        found.append(hi)
    return max(found) if found else math.inf


def _n_paired_cont(diff: float, psi: float, z_a: float, z_b: float) -> float:
    """Continuous number of pairs (Connor 1987) for discordant rate psi and difference diff."""
    num = z_a * math.sqrt(psi) + z_b * math.sqrt(max(0.0, psi - diff * diff))
    return num * num / (diff * diff)


def n_required_paired_binary(
    diff: float,
    discordant_rate: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
) -> float:
    """Paired items needed to detect an accuracy difference between two systems.

    Both systems are scored on the same items. With `psi` = P(the two systems disagree on
    an item) and `d` = the accuracy difference, the per-item difference has variance
    `psi - d^2`, giving (Connor 1987):
    `n = (z_a sqrt(psi) + z_b sqrt(psi - d^2))^2 / d^2`.

    Read as a non-inferiority requirement, this is approximately the n at which a
    two-sided (1 - alpha) interval excludes a margin of size `diff` with probability
    `power` when the true difference is zero.

    Args:
        diff: absolute accuracy difference to resolve, as a fraction, > 0.
        discordant_rate: psi in (0, 1]. Prefer `PairedBinaryResult.discordant_rate_upper`
            over the plug-in rate when few discordant pairs were observed.
        alpha, power, two_sided: test level, target power, sidedness.

    Returns:
        Integral-valued float (rounded up). NaN when undefined: `diff <= 0`, `psi` outside
        (0, 1], or `diff > psi` (a difference cannot exceed the disagreement rate).
    """
    z_a, z_b = _z_alpha_beta(alpha, power, two_sided)
    diff, psi = float(diff), float(discordant_rate)
    if not (math.isfinite(diff) and diff > 0.0 and 0.0 < psi <= 1.0 and diff <= psi + 1e-12):
        return math.nan
    return float(math.ceil(_n_paired_cont(min(diff, psi), psi, z_a, z_b) - 1e-9))


def mdd_paired_binary(
    n_pairs: int,
    discordant_rate: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
) -> float:
    """Minimum detectable accuracy difference for two systems scored on the same n items.

    Inverse of `n_required_paired_binary`, solved for `diff` by bisection on (0, psi].

    Args:
        n_pairs: number of paired items.
        discordant_rate: psi in (0, 1]; see `n_required_paired_binary`.
        alpha, power, two_sided: test level, target power, sidedness.

    Returns:
        Difference as a fraction. `inf` when even the largest possible difference
        (`diff == psi`) is not detectable at this n, or `n_pairs <= 0`. NaN when `psi` is
        outside (0, 1] (e.g. a plug-in rate of 0).
    """
    z_a, z_b = _z_alpha_beta(alpha, power, two_sided)
    psi = float(discordant_rate)
    if not (0.0 < psi <= 1.0):
        return math.nan
    n = float(n_pairs)
    if not n > 0 or _n_paired_cont(psi, psi, z_a, z_b) > n:
        return math.inf
    lo, hi = 0.0, psi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid <= 0.0 or _n_paired_cont(mid, psi, z_a, z_b) > n:
            lo = mid
        else:
            hi = mid
    return hi


def mdd_from_se(se: float, *, alpha: float = 0.05, power: float = 0.8, two_sided: bool = True) -> float:
    """Minimum detectable difference given a standard error: `(z_alpha + z_power) * se`.

    Works with any standard error, including a cluster-bootstrap one
    (`ConfidenceInterval.se`). Normal approximation. Returns NaN for a non-finite or
    negative `se`.
    """
    z_a, z_b = _z_alpha_beta(alpha, power, two_sided)
    se = float(se) if se is not None else math.nan
    if not (math.isfinite(se) and se >= 0.0):
        return math.nan
    return (z_a + z_b) * se


def mdd_mean(
    n: int, sd: float, *, alpha: float = 0.05, power: float = 0.8, two_sided: bool = True
) -> float:
    """Minimum detectable shift of a mean (or mean paired difference) from n units.

    `(z_alpha + z_power) * sd / sqrt(n)`, normal approximation (optimistic for n below
    about 20). `sd` is the standard deviation of one independent unit: the per-item value
    for a one-sample mean, the per-item paired difference for a paired comparison, or the
    cluster mean when items are clustered (then `n` is the number of clusters).

    Returns:
        The shift in the metric's units; `inf` if `n <= 0`; NaN for invalid `sd`.
    """
    n = float(n)
    if not n > 0:
        _check_alpha_power(alpha, power)
        return math.inf
    return mdd_from_se(float(sd) / math.sqrt(n), alpha=alpha, power=power, two_sided=two_sided)


def n_required_mean(
    diff: float, sd: float, *, alpha: float = 0.05, power: float = 0.8, two_sided: bool = True
) -> float:
    """Independent units needed to detect a shift `diff` of a mean with unit sd `sd`.

    `n = ((z_alpha + z_power) * sd / diff)^2`, rounded up (normal approximation; see
    `mdd_mean` for what `sd` means). Returns an integral-valued float, or NaN when
    `diff <= 0` or `sd` is negative / non-finite.
    """
    z_a, z_b = _z_alpha_beta(alpha, power, two_sided)
    diff, sd = float(diff), float(sd)
    if not (math.isfinite(diff) and diff > 0.0 and math.isfinite(sd) and sd >= 0.0):
        return math.nan
    return float(max(1, math.ceil(((z_a + z_b) * sd / diff) ** 2 - 1e-9)))


def binary_resolution_note(
    n: int,
    target_diff: float,
    *,
    p_baseline: Optional[float] = None,
    discordant_rate: Optional[float] = None,
    alpha: float = 0.05,
    power: float = 0.8,
) -> str:
    """One-sentence statement of what a binary comparison at this n can and cannot resolve.

    Paired formulas are used when `discordant_rate` is given (both systems scored on the
    same `n` items); otherwise unpaired formulas with `n` items per arm and `p_baseline`.

    Args:
        n: number of paired items, or items per arm.
        target_diff: the bar in the spec as a fraction (0.005 = 0.5 accuracy points).
        p_baseline: baseline accuracy (required for the unpaired form).
        discordant_rate: fraction of items on which the two systems disagree.
        alpha, power: two-sided level and power of the statement.

    Returns:
        e.g. "With 80 paired items (discordant rate 0.200) this run can resolve accuracy
        differences of about 14.0 points (two-sided alpha=0.05, power=0.80); resolving a
        0.50-point difference would need about 62,790 paired items."
    """
    if discordant_rate is not None:
        mdd = mdd_paired_binary(n, discordant_rate, alpha=alpha, power=power)
        need = n_required_paired_binary(target_diff, discordant_rate, alpha=alpha, power=power)
        design = f"{int(n)} paired items (discordant rate {float(discordant_rate):.3f})"
        unit = "paired items"
    elif p_baseline is not None:
        mdd = mdd_unpaired_binary(n, p_baseline, alpha=alpha, power=power)
        need = n_required_unpaired_binary(target_diff, p_baseline, alpha=alpha, power=power)
        design = f"{int(n)} items per arm (unpaired, baseline accuracy {float(p_baseline):.3f})"
        unit = "items per arm"
    else:
        raise ValueError("give discordant_rate (paired) or p_baseline (unpaired)")
    if math.isfinite(mdd):
        can = f"can resolve accuracy differences of about {100.0 * mdd:.1f} points"
    elif math.isinf(mdd):
        can = "cannot resolve any accuracy difference"
    else:
        can = "has an undefined minimum detectable difference (degenerate inputs)"
    if math.isfinite(need):
        needs = f"would need about {int(need):,} {unit}"
    else:
        needs = "has no defined sample size for these inputs"
    return (
        f"With {design} this run {can} (two-sided alpha={alpha:g}, power={power:.2f}); "
        f"resolving a {100.0 * float(target_diff):.2f}-point difference {needs}."
    )


# --------------------------------------------------------------------------------------
# Verdict structure
# --------------------------------------------------------------------------------------


@dataclass
class Precondition:
    """Something that must hold for the gate's numbers to be interpretable at all.

    Attributes:
        name: short label, e.g. "optimizer actually moved the weights".
        passed: `True` if verified. `False` (violated) and `None` (could not be checked)
            both force the gate to INCONCLUSIVE.
        detail: free text with the evidence (measured numbers, not hopes).
    """

    name: str
    passed: Optional[bool]
    detail: str = ""

    @property
    def ok(self) -> bool:
        """True only if `passed` is literally True."""
        return _is_true(self.passed)

    def to_dict(self) -> dict[str, Any]:
        passed: Optional[bool] = None if self.passed is None else self.ok
        return {"name": self.name, "passed": passed, "detail": self.detail}


@dataclass
class Criterion:
    """One tested pass/fail criterion of a gate.

    Attributes:
        name: short label, e.g. "CDWB non-inferior to dense (accuracy)".
        status: PASS, FAIL or INCONCLUSIVE.
        value: point estimate (None if not applicable).
        ci: `(lo, hi)` or None.
        confidence: coverage of `ci` (None if unknown).
        threshold: the bar the interval was compared against, in the same units as
            `value` (for non-inferiority this is `-margin`).
        detail: free text (which rule was applied, units, caveats).
    """

    name: str
    status: str
    value: Optional[float] = None
    ci: Optional[tuple[float, float]] = None
    confidence: Optional[float] = None
    threshold: Optional[float] = None
    detail: str = ""

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")
        if self.ci is not None:
            lo, hi = self.ci
            self.ci = (float(lo), float(hi))
        if self.value is not None:
            self.value = float(self.value)
        if self.threshold is not None:
            self.threshold = float(self.threshold)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "name": self.name,
                "status": self.status,
                "value": self.value,
                "ci": None if self.ci is None else [self.ci[0], self.ci[1]],
                "confidence": self.confidence,
                "threshold": self.threshold,
                "detail": self.detail,
            }
        )


@dataclass
class GateVerdict:
    """Three-way verdict of one gate: preconditions, criteria, notes, overall status.

    The overall status is always derived (never stored) by `overall_status`:
    any failed/unchecked precondition -> INCONCLUSIVE; else any FAIL criterion -> FAIL;
    else any INCONCLUSIVE criterion -> INCONCLUSIVE; else PASS. A verdict without any
    criterion is INCONCLUSIVE.

    Typical use::

        v = GateVerdict("Gate C: GRPO pilot")
        v.add_precondition("optimizer actually moved the weights", delta > 0, f"max |dW| = {delta:.3g}")
        cmp = paired_binary_comparison(cdwb_correct, dense_correct, groups=prompt_ids)
        v.add_noninferiority("CDWB vs dense accuracy", cmp.diff_conservative, margin=0.005)
        v.add_note(binary_resolution_note(cmp.n, 0.005, discordant_rate=cmp.discordant_rate_upper))
        print(v.format()); json.dump(v.to_dict(), f); sys.exit(v.exit_code)
    """

    gate: str
    preconditions: list[Precondition] = field(default_factory=list)
    criteria: list[Criterion] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    # -- building ------------------------------------------------------------------

    def add_precondition(self, name: str, passed: Optional[bool], detail: str = "") -> Precondition:
        """Append a precondition.

        `passed` should be True, False or None (= could not be checked). A 0-dim boolean
        numpy array / torch tensor is unwrapped. Any other type is NOT interpreted by
        truthiness (a non-empty string would otherwise "pass"): it is recorded as
        not checked, which forces INCONCLUSIVE, and the detail says why. Never raises.
        """
        coerced, problem = _coerce_passed(passed)
        text = str(detail)
        if problem:
            text = f"{text} [{problem}]".strip()
        p = Precondition(name=str(name), passed=coerced, detail=text)
        self.preconditions.append(p)
        return p

    def add_criterion(
        self,
        name: str,
        status: str,
        *,
        value: Optional[float] = None,
        ci: Optional[IntervalLike] = None,
        threshold: Optional[float] = None,
        confidence: Optional[float] = None,
        detail: str = "",
    ) -> Criterion:
        """Append a criterion with an explicitly supplied status.

        `ci` may be a `ConfidenceInterval` (then `value` and `confidence` default to its
        estimate and coverage) or a `(lo, hi)` pair.
        """
        bounds: Optional[tuple[float, float]] = None
        if isinstance(ci, ConfidenceInterval):
            bounds = ci.as_tuple()
            if value is None:
                value = ci.estimate
            if confidence is None:
                confidence = ci.confidence
        elif ci is not None:
            bounds = _as_bounds(ci)
        c = Criterion(
            name=str(name), status=status, value=value, ci=bounds, confidence=confidence,
            threshold=threshold, detail=str(detail),
        )
        self.criteria.append(c)
        return c

    def add_noninferiority(self, name: str, ci: IntervalLike, margin: float, detail: str = "") -> Criterion:
        """Append a criterion decided by `noninferiority_decision(ci, margin)`.

        `ci` is the interval of (candidate - baseline), higher is better. The stored
        threshold is `-margin`.
        """
        status = noninferiority_decision(ci, margin)
        rule = f"non-inferiority: PASS iff CI lower bound > {-float(margin):g}"
        return self.add_criterion(
            name, status, ci=ci, threshold=-float(margin), detail=f"{rule}. {detail}".strip() if detail else rule
        )

    def add_superiority(self, name: str, ci: IntervalLike, min_gap: float = 0.0, detail: str = "") -> Criterion:
        """Append a criterion decided by `superiority_decision(ci, min_gap)`."""
        status = superiority_decision(ci, min_gap)
        rule = f"superiority: PASS iff CI lower bound > {float(min_gap):g}"
        return self.add_criterion(
            name, status, ci=ci, threshold=float(min_gap), detail=f"{rule}. {detail}".strip() if detail else rule
        )

    def add_threshold(
        self, name: str, ci: IntervalLike, threshold: float, direction: str = "above", detail: str = ""
    ) -> Criterion:
        """Append a criterion decided by `threshold_decision(ci, threshold, direction)`."""
        status = threshold_decision(ci, threshold, direction)
        if direction == "above":
            rule = f"threshold: PASS iff CI lower bound > {float(threshold):g}"
        else:
            rule = f"threshold: PASS iff CI upper bound < {float(threshold):g}"
        return self.add_criterion(
            name, status, ci=ci, threshold=float(threshold), detail=f"{rule}. {detail}".strip() if detail else rule
        )

    def add_note(self, text: str) -> None:
        """Append a free-text note (e.g. the output of `binary_resolution_note`)."""
        self.notes.append(str(text))

    # -- reading -------------------------------------------------------------------

    @property
    def status(self) -> str:
        """Overall status, derived with `overall_status` (see `STATUS_RULE`)."""
        return overall_status([p.passed for p in self.preconditions], [c.status for c in self.criteria])

    @property
    def reason(self) -> str:
        """One sentence explaining which branch of the status rule fired."""
        failed = [p for p in self.preconditions if not p.ok]
        if failed:
            names = "; ".join(p.name + (" (not checked)" if p.passed is None else "") for p in failed)
            return f"precondition(s) not satisfied, so the run is not interpretable: {names}"
        fails = [c.name for c in self.criteria if c.status == FAIL]
        if fails:
            return "criterion failed: " + "; ".join(fails)
        incs = [c.name for c in self.criteria if c.status == INCONCLUSIVE]
        if incs:
            return "criterion not resolved by this run: " + "; ".join(incs)
        if not self.criteria:
            return "no criteria were evaluated, so nothing was tested"
        return "all preconditions hold and every criterion passed"

    @property
    def exit_code(self) -> int:
        """Process exit code convention: PASS -> 0, FAIL -> 1, INCONCLUSIVE -> 2."""
        return {PASS: 0, FAIL: 1, INCONCLUSIVE: 2}[self.status]

    def to_dict(self) -> dict[str, Any]:
        """Strict-JSON-safe dict (non-finite floats become None).

        Keys: `gate`, `status`, `reason`, `exit_code`, `status_rule`, `preconditions`
        (list of {name, passed, detail}), `criteria` (list of {name, status, value, ci,
        confidence, threshold, detail}), `notes`.
        """
        return _jsonable(
            {
                "gate": self.gate,
                "status": self.status,
                "reason": self.reason,
                "exit_code": self.exit_code,
                "status_rule": STATUS_RULE,
                "preconditions": [p.to_dict() for p in self.preconditions],
                "criteria": [c.to_dict() for c in self.criteria],
                "notes": list(self.notes),
            }
        )

    def format(self) -> str:
        """Readable multi-line report for the console."""
        lines = [f"=== {self.gate}: {self.status} ===", f"Reason: {self.reason}"]
        lines.append("Preconditions:" if self.preconditions else "Preconditions: (none)")
        for p in self.preconditions:
            tag = "ok" if p.ok else ("NOT CHECKED" if p.passed is None else "FAILED")
            lines.append(f"  [{tag}] {p.name}" + (f" -- {p.detail}" if p.detail else ""))
        lines.append("Criteria:" if self.criteria else "Criteria: (none)")
        for c in self.criteria:
            parts = []
            if c.value is not None:
                parts.append(f"value={_fmt(c.value)}")
            if c.ci is not None:
                conf = f"{100.0 * c.confidence:g}% " if c.confidence is not None else ""
                parts.append(f"{conf}CI [{_fmt(c.ci[0])}, {_fmt(c.ci[1])}]")
            if c.threshold is not None:
                parts.append(f"threshold={_fmt(c.threshold)}")
            line = f"  [{c.status}] {c.name}"
            if parts:
                line += ": " + ", ".join(parts)
            if c.detail:
                line += f" -- {c.detail}"
            lines.append(line)
        if self.notes:
            lines.append("Notes:")
            lines.extend(f"  - {note}" for note in self.notes)
        lines.append(f"Status rule: {STATUS_RULE}.")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.format()
