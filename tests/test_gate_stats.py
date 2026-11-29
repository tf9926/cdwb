"""Tests for cdwb/gate_stats.py: intervals, tests, power helpers and the gate verdict rule.

Reference values are hand-computed or closed-form (derivations in the comments); nothing
here depends on scipy, a model, or the network.
"""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from cdwb.gate_stats import (
    FAIL,
    INCONCLUSIVE,
    PASS,
    STATUS_RULE,
    ConfidenceInterval,
    Criterion,
    GateVerdict,
    Precondition,
    binary_resolution_note,
    bonett_price_interval,
    mcnemar_exact,
    mdd_from_se,
    mdd_mean,
    mdd_paired_binary,
    mdd_unpaired_binary,
    mean_ci,
    n_required_mean,
    n_required_paired_binary,
    n_required_unpaired_binary,
    newcombe_unpaired_diff_interval,
    noninferiority_decision,
    normal_cdf,
    normal_ppf,
    overall_status,
    paired_binary_comparison,
    paired_diff_ci,
    rankdata_average,
    spearman_ci,
    spearman_rho,
    student_t_cdf,
    student_t_ppf,
    superiority_decision,
    threshold_decision,
    wilson_interval,
)

# --------------------------------------------------------------------------------------
# Quantiles
# --------------------------------------------------------------------------------------


def test_normal_quantiles_match_table_values():
    assert normal_ppf(0.975) == pytest.approx(1.959964, abs=1e-6)
    assert normal_ppf(0.8) == pytest.approx(0.841621, abs=1e-6)
    assert normal_cdf(1.959964) == pytest.approx(0.975, abs=1e-6)
    with pytest.raises(ValueError):
        normal_ppf(1.0)


@pytest.mark.parametrize(
    "p, df, expected",
    [
        (0.975, 1, 12.7062),  # standard t-table entries
        (0.975, 4, 2.7764),
        (0.975, 9, 2.2622),
        (0.975, 30, 2.0423),
        (0.95, 4, 2.1318),
        (0.995, 2, 9.9248),
    ],
)
def test_student_t_ppf_matches_t_table(p, df, expected):
    assert student_t_ppf(p, df) == pytest.approx(expected, abs=5e-5)
    assert student_t_ppf(1 - p, df) == pytest.approx(-expected, abs=5e-5)
    assert student_t_cdf(student_t_ppf(p, df), df) == pytest.approx(p, abs=1e-9)


def test_student_t_approaches_normal_for_large_df():
    assert student_t_ppf(0.975, 1e7) == pytest.approx(normal_ppf(0.975), abs=1e-5)
    assert student_t_cdf(0.0, 5) == pytest.approx(0.5)
    # t with 1 df is Cauchy: CDF(1) = 3/4 exactly.
    assert student_t_cdf(1.0, 1) == pytest.approx(0.75, abs=1e-12)


# --------------------------------------------------------------------------------------
# Wilson interval
# --------------------------------------------------------------------------------------


def test_wilson_8_of_10_hand_computed():
    # z = 1.959964, z^2 = 3.841459, p = 0.8, n = 10
    # centre = (0.8 + 3.841459/20) / (1 + 0.3841459) = 0.992073 / 1.384146 = 0.716740
    # half   = 1.959964 * sqrt(0.016 + 3.841459/400) / 1.384146 = 0.226576
    ci = wilson_interval(8, 10, 0.95)
    assert ci.estimate == pytest.approx(0.8)
    assert ci.lo == pytest.approx(0.4902, abs=5e-5)
    assert ci.hi == pytest.approx(0.9433, abs=5e-5)
    assert ci.n == 10 and ci.method == "wilson" and ci.confidence == 0.95


def test_wilson_closed_form_at_zero_successes():
    # For k = 0 the Wilson interval is [0, z^2 / (n + z^2)] exactly.
    z2 = normal_ppf(0.975) ** 2
    ci = wilson_interval(0, 20)
    assert ci.lo == 0.0
    assert ci.hi == pytest.approx(z2 / (20 + z2), rel=1e-12)
    top = wilson_interval(20, 20)
    assert top.hi == 1.0
    assert top.lo == pytest.approx(20 / (20 + z2), rel=1e-12)


def test_wilson_degenerate_and_invalid_inputs():
    empty = wilson_interval(0, 0)
    assert math.isnan(empty.estimate) and math.isnan(empty.lo) and math.isnan(empty.hi)
    with pytest.raises(ValueError):
        wilson_interval(11, 10)
    with pytest.raises(ValueError):
        wilson_interval(1, 10, confidence=1.0)
    # A wider confidence level gives a wider interval.
    assert wilson_interval(8, 10, 0.99).half_width > wilson_interval(8, 10, 0.95).half_width


# --------------------------------------------------------------------------------------
# McNemar, Bonett-Price, Newcombe
# --------------------------------------------------------------------------------------


def test_mcnemar_exact_hand_computed_tables():
    # b = 1, c = 7: 2 * (C(8,0) + C(8,1)) / 2^8 = 2 * 9 / 256
    assert mcnemar_exact(1, 7) == pytest.approx(18 / 256, rel=1e-12)
    assert mcnemar_exact(7, 1) == pytest.approx(18 / 256, rel=1e-12)
    # b = 2, c = 8: 2 * (1 + 10 + 45) / 2^10
    assert mcnemar_exact(2, 8) == pytest.approx(112 / 1024, rel=1e-12)
    # b = 0, c = 5: 2 * 1 / 32
    assert mcnemar_exact(0, 5) == pytest.approx(1 / 16, rel=1e-12)
    # Balanced or empty discordant counts give p = 1.
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 0) == 1.0
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 2)


def test_mcnemar_exact_large_counts_agree_with_normal_approximation():
    # 400 vs 500 discordant: z = 100 / sqrt(900) = 3.333; the exact p must be close to the
    # continuity-corrected normal approximation 2 * (1 - Phi(99 / 30)).
    p = mcnemar_exact(400, 500)
    approx = 2 * (1 - normal_cdf(99 / 30))
    assert p == pytest.approx(approx, rel=0.02)


def test_bonett_price_hand_computed():
    # n = 20, b = 6, c = 2: p12 = 7/22, p21 = 3/22, d = 4/22 = 0.181818
    # se = sqrt((10/22 - (4/22)^2) / 22) = 0.138417; half = 1.959964 * se = 0.271292
    ci = bonett_price_interval(6, 2, 20)
    assert ci.estimate == pytest.approx(0.2)
    assert ci.lo == pytest.approx(0.181818 - 0.271292, abs=2e-5)
    assert ci.hi == pytest.approx(0.181818 + 0.271292, abs=2e-5)


def test_bonett_price_does_not_collapse_without_discordant_pairs():
    ci = bonett_price_interval(0, 0, 80)
    assert ci.estimate == 0.0
    # half width = z * sqrt(2 / 82) / sqrt(82) = z * sqrt(2) / 82
    assert ci.hi == pytest.approx(normal_ppf(0.975) * math.sqrt(2) / 82, rel=1e-9)
    assert ci.lo == pytest.approx(-ci.hi)


def test_newcombe_unpaired_matches_published_example():
    # Newcombe (1998), 56/70 vs 48/80, hybrid score method: 0.0524 to 0.3339.
    ci = newcombe_unpaired_diff_interval(56, 70, 48, 80)
    assert ci.estimate == pytest.approx(0.2)
    assert ci.lo == pytest.approx(0.0524, abs=5e-5)
    assert ci.hi == pytest.approx(0.3339, abs=5e-5)
    assert math.isnan(newcombe_unpaired_diff_interval(0, 0, 3, 5).lo)


# --------------------------------------------------------------------------------------
# Paired binary comparison
# --------------------------------------------------------------------------------------


def _paired_table(n11: int, n10: int, n01: int, n00: int) -> tuple[np.ndarray, np.ndarray]:
    cand = np.array([1] * n11 + [1] * n10 + [0] * n01 + [0] * n00)
    base = np.array([1] * n11 + [0] * n10 + [1] * n01 + [0] * n00)
    return cand, base


def test_paired_binary_comparison_table_and_tests():
    cand, base = _paired_table(30, 12, 4, 14)  # n = 60
    res = paired_binary_comparison(cand, base, seed=3)
    assert res.n == 60
    assert (res.n_both_correct, res.n_candidate_only, res.n_baseline_only, res.n_both_wrong) == (30, 12, 4, 14)
    assert res.acc_candidate.estimate == pytest.approx(42 / 60)
    assert res.acc_baseline.estimate == pytest.approx(34 / 60)
    assert res.diff.estimate == pytest.approx(8 / 60)
    assert res.discordant_rate == pytest.approx(16 / 60)
    assert res.discordant_rate_upper > res.discordant_rate
    assert res.mcnemar_p == pytest.approx(mcnemar_exact(12, 4))
    # Bootstrap interval brackets the estimate and is close to the analytic one.
    assert res.diff.lo < 8 / 60 < res.diff.hi
    assert res.diff.lo == pytest.approx(res.diff_analytic.lo, abs=0.03)
    assert res.diff.hi == pytest.approx(res.diff_analytic.hi, abs=0.03)
    # The conservative interval is the union of the two.
    assert res.diff_conservative.lo == min(res.diff.lo, res.diff_analytic.lo)
    assert res.diff_conservative.hi == max(res.diff.hi, res.diff_analytic.hi)
    json.dumps(res.to_dict(), allow_nan=False)


def test_paired_binary_comparison_is_deterministic_under_fixed_seed():
    rng = np.random.default_rng(11)
    cand = rng.random(120) < 0.6
    base = rng.random(120) < 0.5
    a = paired_binary_comparison(cand, base, seed=7, n_boot=2000)
    b = paired_binary_comparison(cand, base, seed=7, n_boot=2000)
    c = paired_binary_comparison(cand, base, seed=8, n_boot=2000)
    assert a.diff.as_tuple() == b.diff.as_tuple()
    assert a.to_dict() == b.to_dict()
    assert a.diff.estimate == c.diff.estimate  # the estimate never depends on the seed
    # bool, int and float 0/1 inputs are equivalent
    d = paired_binary_comparison(cand.astype(float).tolist(), base.astype(int).tolist(), seed=7, n_boot=2000)
    assert d.diff.as_tuple() == a.diff.as_tuple()


def test_identical_systems_cannot_pass_a_tight_noninferiority_bar_vacuously():
    # Two systems with identical outcomes on 80 items (what a no-op optimizer produces).
    outcomes = [1, 0] * 40
    res = paired_binary_comparison(outcomes, outcomes)
    # The bootstrap alone collapses to a zero-width interval and would "pass" 0.5 points...
    assert res.diff.as_tuple() == (0.0, 0.0)
    assert res.diff.is_degenerate
    assert noninferiority_decision(res.diff, 0.005) == PASS
    # ...which is why gates must use diff_conservative: 80 concordant items cannot
    # establish agreement to within half a point.
    assert res.diff_conservative.lo < -0.005 < 0.005 < res.diff_conservative.hi
    assert noninferiority_decision(res.diff_conservative, 0.005) == INCONCLUSIVE
    assert res.mcnemar_p == 1.0
    assert res.discordant_rate == 0.0 and res.discordant_rate_upper > 0.0


def test_paired_binary_comparison_cluster_bootstrap_widens_interval():
    # 20 prompts x 6 samples; the candidate's advantage is perfectly correlated within a prompt.
    rng = np.random.default_rng(5)
    groups = np.repeat(np.arange(20), 6)
    prompt_gain = rng.random(20) < 0.5
    base = np.zeros(120, dtype=int)
    cand = np.repeat(prompt_gain, 6).astype(int)
    naive = paired_binary_comparison(cand, base, seed=0)
    clustered = paired_binary_comparison(cand, base, groups=groups, seed=0)
    assert clustered.diff.n_units == 20 and naive.diff.n_units == 120
    assert clustered.diff.half_width > 1.5 * naive.diff.half_width
    assert clustered.diff.estimate == naive.diff.estimate


def test_paired_binary_comparison_empty_and_invalid():
    res = paired_binary_comparison([], [])
    assert res.n == 0 and math.isnan(res.diff.lo) and math.isnan(res.diff_conservative.lo)
    assert noninferiority_decision(res.diff_conservative, 0.05) == INCONCLUSIVE
    json.dumps(res.to_dict(), allow_nan=False)
    with pytest.raises(ValueError):
        paired_binary_comparison([1, 0], [1])
    with pytest.raises(ValueError):
        paired_binary_comparison([0.5, 1.0], [1, 0])


# --------------------------------------------------------------------------------------
# mean_ci / paired_diff_ci
# --------------------------------------------------------------------------------------


def test_mean_ci_t_closed_form():
    # mean 3, sd = sqrt(2.5), se = sqrt(0.5) = 0.707107, t(0.975, 4) = 2.776445
    ci = mean_ci([1, 2, 3, 4, 5], method="t")
    assert ci.estimate == pytest.approx(3.0)
    assert ci.se == pytest.approx(math.sqrt(0.5))
    assert ci.lo == pytest.approx(3.0 - 2.776445 * math.sqrt(0.5), abs=1e-5)
    assert ci.hi == pytest.approx(3.0 + 2.776445 * math.sqrt(0.5), abs=1e-5)
    assert ci.n == 5 and ci.n_units == 5


def test_mean_ci_cluster_t_uses_cluster_means_for_equal_sizes():
    # Three clusters with means 1, 2, 6: mean 3, sd of cluster means = sqrt(7), se = sqrt(7/3)
    values = [0.0, 2.0, 1.0, 3.0, 5.0, 7.0]
    groups = ["a", "a", "b", "b", "c", "c"]
    ci = mean_ci(values, groups=groups, method="t")
    assert ci.estimate == pytest.approx(3.0)
    assert ci.n_units == 3 and ci.n == 6
    assert ci.se == pytest.approx(math.sqrt(7 / 3))
    assert ci.hi - ci.estimate == pytest.approx(student_t_ppf(0.975, 2) * math.sqrt(7 / 3), rel=1e-9)


def test_mean_ci_bootstrap_is_deterministic_and_seed_sensitive():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    a = mean_ci(x, method="bootstrap", seed=123, n_boot=3000)
    b = mean_ci(x, method="bootstrap", seed=123, n_boot=3000)
    c = mean_ci(x, method="bootstrap", seed=124, n_boot=3000)
    assert a == b
    assert a.as_tuple() != c.as_tuple()
    assert a.estimate == c.estimate == pytest.approx(float(x.mean()))
    # Close to the normal-theory interval for n = 200.
    se = float(x.std(ddof=1)) / math.sqrt(200)
    assert a.lo == pytest.approx(x.mean() - 1.96 * se, abs=0.25 * se)
    assert a.hi == pytest.approx(x.mean() + 1.96 * se, abs=0.25 * se)
    # A Generator can be passed instead of an int.
    d = mean_ci(x, method="bootstrap", seed=np.random.default_rng(123), n_boot=3000)
    assert d == a


def test_mean_ci_singleton_groups_equal_no_groups():
    rng = np.random.default_rng(1)
    x = rng.normal(size=50)
    plain = mean_ci(x, seed=9, n_boot=1000)
    grouped = mean_ci(x, groups=[f"item-{i}" for i in range(50)], seed=9, n_boot=1000)
    assert plain.as_tuple() == pytest.approx(grouped.as_tuple(), rel=1e-12)
    assert grouped.n_units == 50


def test_mean_ci_conservative_is_union_of_bootstrap_and_t():
    x = np.random.default_rng(2).exponential(size=12)
    boot = mean_ci(x, method="bootstrap", seed=4)
    t = mean_ci(x, method="t")
    cons = mean_ci(x, method="conservative", seed=4)
    assert cons.lo == min(boot.lo, t.lo)
    assert cons.hi == max(boot.hi, t.hi)
    assert cons.estimate == boot.estimate == t.estimate
    assert mean_ci(x, seed=4) == cons  # conservative is the default


def test_mean_ci_cluster_bootstrap_is_wider_when_items_are_correlated():
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(15), 8)
    values = np.repeat(rng.normal(size=15), 8) + 0.05 * rng.normal(size=120)
    naive = mean_ci(values, method="bootstrap", seed=0)
    clustered = mean_ci(values, groups=groups, method="bootstrap", seed=0)
    assert clustered.half_width > 2.0 * naive.half_width
    assert clustered.n_units == 15


def test_mean_ci_bootstrap_coverage_sanity():
    # 400 synthetic datasets of 30 N(0.3, 1) draws; nominal 95% percentile-bootstrap
    # intervals should cover the true mean roughly 92-95% of the time.
    rng = np.random.default_rng(2024)
    true_mean, trials = 0.3, 400
    cover_boot = cover_cons = 0
    for t in range(trials):
        x = rng.normal(loc=true_mean, size=30)
        b = mean_ci(x, method="bootstrap", n_boot=400, seed=t)
        c = mean_ci(x, method="conservative", n_boot=400, seed=t)
        cover_boot += b.lo <= true_mean <= b.hi
        cover_cons += c.lo <= true_mean <= c.hi
    assert 0.89 <= cover_boot / trials <= 0.98
    assert 0.92 <= cover_cons / trials <= 0.99
    assert cover_cons >= cover_boot


def test_cluster_interval_coverage_vs_naive_on_correlated_data():
    # 8 prompts x 5 rollouts, between-prompt sd 1, within-prompt sd 0.2. Ignoring the
    # clustering badly under-covers; the clustered conservative interval does not.
    rng = np.random.default_rng(7)
    groups = np.repeat(np.arange(8), 5)
    trials = 300
    cover_naive = cover_cluster = 0
    for t in range(trials):
        x = np.repeat(rng.normal(size=8), 5) + 0.2 * rng.normal(size=40)
        naive = mean_ci(x, method="bootstrap", n_boot=300, seed=t)
        cluster = mean_ci(x, groups=groups, n_boot=300, seed=t)
        cover_naive += naive.lo <= 0.0 <= naive.hi
        cover_cluster += cluster.lo <= 0.0 <= cluster.hi
    assert cover_naive / trials < 0.75
    assert 0.91 <= cover_cluster / trials <= 0.99


def test_mean_ci_degenerate_inputs_never_pass():
    empty = mean_ci([])
    assert math.isnan(empty.estimate) and math.isnan(empty.lo) and empty.n == 0
    single = mean_ci([0.99])
    assert single.estimate == pytest.approx(0.99) and math.isnan(single.lo) and math.isnan(single.hi)
    one_cluster = mean_ci([0.9, 0.95, 0.99], groups=[0, 0, 0])
    assert one_cluster.n_units == 1 and math.isnan(one_cluster.lo)
    for ci in (empty, single, one_cluster):
        assert threshold_decision(ci, 0.5) == INCONCLUSIVE
        assert not ci.is_finite


def test_mean_ci_nan_policies():
    values = [1.0, 2.0, float("nan"), 3.0, float("inf")]
    prop = mean_ci(values)
    assert math.isnan(prop.estimate) and math.isnan(prop.lo) and prop.n == 5
    omit = mean_ci(values, nan_policy="omit", method="t")
    assert omit.n == 3 and omit.n_dropped == 2 and omit.estimate == pytest.approx(2.0)
    assert omit == dataclasses.replace(mean_ci([1.0, 2.0, 3.0], method="t"), n_dropped=2)
    with pytest.raises(ValueError):
        mean_ci(values, nan_policy="raise")
    # Group ids of dropped items are dropped with them.
    omit_g = mean_ci(values, groups=["a", "a", "b", "c", "c"], nan_policy="omit", method="t")
    assert omit_g.n_units == 2 and omit_g.n == 3


def test_mean_ci_argument_validation():
    with pytest.raises(ValueError):
        mean_ci([1, 2, 3], method="bca")
    with pytest.raises(ValueError):
        mean_ci([1, 2, 3], groups=[0, 1])
    with pytest.raises(ValueError):
        mean_ci([1, 2, 3], nan_policy="ignore")
    with pytest.raises(ValueError):
        mean_ci([1, 2, 3], confidence=95)


def test_mean_ci_large_cluster_count_is_chunked_and_fast():
    # 30k units x 2000 replicates would need a 60M-element index matrix if not chunked.
    x = np.random.default_rng(0).normal(size=30_000)
    ci = mean_ci(x, method="bootstrap", n_boot=2000, seed=0)
    assert ci.lo < ci.estimate < ci.hi
    assert ci.half_width == pytest.approx(1.96 / math.sqrt(30_000), rel=0.1)


def test_paired_diff_ci_equals_mean_ci_of_differences():
    rng = np.random.default_rng(6)
    a, b = rng.normal(size=40), rng.normal(size=40)
    groups = np.repeat(np.arange(10), 4)
    got = paired_diff_ci(a, b, groups=groups, seed=5, n_boot=1500)
    want = mean_ci(a - b, groups=groups, seed=5, n_boot=1500)
    assert got == want
    # Pairing matters: a shared per-item offset cancels in the paired difference.
    offset = 10 * rng.normal(size=40)
    paired = paired_diff_ci(a + offset, b + offset, seed=5, method="t")
    assert paired.half_width == pytest.approx(mean_ci(a - b, method="t").half_width, rel=1e-9)
    with pytest.raises(ValueError):
        paired_diff_ci([1, 2], [1])
    assert math.isnan(paired_diff_ci([1.0, float("nan"), 2.0], [0.0, 1.0, 1.0]).lo)


# --------------------------------------------------------------------------------------
# Spearman
# --------------------------------------------------------------------------------------


def test_rankdata_average_handles_ties():
    np.testing.assert_allclose(rankdata_average([10, 20, 20, 30]), [1, 2.5, 2.5, 4])
    np.testing.assert_allclose(rankdata_average([3, 1, 3, 3, 2]), [4, 1, 4, 4, 2])
    np.testing.assert_allclose(rankdata_average([5, 5, 5]), [2, 2, 2])
    assert rankdata_average([]).shape == (0,)


def test_spearman_with_ties_hand_computed():
    # x ranks [1, 2.5, 2.5, 4], y ranks [1, 3, 2, 4]; centred: dx = [-1.5, 0, 0, 1.5],
    # dy = [-1.5, 0.5, -0.5, 1.5]; rho = 4.5 / sqrt(4.5 * 5) = 0.9486833
    assert spearman_rho([1, 2, 2, 3], [1, 3, 2, 4]) == pytest.approx(4.5 / math.sqrt(22.5), rel=1e-12)
    # Ties in both variables: x ranks [1.5, 1.5, 3.5, 3.5], y ranks [1, 2.5, 2.5, 4]
    # dx = [-1, -1, 1, 1], dy = [-1.5, 0, 0, 1.5]; rho = 3 / sqrt(4 * 4.5) = 0.7071068
    assert spearman_rho([1, 1, 2, 2], [1, 2, 2, 3]) == pytest.approx(1 / math.sqrt(2), rel=1e-12)


def test_spearman_without_ties_matches_classic_formula_and_is_rank_invariant():
    x = [3.1, 0.2, 5.5, 4.0, 1.7, 2.2]
    y = [2.0, 1.0, 9.0, 3.5, 4.0, 0.5]
    rx, ry = rankdata_average(x), rankdata_average(y)
    classic = 1 - 6 * float(((rx - ry) ** 2).sum()) / (6 * (36 - 1))
    assert spearman_rho(x, y) == pytest.approx(classic, rel=1e-12)
    assert spearman_rho(np.exp(x), np.log(y)) == pytest.approx(classic, rel=1e-12)
    assert spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman_rho([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_spearman_undefined_cases_are_nan():
    assert math.isnan(spearman_rho([1, 1, 1], [1, 2, 3]))
    assert math.isnan(spearman_rho([1.0], [2.0]))
    assert math.isnan(spearman_rho([1.0, float("nan"), 3.0], [1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        spearman_rho([1, 2], [1, 2, 3])


def test_spearman_ci_brackets_estimate_and_is_deterministic():
    rng = np.random.default_rng(10)
    x = rng.normal(size=60)
    y = x + rng.normal(size=60)
    a = spearman_ci(x, y, seed=1, n_boot=500)
    b = spearman_ci(x, y, seed=1, n_boot=500)
    c = spearman_ci(x, y, seed=2, n_boot=500)
    assert a == b and a.as_tuple() != c.as_tuple()
    assert a.estimate == pytest.approx(spearman_rho(x, y))
    assert -1.0 <= a.lo < a.estimate < a.hi <= 1.0
    assert a.lo > 0.3  # true rho is about 0.69
    # Independent data: the interval should contain 0.
    z = rng.normal(size=60)
    ind = spearman_ci(x, z, seed=1, n_boot=500)
    assert ind.lo < 0.0 < ind.hi


def test_spearman_ci_cluster_and_degenerate_cases():
    rng = np.random.default_rng(12)
    centers = rng.normal(size=12)
    x = np.repeat(centers, 5) + 0.01 * rng.normal(size=60)
    y = np.repeat(centers, 5) + 0.01 * rng.normal(size=60)
    groups = np.repeat(np.arange(12), 5)
    clustered = spearman_ci(x, y, groups=groups, seed=0, n_boot=400)
    assert clustered.n_units == 12 and clustered.n == 60
    assert clustered == spearman_ci(x, y, groups=groups, seed=0, n_boot=400)
    # Near rho = 1 with few clusters the bootstrap replicates are biased towards zero
    # (here essentially all of them fall below the estimate). The interval must still
    # contain the estimate, otherwise a "rho > bar" criterion could FAIL on a point
    # estimate that clears the bar.
    assert clustered.estimate > 0.98
    assert clustered.lo < clustered.estimate <= clustered.hi <= 1.0
    assert threshold_decision(clustered, 0.99) != FAIL
    # Fewer than 3 units, a constant column, or NaNs: estimate may exist but no interval.
    assert math.isnan(spearman_ci([1, 2], [2, 1]).lo)
    assert math.isnan(spearman_ci([1, 1, 1, 1], [1, 2, 3, 4]).lo)
    nan_in = spearman_ci([1, 2, float("nan"), 4, 5], [1, 2, 3, 4, 5])
    assert math.isnan(nan_in.estimate) and math.isnan(nan_in.lo)
    omitted = spearman_ci([1, 2, float("nan"), 4, 5], [1, 2, 3, 4, 5], nan_policy="omit", n_boot=200)
    assert omitted.n == 4 and omitted.n_dropped == 1 and omitted.estimate == pytest.approx(1.0)
    assert threshold_decision(nan_in, 0.0) == INCONCLUSIVE


# --------------------------------------------------------------------------------------
# Decisions
# --------------------------------------------------------------------------------------


def test_noninferiority_decision_three_way():
    assert noninferiority_decision((-0.01, 0.03), 0.02) == PASS
    assert noninferiority_decision((-0.10, -0.03), 0.02) == FAIL
    assert noninferiority_decision((-0.05, 0.01), 0.02) == INCONCLUSIVE
    # Boundaries are not enough: lo must be strictly above, hi strictly below -margin.
    assert noninferiority_decision((-0.02, 0.05), 0.02) == INCONCLUSIVE
    assert noninferiority_decision((-0.05, -0.02), 0.02) == INCONCLUSIVE
    # Accepts ConfidenceInterval; NaN / inf bounds are never a PASS or FAIL.
    assert noninferiority_decision(ConfidenceInterval(0.0, -0.001, 0.001), 0.005) == PASS
    assert noninferiority_decision((float("nan"), 0.1), 0.02) == INCONCLUSIVE
    assert noninferiority_decision((0.1, float("inf")), 0.02) == INCONCLUSIVE
    with pytest.raises(ValueError):
        noninferiority_decision((0.0, 0.1), -0.01)


def test_superiority_decision_three_way():
    assert superiority_decision((0.01, 0.05)) == PASS
    assert superiority_decision((-0.05, -0.01)) == FAIL
    assert superiority_decision((-0.01, 0.05)) == INCONCLUSIVE
    assert superiority_decision((0.03, 0.08), min_gap=0.02) == PASS
    assert superiority_decision((0.0, 0.015), min_gap=0.02) == FAIL
    assert superiority_decision((0.01, 0.08), min_gap=0.02) == INCONCLUSIVE
    assert superiority_decision((0.02, 0.08), min_gap=0.02) == INCONCLUSIVE
    assert superiority_decision((float("nan"), float("nan"))) == INCONCLUSIVE


def test_threshold_decision_both_directions():
    assert threshold_decision((0.92, 0.97), 0.9) == PASS
    assert threshold_decision((0.70, 0.85), 0.9) == FAIL
    assert threshold_decision((0.85, 0.95), 0.9) == INCONCLUSIVE
    assert threshold_decision((0.05, 0.20), 0.3, direction="below") == PASS
    assert threshold_decision((0.35, 0.50), 0.3, direction="below") == FAIL
    assert threshold_decision((0.25, 0.35), 0.3, direction="below") == INCONCLUSIVE
    assert threshold_decision((0.92, 0.97), float("nan")) == INCONCLUSIVE
    with pytest.raises(ValueError):
        threshold_decision((0.0, 1.0), 0.5, direction="sideways")


# --------------------------------------------------------------------------------------
# Power helpers
# --------------------------------------------------------------------------------------


def test_n_required_unpaired_matches_textbook_value():
    # Classic two-proportion example: 10% vs 15%, two-sided alpha 0.05, power 0.80 -> 686
    # per arm with the pooled-variance formula (Fleiss, no continuity correction):
    # (1.959964 * sqrt(0.21875) + 0.841621 * sqrt(0.2175))^2 / 0.0025 = 685.6
    assert n_required_unpaired_binary(0.05, 0.10, direction="increase") == 686
    assert n_required_unpaired_binary(0.05, 0.15, direction="decrease") == 686
    # "worst" takes the direction needing more items (towards 0.5).
    assert n_required_unpaired_binary(0.05, 0.10) == 686
    assert n_required_unpaired_binary(0.05, 0.10, direction="decrease") < 686
    # Lehr's rule of thumb n ~ 16 p q / d^2 agrees to a few percent.
    assert n_required_unpaired_binary(0.05, 0.10, direction="increase") == pytest.approx(
        16 * 0.125 * 0.875 / 0.05**2, rel=0.03
    )
    # More power or a one-sided test change n in the expected direction.
    assert n_required_unpaired_binary(0.05, 0.10, power=0.9) > 686
    assert n_required_unpaired_binary(0.05, 0.10, two_sided=False) < 686


def test_mdd_unpaired_is_inverse_of_n_required():
    mdd = mdd_unpaired_binary(686, 0.10, direction="increase")
    assert mdd == pytest.approx(0.05, abs=2e-4)
    for n, p in [(80, 0.5), (200, 0.3), (1000, 0.9)]:
        d = mdd_unpaired_binary(n, p)
        assert n_required_unpaired_binary(d * 1.001, p) <= n
        assert n_required_unpaired_binary(d * 0.98, p) > n
    assert mdd_unpaired_binary(400, 0.5) < mdd_unpaired_binary(100, 0.5)
    assert mdd_unpaired_binary(0, 0.5) == math.inf
    # A decrease from a 3% baseline cannot be detected with 20 items per arm.
    assert mdd_unpaired_binary(20, 0.03, direction="decrease") == math.inf
    assert math.isfinite(mdd_unpaired_binary(20, 0.03))
    assert math.isnan(mdd_unpaired_binary(20, 1.5))
    assert math.isnan(n_required_unpaired_binary(0.7, 0.5))  # no room on either side
    assert math.isnan(n_required_unpaired_binary(0.0, 0.5))


def test_n_required_paired_closed_form():
    # psi = 0.3, d = 0.1: (1.959964 * sqrt(0.3) + 0.841621 * sqrt(0.29))^2 / 0.01
    #   = (1.073517 + 0.453227)^2 / 0.01 = 233.09 -> 234
    assert n_required_paired_binary(0.1, 0.3) == 234
    z_a, z_b = normal_ppf(0.975), normal_ppf(0.8)
    want = math.ceil((z_a * math.sqrt(0.2) + z_b * math.sqrt(0.2 - 0.005**2)) ** 2 / 0.005**2)
    assert n_required_paired_binary(0.005, 0.2) == want
    assert want > 60_000
    assert math.isnan(n_required_paired_binary(0.3, 0.2))  # diff cannot exceed discordance
    assert math.isnan(n_required_paired_binary(0.01, 0.0))
    assert math.isnan(n_required_paired_binary(-0.01, 0.2))


def test_paired_power_formula_agrees_with_simulation():
    # Simulate the McNemar z-test at the n the formula prescribes for 80% power.
    psi, d = 0.3, 0.1
    n = int(n_required_paired_binary(d, psi))
    p10, p01 = (psi + d) / 2, (psi - d) / 2
    rng = np.random.default_rng(99)
    counts = rng.multinomial(n, [p10, p01, 1 - psi], size=20_000)
    b, c = counts[:, 0].astype(float), counts[:, 1].astype(float)
    z = (b - c) / np.sqrt(np.maximum(b + c, 1.0))
    power = float((np.abs(z) > normal_ppf(0.975)).mean())
    assert power == pytest.approx(0.80, abs=0.02)


def test_mdd_paired_is_inverse_and_handles_degenerate_inputs():
    assert mdd_paired_binary(234, 0.3) == pytest.approx(0.1, abs=3e-4)
    d = mdd_paired_binary(80, 0.2)
    assert n_required_paired_binary(d * 1.001, 0.2) <= 80 < n_required_paired_binary(d * 0.98, 0.2)
    assert mdd_paired_binary(320, 0.2) < d
    assert mdd_paired_binary(3, 0.05) == math.inf  # even diff == psi is undetectable
    assert mdd_paired_binary(0, 0.2) == math.inf
    assert math.isnan(mdd_paired_binary(80, 0.0))
    with pytest.raises(ValueError):
        mdd_paired_binary(80, 0.2, alpha=0.0)


def test_grpo_pilot_scale_cannot_resolve_half_a_point():
    # The motivating case: ~80 binary outcomes against a 0.5-point bar.
    assert mdd_unpaired_binary(80, 0.5) > 0.20
    assert mdd_paired_binary(80, 0.2) > 0.10
    assert n_required_paired_binary(0.005, 0.2) > 50_000
    assert n_required_unpaired_binary(0.005, 0.5) > 150_000
    note = binary_resolution_note(80, 0.005, discordant_rate=0.2)
    assert "80 paired items" in note and "0.50-point" in note and "62,789" in note
    unpaired = binary_resolution_note(80, 0.005, p_baseline=0.5)
    assert "items per arm" in unpaired
    # Degenerate inputs give a sentence, not an exception.
    assert "undefined" in binary_resolution_note(80, 0.005, discordant_rate=0.0)
    assert "cannot resolve" in binary_resolution_note(0, 0.005, discordant_rate=0.2)
    with pytest.raises(ValueError):
        binary_resolution_note(80, 0.005)


def test_mean_power_helpers_match_textbook_value():
    # One-sample z-test, effect size d = 0.5 sd, two-sided 0.05, power 0.80:
    # n = ((1.959964 + 0.841621) / 0.5)^2 = 31.4 -> 32.
    assert n_required_mean(0.5, 1.0) == 32
    assert mdd_mean(32, 1.0) == pytest.approx(0.5, abs=0.005)
    assert mdd_mean(100, 2.0) == pytest.approx((1.959964 + 0.841621) * 0.2, abs=1e-5)
    assert mdd_from_se(0.2) == pytest.approx(mdd_mean(100, 2.0))
    assert mdd_mean(0, 1.0) == math.inf
    assert math.isnan(mdd_from_se(float("nan")))
    assert math.isnan(n_required_mean(0.0, 1.0))


# --------------------------------------------------------------------------------------
# Verdict status rule
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "preconditions, criteria, expected",
    [
        # all good
        ([True], [PASS], PASS),
        ([True, True], [PASS, PASS], PASS),
        ([], [PASS], PASS),
        # criteria precedence: FAIL beats INCONCLUSIVE beats PASS
        ([True], [PASS, FAIL], FAIL),
        ([True], [INCONCLUSIVE, FAIL, PASS], FAIL),
        ([True], [PASS, INCONCLUSIVE], INCONCLUSIVE),
        ([True], [INCONCLUSIVE], INCONCLUSIVE),
        ([True], [FAIL], FAIL),
        # a failed precondition beats everything, including FAIL and PASS criteria
        ([False], [PASS], INCONCLUSIVE),
        ([False], [FAIL], INCONCLUSIVE),
        ([True, False], [PASS, FAIL, INCONCLUSIVE], INCONCLUSIVE),
        ([False], [], INCONCLUSIVE),
        # an unchecked precondition (None) counts as failed
        ([None], [PASS], INCONCLUSIVE),
        ([True, None], [FAIL], INCONCLUSIVE),
        # no criteria: nothing was tested, so never PASS
        ([True], [], INCONCLUSIVE),
        ([], [], INCONCLUSIVE),
    ],
)
def test_overall_status_rule_all_precedence_cases(preconditions, criteria, expected):
    assert overall_status(preconditions, criteria) == expected
    verdict = GateVerdict("gate")
    for i, p in enumerate(preconditions):
        verdict.add_precondition(f"pre-{i}", p)
    for i, s in enumerate(criteria):
        verdict.add_criterion(f"crit-{i}", s)
    assert verdict.status == expected
    assert verdict.exit_code == {PASS: 0, FAIL: 1, INCONCLUSIVE: 2}[expected]
    assert verdict.to_dict()["status"] == expected


def test_overall_status_is_strict_about_types():
    # Truthy non-bools do not count as a passed precondition.
    assert overall_status([1], [PASS]) == INCONCLUSIVE
    assert overall_status(["yes"], [PASS]) == INCONCLUSIVE
    assert overall_status([np.True_], [PASS]) == PASS
    with pytest.raises(ValueError):
        overall_status([True], ["pass"])
    with pytest.raises(ValueError):
        Criterion("c", "OK")


def test_precondition_flag_coercion_never_passes_by_truthiness():
    v = GateVerdict("g")
    v.add_criterion("c", PASS)
    v.add_precondition("numpy bool", np.float64(3.0) > 1.0)
    v.add_precondition("0-dim array", np.array(True))
    assert v.status == PASS
    v.add_precondition("string flag", "False")  # type: ignore[arg-type]
    assert v.preconditions[-1].passed is None
    assert "not a bool" in v.preconditions[-1].detail
    assert v.status == INCONCLUSIVE
    w = GateVerdict("g")
    w.add_criterion("c", PASS)
    w.add_precondition("int flag", 1)  # type: ignore[arg-type]
    assert w.status == INCONCLUSIVE
    assert Precondition("p", True).ok and not Precondition("p", None).ok and not Precondition("p", False).ok


def test_gate_verdict_end_to_end_json_and_format():
    v = GateVerdict("Gate C: GRPO pilot")
    v.add_precondition("optimizer actually moved the weights", True, "max |dW| = 1.2e-4")
    v.add_precondition("dense baseline improved over its pre-training accuracy", False, "0.41 -> 0.40")
    cand, base = _paired_table(30, 12, 4, 14)
    cmp = paired_binary_comparison(cand, base, seed=0)
    crit = v.add_noninferiority("CDWB vs dense accuracy", cmp.diff_conservative, margin=0.005)
    assert crit.status == PASS and crit.threshold == pytest.approx(-0.005)
    assert crit.value == pytest.approx(8 / 60) and crit.confidence == 0.95
    assert crit.ci == cmp.diff_conservative.as_tuple()
    v.add_superiority("CDWB vs random-U accuracy", (-0.02, 0.10), min_gap=0.0, detail="paired, 60 items")
    v.add_threshold("mean cosine", mean_ci([float("nan")]), 0.9)
    v.add_threshold("relative error", (0.1, 0.2), 0.3, direction="below")
    v.add_note(binary_resolution_note(60, 0.005, discordant_rate=cmp.discordant_rate_upper))

    assert [c.status for c in v.criteria] == [PASS, INCONCLUSIVE, INCONCLUSIVE, PASS]
    # The failed precondition forces INCONCLUSIVE and is named in the reason.
    assert v.status == INCONCLUSIVE
    assert "dense baseline improved" in v.reason

    d = v.to_dict()
    text = json.dumps(d, allow_nan=False)  # strict JSON: NaN bounds must have become null
    back = json.loads(text)
    assert back["gate"] == "Gate C: GRPO pilot" and back["status"] == INCONCLUSIVE
    assert back["status_rule"] == STATUS_RULE and back["exit_code"] == 2
    assert back["preconditions"][1] == {
        "name": "dense baseline improved over its pre-training accuracy",
        "passed": False,
        "detail": "0.41 -> 0.40",
    }
    assert set(back["criteria"][0]) == {"name", "status", "value", "ci", "confidence", "threshold", "detail"}
    assert back["criteria"][2]["ci"] == [None, None] and back["criteria"][2]["value"] is None
    assert len(back["notes"]) == 1

    out = v.format()
    assert out == str(v)
    lines = out.splitlines()
    assert lines[0] == "=== Gate C: GRPO pilot: INCONCLUSIVE ==="
    assert any(line.startswith("  [FAILED] dense baseline improved") for line in lines)
    assert any(line.startswith("  [ok] optimizer actually moved the weights -- max |dW|") for line in lines)
    assert any(line.startswith("  [PASS] CDWB vs dense accuracy: value=0.1333, 95% CI [") for line in lines)
    assert any("threshold=-0.005" in line for line in lines)
    assert any(line.startswith("  [INCONCLUSIVE] mean cosine") and "nan" in line for line in lines)
    assert "Notes:" in lines and lines[-1].startswith("Status rule:")

    # Once the precondition holds, the remaining INCONCLUSIVE criteria decide the status...
    v.preconditions[1].passed = True
    assert v.status == INCONCLUSIVE and "not resolved" in v.reason
    # ...and one FAIL criterion takes precedence over them.
    v.add_threshold("leak below bar", (0.4, 0.6), 0.3, direction="below")
    assert v.status == FAIL and "leak below bar" in v.reason and v.exit_code == 1


def test_gate_verdict_all_pass_and_empty():
    v = GateVerdict("Gate A")
    assert v.status == INCONCLUSIVE and "no criteria" in v.reason
    assert "(none)" in v.format()
    v.add_precondition("noise floor above the pass threshold", True)
    v.add_threshold("cosine", ConfidenceInterval(0.95, 0.93, 0.97, n=40, n_units=10), 0.9)
    assert v.status == PASS and v.exit_code == 0
    assert "every criterion passed" in v.reason
    assert v.format().splitlines()[0] == "=== Gate A: PASS ==="


def test_confidence_interval_helpers():
    ci = ConfidenceInterval(0.5, 0.25, 0.75, 0.95, "wilson", 10, 10, 0.1)
    assert ci.as_tuple() == (0.25, 0.75) and ci.half_width == pytest.approx(0.25)
    assert ci.is_finite and not ci.is_degenerate
    assert "0.5 [0.25, 0.75]" in str(ci) and "95% wilson" in str(ci)
    d = ConfidenceInterval(float("nan"), float("nan"), float("inf")).to_dict()
    assert d["estimate"] is None and d["lo"] is None and d["hi"] is None
    json.dumps(d, allow_nan=False)
