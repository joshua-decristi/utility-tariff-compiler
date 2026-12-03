"""The dev analysis statistics, against hand-worked cases and against synthetic data with a planted null and a planted
effect (fixed seeds). Every expected value below is derived by hand in the comment beside it."""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable

import pytest

from tariff_compiler.analysis import stats

# --- hand-worked cases ------------------------------------------------------------------------------------------------


def test_mcnemar_exact_matches_the_binomial_tail_worked_by_hand():
    # 7 pairs only A got right, 1 only B: n = 8 discordant, P(X <= 1) = (1 + 8) / 256 for X ~ Bin(8, 1/2)
    assert stats.mcnemar_exact(7, 1) == pytest.approx(18 / 256)  # two-sided: twice the smaller tail
    assert stats.mcnemar_exact(7, 1, "greater") == pytest.approx(9 / 256)  # P(X >= 7) = (8 + 1) / 256
    assert stats.mcnemar_exact(1, 7, "greater") == pytest.approx(255 / 256)  # P(X >= 1) = 1 - 1/256
    assert stats.mcnemar_exact(4, 4) == 1.0  # 2 * P(X <= 4) = 2 * 163/256 > 1, capped
    assert stats.mcnemar_exact(0, 0) == 1.0


def test_cluster_permutation_flips_whole_clusters_exactly_by_hand():
    # cluster sums: a = 2 (two instances), b = 1, c = 0; observed T = 3. The 8 sign patterns give
    # 3, 3, 1, 1, -1, -1, -3, -3: T* >= 3 in 2 of 8, |T*| >= 3 in 4 of 8.
    pairs = [("a", 1.0), ("a", 1.0), ("b", 1.0), ("c", 0.0)]
    assert stats.cluster_permutation(pairs, "greater") == pytest.approx(2 / 8)
    assert stats.cluster_permutation(pairs) == pytest.approx(4 / 8)
    # treated as four independent instances it would be 1/16 one-sided: the clustering is what makes it 1/4
    assert stats.cluster_permutation([(i, d) for i, (_, d) in enumerate(pairs)], "greater") == pytest.approx(2 / 16)


def test_cluster_permutation_by_sampling_agrees_with_the_exact_enumeration():
    # differential check of the two paths on one data set: 12 clusters, exact over 4096 patterns vs 3000 draws
    rng = random.Random(3)
    pairs = [(u, float(rng.choice([-1, 0, 1, 1]))) for u in range(12) for _ in range(3)]
    exact = stats.cluster_permutation(pairs, n_perm=4096)
    sampled = stats.cluster_permutation(pairs, n_perm=3000, seed=1)
    assert abs(exact - sampled) < 0.03


def test_cluster_bootstrap_resamples_whole_clusters_with_the_distribution_worked_by_hand():
    # cluster A holds differences [1, 1], cluster B [0, 0]. Two clusters drawn with replacement: AA -> mean 1,
    # AB and BA -> 0.5, BB -> 0, so 1 w.p. 1/4, 0.5 w.p. 1/2, 0 w.p. 1/4.
    rows = [("A", 1.0), ("A", 1.0), ("B", 0.0), ("B", 0.0)]
    vals = stats.cluster_bootstrap(rows, lambda r: r[0], lambda s: sum(d for _, d in s) / len(s), n_boot=4000, seed=7)
    assert len(vals) == 4000 and set(vals) == {0.0, 0.5, 1.0}
    assert abs(vals.count(1.0) / 4000 - 0.25) < 0.03 and abs(vals.count(0.5) / 4000 - 0.5) < 0.03
    assert stats.percentile(vals) == (0.0, 1.0)
    # a resample where the statistic is undefined is left out
    assert stats.cluster_bootstrap(rows, lambda r: r[0], lambda s: None, n_boot=10) == []


def test_percentile_and_bootstrap_p_value_by_hand():
    # nearest rank on 1..100: the 2.5% point is rank 3, the 97.5% point rank 98
    assert stats.percentile([float(x) for x in range(100, 0, -1)]) == (3.0, 98.0)
    # (1 + #{v <= 0.65}) / (1 + 3) = 2/4
    assert stats.share_at_most([0.6, 0.7, 0.8], 0.65) == pytest.approx(0.5)
    # 0.62 and 0.65 sit between 0.60 and the floor and count; 0.651 does not: (1 + 3) / (1 + 5) = 2/3
    assert stats.share_at_most([0.55, 0.62, 0.65, 0.651, 0.8], 0.65) == pytest.approx(2 / 3)
    assert stats.percentile([]) is None and stats.share_at_most([], 0.5) is None


def test_holm_by_hand():
    # sorted 0.01, 0.04: 2 * 0.01 = 0.02, then max(0.02, 1 * 0.04) = 0.04
    assert stats.holm({"H4": 0.01, "H1": 0.04}) == pytest.approx({"H4": 0.02, "H1": 0.04})
    # sorted 0.02, 0.03: 2 * 0.02 = 0.04, then max(0.04, 0.03) = 0.04 (never below an earlier step)
    assert stats.holm({"H4": 0.03, "H1": 0.02}) == pytest.approx({"H4": 0.04, "H1": 0.04})
    assert stats.holm({"H4": 0.6, "H1": 0.9}) == pytest.approx({"H4": 1.0, "H1": 1.0})


def test_auroc_counts_ties_as_half_and_orders_tuples_by_hand():
    # errors score {2, 3}, correct outputs {1, 2}: 2>1, 2=2 (1/2), 3>1, 3>2 -> 3.5 of 4 pairs
    assert stats.auroc([1, 2, 2, 3], [False, True, False, True]) == pytest.approx(0.875)
    assert stats.auroc([(0, 1), (1, 0)], [False, True]) == 1.0  # (1, 0) ranks above (0, 1)
    assert stats.auroc([1, 2], [True, True]) is None


def test_risk_coverage_admits_ties_together_by_hand():
    items = [((0.0,), True), ((0.0,), False), ((1.0,), True), ((2.0,), False)]
    pts = stats.risk_coverage(items)
    assert [(p["coverage"], p["k"], p["n"]) for p in pts] == [(0.5, 1, 2), (0.75, 2, 3), (1.0, 2, 4)]
    assert stats.selective_at(items, 0.6)["threshold"] == [1.0]  # 0.5 is short of 60%; 0.75 is the first to reach
    assert stats.selective_at(items, 0.5)["n"] == 2


# --- planted null and planted effect (synthetic, fixed seeds) ------------------------------------------------------

ALPHA = 0.05


def _logistic(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def _paired(rng: random.Random, utilities: int, per: int, lift: float, shared: bool) -> list[tuple[int, int, int]]:
    """(utility, A correct, B correct). Each utility has its own difficulty. ``shared``: within a utility, A and B
    are correct on the same draw except that A gains ``lift``; otherwise one utility-wide coin decides which arm
    is favoured there (a null whose paired differences are correlated within a utility)."""
    rows = []
    for u in range(utilities):
        base = rng.gauss(0, 1)
        tilt = 0.0 if shared else rng.choice([-1.5, 1.5])
        for _ in range(per):
            pa, pb = _logistic(base + lift + tilt), _logistic(base - tilt)
            rows.append((u, int(rng.random() < pa), int(rng.random() < pb)))
    return rows


def _mcnemar_p(rows: list[tuple[int, int, int]], alternative: stats.Alternative = "two-sided") -> float:
    b = sum(a == 1 and c == 0 for _, a, c in rows)
    c = sum(a == 0 and c == 1 for _, a, c in rows)
    return stats.mcnemar_exact(b, c, alternative)


def test_mcnemar_holds_its_level_under_a_planted_null_and_detects_a_planted_effect():
    rng = random.Random(11)
    null = [_mcnemar_p(_paired(rng, 80, 1, 0.0, True)) for _ in range(400)]
    effect = [_mcnemar_p(_paired(rng, 80, 1, 1.5, True), "greater") for _ in range(200)]
    assert sum(p < ALPHA for p in null) / len(null) <= ALPHA + 0.02  # the exact test is conservative
    assert sum(p < ALPHA for p in effect) / len(effect) >= 0.9


def _perm_p(rows: list[tuple[int, int, int]], alternative: stats.Alternative = "two-sided") -> float:
    return stats.cluster_permutation([(u, float(a - b)) for u, a, b in rows], alternative, n_perm=499, seed=5)


def test_clustered_permutation_holds_its_level_where_instance_level_mcnemar_does_not():
    # the planted null favours one arm per utility at random, so instances of a utility move together: McNemar,
    # which counts instances as independent, rejects far above 5%; the clustered test stays at its level
    rng = random.Random(12)
    data = [_paired(rng, 25, 4, 0.0, False) for _ in range(150)]
    clustered = sum(_perm_p(d) < ALPHA for d in data) / len(data)
    naive = sum(_mcnemar_p(d) < ALPHA for d in data) / len(data)
    assert clustered <= ALPHA + 0.04
    assert naive >= 2 * ALPHA


def test_clustered_permutation_detects_a_planted_effect():
    rng = random.Random(13)
    data = [_paired(rng, 25, 4, 1.5, True) for _ in range(100)]
    assert sum(_perm_p(d, "greater") < ALPHA for d in data) / len(data) >= 0.9


def _ci(rows: list[tuple[int, int, int]]) -> tuple[float, float] | None:
    vals = stats.cluster_bootstrap(rows, lambda r: r[0], lambda s: sum(a - b for _, a, b in s) / len(s),
                                   n_boot=400, seed=9)
    return stats.percentile(vals)


def test_clustered_bootstrap_interval_covers_a_planted_null_and_excludes_zero_under_a_planted_effect():
    rng = random.Random(14)
    null = [_ci(_paired(rng, 25, 4, 0.0, False)) for _ in range(100)]
    effect = [_ci(_paired(rng, 25, 4, 1.5, True)) for _ in range(100)]
    covered = sum(lo <= 0.0 <= hi for lo, hi in filter(None, null)) / len(null)
    excluded = sum(lo > 0.0 for lo, _ in filter(None, effect)) / len(effect)
    assert covered >= 0.95 - 0.07  # a percentile interval on 25 clusters under-covers a little
    assert excluded >= 0.9


# errors score N(d, 1), correct outputs N(0, 1): AUROC = P(N(d, 1) > N(0, 1)) = Phi(d / sqrt 2), so this d puts the
# true AUROC exactly on the 0.65 floor
AT_FLOOR = math.sqrt(2) * statistics.NormalDist().inv_cdf(0.65)


def _auroc_p(rng: random.Random, utilities: int, per: int, score: Callable[[random.Random, bool], float]) -> float:
    """Bootstrap p-value of AUROC > 0.65 on ``utilities`` x ``per`` outputs with an error rate of 40%."""
    rows = []
    for u in range(utilities):
        for _ in range(per):
            wrong = rng.random() < 0.4
            rows.append((u, score(rng, wrong), wrong))
    vals = stats.cluster_bootstrap(rows, lambda r: r[0], lambda s: stats.auroc([r[1] for r in s], [r[2] for r in s]),
                                   n_boot=300, seed=3)
    p = stats.share_at_most(vals, 0.65)
    assert p is not None
    return p


def test_auroc_bootstrap_p_value_holds_its_level_at_the_floor_and_detects_a_strong_score():
    rng = random.Random(15)
    # null on the boundary (true AUROC 0.65): a test of "above 0.60" would reject about 4 times in 10 here
    null = [_auroc_p(rng, 30, 6, lambda r, w: r.gauss(AT_FLOOR * w, 1)) for _ in range(80)]
    # an integer score that rises with ``lift`` on the errors: lift 0 gives a true AUROC of 0.5, under the floor;
    # lift 2.5 one well above it
    def integer(lift: float) -> Callable[[random.Random, bool], float]:
        return lambda r, w: min(3, max(0, round(r.gauss(1 + lift * w, 1))))

    below = [_auroc_p(rng, 20, 5, integer(0.0)) for _ in range(60)]
    effect = [_auroc_p(rng, 20, 5, integer(2.5)) for _ in range(60)]
    assert sum(p < ALPHA for p in null) / len(null) <= ALPHA + 0.07  # 80 replicates: one binomial SD is 0.024
    assert sum(p < ALPHA for p in below) / len(below) <= ALPHA
    assert sum(p < ALPHA for p in effect) / len(effect) >= 0.9
