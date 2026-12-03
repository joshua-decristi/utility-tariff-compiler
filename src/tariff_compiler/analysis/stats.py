"""The paired and clustered statistics the dev analysis uses, in plain Python with seeded randomness.

* ``mcnemar_exact``: McNemar's test on correct at full coverage, as the exact binomial test on the discordant pairs.
* ``cluster_permutation``: a paired permutation test clustered by utility: every instance of one utility keeps or
  flips the sign of its paired difference together, so instances of one utility are never treated as independent.
  Exact over all 2^k sign patterns when that is at most ``n_perm``; otherwise ``n_perm`` seeded draws.
* ``cluster_bootstrap``: resample whole utilities with replacement and recompute a statistic; ``percentile`` gives
  the interval and ``share_at_most`` a one-sided bootstrap p-value against a null value (the AUROC floor).
* ``holm``: Holm's step-down adjustment across a family of p-values.
* ``auroc``: P(score of a random error > score of a random correct output), ties counted 1/2, by ranks.
* ``risk_coverage`` and ``selective_at``: accuracy on the accepted items as a threshold on a score (lower is
  better, compared as tuples) admits more of them; items with equal scores enter together.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any, Literal

Alternative = Literal["two-sided", "greater"]
EPS = 1e-9  # equal test statistics compared as floats


def _binom_cdf_half(k: int, n: int) -> float:
    """P(X <= k) for X ~ Binomial(n, 1/2)."""
    if k < 0:
        return 0.0
    return min(1.0, sum(math.comb(n, i) for i in range(min(k, n) + 1)) / (1 << n))


def mcnemar_exact(b: int, c: int, alternative: Alternative = "two-sided") -> float:
    """``b``: pairs where A is correct and B is not; ``c``: the reverse. ``greater``: A is better (P(X >= b)).
    No discordant pair gives 1."""
    n = b + c
    if n == 0:
        return 1.0
    if alternative == "greater":
        return 1.0 - _binom_cdf_half(b - 1, n)
    return min(1.0, 2 * _binom_cdf_half(min(b, c), n))


def cluster_sums(pairs: Sequence[tuple[Hashable, float]]) -> list[float]:
    """The paired differences summed per cluster, in first-seen cluster order."""
    sums: dict[Hashable, float] = {}
    for cluster, d in pairs:
        sums[cluster] = sums.get(cluster, 0.0) + d
    return list(sums.values())


def cluster_permutation(pairs: Sequence[tuple[Hashable, float]], alternative: Alternative = "two-sided",
                        n_perm: int = 9999, seed: int = 0) -> float:
    """p-value of the summed paired difference under sign flips of whole clusters. ``pairs``: (cluster, A - B)."""
    sums = cluster_sums(pairs)
    observed = sum(sums)

    def extreme(t: float) -> bool:
        return t >= observed - EPS if alternative == "greater" else abs(t) >= abs(observed) - EPS

    k = len(sums)
    if k == 0:
        return 1.0
    if 1 << k <= n_perm:
        hits = 0
        for mask in range(1 << k):
            t = sum(-s if mask >> j & 1 else s for j, s in enumerate(sums))
            hits += extreme(t)
        return hits / (1 << k)
    rng = random.Random(seed)
    hits = sum(extreme(sum(s if rng.random() < 0.5 else -s for s in sums)) for _ in range(n_perm))
    return (1 + hits) / (1 + n_perm)


def cluster_bootstrap[Row](rows: Sequence[Row], cluster_of: Callable[[Row], Hashable],
                           statistic: Callable[[list[Row]], float | None], n_boot: int = 2000, seed: int = 0
                           ) -> list[float]:
    """The statistic on ``n_boot`` resamples of whole clusters drawn with replacement (as many clusters as there
    are). A resample on which the statistic is undefined (None, e.g. an AUROC with one class) is left out."""
    groups: dict[Hashable, list[Row]] = {}
    for r in rows:
        groups.setdefault(cluster_of(r), []).append(r)
    keys = list(groups)
    if not keys:
        return []
    rng = random.Random(seed)
    out = []
    for _ in range(n_boot):
        sample: list[Row] = []
        for _ in keys:
            sample.extend(groups[keys[rng.randrange(len(keys))]])
        v = statistic(sample)
        if v is not None:
            out.append(v)
    return out


def percentile(values: Sequence[float], level: float = 0.95) -> tuple[float, float] | None:
    """The equal-tailed percentile interval (nearest rank, inclusive)."""
    if not values:
        return None
    s = sorted(values)
    tail = (1 - level) / 2
    lo = s[max(0, math.ceil(tail * len(s)) - 1)]
    hi = s[min(len(s) - 1, math.ceil((1 - tail) * len(s)) - 1)]
    return lo, hi


def share_at_most(values: Sequence[float], null: float) -> float | None:
    """One-sided bootstrap p-value for "the statistic exceeds ``null``": (1 + #{v <= null}) / (1 + B)."""
    if not values:
        return None
    return (1 + sum(v <= null + EPS for v in values)) / (1 + len(values))


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values: the i-th smallest times (m - i), made non-decreasing, capped at 1."""
    order = sorted(pvalues, key=lambda k: pvalues[k])
    m, running, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        out[k] = running
    return out


def auroc(scores: Sequence[Any], positive: Sequence[bool]) -> float | None:
    """Mann-Whitney AUROC by average ranks (ties 1/2); None unless both classes are present. Scores may be tuples."""
    n1 = sum(positive)
    n0 = len(positive) - n1
    if n1 == 0 or n0 == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for t in range(i, j + 1):
            ranks[order[t]] = (i + j) / 2 + 1
        i = j + 1
    rank_sum = sum(r for r, p in zip(ranks, positive, strict=True) if p)
    return (rank_sum - n1 * (n1 + 1) / 2) / (n1 * n0)


def risk_coverage(items: Sequence[tuple[tuple[float, ...], bool]]) -> list[dict[str, Any]]:
    """One point per distinct score, lowest first: the items scoring at most it (coverage) and how many of them are
    correct. ``items``: (score, correct)."""
    n = len(items)
    pts = []
    for t in sorted({s for s, _ in items}):
        acc = [ok for s, ok in items if s <= t]
        pts.append({"threshold": list(t), "coverage": len(acc) / n, "k": sum(acc), "n": len(acc)})
    return pts


def selective_at(items: Sequence[tuple[tuple[float, ...], bool]], target: float) -> dict[str, Any] | None:
    """The strictest point of ``risk_coverage`` whose coverage reaches ``target`` (ties enter together, so the
    achieved coverage can be higher)."""
    for p in risk_coverage(items):
        if p["coverage"] >= target - EPS:
            return p
    return None
