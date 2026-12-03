"""The statistics the run reports use: Wilson intervals, AUROC with ties, McNemar MDE.

The spike and the dev runs are dev-only and small: intervals are Wilson 95% on the item count, not clustered by
utility. Every report that uses them says so.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import NormalDist
from typing import Any

Z95 = NormalDist().inv_cdf(0.975)  # 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """Wilson score interval for k successes in n trials; None when n == 0."""
    if n <= 0:
        return None
    if not 0 <= k <= n:
        raise ValueError(f"k={k} outside [0, {n}]")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # at k == 0 (k == n) the lower (upper) bound is exactly 0 (1); rounding can leave ~1e-17 on some platforms
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return lo, hi


def rate(k: int, n: int) -> dict[str, object]:
    ci = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None,
            "wilson95": [round(ci[0], 4), round(ci[1], 4)] if ci else None}


def interval(r: Mapping[str, Any]) -> str:
    """A ``rate``'s Wilson 95% interval as text: ``lo–hi%``."""
    lo, hi = r["wilson95"]
    return f"{100 * lo:.1f}–{100 * hi:.1f}%"


def share(r: Mapping[str, Any], with_interval: bool = True) -> str:
    """A ``rate`` with items as text: percent (k/n), with its Wilson 95% interval after the count unless
    ``with_interval`` is False (a table that gives the interval a column of its own)."""
    ci = f"; {interval(r)}" if with_interval else ""
    return f"{100 * r['rate']:.1f}% ({r['k']}/{r['n']}{ci})"


def pct(r: Mapping[str, Any] | None) -> str:
    """A ``rate`` as a results-table cell: percent (k/n; Wilson 95% interval), or an em dash when it has no items."""
    return "—" if not r or not r.get("n") else share(r)


def exact_pct(r: Mapping[str, Any] | None) -> str:
    """Like ``pct``, but each figure is rounded once, from the rate's own k and n: ``pct`` rounds the stored
    four-decimal values a second time, which moves the last digit (73/74 shows as 98.7% instead of 98.6%)."""
    if not r or not r.get("n"):
        return "—"
    k, n = int(r["k"]), int(r["n"])
    lo, hi = wilson(k, n) or (0.0, 0.0)
    return f"{100 * k / n:.1f}% ({k}/{n}; {100 * lo:.1f}–{100 * hi:.1f}%)"


def auroc(scores: Sequence[float], positive: Sequence[bool]) -> float | None:
    """P(score of a random positive > score of a random negative), ties counted 1/2 (Mann-Whitney U / n1 n0).
    None unless both classes are present. Scores may be ``math.inf`` (e.g. V4 with no valid comparator)."""
    pos = [s for s, y in zip(scores, positive, strict=True) if y]
    neg = [s for s, y in zip(scores, positive, strict=True) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def mcnemar_n(delta: float, psi: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Pairs needed to detect a difference ``delta`` in paired proportions with discordant rate ``psi``
    (Connor 1987): n = (z_a sqrt(psi) + z_b sqrt(psi - delta^2))^2 / delta^2, two-sided alpha."""
    za, zb = NormalDist().inv_cdf(1 - alpha / 2), NormalDist().inv_cdf(power)
    return (za * math.sqrt(psi) + zb * math.sqrt(max(0.0, psi - delta * delta))) ** 2 / (delta * delta)


def mde_mcnemar(n: int, psi: float, alpha: float = 0.05, power: float = 0.8) -> float | None:
    """Smallest detectable difference in paired proportions at n pairs (inverse of ``mcnemar_n``), or None if even
    delta = sqrt(psi) (every discordant pair one way) is not detectable."""
    if n <= 0 or psi <= 0:
        return None
    hi = math.sqrt(psi)
    if mcnemar_n(hi, psi, alpha, power) > n:
        return None
    lo = 1e-9
    for _ in range(200):  # mcnemar_n is decreasing in delta on (0, sqrt(psi)]
        mid = (lo + hi) / 2
        if mcnemar_n(mid, psi, alpha, power) > n:
            lo = mid
        else:
            hi = mid
    return hi
