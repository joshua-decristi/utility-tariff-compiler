"""Scoring contract §13.0 in URDB-JSON space: sector panel bills + sized differential probes.

Correct iff, after both sides go through canonicalize -> pad -> PySAM:
  1. every panel monthly bill agrees within eps = max(0.5% of the larger bill, $0.50), and
  2. every probe's differential bill agrees within eps_d = max(1% of the larger differential, $0.05).

Probes (§10.4) sit on the sector's first panel profile (the probe base):
  * hour probes: for each side of every hour boundary in either program (energy or demand
    schedules) and each daytype, add the rung's kWh at that hour, spread over that daytype's
    days, in all 12 months at once (monthly bills are independent, so one annual simulation);
  * tier probes: scale every month's total to B - delta and B + delta around each tier
    breakpoint B of either program; the differential is bill(B + delta) - bill(B - delta);
  * demand probes: on the first day of each daytype in each month, raise the load at the
    probe hour to the month's peak + the kW rung. Probe hours: both sides of every demand-schedule
    boundary, one hour in each (daytype, demand period) used, and weekday 12:00.
Rungs come from a fixed geometric ladder; the smallest rung with |dp|_min x rung >= 4 x $0.05
is used, where |dp|_min is the smallest nonzero adjacent price gap, or 4% of the smallest
nonzero price when that is smaller (so a just-material value error is also resolved). GT
comparisons size from GT alone; symmetric comparisons use the larger of the two programs' rungs.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tariff_compiler.engine.canon import INF, hour_boundaries
from tariff_compiler.engine.engine import BillEngine, Job
from tariff_compiler.engine.pysam_worker import MONTH_OF_HOUR

SCORING_VERSION = "urdbjson-contract-1"  # pinned in prereg-v0; bump with an AMENDMENTS.md entry
EPS_PANEL_REL, EPS_PANEL_ABS = 0.005, 0.50
EPS_D_REL, EPS_D_ABS = 0.01, 0.05
LADDER = (5, 10, 20, 40, 80, 160)
MARGIN = 4.0
MATERIAL_REL = 0.04
MATERIAL_FIXED_USD = 0.50
BASELINE_PROBE_HOUR = 12

_DAYS = np.arange(365)
_WEEKDAY = (_DAYS % 7) < 5  # day 0 = Monday (2018-01-01), matching PySAM
_MONTH_OF_DAY = MONTH_OF_HOUR[::24]


@dataclass(frozen=True)
class Profile:
    id: str
    path: str
    kwh: np.ndarray


@dataclass(frozen=True)
class ProbeContext:
    """Sector panel, already scaled into the instance's applicability range (``scale``)."""

    panel: tuple[Profile, ...]
    scale: tuple[float, ...]  # one factor per panel profile; the probe base is panel[0]

    @staticmethod
    def build(panel: Sequence[Profile], record: dict[str, Any] | None = None) -> ProbeContext:
        return ProbeContext(tuple(panel), tuple(applicability_scale(p.kwh, record or {}) for p in panel))


def applicability_scale(kwh: np.ndarray, record: dict[str, Any]) -> float:
    """Scale a profile into URDB applicability ranges when they are listed (peak kW, monthly kWh)."""
    s = 1.0
    peak = float(kwh.max())
    monthly_max = float(np.bincount(MONTH_OF_HOUR, weights=kwh).max())
    lo_kw, hi_kw = record.get("peakkwcapacitymin"), record.get("peakkwcapacitymax")
    lo_kwh, hi_kwh = record.get("peakkwhusagemin"), record.get("peakkwhusagemax")
    if hi_kw and peak * s > hi_kw:
        s = 0.9 * hi_kw / peak
    if lo_kw and peak * s < lo_kw:
        s = 1.1 * lo_kw / peak
    if hi_kwh and monthly_max * s > hi_kwh:
        s = 0.9 * hi_kwh / monthly_max
    if lo_kwh and monthly_max * s < lo_kwh:
        s = 1.1 * lo_kwh / monthly_max
    return s


# --- program inspection -------------------------------------------------------------------

def _rows(canon: dict[str, Any], key: str) -> list[tuple[str, list[list[int]]]]:
    part = canon.get(key)
    return [("weekday", part["weekday"]), ("weekend", part["weekend"])] if part else []


def boundary_sides(canon: dict[str, Any], keys: Sequence[str] = ("energy", "demand_tou")) -> set[tuple[str, int]]:
    """(daytype, hour) on each side of every hour boundary in the ``keys`` schedules."""
    return {(daytype, side) for key in keys for daytype, mat in _rows(canon, key)
            for h in hour_boundaries([mat]) for side in ((h - 1) % 24, h)}


def demand_period_hours(canon: dict[str, Any]) -> set[tuple[str, int]]:
    """One (daytype, hour) per demand period used on that daytype: the period's first hour in its
    first month (§10.4 "a spike in each demand period", so a weekend-only period gets a weekend spike)."""
    out: dict[tuple[str, int], tuple[str, int]] = {}
    for daytype, mat in _rows(canon, "demand_tou"):
        for row in mat:
            for h, period in enumerate(row):
                out.setdefault((daytype, period), (daytype, h))
    return set(out.values())


def _gaps(tiers: list[list[tuple[float, float]]], mats: list[list[list[int]]]) -> list[float]:
    gaps = [abs(a[1] - b[1]) for t in tiers for a, b in itertools.pairwise(t)]
    for mat in mats:
        for row in mat:
            for h in range(24):
                pa, pb = tiers[row[h - 1]], tiers[row[h]]
                gaps += [abs(x[1] - y[1]) for x, y in zip(pa, pb, strict=False)]
    prices = [abs(r) for t in tiers for _, r in t if r]
    gaps = [g for g in gaps if g > 1e-12]
    if prices:
        gaps.append(MATERIAL_REL * min(prices))
    return gaps


def min_gap(canon: dict[str, Any], kind: str) -> float | None:
    if kind == "energy":
        e = canon["energy"]
        g = _gaps(e["tiers"], [e["weekday"], e["weekend"]]) if e else []
    else:
        g = []
        if canon["demand_tou"]:
            d = canon["demand_tou"]
            g += _gaps(d["tiers"], [d["weekday"], d["weekend"]])
        if canon["demand_flat"]:
            f = canon["demand_flat"]
            g += _gaps(f["tiers"], [[[m] * 24 for m in f["months"]]])
    return min(g) if g else None


def rung(gap: float | None) -> tuple[float, bool]:
    """Smallest ladder rung resolving ``gap`` at the 4x margin; (rung, capped)."""
    if gap is None:
        return LADDER[0], False
    for r in LADDER:
        if gap * r >= MARGIN * EPS_D_ABS:
            return r, False
    return LADDER[-1], True


def breakpoints(canon: dict[str, Any]) -> set[float]:
    e = canon["energy"]
    if not e:
        return set()
    return {mx for t in e["tiers"] for mx, _ in t if mx < INF / 10}


# --- probe construction -------------------------------------------------------------------

@dataclass(frozen=True)
class Probe:
    id: str
    plus: Job
    minus: Job


def _hour_add(daytype: str, hour: int, total_kwh: float) -> tuple[tuple[int, float], ...]:
    days = np.flatnonzero(_WEEKDAY if daytype == "weekday" else ~_WEEKDAY)
    per_month = np.bincount(_MONTH_OF_DAY[days], minlength=12)
    return tuple((int(d * 24 + hour), float(total_kwh / per_month[_MONTH_OF_DAY[d]])) for d in days)


def build_probes(ctx: ProbeContext, programs: Sequence[dict[str, Any]], sizing: Sequence[dict[str, Any]]) -> tuple[list[Probe], dict[str, Any]]:
    base, s = ctx.panel[0], ctx.scale[0]
    scale12 = (s,) * 12
    base_job = Job(base.path, scale12)
    e_rungs = [rung(min_gap(c, "energy")) for c in sizing]
    d_rungs = [rung(min_gap(c, "demand")) for c in sizing]
    e_rung, d_rung = max(r for r, _ in e_rungs), max(r for r, _ in d_rungs)
    log = {"energy_rung": e_rung, "demand_rung": d_rung, "capped": any(c for _, c in e_rungs + d_rungs)}

    sides = {("weekday", BASELINE_PROBE_HOUR)}
    for c in programs:
        sides |= boundary_sides(c)
    probes: list[Probe] = []
    for daytype, hour in sorted(sides):
        probes.append(Probe(f"hour:{daytype}:{hour}:{e_rung}", Job(base.path, scale12, _hour_add(daytype, hour, e_rung)), base_job))

    monthly = np.bincount(MONTH_OF_HOUR, weights=base.kwh * s, minlength=12)
    for bp in sorted(set().union(*(breakpoints(c) for c in programs))):
        lo, hi = max(bp - e_rung, bp / 2), bp + e_rung
        probes.append(Probe(
            f"tier:{bp:g}:{e_rung}",
            Job(base.path, tuple(float(s * hi / m) for m in monthly)),
            Job(base.path, tuple(float(s * lo / m) for m in monthly)),
        ))

    if any(c["demand_tou"] or c["demand_flat"] for c in programs):
        demand_sides = {("weekday", BASELINE_PROBE_HOUR)}
        for c in programs:
            demand_sides |= boundary_sides(c, ("demand_tou",)) | demand_period_hours(c)
        load = base.kwh * s
        peaks = np.array([load[MONTH_OF_HOUR == m].max() for m in range(12)])
        for daytype, hour in sorted(demand_sides):
            mask = _WEEKDAY if daytype == "weekday" else ~_WEEKDAY
            add = []
            for m in range(12):
                d = int(np.flatnonzero(mask & (_MONTH_OF_DAY == m))[0])
                h = d * 24 + hour
                add.append((h, float(peaks[m] + d_rung - load[h])))
            probes.append(Probe(f"demand:{daytype}:{hour}:{d_rung}", Job(base.path, scale12, tuple(add)), base_job))
    return probes, log


# --- the contract ---------------------------------------------------------------------------

@dataclass
class Verdict:
    correct: bool
    panel_ratio: float  # max |delta bill| / eps over panel cells (<= 1 passes)
    probe_ratio: float  # max |delta differential| / eps_d over probes
    n_probes: int
    log: dict[str, Any] = field(default_factory=dict)
    worst: str = ""
    bill_immaterial: bool = False  # set by ``score``: a nonzero difference below the materiality threshold

    @property
    def disagreement(self) -> float:
        return max(self.panel_ratio, self.probe_ratio)


def _panel_jobs(ctx: ProbeContext) -> list[Job]:
    return [Job(p.path, (s,) * 12) for p, s in zip(ctx.panel, ctx.scale, strict=True)]


def score(engine: BillEngine, gt: dict[str, Any], cand: dict[str, Any], ctx: ProbeContext, *, symmetric_sizing: bool = False) -> Verdict:
    """The scoring entry point (§13.0): the bill comparison, except that a bill-immaterial error (every
    price within 4.0% relative and fixed/minimum within $0.50/month, but not identical) is scored correct
    by design and flagged ``bill_immaterial`` so it is counted. The ratios still report what the bills said.

    The label sensitivity test (§10.4) uses ``compare`` directly: there immaterial mutants are excluded
    from the denominator, and an identity re-encoding must pass on its bills, not on this rule."""
    v = compare(engine, gt, cand, ctx, symmetric_sizing=symmetric_sizing)
    material, rel = is_material(gt, cand)
    if not material and (rel > 0 or _fixed_change(gt, cand) > 0):
        v.correct, v.bill_immaterial = True, True
    return v


def compare(engine: BillEngine, gt: dict[str, Any], cand: dict[str, Any], ctx: ProbeContext, *, symmetric_sizing: bool = False) -> Verdict:
    """Bills only: panel monthly bills within eps and every probe differential within eps_d."""
    probes, log = build_probes(ctx, [gt, cand], [gt, cand] if symmetric_sizing else [gt])
    panel = _panel_jobs(ctx)
    jobs = panel + [j for p in probes for j in (p.plus, p.minus)]
    bg, bc = engine.bills(gt, jobs), engine.bills(cand, jobs)
    n = len(panel)
    pg, pc = bg[:n], bc[:n]
    eps = np.maximum(EPS_PANEL_REL * np.maximum(np.abs(pg), np.abs(pc)), EPS_PANEL_ABS)
    panel_ratio = float((np.abs(pg - pc) / eps).max())
    worst = f"panel:{ctx.panel[int(np.argmax((np.abs(pg - pc) / eps).max(axis=1)))].id}"
    probe_ratio = 0.0
    for i, p in enumerate(probes):
        dg = bg[n + 2 * i] - bg[n + 2 * i + 1]
        dc = bc[n + 2 * i] - bc[n + 2 * i + 1]
        eps_d = np.maximum(EPS_D_REL * np.maximum(np.abs(dg), np.abs(dc)), EPS_D_ABS)
        r = float((np.abs(dg - dc) / eps_d).max())
        if r > probe_ratio:
            probe_ratio, worst_probe = r, p.id
            if r > panel_ratio:
                worst = worst_probe
    return Verdict(panel_ratio <= 1.0 and probe_ratio <= 1.0, panel_ratio, probe_ratio, len(probes), log, worst)


# --- materiality (§10.4) ----------------------------------------------------------------------

def _price_at(tiers: list[tuple[float, float]], level: float) -> float:
    for mx, rate in tiers:
        if level <= mx:
            return rate
    return tiers[-1][1]


def _levels(*tier_lists: list[tuple[float, float]]) -> list[float]:
    bps = sorted({mx for t in tier_lists for mx, _ in t if mx < INF / 10})
    pts = [0.0, *bps]
    return [(a + b) / 2 for a, b in itertools.pairwise(pts)] + [pts[-1] + 1.0]


def _rel(a: float, b: float) -> float:
    m = max(abs(a), abs(b))
    return abs(a - b) / m if m > 0 else 0.0


def _surface_change(pa: dict[str, Any] | None, pb: dict[str, Any] | None) -> float:
    if not pa and not pb:
        return 0.0
    if not pa or not pb:
        return 1.0
    worst = 0.0
    for key in ("weekday", "weekend"):
        for m in range(12):
            for h in range(24):
                ta, tb = pa["tiers"][pa[key][m][h]], pb["tiers"][pb[key][m][h]]
                for lv in _levels(ta, tb):
                    worst = max(worst, _rel(_price_at(ta, lv), _price_at(tb, lv)))
    return worst


def _flat_change(fa: dict[str, Any] | None, fb: dict[str, Any] | None) -> float:
    if not fa and not fb:
        return 0.0
    if not fa or not fb:
        return 1.0
    worst = 0.0
    for m in range(12):
        ta, tb = fa["tiers"][fa["months"][m]], fb["tiers"][fb["months"][m]]
        for lv in _levels(ta, tb):
            worst = max(worst, _rel(_price_at(ta, lv), _price_at(tb, lv)))
    return worst


def _fixed_change(a: dict[str, Any], b: dict[str, Any]) -> float:
    return max(abs(a["fixed_monthly"] - b["fixed_monthly"]), abs(a["min_monthly"] - b["min_monthly"]))


def is_material(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, float]:
    """Largest relative price change; material iff >= 4% or a fixed/min change >= $0.50/month."""
    rel = max(_surface_change(a["energy"], b["energy"]), _surface_change(a["demand_tou"], b["demand_tou"]),
              _flat_change(a["demand_flat"], b["demand_flat"]))
    return (rel >= MATERIAL_REL or _fixed_change(a, b) >= MATERIAL_FIXED_USD), rel


def panel_from_dir(sector: str, panel_dir: Path) -> list[Profile]:
    import json

    from tariff_compiler.engine.panels import PANEL_MANIFEST
    m = json.loads(PANEL_MANIFEST.read_text())
    return [Profile(p["id"], str(panel_dir / f"{p['id']}.npy"), np.load(panel_dir / f"{p['id']}.npy"))
            for p in m["profiles"] if p["sector"] == sector]

