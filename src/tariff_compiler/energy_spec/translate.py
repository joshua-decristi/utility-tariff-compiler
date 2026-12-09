"""Resolve an energy spec to priced energy cells, deterministically.

A cell is ``(daytype, month 0-11, hour 0-23)`` with daytype ``weekday`` or ``weekend`` (months are 1..12 in the
spec). Each cell gets one ``(upper kWh | None, price $/kWh, rate ids summed)`` per tier position of its season.

``resolve`` never stops at a refusal: an item with a dangling reference is skipped (a rate naming a missing season,
period or tier applies nowhere; a period or tier naming a missing season is dropped) and every later step runs on
what is left, so ``cells`` holds every fully priced cell also when the spec is refused. Each refusal code appears
once, with its count, in ``REFUSALS`` order. Only base rates price a cell; riders, adjustments, exceptions,
cross-references and ambiguities never change a price.

Seasons: none defined means one implicit season of every month (keyed ``""``); a season by dates holds every month
whose 15th day lies in its inclusive cyclic range (a non-leap year). A month in two seasons takes the tier list of the
first season holding it; a month in none takes only items whose ``seasons`` is empty (its tier list is keyed ``""``).
An empty ``seasons`` list on a period, tier or rate means every month.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field, replace

from tariff_compiler.energy_spec.spec import EnergySpec, Period, Rate, Season, Tier, base_rates
from tariff_compiler.ir.expand import DAYTYPES, Cell, rule_hours

REFUSALS = (
    "ref_unresolved",  # dangling references
    "season_months_overlap",  # months in two or more seasons
    "season_months_missing",  # months in no season
    "rest_of_day_conflict",  # (season, daytype) pairs claimed by two rest-of-day periods
    "period_overlap",  # cells in two periods both priced by base rates
    "tier_order_repeated",  # repeated orders, per distinct tier list
    "tier_bounds_inconsistent",  # tier lists
    "tier_basis_unsupported",  # tiers
    "tier_season_mismatch",  # rates
    "no_base_rate",  # 1
    "cells_uncovered",  # cells with some tier position no base rate prices
)
COUNTS = ("mid_month_rule", "holiday_dropped", "duplicate_rate")

NONE = ""  # the implicit season, and the months in no season
MONTHS = frozenset(range(12))
HOURS = frozenset(range(24))
NON_LEAP_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
ALL_CELLS: tuple[Cell, ...] = tuple((d, m, h) for d in DAYTYPES for m in range(12) for h in range(24))

TierPrice = tuple[float | None, float, tuple[str, ...]]  # (upper kWh or None, price $/kWh, rate ids summed)


@dataclass(frozen=True)
class Resolution:
    season_months: dict[str, frozenset[int]]  # season id -> months 0-11 (``""``: the implicit season)
    period_cells: dict[str, frozenset[Cell]]  # every period that was not dropped
    tier_lists: dict[str, tuple[str, ...]]  # per season used by some month (``""``: months in none), tier ids in order
    tier_bounds: dict[str, tuple[float | None, ...]]  # the same keys; one implicit unbounded tier when no tier list
    cells: dict[Cell, tuple[TierPrice, ...]]  # every cell whose every tier position has an applying base rate
    refusals: dict[str, int] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    untranslatable: tuple[str, ...] = ()  # "<list>/<id>" items the program cannot hold
    first_uncovered: Cell | None = None  # the first cell counted by ``cells_uncovered``

    @property
    def translated(self) -> bool:
        return not self.refusals


def _months_of(season: Season) -> frozenset[int]:
    """0-based months; for printed dates, every month whose 15th day lies in the inclusive cyclic range."""
    if season.months is not None:
        return frozenset(m - 1 for m in season.months)
    assert season.dates is not None
    start = (season.dates.start.month, season.dates.start.day)
    end = (season.dates.end.month, season.dates.end.day)
    mids = [(m, 15) for m in range(1, 13)]
    if start <= end:
        return frozenset(m - 1 for m, d in mids if start <= (m, d) <= end)
    return frozenset(m - 1 for m, d in mids if (m, d) >= start or (m, d) <= end)


def _mid_month(season: Season) -> bool:
    if season.dates is None:
        return False
    end = season.dates.end
    return season.dates.start.day != 1 or end.day < NON_LEAP_DAYS[end.month - 1]


class _Resolver:
    def __init__(self, spec: EnergySpec) -> None:
        self.spec = spec
        self.dangling = 0
        self.refusals: Counter[str] = Counter()
        self.counts: Counter[str] = Counter({k: 0 for k in COUNTS})

    # -- seasons ------------------------------------------------------------------------------------------------

    def seasons(self) -> None:
        spec = self.spec
        if not spec.seasons:
            self.season_months = {NONE: MONTHS}
            self.month_group = dict.fromkeys(MONTHS, NONE)
            return
        own = [_months_of(s) for s in spec.seasons]
        self.season_months = {}
        for s, months in zip(spec.seasons, own, strict=True):
            self.season_months.setdefault(s.id, months)
            self.counts["mid_month_rule"] += _mid_month(s)
        held = Counter(m for months in own for m in months)
        if over := sum(1 for n in held.values() if n > 1):
            self.refusals["season_months_overlap"] = over
        if missing := sum(1 for m in MONTHS if m not in held):
            self.refusals["season_months_missing"] = missing
        self.month_group = {}
        for m in sorted(MONTHS):
            self.month_group[m] = next((s.id for s in spec.seasons if m in self.season_months[s.id]), NONE)

    def known(self, ids: Iterable[str]) -> bool:
        """Whether every season id exists; a missing one is counted as dangling."""
        missing = sum(1 for i in ids if i not in self.season_months)
        self.dangling += missing
        return missing == 0

    def months(self, ids: list[str]) -> frozenset[int]:
        return MONTHS if not ids else frozenset().union(*(self.season_months[i] for i in ids))

    def groups(self) -> dict[str, frozenset[int]]:
        """Each season used by some month (or the months in none), with those months."""
        out: dict[str, set[int]] = {}
        for m, g in self.month_group.items():
            out.setdefault(g, set()).add(m)
        return {g: frozenset(ms) for g, ms in out.items()}

    # -- periods ------------------------------------------------------------------------------------------------

    def periods(self) -> None:
        kept: list[Period] = [p for p in self.spec.periods if self.known(p.seasons)]
        self.counts["holiday_dropped"] = sum(1 for p in self.spec.periods if "holiday" in p.daytypes)
        cells: dict[str, set[Cell]] = {p.id: set() for p in kept}
        explicit = [p for p in kept if p.hours is not None]
        for p in explicit:
            assert p.hours is not None
            hours = {h for start, end in p.hours for h in rule_hours(start, end)}
            for d in self.daytypes(p):
                cells[p.id].update((d, m, h) for m in self.months(p.seasons) for h in hours)
        groups = self.groups()
        claimed: Counter[tuple[str, str]] = Counter()
        for p in kept:
            if not p.rest_of_day:
                continue
            for g in (list(groups) if not p.seasons else p.seasons):
                months = groups.get(g, frozenset()) if not p.seasons else self.season_months[g]
                for d in self.daytypes(p):
                    claimed[(g, d)] += 1
                    taken = {h for q in explicit if d in q.daytypes and (not q.seasons or g in q.seasons)
                             for start, end in q.hours or () for h in rule_hours(start, end)}
                    cells[p.id].update((d, m, h) for m in months for h in HOURS - taken)
        if conflict := sum(1 for n in claimed.values() if n > 1):
            self.refusals["rest_of_day_conflict"] = conflict
        self.period_cells = {pid: frozenset(c) for pid, c in cells.items()}

    @staticmethod
    def daytypes(p: Period) -> list[str]:
        return [d for d in DAYTYPES if d in p.daytypes]

    # -- tiers --------------------------------------------------------------------------------------------------

    def tiers(self) -> None:
        kept: list[Tier] = [t for t in self.spec.tiers if self.known(t.seasons)]
        self.tier_by_id = {t.id: t for t in self.spec.tiers}
        self.tier_lists: dict[str, tuple[str, ...]] = {}
        self.tier_bounds: dict[str, tuple[float | None, ...]] = {}
        repeated = inconsistent = 0
        seen: set[tuple[str, ...]] = set()
        for g in self.groups():
            mine = [(t.order, i, t) for i, t in enumerate(kept) if not t.seasons or (g != NONE and g in t.seasons)]
            ordered = [t for _, _, t in sorted(mine, key=lambda x: (x[0], x[1]))]
            self.tier_lists[g] = tuple(t.id for t in ordered)
            bounds = _bounds(ordered)
            self.tier_bounds[g] = bounds
            if self.tier_lists[g] in seen:
                continue
            seen.add(self.tier_lists[g])
            orders = Counter(t.order for t in ordered)
            repeated += sum(1 for n in orders.values() if n > 1)
            inconsistent += not _consistent(bounds)
        if repeated:
            self.refusals["tier_order_repeated"] = repeated
        if inconsistent:
            self.refusals["tier_bounds_inconsistent"] = inconsistent
        unsupported = {tid for ids in self.tier_lists.values() for tid in ids if self.tier_by_id[tid].basis != "month"}
        if unsupported:
            self.refusals["tier_basis_unsupported"] = len(unsupported)

    # -- prices -------------------------------------------------------------------------------------------------

    def rate_ok(self, r: Rate) -> bool:
        ok = self.known(r.seasons)
        for ref, pool in ((r.period, self.spec.periods), (r.tier, self.spec.tiers)):
            if ref is not None and all(x.id != ref for x in pool):
                self.dangling += 1
                ok = False
        return ok

    def prices(self) -> None:
        usable = [r for r in self.spec.rates if self.rate_ok(r)]
        rates = [r for r in usable if r.charge_class == "base"]
        applies = {r.id: self.cells_of(r) for r in rates}
        if mismatch := sum(1 for r in rates if self.tier_mismatch(r, applies[r.id])):
            self.refusals["tier_season_mismatch"] = mismatch
        self.price_cells(rates, applies)
        priced = {r.period for r in rates if r.period is not None}
        in_two = Counter(c for pid in priced for c in self.period_cells.get(pid, ()))
        if overlap := sum(1 for n in in_two.values() if n > 1):
            self.refusals["period_overlap"] = overlap
        same = Counter((r.value, r.unit, tuple(sorted(set(r.seasons))), r.period, r.tier)
                       for r in base_rates(self.spec))
        self.counts["duplicate_rate"] = sum(n * (n - 1) // 2 for n in same.values())

    def cells_of(self, r: Rate) -> set[Cell]:
        """The cells a rate's seasons and period reach (every tier position)."""
        months = self.months(r.seasons)
        where = self.period_cells.get(r.period, frozenset()) if r.period is not None else None
        return {c for c in ALL_CELLS if c[1] in months and (where is None or c in where)}

    def tier_mismatch(self, r: Rate, on: set[Cell]) -> bool:
        """A rate's tier is missing from the tier list of a season it applies in."""
        reached = {self.month_group[c[1]] for c in on}
        return r.tier is not None and any(r.tier not in self.tier_lists[g] for g in reached)

    def price_cells(self, rates: list[Rate], applies: dict[str, set[Cell]]) -> None:
        self.cells: dict[Cell, tuple[TierPrice, ...]] = {}
        self.first_uncovered: Cell | None = None
        uncovered = 0
        for c in ALL_CELLS:
            g = self.month_group[c[1]]
            ids = self.tier_lists[g] or (None,)
            row: list[TierPrice] = []
            for k, tid in enumerate(ids):
                summed = [r for r in rates if c in applies[r.id] and (r.tier is None or r.tier == tid)]
                if not summed:
                    break
                row.append((self.tier_bounds[g][k], sum(_dollars(r) for r in summed), tuple(r.id for r in summed)))
            if len(row) == len(ids):
                self.cells[c] = tuple(row)
            else:
                uncovered += 1
                self.first_uncovered = self.first_uncovered or c
        if not base_rates(self.spec):
            self.refusals["no_base_rate"] = 1
            self.first_uncovered = None
        elif uncovered:
            self.refusals["cells_uncovered"] = uncovered


def _dollars(r: Rate) -> float:
    return r.value / 100 if r.unit == "¢/kWh" else r.value


def _bounds(tiers: list[Tier]) -> tuple[float | None, ...]:
    if not tiers:
        return (None,)
    out: list[float | None] = []
    for t in tiers:
        prev = out[-1] if out else None
        if t.to_kwh is not None:
            out.append(t.to_kwh)
        else:
            out.append((prev or 0) + t.size_kwh if t.size_kwh is not None else None)
    return tuple(out)


def _consistent(bounds: tuple[float | None, ...]) -> bool:
    if any(b is None for b in bounds[:-1]):
        return False
    finite = [b for b in bounds if b is not None]
    return all(a < b for a, b in zip(finite, finite[1:], strict=False))


def untranslatable(spec: EnergySpec, res: Resolution) -> tuple[str, ...]:
    """Items the program cannot hold: a base rate named by an ambiguity, a tier whose basis is not monthly in a
    tier list some month uses, a holiday-only period priced by a base rate."""
    base = base_rates(spec)
    named = {rid for a in spec.ambiguities for rid in a.rates}
    tiers = {tid for ids in res.tier_lists.values() for tid in ids}
    priced = {r.period for r in base}
    return (*(f"rates/{r.id}" for r in base if r.id in named),
            *(f"tiers/{t.id}" for t in spec.tiers if t.id in tiers and t.basis != "month"),
            *(f"periods/{p.id}" for p in spec.periods if p.id in priced and set(p.daytypes) == {"holiday"}))


def resolve(spec: EnergySpec) -> Resolution:
    r = _Resolver(spec)
    r.seasons()
    r.periods()
    r.tiers()
    r.prices()
    if r.dangling:
        r.refusals["ref_unresolved"] = r.dangling
    res = Resolution(
        season_months=r.season_months, period_cells=r.period_cells, tier_lists=r.tier_lists,
        tier_bounds=r.tier_bounds, cells=r.cells, refusals={k: r.refusals[k] for k in REFUSALS if r.refusals[k]},
        counts={k: r.counts[k] for k in COUNTS}, first_uncovered=r.first_uncovered)
    return replace(res, untranslatable=untranslatable(spec, res))
