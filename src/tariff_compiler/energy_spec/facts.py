"""Energy facts and failure location, at analysis time only: this module reads the answer key, so nothing that runs a
job, checks a spec or composes a program imports it.

A cell's price tuple is its ``(upper kWh | None, $/kWh)`` per tier position, consecutive tiers with equal rate merged
(so canonicalization's padding is not a tier). A fact is ``(rate rounded to 9 places, upper)`` with the set of cells
where it applies. A key fact matches a candidate fact when the rates agree within the contract's materiality
(``reasons._same``), the bounds are equal (both unbounded, or within 1e-6 relative) and the cell sets are equal.

``localise`` gives a wrong output of the energy-spec arm the first class that holds: ``no_spec``,
``composition_execution``, ``translation``, ``extraction``, ``missing_provision``, ``association``; with flags
``outside_round_trip`` (the spec uses a construct the round trip does not exercise), ``translator_refused``,
``possible_label_issue`` and ``key_value_off_schedule_pages``.

``spec_of_canonical`` writes the spec code would write for a canonical energy component; ``round_trip`` checks that
the translator and the composition give that energy back.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from tariff_compiler.bench import lexicon as lx
from tariff_compiler.diagnosis.reasons import _same, differing_components
from tariff_compiler.energy_spec.checks import check
from tariff_compiler.energy_spec.compose import compose
from tariff_compiler.energy_spec.spec import EnergySpec, base_rates
from tariff_compiler.energy_spec.translate import ALL_CELLS, Resolution, resolve
from tariff_compiler.engine.canon import INF, NotScorable
from tariff_compiler.ir.expand import DAYTYPES, Cell
from tariff_compiler.ir.importer import row_runs
from tariff_compiler.ir.model import RateProgram
from tariff_compiler.ir.project import ProjectionError, canonical

Upper = float | None
CellPrices = tuple[tuple[Upper, float], ...]  # per merged tier position: (upper kWh or None, $/kWh)
Cells = dict[Cell, CellPrices]
Facts = dict[tuple[float, Upper], frozenset[Cell]]
Fact = tuple[tuple[float, Upper], frozenset[Cell]]  # one item of Facts

CLASSES = ("no_spec", "composition_execution", "translation", "extraction", "missing_provision", "association")
FLAGS = ("outside_round_trip", "translator_refused", "possible_label_issue", "key_value_off_schedule_pages")
UPPER_REL = 1e-6


def _merged(tiers: Iterable[tuple[float, float]]) -> CellPrices:
    """Consecutive tiers with equal rate merged into the later one; an upper at or past ``INF / 10`` is None."""
    out: list[tuple[Upper, float]] = []
    for upper, rate in tiers:
        u = None if upper is None or upper >= INF / 10 else float(upper)
        r = round(float(rate), 9)
        if out and out[-1][1] == r:
            out[-1] = (u, r)
        else:
            out.append((u, r))
    return tuple(out)


def price_cells(energy: Mapping[str, Any] | None) -> Cells:
    """Each cell's merged tier prices from a canonical energy component (``tiers``, ``weekday``, ``weekend``)."""
    if not energy:
        return {}
    return {(d, m, h): _merged(energy["tiers"][energy[d][m][h]]) for d, m, h in ALL_CELLS}


def spec_cells(res: Resolution) -> Cells:
    """The same shape from a resolution: every fully priced cell (partial when refused)."""
    return {c: _merged((upper, price) for upper, price, _ in tiers) for c, tiers in res.cells.items()}


def facts(cells: Cells) -> Facts:
    out: dict[tuple[float, Upper], set[Cell]] = defaultdict(set)
    for c, tiers in cells.items():
        for upper, rate in tiers:
            out[(rate, upper)].add(c)
    return {k: frozenset(v) for k, v in out.items()}


def _same_upper(a: Upper, b: Upper) -> bool:
    if a is None or b is None:
        return a is b
    return abs(a - b) <= UPPER_REL * max(abs(a), abs(b))


def _matches(key: Fact, cand: Fact) -> bool:
    (r, u), s = key
    (r2, u2), s2 = cand
    return _same(r, r2) and _same_upper(u, u2) and s == s2


@dataclass(frozen=True)
class FactScore:
    key_facts: int
    matched_key: int
    cand_facts: int
    matched_cand: int

    @property
    def exact(self) -> bool:
        """Every key fact and every candidate fact matched."""
        return self.matched_key == self.key_facts and self.matched_cand == self.cand_facts


def match(key: Facts, cand: Facts) -> FactScore:
    k, c = list(key.items()), list(cand.items())
    return FactScore(len(k), sum(any(_matches(x, y) for y in c) for x in k),
                     len(c), sum(any(_matches(x, y) for x in k) for y in c))


# -- values ---------------------------------------------------------------------------------------------------------

def _dollars(value: float, unit: str) -> float:
    return value / 100 if unit == "¢/kWh" else value


def spec_values(spec: EnergySpec, res: Resolution) -> tuple[float, ...]:
    """Every rate value of any class (cents read as dollars) and every summed price of the resolved cells."""
    return (*(_dollars(r.value, r.unit) for r in spec.rates),
            *(rate for tiers in spec_cells(res).values() for _, rate in tiers))


def cell_values(cells: Cells) -> tuple[float, ...]:
    """The prices of an output's cells (a canonical energy's prices are already summed)."""
    return tuple({rate for tiers in cells.values() for _, rate in tiers})


def value_present(rate: float, values: Iterable[float]) -> bool:
    return any(_same(rate, v) for v in values)


def value_recall(key: Cells, values: Iterable[float]) -> tuple[int, int]:
    """(present, total) over the key's distinct nonzero rates."""
    vals = tuple(values)
    rates = {rate for tiers in key.values() for _, rate in tiers if rate != 0}
    return sum(value_present(r, vals) for r in rates), len(rates)


# -- failure location -----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Location:
    cls: str
    sub_kind: str | None = None
    flags: tuple[str, ...] = ()


def _constant_where(key: Cells, spec: Cells, group: Any) -> bool:
    """The spec is constant along a dimension (covered cells grouped by ``group`` hold one spec tuple) and some group
    of covered cells has two key tuples (the witness)."""
    spec_of: dict[Any, set[CellPrices]] = defaultdict(set)
    key_of: dict[Any, set[CellPrices]] = defaultdict(set)
    for c, tiers in spec.items():
        spec_of[group(c)].add(tiers)
        key_of[group(c)].add(key.get(c, ()))
    return all(len(v) == 1 for v in spec_of.values()) and any(len(v) > 1 for v in key_of.values())


def _missing_provision(key: Cells, spec: Cells) -> bool:
    between_months = _constant_where(key, spec, lambda c: (c[0], c[2]))
    within_month = _constant_where(key, spec, lambda c: c[1])
    across_tiers = (all(len(t) == 1 for t in spec.values()) and any(len(key.get(c, ())) > 1 for c in spec))
    return between_months or within_month or across_tiers


def _fact_order(fact: tuple[float, Upper]) -> tuple[float, float]:
    return fact[0], INF if fact[1] is None else fact[1]


def _association(key: Facts, spec_facts: Facts, spec: EnergySpec, res: Resolution) -> str:
    unmatched = [k for k in sorted(key, key=_fact_order)
                 if not any(_matches((k, key[k]), y) for y in spec_facts.items())]
    if not unmatched:
        return "other"
    rate, _ = first = unmatched[0]
    other = [_dollars(r.value, r.unit) for r in spec.rates if r.charge_class != "base"]
    base = [*(_dollars(r.value, r.unit) for r in base_rates(spec)),
            *(p for tiers in spec_cells(res).values() for _, p in tiers)]
    if value_present(rate, other) and not value_present(rate, base):
        return "charge_class"
    same = sorted((f for f in spec_facts if _same(rate, f[0])), key=_fact_order)
    if not same:
        return "other"
    cells = key[first]
    best = max(same, key=lambda f: len(spec_facts[f] & cells))  # max keeps the first of equal overlaps
    if {c[1] for c in spec_facts[best]} != {c[1] for c in cells}:
        return "season"
    return "period" if spec_facts[best] != cells else "tier"


def _outside_round_trip(spec: EnergySpec) -> bool:
    return (any(s.dates is not None for s in spec.seasons)
            or any(p.rest_of_day or "holiday" in p.daytypes for p in spec.periods)
            or any(t.size_kwh is not None for t in spec.tiers)
            or any(r.unit == "¢/kWh" for r in spec.rates))


def _printed(rate: float, pages: list[str]) -> bool:
    v = lx.to_decimal(rate)
    return any(o.value == v or o.dollars() == v or o.value / 100 == v for o in lx.occurrences(pages))


def _label_flags(key: Facts, spec: Cells, sched_pages: list[str]) -> tuple[str, ...]:
    """A nonzero key fact with a cell the spec prices at another value; sub-flag when one such key value is printed
    on no schedule page."""
    off = {rate for (rate, _), cells in key.items() if rate != 0
           for c in cells if c in spec and not any(_same(rate, p) for _, p in spec[c])}
    if not off:
        return ()
    return ("possible_label_issue",
            *(("key_value_off_schedule_pages",) if any(not _printed(r, sched_pages) for r in off) else ()))


def _classify(gt: Mapping[str, Any], cand: Mapping[str, Any] | None, spec: EnergySpec, res: Resolution,
              compose_refused: str | None) -> tuple[str, str | None]:
    key_cells, cells = price_cells(gt.get("energy")), spec_cells(res)
    key, mine = facts(key_cells), facts(cells)
    if cand is not None and "energy" not in differing_components(dict(gt), dict(cand)):
        return "composition_execution", "other_components"
    if compose_refused == "too_many_periods":
        return "composition_execution", "refused"
    if match(key, mine).exact:
        return "translation", None
    present, total = value_recall(key_cells, spec_values(spec, res))
    if present < total:
        return "extraction", None
    if _missing_provision(key_cells, cells):
        return "missing_provision", None
    return "association", _association(key, mine, spec, res)


def localise(gt: Mapping[str, Any], cand: Mapping[str, Any] | None, spec: EnergySpec | None, pages: list[str], *,
             compose_refused: str | None = None) -> Location:
    """The class and flags of one wrong final output of the arm: ``cand`` is its canonical program when it ran
    (``incorrect``), None when it did not (``compile_failed``); ``gt`` is the answer key's canonical program, ``spec``
    the final spec and ``pages`` the document's pages."""
    if spec is None:
        return Location("no_spec")
    res = resolve(spec)
    flags: list[str] = []
    if _outside_round_trip(spec):
        flags.append("outside_round_trip")
    if not res.translated:
        flags.append("translator_refused")
    if check(spec, pages, res).passes:
        first, last = spec.schedule.first_page, spec.schedule.last_page
        flags += _label_flags(facts(price_cells(gt.get("energy"))), spec_cells(res), pages[max(first, 1) - 1:last])
    return Location(*_classify(gt, cand, spec, res, compose_refused), tuple(flags))


# -- round trip -----------------------------------------------------------------------------------------------------

def _bounds(energy: Mapping[str, Any], m: int) -> tuple[Upper, ...]:
    """A month's tier bounds: those of its non-uniform periods (one list, by padding), padding's repeated last bound
    dropped; a single unbounded tier when every period of the month is uniform."""
    used = sorted({p for d in DAYTYPES for p in energy[d][m]})
    for p in used:
        tiers = energy["tiers"][p]
        if len({rate for _, rate in tiers}) > 1:
            uppers = [None if mx >= INF / 10 else float(mx) for mx, _ in tiers]
            while len(uppers) > 1 and uppers[-1] is None and uppers[-2] is None:
                uppers.pop()
            return tuple(uppers)
    return (None,)


def _ev() -> dict[str, Any]:
    return {"page": 1, "quote": "round trip"}


def spec_of_canonical(energy: Mapping[str, Any]) -> EnergySpec:
    """The spec code writes for a canonical energy: seasons = months grouped by (weekday row, weekend row, tier
    bounds); per season its tiers; per (season, period, daytype) one period with the row's maximal runs as hours; one
    base rate in $/kWh per period and tier position."""
    groups: dict[Any, list[int]] = {}
    for m in range(12):
        sig = (tuple(energy["weekday"][m]), tuple(energy["weekend"][m]), _bounds(energy, m))
        groups.setdefault(sig, []).append(m)
    seasons, periods, tiers, rates = [], [], [], []
    for s, ((_, _, bounds), months) in enumerate(groups.items()):
        sid = f"s{s + 1}"
        seasons.append({"id": sid, "months": [m + 1 for m in months], "evidence": _ev()})
        tier_ids = [f"{sid}_t{k + 1}" for k in range(len(bounds))] if len(bounds) > 1 else [None]
        if len(bounds) > 1:
            tiers += [{"id": tid, "order": k + 1, "to_kwh": b, "seasons": [sid], "basis": "month", "evidence": _ev()}
                      for k, (tid, b) in enumerate(zip(tier_ids, bounds, strict=True))]
        m = months[0]
        for d in DAYTYPES:
            hours: dict[int, list[list[int]]] = {}
            for p, start, end in row_runs(energy[d][m]):
                hours.setdefault(p, []).append([start, end])
            for p, intervals in hours.items():
                pid = f"{sid}_p{p}_{d}"
                periods.append({"id": pid, "seasons": [sid], "daytypes": [d], "hours": intervals, "evidence": _ev()})
                rates += [{"id": f"{pid}_{k + 1}", "value": energy["tiers"][p][k][1], "unit": "$/kWh",
                           "charge_class": "base", "seasons": [sid], "period": pid, "tier": tid, "evidence": _ev()}
                          for k, tid in enumerate(tier_ids)]
    return EnergySpec.model_validate({
        "schedule": {"name": "round trip", "first_page": 1, "last_page": 1, "evidence": _ev()},
        "seasons": seasons, "periods": periods, "tiers": tiers, "rates": rates})


def round_trip(energy: Mapping[str, Any]) -> bool:
    """The key's energy -> spec by code -> translator gives the key's cells, and so does the composed program."""
    try:
        spec = spec_of_canonical(energy)
    except ValidationError:
        return False
    res = resolve(spec)
    want = price_cells(energy)
    if spec_cells(res) != want:
        return False
    composed = compose(None, spec, res, fallback=False).program
    if composed is None:
        return False
    try:
        back = canonical(RateProgram.model_validate(composed))
    except (ValidationError, ProjectionError, NotScorable):
        return False
    return price_cells(back["energy"]) == want
