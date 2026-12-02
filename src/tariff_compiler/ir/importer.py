"""URDB -> IR importer with a drop report (spec §7.3, §12).

``import_record`` turns a URDB v8 record (as ``data/urdb.row_to_urdb_json`` builds it) into a ``RateProgram`` and
reports every feature IR v0 cannot hold (``ImportResult.dropped``). A record with a non-empty drop report is
*lossy*: excluded from primary results and counted. The drop report is built here, field by field, as the importer
meets each feature, and must equal the P0.2 detector ``canon.lossy_reasons`` on every record; a disagreement is a
bug in one of them, never a reason to re-exclude anything (hillclimb §8 item 1).

Drop codes (the detector's vocabulary): ``ratchet`` (lookback demand), ``coincident_demand``, ``reactive_power``,
``energy_unit:<unit>`` (an energy tier not in kWh per month), ``demand_unit:<unit>`` (a demand tier not in kW),
``flatdemandunit:<u>`` / ``demandrateunit:<u>``, ``fixed_unit:<u>`` and ``min_unit:<u>`` (a nonzero charge in a
unit outside the canonicalization list; annual minimums are among them).

What neither leg scores is imported or noted, not dropped: a tier's ``adj`` becomes a ``charge_class =
"adjustment"`` constant (P scores base only, as ``canonicalize`` drops ``adj``); ``sell`` rates and
``fixedchargeeaaddl`` are listed in ``ImportResult.ignored``.

Matrices become rules: months with identical rows in every schedule (energy and demand, weekday and weekend, and
the flat-demand period) form one season; each row becomes one rule per maximal run of a period (a run through
midnight is one wrapping rule); weekday and weekend share rules when their rows are equal. Energy periods are named
``E<i>`` and demand periods ``D<i>`` after their URDB index, and every URDB period is kept in its URDB position,
used or not, so P rebuilds the same structure.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from pydantic import ValidationError

from tariff_compiler.bench.build import schedule_code
from tariff_compiler.engine.canon import _FIXED_UNITS, _MIN_UNITS
from tariff_compiler.ir.expand import Matrices, Matrix
from tariff_compiler.ir.model import (
    MAX_UNIT,
    PRICE_UNITS,
    ChargeClass,
    ComponentKind,
    Constant,
    DayType,
    FlatDemand,
    Meta,
    PeriodRule,
    PeriodTiers,
    Provenance,
    RateProgram,
    Season,
    Tier,
    Unit,
)

IMPORTER_VERSION = "urdb-ir-0.1"
FIXED_UNITS = tuple(_FIXED_UNITS)  # the canonicalization lists (engine/canon.py), not a copy
MIN_UNITS = tuple(_MIN_UNITS)


class ImportFailed(ValueError):
    """The record cannot be read (``malformed``) or exceeds an IR size cap (``ir_limit``): it is not lossy."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.dropped: list[str] = []  # the drop report, complete even for a malformed record


@dataclass
class ImportResult:
    program: RateProgram | None
    dropped: list[str]  # the drop report (sorted, unique)
    ignored: list[str] = field(default_factory=list)


# --- matrices -> rules ------------------------------------------------------------------------------------------

def row_runs(row: Sequence[int]) -> list[tuple[int, int, int]]:
    """(period, start, end) per maximal run of one day's row; a run through midnight is one wrapping interval."""
    runs: list[tuple[int, int, int]] = []
    start = 0
    for h in range(1, 25):
        if h == 24 or row[h] != row[start]:
            runs.append((row[start], start, h))
            start = h
    if len(runs) > 1 and runs[0][0] == runs[-1][0]:
        first, last = runs[0], runs.pop()
        runs[0] = (first[0], last[1], first[2])
    return runs


def seasons_from(signatures: Sequence[Any]) -> list[list[int]]:
    """Months (0-based) grouped by identical signature, in order of first appearance."""
    groups: dict[Any, list[int]] = {}
    for m, sig in enumerate(signatures):
        groups.setdefault(sig, []).append(m)
    return list(groups.values())


def rules_for(weekday: Sequence[Sequence[int]], weekend: Sequence[Sequence[int]], seasons: Sequence[Sequence[int]],
              season_names: Sequence[str], name: Callable[[int], str], source: str | None = None) -> list[PeriodRule]:
    """Rules reproducing the two 12x24 matrices, given a season partition on which each matrix is constant."""
    prov = Provenance(source=source) if source else Provenance()
    out: list[PeriodRule] = []
    for months, sname in zip(seasons, season_names, strict=True):
        m = months[0]
        rows: list[tuple[tuple[DayType, ...], Sequence[int]]] = \
            [(("weekday", "weekend"), weekday[m])] if list(weekday[m]) == list(weekend[m]) else \
            [(("weekday",), weekday[m]), (("weekend",), weekend[m])]
        for daytypes, row in rows:
            for p, start, end in row_runs(row):
                out.append(PeriodRule(period=name(p), season=sname, daytypes=list(daytypes), hours=[start, end],
                                      provenance=prov))
    return out


# --- record -> IR -----------------------------------------------------------------------------------------------

def _truthy(v: Any) -> bool:
    return str(v).lower() in ("true", "1")


def _prov(label: str, pointer: str) -> Provenance:
    return Provenance(source=f"urdb:{label}#{pointer}")


def _const(label: str, value: Any, unit: Unit, pointer: str, charge_class: ChargeClass = "base") -> Constant:
    return Constant(value=float(value), unit=unit, charge_class=charge_class, provenance=_prov(label, pointer))


def _unsupported(r: dict[str, Any]) -> set[str]:
    """Drop codes of the record-level features IR v0 cannot hold."""
    out: set[str] = set()
    if (r.get("lookbackpercent") or 0) > 0 or (r.get("lookbackrange") or 0) > 0 or \
            any(_truthy(r.get(f"lookbackmonth{i}", "")) for i in range(12)):
        out.add("ratchet")
    if r.get("coincidentratestructure"):
        out.add("coincident_demand")
    if (r.get("demandreactivepowercharge") or 0) > 0:
        out.add("reactive_power")
    return out


@dataclass
class _Component:
    """One URDB tier structure read as IR tiers, one list per URDB period, with what reading it found."""

    periods: list[list[Tier]] = field(default_factory=list)
    dropped: set[str] = field(default_factory=set)
    ignored: set[str] = field(default_factory=set)
    malformed: list[str] = field(default_factory=list)


def _component(r: dict[str, Any], label: str, key: str, kind: ComponentKind) -> _Component | None:
    """The tier structure under ``key``; None when the record has none."""
    if not (structure := r.get(key)):
        return None
    price_unit, max_unit = PRICE_UNITS[kind][0], MAX_UNIT[kind]
    out = _Component()
    for p, period in enumerate(structure):
        if not period:
            out.malformed.append(f"empty {key} period")
        built = []
        for t, tier in enumerate(period):
            unit = tier.get("unit")
            if (unit or max_unit).lower() != max_unit.lower():
                out.dropped.add(f"{kind}_unit:{unit}")
            base = f"/{key}/{p}/{t}"
            prices = [_const(label, tier.get("rate", 0.0) or 0.0, price_unit, base + "/rate")]
            if tier.get("adj"):
                prices.append(_const(label, tier["adj"], price_unit, base + "/adj", "adjustment"))
            if tier.get("sell"):
                out.ignored.add("sell")
            mx = tier.get("max")
            built.append(Tier(max=None if mx is None else _const(label, mx, max_unit, base + "/max"), prices=prices))
        out.periods.append(built)
    return out


def _unit_drops(r: dict[str, Any], demand: _Component | None, flat: _Component | None) -> set[str]:
    """Drop codes for a demand structure whose record-level unit is not kW."""
    out: set[str] = set()
    for unit_key, present in (("demandrateunit", demand), ("flatdemandunit", flat)):
        if present is not None and (u := r.get(unit_key)) and u.lower() != "kw":
            out.add(f"{unit_key}:{u}")
    return out


class _ChargeField(NamedTuple):
    key: str  # the charge's value
    unit_key: str
    units: tuple[str, ...]  # the units canonicalization reads; any other is dropped
    code: str  # the drop code's prefix


_FIXED = _ChargeField("fixedchargefirstmeter", "fixedchargeunits", FIXED_UNITS, "fixed_unit")
_MINIMUM = _ChargeField("mincharge", "minchargeunits", MIN_UNITS, "min_unit")


def _charge(r: dict[str, Any], label: str, f: _ChargeField) -> tuple[list[Constant], set[str]]:
    """A fixed or minimum charge: its constant, or its drop code when its unit is outside the list."""
    if not (v := r.get(f.key)):
        return [], set()
    if (u := r.get(f.unit_key)) in f.units:
        return [_const(label, v, u, f"/{f.key}")], set()
    return [], {f"{f.code}:{u}"}


def _matrix(r: dict[str, Any], key: str, n_periods: int, default: Any = None) -> Matrix:
    m = r.get(key, default)
    if not (isinstance(m, list) and len(m) == 12 and all(isinstance(row, list) and len(row) == 24 for row in m)):
        raise ImportFailed("malformed", f"{key} is not 12x24")
    if any(not isinstance(v, int) or not 0 <= v < n_periods for row in m for v in row):
        raise ImportFailed("malformed", f"{key} references a period outside the structure")
    return m


def _matrices(r: dict[str, Any], kind: ComponentKind, n_periods: int) -> Matrices:
    """A TOU component's weekday and weekend schedules; the weekend one defaults to the weekday one."""
    weekday = _matrix(r, f"{kind}weekdayschedule", n_periods)
    return Matrices(weekday, _matrix(r, f"{kind}weekendschedule", n_periods, weekday))


def _flat_months(r: dict[str, Any], n_periods: int) -> list[int]:
    months = r.get("flatdemandmonths") or [0] * 12
    if len(months) != 12 or any(not isinstance(m, int) or not 0 <= m < n_periods for m in months):
        raise ImportFailed("malformed", "flatdemandmonths")
    return months


@dataclass(frozen=True)
class _Schedules:
    """When each component present applies: a TOU component's matrices, the flat demand period of each month."""

    energy: Matrices | None
    demand: Matrices | None
    flat_months: list[int] | None

    def signature(self, month: int) -> tuple[Any, ...]:
        """What applies in ``month``; months with equal signatures form one season."""
        rows = [None if m is None else (tuple(m.weekday[month]), tuple(m.weekend[month]))
                for m in (self.energy, self.demand)]
        return (*rows, None if self.flat_months is None else self.flat_months[month])


def _schedules(r: dict[str, Any], energy: _Component | None, demand: _Component | None,
               flat: _Component | None) -> _Schedules:
    """``ImportFailed("malformed")`` when a structure or a schedule is broken."""
    malformed = [m for c in (energy, demand, flat) if c is not None for m in c.malformed]
    if malformed:
        raise ImportFailed("malformed", malformed[0])
    return _Schedules(None if energy is None else _matrices(r, "energy", len(energy.periods)),
                      None if demand is None else _matrices(r, "demand", len(demand.periods)),
                      None if flat is None else _flat_months(r, len(flat.periods)))


class _Seasons(NamedTuple):
    groups: list[list[int]]  # months (0-based) per season
    names: list[str]


def _seasons(schedules: _Schedules) -> _Seasons:
    groups = seasons_from([schedules.signature(m) for m in range(12)])
    return _Seasons(groups, [f"S{i + 1}" for i in range(len(groups))])


def _tou(label: str, kind: ComponentKind, component: _Component | None, matrices: Matrices | None,
         seasons: _Seasons) -> tuple[list[PeriodRule], list[PeriodTiers]]:
    """A TOU component's rules and periods, named ``E<i>`` (energy) or ``D<i>`` (demand) after the URDB index."""
    if component is None or matrices is None:
        return [], []
    letter = "E" if kind == "energy" else "D"
    rules = rules_for(matrices.weekday, matrices.weekend, seasons.groups, seasons.names, lambda p: f"{letter}{p}",
                      f"urdb:{label}#/{kind}weekdayschedule")
    return rules, [PeriodTiers(period=f"{letter}{p}", tiers=t) for p, t in enumerate(component.periods)]


def _flat(component: _Component | None, months: list[int] | None, seasons: _Seasons) -> list[FlatDemand]:
    if component is None or months is None:
        return []
    return [FlatDemand(seasons=[n for n, g in zip(seasons.names, seasons.groups, strict=True) if months[g[0]] == p],
                       tiers=t) for p, t in enumerate(component.periods)]


def _meta(r: dict[str, Any], doc_sha256: str | None) -> Meta:
    variants = {k: str(r[k]) for k in ("phasewiring", "voltagecategory") if r.get(k)}
    return Meta(utility_eia_id=int(r["eiaid"]) if isinstance(r.get("eiaid"), (int, float)) else None,
                schedule_code=schedule_code(r.get("name", "")), variant_keys=variants, sector=r.get("sector"),
                doc_sha256=doc_sha256)


def import_record(r: dict[str, Any], doc_sha256: str | None = None) -> ImportResult:
    label = r.get("label", "")
    dropped = _unsupported(r)
    ignored = {"fixedchargeeaaddl"} if r.get("fixedchargeeaaddl") else set()
    energy = _component(r, label, "energyratestructure", "energy")
    demand = _component(r, label, "demandratestructure", "demand")
    flat = _component(r, label, "flatdemandstructure", "demand")
    for c in (energy, demand, flat):
        if c is not None:
            dropped |= c.dropped
            ignored |= c.ignored
    dropped |= _unit_drops(r, demand, flat)
    fixed, fixed_dropped = _charge(r, label, _FIXED)
    minimum, minimum_dropped = _charge(r, label, _MINIMUM)
    dropped |= fixed_dropped | minimum_dropped

    # the drop report is complete here; a broken structure or schedule refuses the record with it attached
    try:
        schedules = _schedules(r, energy, demand, flat)
    except ImportFailed as e:
        e.dropped = sorted(dropped)
        raise

    seasons = _seasons(schedules)
    season_list = [Season(name=n, months=[m + 1 for m in g], provenance=_prov(label, "/schedules"))
                   for n, g in zip(seasons.names, seasons.groups, strict=True)]
    energy_rules, out_energy = _tou(label, "energy", energy, schedules.energy, seasons)
    demand_rules, out_demand = _tou(label, "demand", demand, schedules.demand, seasons)
    out_flat = _flat(flat, schedules.flat_months, seasons)
    meta = _meta(r, doc_sha256)
    if not (fixed or minimum or out_energy or out_demand or out_flat):
        return ImportResult(None, sorted(dropped), sorted(ignored))
    try:
        program = RateProgram(meta=meta, seasons=season_list, periods=energy_rules + demand_rules, fixed_charges=fixed,
                              minimum_charges=minimum, energy=out_energy, demand_tou=out_demand, demand_flat=out_flat)
    except ValidationError as e:  # a V0 size cap (e.g. more periods than MAX_COMPONENT_PERIODS): never silent
        err = ImportFailed("ir_limit", ",".join(sorted({x["type"] for x in e.errors()})))
        err.dropped = sorted(dropped)
        raise err from None
    return ImportResult(program, sorted(dropped), sorted(ignored))
