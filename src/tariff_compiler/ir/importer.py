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

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from tariff_compiler.bench.build import schedule_code
from tariff_compiler.engine.canon import _FIXED_UNITS, _MIN_UNITS
from tariff_compiler.ir.model import (
    Constant,
    FlatDemand,
    Meta,
    PeriodRule,
    PeriodTiers,
    Provenance,
    RateProgram,
    Season,
    Tier,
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
              season_names: Sequence[str], name: Any, source: str | None = None) -> list[PeriodRule]:
    """Rules reproducing the two 12x24 matrices, given a season partition on which each matrix is constant."""
    prov = Provenance(source=source) if source else Provenance()
    out: list[PeriodRule] = []
    for months, sname in zip(seasons, season_names, strict=True):
        m = months[0]
        rows = [(("weekday", "weekend"), weekday[m])] if list(weekday[m]) == list(weekend[m]) else \
            [(("weekday",), weekday[m]), (("weekend",), weekend[m])]
        for daytypes, row in rows:
            for p, start, end in row_runs(row):
                out.append(PeriodRule(period=name(p), season=sname, daytypes=list(daytypes), hours=[start, end],
                                      provenance=prov))
    return out


# --- record -> IR -----------------------------------------------------------------------------------------------

def _truthy(v: Any) -> bool:
    return str(v).lower() in ("true", "1")


def _matrix(r: dict[str, Any], key: str, n_periods: int, default: Any = None) -> list[list[int]]:
    m = r.get(key, default)
    if not (isinstance(m, list) and len(m) == 12 and all(isinstance(row, list) and len(row) == 24 for row in m)):
        raise ImportFailed("malformed", f"{key} is not 12x24")
    if any(not isinstance(v, int) or not 0 <= v < n_periods for row in m for v in row):
        raise ImportFailed("malformed", f"{key} references a period outside the structure")
    return m


def import_record(r: dict[str, Any], doc_sha256: str | None = None) -> ImportResult:
    label = r.get("label", "")
    dropped: set[str] = set()
    ignored: set[str] = set()

    def prov(pointer: str) -> Provenance:
        return Provenance(source=f"urdb:{label}#{pointer}")

    def const(value: Any, unit: str, pointer: str, charge_class: str = "base") -> Constant:
        return Constant(value=float(value), unit=unit, charge_class=charge_class, provenance=prov(pointer))

    # features IR v0 cannot hold
    if (r.get("lookbackpercent") or 0) > 0 or (r.get("lookbackrange") or 0) > 0 or \
            any(_truthy(r.get(f"lookbackmonth{i}", "")) for i in range(12)):
        dropped.add("ratchet")
    if r.get("coincidentratestructure"):
        dropped.add("coincident_demand")
    if (r.get("demandreactivepowercharge") or 0) > 0:
        dropped.add("reactive_power")
    if r.get("fixedchargeeaaddl"):
        ignored.add("fixedchargeeaaddl")
    malformed: list[str] = []

    def tiers(structure: list[list[dict[str, Any]]], key: str, kind: str) -> list[list[Tier]]:
        price_unit, max_unit = ("$/kWh", "kWh") if kind == "energy" else ("$/kW", "kW")
        out = []
        for p, period in enumerate(structure):
            if not period:
                malformed.append(f"empty {key} period")
            built = []
            for t, tier in enumerate(period):
                unit = tier.get("unit")
                if (unit or max_unit).lower() != max_unit.lower():
                    dropped.add(f"{kind}_unit:{unit}")
                base = f"/{key}/{p}/{t}"
                prices = [const(tier.get("rate", 0.0) or 0.0, price_unit, base + "/rate")]
                if tier.get("adj"):
                    prices.append(const(tier["adj"], price_unit, base + "/adj", "adjustment"))
                if tier.get("sell"):
                    ignored.add("sell")
                mx = tier.get("max")
                built.append(Tier(max=None if mx is None else const(mx, max_unit, base + "/max"), prices=prices))
            out.append(built)
        return out

    energy = tiers(r["energyratestructure"], "energyratestructure", "energy") if r.get("energyratestructure") else None
    demand = tiers(r["demandratestructure"], "demandratestructure", "demand") if r.get("demandratestructure") else None
    flat = tiers(r["flatdemandstructure"], "flatdemandstructure", "demand") if r.get("flatdemandstructure") else None
    for unit_key, present in (("demandrateunit", demand), ("flatdemandunit", flat)):
        if present and (u := r.get(unit_key)) and u.lower() != "kw":
            dropped.add(f"{unit_key}:{u}")
    fixed: list[Constant] = []
    if v := r.get("fixedchargefirstmeter"):
        if (u := r.get("fixedchargeunits")) in FIXED_UNITS:
            fixed.append(const(v, u, "/fixedchargefirstmeter"))
        else:
            dropped.add(f"fixed_unit:{u}")
    minimum: list[Constant] = []
    if v := r.get("mincharge"):
        if (u := r.get("minchargeunits")) in MIN_UNITS:
            minimum.append(const(v, u, "/mincharge"))
        else:
            dropped.add(f"min_unit:{u}")

    # the drop report is complete here; a broken structure or matrix refuses the record with it attached
    try:
        if malformed:
            raise ImportFailed("malformed", malformed[0])
        if energy:
            ewd = _matrix(r, "energyweekdayschedule", len(energy))
            ewe = _matrix(r, "energyweekendschedule", len(energy), ewd)
        if demand:
            dwd = _matrix(r, "demandweekdayschedule", len(demand))
            dwe = _matrix(r, "demandweekendschedule", len(demand), dwd)
        if flat:
            fmonths = r.get("flatdemandmonths") or [0] * 12
            if len(fmonths) != 12 or any(not isinstance(m, int) or not 0 <= m < len(flat) for m in fmonths):
                raise ImportFailed("malformed", "flatdemandmonths")
    except ImportFailed as e:
        e.dropped = sorted(dropped)
        raise

    signatures = [(
        (tuple(ewd[m]), tuple(ewe[m])) if energy else None,
        (tuple(dwd[m]), tuple(dwe[m])) if demand else None,
        fmonths[m] if flat else None,
    ) for m in range(12)]
    groups = seasons_from(signatures)
    names = [f"S{i + 1}" for i in range(len(groups))]
    seasons = [Season(name=n, months=[m + 1 for m in g], provenance=prov("/schedules")) for n, g in zip(names, groups, strict=True)]
    rules: list[PeriodRule] = []
    out_energy: list[PeriodTiers] = []
    out_demand: list[PeriodTiers] = []
    out_flat: list[FlatDemand] = []
    if energy:
        rules += rules_for(ewd, ewe, groups, names, lambda p: f"E{p}", f"urdb:{label}#/energyweekdayschedule")
        out_energy = [PeriodTiers(period=f"E{p}", tiers=t) for p, t in enumerate(energy)]
    if demand:
        rules += rules_for(dwd, dwe, groups, names, lambda p: f"D{p}", f"urdb:{label}#/demandweekdayschedule")
        out_demand = [PeriodTiers(period=f"D{p}", tiers=t) for p, t in enumerate(demand)]
    if flat:
        out_flat = [FlatDemand(seasons=[n for n, g in zip(names, groups, strict=True) if fmonths[g[0]] == p], tiers=t)
                    for p, t in enumerate(flat)]

    variants = {k: str(r[k]) for k in ("phasewiring", "voltagecategory") if r.get(k)}
    meta = Meta(utility_eia_id=int(r["eiaid"]) if isinstance(r.get("eiaid"), (int, float)) else None,
                schedule_code=schedule_code(r.get("name", "")), variant_keys=variants, sector=r.get("sector"),
                doc_sha256=doc_sha256)
    if not (fixed or minimum or out_energy or out_demand or out_flat):
        return ImportResult(None, sorted(dropped), sorted(ignored))
    try:
        program = RateProgram(meta=meta, seasons=seasons, periods=rules, fixed_charges=fixed, minimum_charges=minimum,
                              energy=out_energy, demand_tou=out_demand, demand_flat=out_flat)
    except ValidationError as e:  # a V0 size cap (e.g. more periods than MAX_COMPONENT_PERIODS): never silent
        err = ImportFailed("ir_limit", ",".join(sorted({x["type"] for x in e.errors()})))
        err.dropped = sorted(dropped)
        raise err from None
    return ImportResult(program, sorted(dropped), sorted(ignored))
