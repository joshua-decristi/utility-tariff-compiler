"""Projection P: ``RateProgram`` IR -> URDB-JSON (spec §7.3), feeding the one scoring path both sides share.

P only re-shapes. Unit canonicalization (per-day/per-year -> per-month, cents -> dollars), the lossy-unit rule,
tier padding and PySAM are M1's ``engine/canon.py`` and ``engine/engine.py``: ``canonical(ir)`` is
``canon.canonicalize(to_urdb(ir))``, the same call the raw URDB leg makes. P emits each value in the unit the IR
states, in the URDB fields ``canonicalize`` reads (``fixedchargeunits``, ``minchargeunits``, a tier's
``"currency": "¢"``), and never converts a number itself.

Base convention (spec §7.2): a tier price, the fixed charge and the minimum charge are each the sum of their
``charge_class == "base"`` constants; other classes are dropped here, as URDB's ``adj`` is dropped by
``canonicalize``. The constants summed must share one unit (no conversion in P).

Refusals (``ProjectionError.reason``): ``uncovered_cells`` / ``overlapping_cells`` (the rules do not give one period
per cell), ``unknown_season``, ``mixed_units``, ``invalid_unit:<field>``. A candidate P refuses is not runnable.
"""

from __future__ import annotations

from typing import Any

from tariff_compiler.engine.canon import canonicalize
from tariff_compiler.ir.expand import expand, season_months
from tariff_compiler.ir.model import Constant, PeriodTiers, RateProgram, Tier

PRICE_UNITS = {"energy": ("$/kWh", "¢/kWh"), "demand": ("$/kW", "¢/kW")}
MAX_UNIT = {"energy": "kWh", "demand": "kW"}


class ProjectionError(ValueError):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def base_sum(consts: list[Constant], field: str) -> tuple[float, str | None]:
    """(sum of the base constants, their common unit); (0.0, None) when there is none."""
    base = [c for c in consts if c.charge_class == "base"]
    units = {c.unit for c in base}
    if len(units) > 1:
        raise ProjectionError("mixed_units", f"{field}: {sorted(units)}")
    return sum(c.value for c in base), (units.pop() if units else None)


def _tier(tier: Tier, kind: str, where: str) -> dict[str, Any]:
    rate, unit = base_sum(tier.prices, where)
    out: dict[str, Any] = {"rate": rate}
    if unit is not None and unit not in PRICE_UNITS[kind]:
        raise ProjectionError(f"invalid_unit:{kind}_price", f"{where}: {unit}")
    if unit is not None and unit.startswith("¢"):
        out["currency"] = "¢"
    if tier.max is not None:
        if tier.max.unit != MAX_UNIT[kind]:
            raise ProjectionError(f"invalid_unit:{kind}_max", f"{where}: {tier.max.unit}")
        out["max"] = tier.max.value
    return out


def _structure(parts: list[PeriodTiers], kind: str, key: str) -> list[list[dict[str, Any]]]:
    return [[_tier(t, kind, f"{key}/{p}/{i}") for i, t in enumerate(part.tiers)] for p, part in enumerate(parts)]


def _schedules(program: RateProgram, parts: list[PeriodTiers], key: str) -> tuple[list[list[int]], list[list[int]]]:
    ex = expand(program, [p.period for p in parts])
    if ex.unknown_seasons:
        raise ProjectionError("unknown_season", f"{key}: {ex.unknown_seasons}")
    if ex.uncovered:
        raise ProjectionError("uncovered_cells", f"{key}: {len(ex.uncovered)} cells")
    if ex.overlap:
        raise ProjectionError("overlapping_cells", f"{key}: {len(ex.overlap)} cells")
    assert ex.weekday is not None and ex.weekend is not None
    return ex.weekday, ex.weekend


def to_urdb(program: RateProgram) -> dict[str, Any]:
    """The IR as a URDB v8-shaped dict (the fields ``canonicalize`` reads)."""
    r: dict[str, Any] = {}
    for consts, value_key, unit_key in ((program.fixed_charges, "fixedchargefirstmeter", "fixedchargeunits"),
                                        (program.minimum_charges, "mincharge", "minchargeunits")):
        value, unit = base_sum(consts, value_key)
        if unit is not None and value:
            r[value_key], r[unit_key] = value, unit  # canonicalize marks a unit outside its list lossy
    if program.energy:
        r["energyratestructure"] = _structure(program.energy, "energy", "energy")
        r["energyweekdayschedule"], r["energyweekendschedule"] = _schedules(program, program.energy, "energy")
    if program.demand_tou:
        r["demandratestructure"] = _structure(program.demand_tou, "demand", "demand_tou")
        r["demandweekdayschedule"], r["demandweekendschedule"] = _schedules(program, program.demand_tou, "demand_tou")
    if program.demand_flat:
        months = season_months(program)
        structure = [[_tier(t, "demand", f"demand_flat/{p}/{i}") for i, t in enumerate(part.tiers)]
                     for p, part in enumerate(program.demand_flat)]
        month_period: list[int | None] = [None] * 12
        for p, part in enumerate(program.demand_flat):
            for s in part.seasons:
                if s not in months:
                    raise ProjectionError("unknown_season", f"demand_flat/{p}: {s}")
                for m in months[s]:
                    if month_period[m] is not None and month_period[m] != p:
                        raise ProjectionError("overlapping_cells", f"demand_flat: month {m + 1}")
                    month_period[m] = p
        if any(p is None for p in month_period):  # a season with no flat demand charge
            structure.append([{"rate": 0.0}])
            month_period = [len(structure) - 1 if p is None else p for p in month_period]
        r["flatdemandstructure"] = structure
        r["flatdemandmonths"] = month_period
    return r


def canonical(program: RateProgram) -> dict[str, Any]:
    """P + unit canonicalization + padding: the IR leg of §7.3 (``canon.NotScorable`` or ``ProjectionError``)."""
    return canonicalize(to_urdb(program))
