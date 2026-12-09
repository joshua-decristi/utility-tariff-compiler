"""Compose the program the energy-spec arm outputs: the retry baseline's program with its energy component replaced by
the spec's translation.

Translated: each distinct per-cell tuple of tier prices (bound, price, rate ids summed) becomes one energy period
``spec_e<i>``, numbered in order of first appearance over (weekday, then weekend; month; hour), so two seasons with
different tier bounds never share a period. A tier lists one constant per base rate summed, value and unit as the spec
states them, with the rate's evidence as its span; when a tier mixes ¢ and $, its ¢ parts are written in dollars. A
tier whose parts cannot be listed one per constant (more than ``MAX_PRICES``, or a rate id that two base rates share)
gets one constant holding the sum in $/kWh, op ``sum``, citing the first ``MAX_SPANS`` parts (counted
``prices_summed``). More than ``MAX_COMPONENT_PERIODS`` periods: the composition is refused ``too_many_periods`` and
treated as not translated.

Seasons are rebuilt from each month's signature (the baseline's season of the month, the energy weekday row, the
energy weekend row) and named ``spec_s<k>``. The baseline's time-of-use demand rules are copied into every new season
inside their own, its flat demand entries name the new seasons inside theirs, and its fixed and minimum charges,
time-of-use demand tiers, notes and meta are kept. Its energy component and the rules only that component used are
dropped.

Not translated: the strict arm (``fallback=False``) is the same composition without an energy component; the fallback
arm keeps the baseline's program unchanged. With no valid baseline program, a translated spec gives the energy-only
program to both, and an untranslated one (or none) gives no program (scored as no output). Nothing here reads the
answer key.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from tariff_compiler.energy_spec.spec import EnergySpec, Rate, base_rates
from tariff_compiler.energy_spec.translate import ALL_CELLS, Resolution, TierPrice
from tariff_compiler.ir.expand import DAYTYPES, Cell
from tariff_compiler.ir.importer import rules_for, seasons_from
from tariff_compiler.ir.model import MAX_COMPONENT_PERIODS, MAX_PRICES, MAX_SPANS, RateProgram

# RateProgram's fields in its own order (``ir_version`` is left to its default)
FIELDS = ("meta", "seasons", "periods", "fixed_charges", "minimum_charges", "energy", "demand_tou", "demand_flat",
          "assumptions", "unsupported")
KEPT = ("meta", "fixed_charges", "minimum_charges", "demand_tou", "assumptions", "unsupported")

Row = tuple[int, ...]


@dataclass(frozen=True)
class Composed:
    program: dict[str, Any] | None  # None only when the baseline has no valid program and the spec is not translated
    refused: str | None = None  # ``too_many_periods`` or None
    counts: dict[str, int] = field(default_factory=lambda: {"prices_summed": 0})


@dataclass(frozen=True)
class _Energy:
    periods: list[dict[str, Any]]  # PeriodTiers as JSON, named spec_e<i>
    weekday: list[Row]  # per month 0-11, the 0-based period index per hour
    weekend: list[Row]
    prices_summed: int


def _span(r: Rate) -> dict[str, Any]:
    return {"page": r.evidence.page, "quote": r.evidence.quote}


def _constant(value: float, unit: str, spans: Sequence[dict[str, Any]], op: str = "identity") -> dict[str, Any]:
    return {"value": value, "unit": unit, "charge_class": "base", "provenance": {"spans": list(spans), "op": op}}


def _prices(price: float, ids: tuple[str, ...], rates: Mapping[str, list[Rate]]) -> tuple[list[dict[str, Any]], bool]:
    """A tier's price constants, and whether they had to be summed into one."""
    if len(ids) > MAX_PRICES or any(len(rates[i]) > 1 for i in ids):
        cited = [r for i in dict.fromkeys(ids) for r in rates[i]][:MAX_SPANS]
        return [_constant(price, "$/kWh", [_span(r) for r in cited], "sum")], True
    parts = [rates[i][0] for i in ids]
    mixed = len({r.unit for r in parts}) > 1
    return [_constant(r.value / 100, "$/kWh", [_span(r)]) if mixed and r.unit == "¢/kWh"
            else _constant(r.value, r.unit, [_span(r)]) for r in parts], False


def _tiers(key: tuple[TierPrice, ...], rates: Mapping[str, list[Rate]]) -> tuple[list[dict[str, Any]], int]:
    out, summed = [], 0
    for upper, price, ids in key:
        prices, was_summed = _prices(price, ids, rates)
        summed += was_summed
        out.append({"max": None if upper is None else {"value": upper, "unit": "kWh"}, "prices": prices})
    return out, summed


def _energy(spec: EnergySpec, res: Resolution) -> _Energy | None:
    """The energy periods and matrices of a translated spec; None when they exceed the program's period cap."""
    index: dict[tuple[TierPrice, ...], int] = {}
    of: dict[Cell, int] = {}
    for c in ALL_CELLS:
        of[c] = index.setdefault(res.cells[c], len(index))
    if len(index) > MAX_COMPONENT_PERIODS:
        return None
    rates: dict[str, list[Rate]] = {}
    for r in base_rates(spec):
        rates.setdefault(r.id, []).append(r)
    periods, summed = [], 0
    for i, key in enumerate(index):
        tiers, n = _tiers(key, rates)
        summed += n
        periods.append({"period": f"spec_e{i + 1}", "tiers": tiers})
    weekday, weekend = ([tuple(of[(d, m, h)] for h in range(24)) for m in range(12)] for d in DAYTYPES)
    return _Energy(periods, weekday, weekend, summed)


def _season_of(b2: RateProgram | None, month: int) -> str | None:
    """The baseline's season holding a 0-based month: the first that lists it."""
    if b2 is None:
        return None
    return next((s.name for s in b2.seasons if month + 1 in s.months), None)


def _program(b2: RateProgram | None, energy: _Energy | None) -> dict[str, Any]:
    old = [_season_of(b2, m) for m in range(12)]
    rows: list[tuple[Row, Row] | None] = \
        [None] * 12 if energy is None else list(zip(energy.weekday, energy.weekend, strict=True))
    groups = seasons_from([(old[m], rows[m]) for m in range(12)])
    names = [f"spec_s{k + 1}" for k in range(len(groups))]
    inside = [old[g[0]] for g in groups]  # each new season's baseline season
    out: dict[str, Any] = {"seasons": [{"name": n, "months": [m + 1 for m in g]} for n, g in zip(names, groups,
                                                                                                strict=True)]}
    periods: list[dict[str, Any]] = []
    if energy is not None:
        rules = rules_for(energy.weekday, energy.weekend, groups, names, lambda p: f"spec_e{p + 1}")
        periods += [r.model_dump(mode="json") for r in rules]
        out["energy"] = energy.periods
    if b2 is not None:
        demand = {p.period for p in b2.demand_tou}
        for name, season in zip(names, inside, strict=True):
            periods += [{**r.model_dump(mode="json"), "season": name} for r in b2.periods
                        if r.period in demand and season is not None and r.season == season]
        for key in KEPT:
            if value := getattr(b2, key):
                out[key] = value.model_dump(mode="json") if key == "meta" else [x.model_dump(mode="json")
                                                                                  for x in value]
        if b2.demand_flat:
            out["demand_flat"] = [{**f.model_dump(mode="json"),
                                   "seasons": [n for n, s in zip(names, inside, strict=True) if s in f.seasons]}
                                  for f in b2.demand_flat]
    out["periods"] = periods
    return {k: out[k] for k in FIELDS if k in out}


def compose(b2: RateProgram | None, spec: EnergySpec | None, res: Resolution | None, *, fallback: bool) -> Composed:
    """The program the arm outputs from the baseline's final program (None when it failed the schema) and the spec's
    resolution (both None when the job has no spec, which is composed as not translated); ``fallback`` keeps the
    baseline's program when the spec is not translated."""
    translated = spec is not None and res is not None and res.translated
    energy = _energy(spec, res) if spec is not None and res is not None and translated else None
    refused = "too_many_periods" if translated and energy is None else None
    counts = {"prices_summed": 0 if energy is None else energy.prices_summed}
    if energy is None and b2 is None:
        return Composed(None, refused, counts)
    if energy is None and fallback:
        assert b2 is not None
        return Composed(b2.model_dump(mode="json"), refused, counts)
    return Composed(_program(b2, energy), refused, counts)


def program_text(d: Mapping[str, Any]) -> str:
    return json.dumps(d, ensure_ascii=False)
