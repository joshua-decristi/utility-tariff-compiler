"""V1 invariants (spec §10.1): impossible programs. Every finding is a hard fail (spec §8.1 "clean").

The five invariants of the spec, each with its finding codes:

1. **Seasons partition the 12 months**: ``season_month_missing`` (a month in no season), ``season_month_duplicate``
   (a month in two seasons or twice in one), plus ``duplicate_name`` for two seasons with one name and
   ``unknown_season`` for a rule or flat-demand entry naming a season that does not exist.
2. **Period rules expand to exactly one period per cell**, for each component (energy, TOU demand) on its own
   period names: ``cell_uncovered``, ``cell_overlap``; ``duplicate_name`` for a period listed twice in one
   component; ``flat_season_overlap`` for a season in two flat-demand entries.
3. **Tiers monotone**: ``tier_max_missing`` (a tier other than the last has no maximum), ``tier_not_increasing``
   (maxima not strictly increasing).
4. **Non-negative**: ``negative_value`` for a base constant below zero. Interpretation (owner queue): constants of
   another charge class are not part of the scored program (P drops them) and may be credits; URDB's ``adj``
   values, imported as ``adjustment`` constants, are negative on 3 of 113 dev GT-R records.
5. **Valid units**: ``invalid_unit`` when a constant's unit does not fit its field (energy price $/kWh or ¢/kWh;
   demand price $/kW or ¢/kW; energy maximum kWh; demand maximum kW; fixed charge and minimum charge from the
   canonicalization lists in ``engine/canon.py``), ``mixed_units`` when the base constants one number is summed
   from (a tier's prices, the fixed charges, the minimum charges) do not share a unit.

A finding is ``(code, path, count)``: a JSON Pointer into the program, or for cells the first cell (such as
``energy@weekday/m1/h17``) with the number of cells in ``count``.
"""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from tariff_compiler.ir.expand import Cell, expand
from tariff_compiler.ir.model import FIELD_UNITS, Constant, RateProgram, Tier, constants

V1Code = Literal["season_month_missing", "season_month_duplicate", "duplicate_name", "unknown_season", "cell_uncovered",
                 "cell_overlap", "flat_season_overlap", "tier_max_missing", "tier_not_increasing", "negative_value",
                 "invalid_unit", "mixed_units"]


@dataclass(frozen=True)
class Finding:
    code: V1Code
    path: str
    count: int = 1


def _tiers(path: str, tiers: list[Tier]) -> list[Finding]:
    out = []
    maxima = [t.max.value if t.max is not None else None for t in tiers]
    for i, mx in enumerate(maxima[:-1]):
        if mx is None:
            out.append(Finding("tier_max_missing", f"{path}/tiers/{i}/max"))
    known = [(i, mx) for i, mx in enumerate(maxima) if mx is not None]
    for (_, a), (j, b) in itertools.pairwise(known):
        if not b > a:
            out.append(Finding("tier_not_increasing", f"{path}/tiers/{j}/max"))
    return out


def _mixed(path: str, consts: list[Constant]) -> list[Finding]:
    units = {c.unit for c in consts if c.charge_class == "base"}
    return [Finding("mixed_units", path)] if len(units) > 1 else []


def v1(program: RateProgram) -> list[Finding]:
    out: list[Finding] = []
    # 1. seasons
    names = Counter(s.name for s in program.seasons)
    out += [Finding("duplicate_name", f"/seasons/{n}") for n, k in names.items() if k > 1]
    months = Counter(m for s in program.seasons for m in s.months)
    out += [Finding("season_month_missing", f"/seasons@month{m}") for m in range(1, 13) if months[m] == 0]
    out += [Finding("season_month_duplicate", f"/seasons@month{m}") for m in range(1, 13) if months[m] > 1]
    out += [Finding("unknown_season", f"/periods/{i}/season") for i, r in enumerate(program.periods) if r.season not in names]
    # 2. one period per cell, per component
    for key in ("energy", "demand_tou"):
        parts = getattr(program, key)
        if not parts:
            continue
        pn = Counter(p.period for p in parts)
        out += [Finding("duplicate_name", f"/{key}/{n}") for n, k in pn.items() if k > 1]
        ex = expand(program, [p.period for p in parts])
        cell_codes: tuple[tuple[V1Code, list[Cell]], ...] = (("cell_uncovered", ex.uncovered),
                                                             ("cell_overlap", ex.overlap))
        for code, cells in cell_codes:
            if cells:
                d, m, h = cells[0]
                out.append(Finding(code, f"{key}@{d}/m{m + 1}/h{h}", len(cells)))
    flat_seen: Counter[str] = Counter()
    for p, part in enumerate(program.demand_flat):
        for s in part.seasons:
            if s not in names:
                out.append(Finding("unknown_season", f"/demand_flat/{p}/seasons"))
            flat_seen[s] += 1
    out += [Finding("flat_season_overlap", f"/demand_flat@{s}") for s, k in flat_seen.items() if k > 1]
    # 3. tiers monotone; 5b. one unit per summed number
    for key in ("energy", "demand_tou", "demand_flat"):
        for p, part in enumerate(getattr(program, key)):
            out += _tiers(f"/{key}/{p}", part.tiers)
            for t, tier in enumerate(part.tiers):
                out += _mixed(f"/{key}/{p}/tiers/{t}/prices", tier.prices)
    out += _mixed("/fixed_charges", program.fixed_charges) + _mixed("/minimum_charges", program.minimum_charges)
    # 4. non-negative; 5. units fit their field
    for path, kind, c in constants(program):
        if c.value < 0 and c.charge_class == "base":
            out.append(Finding("negative_value", path))
        if c.unit not in FIELD_UNITS[kind]:
            out.append(Finding("invalid_unit", path))
    return out


def codes(findings: list[Finding]) -> dict[str, int]:
    return dict(sorted(Counter[str](f.code for f in findings).items()))
