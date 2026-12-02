"""Deterministic expansion of period RULES to 12x24 weekday/weekend matrices (used by P and by V1).

The model emits rules; this code alone decides which period applies at every (daytype, month, hour) cell. A
component (energy, TOU demand) owns a list of period names; its matrices hold, per cell, the index of the one name
in that list whose rules cover the cell. A cell covered by none of them (``uncovered``) or by more than one
(``overlap``) has no matrix: ``Expansion.ok`` is false and V1 reports it. Rules whose season is not defined are
reported as ``unknown_seasons`` and cover nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from tariff_compiler.ir.model import RateProgram

DAYTYPES = ("weekday", "weekend")
Cell = tuple[str, int, int]  # (daytype, month 0-11, hour 0-23)
Matrix = list[list[int]]  # [month 0-11][hour 0-23] -> index into the component's period names


def rule_hours(start: int, end: int) -> list[int]:
    """Hours of the half-open interval [start, end); start > end wraps past midnight."""
    return list(range(start, end)) if start < end else list(range(start, 24)) + list(range(end))


def season_months(program: RateProgram) -> dict[str, set[int]]:
    """Season name -> 0-based months. A repeated name keeps the union (V1 reports the duplicate)."""
    out: dict[str, set[int]] = {}
    for s in program.seasons:
        out.setdefault(s.name, set()).update(m - 1 for m in s.months)
    return out


class Matrices(NamedTuple):
    weekday: Matrix
    weekend: Matrix


@dataclass
class Expansion:
    names: list[str]
    matrices: Matrices | None = None  # set exactly when ``ok``
    uncovered: list[Cell] = field(default_factory=list)
    overlap: list[Cell] = field(default_factory=list)
    unknown_seasons: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.uncovered and not self.overlap

    @property
    def weekday(self) -> Matrix | None:
        return None if self.matrices is None else self.matrices.weekday

    @property
    def weekend(self) -> Matrix | None:
        return None if self.matrices is None else self.matrices.weekend


def coverage(program: RateProgram, names: Sequence[str]) -> tuple[dict[Cell, list[int]], list[str]]:
    """Cell -> indexes (into ``names``) of every period whose rules cover it, and unknown season names."""
    index = {n: i for i, n in reversed(list(enumerate(names)))}
    months = season_months(program)
    cover: dict[Cell, list[int]] = {(d, m, h): [] for d in DAYTYPES for m in range(12) for h in range(24)}
    unknown: list[str] = []
    for rule in program.periods:
        if rule.period not in index:
            continue
        if rule.season not in months:
            unknown.append(rule.season)
            continue
        i = index[rule.period]
        for d in sorted(set(rule.daytypes)):
            for m in sorted(months[rule.season]):
                for h in rule_hours(*rule.hours):
                    if i not in cover[(d, m, h)]:
                        cover[(d, m, h)].append(i)
    return cover, sorted(set(unknown))


def expand(program: RateProgram, names: Sequence[str]) -> Expansion:
    cover, unknown = coverage(program, names)
    out = Expansion(list(names), unknown_seasons=unknown)
    out.uncovered = [c for c, v in cover.items() if not v]
    out.overlap = [c for c, v in cover.items() if len(v) > 1]
    if out.ok:
        weekday, weekend = ([[cover[(d, m, h)][0] for h in range(24)] for m in range(12)] for d in DAYTYPES)
        out.matrices = Matrices(weekday, weekend)
    return out
