"""Reason codes for a wrong output, assigned by code from the scoring contract's own comparison.

The codes are the scoring contract's list: ``wrong_period``, ``wrong_season``, ``wrong_tier``, ``wrong_value``,
``wrong_unit``, ``convention_mismatch``, ``unsupported_feature_used``, ``missing_component``, ``compile_failed``.
No model reads anything here. Two inputs decide a code:

1. **Which checks of the contract failed** (``failing_families``): the panel monthly bills (``panel``) and the
   differential probes by family (``hour``, ``tier``, ``demand``), each judged with the contract's own probes,
   tolerances and sizing (GT-sized, as a GT comparison is). A wrong output fails at least one.
2. **How the two canonical programs differ** (``program_codes``), per component, in canonical (scored) space:

   * ``missing_component``: GT has the component (a nonzero price, or a fixed or minimum charge of at least the
     $0.50 materiality threshold) and the candidate has none.
   * ``wrong_tier``: the tier breakpoints of a component differ.
   * per month of a schedule (48 cells: two daytypes x 24 hours; flat demand: one cell per month), with prices equal
     when within the contract's 4% materiality: ``wrong_season`` if the candidate gives that month the prices of
     another GT month; ``wrong_period`` if the month's cells are grouped differently (prices on the wrong hours or
     daytypes); ``wrong_value`` if the grouping is the same and prices differ (``wrong_unit`` instead when every
     differing price is a unit factor away: x100, x0.01, x365/12, x12, and their products and inverses); a month
     whose grouping and prices both differ gets ``wrong_period`` and ``wrong_value``.
   * fixed and minimum charges that differ by $0.50 or more: ``wrong_value`` or ``wrong_unit`` as above; a charge
     the candidate adds that GT lacks: ``wrong_value``.
   * ``convention_mismatch`` (needs the document's pages): the existing rule, ``spike.score.convention_mismatch``:
     every differing price is higher than GT's by one printed number or the sum of two. It replaces ``wrong_value``
     and ``wrong_unit``, whose difference it explains.

   A program code is kept only if a contract check that can see it failed: ``wrong_tier`` needs a ``tier`` or
   ``panel`` failure; ``wrong_period`` and ``wrong_season`` an ``hour``, ``demand`` or ``panel`` failure; the others
   any failure. If no program code is kept, the failing families map to codes directly (``FAMILY_CODES``) and the
   basis says so.

A reply with no runnable program is ``compile_failed``, except a canonicalization refusal as ``lossy`` (the
candidate used a feature the scored subset cannot hold), which is ``unsupported_feature_used``.
``PRIMARY_ORDER`` picks one code per output for cross-tabulation, most specific first; every code is kept too.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from tariff_compiler.engine.canon import INF
from tariff_compiler.engine.contract import (
    EPS_D_ABS,
    EPS_D_REL,
    EPS_PANEL_ABS,
    EPS_PANEL_REL,
    MATERIAL_FIXED_USD,
    MATERIAL_REL,
    ProbeContext,
    build_probes,
)
from tariff_compiler.engine.engine import BillEngine, Job

CODES = ("wrong_period", "wrong_season", "wrong_tier", "wrong_value", "wrong_unit", "convention_mismatch",
         "unsupported_feature_used", "missing_component", "compile_failed")
PRIMARY_ORDER = ("compile_failed", "unsupported_feature_used", "missing_component", "convention_mismatch", "wrong_unit",
                 "wrong_season", "wrong_period", "wrong_tier", "wrong_value")
FAMILIES = ("panel", "hour", "tier", "demand")
FAMILY_CODES = {"hour": "wrong_period", "demand": "wrong_period", "tier": "wrong_tier", "panel": "wrong_value"}
NEEDS = {"wrong_tier": {"tier", "panel"}, "wrong_period": {"hour", "demand", "panel"},
         "wrong_season": {"hour", "demand", "panel"}}
_BASE_UNIT_FACTORS = (100.0, 365 / 12, 12.0, 100 * 365 / 12, 1200.0)
UNIT_FACTORS = tuple(sorted({f for b in _BASE_UNIT_FACTORS for f in (b, 1 / b)}))
UNIT_TOL = 0.01  # a ratio within 1% of a unit factor
SCHEDULES = ("energy", "demand_tou")
COMPONENTS = ("energy", "demand_tou", "demand_flat", "fixed_monthly", "min_monthly")
DAYTYPES = ("weekday", "weekend")

Basis = Literal["refusal", "program", "probe_family"]


@dataclass(frozen=True)
class Assignment:
    """The codes of one wrong output, its primary code, and what they rest on."""

    codes: tuple[str, ...]  # in ``CODES`` order
    primary: str
    basis: Basis
    families: tuple[str, ...]  # contract checks that failed (empty when not runnable)

    def to_json(self) -> dict[str, Any]:
        return {"codes": list(self.codes), "primary": self.primary, "basis": self.basis, "families": list(self.families)}


# --- which contract checks failed ---------------------------------------------------------------------------------------

def failing_families(engine: BillEngine, gt: dict[str, Any], cand: dict[str, Any], ctx: ProbeContext) -> tuple[str, ...]:
    """The contract checks that fail between ``gt`` and ``cand``: ``panel`` (a monthly panel bill outside eps) and
    each probe family (``hour``, ``tier``, ``demand``) with a differential outside eps_d. Same probes, sizing (from
    GT alone) and tolerances as ``contract.compare``; it differs only in reporting every failing family."""
    probes, _ = build_probes(ctx, [gt, cand], [gt])
    panel = [Job(p.path, (s,) * 12) for p, s in zip(ctx.panel, ctx.scale, strict=True)]
    jobs = panel + [j for p in probes for j in (p.plus, p.minus)]
    bg, bc = engine.bills(gt, jobs), engine.bills(cand, jobs)
    n = len(panel)
    pg, pc = bg[:n], bc[:n]
    eps = np.maximum(EPS_PANEL_REL * np.maximum(np.abs(pg), np.abs(pc)), EPS_PANEL_ABS)
    out = {"panel"} if float((np.abs(pg - pc) / eps).max()) > 1.0 else set()
    for i, p in enumerate(probes):
        dg = bg[n + 2 * i] - bg[n + 2 * i + 1]
        dc = bc[n + 2 * i] - bc[n + 2 * i + 1]
        eps_d = np.maximum(EPS_D_REL * np.maximum(np.abs(dg), np.abs(dc)), EPS_D_ABS)
        if float((np.abs(dg - dc) / eps_d).max()) > 1.0:
            out.add(p.id.split(":")[0])
    return tuple(f for f in FAMILIES if f in out)


# --- how the programs differ ----------------------------------------------------------------------------------------------

def _same(a: float, b: float) -> bool:
    return abs(a - b) <= MATERIAL_REL * max(abs(a), abs(b)) or abs(a - b) < 1e-12


def _unit_apart(a: float, b: float) -> bool:
    return a > 0 and b > 0 and any(abs(b / a - f) <= UNIT_TOL * f for f in UNIT_FACTORS)


def _present(part: dict[str, Any] | None) -> bool:
    return bool(part) and any(r for t in part["tiers"] for _, r in t)


def _breakpoints(part: dict[str, Any]) -> set[float]:
    return {round(mx, 6) for t in part["tiers"] for mx, _ in t if mx < INF / 10}


def _month_cells(part: dict[str, Any], comp: str, m: int, rates_of: Any) -> list[tuple[float, ...]]:
    if comp == "demand_flat":
        return [rates_of(part["tiers"][part["months"][m]])]
    return [rates_of(part["tiers"][part[d][m][h]]) for d in DAYTYPES for h in range(24)]


def _cells_same(a: Sequence[tuple[float, ...]], b: Sequence[tuple[float, ...]]) -> bool:
    return all(len(x) == len(y) and all(_same(u, v) for u, v in zip(x, y, strict=True)) for x, y in zip(a, b, strict=True))


def _grouping(cells: Sequence[tuple[float, ...]]) -> list[int]:
    """Which cells share a price: each cell's index of the first cell with the same price (exact)."""
    first: dict[tuple[float, ...], int] = {}
    return [first.setdefault(c, i) for i, c in enumerate(cells)]


def _schedule_codes(g: dict[str, Any], c: dict[str, Any], comp: str) -> tuple[set[str], list[tuple[float, float]]]:
    """Codes for one component both programs have, and the (GT, candidate) price pairs that differ where the
    grouping is the same (for the unit test)."""
    codes: set[str] = set()
    same_bps = _breakpoints(g) == _breakpoints(c)
    if not same_bps:
        codes.add("wrong_tier")

    def rates_of(tiers: list[tuple[float, float]]) -> tuple[float, ...]:  # with different breakpoints: the first tier
        return tuple(r for _, r in tiers) if same_bps else (tiers[0][1],)

    G = [_month_cells(g, comp, m, rates_of) for m in range(12)]
    C = [_month_cells(c, comp, m, rates_of) for m in range(12)]
    pairs: list[tuple[float, float]] = []
    for m in range(12):
        if _cells_same(C[m], G[m]):
            continue
        if any(_cells_same(C[m], G[k]) for k in range(12) if k != m):
            codes.add("wrong_season")
            continue
        if _grouping(C[m]) == _grouping(G[m]):
            pairs += [(u, v) for x, y in zip(G[m], C[m], strict=True) for u, v in zip(x, y, strict=False)
                      if not _same(u, v)]
            continue
        codes.add("wrong_period")
        g_prices = {p for cell in G[m] for p in cell}
        c_prices = {p for cell in C[m] for p in cell}
        if not (all(any(_same(p, q) for q in g_prices) for p in c_prices)
                and all(any(_same(p, q) for q in c_prices) for p in g_prices)):
            codes.add("wrong_value")
    return codes, pairs


def _component_diffs(gt: dict[str, Any], cand: dict[str, Any]) -> dict[str, tuple[set[str], list[tuple[float, float]]]]:
    """Each component that differs, in ``COMPONENTS`` order: its own codes and its differing (GT, candidate) price
    pairs (pooled over components, the pairs decide ``wrong_value`` or ``wrong_unit``)."""
    out: dict[str, tuple[set[str], list[tuple[float, float]]]] = {}
    for comp in (*SCHEDULES, "demand_flat"):
        g, c = gt.get(comp), cand.get(comp)
        if _present(g) and not _present(c):
            out[comp] = ({"missing_component"}, [])
        elif _present(c) and not _present(g):
            out[comp] = ({"wrong_value"}, [])
        elif _present(g) and _present(c):
            codes, pairs = _schedule_codes(g, c, comp)
            if codes or pairs:
                out[comp] = (codes, pairs)
    for comp in ("fixed_monthly", "min_monthly"):
        a, b = float(gt.get(comp) or 0.0), float(cand.get(comp) or 0.0)
        if abs(a - b) < MATERIAL_FIXED_USD:
            continue
        if a >= MATERIAL_FIXED_USD and b == 0.0:
            out[comp] = ({"missing_component"}, [])
        else:
            out[comp] = (set(), [(a, b)])
    return out


def program_codes(gt: dict[str, Any], cand: dict[str, Any]) -> set[str]:
    """Codes from the difference between two canonical programs (no bills; see the module docstring)."""
    diffs = _component_diffs(gt, cand)
    codes: set[str] = set().union(*(c for c, _ in diffs.values()))
    pairs = [p for _, ps in diffs.values() for p in ps]
    if pairs:
        codes.add("wrong_unit" if all(_unit_apart(a, b) for a, b in pairs) else "wrong_value")
    return codes


def differing_components(gt: dict[str, Any], cand: dict[str, Any]) -> tuple[str, ...]:
    """The program components (``COMPONENTS``) that differ between two canonical programs, by the same rules and
    materiality as ``program_codes``: empty exactly when ``program_codes`` is."""
    return tuple(_component_diffs(gt, cand))


def sibling_match(gt: dict[str, Any], siblings: Sequence[dict[str, Any]], cand: dict[str, Any]) -> bool | None:
    """Whether a wrong output matches another instance's program from the same document (``siblings``: their GT
    programs) within the diff's materiality (4% on prices, $0.50 on fixed and minimum charges); no bill is run.
    A lower bound: only bench instances are siblings. None when there is no sibling; False when the output does not
    differ from its own GT."""
    if not siblings:
        return None
    return bool(program_codes(gt, cand)) and any(not program_codes(s, cand) for s in siblings)


# --- the assignment -------------------------------------------------------------------------------------------------------

def _ordered(codes: set[str]) -> tuple[str, ...]:
    return tuple(c for c in CODES if c in codes)


def _primary(codes: set[str]) -> str:
    return next(c for c in PRIMARY_ORDER if c in codes)


def for_unrunnable(reason: str) -> Assignment:
    """A reply with no runnable program (``score.Score.reason``)."""
    code = "unsupported_feature_used" if reason.startswith("unscorable:lossy") else "compile_failed"
    return Assignment((code,), code, "refusal", ())


def assign(gt: dict[str, Any], cand: dict[str, Any], families: Sequence[str], *,
           convention_explained: bool = False) -> Assignment:
    """The codes of a runnable wrong output. ``families``: the contract checks that failed (``failing_families``);
    ``convention_explained``: the convention rule holds (``spike.score.convention_mismatch`` on the document)."""
    failed = set(families)
    if not failed:
        raise ValueError("a wrong output fails at least one contract check")
    codes = program_codes(gt, cand)
    if convention_explained:
        codes = (codes - {"wrong_value", "wrong_unit"}) | {"convention_mismatch"}
    codes = {c for c in codes if failed & NEEDS.get(c, failed)}
    if codes:
        return Assignment(_ordered(codes), _primary(codes), "program", _ordered_families(failed))
    by_family = {FAMILY_CODES[f] for f in failed}
    return Assignment(_ordered(by_family), _primary(by_family), "probe_family", _ordered_families(failed))


def _ordered_families(failed: set[str]) -> tuple[str, ...]:
    return tuple(f for f in FAMILIES if f in failed)


def pairwise_codes(assignments: Sequence[Assignment]) -> dict[str, int]:
    """Counts of co-occurring code pairs (``a+b``), for the cross-tab of multi-code outputs."""
    out: dict[str, int] = {}
    for a in assignments:
        for x, y in itertools.combinations(a.codes, 2):
            out[f"{x}+{y}"] = out.get(f"{x}+{y}", 0) + 1
    return dict(sorted(out.items()))
