"""The mutation library on the IR (the mutation corpus the verifiers are measured on), applied to importer GT programs.

Every operator is deterministic, takes a ``RateProgram`` and returns ``Mutant``s. It edits the program as a JSON tree
(``model_dump``) and re-validates it (V0), so a mutant is always a V0-valid program; an edit V0 refuses yields no
mutant. No operator ever builds a ``Provenance``: preserving operators keep the importer's provenance exactly, moving
it with the value it belongs to; breaking operators leave it where it was, now stale (mutants carry the
importer's exact provenance, so a provenance check sees only what the edit did).

Provenance-preserving (the headline mutation result):
- ``tou_shift``: a TOU window edge moves +-1..3 h (every rule of the component's periods in that season that starts
  or ends at the boundary hour), so the partition stays exact;
- ``season_swap``: the first two seasons exchange their months;
- ``constant_swap``: two on-page base constants of one field kind exchange places (value, unit and provenance move
  together); fixed <-> minimum when no price pair differs;
- ``breakpoint_move``: one energy tier maximum (in every period that uses it) moves to another on-page number that
  keeps the tiers increasing;
- ``sibling_variant``: the base constants of a sibling variant (same document and schedule, another variant) take
  the place of this program's constants at the same JSON pointers, with the sibling importer's provenance.

Provenance-breaking (reported separately):
- ``scale``: the base constants of one field kind x100 or x0.01 (unit unchanged);
- ``cents_dollars``: the unit's currency flips (``$`` <-> ``¢``), the value stays (a ¢<->$ value error);
- ``per_day_month``: a fixed or minimum charge's period flips (``/day`` <-> ``/month``), the value stays;
- ``drop_component``: one component is removed (energy or TOU demand with the rules only it used).

``classify`` scores materiality against the original with the pinned contract (material means: largest relative price
change >= 4%, or a fixed/minimum change >= $0.50/month): immaterial mutants are excluded from the denominator and
counted, as are mutants P or canonicalization cannot run (``unscorable:<reason>``).

The URDB-JSON operators of the label sensitivity test (``engine/mutate.py``) stay as they are: they are pinned with the label sensitivity
test (prereg/hashes.json) and run in URDB-JSON space; this library is the IR-space one the
compiler's verifiers are measured with.
"""

from __future__ import annotations

import copy
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Final, Literal, NotRequired, TypedDict, get_args

from pydantic import ValidationError

from tariff_compiler.engine.canon import NotScorable
from tariff_compiler.engine.contract import is_material
from tariff_compiler.ir.expand import expand
from tariff_compiler.ir.model import PRICE_KINDS, Constant, FieldKind, RateProgram, constants
from tariff_compiler.ir.project import ProjectionError, canonical

Klass = Literal["provenance_preserving", "provenance_breaking"]
PRESERVING: Final = "provenance_preserving"
BREAKING: Final = "provenance_breaking"
PreservingOp = Literal["tou_shift", "season_swap", "constant_swap", "breakpoint_move", "sibling_variant"]
BreakingOp = Literal["scale", "cents_dollars", "per_day_month", "drop_component"]
MutationOp = PreservingOp | BreakingOp
PRESERVING_OPS: tuple[PreservingOp, ...] = get_args(PreservingOp)
BREAKING_OPS: tuple[BreakingOp, ...] = get_args(BreakingOp)
TOU_DELTAS = (1, 2, 3)  # a TOU window edge moves by 1 to 3 hours
MAX_BOUNDARIES = 2  # boundaries per TOU component (first in season order, then hour)

Tree = dict[str, Any]


@dataclass(frozen=True)
class Mutant:
    op: MutationOp
    name: str  # operator with its parameters
    klass: Klass
    program: RateProgram


class MutantRow(TypedDict):
    """One ``classify`` row."""

    op: MutationOp
    name: str
    klass: Klass
    status: str  # material | immaterial | unscorable:<reason>
    max_rel_change: NotRequired[float]  # absent when unscorable


# --- JSON-tree helpers --------------------------------------------------------------------------------------------

def _tree(p: RateProgram) -> Tree:
    return p.model_dump(mode="json")


def _get(tree: Any, pointer: str) -> Any:
    for part in pointer.strip("/").split("/"):
        tree = tree[int(part)] if isinstance(tree, list) else tree[part]
    return tree


def _set(tree: Any, pointer: str, value: Any) -> None:
    parts = pointer.strip("/").split("/")
    parent = _get(tree, "/".join(parts[:-1])) if len(parts) > 1 else tree
    last = parts[-1]
    if isinstance(parent, list):
        parent[int(last)] = value
    else:
        parent[last] = value


def _program(tree: Tree) -> RateProgram | None:
    try:
        return RateProgram.model_validate(tree)
    except ValidationError:
        return None


def _out(op: MutationOp, name: str, tree: Tree) -> list[Mutant]:
    p = _program(tree)
    return [] if p is None else [Mutant(op, name, PRESERVING if op in PRESERVING_OPS else BREAKING, p)]


def _by_kind(p: RateProgram, kinds: Iterable[FieldKind]) -> dict[FieldKind, list[tuple[str, Constant]]]:
    """kind -> [(pointer, constant)] for base constants, document order."""
    want = set(kinds)
    out: dict[FieldKind, list[tuple[str, Constant]]] = defaultdict(list)
    for ptr, kind, c in constants(p):
        if kind in want and c.charge_class == "base":
            out[kind].append((ptr, c))
    return out


# --- provenance-preserving ----------------------------------------------------------------------------------------

def _components(p: RateProgram) -> list[tuple[str, list[str]]]:
    return [(key, [x.period for x in getattr(p, key)]) for key in ("energy", "demand_tou") if len(getattr(p, key)) >= 2]


def boundaries(p: RateProgram, names: Sequence[str]) -> list[tuple[str, int]]:
    """(season, hour) where, in that season, one of the component's rules ends and a rule of another period starts."""
    season_order = {s.name: i for i, s in enumerate(p.seasons)}
    rules = [r for r in p.periods if r.period in names]
    out = set()
    for r in rules:
        h = r.hours[0]
        if h and any(o.season == r.season and o.hours[1] == h and o.period != r.period for o in rules):
            out.add((r.season, h))
    return sorted(out, key=lambda x: (season_order.get(x[0], len(season_order)), x[1]))


def _length(start: int, end: int) -> int:
    return (end - start) % 24 or 24


def tou_shift(p: RateProgram, deltas: Sequence[int] = TOU_DELTAS, max_boundaries: int = MAX_BOUNDARIES) -> list[Mutant]:
    out: list[Mutant] = []
    for key, names in _components(p):
        other = {x.period for k in ("energy", "demand_tou") if k != key for x in getattr(p, k)}
        for season, h in boundaries(p, names)[:max_boundaries]:
            for d in deltas:
                for delta in (d, -d):
                    tree = _tree(p)
                    moved, inverted = set(), False
                    for r in tree["periods"]:
                        if r["period"] not in names or r["season"] != season:
                            continue
                        start, end = r["hours"]
                        new = [(h + delta) % 24 if start == h else start, ((h + delta) % 24 or 24) if end == h else end]
                        if new != [start, end]:
                            moved.add(r["period"])
                            want = _length(start, end) - delta * (start == h) + delta * (end == h)
                            inverted |= not 1 <= want <= 24 or _length(*new) != want  # an edge moved past the other
                            r["hours"] = new
                    if inverted or moved & other:  # or a period the other component also uses
                        continue
                    m = _program(tree)
                    if m is not None and expand(m, names).ok:
                        out.append(Mutant("tou_shift", f"tou_shift:{key}:{season}:{h}:{delta:+d}", PRESERVING, m))
    return out


def season_swap(p: RateProgram) -> list[Mutant]:
    if len(p.seasons) < 2:
        return []
    tree = _tree(p)
    a, b = tree["seasons"][0], tree["seasons"][1]
    a["months"], b["months"] = b["months"], a["months"]
    return _out("season_swap", f"season_swap:{a['name']}<->{b['name']}", tree)


def constant_swap(p: RateProgram, max_mutants: int = 3) -> list[Mutant]:
    out: list[Mutant] = []
    seen: set[frozenset[float]] = set()
    for kind, slots in _by_kind(p, ("energy_price", "demand_price", "flat_price")).items():
        for i, (pa, ca) in enumerate(slots):
            for pb, cb in slots[i + 1:]:
                if ca.value == cb.value or frozenset((ca.value, cb.value)) in seen:
                    continue
                seen.add(frozenset((ca.value, cb.value)))
                tree = _tree(p)
                va, vb = _get(tree, pa), _get(tree, pb)
                _set(tree, pa, vb)
                _set(tree, pb, va)
                out += _out("constant_swap", f"constant_swap:{kind}:{pa}<->{pb}", tree)
                if len(out) >= max_mutants:
                    return out
    fm = _by_kind(p, ("fixed", "minimum"))
    if not out and fm.get("fixed") and fm.get("minimum") and fm["fixed"][0][1].value != fm["minimum"][0][1].value:
        (pa, _), (pb, _) = fm["fixed"][0], fm["minimum"][0]
        tree = _tree(p)
        va, vb = _get(tree, pa), _get(tree, pb)
        _set(tree, pa, vb)
        _set(tree, pb, va)
        out += _out("constant_swap", "constant_swap:fixed<->minimum", tree)
    return out


def breakpoint_move(p: RateProgram, on_page: Iterable[Decimal], max_mutants: int = 2) -> list[Mutant]:
    numbers = sorted({float(d) for d in on_page if d > 0})
    maxima = sorted({t.max.value for part in p.energy for t in part.tiers if t.max is not None})
    out: list[Mutant] = []
    for old in maxima:
        lo = max([m for m in maxima if m < old], default=0.0)
        hi = min([m for m in maxima if m > old], default=float("inf"))
        choices = [n for n in numbers if lo < n < hi and n != old]
        if not choices:
            continue
        new = min(choices, key=lambda n: (abs(n - old), n))
        tree = _tree(p)
        for part in tree["energy"]:
            for t in part["tiers"]:
                if t["max"] is not None and t["max"]["value"] == old:
                    t["max"]["value"] = new
        out += _out("breakpoint_move", f"breakpoint_move:{old:g}->{new:g}", tree)
        if len(out) >= max_mutants:
            break
    return out


def sibling_variant(p: RateProgram, siblings: Sequence[RateProgram]) -> list[Mutant]:
    own = {ptr: c for ptr, kind, c in constants(p) if kind in PRICE_KINDS and c.charge_class == "base"}
    out: list[Mutant] = []
    for k, s in enumerate(siblings):
        theirs = {ptr: c for ptr, kind, c in constants(s) if kind in PRICE_KINDS and c.charge_class == "base"}
        differ = [ptr for ptr in own if ptr in theirs and theirs[ptr].value != own[ptr].value]
        if not differ:
            continue
        tree, stree = _tree(p), _tree(s)
        for ptr in differ:
            _set(tree, ptr, copy.deepcopy(_get(stree, ptr)))
        out += _out("sibling_variant", f"sibling_variant:{k}:{len(differ)}", tree)
    return out


# --- provenance-breaking ------------------------------------------------------------------------------------------

def scale(p: RateProgram) -> list[Mutant]:
    out: list[Mutant] = []
    for kind, slots in _by_kind(p, PRICE_KINDS).items():
        slots = [(ptr, c) for ptr, c in slots if c.value != 0]
        for factor, tag in ((100.0, "x100"), (0.01, "x0.01")):
            if not slots:
                continue
            tree = _tree(p)
            for ptr, c in slots:
                _get(tree, ptr)["value"] = c.value * factor
            out += _out("scale", f"scale:{kind}:{tag}", tree)
    return out


def _flip_currency(unit: str) -> str:
    return "¢" + unit[1:] if unit.startswith("$") else "$" + unit[1:]


def cents_dollars(p: RateProgram) -> list[Mutant]:
    out: list[Mutant] = []
    for kind, slots in _by_kind(p, PRICE_KINDS).items():
        tree = _tree(p)
        for ptr, c in slots:
            _get(tree, ptr)["unit"] = _flip_currency(c.unit)
        out += _out("cents_dollars", f"cents_dollars:{kind}", tree)
    return out


def per_day_month(p: RateProgram) -> list[Mutant]:
    out: list[Mutant] = []
    for kind, slots in _by_kind(p, ("fixed", "minimum")).items():
        slots = [(ptr, c) for ptr, c in slots if c.unit.endswith(("/day", "/month"))]
        if not slots:
            continue
        tree = _tree(p)
        for ptr, c in slots:
            cur, period = c.unit.split("/")
            _get(tree, ptr)["unit"] = f"{cur}/{'month' if period == 'day' else 'day'}"
        out += _out("per_day_month", f"per_day_month:{kind}", tree)
    return out


def drop_component(p: RateProgram) -> list[Mutant]:
    out: list[Mutant] = []
    for key in ("fixed_charges", "minimum_charges", "demand_flat", "demand_tou", "energy"):
        if not getattr(p, key):
            continue
        tree = _tree(p)
        tree[key] = []
        if key in ("energy", "demand_tou"):
            used = {x["period"] for k in ("energy", "demand_tou") for x in tree[k]}
            tree["periods"] = [r for r in tree["periods"] if r["period"] in used]
        out += _out("drop_component", f"drop_component:{key}", tree)
    return out


# --- the library --------------------------------------------------------------------------------------------------

def preserving(p: RateProgram, on_page: Iterable[Decimal] = (), siblings: Sequence[RateProgram] = ()) -> list[Mutant]:
    return tou_shift(p) + season_swap(p) + constant_swap(p) + breakpoint_move(p, list(on_page)) + sibling_variant(p, siblings)


def breaking(p: RateProgram) -> list[Mutant]:
    return scale(p) + cents_dollars(p) + per_day_month(p) + drop_component(p)


def library(p: RateProgram, on_page: Iterable[Decimal] = (), siblings: Sequence[RateProgram] = ()) -> list[Mutant]:
    return preserving(p, on_page, siblings) + breaking(p)


def classify(gt: RateProgram, mutants: Sequence[Mutant]) -> list[MutantRow]:
    """One row per mutant: ``material`` (counted in the denominator), ``immaterial`` (excluded, counted) or
    ``unscorable:<reason>`` (excluded, counted), with the largest relative price change."""
    base = canonical(gt)
    rows: list[MutantRow] = []
    for m in mutants:
        try:
            cand = canonical(m.program)
        except (ProjectionError, NotScorable) as e:
            rows.append(MutantRow(op=m.op, name=m.name, klass=m.klass, status=f"unscorable:{e.reason}"))
            continue
        material, rel = is_material(base, cand)
        rows.append(MutantRow(op=m.op, name=m.name, klass=m.klass, status="material" if material else "immaterial",
                              max_rel_change=round(rel, 6)))
    return rows


def summarize(rows: Sequence[MutantRow]) -> dict[str, Any]:
    """Counts by class and operator: generated, material (the denominator), immaterial_excluded, unscorable."""
    out: dict[str, Any] = {}
    for klass in (PRESERVING, BREAKING):
        by_op: dict[str, Counter[str]] = defaultdict(Counter)
        for r in rows:
            if r["klass"] != klass:
                continue
            c = by_op[r["op"]]
            c["generated"] += 1
            c["material" if r["status"] == "material" else "immaterial_excluded" if r["status"] == "immaterial"
              else "unscorable"] += 1
        tot: Counter[str] = sum(by_op.values(), Counter())
        out[klass] = {"by_op": {k: dict(v) for k, v in sorted(by_op.items())},
                      **{k: tot[k] for k in ("generated", "material", "immaterial_excluded", "unscorable")}}
    return out
