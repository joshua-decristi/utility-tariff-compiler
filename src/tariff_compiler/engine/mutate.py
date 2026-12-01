"""Minimal mutation operators and identity re-encodings on URDB JSON (P0.4; seeds the MVP
mutation library). Every operator is deterministic and returns (name, mutated_record) pairs.

Provenance-preserving operators (spec §10.3): TOU window +-1 h, season swap, swap two on-page
constants between fields, move a breakpoint to another on-page number.
Identity re-encodings (must always be scored correct): fixed charge per-day, energy prices in
cents, explicit tier padding, period reordering.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from decimal import Decimal
from typing import Any

from tariff_compiler.engine.canon import DAYS_PER_MONTH, INF

Mutant = tuple[str, dict[str, Any]]
_E_SCHED = ("energyweekdayschedule", "energyweekendschedule")
_D_SCHED = ("demandweekdayschedule", "demandweekendschedule")


def _boundaries(r: dict[str, Any], keys: tuple[str, ...]) -> list[int]:
    hs = set()
    for k in keys:
        for row in r.get(k) or []:
            hs |= {h for h in range(24) if row[h] != row[h - 1]}
    return sorted(hs)


def tou_shift(r: dict[str, Any], max_hours: int = 2) -> list[Mutant]:
    out = []
    for keys, tag in ((_E_SCHED, "energy"), (_D_SCHED, "demand")):
        for h in _boundaries(r, keys)[:max_hours]:
            for delta in (+1, -1):
                m = copy.deepcopy(r)
                for k in keys:
                    for row in m.get(k) or []:
                        orig = list(row)
                        if orig[h] != orig[h - 1]:
                            if delta == +1:
                                row[h] = orig[h - 1]  # earlier period runs one hour longer
                            else:
                                row[(h - 1) % 24] = orig[h]  # later period starts one hour earlier
                out.append((f"tou_shift:{tag}:{h}:{delta:+d}", m))
    return out


def season_swap(r: dict[str, Any]) -> list[Mutant]:
    keys = [k for k in (*_E_SCHED, *_D_SCHED) if r.get(k)]
    if not keys:
        return []
    sig = [tuple(tuple(r[k][m]) for k in keys) for m in range(12)]
    distinct = list(dict.fromkeys(sig))
    if len(distinct) < 2:
        return []
    a, b = distinct[0], distinct[1]
    m = copy.deepcopy(r)
    for month in range(12):
        src = b if sig[month] == a else a if sig[month] == b else None
        if src is not None:
            for i, k in enumerate(keys):
                m[k][month] = list(src[i])
    return [("season_swap", m)]


def _price_slots(r: dict[str, Any]) -> list[tuple[str, int, int]]:
    slots = []
    for key in ("energyratestructure", "demandratestructure", "flatdemandstructure"):
        for p, tiers in enumerate(r.get(key) or []):
            for t, tier in enumerate(tiers):
                if tier.get("rate"):
                    slots.append((key, p, t))
    return slots


def constant_swap(r: dict[str, Any], max_mutants: int = 3) -> list[Mutant]:
    out = []
    slots = _price_slots(r)
    seen = set()
    for i, a in enumerate(slots):
        for b in slots[i + 1 :]:
            if a[0] != b[0]:
                continue
            va, vb = r[a[0]][a[1]][a[2]]["rate"], r[b[0]][b[1]][b[2]]["rate"]
            if va == vb or frozenset((va, vb)) in seen:
                continue
            seen.add(frozenset((va, vb)))
            m = copy.deepcopy(r)
            m[a[0]][a[1]][a[2]]["rate"], m[b[0]][b[1]][b[2]]["rate"] = vb, va
            out.append((f"constant_swap:{a[0][:6]}:{a[1]}.{a[2]}<->{b[1]}.{b[2]}", m))
            if len(out) >= max_mutants:
                return out
    if not out and r.get("fixedchargefirstmeter") and r.get("mincharge") and r["mincharge"] != r["fixedchargefirstmeter"]:
        m = copy.deepcopy(r)
        m["fixedchargefirstmeter"], m["mincharge"] = r["mincharge"], r["fixedchargefirstmeter"]
        out.append(("constant_swap:fixed<->min", m))
    return out


def breakpoint_move(r: dict[str, Any], on_page: Iterable[Decimal], max_mutants: int = 2) -> list[Mutant]:
    """Move one cumulative tier maximum (consistently in every period that uses it) to another
    on-page number that keeps the tiers increasing."""
    out = []
    numbers = sorted({float(d) for d in on_page if d > 0})
    tiers0 = (r.get("energyratestructure") or [[]])
    maxima = sorted({t["max"] for p in tiers0 for t in p if t.get("max") is not None and t["max"] < INF / 10})
    for old in maxima:
        lo = max([m for m in maxima if m < old], default=0.0)
        hi = min([m for m in maxima if m > old], default=INF)
        choices = [n for n in numbers if lo < n < hi and n != old]
        if not choices:
            continue
        new = min(choices, key=lambda n: (abs(n - old), n))
        m = copy.deepcopy(r)
        for p in m["energyratestructure"]:
            for t in p:
                if t.get("max") == old:
                    t["max"] = new
        out.append((f"breakpoint_move:{old:g}->{new:g}", m))
        if len(out) >= max_mutants:
            break
    return out


def material_mutants(r: dict[str, Any], on_page: Iterable[Decimal] = ()) -> list[Mutant]:
    return tou_shift(r) + season_swap(r) + constant_swap(r) + breakpoint_move(r, list(on_page))


# --- identity re-encodings ------------------------------------------------------------------

def per_day_fixed(r: dict[str, Any]) -> list[Mutant]:
    if not r.get("fixedchargefirstmeter") or (r.get("fixedchargeunits") or "$/month") != "$/month":
        return []
    m = copy.deepcopy(r)
    m["fixedchargefirstmeter"] = r["fixedchargefirstmeter"] / DAYS_PER_MONTH
    m["fixedchargeunits"] = "$/day"
    return [("identity:fixed_per_day", m)]


def cents_energy(r: dict[str, Any]) -> list[Mutant]:
    if not r.get("energyratestructure"):
        return []
    m = copy.deepcopy(r)
    for p in m["energyratestructure"]:
        for t in p:
            t["rate"] = (t.get("rate") or 0.0) * 100
            t["currency"] = "¢"
    return [("identity:energy_cents", m)]


def explicit_padding(r: dict[str, Any]) -> list[Mutant]:
    if not r.get("energyratestructure"):
        return []
    m = copy.deepcopy(r)
    for p in m["energyratestructure"]:
        p.append(copy.deepcopy(p[-1]))
    return [("identity:tier_padding", m)]


def period_reorder(r: dict[str, Any]) -> list[Mutant]:
    out = []
    for struct, keys in (("energyratestructure", _E_SCHED), ("demandratestructure", _D_SCHED)):
        n = len(r.get(struct) or [])
        if n < 2:
            continue
        m = copy.deepcopy(r)
        m[struct] = list(reversed(m[struct]))
        for k in keys:
            if m.get(k):
                m[k] = [[n - 1 - v for v in row] for row in m[k]]
        out.append((f"identity:reorder:{struct[:6]}", m))
    return out


def identity_encodings(r: dict[str, Any]) -> list[Mutant]:
    return per_day_fixed(r) + cents_energy(r) + explicit_padding(r) + period_reorder(r)
