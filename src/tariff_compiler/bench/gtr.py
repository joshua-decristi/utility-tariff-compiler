"""GT-R filter (spec §12, §12.1): role-based matching of a URDB record against its cited document,
presence check, strict-rule sensitivity flag and the cheap GT-R+ upper-bound flag.

Interpretation notes (recorded in progress.md):
* URDB stores *cumulative* tier maxima; documents usually print block sizes ("Next 450 kWh").
  A tier maximum matches if either its cumulative value or its block size appears with the
  small-quantity lexicon.
* Zero-valued prices are not matched (a $0 rate is rarely printed and is not distinctive).
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from tariff_compiler.bench import lexicon as lx
from tariff_compiler.engine.canon import INF


@dataclass
class Match:
    ok: bool
    failures: list[str] = field(default_factory=list)
    region: list[int] = field(default_factory=list)
    region_ambiguous: bool = False
    strict_ok: bool = False
    missing_values: list[Decimal] = field(default_factory=list)
    gtr_plus: bool = False


def distinctive_values(r: dict[str, Any]) -> dict[Decimal, set[str]]:
    """Price/charge fields -> the role classes of the fields carrying each value."""
    out: dict[Decimal, set[str]] = defaultdict(set)
    if r.get("fixedchargefirstmeter"):
        out[lx.to_decimal(r["fixedchargefirstmeter"])].add("customer")
    if r.get("mincharge"):
        out[lx.to_decimal(r["mincharge"])].add("minimum")
    for p in r.get("energyratestructure") or []:
        for t in p:
            if t.get("rate"):
                out[lx.to_decimal(t["rate"])].add("energy")
    for key in ("demandratestructure", "flatdemandstructure"):
        for p in r.get(key) or []:
            for t in p:
                if t.get("rate"):
                    out[lx.to_decimal(t["rate"])].add("demand")
    return dict(out)


def small_quantities(r: dict[str, Any]) -> list[tuple[str, set[Decimal]]]:
    """(field, acceptable printed values). Tier maxima accept cumulative value or block size."""
    out: list[tuple[str, set[Decimal]]] = []
    for key in ("energyratestructure", "demandratestructure", "flatdemandstructure"):
        seen: set[tuple[Decimal, Decimal]] = set()
        for p in r.get(key) or []:
            prev = Decimal(0)
            for t in p:
                mx = t.get("max")
                if mx is None or mx >= INF / 10:
                    continue
                cum = lx.to_decimal(mx)
                block = (cum - prev).normalize()
                prev = cum
                if (cum, block) not in seen:
                    seen.add((cum, block))
                    out.append((f"{key}.max", {cum, block}))
    for key in ("peakkwcapacitymin", "peakkwcapacitymax", "peakkwhusagemin", "peakkwhusagemax"):
        if r.get(key):
            out.append((key, {lx.to_decimal(r[key])}))
    return out


def _eq(o: lx.Occurrence, v: Decimal) -> bool:
    return o.value == v or (o.cents and o.dollars() == v)


def match(r: dict[str, Any], pages: list[str], occ: list[lx.Occurrence] | None = None) -> Match:
    occ = occ if occ is not None else lx.occurrences(pages)
    dv = distinctive_values(r)
    by_value: dict[Decimal, list[lx.Occurrence]] = {v: [o for o in occ if _eq(o, v)] for v in dv}
    res = Match(ok=False)

    seeds = {os[0].page for v, os in by_value.items() if len(os) == 1}
    if seeds:
        region = {p + d for p in seeds for d in (-1, 0, 1)}
    else:
        res.region_ambiguous = True
        region = {o.page + d for os in by_value.values() for o in os for d in (-1, 0, 1)}
    res.region = sorted(p for p in region if 0 <= p < len(pages))
    rs = set(res.region)

    for v, classes in sorted(dv.items()):
        os = by_value[v]
        if not os:
            res.failures.append(f"missing:{'/'.join(sorted(classes))}={v}")
            res.missing_values.append(v)
            continue
        for o in os:
            if o.page in rs and o.classes and not (o.classes & classes):
                res.failures.append(f"role_conflict:{v}@p{o.page}:{'/'.join(sorted(o.classes))}")
                break

    small_ok = True
    for fld, accept in small_quantities(r):
        hit = any(o.page in rs and o.value in accept and lx.small_adjacent(pages[o.page], o.start, o.end) for o in occ)
        if not hit:
            small_ok = False
            res.failures.append(f"small_missing:{fld}={'|'.join(str(a) for a in sorted(accept))}")

    res.ok = not res.failures
    counts = [len(by_value[v]) for v in dv] + [
        sum(1 for o in occ if o.value in accept) for _, accept in small_quantities(r)
    ]
    res.strict_ok = res.ok and all(c == 1 for c in counts)
    only_missing = res.missing_values and all(f.startswith("missing:") for f in res.failures) and small_ok
    if only_missing:
        res.gtr_plus = all(_sum_reproducible(v, occ) for v in res.missing_values)
    return res


def _places(d: Decimal) -> int:
    return max(0, -d.as_tuple().exponent)  # type: ignore[operator]


def _sum_reproducible(target: Decimal, occ: list[lx.Occurrence]) -> bool:
    """Upper-bound GT-R+ test: target = sum of 2-3 same-page numbers at <= its decimal precision."""
    tp = _places(target)
    by_page: dict[int, list[Decimal]] = defaultdict(list)
    for o in occ:
        d = o.dollars()
        if 0 < d < target and _places(d) <= tp:
            by_page[o.page].append(d)
    for vals in by_page.values():
        uniq = sorted(set(vals))
        s = set(uniq)
        for a, b in itertools.combinations_with_replacement(uniq, 2):
            if a + b == target:
                return True
            if (target - a - b) in s and target - a - b >= b:
                return True
    return False


# --- presence check -----------------------------------------------------------------------

def _season_boundaries(r: dict[str, Any]) -> list[int]:
    mats = [r.get(k) for k in ("energyweekdayschedule", "energyweekendschedule", "demandweekdayschedule", "demandweekendschedule")]
    mats = [m for m in mats if m]
    if not mats:
        return []
    sig = [tuple(tuple(m[i]) for m in mats) for i in range(12)]
    return [i for i in range(12) if sig[i] != sig[i - 1]]


def _hour_boundaries(r: dict[str, Any]) -> set[int]:
    out: set[int] = set()
    for k in ("energyweekdayschedule", "energyweekendschedule", "demandweekdayschedule", "demandweekendschedule"):
        for row in r.get(k) or []:
            out |= {h for h in range(24) if row[h] != row[h - 1]}
    return out


def presence(r: dict[str, Any], pages: list[str], region: list[int]) -> tuple[str, list[str]]:
    """'present' | 'unknown' | 'absent' (+ details). Nothing to check counts as present."""
    text = "\n".join(pages[p] for p in region)
    notes: list[str] = []
    status = []
    bounds = _season_boundaries(r)
    if bounds:
        if not lx.any_month(text):
            status.append("unknown")
            notes.append("no_month_names")
        else:
            missing = [m for m in bounds if not (lx.month_present(text, m) or lx.month_present(text, m - 1))]
            status.append("absent" if missing else "present")
            notes += [f"season_boundary_missing:{lx.MONTHS[m][:3]}" for m in missing]
    hours = _hour_boundaries(r)
    if hours:
        if not lx.any_time(text):
            status.append("unknown")
            notes.append("no_clock_times")
        else:
            missing_h = [h for h in sorted(hours) if not any(p.search(text) for p in lx.hour_patterns(h))]
            status.append("absent" if missing_h else "present")
            notes += [f"hour_missing:{h}" for h in missing_h]
    if "absent" in status:
        return "absent", notes
    if "unknown" in status:
        return "unknown", notes
    return "present", notes if (bounds or hours) else ["nothing_to_check"]
