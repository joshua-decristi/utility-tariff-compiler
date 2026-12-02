"""GT-P: perturbed documents with exact labels (spec §12), built on dev documents only.

An item is (instance, op): the document's page texts with one edit applied at **every** occurrence, and the GT
program that goes with them. Every op is deterministic: its random choices come from ``rng_for(label, op)``, seeded
by ``SEED`` (pinned). Each op ends with its validator, which re-reads the perturbed text with the pinned number
recognizer (``bench/lexicon.py``) and, where the spec defines the op by what V2 does, with V2 itself
(``verify/v2.py``); an item that fails is skipped with a reason code and counted, never repaired.

Value ops (the label changes with the text):
- ``value_price``: one distinctive base rate/charge constant (non-integer, so "12 months" cannot be one of its
  occurrences) gets a new value with distinctive digits (x[0.75, 0.90] or x[1.10, 1.30], at the printed precision,
  never printed in the document before), at every printed occurrence (as dollars or as cents) and in every GT
  constant with that value. Validator: old value absent, new value present exactly as often as replaced.
- ``value_time``: one TOU boundary hour moves +-1 h, only where the boundary is printed in a recognized clock form
  (``lexicon.hour_patterns``: "4:00 p.m.", "16:00", or the end form "3:59 p.m."), at every printed occurrence and in
  every GT rule edge at that hour. Validator: no recognized form of the old hour left, the new hour present as often.

Format ops (the value is re-printed, the label is unchanged), only on recognized adjacent patterns; a value with any
occurrence outside its op's pattern is skipped (``occurrence_not_recognized``) because every occurrence must change:
1. ``format_cents_dollars``: an energy price "$0.0912 per kWh" <-> "9.12¢ per kWh";
2. ``format_per_day_month``: a fixed or minimum charge "$12.00 per month" <-> "$0.3945 per day", printed with the
   fewest decimals (at least 4) that convert back to the printed value at its precision (spec: $0.40/day ->
   $12.1667/month);
3. ``format_split``: one printed charge line becomes two same-unit lines that sum to it, labelled with the fixed
   neutral template ``PART_TEMPLATE`` ("<original label> (part 1 of 2)"), which never matches ``RIDER_LEXICON``;
4. ``format_held_out``: the number is split across a line break (spec: "a number split across a line break/table
   cell"), a form the pinned V2 does not recognize; only where every occurrence has a "$" before it or a unit after
   it (``_UNIT_AFTER``), the same adjacency gate as ops 1-3 (amendment 11). The spec's other two examples are recognized by the pinned code
   and so are not held out: the lexicon reads "1,000" as 1000, and V2's ``unit_conversion`` reads "$9.12 per 100 kWh"
   as 9.12 x 0.01 (DECISIONS.md, M5).
Validators: the format-aware value check (op 1: the new printed amount is the value in the other denomination; op 2:
the new amount converts back to the printed one; op 3: the two parts sum exactly to the printed amount; op 4:
removing the inserted line breaks restores the original text), the old form absent, the new form present as often as
replaced, and V2. Ops 1-3 stay inside forms V2 recognizes: a faithful transcription of the new printing (ops 1-2: the
printed amount in its printed unit, ``identity``; op 3: the GT value as the ``sum`` of the two part lines) gets the
same V2 code as the GT constant citing the original printing. Op 4 gets a code other than ``ok`` for the GT value
under both ``identity`` and ``unit_conversion`` (the false-reject stress row).

Item details hold kinds, counts and reason codes only, never document text or values (R1).
"""

from __future__ import annotations

import hashlib
import itertools
import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from tariff_compiler.bench import lexicon as lx
from tariff_compiler.ir.expand import expand
from tariff_compiler.ir.model import (
    MAX_QUOTE,
    Constant,
    FlatDemand,
    PeriodTiers,
    Provenance,
    RateProgram,
    Span,
    Tier,
    constants,
)
from tariff_compiler.ir.mutate import boundaries
from tariff_compiler.verify.v2 import v2

GTP_VERSION = "gtp-v1"
SEED = "gtp-v1"  # pinned: every random choice is rng_for(label, op) under this seed
VALUE_OPS = ("value_price", "value_time")
FORMAT_OPS = ("format_cents_dollars", "format_per_day_month", "format_split", "format_held_out")  # ops 1-4
PRICE_KINDS = ("energy_price", "demand_price", "flat_price", "fixed", "minimum")
MAX_KINDS = ("energy_max", "demand_max", "flat_max")
# The base definition's exclusion list, as the pinned prompt words it (prereg/m3-ir-prompt.md, "What to include").
RIDER_LEXICON = ("rider", "adjustment", "fuel", "purchased power", "supply", "surcharge", "tax", "fee")
RIDER_RE = re.compile(r"\b(" + "|".join(re.escape(t) for t in RIDER_LEXICON) + r")(?:e?s)?\b", re.I)
PART_TEMPLATE = "{label} (part {k} of 2)"
VALUE_DRAWS = 20

_DOLLAR_BEFORE = re.compile(r"\$\s*$")
_PER_KWH = re.compile(r"^\s*(?:/|per)\s*kwh\b", re.I)
_CENTS_PER_KWH = re.compile(r"^(\s*(?:¢|cents?\b))\s*(?:/|per)\s*kwh\b", re.I)
_PER_PERIOD = re.compile(r"^\s*(?:/|per)\s*(day|month|mo)\b", re.I)
_UNIT_AFTER = re.compile(r"^\s*(?:¢|cents?)?\s*(?:/|per|a)\s*(kwh|kw|kva|month|mo\b|bill|day|meter|customer)", re.I)
_LABEL_TRIM = " \t:$-–=.…"
_TIME12 = re.compile(r"^(\d{1,2})(:\d{2})?(\s*)([ap])(\.?\s*m)$", re.I)
_TIME24 = re.compile(r"^(\d{1,2})(:?)(\d{2})$")


@dataclass
class Item:
    op: str
    status: str  # ok | skipped
    reason: str  # "ok", or why the item was skipped
    pages: list[str] | None = None  # the perturbed document (ok items)
    gt: RateProgram | None = None  # the item's GT program (value ops: perturbed; format ops: unchanged)
    detail: dict[str, Any] = field(default_factory=dict)  # kinds, counts, reason codes only
    checks: dict[str, bool] = field(default_factory=dict)  # validator results


def rng_for(label: str, op: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{SEED}:{label}:{op}".encode()).hexdigest(), 16))


# --- text helpers -------------------------------------------------------------------------------------------------

def _decimals(text: str) -> int:
    t = text.replace(",", "")
    return len(t.split(".", 1)[1]) if "." in t else 0


def fmt(value: Decimal, decimals: int, like: str = "") -> str:
    """``value`` at ``decimals`` places, in the style of the printed number ``like`` (thousands separators, a bare
    leading point)."""
    s = format(value.quantize(Decimal(1).scaleb(-decimals)), ",f" if "," in like else "f")
    return s[1:] if like.startswith(".") and s.startswith("0.") else s


def _line(text: str, start: int, end: int) -> tuple[int, int]:
    ls = text.rfind("\n", 0, start) + 1
    le = text.find("\n", end)
    return ls, len(text) if le == -1 else le


def _quote(text: str, start: int, end: int) -> str:
    ls, le = _line(text, start, end)
    return text[ls:le] if le - ls <= 300 else text[max(ls, start - 100): min(le, end + 100)]


def apply_edits(pages: list[str], edits: list[tuple[int, int, int, str]]) -> list[str]:
    """Replace (page, start, end) spans with new text; spans may not overlap."""
    return apply_edits_spans(pages, edits)[0]


def apply_edits_spans(pages: list[str], edits: list[tuple[int, int, int, str]]) -> tuple[list[str], list[tuple[int, int, int]]]:
    """``apply_edits``, plus where each edit's new text sits in the new pages: (page, start, end), in ``edits`` order."""
    out = list(pages)
    spans: list[tuple[int, int, int]] = [(0, 0, 0)] * len(edits)
    by_page: dict[int, list[tuple[int, int, str, int]]] = {}
    for k, (p, s, e, t) in enumerate(edits):
        by_page.setdefault(p, []).append((s, e, t, k))
    for p, es in by_page.items():
        es.sort()
        if any(a[1] > b[0] for a, b in itertools.pairwise(es)):
            raise ValueError("overlapping edits")
        text, parts, pos, shift = out[p], [], 0, 0
        for s, e, t, k in es:
            parts += [text[pos:s], t]
            spans[k] = (p, s + shift, s + shift + len(t))
            shift += len(t) - (e - s)
            pos = e
        out[p] = "".join(parts) + text[pos:]
    return out, spans


def occurrences_of(pages: list[str], dollars: Decimal) -> list[lx.Occurrence]:
    """Printed occurrences of a dollar amount, as dollars or as cents (the lexicon's reading)."""
    return [o for o in lx.occurrences(pages) if o.dollars() == dollars]


def _candidates(gt: RateProgram, kinds: tuple[str, ...], label: str, op: str) -> list[tuple[Decimal, str, str]]:
    """Distinct (value, kind, unit) of nonzero base constants of ``kinds``, in a seeded order."""
    seen: dict[Decimal, tuple[str, str]] = {}
    for _, kind, c in constants(gt):
        if kind in kinds and c.charge_class == "base" and c.value:
            seen.setdefault(lx.to_decimal(c.value), (kind, c.unit))
    out = [(v, k, u) for v, (k, u) in sorted(seen.items())]
    rng_for(label, op + ":order").shuffle(out)
    return out


def _skip(op: str, reasons: Counter, none_reason: str) -> Item:
    if not reasons:
        return Item(op, "skipped", none_reason)
    reason = next(iter(reasons)) if len(reasons) == 1 else "no_applicable_constant"
    return Item(op, "skipped", reason, detail={"candidate_reasons": dict(sorted(reasons.items()))})


def _finish(op: str, pages: list[str], gt: RateProgram, checks: dict[str, bool], detail: dict[str, Any]) -> Item:
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        return Item(op, "skipped", f"validator:{failed[0]}", detail=detail, checks=checks)
    return Item(op, "ok", "ok", pages, gt, detail, checks)


# --- V2 on one constant -------------------------------------------------------------------------------------------

def v2_code(kind: str, value: Decimal, unit: str, page: int, quotes: list[str], op: str, pages: list[str]) -> str:
    """The pinned V2's code for one constant of ``kind`` citing ``quotes`` on ``page`` (0-based) with ``op``."""
    c = Constant(value=float(value), unit=unit,  # type: ignore[arg-type]
                 provenance=Provenance(spans=[Span(page=page + 1, quote=q[:MAX_QUOTE]) for q in quotes], op=op))  # type: ignore[arg-type]
    tier = [Tier(prices=[c])]
    holder = {"energy_price": {"energy": [PeriodTiers(period="p", tiers=tier)]},
              "demand_price": {"demand_tou": [PeriodTiers(period="p", tiers=tier)]},
              "flat_price": {"demand_flat": [FlatDemand(seasons=[], tiers=tier)]},
              "fixed": {"fixed_charges": [c]}, "minimum": {"minimum_charges": [c]}}[kind]
    return next(iter(v2(RateProgram(**holder), pages).by_path.values()))


# --- value ops ----------------------------------------------------------------------------------------------------

def value_price(gt: RateProgram, pages: list[str], label: str) -> Item:
    op = "value_price"
    rng = rng_for(label, op)
    all_occ = lx.occurrences(pages)
    printed = {o.dollars() for o in all_occ}
    quantities = {lx.to_decimal(c.value) for _, kind, c in constants(gt) if kind in MAX_KINDS}
    reasons: Counter = Counter()
    for v, kind, _unit in _candidates(gt, PRICE_KINDS, label, op):
        if v == v.to_integral_value():
            reasons["not_distinctive"] += 1
            continue
        occs = [o for o in all_occ if o.dollars() == v]
        if not occs:
            reasons["value_not_printed"] += 1
            continue
        if v in quantities:
            reasons["value_shared_with_quantity"] += 1
            continue
        texts = [pages[o.page][o.start:o.end] for o in occs]
        d = max([_decimals(str(v))] + [_decimals(t) + (2 if o.cents else 0) for o, t in zip(occs, texts, strict=True)])
        new = None
        for _ in range(VALUE_DRAWS):
            f = rng.uniform(1.10, 1.30) if rng.random() < 0.5 else rng.uniform(0.75, 0.90)
            cand = (v * Decimal(str(round(f, 6)))).quantize(Decimal(1).scaleb(-d))
            if cand > 0 and cand != v and cand not in printed:
                new = cand
                break
        if new is None:
            reasons["no_distinctive_value"] += 1
            continue
        edits = []
        for o, t in zip(occs, texts, strict=True):
            amount, places = (new * 100, max(_decimals(t), d - 2)) if o.cents else (new, max(_decimals(t), d))
            edits.append((o.page, o.start, o.end, fmt(amount, places, t)))
        out = apply_edits(pages, edits)
        tree = gt.model_dump(mode="json")
        changed = 0
        for ptr, k, c in constants(gt):
            if k in PRICE_KINDS and lx.to_decimal(c.value) == v:
                node = tree
                for part in ptr.strip("/").split("/"):
                    node = node[int(part)] if isinstance(node, list) else node[part]
                node["value"] = float(new)
                changed += 1
        new_gt = RateProgram.model_validate(tree)
        checks = validate_value(out, v, new, len(occs))
        checks["gt_updated"] = all(lx.to_decimal(c.value) != v for _, k, c in constants(new_gt) if k in PRICE_KINDS)
        return _finish(op, out, new_gt, checks, {"kind": kind, "occurrences": len(occs), "gt_constants": changed})
    return _skip(op, reasons, "no_price_constant")


def validate_value(new_pages: list[str], old: Decimal, new: Decimal, n: int) -> dict[str, bool]:
    occ = lx.occurrences(new_pages)
    return {"old_absent": not any(o.dollars() == old for o in occ),
            "new_present": sum(o.dollars() == new for o in occ) == n}


def time_spans(pages: list[str], hour: int) -> list[tuple[int, int, int]]:
    """(page, start, end) of every recognized printed form of a boundary at ``hour`` (overlapping matches merged)."""
    out = []
    for p, text in enumerate(pages):
        spans = sorted((m.start(), m.end()) for pat in lx.hour_patterns(hour) for m in pat.finditer(text))
        merged: list[list[int]] = []
        for s, e in spans:
            if merged and s < merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        out += [(p, s, e) for s, e in merged]
    return out


def rewrite_time(text: str, new_hour: int) -> str | None:
    """A recognized clock form moved to ``new_hour`` (the end form "h:59" moves to new_hour - 1), in the same style;
    None for a form not rewritten (noon, midnight)."""
    m12, m24 = _TIME12.match(text), _TIME24.match(text)
    if m12:
        mins = m12.group(2) or ""
        hh = (new_hour - 1) % 24 if mins == ":59" else new_hour
        ap = ("a" if hh < 12 else "p")
        ap = ap.upper() if m12.group(4).isupper() else ap
        return f"{hh % 12 or 12}{mins}{m12.group(3)}{ap}{m12.group(5)}"
    if m24:
        hh = (new_hour - 1) % 24 if m24.group(3) == "59" else new_hour
        h_text = f"{hh:02d}" if len(m24.group(1)) == 2 else str(hh)
        return f"{h_text}{m24.group(2)}{m24.group(3)}"
    return None


def value_time(gt: RateProgram, pages: list[str], label: str) -> Item:
    op = "value_time"
    rng = rng_for(label, op)
    comps = [(k, [x.period for x in getattr(gt, k)]) for k in ("energy", "demand_tou") if len(getattr(gt, k)) >= 2]
    hours = sorted({h for _, names in comps for _, h in boundaries(gt, names)})
    rng.shuffle(hours)
    reasons: Counter = Counter()
    for h in hours:
        spans = time_spans(pages, h)
        if not spans:
            reasons["time_not_printed"] += 1
            continue
        deltas = [1, -1]
        rng.shuffle(deltas)
        for delta in deltas:
            h2 = h + delta
            if not 1 <= h2 <= 23:
                reasons["shift_out_of_day"] += 1
                continue
            if time_spans(pages, h2):
                reasons["new_time_already_present"] += 1
                continue
            texts = [rewrite_time(pages[p][s:e], h2) for p, s, e in spans]
            if any(t is None for t in texts):
                reasons["unrecognized_time_form"] += 1
                break
            tree = gt.model_dump(mode="json")
            for r in tree["periods"]:
                r["hours"] = [h2 if r["hours"][0] == h else r["hours"][0], h2 if r["hours"][1] == h else r["hours"][1]]
            try:
                new_gt = RateProgram.model_validate(tree)
            except ValueError:
                reasons["shift_breaks_rules"] += 1
                continue
            if not all(expand(new_gt, names).ok for _, names in comps):
                reasons["shift_breaks_rules"] += 1
                continue
            out = apply_edits(pages, [(p, s, e, t) for (p, s, e), t in zip(spans, texts, strict=True)])  # type: ignore[misc]
            checks = {"old_absent": not time_spans(out, h), "new_present": len(time_spans(out, h2)) == len(spans)}
            return _finish(op, out, new_gt, checks, {"kind": "tou_boundary", "occurrences": len(spans), "delta": delta})
    return _skip(op, reasons, "no_tou_boundary")


# --- format ops ---------------------------------------------------------------------------------------------------

def _all_recognized(pages: list[str], occs: list[lx.Occurrence], ok: Callable[[str, lx.Occurrence], bool]) -> bool:
    return all(ok(pages[o.page], o) for o in occs)


def format_cents_dollars(gt: RateProgram, pages: list[str], label: str) -> Item:
    """Op 1: an energy price re-printed in the other denomination at every occurrence."""
    op = "format_cents_dollars"
    reasons: Counter = Counter()
    for v, kind, unit in _candidates(gt, ("energy_price",), label, op):
        occs = occurrences_of(pages, v)
        if not occs:
            reasons["value_not_printed"] += 1
            continue
        flags = {o.cents for o in occs}

        def recognized(text: str, o: lx.Occurrence) -> bool:
            if o.cents:
                return bool(_CENTS_PER_KWH.match(text[o.end:]))
            return bool(_DOLLAR_BEFORE.search(text[:o.start]) and _PER_KWH.match(text[o.end:]))
        if len(flags) > 1 or not _all_recognized(pages, occs, recognized):
            reasons["occurrence_not_recognized"] += 1
            continue
        to_cents = not flags.pop()
        edits = []
        for o in occs:
            text, t = pages[o.page], pages[o.page][o.start:o.end]
            if to_cents:  # "$0.0912" -> "9.12¢"
                dollar = _DOLLAR_BEFORE.search(text[:o.start])
                assert dollar is not None
                edits.append((o.page, dollar.start(), o.end, fmt(v * 100, max(0, _decimals(t) - 2)) + "¢"))
            else:  # "9.12¢" / "9.12 cents" -> "$0.0912"
                mark = _CENTS_PER_KWH.match(text[o.end:])
                assert mark is not None
                edits.append((o.page, o.start, o.end + len(mark.group(1)), "$" + fmt(v, _decimals(t) + 2)))
        out, spans = apply_edits_spans(pages, edits)
        checks = validate_cents_dollars(pages, out, occs, spans, kind, v, unit, to_cents)
        return _finish(op, out, gt, checks, {"kind": kind, "occurrences": len(occs),
                                             "direction": "dollars_to_cents" if to_cents else "cents_to_dollars"})
    return _skip(op, reasons, "no_energy_price")


def _at(new_occ: list[lx.Occurrence], spans: list[tuple[int, int, int]]) -> list[list[lx.Occurrence]]:
    """The numbers the lexicon reads inside each re-printed span of the new pages."""
    return [[o for o in new_occ if o.page == p and s <= o.start and o.end <= e] for p, s, e in spans]


def validate_cents_dollars(pages: list[str], out: list[str], occs: list[lx.Occurrence], spans: list[tuple[int, int, int]],
                           kind: str, v: Decimal, unit: str, to_cents: bool) -> dict[str, bool]:
    """Op 1, re-read from the new pages at each re-printed span (``spans``, one per original occurrence ``occs``):
    the old denomination of ``v`` is printed nowhere; each span holds exactly one number, in the new denomination
    (a cents mark, or a "$" before a plain number); that number, read in dollars, is ``v`` (cents x 0.01 or the
    dollar amount, exact: the re-print keeps every printed digit); and a faithful transcription of each re-print gets
    the same V2 code as the GT constant citing the original printing (V2 also checks the unit kept its keyword)."""
    new_occ = lx.occurrences(out)
    at = _at(new_occ, spans)

    def new_form(o: lx.Occurrence) -> bool:
        return o.cents if to_cents else not o.cents and bool(_DOLLAR_BEFORE.search(out[o.page][:o.start]))
    moved = [a[0] for a in at if len(a) == 1 and new_form(a[0])]
    return {"old_absent": not any(o.dollars() == v and o.cents != to_cents for o in new_occ),
            "new_present": len(spans) == len(occs) and len(moved) == len(occs),
            "value_preserved": all(len(a) == 1 and a[0].dollars() == v for a in at),
            "v2_same_as_original": _v2_same(kind, v, unit, pages, occs, out, moved,
                                            *((v * 100, "¢/kWh") if to_cents else (v, "$/kWh")))}


def _v2_same(kind: str, v: Decimal, unit: str, pages: list[str], occs: list[lx.Occurrence], out: list[str],
             moved: list[lx.Occurrence], new_value: Decimal, new_unit: str) -> bool:
    """The form stays one V2 recognizes: a faithful transcription of each re-printed occurrence (its printed amount in
    its printed unit, ``identity``) gets the same V2 code as the GT constant citing the original printing did."""
    if len(moved) != len(occs):
        return False
    return all(v2_code(kind, v, unit, o.page, [_quote(pages[o.page], o.start, o.end)], "identity", pages)
               == v2_code(kind, new_value, new_unit, n.page, [_quote(out[n.page], n.start, n.end)], "identity", out)
               for o, n in zip(occs, moved, strict=True))


def _convert(v: Decimal, to_day: bool) -> tuple[Decimal, int]:
    """The re-printed amount: the fewest decimals (>= 4) that convert back to ``v`` at its printed precision."""
    places = max(2, _decimals(str(v)))
    factor = Decimal(12) / Decimal(365) if to_day else Decimal(365) / Decimal(12)
    back = Decimal(365) / Decimal(12) if to_day else Decimal(12) / Decimal(365)
    for d in range(4, 10):
        x = (v * factor).quantize(Decimal(1).scaleb(-d))
        if (x * back).quantize(Decimal(1).scaleb(-places)) == v.quantize(Decimal(1).scaleb(-places)):
            return x, d
    raise ValueError("no exact enough re-print")


def format_per_day_month(gt: RateProgram, pages: list[str], label: str) -> Item:
    """Op 2: a fixed or minimum charge re-printed per day <-> per month at every occurrence."""
    op = "format_per_day_month"
    reasons: Counter = Counter()
    for v, kind, unit in _candidates(gt, ("fixed", "minimum"), label, op):
        if unit not in ("$/month", "$/day"):
            reasons["unit_not_day_or_month"] += 1
            continue
        occs = occurrences_of(pages, v)
        if not occs:
            reasons["value_not_printed"] += 1
            continue
        word_ok = ("day",) if unit == "$/day" else ("month", "mo")

        def recognized(text: str, o: lx.Occurrence, word_ok: tuple[str, ...] = word_ok) -> bool:
            m = _PER_PERIOD.match(text[o.end:])
            return not o.cents and bool(_DOLLAR_BEFORE.search(text[:o.start])) and bool(m) and m.group(1).lower() in word_ok  # type: ignore[union-attr]
        if not _all_recognized(pages, occs, recognized):
            reasons["occurrence_not_recognized"] += 1
            continue
        to_day = unit == "$/month"
        new, d = _convert(v, to_day)
        edits = []
        for o in occs:
            text = pages[o.page]
            m = _PER_PERIOD.match(text[o.end:])
            assert m is not None
            w0, w1 = o.end + m.start(1), o.end + m.end(1)
            edits += [(o.page, o.start, o.end, fmt(new, d, text[o.start:o.end])), (o.page, w0, w1, "day" if to_day else "month")]
        out, spans = apply_edits_spans(pages, edits)
        checks = validate_per_day_month(pages, out, occs, spans[0::2], kind, v, unit, to_day)
        return _finish(op, out, gt, checks, {"kind": kind, "occurrences": len(occs),
                                             "direction": "month_to_day" if to_day else "day_to_month"})
    return _skip(op, reasons, "no_fixed_or_minimum_charge")


def validate_per_day_month(pages: list[str], out: list[str], occs: list[lx.Occurrence],
                           spans: list[tuple[int, int, int]], kind: str, v: Decimal, unit: str,
                           to_day: bool) -> dict[str, bool]:
    """Op 2, re-read from the new pages at each re-printed number span (``spans``, one per original occurrence): ``v``
    is printed nowhere; each span holds exactly one plain number followed by "per <new period>" (or "/<new period>");
    that number converts back to ``v`` at ``v``'s printed precision (at least cents); and a faithful transcription of
    each re-print (``_convert``'s amount in the new unit) gets the same V2 code as the original printing."""
    new_occ = lx.occurrences(out)
    word = "day" if to_day else "month"

    def new_form(o: lx.Occurrence) -> bool:
        m = _PER_PERIOD.match(out[o.page][o.end:])
        return not o.cents and bool(m) and m.group(1).lower() == word  # type: ignore[union-attr]
    at = _at(new_occ, spans)
    moved = [a[0] for a in at if len(a) == 1 and new_form(a[0])]
    back = Decimal(365) / Decimal(12) if to_day else Decimal(12) / Decimal(365)
    q = Decimal(1).scaleb(-max(2, _decimals(str(v))))
    new, _ = _convert(v, to_day)
    return {"old_absent": not any(o.dollars() == v for o in new_occ),
            "new_present": len(spans) == len(occs) and len(moved) == len(occs),
            "value_preserved": all(len(a) == 1 and (a[0].value * back).quantize(q) == v.quantize(q) for a in at),
            "v2_same_as_original": _v2_same(kind, v, unit, pages, occs, out, moved, new, "$/day" if to_day else "$/month")}


def split_label(line: str, number_at: int) -> tuple[str, str]:
    """(label, separator) of a charge line: the words before the number, and what joins them to it."""
    pre = line[:number_at]
    label = pre.rstrip(_LABEL_TRIM)
    return label, pre[len(label):]


def format_split(gt: RateProgram, pages: list[str], label: str) -> Item:
    """Op 3: one printed charge line becomes two same-unit lines, labelled by ``PART_TEMPLATE``, summing to it."""
    op = "format_split"
    rng = rng_for(label, op)
    r = Decimal(str(round(rng.uniform(0.3, 0.7), 6)))
    reasons: Counter = Counter()
    all_occ = lx.occurrences(pages)
    for v, kind, unit in _candidates(gt, PRICE_KINDS, label, op):
        occs = [o for o in all_occ if o.dollars() == v]
        if not occs:
            reasons["value_not_printed"] += 1
            continue
        plan, why = [], None
        for o in occs:
            text = pages[o.page]
            ls, le = _line(text, o.start, o.end)
            if [x for x in all_occ if x.page == o.page and ls <= x.start and x.end <= le] != [o]:
                why = "line_has_other_numbers"
            elif not _UNIT_AFTER.match(text[o.end:le]):
                why = "occurrence_not_recognized"
            else:
                lab, sep = split_label(text[ls:le], o.start - ls)
                if not re.search(r"[A-Za-z]", lab):
                    why = "no_label"
                elif RIDER_RE.search(lab):
                    why = "label_matches_rider_lexicon"
                else:
                    t = text[o.start:o.end]
                    amount, d = Decimal(t.replace(",", "")), _decimals(t)
                    p1 = (amount * r).quantize(Decimal(1).scaleb(-d))
                    p2 = amount - p1
                    if p1 <= 0 or p2 <= 0:
                        why = "value_too_small_to_split"
                    else:
                        post = text[o.end:le]
                        lines = [PART_TEMPLATE.format(label=lab, k=k) + sep + fmt(p, d, t) + post for k, p in ((1, p1), (2, p2))]
                        plan.append((o, ls, le, lines, amount))
            if why:
                break
        if why:
            reasons[why] += 1
            continue
        out = apply_edits(pages, [(o.page, ls, le, "\n".join(lines)) for o, ls, le, lines, _ in plan])
        checks = validate_split(out, plan, kind, v, unit, pages)
        return _finish(op, out, gt, checks, {"kind": kind, "occurrences": len(occs)})
    return _skip(op, reasons, "no_price_constant")


def validate_split(out: list[str], plan: list[tuple[Any, ...]], kind: str, v: Decimal, unit: str,
                   pages: list[str]) -> dict[str, bool]:
    """Re-derived from the original lines: each became exactly two adjacent lines whose text before the number is the
    original label + the template + the original separator (so the template adds no rider/adjustment word), whose
    text after it is unchanged, whose two printed parts sum exactly to the printed amount, and which V2 reads by
    ``sum`` as it read the original line by ``identity``."""
    new_occ = lx.occurrences(out)
    checks = {"old_absent": not any(o.dollars() == v for o in new_occ), "new_present": True, "template_neutral": True,
              "parts_sum": True, "v2_same_as_original": True}
    for o, ls, le, lines, amount in plan:
        orig = pages[o.page][ls:le]
        lab, sep = split_label(orig, o.start - ls)
        post = pages[o.page][o.end:le]
        if lines[0] + "\n" + lines[1] not in out[o.page]:
            checks["new_present"] = False
            continue
        parts = []
        for k, line in enumerate(lines, start=1):
            head = PART_TEMPLATE.format(label=lab, k=k) + sep
            added = PART_TEMPLATE.format(label="", k=k)
            checks["template_neutral"] &= line.startswith(head) and line.endswith(post) and not RIDER_RE.search(added) \
                and bool(RIDER_RE.search(line[:len(head)])) == bool(RIDER_RE.search(lab + sep))
            nums = [x for x in lx.occurrences([line]) if x.start >= len(head)]
            checks["parts_sum"] &= len(nums) == 1 and nums[0].cents == o.cents
            parts += nums[:1]
        checks["parts_sum"] &= len(parts) == 2 and sum((x.value for x in parts), Decimal(0)) == amount
        old = v2_code(kind, v, unit, o.page, [_quote(pages[o.page], o.start, o.end)], "identity", pages)
        checks["v2_same_as_original"] &= v2_code(kind, v, unit, o.page, lines, "sum", out) == old
    return checks


def _held_out_recognized(text: str, o: lx.Occurrence) -> bool:
    """Op 4's adjacent pattern: a currency mark before the number ("$") or a unit after it (``_UNIT_AFTER``: "per
    month", "/kWh", "¢ per kWh"). A zone, section or block-size number ("Zone 1.25", "first 100 kWh") is not one."""
    return bool(_DOLLAR_BEFORE.search(text[:o.start]) or _UNIT_AFTER.match(text[o.end:]))


def format_held_out(gt: RateProgram, pages: list[str], label: str) -> Item:
    """Op 4: the number split across a line break at every occurrence (V2's false-reject stress row)."""
    op = "format_held_out"
    reasons: Counter = Counter()
    for v, kind, unit in _candidates(gt, PRICE_KINDS, label, op):
        occs = occurrences_of(pages, v)
        if not occs:
            reasons["value_not_printed"] += 1
            continue
        if not _all_recognized(pages, occs, _held_out_recognized):
            reasons["occurrence_not_recognized"] += 1
            continue
        inserts = []
        for o in occs:  # the break goes before the last two characters, else the nearest earlier position that works
            t = pages[o.page][o.start:o.end]
            for i in range(len(t) - 2, 0, -1):
                if not any(x.dollars() == v for x in lx.occurrences([t[:i] + "\n" + t[i:]])):
                    inserts.append((o.page, o.start + i))
                    break
        if len(inserts) != len(occs):
            reasons["no_unrecognized_split"] += 1
            continue
        out = apply_edits(pages, [(p, i, i, "\n") for p, i in inserts])
        checks = validate_held_out(pages, out, inserts, kind, v, unit, occs)
        return _finish(op, out, gt, checks, {"kind": kind, "occurrences": len(occs), "subform": "line_break"})
    return _skip(op, reasons, "no_price_constant")


def validate_held_out(pages: list[str], out: list[str], inserts: list[tuple[int, int]], kind: str, v: Decimal,
                      unit: str, occs: list[lx.Occurrence]) -> dict[str, bool]:
    """Format-aware: removing the inserted line breaks restores the original text exactly (the number is the same
    digits); the old printing is gone; the new form is there (each break, paired with its occurrence in ``occs``
    order, sits strictly inside that number, and the number's two halves are printed on either side of it); and the
    pinned V2 reads no ``ok`` from the split number, by identity or by unit conversion."""
    restored, breaks_ok, v2_rejects = list(out), True, True
    for p in sorted({p for p, _ in inserts}):
        at = [i + k for k, i in enumerate(sorted(i for q, i in inserts if q == p))]  # positions in the new text
        for j in at:
            ls, le = out[p].rfind("\n", 0, j) + 1, out[p].find("\n", j + 1)
            quote = out[p][max(ls, j - 100): min(len(out[p]) if le == -1 else le, j + 100)]
            v2_rejects &= all(v2_code(kind, v, unit, p, [quote], op_, out) != "ok" for op_ in ("identity", "unit_conversion"))
        for j in reversed(at):
            breaks_ok &= restored[p][j:j + 1] == "\n"
            restored[p] = restored[p][:j] + restored[p][j + 1:]
    halves = len(inserts) == len(occs)
    for (p, i), o in zip(inserts, occs, strict=False):
        j = i + sum(q == p and x < i for q, x in inserts)  # the break's position in the new text
        halves &= p == o.page and o.start < i < o.end and out[p][j:j + 1] == "\n" \
            and out[p][j - (i - o.start):j] + out[p][j + 1:j + 1 + o.end - i] == pages[p][o.start:o.end]
    return {"value_preserved": breaks_ok and restored == pages, "old_absent": not occurrences_of(out, v),
            "new_present": halves, "v2_does_not_recognize": v2_rejects}


OPS: dict[str, Callable[[RateProgram, list[str], str], Item]] = {
    "value_price": value_price, "value_time": value_time, "format_cents_dollars": format_cents_dollars,
    "format_per_day_month": format_per_day_month, "format_split": format_split, "format_held_out": format_held_out}


def build(op: str, gt: RateProgram, pages: list[str], label: str) -> Item:
    return OPS[op](gt, pages, label)
