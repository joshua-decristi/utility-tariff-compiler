"""Deterministic checks of an energy spec against its document, and the retry lines they give. No answer key.

Per item (``kind`` is its list: ``schedule``, ``seasons``, ``periods``, ``tiers``, ``rates``, ``exceptions``,
``cross_references``, ``ambiguities``), codes in this order:

* references: ``duplicate_id`` (an id used twice in one list; every holder gets it), ``ref_unresolved`` (an id named
  that its list does not hold; any season id when no season is defined), ``xref_page_out_of_range``,
  ``schedule_pages_invalid``;
* evidence: a rate's value and a tier's bound are checked as program constants (``verify.v2.check_constant``); every
  other quote, an unbounded tier's included, is located on its cited page (``bad_page``, else ``no_quote``, else
  ``quote_not_on_page``, else ``ok``). An ambiguity without evidence gets no evidence code;
* conditions in quotes: ``hours_not_in_quote`` (an interval end point, end 24 read as 0, with no printed form in the
  period's quote), ``months_not_in_quote`` (the first or last month of a maximal cyclic run of a season's months, or
  a dated season's start or end month, not named in its quote; a season of all twelve months has no run end and is
  not checked);
* ``rate_outside_schedule_pages``: a base rate cited outside the schedule's page range.

A spec passes every check when no item has a reference code, every evidence code is ``ok`` or ``zero_exempt``, no
item has a condition or schedule-section code, and its translation is not refused.

``problems`` gives the lines a retry shows the model: one format line or the schema errors for a reply that did not
parse; otherwise reference lines, evidence lines for base rates whose value or quote is not found, and the
translator's refusals (a dangling id only as its reference line). Keyword-class, condition and schedule-section codes,
non-base evidence and the translator's counts are reported, never retry lines.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from tariff_compiler.bench import lexicon as lx
from tariff_compiler.energy_spec.spec import EnergySpec, Evidence, Period, Season, SpecReading
from tariff_compiler.energy_spec.translate import Resolution
from tariff_compiler.ir.model import Constant, FieldKind, Provenance, Span
from tariff_compiler.verify.v2 import Pages, check_constant, locate

REFERENCE_CODES = ("duplicate_id", "ref_unresolved", "xref_page_out_of_range", "schedule_pages_invalid")
PASSING_EVIDENCE = ("ok", "zero_exempt")
RETRY_EVIDENCE = ("value_not_in_quote", "quote_not_on_page", "no_quote", "bad_page")  # on base rates only


@dataclass(frozen=True)
class ItemCodes:
    kind: str  # the spec list holding the item, or "schedule"
    id: str  # "" for the schedule
    codes: tuple[str, ...]


@dataclass(frozen=True)
class Checked:
    items: tuple[ItemCodes, ...]
    passes: bool

    def codes(self) -> Counter[str]:
        """Every code given, counted over items."""
        return Counter(c for it in self.items for c in it.codes)


def _constant(kind: FieldKind, value: float, unit: str, ev: Evidence, pages: Pages) -> str:
    # built without validation, so a cited page past the program's page limit still reaches ``bad_page``
    span = Span.model_construct(page=ev.page, quote=ev.quote)
    c = Constant.model_construct(value=value, unit=unit, charge_class="base",
                                 provenance=Provenance.model_construct(spans=[span], op="identity"))
    return check_constant(kind, c, pages)


def _located(ev: Evidence, pages: Pages) -> str:
    if not 1 <= ev.page <= len(pages.pages):
        return "bad_page"
    if not ev.quote.strip():
        return "no_quote"
    return "ok" if locate(ev.quote, pages.pages[ev.page - 1]) else "quote_not_on_page"


def _hours_in_quote(p: Period) -> bool:
    ends = {h % 24 for interval in p.hours or () for h in interval}
    return all(any(pat.search(p.evidence.quote) for pat in lx.hour_patterns(h)) for h in ends)


def _run_ends(months: set[int]) -> set[int]:
    """First and last month (1..12) of each maximal run of consecutive months, cyclic over the year end."""
    if len(months) == 12:
        return set()
    return {m for m in months if (m - 2) % 12 + 1 not in months or m % 12 + 1 not in months}


def _months_in_quote(s: Season) -> bool:
    ends = {s.dates.start.month, s.dates.end.month} if s.dates is not None else _run_ends(set(s.months or ()))
    return all(lx.month_present(s.evidence.quote, m - 1) for m in ends)


def check(spec: EnergySpec, pages: list[str], res: Resolution) -> Checked:
    """Every item's codes, in list order, and whether the spec passes every check."""
    idx = Pages(pages)
    n = len(pages)
    seasons = {s.id for s in spec.seasons}
    periods = {p.id for p in spec.periods}
    tiers = {t.id for t in spec.tiers}
    rates = {r.id for r in spec.rates}
    sched = spec.schedule

    def dupes(ids: list[str]) -> set[str]:
        return {i for i, k in Counter(ids).items() if k > 1}

    def refs(dup: bool, *missing: bool) -> list[str]:
        return [*(["duplicate_id"] if dup else []), *(["ref_unresolved"] if any(missing) else [])]

    items = [ItemCodes("schedule", "", (
        *(["schedule_pages_invalid"] if not 1 <= sched.first_page <= sched.last_page <= n else []),
        _located(sched.evidence, idx)))]

    dup = dupes([s.id for s in spec.seasons])
    for s in spec.seasons:
        items.append(ItemCodes("seasons", s.id, (
            *refs(s.id in dup), _located(s.evidence, idx), *([] if _months_in_quote(s) else ["months_not_in_quote"]))))

    dup = dupes([p.id for p in spec.periods])
    for p in spec.periods:
        items.append(ItemCodes("periods", p.id, (
            *refs(p.id in dup, not set(p.seasons) <= seasons), _located(p.evidence, idx),
            *([] if _hours_in_quote(p) else ["hours_not_in_quote"]))))

    dup = dupes([t.id for t in spec.tiers])
    for t in spec.tiers:
        bound = t.to_kwh if t.to_kwh is not None else t.size_kwh
        ev = _located(t.evidence, idx) if bound is None else _constant("energy_max", bound, "kWh", t.evidence, idx)
        items.append(ItemCodes("tiers", t.id, (*refs(t.id in dup, not set(t.seasons) <= seasons), ev)))

    dup = dupes([r.id for r in spec.rates])
    for r in spec.rates:
        outside = r.charge_class == "base" and not sched.first_page <= r.evidence.page <= sched.last_page
        items.append(ItemCodes("rates", r.id, (
            *refs(r.id in dup, not set(r.seasons) <= seasons, r.period not in (None, *periods),
                  r.tier not in (None, *tiers)),
            _constant("energy_price", r.value, r.unit, r.evidence, idx),
            *(["rate_outside_schedule_pages"] if outside else []))))

    dup = dupes([e.id for e in spec.exceptions])
    for e in spec.exceptions:
        items.append(ItemCodes("exceptions", e.id, (*refs(e.id in dup, not set(e.rates) <= rates),
                                                    _located(e.evidence, idx))))

    dup = dupes([x.id for x in spec.cross_references])
    for x in spec.cross_references:
        items.append(ItemCodes("cross_references", x.id, (
            *refs(x.id in dup, not set(x.rates) <= rates),
            *(["xref_page_out_of_range"] if x.page is not None and not 1 <= x.page <= n else []),
            _located(x.evidence, idx))))

    dup = dupes([a.id for a in spec.ambiguities])
    for a in spec.ambiguities:
        items.append(ItemCodes("ambiguities", a.id, (
            *refs(a.id in dup, not set(a.rates) <= rates),
            *([] if a.evidence is None else [_located(a.evidence, idx)]))))

    # every code other than a passing evidence code is a reference, failing evidence, condition or section code
    return Checked(tuple(items), all(c in PASSING_EVIDENCE for it in items for c in it.codes) and res.translated)


def _at(it: ItemCodes) -> str:
    return f"{it.kind}/{it.id}" if it.id else it.kind


def problems(reading: SpecReading, checked: Checked | None, res: Resolution | None) -> list[str]:
    """The retry lines of one attempt, in order; empty when it has none."""
    if reading.reason == "v0_invalid":
        return [f"schema (V0): {e}" for e in reading.v0_errors]
    if reading.spec is None:
        return [f"format: {reading.reason} (reply with one JSON object only)"]
    assert checked is not None and res is not None
    # two holders of one duplicate id give one line
    out = list(dict.fromkeys(f"reference: {c} at {_at(it)}" for it in checked.items for c in it.codes
                             if c in REFERENCE_CODES))
    rate_items = [it for it in checked.items if it.kind == "rates"]
    for it, r in zip(rate_items, reading.spec.rates, strict=True):
        if r.charge_class == "base":
            out += [f"evidence: {c} at rates/{r.id} (value {r.value:g} {r.unit}; cited page {r.evidence.page})"
                    for c in it.codes if c in RETRY_EVIDENCE]
    for code, count in res.refusals.items():
        if code == "ref_unresolved":
            continue
        line = f"translation: {code}"
        if code == "cells_uncovered" and res.first_uncovered is not None:
            d, m, h = res.first_uncovered
            line += f" ({count} cells; first {d} month {m + 1} hour {h})"
        elif code == "period_overlap":
            line += f" ({count} cells)"
        out.append(line)
    return out
