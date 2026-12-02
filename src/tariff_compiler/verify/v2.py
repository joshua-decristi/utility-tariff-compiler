"""V2 provenance: each constant's spans contain its value in a recognized form, or the declared op
reproduces it, and the span's neighbourhood carries the field's keyword class.

Per constant (``ir.model.constants``), with ``pages`` the document's page texts (1-based in spans):

1. A span is located by its quote: the quote's whitespace-separated tokens, in order, separated by any whitespace on
   the cited page (``quote_not_on_page`` otherwise; ``bad_page``, ``no_quote``). The numbers inside the located text
   are the pinned lexicon's occurrences on that page (``bench/lexicon.py``, shared with the GT-R filter), so each
   keeps its page position and its cents mark.
2. The value, by the declared ``provenance.op``:
   * ``identity``: an occurrence equals the value as printed, or in dollars (a number printed with ``¢`` or
     "cents" for a dollar constant; a dollar number for a ``¢`` constant);
   * ``sum`` (a sum of <=3 same-page same-unit spans; prereg/AMENDMENTS.md amendment 3): the spans are
     the summands. At most ``MAX_SUM_SPANS`` spans (``sum_too_many_spans``), all on one page (``sum_pages_differ``),
     each located (else its code); one number from each span, distinct numbers, the same cents mark, sum exactly
     to the value (as printed, or in dollars). A span holding more than ``MAX_SUM_SPAN_NUMBERS`` numbers cannot be
     a summand (``value_not_in_quote``), so the search is at most 8^3 products;
   * ``unit_conversion``: a printed number times one of the canonicalization factors (per-day -> per-month at
     365/12, per-year -> per-month at 1/12, cents <-> dollars, and their products) equals the value to the value's
     own precision (half a unit in its last decimal, at least two decimals).
   No match: ``value_not_in_quote``.
3. Keyword class: a matching occurrence (every summand of a sum) must have the field's class from the lexicon's
   role window (``lexicon.classify``: energy for energy prices, demand for demand prices, customer for the fixed
   charge, minimum for the minimum charge); a tier maximum must sit next to the small-quantity lexicon
   (``lexicon.small_adjacent``: "kWh", "kW", "first", "next", "over", "in excess of"). Otherwise
   ``keyword_class_missing``.

A constant passes (``ok``) if one of its spans (for a sum: all its spans together) passes all three. A constant whose
value is 0 has nothing to cite and is not checked (``zero_exempt``, counted apart, not a failure). ``no_span``: no
span at all. ``V2_failure_count`` = checked constants that do not pass.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

from tariff_compiler.bench import lexicon as lx
from tariff_compiler.engine.canon import DAYS_PER_MONTH
from tariff_compiler.ir.model import MAX_KINDS, Constant, FieldKind, RateProgram, constants

V2Code = Literal["ok", "zero_exempt", "no_span", "sum_too_many_spans", "sum_pages_differ", "keyword_class_missing",
                 "value_not_in_quote", "quote_not_on_page", "no_quote", "bad_page"]

FIELD_CLASS = {"energy_price": "energy", "demand_price": "demand", "flat_price": "demand", "fixed": "customer",
               "minimum": "minimum"}
FACTORS = (DAYS_PER_MONTH, 1 / 12, 0.01, 100.0, 0.01 * DAYS_PER_MONTH, 0.01 / 12)
MAX_SUM_SPANS = 3  # a summed value may cite at most 3 spans
MAX_SUM_SPAN_NUMBERS = 8  # numbers a summand span may hold (amendment 3)
CODE_RANK: tuple[V2Code, ...] = ("ok", "keyword_class_missing", "value_not_in_quote", "quote_not_on_page", "no_quote",
                                 "bad_page")


def _fails(code: V2Code) -> bool:
    """A V2 failure: a checked constant that does not pass (``zero_exempt`` is not checked)."""
    return code not in ("ok", "zero_exempt")


@dataclass
class V2Result:
    numbers: int = 0  # constants checked (nonzero)
    failures: int = 0
    zero_exempt: int = 0
    codes: Counter[str] = field(default_factory=Counter)
    by_path: dict[str, V2Code] = field(default_factory=dict)

    def failing(self) -> list[tuple[str, V2Code]]:
        """(JSON Pointer, code) of each failing constant, in document order."""
        return [(path, code) for path, code in self.by_path.items() if _fails(code)]

    def as_dict(self) -> dict[str, object]:
        return {"numbers": self.numbers, "failures": self.failures, "zero_exempt": self.zero_exempt,
                "codes": dict(sorted(self.codes.items()))}


class Pages:
    """A document's page texts (1-based in spans), with each page's lexicon occurrences found once."""

    def __init__(self, pages: list[str]) -> None:
        self.pages = pages
        self._occ: dict[int, list[lx.Occurrence]] = {}

    def occurrences(self, page: int) -> list[lx.Occurrence]:
        if page not in self._occ:
            self._occ[page] = lx.occurrences([self.pages[page - 1]])
        return self._occ[page]


def locate(quote: str, text: str) -> list[tuple[int, int]]:
    tokens = quote.split()
    if not tokens:
        return []
    pattern = re.compile(r"\s+".join(re.escape(t) for t in tokens))
    return [(m.start(), m.end()) for m in pattern.finditer(text)]


def _decimals(d: Decimal) -> int:
    exp = d.normalize().as_tuple().exponent
    return max(2, -exp) if isinstance(exp, int) else 2


def _keyword_ok(kind: FieldKind, o: lx.Occurrence, text: str) -> bool:
    if kind in MAX_KINDS:
        return lx.small_adjacent(text, o.start, o.end)
    return FIELD_CLASS[kind] in o.classes


def _equal(kind: FieldKind, c: Constant, printed: Decimal, dollars: Decimal) -> bool:
    """The value equals a printed amount as printed, or in the constant's own currency (¢ or $)."""
    v = lx.to_decimal(c.value)
    if printed.normalize() == v:
        return True
    if kind in MAX_KINDS:
        return False
    return (dollars * 100 if c.unit.startswith("¢") else dollars).normalize() == v


def _identity(kind: FieldKind, c: Constant, o: lx.Occurrence) -> bool:
    return _equal(kind, c, o.value, o.dollars())


def _conversion(kind: FieldKind, c: Constant, o: lx.Occurrence) -> bool:
    tol = 0.5 * 10 ** (-_decimals(lx.to_decimal(c.value)))
    return any(abs(c.value - float(x) * f) <= tol + 1e-12 for x in {o.value, o.dollars()} for f in FACTORS)


def _sum(kind: FieldKind, c: Constant, occs: list[lx.Occurrence]) -> bool:
    if len({o.cents for o in occs}) > 1:  # same-unit summands only
        return False
    return _equal(kind, c, sum((o.value for o in occs), Decimal(0)), sum((o.dollars() for o in occs), Decimal(0)))


def check_constant(kind: FieldKind, c: Constant, pages: Pages) -> V2Code:
    if c.value == 0:
        return "zero_exempt"
    spans = c.provenance.spans
    if not spans:
        return "no_span"
    op = c.provenance.op
    if op == "sum" and len(spans) > MAX_SUM_SPANS:
        return "sum_too_many_spans"
    if op == "sum" and len({s.page for s in spans}) > 1:
        return "sum_pages_differ"
    located: list[tuple[int, list[lx.Occurrence]]] = []  # (page, occurrences inside the quote)
    worst: V2Code = "bad_page"
    code: V2Code
    for s in spans:
        if not 1 <= s.page <= len(pages.pages):
            code = "bad_page"
        elif not s.quote.strip():
            code = "no_quote"
        else:
            hits = locate(s.quote, pages.pages[s.page - 1])
            if not hits:
                code = "quote_not_on_page"
            else:
                occs = [o for o in pages.occurrences(s.page) if any(a <= o.start and o.end <= b for a, b in hits)]
                located.append((s.page, occs))
                continue
        worst = min(worst, code, key=CODE_RANK.index)
    if not located or (op == "sum" and len(located) < len(spans)):
        return worst
    best: V2Code = "value_not_in_quote"
    if op == "sum":
        text = pages.pages[located[0][0] - 1]
        per_span = [occs for _, occs in located]
        if any(len(occs) > MAX_SUM_SPAN_NUMBERS for occs in per_span):
            return best
        for combo in itertools.product(*per_span):
            if len({o.start for o in combo}) < len(combo):  # one printed number is one summand
                continue
            if _sum(kind, c, list(combo)):
                if all(_keyword_ok(kind, o, text) for o in combo):
                    return "ok"
                best = "keyword_class_missing"
        return best
    match = _identity if op == "identity" else _conversion
    for page, occs in located:
        text = pages.pages[page - 1]
        for o in occs:
            if match(kind, c, o):
                if _keyword_ok(kind, o, text):
                    return "ok"
                best = "keyword_class_missing"
    return best


def v2(program: RateProgram, pages: list[str]) -> V2Result:
    idx = Pages(pages)
    out = V2Result()
    for path, kind, c in constants(program):
        code = check_constant(kind, c, idx)
        out.by_path[path] = code
        if code == "zero_exempt":
            out.zero_exempt += 1
            continue
        out.numbers += 1
        out.codes[code] += 1
        out.failures += _fails(code)
    return out
