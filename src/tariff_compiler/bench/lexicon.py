"""Pre-registered keyword lexicon (spec §12.1, shared with V2) and number/time recognizers.

Frozen before P0.2 ran; changing it changes GT-R and must be recorded as a new filter version.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

FILTER_VERSION = "gtr-role-1"

ROLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "customer": ("customer charge", "basic charge", "service charge", "basic service", "facilities charge",
                 "facility charge", "meter charge", "monthly charge", "access charge", "per month", "/month",
                 "per bill", "/bill", "per day", "/day", "per meter", "per customer"),
    "energy": ("kwh", "energy"),
    "demand": ("demand", "kva"),
    "minimum": ("minimum",),
}
_KW_RE = re.compile(r"\bkw\b(?!h)")
# unit immediately after a number decides its role on its own
_UNIT_AFTER = re.compile(r"^\s*(?:¢|cents?)?\s*(?:/|per|a)\s*(kwh|kw|kva|month|mo\b|bill|day|meter|customer)", re.I)
_UNIT_CLASS = {"kwh": "energy", "kw": "demand", "kva": "demand", "month": "customer", "mo": "customer",
               "bill": "customer", "day": "customer", "meter": "customer", "customer": "customer"}
WINDOW_BEFORE, WINDOW_AFTER = 60, 25

# small quantities: adjacent unit/keyword lexicon (spec §12.1)
SMALL_AFTER = re.compile(r"^\s*(kwh|kw)\b", re.I)
SMALL_BEFORE = re.compile(r"(first|next|over|in excess of)\s*$", re.I)
SMALL_AFTER_CHARS, SMALL_BEFORE_CHARS = 12, 20

NUMBER_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\.\d+|\d+)(?![\d])")
_CENTS_AFTER = re.compile(r"^\s*(¢|cents?\b)", re.I)

MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december")
_MONTH_RE = [re.compile(rf"\b{m[:3]}(?:{m[3:]})?\.?\b", re.I) if m != "may" else re.compile(r"\bmay\b", re.I) for m in MONTHS]
_ANY_MONTH = re.compile(r"\b(" + "|".join(m[:3] + "(?:" + m[3:] + ")?" for m in MONTHS) + r")\b", re.I)
_ANY_TIME = re.compile(r"\b\d{1,2}(?::\d{2})?\s*[ap]\.?\s*m\b\.?|\bnoon\b|\bmidnight\b|\b\d{1,2}:\d{2}\b|\b\d{4}\s*hours?\b", re.I)


@dataclass(frozen=True)
class Occurrence:
    page: int
    start: int  # offset within the page text
    end: int
    value: Decimal
    cents: bool
    classes: frozenset[str]

    def dollars(self) -> Decimal:
        return self.value / 100 if self.cents else self.value


def to_decimal(x: float | int | str) -> Decimal:
    return Decimal(repr(x) if isinstance(x, float) else str(x)).normalize()


def _line_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    ls = text.rfind("\n", 0, start) + 1
    le = text.find("\n", end)
    return ls, (len(text) if le == -1 else le)


def classify(text: str, start: int, end: int) -> frozenset[str]:
    """Role of a number: the unit right after it if any, else every keyword class in the window."""
    ls, le = _line_bounds(text, start, end)
    after = text[end : min(le, end + WINDOW_AFTER)]
    m = _UNIT_AFTER.match(after)
    if m:
        return frozenset({_UNIT_CLASS[m.group(1).lower()]})
    window = text[max(ls, start - WINDOW_BEFORE) : min(le, end + WINDOW_AFTER)].lower()
    found = {cls for cls, kws in ROLE_KEYWORDS.items() if any(k in window for k in kws)}
    if _KW_RE.search(window):
        found.add("demand")
    return frozenset(found)


def occurrences(pages: list[str]) -> list[Occurrence]:
    out = []
    for pi, text in enumerate(pages):
        for m in NUMBER_RE.finditer(text):
            try:
                val = Decimal(m.group(1).replace(",", "")).normalize()
            except InvalidOperation:
                continue
            cents = bool(_CENTS_AFTER.match(text[m.end() : m.end() + 8]))
            out.append(Occurrence(pi, m.start(), m.end(), val, cents, classify(text, m.start(), m.end())))
    return out


def small_adjacent(text: str, start: int, end: int) -> bool:
    ls, le = _line_bounds(text, start, end)
    after = text[end : min(le, end + SMALL_AFTER_CHARS)]
    before = text[max(ls, start - SMALL_BEFORE_CHARS) : start]
    return bool(SMALL_AFTER.match(after) or SMALL_BEFORE.search(before.rstrip(" $")))


def month_present(text: str, month_index: int) -> bool:
    return bool(_MONTH_RE[month_index].search(text))


def any_month(text: str) -> bool:
    return bool(_ANY_MONTH.search(text))


def any_time(text: str) -> bool:
    return bool(_ANY_TIME.search(text))


def hour_patterns(h: int) -> list[re.Pattern[str]]:
    """Recognized printed forms of a boundary at hour h (start h:00, or an end time (h-1):59)."""
    pats = []
    for hh, mm in ((h, "00"), ((h - 1) % 24, "59")):
        h12 = hh % 12 or 12
        ap = "a" if hh < 12 else "p"
        mins = r"(?::00)?" if mm == "00" else r":59"
        pats.append(re.compile(rf"(?<!\d){h12}{mins}\s*{ap}\.?\s*m\b", re.I))
        pats.append(re.compile(rf"(?<![\d:]){hh:02d}:?{mm}\b" if hh >= 10 or mm == "59" else rf"(?<![\d:])0?{hh}:{mm}\b"))
    if h == 12:
        pats.append(re.compile(r"\bnoon\b", re.I))
    if h == 0:
        pats.append(re.compile(r"\bmidnight\b", re.I))
    return pats
