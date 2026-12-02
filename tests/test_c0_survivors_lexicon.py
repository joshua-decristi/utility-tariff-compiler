"""C0 (hillclimb v10 §12.1 G): survivors in the sealed ``bench/lexicon.py``, killed at its public functions.

Expected values come from the module's own contract (spec §12.1, pinned): ``hour_patterns(h)`` recognizes the printed
forms of a boundary at hour h, "start h:00, or an end time (h-1):59", in 12-hour (case-insensitive a.m./p.m.) and
24-hour forms, plus "noon" at 12 and "midnight" at 0; a number's role is the unit right after it, else every keyword
class in its line window; small quantities are "adjacent unit/keyword" within 12 characters after or 20 before, on the
number's own line; a cents mark counts within 8 characters after the number. Every text is invented.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from tariff_compiler.bench import lexicon as lx


def hit(h: int, text: str) -> bool:
    return any(p.search(text) for p in lx.hour_patterns(h))


@pytest.mark.parametrize(
    ("h", "text"),
    [
        (14, "2 PM"),
        (14, "2:00 p.m."),
        (14, "14:00"),
        (14, "1400"),  # start of hour 14
        (14, "1:59 pm"),
        (14, "13:59"),  # end of hour 13
        (10, "1000"),
        (10, "10:00"),  # two-digit hours have the compact form
        (7, "7:00"),
        (7, "07:00"),
        (7, "0659"),
        (7, "6:59 a.m."),  # one-digit start: no compact form; end: 06:59
        (12, "12 p.m."),
        (12, "Noon"),
        (12, "NOON"),  # 12 is p.m., and noon
        (0, "11:59 p.m."),
        (0, "23:59"),
        (0, "Midnight"),
        (0, "12 a.m."),  # hour 0 ends at 23:59 the day before
    ],
)
def test_hour_patterns_recognize_each_printed_form_of_a_boundary(h, text):
    assert hit(h, text)


@pytest.mark.parametrize(
    ("h", "text"),
    [
        (7, "0700"),  # the compact form is for two-digit hours (and :59 ends) only
        (12, "12 a.m."),  # 12 a.m. is midnight, not noon
        (14, "noon"),
        (13, "noon"),  # noon only at 12
        (14, "midnight"),
        (1, "midnight"),  # midnight only at 0
        (0, "12:59 p.m."),  # hour 0's end is 23:59, not 24:59 / 12:59 p.m.
    ],
)
def test_hour_patterns_do_not_recognize_other_hours_forms(h, text):
    assert not hit(h, text)


@pytest.mark.parametrize(
    ("text", "role"),
    [
        ("Rate 0.05 per kWh demand", {"energy"}),  # the unit right after decides on its own
        ("Rate 12.50 kW", {"demand"}),  # a standalone kW in the window is demand
        ("Rate 5.00\nenergy\nx", set()),  # the window stops at the end of the number's line
        ("Rate 5.00 energy", {"energy"}),
    ],
)
def test_classify_uses_the_unit_after_else_the_keywords_on_the_numbers_line(text, role):
    m = lx.NUMBER_RE.search(text)
    assert m and lx.classify(text, m.start(), m.end()) == frozenset(role)


def test_occurrences_see_a_cents_mark_within_eight_characters_only():
    assert [o.cents for o in lx.occurrences(["5" + " " * 7 + "¢", "5" + " " * 8 + "¢"])] == [True, False]


@pytest.mark.parametrize(
    ("text", "small"),
    [
        ("500 kWh", True),  # unit after
        ("over 500\nnext line", True),  # keyword before, on the same line, with a newline after
        ("Block\n500 kWh", True),  # unit after, on its own line
        ("first 500", True),
        ("first $500", True),  # "$" and spaces between the keyword and the number are ignored
        ("firstX $500", False),  # but nothing else is
        ("Block\n500 dollars", False),
        ("first\n500", False),  # the keyword is on the line before
    ],
)
def test_small_adjacent_reads_the_adjacent_unit_or_keyword_on_the_numbers_line(text, small):
    m = lx.NUMBER_RE.search(text)
    assert m and lx.small_adjacent(text, m.start(), m.end()) is small


def test_to_decimal_reads_strings_ints_and_floats_by_their_printed_value():
    assert [lx.to_decimal(x) for x in ("1.50", 5, 0.1)] == [Decimal("1.5"), Decimal("5"), Decimal("0.1")]
