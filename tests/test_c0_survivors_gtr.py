"""C0 (hillclimb v10 §12.1 G): survivors in the sealed GT-R filter ``bench/gtr.py``, killed at its public functions.

Expected values follow the module's pinned rules (spec §12, §12.1), applied by hand to invented records and pages:
* distinctive values: the first-meter fixed charge (customer), the minimum charge (minimum), every non-zero energy rate
  (energy) and every non-zero demand / flat-demand rate (demand);
* small quantities: each tier maximum below INF/10 accepts its cumulative value or its block size (a repeated
  (cumulative, block) pair once per structure), and the four peak kW / kWh usage limits;
* the region is the pages within one of a page holding a value printed exactly once (else of every occurrence, and the
  region is ambiguous); failures name missing values with their classes, role conflicts with the occurrence's classes,
  and small quantities missing with their accepted values; strict = ok and every value/quantity printed exactly once;
* GT-R+ (only values missing, no other failure): each missing value is the sum of 2 or 3 numbers on one page, each
  positive, below it and at no more decimal places than it;
* presence: season boundaries need a month name of that month or the month before, hour boundaries a printed form of
  the hour (lexicon); no month names or no clock times is "unknown"; nothing to check is present.
"""

from __future__ import annotations

from decimal import Decimal as D

import pytest

from tariff_compiler.bench import gtr

INF = 1e38


def test_distinctive_values_carry_the_role_of_each_field():
    r = {
        "fixedchargefirstmeter": 10.5,
        "mincharge": 25,
        "energyratestructure": [[{"rate": 0.1}, {"rate": 0}]],
        "demandratestructure": [[{"rate": 8.5}]],
        "flatdemandstructure": [[{"rate": 3.25}]],
    }
    assert gtr.distinctive_values(r) == {
        D("10.5"): {"customer"},
        D("25"): {"minimum"},
        D("0.1"): {"energy"},
        D("8.5"): {"demand"},
        D("3.25"): {"demand"},
    }


def test_small_quantities_accept_cumulative_or_block_once_per_structure_and_the_peak_limits():
    tiers = [{"max": 500}, {"max": 1000}, {"max": INF}]
    r = {
        "energyratestructure": [tiers, tiers],  # the same tiers in a second period: listed once
        "demandratestructure": [[{"rate": 1}, {"max": 50}]],  # a tier without a maximum does not end the period
        "flatdemandstructure": [[{"max": INF / 10}, {"max": INF / 10.5}]],  # INF/10 and above is unbounded
        "peakkwcapacitymin": 10,
        "peakkwcapacitymax": 200,
        "peakkwhusagemin": 300,
        "peakkwhusagemax": 4000,
    }
    assert gtr.small_quantities(r) == [
        ("energyratestructure.max", {D(500)}),
        ("energyratestructure.max", {D(1000), D(500)}),
        ("demandratestructure.max", {D(50)}),
        ("flatdemandstructure.max", {gtr.lx.to_decimal(INF / 10.5)}),
        ("peakkwcapacitymin", {D(10)}),
        ("peakkwcapacitymax", {D(200)}),
        ("peakkwhusagemin", {D(300)}),
        ("peakkwhusagemax", {D(4000)}),
    ]


def test_match_region_is_the_pages_around_a_value_printed_once():
    r = {"fixedchargefirstmeter": 10.5}
    pages = ["intro", "x", "Customer Charge $10.50 per month", "y", "z"]
    m = gtr.match(r, pages)
    assert (m.ok, m.region, m.region_ambiguous, m.strict_ok) == (True, [1, 2, 3], False, True)
    # printed twice (pages 2 and 4): no seed, so every occurrence's neighbourhood, flagged ambiguous
    pages = ["intro", "x", "Customer Charge $10.50 per month", "y", "Customer Charge $10.50", "z"]
    m = gtr.match(r, pages)
    assert (m.ok, m.region, m.region_ambiguous, m.strict_ok) == (True, [1, 2, 3, 4, 5], True, False)
    # a value printed twice next to one printed once: the once-printed one seeds the region
    r = {"fixedchargefirstmeter": 10.5, "mincharge": 25}
    pages = ["Customer Charge $10.50 per month", "a", "b", "Minimum charge $25.00", "Customer Charge $10.50"]
    assert gtr.match(r, pages).region == [2, 3, 4]


def test_match_failures_name_each_missing_value_conflict_and_small_quantity():
    r = {
        "energyratestructure": [[{"rate": 5, "max": 500}, {"rate": 0.1, "max": 1000}]],
        "demandratestructure": [[{"rate": 5}]],
        "mincharge": 40,
    }
    m = gtr.match(r, ["Demand customer charge 0.1"])
    # values print as normalized Decimals (lexicon.to_decimal): 40 -> 4E+1, 500 -> 5E+2
    assert m.failures == [
        "role_conflict:0.1@p0:customer/demand",
        "missing:demand/energy=5",
        "missing:minimum=4E+1",
        "small_missing:energyratestructure.max=5E+2",
        "small_missing:energyratestructure.max=5E+2|1E+3",
    ]
    assert (m.ok, m.missing_values, m.gtr_plus) == (False, [D(5), D(40)], False)


def test_match_strict_needs_every_value_and_small_quantity_printed_exactly_once():
    r = {"energyratestructure": [[{"rate": 0.12, "max": 500}, {"rate": 0.15}]]}
    once = ["Energy: first 500 kWh at 0.12 per kWh, over 500 at 0.15 per kWh"]
    m = gtr.match(r, once)
    assert (m.ok, m.strict_ok) == (True, False)  # 500 printed twice
    m = gtr.match(r, ["Energy: first 500 kWh at 0.12 per kWh, then 0.15 per kWh"])
    assert (m.ok, m.strict_ok, m.gtr_plus) == (True, True, False)


@pytest.mark.parametrize(
    ("value", "pages", "plus"),
    [
        (10.5, ["Customer charge parts: 4.5 and 6"], True),  # two numbers on one page
        (10.5, ["Parts: 2.5, 3 and 5"], True),  # three numbers
        (10.5, ["Parts: 0.5 and 5"], True),  # three numbers with one repeated: 0.5 + 5 + 5
        (1.5, ["Parts: 0.5 and 1"], True),  # numbers at or below 1 count
        (10, ["Parts: 4 and 6"], True),
        (10, ["Parts: 4.5 and 5.5"], False),  # more decimal places than the target
        (10.5, ["Parts: 4.25 and 6.25"], False),
        (10.5, ["Part: 4.5", "Part: 6"], False),  # not on the same page
        (10.5, ["Part: 2"], False),
    ],
)
def test_gtr_plus_when_a_missing_value_is_the_sum_of_two_or_three_same_page_numbers(value, pages, plus):
    m = gtr.match({"fixedchargefirstmeter": value}, pages)
    assert m.failures == [f"missing:customer={gtr.lx.to_decimal(value)}"] and m.gtr_plus is plus


WD = [[1 if 5 <= m <= 8 and 14 <= h < 20 else 0 for h in range(24)] for m in range(12)]  # Jun-Sep, 14:00-19:59
SEASONS_ONLY = [[1 if 5 <= m <= 8 else 0 for _ in range(24)] for m in range(12)]


@pytest.mark.parametrize(
    ("record", "pages", "want"),
    [
        ({"energyweekdayschedule": WD}, ["June through September, 2:00 p.m. to 7:59 p.m."], ("present", [])),
        ({"energyweekdayschedule": WD}, ["June", "September 2 p.m. to 7:59 p.m."], ("present", [])),  # across pages
        ({"energyweekdayschedule": WD}, ["2:00 p.m. to 7:59 p.m."], ("unknown", ["no_month_names"])),
        ({"energyweekdayschedule": WD}, ["June through September"], ("unknown", ["no_clock_times"])),
        (
            {"energyweekdayschedule": WD},
            ["January 3:00 a.m."],
            (
                "absent",
                ["season_boundary_missing:jun", "season_boundary_missing:oct", "hour_missing:14", "hour_missing:20"],
            ),
        ),
        ({"energyweekdayschedule": SEASONS_ONLY}, ["May and October"], ("present", [])),  # month or the month before
        ({}, ["anything"], ("present", ["nothing_to_check"])),
    ],
)
def test_presence_checks_season_and_hour_boundaries_in_the_region(record, pages, want):
    assert gtr.presence(record, pages, list(range(len(pages)))) == want


def test_match_uses_the_occurrences_it_is_given():
    """``occ`` is the caller's occurrence list for these pages (computed once per document); it is used as given."""
    r = {"fixedchargefirstmeter": 10.5}
    pages = ["Customer Charge $10.50 per month"]
    assert gtr.match(r, pages).ok
    assert gtr.match(r, pages, occ=[]).failures == ["missing:customer=10.5"]
