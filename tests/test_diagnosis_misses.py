"""Why the verifiers miss, on invented replies, documents and programs. Each expected class follows by hand from
the rules in ``diagnosis/misses.py``'s docstring (fixed before the classifier ran on real outputs)."""

from __future__ import annotations

import numpy as np
import pytest
from test_devrun import reply

from tariff_compiler.compiler.baselines import Attempt
from tariff_compiler.diagnosis import misses
from tariff_compiler.diagnosis.misses import presence_holds, v2_miss, v4_miss
from tariff_compiler.engine.canon import INF
from tariff_compiler.engine.contract import Profile, ProbeContext
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.ir.model import Constant
from tariff_compiler.verify.checks import check

PAGES = ["Schedule R. Customer Charge: $10.00 per month",
         "Energy Charge: 12.0¢ per kWh (Schedule S, the sibling). Energy Charge: 10.0¢ per kWh (Schedule R).",
         "Energy Charge 1 2 3 4 5 6 7 8 12.0¢ per kWh",
         "Energy $.0765 per kWh. Demand 1,234.50 per month"]
SIBLING = reply(12.0, quote=("Energy Charge: 12.0¢ per kWh", 2))  # V2-clean: 12.0¢ is printed, in the energy class
BROAD = reply(12.0, quote=("Energy Charge 1 2 3 4 5 6 7 8 12.0¢ per kWh", 3))  # 9 numbers in one quote


def row(codes, v2_failures=0, status="incorrect", v4=3.0):
    return {"status": status, "codes": codes, "v2": {"failures": v2_failures}, "v4": v4}


def att(content):
    return Attempt(0, "ok", content=content, finish_reason="stop")


def test_the_replies_are_v2_clean_so_their_misses_are_v2_misses():
    for content in (SIBLING, BROAD):
        assert check(content, "stop", None, PAGES).v2.failures == 0


@pytest.mark.parametrize(("content", "codes", "want"), [
    # a wrong value printed in its quote in the energy class: V2 does what it is pinned to do
    (SIBLING, ["wrong_value"], {"class": "behaves_as_pinned", "detail": "value_on_page"}),
    (SIBLING, ["convention_mismatch"], {"class": "behaves_as_pinned", "detail": "value_on_page"}),
    # only where a value applies is wrong: outside what V2 checks, whatever the citation looks like
    (BROAD, ["wrong_season", "wrong_period"], {"class": "behaves_as_pinned", "detail": "structural_error"}),
    # a value error whose citation quotes 9 numbers (> 8): too loose to pin the value
    (BROAD, ["wrong_value"], {"class": "malformed_citation", "detail": "over_broad_quote"}),
])
def test_v2_misses_by_the_pinned_rules(content, codes, want):
    assert v2_miss(row(codes), att(content), None, PAGES) == want


def test_not_a_v2_miss_when_v2_failed_the_output_is_right_or_there_is_no_reply():
    assert v2_miss(row(["wrong_value"], v2_failures=1), att(SIBLING), None, PAGES) is None
    assert v2_miss(row([], status="correct"), att(SIBLING), None, PAGES) is None
    assert v2_miss(row(["compile_failed"], status="compile_failed"), att("no JSON"), None, PAGES) is None
    assert v2_miss(row(["wrong_value"]), None, None, PAGES) is None


def test_a_constant_v2_passed_that_the_independent_reading_rejects_is_a_departure(monkeypatch):
    monkeypatch.setattr(misses, "presence_holds", lambda c, pages: False)
    assert v2_miss(row(["wrong_value"]), att(SIBLING), None, PAGES) == {
        "class": "departs_from_pinned", "detail": "presence_recheck_disagrees", "constants": 2}  # energy and fixed


def c(value, unit, page, quote):
    return Constant.model_validate({"value": value, "unit": unit, "provenance": {"spans": [{"page": page, "quote": quote}]}})


@pytest.mark.parametrize(("const", "holds"), [
    (c(0.12, "$/kWh", 2, "Energy Charge: 12.0¢ per kWh"), True),  # cents printed, dollars cited
    (c(12.0, "¢/kWh", 2, "Energy Charge: 12.0¢ per kWh"), True),  # as printed
    (c(1000.0, "$/month", 1, "Customer Charge: $10.00"), False),  # not in the quote in any form
    (c(10.0, "$/month", 1, "Customer   Charge:\n$10.00"), True),  # whitespace differs: still located
    (c(10.0, "$/month", 2, "Customer Charge: $10.00"), False),  # quote not on the cited page
    (c(10.0, "$/month", 9, "Customer Charge: $10.00"), False),  # no such page
    (c(1200.0, "¢/month", 1, "Customer Charge: $12.00"), False),  # $12.00 is not on page 1
    (c(1000.0, "¢/month", 1, "Customer Charge: $10.00"), True),  # a dollar number for a cents constant
    (c(0.0765, "$/kWh", 4, "Energy $.0765 per kWh"), True),  # a price printed without its leading zero
    (c(1234.5, "$/month", 4, "Demand 1,234.50 per month"), True),  # thousands separator
    (c(0.765, "$/kWh", 4, "Energy $.0765 per kWh"), False),
])
def test_the_independent_reading_of_the_presence_clause(const, holds):
    assert presence_holds(const, PAGES) is holds


@pytest.fixture(scope="module")
def ctx_engine(tmp_path_factory):
    d = tmp_path_factory.mktemp("panel")
    np.save(d / "c.npy", np.full(8760, 1.0))
    ctx = ProbeContext.build([Profile("c", str(d / "c.npy"), np.full(8760, 1.0))])
    with BillEngine(cache_path=tmp_path_factory.mktemp("bills") / "b.sqlite", workers=1) as e:
        yield ctx, e


def flat(price):
    return {"fixed_monthly": 0.0, "min_monthly": 0.0, "demand_tou": None, "demand_flat": None,
            "energy": {"tiers": [[(INF, price)]], "weekday": [[0] * 24] * 12, "weekend": [[0] * 24] * 12}}


@pytest.mark.parametrize(("comparators", "want"), [
    ([(flat(0.12), "incorrect")], {"class": "behaves_as_pinned", "detail": "families_agree_on_wrong"}),
    # 0.1199 vs 0.12: within the 0.5% panel tolerance and the 1% probe tolerance, so equivalent; the comparator is
    # right against GT while the output is not (tolerance is not transitive)
    ([(flat(0.1199), "correct")], {"class": "behaves_as_pinned", "detail": "within_tolerance_of_right"}),
    # the row says V4 = 0, but re-scoring finds 0.12 and 0.20 far apart: the recorded agreement is not the pinned one
    ([(flat(0.20), "incorrect")], {"class": "departs_from_pinned", "detail": "agreement_recheck_disagrees"}),
    ([(None, "compile_failed")], {"class": "departs_from_pinned", "detail": "agreement_recheck_disagrees"}),
])
def test_v4_misses_by_the_pinned_rules(ctx_engine, comparators, want):
    ctx, engine = ctx_engine
    assert v4_miss(row(["wrong_value"], v4=0.0), flat(0.12), comparators, ctx, engine) == want


def test_not_a_v4_miss_when_v4_flagged_or_the_output_is_right(ctx_engine):
    ctx, engine = ctx_engine
    assert v4_miss(row(["wrong_value"], v4=2.0), flat(0.12), [(flat(0.12), "incorrect")], ctx, engine) is None
    assert v4_miss(row([], status="correct", v4=0.0), flat(0.12), [(flat(0.12), "correct")], ctx, engine) is None
    assert misses.comparators_for("z-ai/glm-5.3-flash", {"z-ai/glm-5.3-flash": (None, "a"),
                                                          "deepseek/deepseek-v4.1-flash": (None, "b")}) == [(None, "b")]
