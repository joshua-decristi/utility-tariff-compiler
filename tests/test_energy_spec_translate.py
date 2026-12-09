"""Energy spec: the reply schema and the prompt file. Invented specs only; expected values are hand-derived."""

from __future__ import annotations

import copy
import json

import pytest

from tariff_compiler import paths
from tariff_compiler.compiler.prompt import SECTIONS, load_template
from tariff_compiler.energy_spec.spec import EnergySpec, parse_spec
from tariff_compiler.energy_spec.translate import REFUSALS, resolve


def ev(page=1, quote="x"):
    return {"page": page, "quote": quote}


def minimal():
    return {"schedule": {"name": "Schedule R", "first_page": 1, "last_page": 2, "evidence": ev()},
            "seasons": [{"id": "su", "months": [6, 7, 8, 9], "evidence": ev()}],
            "periods": [{"id": "on", "seasons": ["su"], "daytypes": ["weekday"], "hours": [[13, 19]],
                         "evidence": ev()}],
            "rates": [{"id": "r1", "value": 0.12, "unit": "$/kWh", "charge_class": "base", "period": "on",
                       "evidence": ev()}]}


def reason(obj) -> str:
    return parse_spec(json.dumps(obj), "stop").reason


def edited(path, value):
    """``minimal()`` with the item at ``path`` (keys and indexes) set to ``value``."""
    obj = copy.deepcopy(minimal())
    *head, last = path
    target = obj
    for k in head:
        target = target[k]
    target[last] = value
    return obj


def test_a_minimal_spec_parses_and_a_meta_key_is_dropped() -> None:
    r = parse_spec(json.dumps({**minimal(), "meta": {"schedule_code": "x"}}), "stop")
    assert r.reason == "ok" and r.v0_errors == []
    assert r.spec is not None and r.spec.rates[0].value == 0.12 and r.spec.periods[0].hours == [(13, 19)]


@pytest.mark.parametrize(("obj", "error"), [
    pytest.param({**minimal(), "notes": "x"}, "/notes: extra_forbidden", id="unknown top-level field"),
    pytest.param(edited(["rates", 0, "unit"], "$/kW"), "/rates/0/unit: literal_error", id="demand unit"),
    pytest.param(edited(["rates", 0, "evidence", "quote"], "q" * 401), "/rates/0/evidence/quote: string_too_long",
                 id="401-character quote"),
    pytest.param(edited(["seasons", 0, "dates"], {"start": {"month": 6, "day": 1}, "end": {"month": 9, "day": 30}}),
                 "/seasons/0: value_error", id="season with months and dates"),
    pytest.param(edited(["periods", 0, "rest_of_day"], True), "/periods/0: value_error",
                 id="period with hours and rest_of_day"),
    pytest.param(edited(["periods", 0, "hours"], None), "/periods/0: value_error", id="period with neither"),
    pytest.param(edited(["periods", 0, "hours"], [[13, 13]]), "/periods/0/hours/0: value_error", id="empty interval"),
    pytest.param(edited(["periods", 0, "hours"], [[24, 6]]), "/periods/0/hours/0/0: less_than_equal", id="start 24"),
    pytest.param(edited(["periods", 0, "hours"], [[6, 0]]), "/periods/0/hours/0/1: greater_than_equal", id="end 0"),
    pytest.param(edited(["periods", 0, "hours"], [[1.5, 3]]), "/periods/0/hours/0/0: int_type", id="fractional hour"),
])
def test_a_malformed_spec_fails_the_schema_at_its_location(obj, error) -> None:
    r = parse_spec(json.dumps(obj), "stop")
    assert (r.reason, r.spec, r.v0_errors) == ("v0_invalid", None, [error])


@pytest.mark.parametrize("hours", [[[0, 24]], [[21, 7]]])
def test_the_whole_day_and_a_window_through_midnight_parse(hours) -> None:
    assert reason(edited(["periods", 0, "hours"], hours)) == "ok"


def test_a_reply_without_a_json_object_gets_its_format_code() -> None:
    assert parse_spec("not json", "stop").reason == "no_json_object"
    assert parse_spec('{"schedule": ', "length").reason == "truncated"


def test_the_prompt_loads_with_exactly_its_three_sections() -> None:
    template = load_template(paths.ROOT / "prereg" / "energy-spec-prompt-v0.md")
    assert tuple(template) == SECTIONS == ("system", "open_book", "retry")
    assert "{{document}}" in template["open_book"] and "{{problems}}" in template["retry"]


# -- resolve: spec -> priced energy cells -------------------------------------------------------------------------

def spec_s() -> dict:
    """Invented spec S: summer June-September with a weekday 13-19 window and the rest of the day; winter flat."""
    return {"schedule": {"name": "Schedule R", "first_page": 1, "last_page": 2, "evidence": ev()},
            "seasons": [{"id": "su", "months": [6, 7, 8, 9], "evidence": ev()},
                        {"id": "wi", "months": [1, 2, 3, 4, 5, 10, 11, 12], "evidence": ev()}],
            "periods": [{"id": "on", "seasons": ["su"], "daytypes": ["weekday"], "hours": [[13, 19]], "evidence": ev()},
                        {"id": "off", "seasons": ["su"], "daytypes": ["weekday", "weekend"], "rest_of_day": True,
                         "evidence": ev()}],
            "rates": [rate("r1", 0.12, seasons=["su"], period="on"),
                      rate("r2", 8.5, unit="¢/kWh", seasons=["su"], period="off"),
                      rate("r3", 0.07, seasons=["wi"]),
                      rate("r4", 0.004, charge_class="rider")]}


def rate(rid, value, **fields) -> dict:
    return {"id": rid, "value": value, "unit": "$/kWh", "charge_class": "base", "seasons": [], "period": None,
            "tier": None, "evidence": ev(), **fields}


def tier(tid, order, **fields) -> dict:
    return {"id": tid, "order": order, "to_kwh": None, "size_kwh": None, "seasons": [], "basis": "month",
            "evidence": ev(), **fields}


def resolved(obj):
    return resolve(EnergySpec.model_validate(obj))


def by_id(items, iid):
    return next(x for x in items if x["id"] == iid)


SUMMER, WINTER = (5, 6, 7, 8), (0, 1, 2, 3, 4, 9, 10, 11)  # 0-based


def s_prices() -> dict:
    """Test 2's expected one-tier price per cell, by hand."""
    out = {}
    for d in ("weekday", "weekend"):
        for m in range(12):
            for h in range(24):
                if m in WINTER:
                    out[(d, m, h)] = 0.07
                else:
                    out[(d, m, h)] = 0.12 if d == "weekday" and 13 <= h < 19 else 0.085
    return out


def prices(res) -> dict:
    """Cell -> price for one-tier resolutions (bounds checked separately)."""
    assert all(len(row) == 1 and row[0][0] is None for row in res.cells.values())
    return {c: row[0][1] for c, row in res.cells.items()}


def test_resolve_prices_every_cell_of_s_from_its_base_rates_only() -> None:
    res = resolved(spec_s())
    assert res.translated and res.refusals == {} and res.untranslatable == ()
    got = prices(res)
    assert len(got) == 576 and got == pytest.approx(s_prices())
    assert sum(1 for p in got.values() if p == pytest.approx(0.12)) == 24
    assert sum(1 for p in got.values() if p == pytest.approx(0.085)) == 168
    assert sum(1 for p in got.values() if p == pytest.approx(0.07)) == 384
    assert res.cells[("weekday", 6, 14)][0][2] == ("r1",) and res.cells[("weekend", 0, 0)][0][2] == ("r3",)


def _s_changed(change):
    obj = spec_s()
    change(obj)
    return obj


def _month9_in_winter(o):
    by_id(o["seasons"], "wi")["months"].append(9)


def _no_month12(o):
    by_id(o["seasons"], "wi")["months"].remove(12)


def _r1_dangling(o):
    by_id(o["rates"], "r1")["period"] = "x"


def _rider_dangling(o):
    by_id(o["rates"], "r4")["tier"] = "x"


def _r1_dangling_no_month12(o):
    _r1_dangling(o)
    _no_month12(o)


def _off_weekday_only(o):
    by_id(o["periods"], "off")["daytypes"] = ["weekday"]


def _second_rest_of_day(o):
    o["periods"].append({"id": "off2", "seasons": ["su"], "daytypes": ["weekday"], "rest_of_day": True,
                         "evidence": ev()})


def _mid_window(o):
    o["periods"].append({"id": "mid", "seasons": ["su"], "daytypes": ["weekday"], "hours": [[12, 14]],
                         "evidence": ev()})
    o["rates"].append(rate("r5", 0.10, seasons=["su"], period="mid"))


def _r1_winter_tier(o):
    o["tiers"] = [tier("t1", 1, size_kwh=500, seasons=["wi"]), tier("t2", 2, seasons=["wi"])]
    by_id(o["rates"], "r1")["tier"] = "t1"


def _repeated_order(o):
    o["tiers"] = [tier("t1", 1, size_kwh=500), tier("t2", 1)]


def _all_riders(o):
    for r in o["rates"]:
        r["charge_class"] = "rider"


def _r3_twice(o):
    o["rates"].append({**by_id(o["rates"], "r3"), "id": "r3b"})


@pytest.mark.parametrize(("change", "refusals", "first"), [
    pytest.param(_month9_in_winter, {"season_months_overlap": 1}, None, id="month in two seasons"),
    pytest.param(_no_month12, {"season_months_missing": 1, "cells_uncovered": 48}, ("weekday", 11, 0),
                 id="month in no season"),
    pytest.param(_r1_dangling, {"ref_unresolved": 1, "cells_uncovered": 24}, ("weekday", 5, 13),
                 id="dangling period"),
    pytest.param(_rider_dangling, {"ref_unresolved": 1}, None, id="dangling tier on a rider"),
    pytest.param(_r1_dangling_no_month12, {"ref_unresolved": 1, "season_months_missing": 1, "cells_uncovered": 72},
                 ("weekday", 5, 13), id="resolve continues past each refusal"),
    pytest.param(_off_weekday_only, {"cells_uncovered": 96}, ("weekend", 5, 0), id="summer weekends unpriced"),
    pytest.param(_second_rest_of_day, {"rest_of_day_conflict": 1}, None, id="two rest-of-day periods"),
    pytest.param(_mid_window, {"period_overlap": 4}, None, id="priced periods overlap"),
    pytest.param(_r1_winter_tier, {"tier_season_mismatch": 1, "cells_uncovered": 24}, ("weekday", 5, 13),
                 id="tier of another season"),
    pytest.param(_repeated_order, {"tier_order_repeated": 1}, None, id="repeated tier order"),
    pytest.param(_all_riders, {"no_base_rate": 1}, None, id="no base rate"),
])
def test_each_refusal_is_given_once_with_its_count(change, refusals, first) -> None:
    res = resolved(_s_changed(change))
    assert list(res.refusals.items()) == [(k, refusals[k]) for k in REFUSALS if k in refusals]
    assert res.first_uncovered == first and not res.translated


def test_a_refused_spec_keeps_every_fully_priced_cell() -> None:
    res = resolved(_s_changed(_off_weekday_only))
    expected = {c: p for c, p in s_prices().items() if not (c[0] == "weekend" and c[1] in SUMMER)}
    assert len(expected) == 24 + 72 + 384 and prices(res) == pytest.approx(expected)


def test_repeated_tier_orders_keep_list_order_for_the_bounds() -> None:
    res = resolved(_s_changed(_repeated_order))
    assert res.tier_bounds == {"su": (500, None), "wi": (500, None)}


def test_no_base_rate_leaves_no_cell() -> None:
    assert resolved(_s_changed(_all_riders)).cells == {}


def test_two_equal_base_lines_are_counted_and_summed_not_refused() -> None:
    res = resolved(_s_changed(_r3_twice))
    assert res.translated and res.counts["duplicate_rate"] == 1
    assert prices(res) == pytest.approx({**s_prices(), **{c: 0.14 for c in s_prices() if c[1] in WINTER}})


def test_a_holiday_only_period_prices_nothing_and_is_untranslatable() -> None:
    def change(o):
        o["periods"].append({"id": "hol", "daytypes": ["holiday"], "hours": [[0, 24]], "evidence": ev()})
        o["rates"].append(rate("r6", 0.05, period="hol"))
    res = resolved(_s_changed(change))
    assert res.translated and res.counts["holiday_dropped"] == 1 and res.untranslatable == ("periods/hol",)
    assert prices(res) == pytest.approx(s_prices())


def test_an_ambiguity_never_changes_a_price_but_makes_its_rate_untranslatable() -> None:
    def change(o):
        o["ambiguities"] = [{"id": "a1", "question": "q", "readings": ["x", "y"], "rates": ["r1"]}]
    res = resolved(_s_changed(change))
    assert res.translated and res.untranslatable == ("rates/r1",)
    assert prices(res) == pytest.approx(s_prices())


def test_a_season_by_dates_takes_each_month_whose_15th_is_inside() -> None:
    def change(o):
        by_id(o["seasons"], "su").pop("months")
        by_id(o["seasons"], "su")["dates"] = {"start": {"month": 5, "day": 15}, "end": {"month": 10, "day": 14}}
        by_id(o["seasons"], "wi")["months"] = [1, 2, 3, 4, 10, 11, 12]
    res = resolved(_s_changed(change))
    assert res.translated and res.counts["mid_month_rule"] == 1
    assert res.season_months["su"] == frozenset({4, 5, 6, 7, 8})


# -- tiers ---------------------------------------------------------------------------------------------------------

def tiered(tiers) -> dict:
    return {"schedule": {"name": "Schedule R", "first_page": 1, "last_page": 2, "evidence": ev()},
            "seasons": [{"id": "all", "months": list(range(1, 13)), "evidence": ev()}],
            "tiers": tiers,
            "rates": [rate("p1", 0.05, tier="t1"), rate("p2", 0.07, tier="t2"), rate("p3", 0.09, tier="t3"),
                      rate("p0", 0.02)]}


@pytest.mark.parametrize("tiers", [
    pytest.param([tier("t1", 1, size_kwh=500), tier("t2", 2, size_kwh=1000), tier("t3", 3)], id="first and next"),
    pytest.param([tier("t1", 1, to_kwh=500), tier("t2", 2, to_kwh=1500), tier("t3", 3)], id="upper bounds"),
])
def test_tier_bounds_accumulate_and_an_all_tier_rate_adds_to_each(tiers) -> None:
    res = resolved(tiered(tiers))
    assert res.translated and res.tier_bounds == {"all": (500, 1500, None)}
    expected = ((500, 0.07, ("p1", "p0")), (1500, 0.09, ("p2", "p0")), (None, 0.11, ("p3", "p0")))
    assert len(res.cells) == 576
    for row in res.cells.values():
        assert [(u, ids) for u, _, ids in row] == [(u, ids) for u, _, ids in expected]
        assert [p for _, p, _ in row] == pytest.approx([p for _, p, _ in expected])


def test_a_bound_below_the_one_before_is_inconsistent() -> None:
    res = resolved(tiered([tier("t1", 1, size_kwh=500), tier("t2", 2, to_kwh=400), tier("t3", 3)]))
    assert res.refusals == {"tier_bounds_inconsistent": 1}


def test_a_daily_tier_is_unsupported_and_untranslatable() -> None:
    res = resolved(tiered([tier("t1", 1, size_kwh=500, basis="day"), tier("t2", 2, size_kwh=1000), tier("t3", 3)]))
    assert res.refusals == {"tier_basis_unsupported": 1} and res.untranslatable == ("tiers/t1",)
