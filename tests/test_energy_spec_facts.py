"""Energy facts, failure location and the round trip. Invented answer keys (canonical energy built by hand or through
canonicalization), invented specs quoted from ``spec_world.PAGES``; every expected value is hand-derived."""

from __future__ import annotations

import copy

import pytest

from spec_world import PAGES, ev, rate, spec_s
from tariff_compiler.energy_spec.facts import (
    facts,
    localise,
    match,
    price_cells,
    round_trip,
    spec_cells,
    spec_of_canonical,
    spec_values,
    value_recall,
)
from tariff_compiler.energy_spec.spec import EnergySpec
from tariff_compiler.energy_spec.translate import resolve
from tariff_compiler.engine.canon import INF, canonicalize

SUMMER = {5, 6, 7, 8}  # June-September, 0-based


def energy_of(price) -> dict:
    """A canonical energy component from ``price(daytype, month, hour) -> [(max, rate), ...]`` (one period per
    distinct tier list)."""
    tiers: list[list[tuple[float, float]]] = []
    mats = {}
    for d in ("weekday", "weekend"):
        rows = []
        for m in range(12):
            row = []
            for h in range(24):
                t = price(d, m, h)
                if t not in tiers:
                    tiers.append(t)
                row.append(tiers.index(t))
            rows.append(row)
        mats[d] = rows
    return {"tiers": tiers, **mats}


def key(price, fixed=10.0) -> dict:
    return {"fixed_monthly": fixed, "min_monthly": 0.0, "energy": energy_of(price), "demand_tou": None,
            "demand_flat": None}


def s_price(d, m, h):
    """The prices of spec S (test of the translator): summer weekday 13-18 0.12, other summer 0.085, winter 0.07."""
    if m in SUMMER:
        return [(INF, 0.12)] if d == "weekday" and 13 <= h < 19 else [(INF, 0.085)]
    return [(INF, 0.07)]


def flat(summer, winter):
    return lambda d, m, h: [(INF, summer if m in SUMMER else winter)]


def spec(obj) -> EnergySpec:
    return EnergySpec.model_validate(obj)


def located(gt, obj, *, cand=None, refused=None):
    """Where a wrong output failed; ``cand`` None: it did not run."""
    return localise(gt, cand, None if obj is None else spec(obj), PAGES, compose_refused=refused)


def changed(**rates):
    """Spec S with some rates' fields replaced."""
    obj = copy.deepcopy(spec_s())
    for r in obj["rates"]:
        r.update(rates.get(r["id"], {}))
    return obj


def seasons_two(su_rates, wi_rates, wi_months=(1, 2, 3, 4, 5, 10, 11, 12)):
    """A flat spec: summer and winter seasons, each with its own base rates."""
    return {"schedule": {"name": "Schedule R", "first_page": 1, "last_page": 2,
                         "evidence": ev(1, "Schedule R Residential Service")},
            "seasons": [{"id": "su", "months": [6, 7, 8, 9], "evidence": ev(1, "June through September")},
                        {"id": "wi", "months": list(wi_months), "evidence": ev(1, "October through May")}],
            "rates": [*(rate(f"s{i}", v, "x", seasons=["su"]) for i, v in enumerate(su_rates)),
                      *(rate(f"w{i}", v, "x", seasons=["wi"]) for i, v in enumerate(wi_rates))]}


# -- 16: cells, facts, precision and recall ---------------------------------------------------------------------------

def test_padding_is_not_a_fact_and_one_wrong_rate_costs_one_fact_each_way() -> None:
    record = {"energyratestructure": [[{"rate": 0.10, "max": 500}, {"rate": 0.12}], [{"rate": 0.05}]],
              "energyweekdayschedule": [[0] * 12 + [1] * 12] * 12, "energyweekendschedule": [[1] * 24] * 12}
    energy = canonicalize(record)["energy"]
    assert len(energy["tiers"][1]) == 2  # canonicalization padded the uniform period to two tiers
    cells = price_cells(energy)
    assert cells[("weekday", 0, 0)] == ((500.0, 0.10), (None, 0.12))
    assert cells[("weekend", 0, 0)] == ((None, 0.05),)
    assert set(facts(cells)) == {(0.10, 500.0), (0.12, None), (0.05, None)}

    s_key = facts(spec_cells(resolve(spec(spec_s()))))
    assert len(s_key) == 3
    wrong = facts(spec_cells(resolve(spec(changed(r2={"value": 9.5})))))
    score = match(s_key, wrong)
    assert (score.matched_key, score.key_facts, score.matched_cand, score.cand_facts) == (2, 3, 2, 3)


# -- 17: one case per class, the summed value, partial cells and the flags ------------------------------------------

def test_each_failure_class() -> None:
    gt = key(s_price)
    assert located(gt, None).cls == "no_spec"

    right_energy_wrong_fixed = key(s_price, fixed=0.0)
    loc = located(gt, spec_s(), cand=right_energy_wrong_fixed)
    assert (loc.cls, loc.sub_kind) == ("composition_execution", "other_components")

    no_energy = {**right_energy_wrong_fixed, "fixed_monthly": 10.0, "energy": None}
    loc = located(gt, spec_s(), cand=no_energy, refused="too_many_periods")
    assert (loc.cls, loc.sub_kind) == ("composition_execution", "refused")

    # the spec's facts are the key's, yet nothing ran
    assert located(gt, spec_s()).cls == "translation"
    # winter's 0.07 read as 0.09: a key value absent from the spec
    assert located(gt, changed(r3={"value": 0.09})).cls == "extraction"
    # the key varies by season; the spec has none (winter's 0.07 printed only as a rider)
    one_season = changed(r1={"seasons": []}, r2={"seasons": []}, r3={"charge_class": "rider", "seasons": []})
    one_season["seasons"] = []
    one_season["periods"] = [{**p, "seasons": []} for p in one_season["periods"]]
    assert located(gt, one_season).cls == "missing_provision"
    # summer's time-of-use structure attached to winter's months, winter's flat rate to summer's
    swapped = copy.deepcopy(spec_s())
    swapped["seasons"][0]["months"], swapped["seasons"][1]["months"] = [1, 2, 3, 4, 5, 10, 11, 12], [6, 7, 8, 9]
    loc = located(gt, swapped)
    assert (loc.cls, loc.sub_kind) == ("association", "season")


def test_a_summed_value_is_present_and_misattached_not_missing() -> None:
    gt = key(flat(0.12, 0.07))
    obj = seasons_two([0.05, 0.02], [0.12])
    s = spec(obj)
    assert value_recall(price_cells(gt["energy"]), spec_values(s, resolve(s))) == (2, 2)
    loc = located(gt, obj)
    assert (loc.cls, loc.sub_kind) == ("association", "season")


def partial_cells(charge_class="base"):
    """Every summer cell at 0.12, 0.085 on an undefined period, month 12 in no season."""
    obj = seasons_two([0.12], [0.07], wi_months=(1, 2, 3, 4, 5, 10, 11))
    obj["rates"].append(rate("x1", 0.085, "x", seasons=["su"], period="x"))
    for r in obj["rates"]:
        r["charge_class"] = charge_class
    return obj


def test_constancy_is_judged_on_covered_cells_only() -> None:
    gt = key(s_price)
    res = resolve(spec(partial_cells()))
    assert set(res.refusals) == {"ref_unresolved", "season_months_missing", "cells_uncovered"}
    loc = located(gt, partial_cells())
    assert loc.cls == "missing_provision"
    assert "translator_refused" in loc.flags
    # no base rate: no covered cell, so no witness; 0.07 is printed only as a rider
    loc = located(gt, partial_cells("rider"))
    assert (loc.cls, loc.sub_kind) == ("association", "charge_class")


def test_flags_fire_only_when_their_condition_holds() -> None:
    s = spec_s()  # passes every check; uses rest_of_day and cents
    printed_on_schedule = key(lambda d, m, h: s_price(d, m, h) if m in SUMMER else [(INF, 0.12)])
    off_schedule = key(lambda d, m, h: s_price(d, m, h) if m in SUMMER else [(INF, 0.05)])  # page 3 only
    assert located(printed_on_schedule, s).flags == ("outside_round_trip", "possible_label_issue")
    assert located(off_schedule, s).flags == (
        "outside_round_trip", "possible_label_issue", "key_value_off_schedule_pages")
    failing = changed(r3={"evidence": ev(1, "not on the page")})
    assert "possible_label_issue" not in located(printed_on_schedule, failing).flags

    months_and_hours = seasons_two([0.12], [0.07])
    assert located(key(s_price), months_and_hours).flags == ()  # translated, no construct outside the round trip
    assert "translator_refused" not in located(key(s_price), s).flags
    dollars_only = changed(r2={"value": 0.085, "unit": "$/kWh"})  # rest_of_day is its one construct outside
    assert "outside_round_trip" in located(key(s_price), dollars_only).flags


# -- 18: round trip ---------------------------------------------------------------------------------------------------

def urdb(structure, weekday, weekend=None):
    return canonicalize({"energyratestructure": [[{"rate": r} if m is None else {"rate": r, "max": m} for m, r in p]
                                                 for p in structure],
                         "energyweekdayschedule": weekday, "energyweekendschedule": weekend or weekday})["energy"]


def months(summer_row, winter_row):
    return [list(summer_row) if m in SUMMER else list(winter_row) for m in range(12)]


ROUND_TRIPS = {
    "one season flat": urdb([[(None, 0.11)]], [[0] * 24] * 12),
    "two seasons, a window past midnight": urdb(
        [[(None, 0.20)], [(None, 0.09)], [(None, 0.07)]],
        months([0] * 6 + [1] * 16 + [0] * 2, [2] * 24), months([1] * 24, [2] * 24)),
    "weekend differs": urdb([[(None, 0.15)], [(None, 0.08)]], [[0] * 8 + [1] * 16] * 12, [[1] * 24] * 12),
    "three tiers in summer only": urdb([[(500, 0.10), (1000, 0.12), (None, 0.15)], [(None, 0.08)]],
                                       months([0] * 24, [1] * 24)),
    "winter's two tiers padded to summer's three": urdb(
        [[(500, 0.10), (1000, 0.12), (None, 0.15)], [(500, 0.08), (None, 0.09)]], months([0] * 24, [1] * 24)),
}


@pytest.mark.parametrize("energy", ROUND_TRIPS.values(), ids=ROUND_TRIPS.keys())
def test_round_trip(energy) -> None:
    s = spec_of_canonical(energy)
    assert spec_cells(resolve(s)) == price_cells(energy)
    assert round_trip(energy)
