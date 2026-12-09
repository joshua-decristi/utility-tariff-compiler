"""Energy spec checks and retry lines, on an invented three-page document. Expected codes and lines are hand-derived."""

from __future__ import annotations

import json

import pytest

from tariff_compiler.energy_spec.checks import check, problems
from tariff_compiler.energy_spec.spec import EnergySpec, parse_spec
from tariff_compiler.energy_spec.translate import resolve

PAGES = [
    "Schedule R Residential Service\n"
    "Summer season: June through September\n"
    "Winter season: October through May\n"
    "On-peak hours 1:00 p.m. to 7:00 p.m. on weekdays\n"
    "Off-peak hours: all other hours\n"
    "Summer on-peak energy 0.12 per kWh\n"
    "Summer off-peak energy 8.5¢ per kWh\n"
    "Winter energy 0.07 per kWh\n"
    "Off-peak credit 8.5¢ per month",
    "First 500 kWh per month\n"
    "All additional energy\n"
    "Evening 9:00 p.m. to midnight",
    "Rider A adjustment 0.004 per kWh\n"
    "Winter: November through February\n"
    "Late energy 0.05 per kWh",
]


def ev(page, quote):
    return {"page": page, "quote": quote}


def rate(rid, value, quote, page=1, **fields):
    return {"id": rid, "value": value, "unit": "$/kWh", "charge_class": "base", "seasons": [], "period": None,
            "tier": None, "evidence": ev(page, quote), **fields}


def spec_s() -> dict:
    """Spec S of the translator's tests, each item quoted from ``PAGES``; it passes every check."""
    return {"schedule": {"name": "Schedule R", "first_page": 1, "last_page": 2,
                         "evidence": ev(1, "Schedule R Residential Service")},
            "seasons": [{"id": "su", "months": [6, 7, 8, 9], "evidence": ev(1, "June through September")},
                        {"id": "wi", "months": [1, 2, 3, 4, 5, 10, 11, 12], "evidence": ev(1, "October through May")}],
            "periods": [{"id": "on", "seasons": ["su"], "daytypes": ["weekday"], "hours": [[13, 19]],
                         "evidence": ev(1, "1:00 p.m. to 7:00 p.m.")},
                        {"id": "off", "seasons": ["su"], "daytypes": ["weekday", "weekend"], "rest_of_day": True,
                         "evidence": ev(1, "Off-peak hours: all other hours")}],
            "rates": [rate("r1", 0.12, "Summer on-peak energy 0.12 per kWh", seasons=["su"], period="on"),
                      rate("r2", 8.5, "Summer off-peak energy 8.5¢ per kWh", unit="¢/kWh", seasons=["su"],
                           period="off"),
                      rate("r3", 0.07, "Winter energy 0.07 per kWh", seasons=["wi"]),
                      rate("r4", 0.004, "Rider A adjustment 0.004 per kWh", page=3, charge_class="rider")]}


def by_id(items, iid):
    return next(x for x in items if x["id"] == iid)


BASE = EnergySpec.model_validate(spec_s())
TRANSLATED = resolve(BASE)


def checked(change):
    """Checks of S changed once, against S's (translated) resolution, so ``passes`` reflects the codes alone."""
    obj = spec_s()
    change(obj)
    return check(EnergySpec.model_validate(obj), PAGES, TRANSLATED)


def codes(c, kind, iid=""):
    return [it.codes for it in c.items if (it.kind, it.id) == (kind, iid)]


def test_s_quoted_from_its_document_passes_every_check() -> None:
    c = check(BASE, PAGES, TRANSLATED)
    assert c.passes and set(c.codes()) == {"ok"} and len(c.items) == 9


def test_a_refused_translation_fails_the_spec_with_every_item_ok() -> None:
    obj = spec_s()
    for r in obj["rates"]:
        r["charge_class"] = "rider"
    spec = EnergySpec.model_validate(obj)
    res = resolve(spec)
    c = check(spec, PAGES, res)
    assert res.refusals == {"no_base_rate": 1} and set(c.codes()) == {"ok"} and not c.passes


def _set(path, value):
    def change(o):
        target = o
        for k in path[:-1]:
            target = by_id(target, k) if isinstance(target, list) else target[k]
        target[path[-1]] = value
    return change


def _replace(kind, item):
    def change(o):
        o[kind] = [item if x["id"] == item["id"] else x for x in o[kind]]
    return change


def _add(kind, item):
    return lambda o: o.setdefault(kind, []).append(item)


def _tiers(unbounded_ev):
    """Tier t1 "first 500 kWh" and the unbounded t2 with the given evidence."""
    def change(o):
        o["tiers"] = [{"id": "t1", "order": 1, "size_kwh": 500, "basis": "month", "evidence": ev(2, "First 500 kWh")},
                      {"id": "t2", "order": 2, "basis": "month", "evidence": unbounded_ev}]
    return change


@pytest.mark.parametrize(("change", "kind", "iid", "expected", "passes"), [
    pytest.param(_set(["schedule", "evidence"], ev(1, "Schedule Q Residential Service")), "schedule", "",
                 ("quote_not_on_page",), False, id="quote absent from its page"),
    pytest.param(_set(["schedule", "evidence"], ev(9, "Schedule R Residential Service")), "schedule", "",
                 ("bad_page",), False, id="page outside the document"),
    pytest.param(_set(["rates", "r2", "value"], 9.5), "rates", "r2", ("value_not_in_quote",), False,
                 id="cent value not in quote"),
    pytest.param(_set(["periods", "on", "hours"], [[13, 20]]), "periods", "on", ("ok", "hours_not_in_quote"), False,
                 id="window end not in quote"),
    pytest.param(_add("periods", {"id": "eve", "seasons": ["su"], "daytypes": ["weekday"], "hours": [[21, 24]],
                                  "evidence": ev(2, "9:00 p.m. to midnight")}),
                 "periods", "eve", ("ok",), True, id="end 24 read as midnight"),
    pytest.param(_set(["seasons", "su", "months"], [5, 6, 7, 8, 9]), "seasons", "su", ("ok", "months_not_in_quote"),
                 False, id="season start not in quote"),
    pytest.param(_replace("seasons", {"id": "wi", "months": [11, 12, 1, 2],
                                          "evidence": ev(3, "November through February")}),
                 "seasons", "wi", ("ok",), True, id="one run across the year end"),
    pytest.param(_replace("seasons", {"id": "wi", "months": [10, 11, 12, 1, 2],
                                          "evidence": ev(3, "November through February")}),
                 "seasons", "wi", ("ok", "months_not_in_quote"), False, id="year-end run start not in quote"),
    pytest.param(_replace("rates", rate("r3", 0.05, "Late energy 0.05 per kWh", page=3, seasons=["wi"])),
                 "rates", "r3", ("ok", "rate_outside_schedule_pages"), False, id="base rate outside the schedule"),
    pytest.param(_set(["rates", "r4", "value"], 0.0), "rates", "r4", ("zero_exempt",), True, id="zero rate exempt"),
    pytest.param(_tiers(ev(2, "All additional energy")), "tiers", "t2", ("ok",), True, id="unbounded tier quoted"),
    pytest.param(_tiers(ev(2, "All other energy")), "tiers", "t2", ("quote_not_on_page",), False,
                 id="unbounded tier quoted off its page"),
    pytest.param(_tiers(ev(9, "All additional energy")), "tiers", "t2", ("bad_page",), False,
                 id="unbounded tier on a missing page"),
    pytest.param(_tiers(ev(2, "All additional energy")), "tiers", "t1", ("ok",), True, id="tier bound quoted"),
    pytest.param(_add("seasons", {"id": "su", "months": [6], "evidence": ev(1, "June through September")}),
                 "seasons", "su", ("duplicate_id", "ok"), False, id="duplicate season id"),
    pytest.param(_add("cross_references", {"id": "x1", "target": "Rider A", "page": 4, "rates": ["r4"],
                                           "evidence": ev(3, "Rider A adjustment")}),
                 "cross_references", "x1", ("xref_page_out_of_range", "ok"), False, id="cross-reference past the end"),
    pytest.param(_add("exceptions", {"id": "e1", "text": "t", "rates": ["zz"], "evidence": ev(3, "Rider A")}),
                 "exceptions", "e1", ("ref_unresolved", "ok"), False, id="exception names a missing rate"),
    pytest.param(_set(["schedule", "first_page"], 3), "schedule", "", ("schedule_pages_invalid", "ok"), False,
                 id="schedule pages reversed"),
])
def test_each_check_gives_its_code_and_sets_passes(change, kind, iid, expected, passes) -> None:
    c = checked(change)
    assert set(codes(c, kind, iid)) == {expected}
    assert c.passes is passes


def test_problems_give_the_retry_lines_only_in_order() -> None:
    obj = spec_s()
    by_id(obj["rates"], "r1")["period"] = "x"
    by_id(obj["rates"], "r3")["value"] = 0.08  # its quote prints 0.07
    by_id(obj["rates"], "r4")["evidence"] = ev(3, "Rider B adjustment 0.004 per kWh")  # a rider: no line
    by_id(obj["rates"], "r2")["evidence"] = ev(1, "Off-peak credit 8.5¢ per month")  # keyword class only: no line
    reading = parse_spec(json.dumps(obj), "stop")
    assert reading.spec is not None
    res = resolve(reading.spec)
    c = check(reading.spec, PAGES, res)
    assert codes(c, "rates", "r2") == [("keyword_class_missing",)]
    assert codes(c, "rates", "r4") == [("quote_not_on_page",)]
    assert problems(reading, c, res) == [
        "reference: ref_unresolved at rates/r1",
        "evidence: value_not_in_quote at rates/r3 (value 0.08 $/kWh; cited page 1)",
        "translation: cells_uncovered (24 cells; first weekday month 6 hour 13)",
    ]


def test_problems_of_overlapping_periods_and_a_duplicate_id() -> None:
    obj = spec_s()
    obj["periods"].append({"id": "mid", "seasons": ["su"], "daytypes": ["weekday"], "hours": [[12, 14]],
                           "evidence": ev(1, "1:00 p.m. to 7:00 p.m.")})
    obj["rates"].append(rate("r5", 0.12, "Summer on-peak energy 0.12 per kWh", seasons=["su"], period="mid"))
    obj["exceptions"] = [{"id": "e1", "text": "t", "evidence": ev(3, "Rider A")}] * 2
    reading = parse_spec(json.dumps(obj), "stop")
    assert reading.spec is not None
    res = resolve(reading.spec)
    assert problems(reading, check(reading.spec, PAGES, res), res) == [
        "reference: duplicate_id at exceptions/e1", "translation: period_overlap (4 cells)"]


def test_a_reply_that_did_not_parse_gives_its_format_or_schema_lines() -> None:
    assert problems(parse_spec("not json", "stop"), None, None) == [
        "format: no_json_object (reply with one JSON object only)"]
    obj = spec_s()
    obj["notes"] = "x"
    assert problems(parse_spec(json.dumps(obj), "stop"), None, None) == ["schema (V0): /notes: extra_forbidden"]
