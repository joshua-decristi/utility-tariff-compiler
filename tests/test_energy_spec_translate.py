"""Energy spec: the reply schema and the prompt file. Invented specs only; expected values are hand-derived."""

from __future__ import annotations

import copy
import json

import pytest

from tariff_compiler import paths
from tariff_compiler.compiler.prompt import SECTIONS, load_template
from tariff_compiler.energy_spec.spec import parse_spec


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
