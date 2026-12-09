"""Decompositions: the fixed splits, the dependency order, and the check of a planner's split. Invented replies only;
expected values are hand-derived."""

from __future__ import annotations

import json

import pytest

from tariff_compiler import paths
from tariff_compiler.scoped import decompose, parts

GIVEN = [2, 3]


def step(kinds, pages=(2,)):
    return {"kinds": list(kinds), "pages": list(pages)}


def read(*steps, given=GIVEN):
    return decompose.read_plan(json.dumps({"subtasks": list(steps)}), "stop", given)


def kinds_of(reading):
    assert reading.codes == [] and reading.problems == [], reading
    return [s.kinds for s in reading.subtasks]


def test_a_valid_split_runs_the_calendar_before_what_it_prices() -> None:
    assert kinds_of(read(step(["energy"]), step(["calendar"]))) == [("calendar",), ("energy",)]
    # identity sharing a sub-task with energy does not pull that sub-task ahead of the calendar
    assert kinds_of(read(step(["identity", "energy"]), step(["calendar"]))) == [("calendar",), ("identity", "energy")]
    assert kinds_of(read(step(["identity"]), step(["fixed"]), step(["energy", "calendar"]))) == [
        ("identity",), ("calendar", "energy"), ("fixed",)]
    got = read(step(["calendar", "energy"], pages=[3, 2, 3]), step(["fixed"], pages=[2]))
    assert [s.pages for s in got.subtasks] == [(2, 3), (2,)]


@pytest.mark.parametrize(("steps", "code"), [
    ([step(["calendar", "energy"]), step(["energy"])], "kind_repeated"),
    ([step(["calendar", "calendar", "energy"])], "kind_repeated"),
    ([step(["calendar", "energy"], pages=[9])], "page_not_given"),
    ([step(["energy"]), step(["fixed"])], "calendar_missing"),
    ([step(["demand_flat"])], "calendar_missing"),
    ([step(["identity"])], "no_charge_kind"),
    ([step(["identity"]), step(["calendar"])], "no_charge_kind"),
])
def test_each_invalid_split_is_refused_with_its_code(steps, code) -> None:
    got = read(*steps)
    assert got.subtasks is None
    assert got.codes == [code] and got.problems == [f"decomposition: {code}"]


def test_every_problem_found_is_reported_in_order() -> None:
    got = read(step(["energy"], pages=[9]), step(["energy"]))
    assert got.codes == ["kind_repeated", "page_not_given", "calendar_missing"]


@pytest.mark.parametrize("obj", [
    {"subtasks": [step(["calendar", "energy"], pages=[])]},
    {"subtasks": []},
    {"subtasks": [step(["calendar", "energy"])] + [step(["fixed"])] * 7},
    {"subtasks": [step(["calendar", "seasons"])]},
    {"subtasks": [{**step(["calendar", "energy"]), "note": "x"}]},
    {"subtasks": [step(["calendar", "energy"], pages=["2"])]},
])
def test_a_reply_outside_the_schema_is_refused(obj) -> None:
    got = decompose.read_plan(json.dumps(obj), "stop", GIVEN)
    assert got.subtasks is None and got.codes == ["schema"]
    assert got.problems and all(p.startswith("schema (V0): /subtasks") for p in got.problems)


def test_an_empty_pages_list_names_its_location() -> None:
    got = read(step(["calendar", "energy"], pages=[]))
    assert got.problems == ["schema (V0): /subtasks/0/pages: too_short"]


def test_a_reply_that_is_not_json_is_a_format_problem() -> None:
    got = decompose.read_plan("I would split it in two.", "stop", GIVEN)
    assert got.subtasks is None
    assert got.codes == ["format:no_json_object"] and got.problems == ["decomposition: format:no_json_object"]


def test_fixed_and_typed_hold_exactly_the_kinds_of_their_rule() -> None:
    assert [s.kinds for s in decompose.fixed([3, 2])] == [
        ("identity",), ("calendar",), ("energy",), ("demand_tou", "demand_flat", "fixed", "minimum")]
    assert all(s.pages == (2, 3) for s in decompose.fixed([3, 2]))
    assert decompose.typed([2, 3]) == [decompose.Subtask(
        ("identity", "calendar", "energy", "demand_tou", "demand_flat", "fixed", "minimum"), (2, 3))]


def test_the_planner_request_offers_only_the_given_pages() -> None:
    template = parts.load(paths.ROOT / "prereg" / "scoped-prompt-v0.md")
    descriptor = {"utility": "Invented Power", "eiaid": 1, "sector": "residential", "schedule": "TOU-1"}
    user = decompose.planner_messages(template, descriptor, {2: "page two text", 5: "page five text"})[1]["content"]
    assert "from the pages given: 2, 5." in user and "at most 7 steps" in user
    assert "[page 2]\npage two text\n\n[page 5]\npage five text" in user and "[page 1]" not in user
