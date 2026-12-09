"""The long-failure report's pure layer: merge, consistency check, summary, reading rules and the short pair, with
expected values worked by hand."""

from __future__ import annotations

import json
from typing import Any

import pytest

from tariff_compiler.analysis.long_failures import (
    READING_RULES,
    Facts,
    Output,
    Stored,
    differing_runs,
    merge,
    read,
    render,
    short_pair,
    summarize,
)
from tariff_compiler.holdout import Lock

C, W, F = "correct", "incorrect", "compile_failed"


def test_rows_merge_in_source_order_and_a_rescored_status_must_match() -> None:
    s1 = {"x": Stored(C, True), "y": Stored(W, False), "w": Stored(W, False)}
    s2 = {"x": Stored(W, True), "y": Stored(C, True), "z": Stored(C, True)}
    m = merge({"x", "y", "z", "w"}, [("S1", s1), ("S2", s2)])
    assert m.rows == {"x": Stored(C, True), "y": Stored(C, True), "z": Stored(C, True)}
    assert m.supplied == {"S1": {"x"}, "S2": {"y", "z"}}
    assert (m.disagreements, m.unsent) == (1, {"w"})

    stored = {("r1", "m", "x"): C, ("r1", "m", "y"): W, ("r2", "m", "z"): F}
    assert differing_runs(stored, {("r1", "m", "x"): C, ("r2", "m", "z"): W}) == ["r1", "r2"]
    assert differing_runs({("r1", "m", "x"): C}, {("r1", "m", "x"): C, ("r3", "m", "q"): C}) == ["r3"]
    assert differing_runs(stored, dict(stored)) == []


def _out(primary: str, components: tuple[str, ...] = (), sibling: bool | None = False,
         codes: tuple[str, ...] | None = None, reason: str | None = None) -> Output:
    status = F if primary == F else W
    return Output(status, reason, primary, codes if codes is not None else (primary,), components,
                  None if status == F else sibling)


def _arm(key: str, rows: dict[str, bool], rescored: bool = True) -> dict[str, Any]:
    return {"key": key, "name": f"Arm {key}", "model": "m", "condition": "c", "setting": "s", "oracle": False,
            "rescored": rescored, "sources": [f"runs/{key}"], "rows": rows, "not_sent": 0, "disagreements": 0}


def _facts() -> Facts:
    pop = {"a1": True, "a2": True, "a3": True, "c1": False, "c2": False}
    x = {"a1": False, "a2": False, "a3": False, "c1": False, "c2": True}
    y = {"a1": False, "a2": False, "a3": True, "c1": True, "c2": True}
    z = {"a1": True, "c1": True}
    outputs = {
        ("X", "a1"): _out("wrong_season", ("energy",)),
        ("X", "a2"): _out(F, reason="parse:truncated:at 4096"),
        ("X", "a3"): _out("wrong_value", ("fixed_monthly",), True),
        ("X", "c1"): _out("wrong_value", ("energy",)),
        ("Y", "a1"): _out("wrong_season", ("energy",), codes=("wrong_season", "wrong_value")),
        ("Y", "a2"): _out("wrong_season", ("energy", "demand_flat")),
    }
    info = {"source": "prereg/p.json", "docs": 2, "utilities": 1, "holdout_withheld": 0}
    pair = {"n": 3, "a_correct": 3, "b_correct": 1, "a_only": 2, "b_only": 0, "mcnemar_two_sided_p": 0.5,
            "holdout_withheld": 1, "not_sent": 1, "partial": False}
    return Facts(pop, info, [_arm("X", x), _arm("Y", y), _arm("Z", z, rescored=False)], outputs, pair, [])


def test_summary_hand_derived() -> None:
    s = summarize(_facts())
    m = s["matrix"]
    cats = {c: {g: (r["k"], r["n"]) for g, r in by.items()} for c, by in m["categories"].items()}
    assert cats == {"none": {"all": (1, 5), "ambiguous": (1, 3), "clear": (0, 2)},
                    "one": {"all": (2, 5), "ambiguous": (2, 3), "clear": (0, 2)},
                    "several": {"all": (1, 5), "ambiguous": (0, 3), "clear": (1, 2)},
                    "all": {"all": (1, 5), "ambiguous": (0, 3), "clear": (1, 2)}}
    assert m["histogram"] == {"0": 1, "1": 2, "2": 2}
    assert m["arms_per_instance"] == {"min": 2, "max": 3} and m["not_scored"] == 0

    x, y, z = s["arms"]
    assert (x["n"], x["correct"]["k"], x["by_region"]["ambiguous"]["k"], x["by_region"]["clear"]["k"]) == (5, 1, 0, 1)
    assert x["wrong"] == 4 and x["primary"] == {"compile_failed": 1, "wrong_season": 1, "wrong_value": 2}
    assert x["sibling_match"] == {"k": 1, "n": 3} and x["compile_failed_reasons"] == {"parse:truncated": 1}
    assert (y["n"], y["correct"]["k"], y["by_region"]["ambiguous"]["k"], y["by_region"]["clear"]["k"]) == (5, 3, 1, 2)
    assert y["primary"] == {"wrong_season": 2} and y["sibling_match"] == {"k": 0, "n": 2}
    assert x["components"] == {"energy": 2, "fixed_monthly": 1, "no_program": 1}
    assert y["components"] == {"energy": 1, "several": 1}
    assert (z["n"], z["correct"]["k"]) == (2, 2) and z["codes_absent"] and "primary" not in z

    amb, clear = s["errors_by_region"]["ambiguous"], s["errors_by_region"]["clear"]
    assert amb["outputs"] == 5
    assert {k: r["k"] for k, r in amb["primary"].items()} == {"compile_failed": 1, "wrong_season": 3, "wrong_value": 1}
    assert amb["codes_any"] == {"wrong_season": 3, "wrong_value": 2, "compile_failed": 1}
    assert {k: r["k"] for k, r in amb["components"].items()} == {"energy": 2, "fixed_monthly": 1, "several": 1,
                                                                  "no_program": 1}
    assert (amb["sibling_match"]["k"], amb["sibling_match"]["n"]) == (1, 5)
    assert clear["outputs"] == 1 and {k: r["k"] for k, r in clear["primary"].items()} == {"wrong_value": 1}
    assert {k: r["k"] for k, r in clear["components"].items()} == {"energy": 1}
    assert (clear["sibling_match"]["k"], clear["sibling_match"]["n"]) == (0, 1)

    v = s["never_solved"]
    assert (v["n"], v["ambiguous"]["k"], v["ambiguous"]["n"]) == (1, 1, 1)
    assert (v["base_rate"]["k"], v["base_rate"]["n"], v["outputs"]) == (3, 5, 2)
    assert {k: (r["k"], r["n"]) for k, r in v["primary"].items()} == {"compile_failed": (1, 2), "wrong_season": (1, 2)}
    assert {k: (r["k"], r["n"]) for k, r in v["components"].items()} == {"several": (1, 2), "no_program": (1, 2)}
    assert (v["sibling_match"]["k"], v["sibling_match"]["n"]) == (0, 2)
    assert s["reading"]["rule"] == "audit"

    text, page = json.dumps(s), render(s)
    for label in ("a1", "a2", "a3", "c1", "c2"):
        assert f'"{label}"' not in text and label not in page
    assert all(rule in page for rule in READING_RULES) and s["reading"]["sentence"] in page


SEASON, VALUE, PERIOD = "wrong_season", "wrong_value", "wrong_period"
READ_CASES = [
    pytest.param(10, 7, [], "audit", [], id="exactly-70-percent-ambiguous"),
    pytest.param(3, 2, [_out(SEASON, ("energy",)), _out(SEASON, ("energy", "fixed_monthly")),
                        _out(VALUE, ("fixed_monthly",)), _out(F)], "target", [SEASON], id="exactly-50-percent"),
    pytest.param(3, 2, [_out(SEASON, ("energy",)), _out(SEASON, ("energy",)), _out(VALUE, ("fixed_monthly",)),
                        _out(VALUE, ("energy", "fixed_monthly")), _out(PERIOD, ("energy", "demand_tou"))],
                 "spread", [SEASON, VALUE, "energy"], id="spread-ties-codes-before-components"),
    pytest.param(0, 0, [], "none", [], id="nothing-never-solved"),
    pytest.param(2, 1, [_out(VALUE, ("energy",), True), _out(SEASON, ("fixed_monthly",), True)],
                 "target", ["sibling_schedule"], id="sibling-schedule"),
    pytest.param(2, 1, [_out(VALUE, ("energy",), True), _out(SEASON, ("fixed_monthly",))],
                 "target", ["sibling_schedule"], id="sibling-wins-ties"),
    pytest.param(3, 2, [_out(VALUE, ("fixed_monthly",)), _out(SEASON, ("fixed_monthly",)),
                        _out("wrong_tier", ("energy",)), _out(PERIOD, ("energy",)), _out(F)],
                 "spread", ["energy", "fixed_monthly", "compile_failed"], id="spread-ties-components-in-program-order"),
]


@pytest.mark.parametrize(("never", "ambiguous", "errors", "rule", "named"), READ_CASES)
def test_reading_rules(never: int, ambiguous: int, errors: list[Output], rule: str, named: list[str]) -> None:
    r = read(never, ambiguous, errors)
    assert (r["rule"], r["named"]) == (rule, named)


def test_short_pair_counts_and_withholds_holdout() -> None:
    a = merge({"s1", "s2", "s3", "s4", "h1"}, [("A", {"s1": Stored(C, True), "s2": Stored(C, True),
                                                      "s3": Stored(C, True), "s4": Stored(W, True),
                                                      "h1": Stored(C, True)})])
    b = merge({"s1", "s2", "s3", "s4", "s5", "h1"},
              [("B", {"s1": Stored(C, True), "s2": Stored(W, True), "s3": Stored(W, True), "s4": Stored(W, False),
                      "s5": Stored(C, True), "h1": Stored(W, True)})])
    lock = Lock(frozenset({"9"}), True)
    out = short_pair(a, b, lambda x: 9 if x == "h1" else 1, lock)
    assert out == {"n": 3, "a_correct": 3, "b_correct": 1, "a_only": 2, "b_only": 0, "mcnemar_two_sided_p": 0.5,
                   "holdout_withheld": 1, "not_sent": 1, "partial": False}
