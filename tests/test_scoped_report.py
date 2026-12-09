"""The scoped arms' report on invented roots: paired instances, the choice rules, errors by component and the
never-solved check, worked by hand."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from tariff_compiler.analysis import scoped_report
from tariff_compiler.bench.plan import GLM
from tariff_compiler.devrun import reasoning_plans as rp
from tariff_compiler.runs.preflight import RunRefused
from test_frontier_report import _edit_items, _run
from test_oracle_report import _jsonl, _write

S = [f"lbl{i:02d}x" for i in range(32)]  # short: 0-29 paired; 30 unsent by the comparator; 31 cut in typed
L = [f"lng{i:02d}x" for i in range(4)]  # long: comparator only; 0 and 1 never solved
COMPARATOR_USD = 0.000040715  # one ok call of 1000 prompt and 10 completion tokens at the plans' price
OK = {"status": "ok", "cache_key": None, "error": ""}
# typed's wrong outputs (20-29), hand-assigned: (status, primary, components, sibling match)
TYPED_WRONG = {
    20: ("incorrect", "wrong_value", ["energy"], False), 21: ("incorrect", "wrong_value", ["energy"], False),
    22: ("incorrect", "wrong_period", ["energy"], False), 23: ("incorrect", "wrong_season", ["energy"], False),
    24: ("incorrect", "wrong_value", ["energy", "fixed_monthly"], False),
    25: ("incorrect", "wrong_value", ["energy", "fixed_monthly"], False),
    26: ("incorrect", "wrong_value", ["demand_flat"], True), 27: ("incorrect", "convention_mismatch", [], False),
    28: ("compile_failed", "compile_failed", [], None), 29: ("compile_failed", "compile_failed", [], None),
}
CORRECT = {"typed": 20, "fixed": 22, "model": 22, "control": 21}  # of the 30 paired short instances


def _wrong(status: str, primary: str, components: list[str], sibling: bool | None) -> dict[str, Any]:
    return {"status": status, "reason": "no_component" if status == "compile_failed" else None, "primary": primary,
            "codes": [primary], "components": components, "sibling_match": sibling}


def _scoped(root: Path, arm: str, own_usd: float, status: str = "completed", free: Collection[str] = ()) -> None:
    name = f"scoped-{arm}-short"
    run = f"runs/{name}"
    _write(root, f"prereg/{name}-plan.json", {
        "name": name, "run_dir": run, "kind": "subset", "scoped": {"arm": arm, "group": "short"},
        "instances": [{"label": x, "pages": [1, 2], "free": x in free} for x in S]})
    rows = []
    for i, x in enumerate(S):
        right = i < CORRECT[arm]
        typed_wrong = arm == "typed" and i in TYPED_WRONG
        wrong = TYPED_WRONG[i] if typed_wrong else ("incorrect", "wrong_value", ["energy"], False)
        row = {"label": x, "eiaid": 1, "group": "short", "first_status": "correct" if right else "incorrect",
               "flagged": not right, "own_usd": own_usd, "locator_usd": 0.0, "retries_by_kind": {},
               "parts_missing": [], "cap_refused": 0, "calendar_hour_retries": 0,
               "coverage_retries_outside_calendar": 0, "first_left_out": None,
               "decomposition": {"fallback": None, "subtasks": [{"kinds": ["energy"], "pages": 2}]},
               # what the scorer wrote; the report derives sent and cut from the record's calls instead
               "sent": True, "cut_by_stop": False}
        row |= {"status": "correct", "reason": None} if right else _wrong(*wrong)
        rows.append(row)
        calls = [OK]
        if arm == "typed" and i == 31:  # answered, then cut by the slice
            calls = [OK, {"status": "refused", "cache_key": None, "error": "SliceExhausted: slice"}]
        if arm == "fixed" and i == 29:  # its own cap: still sent
            calls = [OK, {"status": "refused", "cache_key": None, "error": "InstanceCapExceeded: cap"}]
        if arm == "fixed" and i == 28:  # a failed call: still sent
            calls = [OK, {"status": "failed", "cache_key": None, "error": "transport:ReadTimeout"}]
        _write(root, f"{run}/calls/{x}/{arm}.json", {
            "label": x, "arm": arm, "planner": None, "control": [], "calls": calls,
            "subtasks": [{"attempts": [{"status": "ok", "cached": False, "prompt_tokens": 1000,
                                        "completion_tokens": 10, "charged_usd": 0.0}]}]})
    _jsonl(root, f"{run}/items.jsonl", rows)
    _write(root, f"{run}/score.json", {"replay_mismatches": 0, "cache_misses": 0, "cut_by_stop": 0})
    _write(root, f"{run}/run_marker.json", {"status": status})


def _world(root: Path, *, model_usd: float = 0.00003, status: Mapping[str, str] | None = None, never_n: int = 2,
           free_control: Collection[str] = ()) -> None:
    """``status``: the run marker's status of ``model`` (its short run) or ``comparator`` (default completed)."""
    status = status or {}
    for g, labels in (("short", S), ("long", L)):
        _write(root, rp.plan_file(rp.subset_name(GLM, g)), {
            "instances": [{"label": x, "eiaid": 1, "n_pages": 3} for x in labels],
            "prompt": {"path": "prereg/m3-ir-prompt.md", "sha256": "ab"}})
    short = rp.run_dir(rp.subset_name(GLM, "short"))
    _run(root, short, GLM, {x: i < 22 or i >= 30 for i, x in enumerate(S)})
    _edit_items(root, short, S[30], {"attempt_status": ["not_sent"]})
    _write(root, f"{short}/run_marker.json", {"status": status.get("comparator", "completed")})
    _run(root, rp.run_dir(rp.subset_name(GLM, "long")), GLM, {x: i >= 2 for i, x in enumerate(L)})
    for arm in ("typed", "fixed", "control"):
        _scoped(root, arm, COMPARATOR_USD, free=free_control if arm == "control" else ())
    _scoped(root, "model", model_usd, status.get("model", "completed"))
    _jsonl(root, "runs/workers-tune/items.jsonl", [
        {"label": x, "eiaid": 1, "group": "short", "status": "correct" if i < 21 else "incorrect",
         "hard_fail": False, "by_worker": {"compile": {"usd": 0.00001}}, "repaired": False, "decision": "accept",
         "critiques": [], "status_before_repair": None} for i, x in enumerate(S[:30])])
    _write(root, "runs/workers-tune/run_marker.json", {"status": "completed"})
    _write(root, scoped_report.LONG_FAILURES_SUMMARY, {"never_solved": {"n": never_n}})


class Rescore:
    """Re-derives the comparator's wrong outputs: each an energy price, recording the labels asked for."""

    def __init__(self) -> None:
        self.asked: set[str] = set()

    def __call__(self, plan: Mapping[str, Any], sources: Sequence[tuple[str, str, Collection[str]]]
                 ) -> dict[tuple[str, str, str], dict[str, Any]]:
        out = {}
        for run, model, labels in sources:
            self.asked |= set(labels)
            out |= {(run, model, x): _wrong("incorrect", "wrong_value", ["energy"], False) for x in labels}
        return out


def _summary(root: Path, rescore: Rescore | None = None) -> dict[str, Any]:
    return scoped_report.summarize(root, rescore or Rescore(), lambda _: {L[0], L[1]})


def _row(s: Mapping[str, Any], table: str, name: str) -> dict[str, Any]:
    return next(r for r in s["tables"][table] if r["name"] == name)


def test_pairing_and_the_choice_rules(tmp_path: Path) -> None:
    _world(tmp_path)
    s = _summary(tmp_path)
    # 30: unsent by the comparator; 31: typed's job answered and was then cut by the slice. Fixed's own-cap refusal
    # (29) and failed call (28) keep their instances.
    assert s["paired_n"] == {"short": 30, "long": 4}
    typed = _row(s, "short", scoped_report.ARM_NAMES["typed"])
    assert (typed["cell"]["n"], typed["cut_by_stop"]) == (30, 1)
    assert _row(s, "short", scoped_report.ARM_NAMES["fixed"])["cut_by_stop"] == 0
    assert [(c["arm"], c["correct"]) for c in s["best_new"]["candidates"]] == [("typed", 20), ("fixed", 22),
                                                                               ("model", 22)]
    assert (s["best_new"]["arm"], s["best_new"]["q_n"], s["best_new"]["groups"]) == ("model", 30, ["short"])
    # equal $: the arm order decides
    _world(root := tmp_path / "equal", model_usd=COMPARATOR_USD)
    s = _summary(root)
    assert s["best_new"]["arm"] == "fixed"
    # the comparator and the best new arm both 22/30 at equal $: the comparator
    assert (s["best_arm"]["arm"], [c["correct"] for c in s["best_arm"]["candidates"]]) == ("comparator",
                                                                                         [22, 21, 22])
    # a partial model run is scored and shown, never chosen
    _world(root := tmp_path / "partial", status={"model": "started"})
    s = _summary(root)
    assert s["best_new"]["arm"] == "fixed"
    assert s["best_new"]["left_out"] == [{"name": "scoped-model-short", "status": "started (partial)"}]
    assert _row(s, "short", scoped_report.ARM_NAMES["model"])["cell"]["final_accuracy"]["k"] == 22
    # the comparator's run did not complete: left out of the best-arm choice, the existing workers (21) lose
    _world(root := tmp_path / "comparator", model_usd=COMPARATOR_USD, status={"comparator": "started"})
    s = _summary(root)
    assert s["best_arm"]["arm"] == "fixed"
    assert s["best_arm"]["left_out"] == [{"arm": "comparator", "reason": scoped_report.NOT_COMPLETED,
                                          "runs": [{"run": "runs/reasoning-high-glm-short",
                                                    "status": "started (partial)"}]}]
    # a free control job (the comparator's own request) scored differently: refused
    _world(root := tmp_path / "free", free_control=[S[21]])
    with pytest.raises(RunRefused) as e:
        _summary(root)
    assert e.value.reason == "control_differs_on_identical_request"


def test_errors_by_component_and_no_label_on_the_page(tmp_path: Path) -> None:
    _world(tmp_path)
    rescore = Rescore()
    s = _summary(tmp_path, rescore)
    assert rescore.asked == {*S[22:30], L[0], L[1]}  # only the comparator's wrong outputs on P(g)
    by = {r["name"]: r for r in s["errors"]["short"]}
    typed = by[scoped_report.ARM_NAMES["typed"]]
    assert typed["wrong"] == 10
    assert {k: v["k"] for k, v in typed["components"].items()} == {
        "energy": 4, "demand_flat": 1, "several": 2, "no_difference": 1, "no_program": 2}
    assert typed["energy_primary"] == {"wrong_season": 1, "wrong_period": 1, "wrong_value": 2}
    assert typed["primary"] == {"compile_failed": 2, "convention_mismatch": 1, "wrong_season": 1,
                                "wrong_period": 1, "wrong_value": 5}
    assert typed["sibling_match"] == {"k": 1, "n": 8}
    comp = by[scoped_report.COMPARATOR_NAME]
    assert (comp["wrong"], comp["components"]["energy"]["k"]) == (8, 8)
    never = {r["name"]: r for r in s["never_solved"]["rows"]}
    assert (s["never_solved"]["paired_n"], never[scoped_report.COMPARATOR_NAME]["correct"]) == (2, 0)
    assert never[scoped_report.COMPARATOR_NAME]["components"] == {"energy": 2}
    text = json.dumps(s) + scoped_report.render(s)
    assert not [x for x in [*S, *L] if x in text]


def test_never_solved_must_match_the_diagnosis(tmp_path: Path) -> None:
    _world(tmp_path, never_n=19)
    with pytest.raises(RunRefused) as e:
        _summary(tmp_path)
    assert e.value.reason == "never_solved_differs"
