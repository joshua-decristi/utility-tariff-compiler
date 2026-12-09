"""The scoped arms' report on invented roots: paired instances, the choice rules, errors by component and the
never-solved check, worked by hand; and the holdout plan the choice gives."""

from __future__ import annotations

import copy
import json
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from scripted_world import write_bench
from tariff_compiler import holdout, paths
from tariff_compiler.analysis import scoped_report
from tariff_compiler.bench.plan import GLM
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun import reasoning_plans as rp
from tariff_compiler.runs.preflight import RunRefused
from tariff_compiler.scoped import commands as scoped_commands
from tariff_compiler.scoped import plans
from test_frontier_report import _edit_items, _run
from test_oracle_report import _jsonl, _write
from test_scoped_plans import SPLIT_SHA, _desc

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
        if arm == "typed" and i == 5:  # right, with its first output unknown: left out of the first-output measures
            row |= {"first_status": None, "first_left_out": "context_from_retried_part"}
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
    cell = typed["cell"]
    assert (cell["left_out"]["first_output"], cell["first_accuracy"]["n"]) == (1, 29)
    assert [(cell[m]["k"], cell[m]["n"]) for m in ("error_detection", "false_flag")] == [(10, 10), (0, 19)]
    assert s["scopes"]["arms"]["typed"]["first_unknown"] == 1
    # P(short) = 30; the comparator right on 0-21, typed 0-19, fixed 0-21, the control 0-20
    pairs = {(p["a"], p["b"]): p for p in s["pairs"] if p["group"] == "short"}
    names = scoped_report.ARM_NAMES
    assert {k: pairs[k] for k in [(names["typed"], scoped_report.COMPARATOR_NAME), (names["fixed"], names["control"])]
            } == {
        (names["typed"], scoped_report.COMPARATOR_NAME): {
            "a": names["typed"], "b": scoped_report.COMPARATOR_NAME, "group": "short", "n": 30, "both_correct": 20,
            "a_only": 0, "b_only": 2, "difference_points": -6.6667, "mcnemar_one_sided_p": 1.0},
        (names["fixed"], names["control"]): {
            "a": names["fixed"], "b": names["control"], "group": "short", "n": 30, "both_correct": 21,
            "a_only": 1, "b_only": 0, "difference_points": 3.3333, "mcnemar_one_sided_p": 0.5}}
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


# --- the holdout plan: the best new arm from the scored subset runs ---------------------------------------------------
#
# The choice world above, plus 15 invented holdout instances (utility 2), each three pages; the existing workers'
# holdout records locate page 2 on the first eight and skip the locator (whole document) on the rest. No tune record
# exists for them, so their pages can only come from the holdout run.

K = [f"hold{i:02d}" for i in range(15)]
K_ROWS = {x: {"label": x, "eiaid": 2, "doc_sha256": f"dk{i}", "complexity": "flat", "approx_tokens": 300,
              "n_pages": 3, "utility": "Synthetic Power", "sector": "Residential", "name": f"Schedule {i}"}
          for i, x in enumerate(K)}
RESERVE = 0.0675


def _holdout_world(root: Path, **world: Any) -> plans.Sources:
    _world(root, **world)
    for rel in (plan_mod.PROMPT_PATH, plans.PROMPT):
        (root / rel).write_text((paths.ROOT / rel).read_text())
    template = prompt_mod.load_template(root / plan_mod.PROMPT_PATH)
    prompt = {"path": plan_mod.PROMPT_PATH, "sha256": plan_mod.sha256_file(root / plan_mod.PROMPT_PATH),
              "retry_overhead_tokens_est": prompt_mod.retry_overhead_tokens(template)}
    _write(root, plan_mod.PLAN_FILE, {"prompt": prompt, "versions": {"ir": "v0"}, "v5_source": {"table": "t"}})
    _write(root, holdout.HOLDOUT_FILE, {"version": holdout.VERSION, "holdout_utilities": ["2"]})
    rep = {"short": {"label": S[0]}, "long": {"label": L[0]}}
    for g in plans.GROUPS:
        p = json.loads((root / plans.COMPARATOR[g]).read_text())
        _write(root, plans.COMPARATOR[g], p | {"models": {GLM: rp.high(GLM)}, "price_overrides": rp.override_block(),
                                                "reasoning_effort": {"representative": rep}})
    for name in map(plans.rep_name, plans.ARMS):
        _write(root, plans.plan_file(name), {})
    for arm in plans.ARMS:
        p = json.loads((root / plans.plan_file(plans.subset_name(arm, "short"))).read_text())
        _write(root, plans.plan_file(plans.subset_name(arm, "short")), p | {"sizing": {"holdout_reserve_usd": RESERVE}})
    for i, x in enumerate(K):
        located = {"reason": "located", "pages": [2]} if i < 8 else {"reason": "locate_skipped:short_document"}
        _write(root, f"{plans.WORKERS_RUN['holdout']}/calls/{x}/{plans.WORKERS_RECORD}",
               {"outcome": {"located": located, "attempts": []}})
    # the bench the run opens on: the holdout instances, dev and through the dev check
    write_bench(root, {"sha256": SPLIT_SHA, "utilities": {"2": "dev"}, "instances": dict.fromkeys(K, "dev")},
                [r | {"status": "gtr"} for r in K_ROWS.values()])
    docs = {r["doc_sha256"]: [f"Synthetic rate book {x} page {n}" for n in (1, 2, 3)] for x, r in K_ROWS.items()}
    return plans.load_sources(root, SPLIT_SHA, K_ROWS, docs.__getitem__, _desc, K)


def _plan_holdout(root: Path, src: plans.Sources) -> tuple[dict[str, Any], dict[str, Any]]:
    out = scoped_commands.plan_holdout(root / "out", src)
    return out, json.loads((root / "out" / plans.plan_file(plans.HOLDOUT_NAME)).read_text())


def _refused(root: Path, src: plans.Sources) -> str:
    with pytest.raises(RunRefused) as e:
        scoped_commands.plan_holdout(root / "out", src)
    return e.value.reason


def test_the_holdout_plan_runs_the_best_new_arm_from_completed_subset_runs_only(tmp_path: Path) -> None:
    src = _holdout_world(root := tmp_path / "best")
    out, plan = _plan_holdout(root, src)
    assert (out["best_new"], plan["scoped"]["arm"], plan["kind"]) == ("model", "model", "holdout")  # 22/30, cheaper
    assert [i["label"] for i in plan["instances"]] == sorted(K, key=plan_mod.sha_order)
    assert {i["label"]: (i["pages"], i["page_source"]) for i in plan["instances"]} == {
        x: ([2], "located") if i < 8 else ([1, 2, 3], "whole_document") for i, x in enumerate(K)}
    assert plan["slice_usd"] == min(plan_mod.ceil_cents(plan["worst_case_usd"]["total"]), 1.50)
    assert (plan["holdout_reserve_usd"], plan["sizing"]["sized_usd"]) == (0, RESERVE)
    assert plans.validate_scoped_plan(plan, root, SPLIT_SHA) == []
    tune = copy.deepcopy(plan)
    tune["instances"][0]["eiaid"] = 1
    assert "holdout_side_wrong" in plans.validate_scoped_plan(tune, root, SPLIT_SHA)
    short = copy.deepcopy(plan)  # one dev holdout instance left out
    del short["instances"][-1]
    assert "instances_not_the_rule's" in plans.validate_scoped_plan(short, root, SPLIT_SHA)

    # model's short plan written but never started (the sequence ended): not run, left out; fixed beats typed
    src = _holdout_world(root := tmp_path / "unstarted")
    for f in ("run_marker.json", "score.json"):
        (root / "runs/scoped-model-short" / f).unlink()
    assert _plan_holdout(root, src)[0]["best_new"] == "fixed"
    # model's short run scored but left partial, with the most correct on its sent jobs: printed as left out
    src = _holdout_world(root := tmp_path / "partial", status={"model": "started"})
    out, plan = _plan_holdout(root, src)
    assert (out["best_new"], plan["scoped"]["arm"]) == ("fixed", "fixed")
    assert out["left_out"] == [{"name": "scoped-model-short", "status": "started (partial)"}]
    # a run with a marker and no score
    src = _holdout_world(root := tmp_path / "unscored")
    (root / "runs/scoped-control-short/score.json").unlink()
    assert _refused(root, src) == "subset_not_scored"
    # no new arm's short run completed
    src = _holdout_world(root := tmp_path / "none", status={"model": "started"})
    for arm in ("typed", "fixed"):
        _write(root, f"runs/scoped-{arm}-short/run_marker.json", {"status": "started"})
    assert _refused(root, src) == "no_best_new"
