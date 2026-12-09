"""The energy-spec arm's report on invented rows and roots: the pre-stated expansion rule and resolver trigger, and
the paired rows, energy correct, regressions and gains, failure classes with and without a flag, the page with
neither label nor document hash, and the page before any stage is scored. Every expected value is worked by hand."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tariff_compiler.analysis import spec_report
from tariff_compiler.bench.plan import GLM
from tariff_compiler.energy_spec import plans
from tariff_compiler.runs.preflight import RunRefused
from test_frontier_report import _run
from test_oracle_report import _jsonl, _write

# --- the expansion rule and the resolver trigger ----------------------------------------------------------------------

NS = [f"ns{i}" for i in range(8)]  # documents 1 (0-3) and 5 (4-7)
AS = [f"as{i}" for i in range(4)]  # documents 6 (0, 1) and 7 (2, 3)


def _stage1(correct_ns: dict[int, bool], as_wrong: int = 0, matched_on_row10: int = 1, last: int = 5
            ) -> list[dict[str, Any]]:
    """12 scored stage-1 rows. Key facts: 2 on each of the first 11 rows, ``last`` (5: 27 in all) on the last, which
    has no final spec. Matched by the final spec: rows 0-9 both (20) and ``matched_on_row10`` on row 10."""
    rows = []
    for i, x in enumerate(NS + AS):
        doc = (1 if i < 4 else 5) if i < 8 else (6 if i < 10 else 7)
        right = correct_ns.get(i, False) if i < 8 else i - 8 >= as_wrong
        matched = 2 if i < 10 else matched_on_row10
        rows.append({"label": x, "document": doc, "status": "correct" if right else "incorrect",
                     "facts_b2": {"key_facts": last if i == 11 else 2},
                     "facts_final_spec": None if i == 11 else {"key_facts": 2, "matched_key": matched,
                                                               "cand_facts": 2, "matched_cand": matched}})
    return rows


def _expand(rows: list[dict[str, Any]], status: str = spec_report.COMPLETED) -> dict[str, Any]:
    return spec_report.expansion_of(status, rows, set(NS), set(AS))


def test_the_expansion_rule_needs_two_documents_no_always_solved_regression_or_eighty_percent_recall() -> None:
    # (a): one never-solved solve in document 1 and one in document 5, no always-solved wrong; recall 21/27 (77.8%)
    e = _expand(_stage1({0: True, 4: True}))
    assert (e["expand"], e["clause"], e["ns_by_document"], e["control_queued"]) == (True, "a", {"1": 1, "5": 1}, True)
    assert (e["recall_k"], e["recall_n"]) == (21, 27)  # the spec-less row's 5 key facts count, unmatched
    assert spec_report.CONTROL_LINE in "\n".join(spec_report.expansion_lines(e))
    # two solves in one document: correlated, not counted
    assert _expand(_stage1({0: True, 1: True}))["expand"] is False
    # an always-solved instance wrong
    assert _expand(_stage1({0: True, 4: True}, as_wrong=1))["expand"] is False
    # (b) alone at 22/27 (81.5%): expand, and no control is queued
    e = _expand(_stage1({0: True, 1: True}, matched_on_row10=2))
    assert (e["expand"], e["clause"], e["control_queued"]) == (True, "b", False)
    assert spec_report.CONTROL_LINE not in "\n".join(spec_report.expansion_lines(e))
    assert _expand(_stage1({}, matched_on_row10=0, last=3))["clause"] == "b"  # 20/25: exactly 80%
    # a stage-1 run that did not complete
    e = _expand(_stage1({0: True, 4: True}, matched_on_row10=2), spec_report.PARTIAL)
    assert (e["expand"], e["clause"]) == (False, "stage 1 did not complete")


def test_the_resolver_fires_on_three_untranslatable_specs_and_never_on_refusals() -> None:
    spec: dict[str, Any] = {"refusals": {}}
    held = [{"untranslatable": 1, "spec_final": spec} for _ in range(3)]
    assert spec_report.resolver(held)["fired"] is True
    refused = [{"untranslatable": 0, "spec_final": {"refusals": {"cells_uncovered": 4}}} for _ in range(3)]
    r = spec_report.resolver(held[:2] + refused)
    assert (r["fired"], r["holding_untranslatable"], r["refused"]) == (False, 2, 3)


# --- the summary on an invented root ----------------------------------------------------------------------------------
#
# Population lab0-lab5; documents d-one (lab0-2) and d-two (lab3-5). Categories (injected): lab0, lab1, lab3
# never-solved (other), lab2, lab4 always-solved, lab5 other. Stage 1 holds all six. Outcomes:
#
#   label  A        B        C               C/fb       C's job
#   lab0   wrong    wrong    correct         correct    sent
#   lab1   wrong    correct  incorrect       incorrect  sent
#   lab2   correct  correct  incorrect       correct    sent (energy right: A's other components)
#   lab3   wrong    wrong    compile_failed  incorrect  cut by the run's stop
#   lab4   correct  correct  correct         correct    sent
#   lab5   correct  correct  correct         correct    not sent
#
# P = lab0, lab1, lab2, lab4.

X = [f"lab{i}" for i in range(6)]
DOC = {x: "d-one" if i < 3 else "d-two" for i, x in enumerate(X)}
CATS = {"lab0": "never_solved_other", "lab1": "never_solved_other", "lab2": "always_solved",
        "lab3": "never_solved_other", "lab4": "always_solved", "lab5": "other"}
A_RIGHT = {"lab0": False, "lab1": False, "lab2": True, "lab3": False, "lab4": True, "lab5": True}
B_RIGHT = {"lab0": False, "lab1": True, "lab2": True, "lab3": False, "lab4": True, "lab5": True}
C_STATUS = {"lab0": "correct", "lab1": "incorrect", "lab2": "incorrect", "lab3": "compile_failed",
            "lab4": "correct", "lab5": "correct"}
C_ENERGY = {"lab0": True, "lab1": False, "lab2": True, "lab3": False, "lab4": True, "lab5": True}
LOCATION = {"lab1": {"class": "extraction", "sub_kind": None, "flags": ["translator_refused"]},
            "lab2": {"class": "composition_execution", "sub_kind": "other_components", "flags": []},
            "lab3": {"class": "no_spec", "sub_kind": None, "flags": []}}
ATTEMPT = {"index": 0, "status": "ok", "cache_key": None, "prompt_tokens": 1000, "completion_tokens": 100,
           "finish_reason": "stop", "charged_usd": 0.0}
COUNTS = {"population": {"never_solved_energy": 0, "never_solved_other": 3, "always_solved": 2, "other": 1},
          "stage": {"never_solved_energy": 0, "never_solved_other": 3, "always_solved": 2, "other": 1}}
SPEC_COUNTS = {"items": dict.fromkeys(("seasons", "periods", "tiers", "rates", "exceptions", "cross_references",
                                       "ambiguities"), 0), "codes": {}, "passes": True, "refusals": {}, "counts": {},
               "untranslatable": 0}
FACTS = {"key_facts": 1, "matched_key": 1, "cand_facts": 1, "matched_cand": 1}


def _f(key: int, mk: int, cand: int, mc: int) -> dict[str, int]:
    return {"key_facts": key, "matched_key": mk, "cand_facts": cand, "matched_cand": mc}


# P's fact counts (key facts 4, 3, 2, 5 = 14): first spec, final spec, A, C, then value recall of the spec, A and C.
# lab1 has no first spec and lab2 no final spec: their key facts count, unmatched.
P_FACTS = {"lab0": (_f(4, 2, 3, 2), _f(4, 4, 5, 4), _f(4, 1, 2, 1), _f(4, 3, 4, 3), [3, 4], [1, 4], [2, 4]),
           "lab1": (None, _f(3, 1, 4, 2), _f(3, 3, 3, 3), _f(3, 2, 3, 2), [2, 3], [3, 3], [1, 3]),
           "lab2": (_f(2, 1, 1, 1), None, _f(2, 0, 1, 0), _f(2, 2, 2, 2), None, [0, 2], [2, 2]),
           "lab4": (_f(5, 5, 6, 5), _f(5, 4, 7, 6), _f(5, 5, 5, 5), _f(5, 4, 5, 4), [5, 5], [4, 5], [4, 5])}


def _plan_run(root: Path, kind: str, labels: list[str], **extra: Any) -> str:
    name = plans.NAMES[kind]
    run = plans.run_dir(name)
    _write(root, plans.plan_file(name), {"name": name, "run_dir": run, "kind": kind,
                                         "instances": [{"label": x} for x in labels], **extra})
    for x in labels:
        _write(root, f"{run}/calls/{x}/{plans.RECORD}", {"label": x, "attempts": [ATTEMPT], "calls": []})
    _write(root, f"{run}/run_marker.json", {"status": "completed"})
    _write(root, f"{run}/score.json", {"replay_mismatches": 0, "cache_misses": 0, "cut_by_stop": 0})
    _jsonl(root, f"{run}/items.jsonl", [])
    return run


def _c_row(x: str) -> dict[str, Any]:
    status = C_STATUS[x]
    row = {"label": x, "eiaid": 1, "group": "long", "stage": "stage1", "document": 1 if DOC[x] == "d-one" else 2,
           "status": status, "first_status": status, "fb_status": "correct" if x != "lab1" else "incorrect",
           "b2_status": "correct" if A_RIGHT[x] else "incorrect", "flagged": status != "correct",
           "energy_correct": {"spec": C_ENERGY[x], "fb": True, "b2": A_RIGHT[x]},
           "own_usd": 0.001, "b2_usd": 0.0005, "completion_tokens": 100, "sent": x not in ("lab3", "lab5"),
           "cut_by_stop": x == "lab3", "spec_first": SPEC_COUNTS, "spec_final": SPEC_COUNTS, "untranslatable": 0,
           "compose_refused": None, "prices_summed": 0}
    keys = ("facts_first_spec", "facts_final_spec", "facts_b2", "facts_arm", "value_recall_spec", "value_recall_b2",
            "value_recall_arm")
    row |= dict(zip(keys, P_FACTS.get(x, (FACTS, FACTS, FACTS, FACTS, [1, 1], [1, 1], [1, 1])), strict=True))
    if x in LOCATION:
        row["location"] = LOCATION[x]
    return row


def _world(root: Path, *, stage1: bool = True) -> None:
    _write(root, plans.COMPARATOR, {"instances": [{"label": x, "eiaid": 1, "doc_sha256": DOC[x], "n_pages": 3}
                                                  for x in X]})
    _run(root, "runs/reasoning-high-glm-long", GLM, A_RIGHT)
    _write(root, "prereg/scoped-model-long-plan.json", {
        "name": "scoped-model-long", "run_dir": "runs/scoped-model-long", "instances": [{"label": x} for x in X]})
    for x in X:
        _write(root, f"runs/scoped-model-long/calls/{x}/model.json", {
            "label": x, "planner": None, "control": [], "subtasks": [{"attempts": [ATTEMPT]}],
            "calls": [{"status": "ok", "cache_key": None, "error": ""}]})
    _jsonl(root, "runs/scoped-model-long/items.jsonl", [
        {"label": x, "eiaid": 1, "group": "long", "status": "correct" if B_RIGHT[x] else "incorrect",
         "components": [] if B_RIGHT[x] else ["energy"], "first_status": None, "flagged": False, "own_usd": 0.002,
         "locator_usd": 0.0} for x in X])
    _write(root, "runs/scoped-model-long/run_marker.json", {"status": "completed"})
    _write(root, "runs/scoped-model-long/score.json", {})
    _plan_run(root, "representative", ["lab4"])
    if stage1:
        run = _plan_run(root, "stage1", X, category_counts=COUNTS)
        _jsonl(root, f"{run}/items.jsonl", [_c_row(x) for x in X])


def _summary(root: Path) -> dict[str, Any]:
    keys = spec_report.KeyInputs(dict.fromkeys(X), {x: ["page"] for x in X}, dict.fromkeys(X))
    return spec_report.summarize(root, categories=lambda _: dict(CATS), key_inputs=lambda *_: keys)


def _row(s: dict[str, Any], split: str, row: str) -> dict[str, Any]:
    return next(r for r in s["accuracy"][split] if r["name"] == spec_report.ROW_NAMES[row])


def test_paired_rows_energy_correct_regressions_and_gains_with_no_label_on_the_page(tmp_path: Path) -> None:
    _world(tmp_path)
    s = _summary(tmp_path)
    assert (s["paired_n"], s["cut_by_stop"]) == (4, 1)  # lab5 unsent, lab3 cut
    a, b, c, fb = (_row(s, "all", r) for r in ("a", "b", "c", "fb"))
    assert [(r["correct"]["k"], r["energy_correct"]["k"]) for r in (a, b, c, fb)] == [(2, 2), (3, 3), (2, 3), (3, 4)]
    assert (c["regressions"], c["gains"], c["mcnemar_one_sided_p"]) == (1, 1, 0.75)  # lab2 lost, lab0 gained
    assert (b["regressions"], b["gains"]) == (0, 1)
    assert (c["usd_per_instance"], c["usd_per_correct"]) == (pytest.approx(0.0015), pytest.approx(0.003))
    ns = _row(s, "never_solved", "c")
    assert (ns["n"], ns["correct"]["k"]) == (2, 1)
    classes = s["location"]["classes"]
    assert classes["extraction"]["translator_refused"] == {"with": 1, "without": 0}
    assert classes["composition_execution"]["translator_refused"] == {"with": 0, "without": 1}
    assert classes["no_spec"]["n"] == 0  # lab3 is not paired

    def kn(r: dict[str, Any]) -> tuple[int, int]:
        return r["k"], r["n"]

    def block(b: dict[str, Any]) -> list[tuple[int, int]]:
        v = b["value_recall"]
        return [kn(b["first_spec"]["recall"]), kn(b["first_spec"]["precision"]), kn(b["final_spec"]["recall"]),
                kn(b["final_spec"]["precision"]), kn(b["b2_recall"]), kn(b["arm_recall"]), kn(v["spec"]),
                kn(v["b2"]), kn(v["arm"])]

    # all of P (key facts 14): first 2+1+5 / 14, precision 2+1+5 / 3+1+6; final 4+1+4 / 14, precision 4+2+6 / 5+4+7;
    # A 1+3+0+5, C 3+2+2+4; value recall over A's key values 4+3+2+5: spec 3+2+5, A 1+3+0+4, C 2+1+2+4
    f = s["spec_facts"]
    assert block(f["all"]) == [(8, 14), (8, 10), (9, 14), (12, 16), (9, 14), (11, 14), (10, 14), (8, 14), (9, 14)]
    # d-one (lab0-2, key facts 9) is document 2: documents are numbered by their first label in sha256 order
    assert block(f["by_document"]["2"]) == [(3, 9), (3, 4), (5, 9), (6, 9), (4, 9), (7, 9), (5, 9), (4, 9), (5, 9)]
    text = json.dumps(s) + spec_report.render(s)
    assert not [x for x in [*X, "d-one", "d-two"] if x in text]


def test_a_stage_plan_whose_counts_differ_from_the_recomputed_categories_is_refused(tmp_path: Path) -> None:
    _world(tmp_path)
    path = tmp_path / plans.plan_file(plans.NAMES["stage1"])
    plan = json.loads(path.read_text())
    plan["category_counts"]["stage"] = {**COUNTS["stage"], "other": 0, "always_solved": 3}
    path.write_text(json.dumps(plan))
    with pytest.raises(RunRefused) as e:
        _summary(tmp_path)
    assert e.value.reason == "category_counts_differ"


def test_before_any_stage_is_scored_only_the_planned_stage_one_and_money_are_shown(tmp_path: Path) -> None:
    _world(tmp_path, stage1=False)
    s = _summary(tmp_path)
    assert all(s[k] is None for k in ("scorecard", "accuracy", "spec_facts", "location", "checks", "translation"))
    assert (s["empty"], s["paired_n"]) == (spec_report.C_NOT_RUN, 0)
    (planned,) = s["stages"]
    # the planned stage 1 draws every never-solved (3) and always-solved (2) instance
    assert (planned["source"], planned["paired_n"]) == ("planned, C not run", 0)
    assert planned["counts"] == {"never_solved_energy": 0, "never_solved_other": 3, "always_solved": 2, "other": 0}
    assert s["expansion"]["clause"] == "not evaluated (stage 1 not run)"
    # the representative's one ok call: (1000 x 0.0399 + 100 x 0.0815) / 1e6, to six places
    assert [(x["name"], x["list_usd"]) for x in s["money"]["spend"]] == [("energy-spec-rep", 0.000048)]
    page = spec_report.render(s)
    assert page.count(f"— ({spec_report.C_NOT_RUN})") == 6
    assert "not evaluated (stage 1 not run)" in page and "$0.000048" in page
