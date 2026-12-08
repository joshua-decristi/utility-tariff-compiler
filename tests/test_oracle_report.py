"""The oracle diagnostic's report: the decision rule worked by hand, and the report on an invented root."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tariff_compiler.analysis import commands, oracle_report
from tariff_compiler.analysis.oracle_report import Paired, Row, condition_pairs, decide
from tariff_compiler.bench.plan import DEEPSEEK, GLM
from tariff_compiler.retrieval import oracle
from tariff_compiler.runs.preflight import ORACLE_LABEL


def _p(n: int, a: int, b: int, a_only: int = 0, b_only: int = 0) -> Paired:
    return Paired(n, a, b, a_only, b_only)


VALUE_A = {GLM: _p(10, 7, 5, 2, 0), DEEPSEEK: _p(10, 5, 4, 1, 0)}  # +20 and +10 points: mean 15
NONE = {GLM: None, DEEPSEEK: None}
YES_A = ("Context limits accuracy: on the long tune instances (dev), the value pages oracle beats BM25 k = 5 by 15.0 "
         "points averaged over GLM and DeepSeek, both differences positive.")
NO = "The answer key's pages do not lift accuracy over BM25."
NOT_COMPARED = " The region oracle was not compared with GLM's whole document."


def _decide(value: Any, region: Any = NONE, whole: Paired | None = None, partial: bool = False) -> dict[str, Any]:
    return decide({"value_pages": value, "region": region}, whole, partial=partial)


def test_decide_by_hand() -> None:
    # (a) +20 and +10: mean 15, both positive
    d = _decide(VALUE_A)
    assert (d["evaluated"], d["yes"], d["better"]) == (True, True, "value_pages")
    v = d["conditions"]["value_pages"]
    assert v["mean_difference_points"] == 15.0 and v["paired_n"] == 10
    assert [v["by_model"][m]["difference_points"] for m in (GLM, DEEPSEEK)] == [20.0, 10.0]
    assert d["sentence"] == YES_A
    # (b) +25 and 0: mean 12.5, not both positive
    d = _decide({GLM: _p(20, 10, 5), DEEPSEEK: _p(20, 6, 6)})
    assert (d["yes"], d["conditions"]["value_pages"]["mean_difference_points"]) == (False, 12.5)
    # (c) +10 and +9 on 100: mean 9.5
    d = _decide({GLM: _p(100, 60, 50), DEEPSEEK: _p(100, 59, 50)})
    assert (d["yes"], d["conditions"]["value_pages"]["mean_difference_points"]) == (False, 9.5)
    # (d) +3.33 and +16.67 on 30: mean exactly 10 (9.999999999999998 in floats)
    d = _decide({GLM: _p(30, 1, 0), DEEPSEEK: _p(30, 7, 2)})
    assert d["yes"] is True and "by 10.0 points" in d["sentence"]
    # (e) region mean 15 ties value pages' 15: value pages
    d = _decide(VALUE_A, {GLM: _p(10, 6, 5), DEEPSEEK: _p(10, 7, 5)})
    assert d["conditions"]["region"]["mean_difference_points"] == 15.0 and d["better"] == "value_pages"
    # (f) region DeepSeek not scored: region not eligible, even when its GLM difference is the larger
    d = _decide(VALUE_A, {GLM: _p(10, 10, 5), DEEPSEEK: None})
    assert d["conditions"]["region"]["eligible"] is False and d["better"] == "value_pages"
    # (g) neither condition has both models
    d = _decide({GLM: _p(10, 7, 5), DEEPSEEK: None}, {GLM: _p(10, 7, 5), DEEPSEEK: None})
    assert (d["evaluated"], d["reason"]) == (False, "no condition has both models scored")
    assert d["sentence"] == "The decision rule was not evaluated: no condition has both models scored."
    assert _decide(NONE)["reason"] == "the oracle runs have not run"


def test_no_wording_against_the_whole_document_and_partial() -> None:
    no = {GLM: _p(10, 5, 5), DEEPSEEK: _p(10, 5, 5)}
    d = _decide(no, whole=_p(10, 6, 6))  # (h) region equal to the whole document fails to beat it
    assert (d["sentence"], d["context_not_the_limit"]) == (NO + " Context is not the limit.", True)
    d = _decide(no, whole=_p(10, 7, 6, 1, 0))
    assert (d["sentence"], d["context_not_the_limit"]) == (NO, False)
    d = _decide(no)
    assert (d["sentence"], d["context_not_the_limit"]) == (NO + NOT_COMPARED, None)
    assert _decide(no, partial=True)["sentence"] == \
        "The answer key's pages do not lift accuracy over BM25 (partial run)." + NOT_COMPARED
    assert _decide(VALUE_A, partial=True)["sentence"] == YES_A[:-1] + "; partial run."
    # (i) one-sided exact McNemar: 3 oracle-only, 0 BM25-only
    d = _decide({GLM: _p(10, 3, 0, 3, 0), DEEPSEEK: _p(10, 5, 4, 1, 0)})
    assert d["conditions"]["value_pages"]["by_model"][GLM]["mcnemar_one_sided_p"] == 0.125


def test_condition_pairs_leave_out_a_job_not_sent() -> None:
    # (j) three population labels; label c's GLM oracle job was not sent (a stopped run)
    right, wrong = Row(True, True), Row(False, True)
    oracle_rows = {GLM: {"a": right, "b": right, "c": Row(False, False)},
                   DEEPSEEK: {"a": right, "b": wrong, "c": right}}
    bm25 = {GLM: {"a": wrong, "b": right, "c": right, "x": right}, DEEPSEEK: {"a": wrong, "b": wrong, "c": wrong}}
    pairs, left = condition_pairs(oracle_rows, bm25, {"a", "b", "c"})
    assert left == 1
    assert pairs == {GLM: Paired(2, 2, 1, 1, 0), DEEPSEEK: Paired(2, 1, 0, 1, 0)}
    pairs, _ = condition_pairs({GLM: oracle_rows[GLM], DEEPSEEK: {}}, bm25, {"a", "b", "c"})
    assert pairs[DEEPSEEK] is None


# --- the report on an invented root -----------------------------------------------------------------------------------

LONG, OUTSIDE, SHORT = ["lab-long-1", "lab-long-2", "lab-long-3"], "lab-long-x", ["lab-short-1", "lab-short-2"]
LONG_TOKENS, SHORT_TOKENS = 30000, 5000


def _write(root: Path, rel: str, data: Any) -> None:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text(json.dumps(data))


def _jsonl(root: Path, rel: str, rows: list[dict[str, Any]]) -> None:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text("".join(json.dumps(r) + "\n" for r in rows))


def _single_call_run(root: Path, run: str, model: str, correct: dict[str, bool],
                     prompts: dict[str, list[tuple[int, str]]] | None = None) -> None:
    """B1 and B2 rows of ``model`` (B2 final as ``correct``, attempt 0 ok) and a call record per label: attempts of
    (prompt tokens, status), default one ok attempt of 1000 tokens."""
    rows = [{"label": lab, "eiaid": 1, "model": model, "baseline": b, "status": "correct" if ok else "incorrect",
             "hard_fail": False, "attempts": 1, "attempt_status": ["ok"]}
            for lab, ok in correct.items() for b in ("B1", "B2")]
    old = (root / run / "items.jsonl").read_text() if (root / run / "items.jsonl").exists() else ""
    _jsonl(root, f"{run}/items.jsonl", [json.loads(x) for x in old.splitlines()] + rows)
    for lab in correct:
        atts = [{"index": i, "status": st, "prompt_tokens": t, "completion_tokens": 10}
                for i, (t, st) in enumerate((prompts or {}).get(lab, [(1000, "ok")]))]
        _write(root, f"{run}/calls/{lab}/{model.replace('/', '_')}.json",
               {"label": lab, "model": model, "sample_index": 0, "attempts": atts})


def _inst(lab: str, tokens: int) -> dict[str, Any]:
    return {"label": lab, "eiaid": 1, "approx_tokens": tokens, "n_pages": 10}


def _oracle_plans(root: Path) -> None:
    population = {g: {"rule": f"{g} rule", "dev_checked": 6, "refused_by_dev_check": 0, "in_group": n,
                      "holdout_left_out": 0, "no_answer_pages": 0, "n": n, "docs": 1, "utilities": 1,
                      "value_pages_total": 2 * n, "region_pages_total": 4 * n, "region_ambiguous": 0}
                  for g, n in (("long", 3), ("short", 2))}
    for step, (name, condition, group, model) in enumerate(oracle.STEPS, 1):
        labels = LONG if group == "long" else SHORT
        _write(root, oracle.plan_file(name), {
            "name": name, "step": step, "condition": condition, "group": group, "run_dir": oracle.run_dir(name),
            "instances": [_inst(lab, LONG_TOKENS if group == "long" else SHORT_TOKENS) for lab in labels],
            "population": population, "pages_sent_total": 2 * len(labels),
            "worst_case_usd": {model: 0.01, "total": 0.01}, "per_instance_cap_usd": 0.004,
            "decision_rule": oracle.DECISION_RULE, "decision_definitions": oracle.DECISION_DEFINITIONS})


def _world(root: Path) -> None:
    _oracle_plans(root)
    every = [_inst(lab, LONG_TOKENS) for lab in [*LONG, OUTSIDE]] + [_inst(lab, SHORT_TOKENS) for lab in SHORT]
    for i in every:
        i["pages_sent"] = [1, 2, 3, 4, 5] if i["approx_tokens"] == LONG_TOKENS else [1, 2]
    _write(root, "prereg/retrieval-default-plan.json", {"instances": every})
    # the outside instance is correct everywhere: counted, it would move every base row
    _single_call_run(root, "runs/retrieval-default", GLM, {LONG[0]: True, LONG[1]: False, LONG[2]: False,
                                                           OUTSIDE: True})
    _single_call_run(root, "runs/retrieval-default", DEEPSEEK, {LONG[0]: False, LONG[1]: True, LONG[2]: False,
                                                                OUTSIDE: True, SHORT[0]: True, SHORT[1]: False})
    _single_call_run(root, "runs/long-dev", GLM, {LONG[0]: True, LONG[1]: True, LONG[2]: False, OUTSIDE: True})
    _single_call_run(root, "runs/m3-dev", DEEPSEEK, {SHORT[0]: True, SHORT[1]: True})
    _jsonl(root, "runs/m4-dev/items.jsonl", [
        {"label": lab, "rows": [{"label": lab, "eiaid": 1, "config": f"{b}|{DEEPSEEK}", "status": "correct",
                                 "hard_fail": False, "usd": 0.001, "S": [0, 0, 0, 0], "S_prime": [0, 0, 0]}
                                for b in ("B1", "B2")]} for lab in SHORT])
    # steps 1 and 2 ran: value pages GLM 3 of 3 (BM25 1), DeepSeek 2 of 3 (BM25 1)
    step1, step2 = (oracle.run_dir(oracle.STEPS[i][0]) for i in (0, 1))
    _single_call_run(root, step1, GLM, dict.fromkeys(LONG, True),
                     {LONG[0]: [(100, "ok"), (50, "ok")], LONG[1]: [(200, "ok")],
                      LONG[2]: [(300, "ok"), (999, "failed")]})
    _single_call_run(root, step2, DEEPSEEK, {LONG[0]: True, LONG[1]: True, LONG[2]: False})
    for run in (step1, step2):
        _write(root, f"{run}/run_marker.json", {"status": "completed", "commit": "c0ffee", "cached_jobs": 0})
        _write(root, f"{run}/score.json", {})
    _write(root, "runs/dev-retrieval/recall.json", {
        "answer_key_pages": "invented definition",
        "table": {"long": {k: {"instances": 3, "all_pages": {"k": 12, "n": 39} if k == "5" else {"k": 1, "n": 3},
                               "any_page": {"k": 2, "n": 3}, "page_recall": {"k": 5, "n": 6}}
                           for k in ("3", "5", "10")}}})


def _by_name(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["name"]: r for r in rows}


def test_the_report_on_an_invented_root(tmp_path: Path) -> None:
    _world(tmp_path)
    # step 3 started and was scored: region GLM 3 of 3 against GLM's whole document 2 of 3
    step1, step3 = oracle.run_dir(oracle.STEPS[0][0]), oracle.run_dir(oracle.STEPS[2][0])
    _single_call_run(tmp_path, step3, GLM, dict.fromkeys(LONG, True))
    _write(tmp_path, f"{step3}/score.json", {})
    # every run in the rule completed and steps 4 and 5 never ran: the result is not partial
    _write(tmp_path, f"{step3}/run_marker.json", {"status": "completed", "commit": "c0ffee", "cached_jobs": 0})
    assert oracle_report.summarize(tmp_path)["decision"]["partial"] is False
    _write(tmp_path, f"{step3}/run_marker.json", {"status": "started", "commit": "c0ffee"})
    # an outage on one value pages GLM job: it was sent and failed, so it stays in the pairs as wrong
    rows = [json.loads(x) for x in (tmp_path / step1 / "items.jsonl").read_text().splitlines()]
    for r in rows:
        if r["label"] == LONG[2]:
            r |= {"attempt_status": ["failed"], "status": "compile_failed"}
    _jsonl(tmp_path, f"{step1}/items.jsonl", rows)
    s = oracle_report.summarize(tmp_path)
    assert not (tmp_path / "data").exists()  # no page-list file was needed

    oracle_rows = [r for r in s["long"] + s["short"] if r["oracle"]]
    assert len(oracle_rows) == 5
    assert all(r["label"] == ORACLE_LABEL and r["name"].endswith(f" — {ORACLE_LABEL}") for r in oracle_rows)
    assert [st["status"] for st in s["steps"]] == ["completed", "completed", "started (partial)", "not run",
                                                         "not run"]
    assert [r["status"] for r in oracle_rows if "cell" not in r] == ["not run"] * 2

    long = _by_name(s["long"])
    value_glm = long[f"Value pages, B2 GLM — {ORACLE_LABEL}"]
    assert (value_glm["cell"]["n"], value_glm["cell"]["final_accuracy"]["k"], value_glm["not_sent"]) == (3, 2, 0)
    assert value_glm["input_tokens_per_instance"] == pytest.approx((150 + 200 + 300) / 3, abs=0.05)
    assert value_glm["pages_sent_per_instance"] == 2.0
    for name, k in (("BM25 k = 5, B2 GLM", 1), ("BM25 k = 5, B2 DeepSeek", 1), ("Whole document, B2 GLM", 2)):
        assert (long[name]["cell"]["n"], long[name]["cell"]["final_accuracy"]["k"]) == (3, k), name
    assert long["BM25 k = 5, B2 GLM"]["pages_sent_per_instance"] == 5.0
    assert long["Whole document, B2 DeepSeek"]["absent"] == oracle_report.WHOLE_DS_LONG_ABSENT
    short = _by_name(s["short"])
    assert short["Whole document, B2 DeepSeek"]["cell"]["n"] == short["BM25 k = 5, B2 DeepSeek"]["cell"]["n"] == 2

    d = s["decision"]
    # region GLM's run is still started, so the rule's result is partial
    assert (d["evaluated"], d["better"], d["yes"], d["partial"]) == (True, "value_pages", True, True)
    assert d["conditions"]["region"]["eligible"] is False
    assert d["region_vs_whole_glm"] == {"n": 3, "region_correct": 3, "whole_correct": 2, "beats": True}
    assert d["conditions"]["value_pages"]["paired_n"] == 3
    assert d["conditions"]["value_pages"]["by_model"][GLM]["difference_points"] == pytest.approx(33.3333)
    assert all(lab not in json.dumps(s) for lab in [*LONG, OUTSIDE, *SHORT])

    commands.dev_oracle_report(root=tmp_path)
    page = (tmp_path / commands.ORACLE_PAGE).read_text()
    assert page.count(ORACLE_LABEL) >= 6  # the intro and every oracle row
    assert "| 5 | 3 | 30.8% (12/39; 18.6–46.4%) |" in page
    assert "These are the same 3 instances as the long population." in page
    assert "invented definition" in page and d["sentence"] in page
    assert "Whole document, B2 DeepSeek: dropped by the long-document plan's shrink rule; never run" in page

    # step 2 stopped after its second job: the third was not sent
    step2 = tmp_path / oracle.run_dir(oracle.STEPS[1][0])
    rows = [json.loads(x) for x in (step2 / "items.jsonl").read_text().splitlines()]
    for r in rows:
        if r["label"] == LONG[2]:
            r["attempt_status"] = ["not_sent"]
    _jsonl(tmp_path, f"{oracle.run_dir(oracle.STEPS[1][0])}/items.jsonl", rows)
    _write(tmp_path, f"{oracle.run_dir(oracle.STEPS[1][0])}/run_marker.json", {"status": "started", "commit": "c0ffee"})
    s = oracle_report.summarize(tmp_path)
    value = s["decision"]["conditions"]["value_pages"]
    assert (s["decision"]["partial"], value["paired_n"], value["left_out_not_sent"]) == (True, 2, 1)
    assert s["decision"]["sentence"].endswith("; partial run.")
    value_ds = _by_name(s["long"])[f"Value pages, B2 DeepSeek — {ORACLE_LABEL}"]
    assert (value_ds["status"], value_ds["cell"]["n"], value_ds["not_sent"]) == ("started (partial)", 2, 1)
    assert "1 jobs not sent (run stopped or refused); left out" in oracle_report.render(s)

    for name, *_ in oracle.STEPS[:3]:
        (tmp_path / oracle.run_dir(name) / "score.json").unlink()
    d = oracle_report.summarize(tmp_path)["decision"]
    assert d["sentence"] == "The decision rule was not evaluated: the oracle runs have not run."
