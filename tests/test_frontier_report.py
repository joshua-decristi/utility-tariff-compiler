"""The frontier models' report: the paired sentences by hand, and the report on invented roots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tariff_compiler.analysis import commands, frontier_report
from tariff_compiler.analysis.frontier_report import NO_GROUP_RUN, sentence
from tariff_compiler.analysis.oracle_report import Paired
from tariff_compiler.bench.plan import DEEPSEEK, GLM
from tariff_compiler.devrun import frontier_plans as fp
from tariff_compiler.devrun.frontier_plans import GEMINI, SOL
from tariff_compiler.llm import models
from tariff_compiler.retrieval import oracle
from tariff_compiler.runs.preflight import ORACLE_LABEL
from test_oracle_report import _jsonl, _single_call_run, _write


def test_the_paired_sentence_by_hand() -> None:
    assert sentence("A", "B", Paired(10, 7, 4, 3, 0)) == \
        "A is better than B here: 7 against 4 correct of 10 paired dev instances, 30.0 points (exploratory, no test)."
    assert sentence("A", "B", Paired(10, 6, 4, 2, 0)) == \
        "A and B: 6 and 4 correct of 10, +20.0 points; under 30 points, no claim either way."
    assert sentence("A", "B", Paired(10, 4, 7, 0, 3)) == \
        "B is better than A here: 7 against 4 correct of 10 paired dev instances, 30.0 points (exploratory, no test)."
    assert sentence("A", "B", Paired(7, 1, 3, 0, 2)) == \
        "A and B: 1 and 3 correct of 7, -28.6 points; under 30 points, no claim either way."
    assert sentence("A", "B", Paired(0, 0, 0, 0, 0)) == "no paired instance"


# --- the report on an invented root -----------------------------------------------------------------------------------

S = [f"lab-short-{i}" for i in range(1, 7)]
L = [f"lab-long-{i}" for i in range(1, 5)]
SHORT_TOKENS, LONG_TOKENS = 5000, 30000
GLM_LONG, DS_LONG, DS_SHORT = (oracle.run_dir(n) for n in ("oracle-value-pages-long-glm",
                                                             "oracle-value-pages-long-deepseek",
                                                             "oracle-value-pages-short-deepseek"))


def _roster(monkeypatch: pytest.MonkeyPatch) -> None:
    for m, pin, pout in ((SOL, 2.0, 10.0), (GEMINI, 3.0, 15.0)):
        monkeypatch.setitem(models.ROSTER, m, models.ModelPrice(m, "Vendor", "frontier", "ep", "Relace", pin, pout))


def _run(root: Path, run: str, model: str, correct: dict[str, bool]) -> None:
    _single_call_run(root, run, model, correct)
    _write(root, f"{run}/score.json", {})
    _write(root, f"{run}/run_marker.json", {"status": "completed", "commit": "c0ffee", "cached_jobs": 0})


def _edit_items(root: Path, run: str, label: str, change: dict[str, Any] | None) -> None:
    """Changes the label's rows of the run (``None`` drops them)."""
    rows = [json.loads(x) for x in (root / run / "items.jsonl").read_text().splitlines()]
    rows = [r if r["label"] != label else r | change for r in rows if r["label"] != label or change is not None]
    _jsonl(root, f"{run}/items.jsonl", rows)


def _stop_at_max_tokens(root: Path, run: str, model: str, label: str) -> None:
    path = root / run / "calls" / label / f"{model.replace('/', '_')}.json"
    rec = json.loads(path.read_text())
    rec["attempts"][0]["finish_reason"] = "length"
    path.write_text(json.dumps(rec))


def _subset(root: Path, base: str, condition: str, correct: dict[str, bool]) -> str:
    name = fp.subset_name(condition, base)
    labels = {"base": base, "variant": "primary", "reasoning_label": fp.reasoning_label(fp.PRIMARY),
              "temperature_label": fp.temperature_label(fp.TEMPERATURE[base])}
    sized = fp.size({(SOL, "bm25_k5"): (0.01, 0.02), (GEMINI, "bm25_k5"): (0.015, 0.03)}, 2.7)
    _write(root, fp.plan_file(name), {
        "name": name, "run_dir": fp.run_dir(name), "worst_case_usd": {base: 0.5, "total": 0.5},
        "calls_per_instance": [{"model": base, "sample_index": 0, "temperature": fp.TEMPERATURE[base]}],
        "frontier": {"step": "subset", "condition": condition, "settings": {base: labels}},
        "sizing": {"available_usd": 2.7, "probe_spend_usd": 0.01, "representative_spend_usd": 0.29, "margin": 1.5,
                   "cells": {SOL: {"bm25_k5": {"short_usd": 0.01, "long_usd": 0.02}}},
                   "excluded_after_representative": {}, "cap_refused_jobs": 0,
                   "output_cap_rule": {SOL: "not_fired"},
                   "sets": sized["sets"], "chosen": sized["chosen"], "anecdotal": sized["anecdotal"],
                   "sequence": sized["sequence"], "sized_usd": 0.5}})
    _run(root, fp.run_dir(name), base, correct)
    _write(root, f"{fp.run_dir(name)}/summary.json", {"by_model": {base: {"charged_usd": 0.25}}})
    return fp.run_dir(name)


def _world(root: Path) -> None:
    _write(root, fp.PROBE_PLAN, fp.build_probe_plan("split"))
    _write(root, "prereg/retrieval-default-plan.json", {
        "instances": [{"label": x, "approx_tokens": SHORT_TOKENS} for x in S]
        + [{"label": x, "approx_tokens": LONG_TOKENS} for x in L]})
    _write(root, fp.SHORT_POP, {"instances": [{"label": x} for x in S]})
    _write(root, fp.LONG_POP, {"instances": [{"label": x} for x in L]})
    every = [*S, *L]
    # BM25: Sol sent all ten, Gemini six of a seventh job's ten (its fifth short job not sent): six shared
    sol = _subset(root, SOL, "bm25_k5", {x: x not in (S[5], L[3]) for x in every})
    _stop_at_max_tokens(root, sol, SOL, S[0])  # shared
    _stop_at_max_tokens(root, sol, SOL, L[2])  # Sol's own
    gem = _subset(root, GEMINI, "bm25_k5", {x: x in S[:2] for x in [*S[:5], *L[:2]]})
    _edit_items(root, gem, S[4], {"attempt_status": ["not_sent"]})
    # small models: right or wrong outside the shared six so that counting those would move every row
    _run(root, frontier_report.BM25_RUN, GLM, {x: x in (S[0], S[1], L[0]) for x in every})
    _single_call_run(root, frontier_report.BM25_RUN, DEEPSEEK,
                     {x: x == S[0] or x in (S[4], S[5], L[2], L[3]) for x in every})
    # value pages: Sol on four, Gemini on three of them; GLM long only, DeepSeek short and long
    _subset(root, SOL, "value_pages", dict.fromkeys([S[0], S[1], L[0], L[1]], True))
    _subset(root, GEMINI, "value_pages", {S[0]: True, S[1]: False, L[0]: False})
    _run(root, GLM_LONG, GLM, {x: x == L[0] for x in L})
    _run(root, DS_LONG, DEEPSEEK, {x: x == L[0] for x in L})
    _run(root, DS_SHORT, DEEPSEEK, {x: x in S[:2] for x in S})
    # Sol's primary probe, and its BM25 representative run started but not completed
    _write(root, fp.probe_file(SOL, "primary"), {"pinned_endpoint": "ep", "price_in_per_m": 2.0,
                                                  "price_out_per_m": 10.0, "ok": True, "served_by": "Relace",
                                                  "latency_s": 2.5, "reasoning_tokens": 0, "charged_usd": 0.001,
                                                  "problems": []})
    rep = fp.run_dir("frontier-rep-bm25-gpt")
    _write(root, fp.plan_file("frontier-rep-bm25-gpt"), {
        "name": "frontier-rep-bm25-gpt", "run_dir": rep, "worst_case_usd": {SOL: 0.3, "total": 0.3},
        "calls_per_instance": [{"model": SOL, "sample_index": 0, "temperature": None}],
        "frontier": {"step": "representative", "condition": "bm25_k5",
                     "representative": {"short": {"label": S[0]}, "long": {"label": L[0]}}}})
    _single_call_run(root, rep, SOL, {S[0]: True, L[0]: False})
    _write(root, f"{rep}/score.json", {})
    _write(root, f"{rep}/run_marker.json", {"status": "started", "commit": "c0ffee", "cached_jobs": 0})
    for lab, atts in ((S[0], [{"status": "ok", "finish_reason": "length", "prompt_tokens": 8000,
                               "completion_tokens": 4096, "charged_usd": 0.057},
                              {"status": "ok", "finish_reason": "stop", "prompt_tokens": 12000,
                               "completion_tokens": 2000, "charged_usd": 0.044}]),
                      (L[0], [{"status": "ok", "finish_reason": "stop", "prompt_tokens": 20000,
                               "completion_tokens": 1000, "charged_usd": 0.05},
                              {"status": "refused", "error": "InstanceCapExceeded: over"}])):
        _write(root, f"{rep}/calls/{lab}/{SOL.replace('/', '_')}.json",
               {"label": lab, "model": SOL, "sample_index": 0, "attempts": atts})


def _rows(cond: dict[str, Any], group: str) -> dict[str, dict[str, Any]]:
    return {r["model"]: r for r in cond["groups"][group]}


def _nk(row: dict[str, Any]) -> tuple[int, int]:
    return row["cell"]["n"], row["cell"]["final_accuracy"]["k"]


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _roster(monkeypatch)
    _world(tmp_path)
    return tmp_path


def test_the_existing_retrieval_rows_on_the_shared_instances(world: Path) -> None:
    s = frontier_report.summarize(world)
    bm25 = s["conditions"]["bm25_k5"]
    every_model = (SOL, GEMINI, GLM, DEEPSEEK)
    assert (bm25["shared_n"], bm25["outside"]) == (6, {SOL: 4, GEMINI: 0})
    assert {m: _nk(r) for m, r in _rows(bm25, "all").items()} == \
        {SOL: (6, 6), GEMINI: (6, 2), GLM: (6, 3), DEEPSEEK: (6, 1)}
    for group, n in (("short", 4), ("long", 2)):
        assert {m: r["cell"]["n"] for m, r in _rows(bm25, group).items()} == dict.fromkeys(every_model, n)
    assert _rows(bm25, "all")[SOL]["stopped_at_max_tokens"] == 1
    own = {r["model"]: r for r in bm25["own_instances"][SOL]}
    assert {m: _nk(r) for m, r in own.items()} == {SOL: (10, 8), GLM: (10, 3), DEEPSEEK: (10, 5)}
    assert own[SOL]["stopped_at_max_tokens"] == 2 and GEMINI not in bm25["own_instances"]
    pairs = {(p["a"], p["b"]): p for p in bm25["pairs"]}
    assert (pairs["GPT 6.2 Sol", "Gemini 4 Neon"]["n"], pairs["GPT 6.2 Sol", "Gemini 4 Neon"]["a_only"]) == (6, 4)
    assert pairs["GPT 6.2 Sol", "GLM"]["sentence"] == ("GPT 6.2 Sol is better than GLM here: 6 against 3 correct of 6 "
                                                       "paired dev instances, 50.0 points (exploratory, no test).")
    assert pairs["Gemini 4 Neon", "GLM"]["sentence"].endswith("-16.7 points; under 30 points, no claim either way.")

    assert s["existing_retrieval_ran"] == [SOL, GEMINI]
    assert all(x not in json.dumps(s) for x in [*S, *L])

    commands.dev_frontier_report(root=world)
    page = (world / commands.FRONTIER_PAGE).read_text()
    assert all(x not in page for x in [*S, *L])
    headline = page.split("## Headline")[1].split("## Paired")[0]
    assert "100.0% (6/6;" in headline and "33.3% (2/6;" in headline
    assert "Outside the shared instances: GPT 6.2 Sol scored 4 more (2 correct)." in page
    assert "GPT 6.2 Sol's own instances (not the shared set; not compared with the other frontier model)" in page
    assert "| GPT 6.2 Sol, B2 — reasoning off, max_tokens 4096, provider default temperature |" in page
    assert "Gemini 4 Neon, B2 — reasoning off, max_tokens 4096, temperature 0 |" in page

    # Gemini's BM25 run not scored: only Sol ran the existing retrieval, though Gemini's oracle run is scored
    (world / fp.run_dir(fp.subset_name("bm25_k5", GEMINI)) / "score.json").unlink()
    s = frontier_report.summarize(world)
    assert s["existing_retrieval_ran"] == [SOL]
    bm25 = s["conditions"]["bm25_k5"]
    assert (bm25["shared_n"], bm25["outside"]) == (10, {SOL: 0})
    assert _rows(bm25, "all")[GEMINI]["status"] == frontier_report.NOT_RUN


def test_the_value_pages_rows_and_the_small_models_left_out(world: Path) -> None:
    s = frontier_report.summarize(world)
    # value pages: three shared (two short, one long); GLM's runs hold no short document
    value = s["conditions"]["value_pages"]
    assert (value["shared_n"], value["outside"]) == (3, {SOL: 1, GEMINI: 0})
    every = _rows(value, "all")
    assert {m: _nk(every[m]) for m in (SOL, GEMINI, DEEPSEEK)} == {SOL: (3, 3), GEMINI: (3, 1), DEEPSEEK: (3, 3)}
    assert "cell" not in every[GLM] and every[GLM]["absent"] == NO_GROUP_RUN
    assert "cell" not in _rows(value, "short")[GLM] and _nk(_rows(value, "long")[GLM]) == (1, 1)
    assert all(r["label"] == ORACLE_LABEL for g in frontier_report.GROUPS for r in value["groups"][g])
    pairs = {(p["a"], p["b"]): p for p in value["pairs"]}
    assert pairs["GPT 6.2 Sol", "GLM"]["absent"] == NO_GROUP_RUN
    assert pairs["GPT 6.2 Sol", "DeepSeek"]["n"] == 3

    page = frontier_report.render(s)
    assert f"| GPT 6.2 Sol, B2 — reasoning off, max_tokens 4096, provider default temperature — {ORACLE_LABEL} |" \
        in page
    headline = page.split("## Headline")[1].split("## Paired")[0]
    glm_value = next(ln for ln in headline.splitlines() if ln.startswith("| GLM") and ORACLE_LABEL in ln)
    assert glm_value.split(" | ")[1] == "—"

    # a shared job DeepSeek's run did not send, and a shared instance its run does not hold: each left out and counted
    _edit_items(world, DS_LONG, L[0], {"attempt_status": ["not_sent"]})
    _edit_items(world, DS_SHORT, S[1], None)
    s = frontier_report.summarize(world)
    ds = _rows(s["conditions"]["value_pages"], "all")[DEEPSEEK]
    assert (ds["cell"]["n"], ds["not_sent"], ds["not_held"]) == (1, 1, 1)
    # pairs are on the shared instances both scored and sent: of S[0], S[1], L[0] only S[0] is left
    pairs = {(p["a"], p["b"]): p for p in s["conditions"]["value_pages"]["pairs"]}
    assert pairs["GPT 6.2 Sol", "DeepSeek"]["n"] == 1
    page = frontier_report.render(s)
    assert f"{ds['name']}: 1 {frontier_report.NOT_SENT_NOTE}" in page
    assert f"{ds['name']}: 1 {frontier_report.NOT_HELD_NOTE}" in page


def test_the_settings_representative_sizing_and_runs_sections(world: Path) -> None:
    s = frontier_report.summarize(world)
    probe = s["settings"]["models"][SOL]["probes"][0]
    assert (probe["variant"], probe["ok"], probe["latency_s"], probe["charged_usd"]) == ("primary", True, 2.5, 0.001)

    rep = {r["name"]: r for r in s["representative"]}["frontier-rep-bm25-gpt"]
    assert rep["status"] == "started (partial)"
    # $2 / $10 per M: short 8000/4096 -> 0.05696 and 12000/2000 -> 0.044; long 20000/1000 -> 0.05, its refused
    # attempt neither a call nor a charge
    assert rep["groups"]["short"] == {"calls": 2, "stop": 1, "length": 1, "charged_usd": 0.101, "list_usd": 0.10096,
                                      "final_correct": 1}
    assert rep["groups"]["long"] == {"calls": 1, "stop": 1, "length": 0, "charged_usd": 0.05, "list_usd": 0.05,
                                     "final_correct": 0}

    # cells (0.010, 0.020) and (0.015, 0.030) at $2.70: N = 52 costs exactly 2.70, N = 53 costs 2.775
    assert s["sizing"]["chosen"] == {SOL: {"bm25_k5": 52}, GEMINI: {"bm25_k5": 52}}

    runs = {r["name"]: r for r in s["runs"]}
    assert runs["frontier-rep-bm25-gpt"]["status"] == "started (partial)"
    assert (runs["frontier-bm25-gpt"]["status"], runs["frontier-bm25-gpt"]["charged_usd"],
            runs["frontier-bm25-gpt"]["sized_usd"]) == ("completed", 0.25, 0.5)
    assert runs["frontier-rep-oracle-gpt"] == {"name": "frontier-rep-oracle-gpt",
                                               "plan": "prereg/frontier-rep-oracle-gpt-plan.json", "written": False,
                                               "status": frontier_report.NOT_RUN}


def test_the_report_before_any_frontier_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _roster(monkeypatch)
    _write(tmp_path, fp.PROBE_PLAN, fp.build_probe_plan("split"))
    out = commands.dev_frontier_report(root=tmp_path)
    assert out["runs_written"] == 0 and out["shared_n"] == {"bm25_k5": 0, "value_pages": 0}
    s = json.loads((tmp_path / commands.FRONTIER_SUMMARY).read_text())
    frontier_rows = [r for c in s["conditions"].values() for g in frontier_report.GROUPS for r in c["groups"][g]
                     if r["model"] in fp.MODELS]
    assert len(frontier_rows) == 12 and all(r["status"] == frontier_report.NOT_RUN for r in frontier_rows)
    small = [r for c in s["conditions"].values() for g in frontier_report.GROUPS for r in c["groups"][g]
             if r["model"] not in fp.MODELS and "absent" not in r]
    assert len(small) == 10 and all(r["status"] == frontier_report.NO_SHARED for r in small)
    assert s["settings"]["refused"] == f"probe_missing:{SOL}" and s["existing_retrieval_ran"] == []
    assert (tmp_path / commands.FRONTIER_PAGE).read_text().startswith("# Frontier models on the unchanged harness")
