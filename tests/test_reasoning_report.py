"""The reasoning-effort report on invented roots: rows paired on the same instances, worked by hand."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from tariff_compiler.analysis import commands, reasoning_report
from tariff_compiler.bench.plan import DEEPSEEK, GLM
from tariff_compiler.devrun import reasoning_plans as rp
from tariff_compiler.devrun.plan import QWEN
from test_frontier_report import _edit_items, _run
from test_oracle_report import _write

S = [f"lab-short-{i}" for i in range(3)]
HELD = "lab-short-held"  # a dev-holdout utility's short instance
L = [f"lab-long-{i}" for i in range(8)]
HIGH = {"reasoning": {"effort": "high"}, "max_tokens": 32768}
SIZING = {"available_usd": 0.7, "probe_spend_usd": 0.001, "representative_spend_usd": 0.02, "margin": 1.5,
          "cells": {GLM: {"long": 0.002, "short": 0.001}},
          "excluded_after_representative": {QWEN: ["no_reasoning_at_high"]},
          "cap_refused_jobs": 0, "sets": [{"cells": [[GLM, "long"], [GLM, "short"]], "n": 21}],
          "chosen": {GLM: {"long": 21, "short": 21}}, "anecdotal": False,
          "sequence": [{"name": "reasoning-high-glm-long", "sized_usd": 0.063},
                       {"name": "reasoning-high-glm-short", "sized_usd": 0.0315}]}


def _ok(key: str, reasoning: int | None, completion: int, **more: Any) -> dict[str, Any]:
    return {"status": "ok", "cache_key": key, "reasoning_tokens": reasoning, "completion_tokens": completion,
            "prompt_tokens": 1000, "finish_reason": "stop"} | more


def _records(root: Path, run: str, model: str, attempts: dict[str, list[dict[str, Any]]]) -> None:
    for lab, atts in attempts.items():
        _write(root, f"{run}/calls/{lab}/{model.replace('/', '_')}.json",
               {"label": lab, "model": model, "sample_index": 0,
                "attempts": [{"index": i} | a for i, a in enumerate(atts)]})


def _cache(root: Path, costs: dict[str, float | None]) -> None:
    path = root / reasoning_report.CACHE
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    with con:
        con.execute("CREATE TABLE responses (key TEXT PRIMARY KEY, request TEXT, response TEXT, created_at TEXT)")
        con.executemany("INSERT INTO responses VALUES (?, '{}', ?, '')",
                        [(k, json.dumps({"usage": {} if c is None else {"cost": c}})) for k, c in costs.items()])
    con.close()


def _plan(root: Path, name: str, model: str, labels: list[str], step: str) -> str:
    run = rp.run_dir(name)
    _write(root, rp.plan_file(name), {
        "name": name, "run_dir": run, "models": {model: HIGH}, "worst_case_usd": {model: 0.04, "total": 0.04},
        "calls_per_instance": [{"model": model, "sample_index": 0, "temperature": 0.0}],
        "instances": [{"label": x} for x in labels], "reasoning_effort": {"step": step, "model": model}})
    return run


def _base(root: Path) -> None:
    _write(root, "prereg/dev-holdout.json", {"version": "dev-holdout-v1", "holdout_utilities": ["999"]})
    _write(root, "prereg/m3-dev-plan.json", {"instances": [{"label": x, "eiaid": 1} for x in S]
                                             + [{"label": HELD, "eiaid": 999}]})
    _write(root, "prereg/long-dev-plan.json", {"instances": [{"label": x, "eiaid": 2} for x in L]})
    _write(root, "prereg/retrieval-default-plan.json", {
        "instances": [{"label": x, "approx_tokens": 5000} for x in [*S, HELD]]
        + [{"label": x, "approx_tokens": 30000} for x in L]})
    # committed rows: GLM short and long (the holdout instance wrong, so counting it would move the short row)
    _run(root, "runs/m3-dev", GLM, {S[0]: True, S[1]: False, S[2]: False, HELD: False})
    _run(root, "runs/long-dev", GLM, {x: x in (L[0], L[4], L[5], L[6], L[7]) for x in L})


def _world(root: Path) -> None:
    _base(root)
    _records(root, "runs/long-dev", GLM, {x: [_ok(f"c{i}", None, 10)] for i, x in enumerate(L)})
    # the committed run never sent the seventh, which effort high gets right: pairing it would favour effort high
    _edit_items(root, "runs/long-dev", L[6], {"attempt_status": ["not_sent"]})
    # GLM long at effort high: seven scored, the sixth not sent, one never run; five shared with the committed run
    long_run = _plan(root, rp.subset_name(GLM, "long"), GLM, L[:7], "subset")
    plan = json.loads((root / rp.plan_file(rp.subset_name(GLM, "long"))).read_text())
    plan["reasoning_effort"]["sizing"] = SIZING | {"sized_usd": 0.063}
    _write(root, rp.plan_file(rp.subset_name(GLM, "long")), plan)
    _run(root, long_run, GLM, {x: x in (L[0], L[1], L[2], L[3], L[5], L[6]) for x in L[:7]})
    _edit_items(root, long_run, L[5], {"attempt_status": ["not_sent"]})
    _records(root, long_run, GLM, {
        L[0]: [_ok("h0", 100, 300)],
        L[1]: [_ok("h1", None, 200)],
        L[2]: [_ok("h2", 50, 150, finish_reason="length"), _ok("h3", 30, 100)],
        L[3]: [{"status": "failed", "error": "transport:ReadTimeout"}, _ok("h4", 20, 50)],
        L[4]: [{"status": "failed", "error": "http_500: upstream"}, _ok("h5", 0, 100)],
        L[5]: [{"status": "not_sent"}],
        L[6]: [_ok("h6", 10, 10)]})
    short_run = _plan(root, rp.subset_name(GLM, "short"), GLM, [*S, HELD], "subset")
    _run(root, short_run, GLM, {S[0]: True, S[1]: True, S[2]: False, HELD: True})
    _records(root, short_run, GLM, {x: [_ok(f"s{i}", None, 10)] for i, x in enumerate([*S, HELD])})
    # Qwen long at effort high, with no committed long run
    qwen_run = _plan(root, rp.subset_name(QWEN, "long"), QWEN, L[:3], "subset")
    _run(root, qwen_run, QWEN, {L[0]: True, L[1]: False, L[2]: True})
    # GLM long's representative: one ok call, one cached replay, one ended by a transport error, one by an outage
    rep = _plan(root, rp.rep_name(GLM, "long"), GLM, [L[0]], "representative")
    _run(root, rep, GLM, {L[0]: True})
    _records(root, rep, GLM, {L[0]: [_ok("r0", 100, 300, charged_usd=0.0002), _ok("r1", 10, 20, cached=True),
                                     {"status": "failed", "error": "transport:DeadlineExceeded"},
                                     {"status": "failed", "error": "http_500: upstream"}]})
    # GLM's probe and a failed retry of it: billed is the provider's cost, not the charge
    _write(root, rp.PROBE_PLAN, {
        "listing": {GLM: {"supported_efforts": ["low", "high"]}},
        "settings": {GLM: {"primary": HIGH, "fallback": None}},
        "probes": [{"model": GLM, "variant": "primary", "reasoning": {"effort": "high"},
                    "out": rp.probe_file(GLM, "primary")}]})
    _write(root, rp.probe_file(GLM, "primary"), {"model": GLM, "ok": True, "served_by": "Zhipu", "latency_s": 1.5,
                                                "reasoning_tokens": 40, "charged_usd": 0.0003,
                                                "provider_cost_usd": 0.0001})
    _write(root, f"{rp.PROBE_DIR}/failed/glm-primary-1.json", {"model": GLM, "ok": False, "charged_usd": 0.0002,
                                                              "provider_cost_usd": 0.00005})
    _cache(root, {"h0": 0.001, "h1": 0.002, "h2": 0.0005, "h3": 0.0005, "h4": 0.001, "h5": 0.001, "h6": 0.001,
                  "s0": 0.001, "s1": 0.001, "s2": 0.001, "s3": 0.5, "r0": 0.00004, "r1": 0.00003,
                  "c0": 0.001, "c1": 0.001, "c2": 0.001, "c3": None, "c4": 0.001})


def _rows(s: dict[str, Any], model: str, group: str) -> tuple[dict[str, Any], dict[str, Any]]:
    committed, high = s["models"][model]["groups"][group]
    return committed, high


def test_rows_are_paired_on_the_same_instances(tmp_path: Path) -> None:
    _world(tmp_path)
    s = reasoning_report.summarize(tmp_path)
    low, high = _rows(s, GLM, "long")
    assert (low["cell"]["n"], high["cell"]["n"]) == (5, 5)
    assert (low["cell"]["final_accuracy"]["k"], high["cell"]["final_accuracy"]["k"]) == (2, 4)
    # high: reasoning 100 + null + 80 + 20 + 0 over 5; completion 300 + 200 + 250 + 50 + 100 over 5
    assert (high["reasoning_tokens_per_instance"], high["reasoning_tokens_null"]) == (40, 1)
    assert high["completion_tokens_per_instance"] == 180
    assert (high["stopped_at_max_tokens"], high["transport_errors"]) == (1, 1)
    assert (high["billed_usd"], high["billed_usd_per_correct"]) == (0.006, 0.0015)  # 0.006 / 4 correct
    assert (low["billed_usd"], low["billed_missing"], low["billed_usd_per_correct"]) == (None, 1, None)

    pairs = {(p["model"], p["group"]): p for p in s["pairs"]}
    assert set(pairs) == {("GLM", "short"), ("GLM", "long"), ("GLM", "all")}
    p = pairs["GLM", "long"]
    assert (p["n"], p["high_correct"], p["committed_correct"], p["high_only"], p["committed_only"]) == (5, 4, 2, 3, 1)
    assert (p["difference_points"], p["mcnemar_one_sided_p"]) == (40.0, 0.3125)  # P(X >= 3 | 4) = 5/16
    # short: the holdout instance left out (3 shared); all: both groups, 8 instances
    assert (pairs["GLM", "short"]["n"], pairs["GLM", "short"]["high_correct"]) == (3, 2)
    p = pairs["GLM", "all"]
    assert (p["n"], p["high_correct"], p["committed_correct"], p["high_only"], p["committed_only"]) == (8, 6, 3, 4, 1)
    assert (p["difference_points"], p["mcnemar_one_sided_p"]) == (37.5, 0.1875)  # P(X >= 4 | 5) = 6/32
    low, high = _rows(s, GLM, "all")
    assert (low["cell"]["n"], high["cell"]["n"], high["billed_usd"]) == (8, 8, 0.009)
    assert s["models"][GLM]["all_groups"] == ["short", "long"]

    # Qwen long stands alone on its own three scored and sent labels
    low, high = _rows(s, QWEN, "long")
    assert low == {"name": low["name"], "status": reasoning_report.NO_COMMITTED}
    assert (high["cell"]["n"], high["cell"]["final_accuracy"]["k"]) == (3, 2)
    assert _rows(s, DEEPSEEK, "short")[1]["status"] == reasoning_report.NOT_RUN

    committed = {(r["model"], r["group"]): (r["k"], r["n"]) for r in s["committed"] if r["status"] == "scored"}
    assert committed == {("GLM", "short"): (1, 3), ("GLM", "long"): (5, 8)}

    rep = {r["name"]: r for r in s["representative"]}[rp.rep_name(GLM, "long")]
    # list $ of 1000 + 1000 prompt and 300 + 20 completion tokens at the effort-high plans' GLM price, 0.0399 / 0.0815
    # per 1M (79.8 + 26.08 = 105.88 micro-$; the roster's 0.0356 would give 97.28); the cached replay counts what it
    # cost when made, but not in the step's spend (live calls only)
    assert {k: rep[k] for k in ("calls", "stop", "transport_errors", "reasoning_tokens", "charged_usd", "list_usd",
                                "billed_usd", "final_correct")} == \
        {"calls": 4, "stop": 2, "transport_errors": 1, "reasoning_tokens": 110, "charged_usd": 0.0002,
         "list_usd": 0.000106, "billed_usd": 0.00007, "final_correct": 1}
    # probe: charged 0.0003 + 0.0002, billed 0.0001 + 0.00005
    assert s["spend"][GLM]["probe"] == {"charged_usd": 0.0005, "billed_usd": 0.00015}
    (probe,) = s["settings"]["models"][GLM]["probes"]
    assert {k: probe[k] for k in ("status", "ok", "served_by", "charged_usd", "billed_usd")} == \
        {"status": "made", "ok": True, "served_by": "Zhipu", "charged_usd": 0.0003, "billed_usd": 0.0001}
    assert s["spend"][GLM]["representative"] == {"charged_usd": 0.0002, "billed_usd": 0.00004, "billed_missing": 0}

    commands.dev_reasoning_report(root=tmp_path)
    page = (tmp_path / commands.REASONING_PAGE).read_text()
    summary = (tmp_path / commands.REASONING_SUMMARY).read_text()
    assert all(x not in text for x in [*S, HELD, *L] for text in (page, summary))
    assert "| GLM, B2 — reasoning effort high, max_tokens 32768, temperature 0 | 5 |" in page
    assert "| GLM | long | 5 | 4 | 2 | 3 | 1 | +40.0 | 0.3125 |" in page
    assert "— (1 without a billed cost)" in page
    assert "Left out after the representative runs: Qwen: no_reasoning_at_high." in page
    assert "| GLM | long | $0.002000 | 21 |" in page


def test_the_report_before_any_effort_high_run(tmp_path: Path) -> None:
    _base(tmp_path)
    _write(tmp_path, rp.PROBE_PLAN, {
        "listing": {m: {"supported_efforts": None} for m in rp.MODELS},
        "settings": {m: {"primary": HIGH, "fallback": None} for m in rp.MODELS},
        "probes": [{"model": m, "variant": "primary", "reasoning": {"effort": "high"},
                    "out": rp.probe_file(m, "primary")} for m in rp.MODELS]})
    out = commands.dev_reasoning_report(root=tmp_path)
    assert (out["pairs"], out["runs_written"]) == (0, 0)
    s = json.loads((tmp_path / commands.REASONING_SUMMARY).read_text())
    high = [s["models"][m]["groups"][g][1] for m in rp.MODELS for g in reasoning_report.GROUPS]
    assert len(high) == 9 and all(r["status"] == reasoning_report.NOT_RUN for r in high)
    assert all(p["status"] == reasoning_report.NOT_RUN for m in s["settings"]["models"].values() for p in m["probes"])
    assert [(r["model"], r["group"], r.get("k"), r.get("n")) for r in s["committed"] if r["status"] == "scored"] == \
        [("GLM", "short", 1, 3), ("GLM", "long", 5, 8)]
    assert all(r["status"] == reasoning_report.NOT_RUN for r in s["representative"])
    page = (tmp_path / commands.REASONING_PAGE).read_text()
    assert page.startswith("# Reasoning effort high on the cheap models (dev)")
    assert "| GLM | short | `runs/m3-dev` | reasoning effort low, max_tokens 16384, temperature 0 | 1/3 |" in page

