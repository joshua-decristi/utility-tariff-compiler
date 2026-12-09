"""A scoped plan's run on the invented root of ``tests/test_scoped_plans.py`` with a fake transport: its dispatch from
``dev_run``, its records and summary, a slice stop and its resume, and the holdout reserve the run guard keeps. No
network, no key, no spend. Expected values are hand-derived from the fake's fixed usage."""

from __future__ import annotations

import copy
import dataclasses
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import test_scoped_job as scripted_job
from scripted_world import FLAT, write_bench
from scripted_world import client as make_client
from tariff_compiler import holdout
from tariff_compiler.agent import score as agent_score
from tariff_compiler.bench.plan import GLM
from tariff_compiler.compiler.baselines import Attempt
from tariff_compiler.devrun import commands
from tariff_compiler.devrun import reasoning_plans as rp
from tariff_compiler.devrun.run import RunDeps
from tariff_compiler.engine.contract import Profile
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.llm.client import CHAT_URL, estimate_prompt_tokens, request_material
from tariff_compiler.runs import lifecycle, records
from tariff_compiler.runs.preflight import RunRefused, load_bench
from tariff_compiler.scoped import job, plans
from tariff_compiler.scoped import score as score_mod
from tariff_compiler.scoped.parts import KINDS
from tariff_compiler.scoped.run import run_scoped_plan
from test_scoped_plans import DOCS, ROWS, SPLIT_SHA, _desc, _world

TEMPLATES = scripted_job.TEMPLATES

NOW = "2026-12-08T00:00:00+00:00"
PROMPT_TOKENS, COMPLETION_TOKENS = 100, 16384  # every fake reply's usage
CHARGE = rp.price_of(GLM).usage_usd(PROMPT_TOKENS, COMPLETION_TOKENS)
P = {"spans": [{"page": 1, "quote": "x"}], "op": "identity"}
TYPED = {"applicability": "Schedule, residential customers",
         "seasons": [{"name": "year", "months": list(range(1, 13))}],
         "periods": [{"period": "all", "season": "year", "daytypes": ["weekday", "weekend"], "hours": [0, 24]}],
         "energy": [{"period": "all", "tiers": [{"max": None, "prices": [
             {"value": 0.1, "unit": "$/kWh", "charge_class": "base", "provenance": P}]}]}]}


class Transport:
    """Answers every call with the same clean typed part; logs which instance each call was for."""

    def __init__(self) -> None:
        self.labels: list[str] = []

    def post_json(self, url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
        self.labels.append("G1" if "Rate book page" in body["messages"][1]["content"] else "S1")
        return 200, {"choices": [{"message": {"content": json.dumps(TYPED)}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": PROMPT_TOKENS, "completion_tokens": COMPLETION_TOKENS},
                     "provider": "Relace"}


def _root(tmp_path: Path) -> tuple[plans.Sources, dict[str, Any]]:
    src = _world(tmp_path)
    bench_rows = [r | {"status": "gtr"} for r in ROWS.values()]
    write_bench(src.root, {"sha256": SPLIT_SHA, "utilities": {"1": "dev", "2": "dev"},
                           "instances": dict.fromkeys(ROWS, "dev")}, bench_rows)
    return src, plans.build_representative_plans(src)[plans.rep_name("typed")]


def _deps(src: plans.Sources, tmp: Path, plan: dict[str, Any], transport: Transport, budget: float) -> RunDeps:
    b = load_bench(src.root)
    c = make_client(tmp, transport)
    c.prices = rp.plan_prices(plan)
    c.ledger.set_budget(plans.EXPERIMENT, budget)
    return RunDeps(plan=plan, split=b.split, index=b.index, descriptor_of=lambda lab: _desc(ROWS[lab]),
                   meta_of=lambda lab: None, load_pages=DOCS.__getitem__, client=c, bench_sha256=b.sha256,
                   out_dir=tmp / "out", root=src.root, commit=lambda: ("c0ffee", False), lock=holdout.load(src.root),
                   now=lambda: NOW)


def _call_worst(src: plans.Sources, plan: dict[str, Any], label: str) -> float:
    """The worst case of the one call a typed job makes on ``label``: its request as the job builds it."""
    sent: list = []
    entry = next(i for i in plan["instances"] if i["label"] == label)

    def capture(messages, k):
        sent.append(messages)
        return Attempt(k, "failed")

    job.run_job("typed", job.Material(label, DOCS[entry["doc_sha256"]], _desc(ROWS[label]), None), entry["pages"],
                capture, job.Templates(src.scoped_template, src.ir_template))
    return rp.price_of(GLM).worst_case_usd(estimate_prompt_tokens(sent[0]), rp.MAX_TOKENS)


def _subset(plan: dict[str, Any], reserve: float, sized: float) -> dict[str, Any]:
    """The representative plan reshaped as a sized plan with a holdout reserve (slice 1.00 = its available $)."""
    p = copy.deepcopy(plan)
    p.update(kind="subset", slice_usd=1.00, holdout_reserve_usd=reserve,
             sizing={"available_usd": 1.00, "sized_usd": sized})
    return p


def test_a_scoped_plan_is_sent_to_its_own_runner_which_refuses_an_oracle_plan(tmp_path, monkeypatch) -> None:
    t = Transport()
    c = make_client(tmp_path, t)
    out = tmp_path / "out"
    monkeypatch.setattr(commands, "_run_deps", lambda *a: SimpleNamespace(plan=json.loads(path.read_text()),
                                                                           out_dir=out, env={}, client=c))

    def oracle_path(*a, **kw):
        raise AssertionError("a scoped plan went down the oracle path")

    monkeypatch.setattr(commands.run_mod, "run_dev", oracle_path)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"oracle": True, "scoped": {"arm": "typed"}, "run_dir": "runs/x", "instances": []}))
    with pytest.raises(RunRefused) as e:
        commands.dev_run(plan_path=path)
    assert e.value.reason == "oracle_not_a_system" and t.labels == [] and not out.exists()
    assert commands.plan_validator({"scoped": {}, "reasoning_effort": {}}) is plans.validate_scoped_plan


def test_a_run_completes_with_one_record_per_job_and_its_summary(tmp_path) -> None:
    src, plan = _root(tmp_path)
    t = Transport()
    deps = _deps(src, tmp_path, plan, t, 1.50)
    summary = run_scoped_plan(deps, workers=2)
    assert lifecycle.read_marker(deps.out_dir)["status"] == "completed"
    assert sorted(p.relative_to(deps.out_dir / records.CALLS_DIR).as_posix()
                  for p in (deps.out_dir / records.CALLS_DIR).glob("*/*.json")) == ["G1/typed.json", "S1/typed.json"]
    assert sorted(t.labels) == ["G1", "S1"]
    assert {k: summary[k] for k in ("jobs", "complete", "calls", "finish_reasons", "cap_refused", "parts_missing",
                                    "completion_tokens", "unfinished")} == {
        "jobs": 2, "complete": True, "calls": {"ok": 2}, "finish_reasons": {"stop": 2}, "cap_refused": 0,
        "parts_missing": {}, "completion_tokens": 2 * COMPLETION_TOKENS, "unfinished": []}
    assert summary["charged_usd"] == pytest.approx(2 * CHARGE, abs=1e-12)
    rec = json.loads((deps.out_dir / "calls" / "G1" / "typed.json").read_text())
    assert (rec["arm"], rec["group"], rec["page_source"], rec["pages"]) == ("typed", "long", "bm25_fallback", [1, 3, 5])


def test_a_slice_stop_leaves_a_fair_prefix_and_a_resume_sends_only_the_unfinished_job(tmp_path, monkeypatch) -> None:
    # Sized plans are written and validated by the sizing step; here the validator is stubbed so the run guard alone
    # is under test.
    monkeypatch.setattr(plans, "validate_scoped_plan", lambda *a: [])
    src, rep = _root(tmp_path)
    w1, w2 = _call_worst(src, rep, "G1"), _call_worst(src, rep, "S1")
    assert w1 < w2 and w1 > CHARGE
    plan = _subset(rep, 0.0, w1)
    # Headroom w2 + CHARGE/2: G1's call (w1) is held, settles to CHARGE; S1's then needs CHARGE + w2 > headroom.
    t = Transport()
    deps = _deps(src, tmp_path, plan, t, w2 + CHARGE / 2)
    first = run_scoped_plan(deps, workers=1)
    assert lifecycle.read_marker(deps.out_dir)["status"] == "started"
    assert first["complete"] is False and first["calls"] == {"ok": 1, "refused": 1}
    saved = (deps.out_dir / "calls" / "G1" / "typed.json").read_text()
    s1 = json.loads((deps.out_dir / "calls" / "S1" / "typed.json").read_text())
    assert s1["complete"] is False and s1["calls"][0]["error"].startswith("SliceExhausted")

    t.labels.clear()
    deps.client.ledger.set_budget(plans.EXPERIMENT, 1.50)
    run_scoped_plan(deps, resume=True, workers=1)
    assert t.labels == ["S1"]
    assert (deps.out_dir / "calls" / "G1" / "typed.json").read_text() == saved
    assert lifecycle.read_marker(deps.out_dir)["status"] == "completed"


def test_the_run_guard_keeps_the_holdout_reserve_out_of_reach(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(plans, "validate_scoped_plan", lambda *a: [])
    src, rep = _root(tmp_path)
    w1, w2 = _call_worst(src, rep, "G1"), _call_worst(src, rep, "S1")
    budget = 0.50 + 1.2 * w2
    # The ledger alone would admit S1's call after G1's charge; the plan slice (1.00) alone would too.
    assert CHARGE + w2 <= budget and w1 <= 1.2 * w2 < CHARGE + w2
    deps = _deps(src, tmp_path, _subset(rep, 0.50, w1), Transport(), budget)
    out = run_scoped_plan(deps, workers=1)
    assert lifecycle.read_marker(deps.out_dir)["status"] == "started"
    assert out["calls"] == {"ok": 1, "refused": 1}
    s1 = json.loads((deps.out_dir / "calls" / "S1" / "typed.json").read_text())
    assert s1["calls"][0]["error"].startswith("SliceExhausted")
    assert deps.client.ledger.totals(plans.EXPERIMENT).committed_usd <= budget - 0.50 + 1e-12


def test_a_document_that_changed_since_the_plan_is_refused_before_anything_is_sent(tmp_path) -> None:
    src, plan = _root(tmp_path)
    t = Transport()
    deps = _deps(src, tmp_path, plan, t, 1.50)
    deps.load_pages = lambda sha: [p + " more words" for p in DOCS[sha]] if sha == "d1" else DOCS[sha]
    with pytest.raises(RunRefused) as e:
        run_scoped_plan(deps)
    assert (e.value.reason, e.value.detail, t.labels) == ("estimate_changed", ["S1"], [])


# --- the $0 score: a replay that follows each job's record ------------------------------------------------------------
#
# Answer keys are flat energy prices on one season (URDB form). The typed fake reply above prices energy at $0.10 per
# kWh, so an answer key of 0.10 makes it correct and one of 0.12 makes it a wrong value.

def _gt(label: str, rate: float) -> dict[str, Any]:
    return {"label": label, "eiaid": 1, "sector": "Residential", "name": "Schedule R",
            "energyratestructure": [[{"rate": rate}]], "energyweekdayschedule": FLAT, "energyweekendschedule": FLAT}


@pytest.fixture(scope="module")
def engine():
    with BillEngine(cache_path=None, workers=1) as e:
        yield e


def _context(tmp: Path, engine: BillEngine, gt: dict[str, Any], docs: dict[str, list[str]]) -> agent_score.Context:
    np.save(tmp / "flat.npy", np.full(8760, 1.0))
    flat = [Profile("flat", str(tmp / "flat.npy"), np.full(8760, 1.0))]
    return agent_score.Context(gt.__getitem__, docs.__getitem__, lambda sector: flat, lambda lab: None,
                               lambda u, s: None, engine)


def _material(docs: dict[str, list[str]], rows: dict[str, Any] | None = None):
    def material_for(inst: Any) -> job.Material:
        desc = _desc(rows[inst["label"]]) if rows else {"utility": "U", "eiaid": 1, "sector": "Residential",
                                                        "schedule": "R"}
        return job.Material(inst["label"], docs[inst["doc_sha256"]], desc, None)
    return material_for


def _rows(plan, recs, c, material_for, cache, pops) -> dict[str, dict[str, Any]]:  # noqa: PLR0913
    return {r["label"]: r for r in score_mod.rows(plan, recs, c, material_for, cache, pops, TEMPLATES)}


def _populations(src: plans.Sources) -> dict[str, dict[str, Any]]:
    return {g: json.loads((src.root / plans.COMPARATOR[g]).read_text()) for g in plans.GROUPS}


def test_the_score_replays_a_fake_run_key_for_key_and_counts_a_missing_cache_row(tmp_path, engine) -> None:
    src, plan = _root(tmp_path)
    deps = _deps(src, tmp_path, plan, Transport(), 1.50)
    run_scoped_plan(deps, workers=1)
    recs = records.load(deps.out_dir)
    c = _context(tmp_path, engine, {"S1": _gt("S1", 0.10), "G1": _gt("G1", 0.10)}, DOCS)
    pops = _populations(src)
    cache = deps.client.cache
    by = _rows(plan, recs, c, _material(DOCS, ROWS), cache, pops)
    assert {lab: (r["status"], r["replay_matches"], r["cache_misses"], r["sent"]) for lab, r in by.items()} == {
        "G1": ("correct", True, 0, True), "S1": ("correct", True, 0, True)}
    assert by["G1"]["own_usd"] == pytest.approx(CHARGE, abs=1e-12)  # one call at the table's list price

    g1 = next(r for r in recs if r["label"] == "G1")
    with sqlite3.connect(cache.path) as con:
        con.execute("DELETE FROM responses WHERE key=?", (g1["calls"][0]["cache_key"],))
    by = _rows(plan, recs, c, _material(DOCS, ROWS), cache, pops)
    assert (by["G1"]["cache_misses"], by["G1"]["replay_matches"]) == (1, False)
    assert (by["S1"]["cache_misses"], by["S1"]["replay_matches"]) == (0, True)
    s = score_mod.summarize(plan, list(by.values()), holdout.load(src.root))
    assert (s["replay_mismatches"], s["cache_misses"]) == (1, 1)


def _caching(send: Any, cache: ResponseCache) -> Any:
    """``send`` whose ok replies are stored in the response cache under their request's key, as a run stores them."""
    def call(messages: list[dict[str, str]], k: int) -> Attempt:
        a = send(messages, k)
        if a.status != "ok":
            return a
        s = plans.SETTINGS
        material, key = request_material(CHAT_URL, GLM, messages, max_tokens=s["max_tokens"], temperature=0.0,
                                         sample_index=0, reasoning=s["reasoning"], route=rp.price_of(GLM).route())
        cache.put(key, material, {"choices": [{"message": {"content": a.content}, "finish_reason": "stop"}],
                                  "usage": {"prompt_tokens": 100, "completion_tokens": 10}})
        return dataclasses.replace(a, cache_key=key)
    return call


def _inst(label: str, doc: str, pages: list[int]) -> dict[str, Any]:
    return {"label": label, "eiaid": 1, "doc_sha256": doc, "complexity": "TOU", "group": "short", "pages": pages,
            "page_source": "located", "locator_usd": 0.0}


def _record(arm: str, inst: dict[str, Any], docs: dict[str, list[str]], send: Any) -> dict[str, Any]:
    jr = job.run_job(arm, _material(docs)(inst), inst["pages"], send, TEMPLATES)
    return {"label": inst["label"], "eiaid": 1, **jr.record()}


@pytest.mark.parametrize(("energy_call", "refused", "failed"), [
    (lambda: Attempt(0, "refused", error="InstanceCapExceeded: worst case over the job's cap"), 1, 0),
    (lambda: Attempt(0, "failed", error="HTTP 400 bad request"), 0, 1),
])
def test_a_call_saved_without_a_reply_replays_as_saved_with_no_cache_lookup(tmp_path, engine, energy_call, refused,
                                                                            failed) -> None:
    cache = ResponseCache(tmp_path / "cache.sqlite")
    docs = {"dj": scripted_job.PAGE_TEXT}
    inst = _inst("J1", "dj", scripted_job.GIVEN)
    s = scripted_job.Script(identity=[scripted_job.IDENTITY], calendar=[scripted_job.CALENDAR], energy=[energy_call],
                            **{scripted_job.OTHER: [scripted_job.REST]})
    rec = _record("fixed", inst, docs, _caching(s, cache))
    plan = {"scoped": {"arm": "fixed"}, "instances": [inst], "kind": "subset"}
    c = _context(tmp_path, engine, {"J1": _gt("J1", 0.10)}, docs)
    row = _rows(plan, [rec], c, _material(docs), cache, {"short": plan})["J1"]
    assert (row["cache_misses"], row["replay_matches"], row["parts_missing"]) == (0, True, ["energy"])
    assert (row["cap_refused"], row["transport_failures"], row["sent"], row["cut_by_stop"]) == (refused, failed,
                                                                                                True, False)
    assert row["calls"] == 4  # the refused or failed energy call is not retried; the last sub-task is still sent


def test_a_wrong_price_gets_its_codes_and_siblings_come_from_the_population_plan(tmp_path, engine) -> None:
    # One document, two schedules: A's answer key prices energy at 0.12, B's at 0.10; A's output prices it at 0.10
    cache = ResponseCache(tmp_path / "cache.sqlite")
    docs = {"dab": ["Schedule A and B. Energy prices."]}
    a, b = _inst("A", "dab", [1]), _inst("B", "dab", [1])
    every = "+".join(KINDS)
    rec = _record("typed", a, docs, _caching(scripted_job.Script(**{every: [TYPED]}), cache))
    subset = {"scoped": {"arm": "typed"}, "instances": [a], "kind": "subset"}
    population = {"instances": [a, b]}
    c = _context(tmp_path, engine, {"A": _gt("A", 0.12), "B": _gt("B", 0.10)}, docs)
    row = _rows(subset, [rec], c, _material(docs), cache, {"short": population})["A"]
    assert (row["status"], row["components"], row["primary"], row["sibling_match"]) == (
        "incorrect", ["energy"], "wrong_value", True)
    assert _rows(subset, [rec], c, _material(docs), cache, {"short": subset})["A"]["sibling_match"] is None


def test_a_retried_calendar_that_renames_its_periods_is_scored_with_its_first_output_left_out(tmp_path,
                                                                                               engine) -> None:
    cache = ResponseCache(tmp_path / "cache.sqlite")
    docs = {"dr": scripted_job.PAGE_TEXT}
    inst = _inst("R1", "dr", scripted_job.GIVEN)
    gap = {"seasons": scripted_job.SEASONS, "periods": scripted_job.rules(off_summer_weekday=(0, 14))}
    renamed = {"seasons": scripted_job.SEASONS, "periods": scripted_job.rules("peak", "base")}
    s = scripted_job.Script(identity=[scripted_job.IDENTITY], calendar=[gap, renamed],
                            energy=[{"energy": scripted_job.energy("peak", "base")}],
                            **{scripted_job.OTHER: [scripted_job.REST]})
    rec = _record("fixed", inst, docs, _caching(s, cache))
    plan = {"scoped": {"arm": "fixed"}, "instances": [inst], "kind": "subset"}
    c = _context(tmp_path, engine, {"R1": _gt("R1", 0.10)}, docs)
    row = _rows(plan, [rec], c, _material(docs), cache, {"short": plan})["R1"]
    assert (row["first_status"], row["first_left_out"], row["flagged"]) == (None, "context_from_retried_part", True)
    assert (row["calendar_hour_retries"], row["retries_by_kind"], row["coverage_retries_outside_calendar"]) == (
        1, {"calendar": 1}, 0)
