"""A workers plan on an invented bench: the plan writers and their validator, the shrink rule on invented costs, the
run through the existing lifecycle with the scripted fake model (``tests/workers_world.py``), its $0 replay and
score, the run's independence from the answer key, and the report. No network, no key, no spend.

The bench: W1 (the four-page document; the critic's finding repairs it from the energy price alone to the full,
right program), W2 (one page: the compile reads 9.0¢ per kWh, the answer key says 12.0¢; every finding is dropped)
and W4 (a long document whose compile never parses) are dev tune; W5 (utility 9) is the dev holdout. Answer keys: W1
$10.00 a month and $0.10 per kWh, W2 $0.12 per kWh, W4 and W5 $0.08 per kWh.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from c0_world import FLAT, GOOD_L2, client, write_bench
from tariff_compiler import holdout, paths, viewer
from tariff_compiler.agent import score as agent_score
from tariff_compiler.data import urdb
from tariff_compiler.devrun import commands as dev_commands
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun.run import RunDeps
from tariff_compiler.engine.contract import Profile
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.models import price_for
from tariff_compiler.runs import lifecycle, records
from tariff_compiler.runs.preflight import Bench, RunRefused, load_bench
from tariff_compiler.spike import wiring as spike_wiring
from tariff_compiler.workers import commands, plans, report
from tariff_compiler.workers import run as run_mod
from tariff_compiler.workers import score as score_mod
from tariff_compiler.workers.instance import Material
from workers_world import DOC, Fake

DS = "deepseek/deepseek-v4.1-flash"


def _row(label: str, eiaid: int, n_pages: int, name: str, **more: Any) -> dict[str, Any]:
    return {"label": label, "eiaid": eiaid, "doc_sha256": label.lower(), "status": "gtr", "complexity": "flat",
            "approx_tokens": 300, "n_pages": n_pages, "utility": f"Synthetic {eiaid}", "sector": "Residential",
            "name": name} | more


ROWS = [_row("W1", 1, 4, "Schedule R"), _row("W2", 2, 1, "Schedule G", sector="Commercial"),
        _row("W4", 1, 3, "Schedule L", approx_tokens=25_000), _row("W5", 9, 1, "Schedule H")]
SPLIT = {"sha256": "S" * 64, "utilities": {"1": "dev", "2": "dev", "9": "dev"},
         "instances": {r["label"]: "dev" for r in ROWS}}
DOCS = {"w1": DOC, "w2": ["Schedule G. Energy 9.0¢ per kWh"],
        "w4": ["Schedule L. Energy Charge: 8.0¢ per kWh", "Schedule L terms.", "Index of schedules."],
        "w5": ["Schedule H. Energy 8.0¢ per kWh"]}


def _gt(label: str, rate: float, fixed: float | None = None) -> dict[str, Any]:
    r = next(x for x in ROWS if x["label"] == label)
    gt = {"label": label, "eiaid": r["eiaid"], "sector": r["sector"], "name": r["name"],
          "energyratestructure": [[{"rate": rate}]], "energyweekdayschedule": FLAT, "energyweekendschedule": FLAT}
    return gt | ({"fixedchargefirstmeter": fixed, "fixedchargeunits": "$/month"} if fixed else {})


GT = {"W1": _gt("W1", 0.10, 10.0), "W2": _gt("W2", 0.12), "W4": _gt("W4", 0.08), "W5": _gt("W5", 0.08)}


def world() -> Fake:
    def compile_reply(body: dict[str, Any]) -> str:
        user = body["messages"][1]["content"]
        if "Schedule G" in user:
            return GOOD_L2
        if "Schedule L" in user or "Schedule H" in user:
            return "no JSON"
        return Fake().compile_reply(body)
    return Fake(compile_reply=compile_reply)


@pytest.fixture(scope="module")
def engine():
    with BillEngine(cache_path=None, workers=1) as e:
        yield e


@pytest.fixture
def root(tmp_path) -> Path:
    r = tmp_path / "root"
    (r / "prereg").mkdir(parents=True)
    for rel in (plan_mod.PROMPT_PATH, plan_mod.PLAN_FILE, plans.LOCATOR_PROMPT, plans.CRITIC_PROMPT):
        shutil.copy(paths.ROOT / rel, r / rel)
    (r / holdout.HOLDOUT_FILE).write_text(json.dumps({"version": holdout.VERSION, "holdout_utilities": [9]}))
    write_bench(r, SPLIT, ROWS)
    return r


def desc(label: str) -> Any:
    r = next(x for x in ROWS if x["label"] == label)
    return {"utility": r["utility"], "eiaid": r["eiaid"], "sector": r["sector"], "schedule": r["name"]}


def _src(root: Path) -> plans.Sources:
    bench = Bench(SPLIT, ROWS, viewer.Index.build(SPLIT, ROWS), {})
    base = json.loads((root / plan_mod.PLAN_FILE).read_text())
    return plans.Sources(bench, frozenset({"9"}), base, lambda r: desc(r["label"]), DOCS.__getitem__, root)


def _deps(root: Path, tmp: Path, plan: dict[str, Any], transport: Any, budget: float = 1.50) -> RunDeps:
    b = load_bench(root)
    c = client(tmp, transport)
    c.ledger.set_budget("workers", budget)
    return RunDeps(plan=plan, split=b.split, index=b.index, descriptor_of=desc,
                   meta_of=lambda lab: Meta(utility_eia_id=desc(lab)["eiaid"], schedule_code="R",
                                            sector=desc(lab)["sector"]),
                   load_pages=DOCS.__getitem__, client=c, bench_sha256=b.sha256, out_dir=tmp / "out", root=root,
                   commit=lambda: ("c0ffee", False), lock=holdout.load(root), now=lambda: "2026-12-03T00:00:00+00:00")


def _tooling(tmp: Path, engine: BillEngine) -> run_mod.ToolDeps:
    np.save(tmp / "flat.npy", np.full(8760, 1.0))
    flat = [Profile("flat", str(tmp / "flat.npy"), np.full(8760, 1.0))]
    return run_mod.ToolDeps({"Residential": flat, "Commercial": flat}, engine.bills)


def _score(plan: dict[str, Any], deps: RunDeps, tooling: run_mod.ToolDeps, engine: BillEngine,
           gt: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    marker = lifecycle.read_marker(deps.out_dir)
    assert marker is not None

    def material(inst: Any) -> Material:
        return Material(inst["label"], DOCS[inst["doc_sha256"]], desc(inst["label"]), deps.meta_of(inst["label"]),
                        tooling.panels[desc(inst["label"])["sector"]])

    c = agent_score.Context((gt or GT).__getitem__, DOCS.__getitem__, tooling.panels.__getitem__, deps.meta_of,
                            lambda u, s: None, engine)
    recs = records.load(deps.out_dir)
    rp = commands.replay(plan, marker, deps.root, material, engine.bills)
    rows = score_mod.rows(plan, recs, c, rp, deps.client.cache)
    return rows, score_mod.summarize(plan, rows, recs, deps.holdout_lock())


# --- plans ----------------------------------------------------------------------------------------------------------

def test_the_tune_and_holdout_plans_split_the_dev_instances_and_state_their_worst_cases(root):
    plan = plans.build_tune_plan(_src(root))
    assert [i["label"] for i in plan["instances"]] == sorted(["W1", "W2", "W4"], key=plan_mod.sha_order)
    assert plans.validate_workers_plan(plan, root, "S" * 64) == []
    assert plan["shrink_order"] == ["critic_repair", "long_documents"] and plan["workers"]["model"] == DS
    # the rule's arithmetic by hand, for the one-page W2 (no locator) at DeepSeek's list price
    w2 = next(i for i in plan["instances"] if i["label"] == "W2")
    e, r = w2["compile_prompt_tokens_est_bound"], plan["workers"]["compiler"]["prompt"]["retry_overhead_tokens_est"]

    def call(est: int) -> float:
        return (est * 0.051 + 4096 * 0.567) / 1e6

    compile_usd = call(e) + call(e + 8192 + r)
    repair_usd = call(e + 8192 + r + 3000) + call(e + 8192 + r + 3000 + 8192 + r) + 0.003
    assert w2["worst_usd"] == pytest.approx({"locate": 0.0, "compile": compile_usd, "critic": 0.003,
                                             "repair": repair_usd})
    w1 = next(i for i in plan["instances"] if i["label"] == "W1")
    assert w1["worst_usd"]["locate"] == 0.002  # four pages: located
    # each instance at most its $ limit, $0.013: with the repair every one reaches it, without it none does
    assert all(sum(i["worst_usd"].values()) > 0.013 > sum(i["worst_usd"].values()) - i["worst_usd"]["repair"]
               for i in plan["instances"])
    assert plan["worst_case_usd"]["total"] == pytest.approx(3 * 0.013, abs=1e-6)
    assert plan["worst_case_usd"]["without_critic_repair"] == pytest.approx(
        sum(sum(i["worst_usd"].values()) - i["worst_usd"]["repair"] for i in plan["instances"]), abs=1e-6)
    assert plan["slice_usd"] == plan_mod.ceil_cents(plan["worst_case_usd"]["total"])
    w5_worst = plan["holdout_reserve_usd"]["with_critic_repair"]  # the holdout's one instance, W5
    hold = plans.build_holdout_plan(_src(root), 0, {"critic_repairs": 0})
    assert [i["label"] for i in hold["instances"]] == ["W5"] and hold["workers"]["machine"]["critic_repairs"] == 0
    assert plans.validate_workers_plan(hold, root, "S" * 64) == []
    assert hold["worst_case_usd"]["total"] == hold["worst_case_usd"]["without_critic_repair"] < w5_worst
    assert hold["holdout_reserve_usd"] == {"with_critic_repair": 0.0, "without_critic_repair": 0.0}


@pytest.mark.parametrize("change, code", [
    (lambda p: p["workers"]["critic"]["limits"].update(max_usd=0.05), "workers_settings_changed"),
    (lambda p: p["workers"]["machine"].update(critic_repairs=2), "workers_settings_changed"),
    (lambda p: p["models"][DS].update(max_tokens=8192), "model_settings_not_pinned"),
    (lambda p: p["instances"][0]["worst_usd"].update(repair=0.0), "worst_case_mismatch"),
    (lambda p: p["worst_case_usd"].update(total=0.01), "worst_case_mismatch"),
    (lambda p: p["workers"]["locator"]["prompt"].update(sha256="0" * 64), "locator_prompt_sha256_mismatch"),
    (lambda p: p["rules"].update(routing="the score routes"), "rules_changed"),
    (lambda p: p.update(shrink_order=["long_documents"]), "shrink_order_invalid"),
    (lambda p: p.update(run_dir="runs/elsewhere"), "run_dir_invalid"),
    (lambda p: p["instances"].reverse(), "instances_not_in_sha256_order"),
    (lambda p: p.update(kind="holdout", run_dir=plans.HOLDOUT_PLAN[1]), "holdout_side_wrong"),
])
def test_the_validator_refuses_a_changed_plan(root, change, code):
    plan = json.loads(json.dumps(plans.build_tune_plan(_src(root))))
    change(plan)
    assert code in plans.validate_workers_plan(plan, root, "S" * 64)


def _costs() -> dict[str, Any]:
    """Three instances with invented worst cases under the $0.013 limit: A short, B and C long (C the dearer);
    holdout reserves $0.005 with the repair, $0.002 without."""
    def inst(label: str, tokens: int, compile_usd: float) -> dict[str, Any]:
        return {"label": label, "approx_tokens": tokens,
                "worst_usd": {"locate": 0.001, "compile": compile_usd, "critic": 0.001, "repair": 0.003}}
    return {"instances": [inst("A", 500, 0.002), inst("B", 30_000, 0.002), inst("C", 40_000, 0.003)],
            "workers": {"machine": {"critic_repairs": 1}}, "shrink_order": ["critic_repair", "long_documents"],
            "holdout_reserve_usd": {"with_critic_repair": 0.005, "without_critic_repair": 0.002}}


@pytest.mark.parametrize("headroom, repair, dropped, worst", [
    (0.030, True, [], 0.022),  # 0.007 + 0.007 + 0.008 fits 0.030 - 0.005
    (0.025, False, [], 0.013),  # 0.022 > 0.020: the repair goes first; 0.004 + 0.004 + 0.005 fits 0.025 - 0.002
    (0.014, False, ["C"], 0.008),  # 0.013 > 0.012: then the dearer long document
    (0.009, False, ["C", "B"], 0.004),  # 0.008 > 0.007: then the other; a short one is never dropped
])
def test_the_shrink_rule_drops_the_critic_repair_first_then_long_documents_dearest_first(headroom, repair, dropped,
                                                                                         worst):
    f = run_mod.fit(_costs(), {}, lambda reserve: headroom - reserve, shrink=True, previous=None)
    assert (f.critic_repair, f.dropped) == (repair, dropped)
    assert plan_mod.kept_worst(_costs()["instances"], f.worst, f.dropped) == pytest.approx(worst)
    assert f.reserve_usd == (0.005 if repair else 0.002)


def test_an_instances_worst_case_is_at_most_its_dollar_limit():
    big = {"locate": 0.002, "compile": 0.008, "critic": 0.003, "repair": 0.009}
    assert (plans.job_worst(big, True), plans.job_worst(big, False)) == (0.013, 0.013)
    assert plans.job_worst(_costs()["instances"][0]["worst_usd"], True) == pytest.approx(0.007)


def test_without_shrink_nothing_is_dropped_and_a_resume_keeps_what_its_first_start_dropped():
    f = run_mod.fit(_costs(), {}, lambda reserve: 0.0, shrink=False, previous=None)
    assert (f.critic_repair, f.dropped, f.reserve_usd) == (True, [], 0.005)
    f = run_mod.fit(_costs(), {"A": {}}, lambda reserve: 100.0, shrink=True,
                    previous={"critic_repair": "dropped", "dropped_labels": "C"})
    assert (f.critic_repair, f.dropped, f.worst["A"]) == (False, ["C"], 0.0)
    assert f.pins() == {"critic_repair": "dropped", "dropped_instances": 1, "dropped_labels": "C"}


# --- the run, its replay and its score ------------------------------------------------------------------------------

def test_a_plan_runs_through_the_lifecycle_records_codes_only_and_scores_from_a_zero_dollar_replay(
        root, tmp_path, engine):
    plan = plans.build_tune_plan(_src(root))
    deps = _deps(root, tmp_path / "a", plan, world())
    tooling = _tooling(tmp_path, engine)
    out = run_mod.run_workers_plan(deps, tooling)
    marker = json.loads((deps.out_dir / "run_marker.json").read_text())
    assert (out["complete"], marker["status"], out["jobs"]) == (True, "completed", 3)
    assert out["decisions"] == {"abstain:compile_failed": 1, "accept:clean": 2}
    assert out["located"] == {"located": 2, "locate_skipped": 1}
    assert (out["critic_repairs"], out["findings_kept"], out["findings_dropped"]) == (1, 1, 7)
    calls = sorted(p.relative_to(deps.out_dir).as_posix() for p in (deps.out_dir / "calls").glob("*/*.json"))
    assert calls == ["calls/W1/deepseek.json", "calls/W2/deepseek.json", "calls/W4/deepseek.json"]
    text = "".join(p.read_text() for p in (deps.out_dir / "calls").glob("*/*.json"))
    assert not any(s in text for s in (*DOC, "Customer Charge", "9.0¢", "provenance", "fixed charge is missing"))
    assert deps.client.ledger.totals("workers").committed_usd > 0

    rows, s = _score(plan, deps, tooling, engine)  # from the response cache alone: nothing is sent
    by = {r["label"]: r for r in rows}
    assert {lab: r["status"] for lab, r in by.items()} == {"W1": "correct", "W2": "incorrect",
                                                           "W4": "compile_failed"}
    assert all(r["replay_matches"] and r["cache_misses"] == 0 for r in rows)
    assert (by["W1"]["status_before_repair"], by["W1"]["C"], by["W2"]["C"]) == ("incorrect", [0, 2], [0, 2])
    assert by["W2"]["S"] == [0.0, 0.0, 0.0] and by["W4"]["C"] == [1, 10]
    sig = s["by_length"]["all"]["signals"]
    assert sig["S"]["wrong_flagged"]["k"] == 0 and sig["S"]["auroc"] == 0.5  # one right, one wrong, both S = 0
    assert (s["routes"]["repaired"], s["routes"]["repair_before_after"]) == (1, {"incorrect->correct": 1})
    fix = s["critic_fix"]
    assert (fix["label"], fix["before"], fix["after"]) == ("W1", "incorrect", "correct")
    assert [t["reason"] for t in fix["transitions"]][2:4] == ["critic_findings", "critic_feedback"]
    per = s["by_length"]["all"]["per_worker"]
    p = price_for(DS)
    # W1: 4 locator calls, 2 + 2 critic calls; W4: 4 locator calls; each call 1000 in and 100 out
    assert per["locate"]["usd"] == pytest.approx(8 * p.usage_usd(1000, 100) / 3, abs=1e-9)
    assert per["critic"]["usd"] == pytest.approx(6 * p.usage_usd(1000, 100) / 3, abs=1e-9)


def test_a_failed_call_leaves_the_run_started_and_a_resume_reruns_only_that_job(root, tmp_path, engine):
    plan = plans.build_tune_plan(_src(root))

    class Outage(Fake):
        def post_json(self, url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
            if "Schedule G" in body["messages"][1]["content"]:
                return 503, {"error": {"code": 503, "message": "upstream unavailable"}}
            return world().post_json(url, body, timeout)

    deps = _deps(root, tmp_path / "a", plan, Outage())
    out = run_mod.run_workers_plan(deps, _tooling(tmp_path, engine))
    assert out["complete"] is False and [u["label"] for u in out["unfinished"]] == ["W2"]
    model = world()
    deps = _deps(root, tmp_path / "a", plan, model)  # the same ledger, cache and run directory
    out = run_mod.run_workers_plan(deps, _tooling(tmp_path, engine), resume=True)
    assert out["complete"] is True
    assert {b["messages"][1]["content"].count("Schedule G") > 0 for b in model.bodies} == {True}


def test_a_plan_over_its_room_is_refused_or_shrunk_and_the_marker_says_what_went(root, tmp_path, engine):
    plan = plans.build_tune_plan(_src(root))
    wc, reserve = plan["worst_case_usd"], plan["holdout_reserve_usd"]
    budget = wc["without_critic_repair"] + reserve["without_critic_repair"] + 0.001  # fits only without the repair
    with pytest.raises(RunRefused) as e:
        run_mod.run_workers_plan(_deps(root, tmp_path / "a", plan, world(), budget), _tooling(tmp_path, engine))
    assert e.value.reason == "worst_case_over_headroom"
    deps = _deps(root, tmp_path / "b", plan, world(), budget)
    out = run_mod.run_workers_plan(deps, _tooling(tmp_path, engine), shrink=True)
    assert out["marker"]["critic_repair"] == "dropped" and "dropped_instances" not in out["marker"]
    assert out["critic_repairs"] == 0 and out["decisions"]["accept:clean"] == 2


def test_two_benches_that_differ_only_in_their_answer_key_send_the_same_requests(root, tmp_path, engine, monkeypatch):
    """The run's own wiring (``utc dev-run --plan``: the bench, instance rows and documents under the project root)
    on two worlds whose answer keys differ in W1's rate: every request is the same byte for byte, while the scorer
    reading each answer key tells them apart."""
    plan = plans.build_tune_plan(_src(root))
    plan_path = root / plans.TUNE_PLAN[0]
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    monkeypatch.setattr(paths, "ROOT", root)
    monkeypatch.setattr(spike_wiring, "_pages_loader", lambda: DOCS.__getitem__)
    tooling = _tooling(tmp_path, engine)
    sent, statuses = [], []
    for i, rate in enumerate(("0.10", "0.12")):
        snapshot = [{"label": "W1", "eiaid": "1", "sector": "Residential", "name": "Schedule R",
                     "fixedchargefirstmeter": "10", "fixedchargeunits": "$/month",
                     "energyratestructure/period0/tier0rate": rate, "energyweekdayschedule": json.dumps(FLAT),
                     "energyweekendschedule": json.dumps(FLAT)}]
        monkeypatch.setattr(urdb, "iter_snapshot_rows", lambda s=snapshot: iter(s))
        model = world()
        c = client(tmp_path / str(i), model)
        c.ledger.set_budget("workers", 1.50)
        deps = dev_commands._run_deps(plan_path, tmp_path / f"out{i}", c, tmp_path / "spans.jsonl")
        deps.commit = lambda: ("c0ffee", False)  # the invented root is not a git checkout
        run_mod.run_workers_plan(deps, tooling)
        sent.append(sorted(json.dumps(b, sort_keys=True, ensure_ascii=False) for b in model.bodies))
        gt = {r["label"]: urdb.row_to_urdb_json(r) for r in urdb.iter_snapshot_rows()}
        rows, _ = _score(plan, deps, tooling, engine, GT | gt)
        statuses.append(next(r["status"] for r in rows if r["label"] == "W1"))
    assert sent[0] == sent[1] and len(sent[0]) == 2 * 4 + 2 + 4 + 2 + 1 + 2  # W1, W2, W4 (see the module text)
    assert statuses == ["correct", "incorrect"]


def test_the_holdout_plan_is_written_only_after_the_tune_run_and_at_its_settings(root, tmp_path, engine,
                                                                                  monkeypatch):
    monkeypatch.setattr(spike_wiring, "_pages_loader", lambda: DOCS.__getitem__)
    monkeypatch.setattr(commands, "_sources", lambda r: _src(r))
    with pytest.raises(RunRefused) as e:
        commands.plan_workers_holdout(root=root)
    assert e.value.reason == "tune_not_completed"
    plan = plans.build_tune_plan(_src(root))
    (root / plans.TUNE_PLAN[0]).write_text(json.dumps(plan, indent=2) + "\n")
    run_dir = root / plans.TUNE_PLAN[1]
    run_dir.mkdir(parents=True)
    (run_dir / "run_marker.json").write_text(json.dumps({"status": "completed", "plan_sha256": "p",
                                                         "critic_repair": "dropped"}))
    out = commands.plan_workers_holdout(root=root)
    hold = json.loads((root / plans.HOLDOUT_PLAN[0]).read_text())
    assert out["problems"] == [] and hold["workers"]["machine"]["critic_repairs"] == 0
    assert hold["tune_run"]["critic_repairs"] == 0 and [i["label"] for i in hold["instances"]] == ["W5"]


# --- the report -----------------------------------------------------------------------------------------------------

def test_the_report_renders_not_run_yet_rows_then_the_scored_rows_with_no_text(root, tmp_path, engine):
    page, facts = report.render(report.Inputs(None, None, None, None))
    assert facts == {"tune_planned": False, "tune_scored": False, "holdout_planned": False, "holdout_scored": False}
    assert page.count(report.NOT_RUN) == 2 + 3 + 9 + 9 + 12 + 3 and "Wilson 95%" in page
    plan = plans.build_tune_plan(_src(root))
    deps = _deps(root, tmp_path / "a", plan, world())
    tooling = _tooling(tmp_path, engine)
    run_mod.run_workers_plan(deps, tooling)
    _, s = _score(plan, deps, tooling, engine)
    s |= {"comparisons": {}, "run": {"status": "completed"}}
    page, facts = report.render(report.Inputs(plan, s, None, None))
    assert facts["tune_scored"] and "| all | 3 | 33.3% (1/3; 6.1–79.2%) |" in page
    assert "Instance `W1`" in page and "| 2 | Critic | Repair | critic_findings | kept=1, dropped=3 |" in page
    assert not any(t in page for t in (*DOC, "Customer Charge", "9.0¢"))
    assert report.results_page(plan, s).count("|") > 0
