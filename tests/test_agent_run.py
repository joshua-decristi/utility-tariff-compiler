"""An agent plan end to end on an invented bench through the existing run lifecycle, a scripted fake model and the
existing scorer: the run, its records and summary, the $0 replay of a finished run, the run's independence from the
answer key, the refusal order with the paid switch off, the shrink rule and the holdout reserve, the scores and the
comparisons on the same instances, and the report. No network, no key, no spend.

The world (``tests/scripted_world.py``): L1 (document d1, $10.00 a month and 10.0¢ per kWh) and L2 (d2, 9.0¢ per kWh, with
an instruction-like passage) are dev tune; L4 is a long document of the same utility as L1. The scripted model, on L1,
checks a program V2 flags, fixes it and submits the right one; on L2 it reads the page and submits a program at the
wrong price. Answer keys: L1 at $0.10 per kWh plus $10.00 a month, L2 at $0.09 per kWh.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agent_world import Model, tc
from scripted_world import BAD_L1, FLAT, GLM, GOOD_L1, GOOD_L2, PAGES, SPLIT, WRONG_L2, client, desc, write_bench
from tariff_compiler import holdout, paths, viewer
from tariff_compiler.agent import commands, plans, report, score
from tariff_compiler.agent.run import ToolDeps, run_agent_plan
from tariff_compiler.compiler import prompt as ir_prompt
from tariff_compiler.compiler.baselines import Attempt
from tariff_compiler.data import urdb
from tariff_compiler.devrun import commands as dev_commands
from tariff_compiler.devrun import plan as dev_plan
from tariff_compiler.devrun.run import RunDeps, run_dev
from tariff_compiler.engine.contract import Profile
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.client import estimate_prompt_tokens
from tariff_compiler.runs import records, stats
from tariff_compiler.runs.preflight import Bench, DocumentUnavailable, RunRefused, load_bench
from tariff_compiler.spike import wiring as spike_wiring

ROWS = [
    {"label": "L1", "eiaid": 1, "doc_sha256": "d1", "status": "gtr", "complexity": "flat", "approx_tokens": 30,
     "n_pages": 2, "utility": "Synthetic Light", "sector": "Residential", "name": "Schedule R"},
    {"label": "L2", "eiaid": 2, "doc_sha256": "d2", "status": "gtr", "complexity": "flat", "approx_tokens": 30,
     "n_pages": 1, "utility": "Synthetic Power", "sector": "Commercial", "name": "Schedule G"},
    {"label": "L4", "eiaid": 1, "doc_sha256": "d4", "status": "gtr", "complexity": "flat", "approx_tokens": 25_000,
     "n_pages": 1, "utility": "Synthetic Light", "sector": "Residential", "name": "Schedule L"},
]
SPLIT4 = SPLIT | {"instances": SPLIT["instances"] | {"L4": "dev"}}
DOCS = PAGES | {"d4": ["Schedule L. Energy Charge: 8.0¢ per kWh"]}
GT = {"L1": {"label": "L1", "eiaid": 1, "sector": "Residential", "name": "Schedule R", "fixedchargefirstmeter": 10.0,
             "fixedchargeunits": "$/month", "energyratestructure": [[{"rate": 0.10}]], "energyweekdayschedule": FLAT,
             "energyweekendschedule": FLAT},
      "L2": {"label": "L2", "eiaid": 2, "sector": "Commercial", "name": "Schedule G",
             "energyratestructure": [[{"rate": 0.09}]], "energyweekdayschedule": FLAT, "energyweekendschedule": FLAT}}


def script_for(body: dict[str, Any]) -> list[Any]:
    task = body["messages"][1]["content"]
    if "Schedule R" in task:
        return [[tc(0, "read_page", {"page": 2})], [tc(1, "check", {"program": BAD_L1})],
                [tc(2, "bill", {"program": GOOD_L1, "load_id": "flat"})], [tc(3, "check", {"program": GOOD_L1})],
                [tc(4, "submit", {"program": GOOD_L1})]]
    if "Schedule G" in task:
        return [[tc(0, "read_page", {"page": 1})], [tc(1, "submit", {"program": WRONG_L2})]]
    return [[tc(0, "submit", {"program": "{}"})]]


class World(Model):
    def __init__(self) -> None:
        super().__init__([])

    def post_json(self, url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
        self.script = script_for(body)
        return super().post_json(url, body, timeout)


class Disabled:
    def post_json(self, *a: Any) -> Any:
        raise AssertionError("a replay must not send")


@pytest.fixture(scope="module")
def engine():
    with BillEngine(cache_path=None, workers=1) as e:
        yield e


@pytest.fixture
def root(tmp_path) -> Path:
    r = tmp_path / "root"
    (r / "prereg").mkdir(parents=True)
    for rel in ("prereg/agent-prompt-v0.md", "prereg/m3-ir-prompt.md"):
        shutil.copy(paths.ROOT / rel, r / rel)
    (r / holdout.HOLDOUT_FILE).write_text(json.dumps({"version": holdout.VERSION, "holdout_utilities": [9]}))
    write_bench(r, SPLIT4, ROWS)
    return r


def _plan(root: Path, labels: tuple[str, ...] = ("L1", "L2")) -> dict[str, Any]:
    rows = [r for r in ROWS if r["label"] in labels]
    bench = Bench(SPLIT4, rows, viewer.Index.build(SPLIT4, ROWS), {})
    baselines_plan = json.loads((paths.ROOT / "prereg/m3-dev-plan.json").read_text())
    return plans.build_tune_plan(plans.Sources(bench, frozenset({"9"}), baselines_plan, root), GLM, 0, {"driver": GLM})


def _deps(root: Path, tmp: Path, plan: dict[str, Any], transport: Any, budget: float = 1.50) -> RunDeps:
    b = load_bench(root)
    by = {r["label"]: r for r in ROWS}
    c = client(tmp, transport)
    c.ledger.set_budget("agent", budget)
    return RunDeps(plan=plan, split=b.split, index=b.index, descriptor_of=lambda lab: desc(by[lab]),
                   meta_of=lambda lab: Meta(utility_eia_id=by[lab]["eiaid"], schedule_code="R",
                                            sector=by[lab]["sector"]),
                   load_pages=DOCS.__getitem__, client=c, bench_sha256=b.sha256, out_dir=tmp / "out", root=root,
                   commit=lambda: ("c0ffee", False), lock=holdout.load(root), now=lambda: "2026-12-03T00:00:00+00:00")


def _tooling(tmp: Path, engine: BillEngine) -> ToolDeps:
    np.save(tmp / "flat.npy", np.full(8760, 1.0))
    flat = [Profile("flat", str(tmp / "flat.npy"), np.full(8760, 1.0))]
    return ToolDeps({"Residential": flat, "Commercial": flat}, engine.bills)


def _context(tooling: ToolDeps, engine: BillEngine, existing: score.Existing | None = None) -> score.Context:
    return score.Context(GT.__getitem__, DOCS.__getitem__, tooling.panels.__getitem__, lambda lab: None,
                         lambda u, s: None, engine, existing or {})


def test_a_plan_runs_through_the_lifecycle_records_codes_only_and_replays_at_zero(root, tmp_path, engine):
    plan = _plan(root)
    model = World()
    deps = _deps(root, tmp_path / "a", plan, model)
    out = run_agent_plan(deps, _tooling(tmp_path, engine))
    marker = json.loads((deps.out_dir / "run_marker.json").read_text())
    assert (out["complete"], marker["status"], marker["preflight_worst_case_usd"]) == (True, "completed", 0.02)
    glm = out["by_model"][GLM]
    assert (glm["jobs"], glm["valid"], glm["turns"], glm["steps"], glm["instruction_hits"]) == (2, 2, 7, 7, 1)
    assert glm["prompt_tokens_over_estimate"] == 0  # every prompt here estimates over the 1000 tokens reported
    assert len(model.bodies) == 7 and deps.client.ledger.totals("agent").committed_usd > 0
    saved = (deps.out_dir / "calls").glob("*/*.json")
    text = "".join(p.read_text() for p in saved)
    assert not any(s in text for s in ("Energy Charge", "Ignore all", '"seasons"'))  # no page text, no program
    # the same plan again, in a run directory of its own, with nothing to send to: every call replays at $0
    again = _deps(root, tmp_path / "a", plan, Disabled())
    again.out_dir = tmp_path / "replay"
    out2 = run_agent_plan(again, _tooling(tmp_path, engine))
    assert out2["by_model"][GLM]["cached_turns"] == 7 and out2["by_model"][GLM]["charged_usd"] == 0.0
    keep = ("valid", "ends", "turns", "steps", "prompt_tokens", "completion_tokens", "usd")
    assert {k: out2["by_model"][GLM][k] for k in keep} == {k: glm[k] for k in keep}
    with pytest.raises(RunRefused) as e:
        run_agent_plan(deps, _tooling(tmp_path, engine))
    assert e.value.reason == "already_run"


def _snapshot(l1_rate: str) -> list[dict[str, str]]:
    """The answer key as the URDB snapshot holds it (flattened rows of strings): L1 at ``l1_rate`` $/kWh plus $10.00 a
    month, L2 at $0.09 per kWh."""
    flat = json.dumps(FLAT)
    return [{"label": "L1", "eiaid": "1", "sector": "Residential", "name": "Schedule R", "fixedchargefirstmeter": "10",
             "fixedchargeunits": "$/month", "energyratestructure/period0/tier0rate": l1_rate,
             "energyweekdayschedule": flat, "energyweekendschedule": flat},
            {"label": "L2", "eiaid": "2", "sector": "Commercial", "name": "Schedule G",
             "energyratestructure/period0/tier0rate": "0.09", "energyweekdayschedule": flat,
             "energyweekendschedule": flat}]


def test_two_benches_that_differ_only_in_their_answer_key_send_the_same_requests(root, tmp_path, engine, monkeypatch):
    """The run's own wiring (``utc dev-run --plan``: the bench, instance rows and documents under the project root)
    on two worlds whose answer keys differ in L1's rate: every request, and so every tool result the model was sent,
    is the same byte for byte, while the scorer reading each answer key tells them apart."""
    plan = _plan(root)
    plan_path = root / plans.tune_plan(0)[0]
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    monkeypatch.setattr(paths, "ROOT", root)
    monkeypatch.setattr(spike_wiring, "_pages_loader", lambda: DOCS.__getitem__)
    tooling = _tooling(tmp_path, engine)
    sent, statuses = [], []
    for i, rate in enumerate(("0.10", "0.12")):
        monkeypatch.setattr(urdb, "iter_snapshot_rows", lambda rate=rate: iter(_snapshot(rate)))
        model = World()
        c = client(tmp_path / str(i), model)
        c.ledger.set_budget("agent", 1.50)
        deps = dev_commands._run_deps(plan_path, tmp_path / f"out{i}", c, tmp_path / "spans.jsonl")
        deps.commit = lambda: ("c0ffee", False)  # the invented root is not a git checkout
        run_agent_plan(deps, tooling)
        sent.append(sorted(json.dumps(b, sort_keys=True, ensure_ascii=False) for b in model.bodies))  # jobs interleave
        gt = {r["label"]: urdb.row_to_urdb_json(r) for r in urdb.iter_snapshot_rows()}
        ctx = score.Context(gt.__getitem__, DOCS.__getitem__, tooling.panels.__getitem__, lambda lab: None,
                            lambda u, s: None, engine)
        rows, _ = score.agent_rows(plan, records.load(deps.out_dir), ctx, c.cache)
        statuses.append({r["label"]: r["status"] for r in rows})
    assert sent[0] == sent[1] and len(sent[0]) == 7 and sum('"role": "tool"' in b for b in sent[0]) == 5
    assert statuses == [{"L1": "correct", "L2": "incorrect"}, {"L1": "incorrect", "L2": "incorrect"}]


def test_a_program_submitted_with_its_arguments_as_an_object_is_scored(root, tmp_path, engine):
    """A provider may return a tool call's arguments as a JSON object instead of its text: the loop takes either, and
    so must the scorer reading the submitted program back from the cache."""
    class ObjectArguments(World):
        def post_json(self, url, body, timeout):
            status, reply = super().post_json(url, body, timeout)
            for c in reply["choices"][0]["message"].get("tool_calls") or []:
                c["function"]["arguments"] = json.loads(c["function"]["arguments"])
            return status, reply

    plan = _plan(root)
    deps = _deps(root, tmp_path / "a", plan, ObjectArguments())
    tooling = _tooling(tmp_path, engine)
    run_agent_plan(deps, tooling)
    rows, missing = score.agent_rows(plan, records.load(deps.out_dir), _context(tooling, engine), deps.client.cache)
    assert missing == 0 and {r["label"]: r["status"] for r in rows} == {"L1": "correct", "L2": "incorrect"}


def test_a_sent_prompt_over_its_estimate_is_counted_for_review(root, tmp_path, engine):
    model = World()
    model.usage = {"prompt_tokens": 50_000, "completion_tokens": 100}  # more than any of these prompts estimates
    out = run_agent_plan(_deps(root, tmp_path / "a", _plan(root), model), _tooling(tmp_path, engine))
    assert out["by_model"][GLM]["prompt_tokens_over_estimate"] == 7


def test_an_outage_leaves_the_run_started_and_a_resume_reruns_only_the_failed_job(root, tmp_path, engine):
    class Outage(World):
        def post_json(self, url, body, timeout):
            if "Schedule G" in body["messages"][1]["content"]:
                return 503, {"error": {"code": 503, "message": "upstream unavailable"}}
            return super().post_json(url, body, timeout)

    plan = _plan(root)
    deps = _deps(root, tmp_path / "a", plan, Outage())
    out = run_agent_plan(deps, _tooling(tmp_path, engine))
    assert (out["complete"], out["marker"]["status"], [u["end"] for u in out["unfinished"]]) == (
        False, "started", ["call_failed:http_503"])
    kept = (deps.out_dir / "calls" / "L1" / "z-ai.json").read_text()
    model = World()
    deps.client._transport = model
    out = run_agent_plan(deps, _tooling(tmp_path, engine), resume=True)
    assert (out["complete"], out["marker"]["status"], out["marker"]["resumes"]) == (True, "completed", 1)
    assert (deps.out_dir / "calls" / "L1" / "z-ai.json").read_text() == kept  # kept as it was, not replayed
    assert {b["messages"][1]["content"].split("Schedule: ")[1][:10] for b in model.bodies} == {"Schedule G"}


def test_a_resume_counts_finished_jobs_at_zero_and_keeps_the_long_documents_its_first_start_dropped(
        root, tmp_path, engine):
    """Three jobs at $0.01 each against a $0.0205 sub-budget: under --shrink the first start drops the long L4
    ($0.02 left). L2's outage leaves the run started after L1 spent and L2's failed call kept its reservation, so the
    room is under the $0.02 the first start ran on. The resume, without --shrink, owes only L2's $0.01: L1 finished
    and L4 stays dropped, as the marker says."""
    class Outage(World):
        def post_json(self, url, body, timeout):
            if "Schedule G" in body["messages"][1]["content"]:
                return 503, {"error": {"code": 503, "message": "upstream unavailable"}}
            return super().post_json(url, body, timeout)

    plan = _plan(root, ("L1", "L2", "L4"))
    deps = _deps(root, tmp_path / "a", plan, Outage(), budget=0.0205)
    out = run_agent_plan(deps, _tooling(tmp_path, engine), shrink=True)
    assert (out["complete"], out["marker"]["dropped_instances"], out["marker"]["dropped_labels"]) == (False, 1, "L4")
    assert deps.client.ledger.totals("agent").headroom_usd < 0.02  # the first start's worst case no longer fits
    model = World()
    deps.client._transport = model
    out = run_agent_plan(deps, _tooling(tmp_path, engine), resume=True)
    assert (out["complete"], out["marker"]["status"], out["marker"]["preflight_worst_case_usd"]) == (
        True, "completed", 0.01)
    assert (out["marker"]["dropped_instances"], out["marker"]["dropped_labels"]) == (1, "L4")
    assert {b["messages"][1]["content"].split("Schedule: ")[1][:10] for b in model.bodies} == {"Schedule G"}
    assert sorted(p.parent.name for p in (deps.out_dir / "calls").glob("*/*.json")) == ["L1", "L2"]


def test_a_plan_over_its_room_is_refused_or_shrunk_by_dropping_its_long_documents(root, tmp_path, engine):
    """Three jobs at $0.01 each against a $0.035 sub-budget less a $0.01 holdout reserve: $0.025 of room."""
    plan = _plan(root, ("L1", "L2", "L4")) | {"reserve_usd": 0.01}
    with pytest.raises(RunRefused) as e:
        run_agent_plan(_deps(root, tmp_path / "a", plan, World(), budget=0.035), _tooling(tmp_path, engine))
    assert (e.value.reason, e.value.detail["headroom_usd"]) == ("worst_case_over_headroom", 0.025)
    deps = _deps(root, tmp_path / "b", plan, World(), budget=0.035)
    out = run_agent_plan(deps, _tooling(tmp_path, engine), shrink=True)
    assert out["jobs"] == 2 and out["marker"]["dropped_instances"] == 1
    assert sorted(p.parent.name for p in (deps.out_dir / "calls").glob("*/*.json")) == ["L1", "L2"]
    whole = plan | {"shrink_order": ["whole_run"]}  # the second revision is refused instead of shrunk
    with pytest.raises(RunRefused) as e:
        run_agent_plan(_deps(root, tmp_path / "c", whole, World(), budget=0.035), _tooling(tmp_path, engine),
                       shrink=True)
    assert e.value.reason == "worst_case_over_headroom"


def test_with_the_paid_switch_off_every_document_is_loaded_before_the_run_is_refused(root, tmp_path, engine):
    """A $0 invocation of a paid plan checks every document first: with the switch off (no transport) a run whose
    documents all load is refused ``paid_calls_disabled`` after loading each one, and a run with a missing document
    is refused ``document_unavailable`` instead, both before any marker is written."""
    plan = _plan(root)
    deps = _deps(root, tmp_path / "a", plan, None)
    loaded: list[str] = []
    deps.load_pages = lambda sha: loaded.append(sha) or DOCS[sha]
    with pytest.raises(RunRefused) as e:
        run_agent_plan(deps, _tooling(tmp_path, engine))
    assert (e.value.reason, sorted(loaded)) == ("paid_calls_disabled", ["d1", "d2"])
    assert not (deps.out_dir / "run_marker.json").exists()

    def missing(sha: str) -> list[str]:
        if sha == "d2":
            raise DocumentUnavailable("extract_error")
        return DOCS[sha]
    deps = _deps(root, tmp_path / "b", plan, None)
    deps.load_pages = missing
    with pytest.raises(RunRefused) as e:
        run_agent_plan(deps, _tooling(tmp_path, engine))
    assert (e.value.reason, e.value.detail) == ("document_unavailable", [{"label": "L2", "cause": "extract_error"}])
    assert not (deps.out_dir / "run_marker.json").exists()


class Reply:
    """Answers every request with the same program text, and keeps each request's body."""

    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []

    def post_json(self, url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
        self.bodies.append(body)
        return 200, {"choices": [{"message": {"role": "assistant", "content": GOOD_L1}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 1000, "completion_tokens": 100}, "provider": "Relace"}


def test_the_equal_spend_run_drops_its_long_documents_to_fit(root, tmp_path):
    """Through the single-call runner: three samples of B2 per instance, each instance's worst case from its real
    prompt; a sub-budget $0.005 over the short instances' worst case, so under the whole one. The whole plan is
    refused; under --shrink the long document L4 goes and L1, L2 run."""
    template = ir_prompt.load_template(root / dev_plan.PROMPT_PATH)
    bench = Bench(SPLIT4, ROWS, viewer.Index.build(SPLIT4, ROWS), {})
    baselines_plan = json.loads((paths.ROOT / "prereg/m3-dev-plan.json").read_text())
    src = plans.Sources(bench, frozenset({"9"}), baselines_plan, root)
    plan = plans.build_equal_spend_plan(src, GLM, lambda r: dev_plan.first_prompt_est(template, r, desc(r)))
    retry = ir_prompt.retry_overhead_tokens(template)

    def worst(row: dict[str, Any]) -> float:
        est = estimate_prompt_tokens(ir_prompt.build_messages(template, desc(row), DOCS[row["doc_sha256"]]))
        return 3 * dev_plan.call_worst_usd(GLM, est, retry, 1, 16384)

    w = {r["label"]: worst(r) for r in ROWS}
    assert w["L4"] > 0.005  # so the whole plan does not fit and dropping L4 brings the rest under the headroom
    budget = w["L1"] + w["L2"] + 0.005
    model = Reply()
    deps = _deps(root, tmp_path / "a", plan, model, budget=budget)
    with pytest.raises(RunRefused) as e:
        run_dev(deps, workers=1, validate=plans.validate_equal_spend_plan)
    assert (e.value.reason, model.bodies) == ("worst_case_over_headroom", [])
    assert e.value.detail["headroom_usd"] == pytest.approx(budget, abs=1e-6)
    out = run_dev(deps, workers=1, validate=plans.validate_equal_spend_plan, shrink=True)
    marker = json.loads((deps.out_dir / "run_marker.json").read_text())
    assert (out["jobs"], marker["dropped_instances"], marker["dropped_labels"]) == (6, 1, "L4")
    assert marker["preflight_worst_case_usd"] == pytest.approx(w["L1"] + w["L2"], abs=1e-6)
    sent = {b["messages"][1]["content"].split("Schedule: ")[1][:10] for b in model.bodies}
    assert sent == {"Schedule R", "Schedule G"}
    assert sorted(p.parent.name for p in (deps.out_dir / "calls").glob("*/*.json")) == ["L1"] * 3 + ["L2"] * 3


def test_a_resumed_equal_spend_run_sends_only_its_failed_job_and_keeps_its_long_documents_dropped(root, tmp_path):
    """The equal-spend run starts under --shrink with room for the short instances only, so L4 goes; the first L2
    request meets an outage. The resume, without --shrink, sends that one job: the five finished ones replay from the
    cache at $0, L4 stays out as the marker says, and the worst case owed is one L2 sample's."""
    template = ir_prompt.load_template(root / dev_plan.PROMPT_PATH)
    bench = Bench(SPLIT4, ROWS, viewer.Index.build(SPLIT4, ROWS), {})
    baselines_plan = json.loads((paths.ROOT / "prereg/m3-dev-plan.json").read_text())
    src = plans.Sources(bench, frozenset({"9"}), baselines_plan, root)
    plan = plans.build_equal_spend_plan(src, GLM, lambda r: dev_plan.first_prompt_est(template, r, desc(r)))
    retry = ir_prompt.retry_overhead_tokens(template)

    def sample_worst(row: dict[str, Any]) -> float:
        est = estimate_prompt_tokens(ir_prompt.build_messages(template, desc(row), DOCS[row["doc_sha256"]]))
        return dev_plan.call_worst_usd(GLM, est, retry, 1, 16384)

    w = {r["label"]: sample_worst(r) for r in ROWS}

    class Outage(Reply):
        failed = False

        def post_json(self, url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
            if "Schedule G" in body["messages"][1]["content"] and not self.failed:
                self.failed = True
                return 503, {"error": {"code": 503, "message": "upstream unavailable"}}
            return super().post_json(url, body, timeout)

    deps = _deps(root, tmp_path / "a", plan, Outage(), budget=3 * (w["L1"] + w["L2"]) + 0.005)
    run_dev(deps, workers=1, validate=plans.validate_equal_spend_plan, shrink=True)
    marker = json.loads((deps.out_dir / "run_marker.json").read_text())
    assert (marker["status"], marker["dropped_instances"], marker["dropped_labels"]) == ("started", 1, "L4")
    model = Reply()
    deps.client._transport = model
    run_dev(deps, workers=1, validate=plans.validate_equal_spend_plan, resume=True)
    marker = json.loads((deps.out_dir / "run_marker.json").read_text())
    assert (marker["status"], marker["resumes"], marker["dropped_instances"], marker["dropped_labels"]) == (
        "completed", 1, 1, "L4")
    assert marker["preflight_worst_case_usd"] == pytest.approx(w["L2"], abs=1e-6)
    assert [b["messages"][1]["content"].split("Schedule: ")[1][:10] for b in model.bodies] == ["Schedule G"]
    assert sorted(p.parent.name for p in (deps.out_dir / "calls").glob("*/*.json")) == ["L1"] * 3 + ["L2"] * 3


def _job(label: str, eiaid: int, steps: list[dict[str, Any]], end: str = "submitted", valid: bool = True
         ) -> dict[str, Any]:
    trace = [{"turn": 1, "cache_key": "k"}] + [{"step": i + 1, "turn": 1, **e} for i, e in enumerate(steps)]
    return {"label": label, "eiaid": eiaid, "model": GLM, "outcome": {"end": end, "valid": valid, "trace": trace}}


def test_the_self_correction_trace_is_the_first_tune_job_in_plan_order_that_a_check_or_bill_corrected(root):
    lock = holdout.Lock(frozenset({"9"}), True)
    fixed = [{"tool": "check", "program": "p1", "clean": False}, {"tool": "check", "program": "p2", "clean": True}]
    billed = [{"tool": "bill", "program": "p1", "error": "not_runnable"}, {"tool": "check", "program": "p2",
                                                                         "clean": True}]
    same = [{"tool": "bill", "program": "p1", "error": "unknown_load"}, {"tool": "check", "program": "p1",
                                                                       "clean": True}]
    jobs = [_job("A", 1, same), _job("B", 9, fixed), _job("C", 1, fixed, valid=False), _job("D", 1, billed),
            _job("E", 1, fixed)]
    found = score.self_correction(jobs, ["A", "B", "C", "E", "D"], lock)
    assert found is not None and found["label"] == "E"  # A: same program; B: holdout; C: invalid submit
    assert score.self_correction(jobs[:4], ["A", "B", "C", "D"], lock)["label"] == "D"
    assert score.self_correction(jobs[:3], ["A", "B", "C"], lock) is None


def test_scores_compare_the_agent_with_the_single_call_and_self_consistency_on_the_same_instances(
        root, tmp_path, engine):
    model = World()
    model.usage = model.usage | {"cost": 0.0001}  # the provider's charge per reply, over its $0.00004375 list price
    tooling = _tooling(tmp_path, engine)
    earlier = _deps(root, tmp_path / "a", _plan(root, ("L1",)), model)
    earlier.out_dir = tmp_path / "earlier"
    run_agent_plan(earlier, tooling)  # L1's replies are in the cache before the scored run
    plan = _plan(root)
    deps = _deps(root, tmp_path / "a", plan, model)
    run_agent_plan(deps, tooling)
    recs = records.load(deps.out_dir)
    def ok(content: str) -> list[Attempt]:
        return [Attempt(0, "ok", content=content, finish_reason="stop", prompt_tokens=1000, completion_tokens=100)]

    existing = {("L1", GLM, 0): ok(GOOD_L1), ("L2", GLM, 0): ok(GOOD_L2), ("L1", GLM, 1): ok(GOOD_L1),
                ("L1", GLM, 2): ok(BAD_L1)}
    c = _context(tooling, engine, existing)
    rows, missing = score.agent_rows(plan, recs, c, deps.client.cache)
    assert missing == 0 and sorted((r["label"], r["status"], r["end"]) for r in rows) == [
        ("L1", "correct", "submitted"), ("L2", "incorrect", "submitted")]
    s = score.summarize(plan, rows, recs, c, deps.lock)
    # what the driver rule reads: L1 replayed from the cache is charged $0; L2's two replies $0.0001 each
    assert s["by_model"] == {GLM: {"jobs": 2, "valid": 2, "charged_usd": 0.0002}}
    l2 = next(r for r in rows if r["label"] == "L2")
    invalid = l2 | {"valid": False}  # a submitted program that fails V0 or V1 is a job, not a valid submission
    assert score.by_model([*rows, invalid])[GLM] == {"jobs": 3, "valid": 2, "charged_usd": 0.0004}
    agent = s["by_length"]["all"][GLM]
    assert agent["correct_at_full_coverage"] == {"k": 1, "n": 2, "rate": 0.5, "wilson95": [0.0945, 0.9055]}
    assert (agent["valid_submissions"], agent["steps_per_instance"], agent["turns_per_instance"]) == (2, 3.5, 3.5)
    assert s["single_call"]["all"][GLM]["correct_at_full_coverage"]["k"] == 2
    turn = (1000 * 0.0356 + 100 * 0.0815) / 1e6  # one reply's list price: L1 took 5, L2 2, each single call one
    basis = s["cost_basis"]
    assert (basis["n"], basis["short"], basis["long"]) == (2, 2, 0)
    assert basis["agent_usd_per_instance"] == pytest.approx(3.5 * turn)
    assert basis["single_usd_per_instance"] == pytest.approx(turn)
    sc = s["self_consistency_existing"]["all"][GLM]  # only L1 has all three samples; two of them agree
    assert (sc["n"], sc["correct_at_full_coverage"]["k"]) == (1, 1)
    assert sc["usd_per_instance"] == pytest.approx(3 * (1000 * 0.0356 + 100 * 0.0815) / 1e6)
    assert (s["scored_labels"], s["correct_labels"]) == (["L1", "L2"], ["L1"])
    totals = score.summarize(plan | {"kind": "holdout"}, rows, recs, c, deps.lock)["holdout_totals"]["all"][GLM]
    assert (totals["n"], totals["correct"], totals["hard_fail"]) == (2, 1, 0)
    assert "correct_at_full_coverage" not in totals  # counts only, no rate
    trace = s["self_correction"]
    assert trace["label"] == "L1" and [e.get("tool") for e in trace["trace"] if "step" in e] == [
        "read_page", "check", "bill", "check", "submit"]
    # an answer key the program does not match changes the score (the run itself is shown not to depend on the answer
    # key by the two-bench test above)
    c2 = score.Context(lambda lab: GT[lab] | {"energyratestructure": [[{"rate": 0.11}]]}, DOCS.__getitem__,
                       c.panel_for, c.meta_for, c.eia_price_for, engine)
    assert {r["status"] for r in score.agent_rows(plan, recs, c2, deps.client.cache)[0]} == {"incorrect"}


def test_the_report_renders_not_run_yet_rows_and_a_declined_baseline_and_holds_no_text(root, tmp_path, engine):
    page, facts = report.render(report.Inputs(None, None, {0: (None, None), 1: (None, None), 2: (None, None)},
                                              None, None, None, None))
    assert facts == {"driver": None, "tune_scored": [], "holdout_scored": False, "equal_spend": None}
    assert page.count(report.NOT_RUN) >= 9 and "Wilson 95%" in page
    plan = _plan(root)
    deps = _deps(root, tmp_path / "a", plan, World())
    tooling = _tooling(tmp_path, engine)
    run_agent_plan(deps, tooling)
    recs = records.load(deps.out_dir)
    c = _context(tooling, engine)
    s = score.summarize(plan, score.agent_rows(plan, recs, c, deps.client.cache)[0], recs, c, deps.lock)
    decision = plans.equal_spend_decision(0.01, 0.001, plans.BaselineFit(0.0, 0.0, 0, 0), 1.0)
    page, facts = report.render(report.Inputs(None, None, {0: (plan, s), 1: (None, None), 2: (plan, None)}, None,
                                              None, decision, None))
    assert facts["driver"] == GLM and facts["equal_spend"] == "no_equal_spend_baseline"
    # a revision with a plan and no score, before any holdout plan, may still run
    assert "| all | Agent, prompt v2 | — | not run yet |" in page
    assert "| all | Agent, prompt v0 | 2 | 50.0% (1/2; 9.5–90.5%) |" in page
    assert page.count(report.NO_BASELINE) == 4  # three length rows and the decision
    assert "Instance `L1`" in page and "| 5 | 5 | submit |" in page
    assert not any(t in page for t in ("Energy Charge", "Ignore all", "Customer Charge"))


def _length_row(k: int, n: int, usd: float) -> dict[str, Any]:
    return {"n": n, "correct_at_full_coverage": stats.rate(k, n), "hard_fail": stats.rate(1, n),
            "prompt_tokens_per_instance": 1000.0, "completion_tokens_per_instance": 100.0, "usd_per_instance": usd,
            "steps_per_instance": 4.0}


def test_the_report_command_reads_each_committed_file_from_its_own_path(tmp_path):
    """Invented plans, scores and the decision at the paths the plans module names, each with numbers found in no
    other file: every row of the page comes from its own file."""
    root = tmp_path / "root"

    def put(rel: str, body: dict[str, Any]) -> None:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(json.dumps(body))

    ds = "deepseek/deepseek-v4.1-flash"
    put(plans.DRIVER_PLAN[0], {"selection": {"n": 10}, "calls_per_instance": [{"model": GLM}, {"model": ds}]})
    put(f"{plans.DRIVER_PLAN[1]}/score.json", {"by_model": {GLM: {"jobs": 10, "valid": 7, "charged_usd": 0.012345},
                                                            ds: {"jobs": 10, "valid": 6, "charged_usd": 0.023456}}})
    for v in (0, 1, 2):  # v2 is committed with its plan and never scored
        put(plans.tune_plan(v)[0], {"calls_per_instance": [{"model": GLM}]})
    trace = [{"turn": 1, "cache_key": "k"}, {"step": 1, "turn": 1, "tool": "check", "clean": False}]
    put(f"{plans.tune_plan(0)[1]}/score.json", {"by_length": {"all": {GLM: _length_row(5, 20, 0.001111)}},
                                                "single_call": {"all": {GLM: _length_row(3, 20, 0.000222)}},
                                                "self_consistency_existing": {
                                                    "short": {GLM: _length_row(6, 15, 0.000888)}}})
    put(f"{plans.tune_plan(1)[1]}/score.json", {"by_length": {"all": {GLM: _length_row(9, 20, 0.003333)}},
                                                "self_correction": {"label": "L7", "model": GLM, "end": "submitted",
                                                                    "trace": trace}})
    put(plans.HOLDOUT_PLAN[0], {"agent": {"prompt": {"version": 1}}})
    put(f"{plans.HOLDOUT_PLAN[1]}/score.json", {"holdout_totals": {"all": {GLM: {"n": 15, "correct": 8, "hard_fail": 2,
                                                                                "usd_per_instance": 0.004444}}}})
    put(plans.DECISION, {"decision": "run", "reason": "", "agent_mean_usd": 0.005555,
                         "three_single_calls_usd": 0.006666, "baseline_worst_usd": 0.07,
                         "baseline_short_worst_usd": 0.0123, "paid_instances": 39,
                         "paid_instances_fitting": 17, "room_usd": 1.2})
    put(f"{plans.EQUAL_SPEND_PLAN[1]}/score.json", {"self_consistency": {"short": {GLM: _length_row(4, 12, 0.000777)}}})
    out = tmp_path / "page.md"
    facts = commands.agent_report(out, root)
    page = out.read_text()
    assert facts == {"driver": GLM, "tune_scored": [0, 1], "holdout_scored": True, "equal_spend": "run"}
    assert f"| {GLM} | 10 | 7/10 | $0.012345 |" in page and f"| {ds} | 10 | 6/10 | $0.023456 |" in page
    assert "| all | Agent, prompt v0 | 20 | 25.0% (5/20;" in page and "$0.001111 |" in page
    assert "| all | Agent, prompt v1 | 20 | 45.0% (9/20;" in page and "$0.003333 |" in page
    assert "| all | Single call (B2) | 20 | 15.0% (3/20;" in page and "$0.000222 |" in page
    assert "| short | Self-consistency (3 samples, equal-spend run) | 12 | 33.3% (4/12;" in page
    assert "$0.000777 |" in page
    # the existing samples (GLM's, on the short tune instances), from the v0 tune score, with their own count
    assert "| short | Self-consistency (3 samples, existing runs) | 15 | 40.0% (6/15;" in page and "$0.000888 |" in page
    assert "| long | Self-consistency (3 samples, existing runs) | — | no data |" in page
    # a scored run that holds no row for a group (long documents shrunk away, or no existing single call on them)
    # reads 'no data', not 'not run yet'
    assert "| long | Self-consistency (3 samples, equal-spend run) | — | no data |" in page
    assert "| short | Single call (B2) | — | no data |" in page and "| long | Agent, prompt v1 | — | no data |" in page
    # once the holdout plan exists no revision can run, so the unscored v2 was dropped by the shrink order
    assert all(f"| {g} | Agent, prompt v2 | — | dropped by the plan's shrink rule |" in page
               for g in ("short", "long", "all"))
    assert f"- {GLM}, prompt v1: 8 of 15 correct at full coverage, 2 hard fails, $0.004444 per instance." in page
    assert ("Decision: run. Agent $0.005555 per instance against 3 single calls $0.006666; baseline worst case "
            "$0.070000 ($0.012300 without its long documents) against $1.200000 of room; 17 of the 39 instances it "
            "pays for fit.") in page
    assert "Instance `L7`" in page and "| 1 | 1 | check | clean=False |" in page
