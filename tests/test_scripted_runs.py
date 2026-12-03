"""One scripted fake-transport run per runner, kept as golden output.

No paid run has exercised escalation, B3, the refusal ladder, resume, the run markers, the hard limits or the budget
guard's refusals, so a refactor could break any of them unseen. Each test drives one runner (the spike, the baselines
run with B3, the repair loop + B2-n, and the orchestrator with escalation through the real client) through a fixed
script of steps on the invented world of ``scripted_world`` and a canned transport. Every step's result (the summary it
returned or the refusal reason and detail), the calls that reached the transport, the ledger totals, and every file the
run wrote (markers, call records, summaries, spans, traces) are compared with ``tests/golden/`` after masking
timestamps, durations and reservation ids.

The golden files are **characterization** output recorded before a large refactor. Their key facts were checked by
hand against the design's rules when they were recorded, and the counts each test asserts directly (calls sent, refusal
reasons, decisions) are hand-derived from the script, not read back from the output.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from scripted_world import (
    BAD_L1,
    DS,
    GLM,
    GOOD_L1,
    GOOD_L2,
    PAGES,
    ROWS,
    SPLIT,
    WRONG_L2,
    Scripted,
    Spy,
    check_golden,
    client,
    desc,
    root_with_prompts,
    steps_text,
    tree_text,
    write_bench,
)
from tariff_compiler import viewer
from tariff_compiler.bench import plan as spike_plan_mod
from tariff_compiler.compiler import prompt as ir_prompt
from tariff_compiler.compiler.baselines import ClientSender, SliceGuard
from tariff_compiler.devrun import b3
from tariff_compiler.devrun import plan as m3plan_mod
from tariff_compiler.devrun import plan as m4plan
from tariff_compiler.devrun.run import RunDeps as DevDeps
from tariff_compiler.devrun.run import RunDeps as M4Deps
from tariff_compiler.devrun.run import run_b2n, run_dev, run_loop
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.ledger import Ledger
from tariff_compiler.obs import SpanWriter
from tariff_compiler.orchestrator.machine import Config, Limits, Orchestrator, Tier
from tariff_compiler.orchestrator.trace import render_trace
from tariff_compiler.runs.preflight import RunRefused
from tariff_compiler.runs.preflight import RunRefused as SpikeRefused
from tariff_compiler.spike import prompt as spike_prompt
from tariff_compiler.spike.run import SpikeDeps, load_bench, run_spike
from tariff_compiler.verify.checks import InstanceVerifier

MID = "openai/gpt-6.1-terra"  # a mid-tier model the guard does not allow
FLAT = [[0] * 24 for _ in range(12)]
SPIKE_REPLY = json.dumps(
    {
        "name": "Schedule R",
        "fixedchargefirstmeter": 10,
        "fixedchargeunits": "$/month",
        "energyratestructure": [[{"rate": 0.1}]],
        "energyweekdayschedule": FLAT,
        "energyweekendschedule": FLAT,
        "citations": [{"page": 2, "quote": "10.0¢ — kWh"}],
    }
)


class Steps:
    """Runs each step and records its result: the summary, or the refusal's reason and detail; plus what reached the
    transport during the step and the ledger after it."""

    def __init__(self, transport: Scripted, ledger: Ledger) -> None:
        self.t, self.ledger, self.log = transport, ledger, []

    def __call__(self, name: str, fn: Any, refused: type[Exception] | None = None) -> Any:
        before = len(self.t.calls)
        entry: dict[str, Any] = {"step": name}
        try:
            out = fn()
        except (SpikeRefused, RunRefused) as e:
            if refused is None:
                raise
            entry |= {"refused": e.reason, "detail": e.detail}
            out = None
        else:
            assert refused is None, f"{name}: expected a refusal"
            entry["result"] = out
        sent = self.t.calls[before:]
        entry["sent"] = [[b["model"], b["temperature"], len(b["messages"])] for b in sent]
        entry["ledger"] = {
            e: [round(x, 9) for x in (t.committed_usd, t.held_usd)]
            for e in ("spike", "dev_runs", "unallocated")
            for t in [self.ledger.totals(e)]
        }
        self.log.append(entry)
        return entry


def _bench(root: Path) -> Any:
    write_bench(root, SPLIT, ROWS)
    return load_bench(root)


# --- spike runner ---------------------------------------------------------------------------------------------------


def test_spike_runner_scripted_run(tmp_path):
    root = root_with_prompts(tmp_path)
    plan_split = copy.deepcopy(SPLIT)
    plan = spike_plan_mod.build_plan(
        ROWS[:2], plan_split, prompt_sha256=spike_prompt.sha256(root / spike_plan_mod.PROMPT_PATH)
    )
    bench = _bench(root)
    t = Scripted({}, default=SPIKE_REPLY)
    led = Ledger(tmp_path / "ledger.sqlite")
    by = {r["label"]: r for r in ROWS}
    loads = Spy(PAGES.__getitem__)

    def deps(**kw: Any) -> SpikeDeps:
        base = dict(
            plan=plan,
            split=bench.split,
            index=bench.index,
            bench_sha256=bench.sha256,
            descriptor_of=lambda lab: desc(by[lab]),
            load_pages=loads,
            client=client(tmp_path, t, led),
            commit=lambda: ("c0ffee", False),
            out_dir=tmp_path / "runs" / "p05",
            root=root,
        )
        return SpikeDeps(**(base | kw))

    step = Steps(t, led)
    # the refusal ladder, each before the marker and before any document is loaded
    bad_plan = spike_plan_mod.build_plan(
        ROWS, {**SPLIT, "instances": {**SPLIT["instances"], "L3": "dev"}}, prompt_sha256=plan["prompt"]["sha256"]
    )
    step("non_dev_instance", lambda: run_spike(deps(plan=bad_plan), workers=1), SpikeRefused)
    step("uncommitted_changes", lambda: run_spike(deps(commit=lambda: ("c0ffee", True)), workers=1), SpikeRefused)
    step(
        "paid_calls_disabled",
        lambda: run_spike(deps(client=client(tmp_path / "nt", None, led)), workers=1),
        SpikeRefused,
    )
    led.set_budget("spike", 1e-6)
    step("guard_headroom", lambda: run_spike(deps(), workers=1), SpikeRefused)
    led.set_budget("spike", 1.0)
    assert loads.calls == [] or set(loads.calls) <= {"d1", "d2"}  # never the test utility's document
    # an outage on DeepSeek: the run stays started; the ladder of resume refusals; the resume sends only the failures
    t.fail = {DS}
    step("run_with_outage", lambda: run_spike(deps(), workers=1))
    t.fail = set()
    step("already_started", lambda: run_spike(deps(), workers=1), SpikeRefused)
    step(
        "resume_mismatch",
        lambda: run_spike(deps(commit=lambda: ("other", False)), resume=True, workers=1),
        SpikeRefused,
    )
    step("nothing_to_resume", lambda: run_spike(deps(out_dir=tmp_path / "fresh"), resume=True, workers=1), SpikeRefused)
    step("resume", lambda: run_spike(deps(), resume=True, workers=1))
    step("already_run", lambda: run_spike(deps(), resume=True, workers=1), SpikeRefused)

    log = step.log
    # hand-derived from the script: 2 instances x (GLM x3 + DeepSeek + GLM closed-book) = 10 calls; the outage fails
    # the 2 DeepSeek calls, which the resume sends again; every refusal sends nothing
    assert [e.get("refused") for e in log] == [
        "non_dev_instance",
        "uncommitted_changes",
        "paid_calls_disabled",
        "worst_case_over_sub_budget_headroom",
        None,
        "already_started",
        "resume_mismatch",
        "nothing_to_resume",
        None,
        "already_run",
    ]
    assert [len(e["sent"]) for e in log] == [0, 0, 0, 0, 10, 0, 0, 0, 2, 0]
    assert [m for m, _, _ in log[8]["sent"]] == [DS, DS]
    assert (log[4]["result"]["complete"], log[8]["result"]["complete"]) == (False, True)
    check_golden("e2e_spike/steps.json", steps_text(log))
    check_golden("e2e_spike/run_files.txt", tree_text(tmp_path / "runs" / "p05"))
    check_golden("e2e_spike/spans.jsonl", (tmp_path / "spans.jsonl").read_text())


# --- baselines runner (B1/B2) and B3 on it ---------------------------------------------------------------------------


def _baselines_world(tmp_path: Path, t: Scripted, led: Ledger) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    root = root_with_prompts(tmp_path)
    rows = ROWS[:2]
    plan = m3plan_mod.build_plan(
        rows, SPLIT, viewer.Index.build(SPLIT, rows), root=root, descriptor_of=desc, eia861_zip_sha256=None
    )
    return plan, _bench(root), {r["label"]: r for r in ROWS}


def _dev_deps(
    tmp_path: Path, plan: dict[str, Any], bench: Any, by: dict[str, Any], t: Scripted, led: Ledger, **kw: Any
) -> DevDeps:
    base = dict(
        plan=plan,
        split=bench.split,
        index=bench.index,
        bench_sha256=bench.sha256,
        descriptor_of=lambda lab: desc(by[lab]),
        meta_of=lambda lab: Meta(utility_eia_id=by[lab]["eiaid"], schedule_code=by[lab]["name"].lower()),
        load_pages=PAGES.__getitem__,
        client=client(tmp_path, t, led),
        commit=lambda: ("c0ffee", False),
        out_dir=tmp_path / "runs" / "m3-dev",
        root=tmp_path / "root",
    )
    return DevDeps(**(base | kw))


M3_TABLE = {
    (GLM, 0.0, "d1", None): "no JSON",
    (GLM, 0.0, "d1", "no JSON"): GOOD_L1,
    (GLM, 0.0, "d2", None): GOOD_L2,
    (DS, 0.0, "d1", None): GOOD_L1,
    (DS, 0.0, "d2", None): WRONG_L2,
}


def test_dev_runner_scripted_run_with_b3(tmp_path):
    t = Scripted(M3_TABLE)
    led = Ledger(tmp_path / "ledger.sqlite")
    plan, bench, by = _baselines_world(tmp_path, t, led)
    step = Steps(t, led)
    b3_plan = b3.build_plan(plan, slice_usd=1.0)
    step(
        "b3_model_not_allowed",
        lambda: b3.run_b3(_dev_deps(tmp_path, b3_plan, bench, by, t, led, out_dir=tmp_path / "runs" / "b3")),
        RunRefused,
    )
    led.set_budget("dev_runs", 1e-6)
    step("guard_headroom", lambda: run_dev(_dev_deps(tmp_path, plan, bench, by, t, led), workers=1), RunRefused)
    led.set_budget("dev_runs", 3.25)
    t.fail = {DS}
    step("run_with_outage", lambda: run_dev(_dev_deps(tmp_path, plan, bench, by, t, led), workers=1))
    t.fail = set()
    step("already_started", lambda: run_dev(_dev_deps(tmp_path, plan, bench, by, t, led), workers=1), RunRefused)
    step("resume", lambda: run_dev(_dev_deps(tmp_path, plan, bench, by, t, led), resume=True, workers=1))
    step("already_run", lambda: run_dev(_dev_deps(tmp_path, plan, bench, by, t, led), workers=1), RunRefused)

    log = step.log
    # hand-derived: L1 GLM fails V0 once ("no JSON") and B2 retries once (2 calls); L2 GLM 1 call; DeepSeek fails on
    # both (503, no retry): 3 + 2 = 5 sent, then the resume sends the 2 DeepSeek calls again (both V0/V1-clean)
    assert [e.get("refused") for e in log] == [
        "model_not_allowed",
        "worst_case_over_headroom",
        None,
        "already_started",
        None,
        "already_run",
    ]
    assert log[0]["detail"] == [b3.FRONTIER] and [len(e["sent"]) for e in log] == [0, 0, 5, 0, 2, 0]
    assert [m for m, _, _ in log[4]["sent"]] == [DS, DS]
    check_golden("e2e_dev/steps.json", steps_text(log))
    check_golden("e2e_dev/run_files.txt", tree_text(tmp_path / "runs" / "m3-dev"))
    assert not (tmp_path / "runs" / "b3").exists()


# --- repair loop and B2-n runners ------------------------------------------------------------------------------------

M4_TABLE = M3_TABLE | {
    (GLM, 0.0, "d1", None): BAD_L1,
    (GLM, 0.0, "d1", BAD_L1): GOOD_L1,
    (GLM, 0.7, "d1", None): GOOD_L1,
    (GLM, 0.7, "d2", None): WRONG_L2,
}


def test_loop_and_b2n_runners_scripted_run(tmp_path):
    t = Scripted(M4_TABLE)
    led = Ledger(tmp_path / "ledger.sqlite")
    m3, bench, by = _baselines_world(tmp_path, t, led)
    root = tmp_path / "root"
    (root / m4plan.PLAN_FILE).write_text(json.dumps(m3, indent=2) + "\n")
    plan = m4plan.build_loop_plan(m3, root)
    step = Steps(t, led)

    def m4deps(**kw: Any) -> M4Deps:
        base = dict(
            plan=plan,
            split=bench.split,
            index=bench.index,
            bench_sha256=bench.sha256,
            descriptor_of=lambda lab: desc(by[lab]),
            meta_of=lambda lab: Meta(utility_eia_id=by[lab]["eiaid"], schedule_code=by[lab]["name"].lower()),
            load_pages=PAGES.__getitem__,
            client=client(tmp_path, t, led),
            commit=lambda: ("c0ffee", False),
            out_dir=tmp_path / "runs" / "m4-dev",
            root=root,
        )
        return M4Deps(**(base | kw))

    step("m3_run", lambda: run_dev(_dev_deps(tmp_path, m3, bench, by, t, led), workers=1))
    step("b2n_before_loop", lambda: run_b2n(m4deps(), workers=1), RunRefused)
    t.fail = {GLM}
    step("loop_with_outage", lambda: run_loop(m4deps(), workers=1))
    t.fail = set()
    step(
        "loop_resume_mismatch",
        lambda: run_loop(m4deps(commit=lambda: ("other", False)), resume=True, workers=1),
        RunRefused,
    )
    step("loop_resume", lambda: run_loop(m4deps(), resume=True, workers=1))
    step("loop_already_run", lambda: run_loop(m4deps(), workers=1), RunRefused)
    step("b2n_no_derivation", lambda: run_b2n(m4deps(), workers=1), RunRefused)
    der = tmp_path / "runs" / "m4-dev" / "derivation.json"
    der.write_text(json.dumps({"n": 4}))
    step("b2n_even_n", lambda: run_b2n(m4deps(), workers=1), RunRefused)
    der.write_text(json.dumps({"n": 3}))
    step("b2n_run", lambda: run_b2n(m4deps(), workers=1))

    log = step.log
    # hand-derived: the baselines run = GLM and DeepSeek once each on L1 and L2 = 4 sent (L1's GLM reply BAD_L1 fails
    # V2 only, and B2 retries on V0/V1 only). The loop's attempt 0 of each instance replays the baselines run's GLM
    # call from the cache ($0); L1's V2
    # repair meets the GLM outage (1 transport call, 503) and L2 is clean. The resume replays L1's attempt 0 and sends
    # the repair again (1 call). B2-n at n = 3: samples 1 and 2 at temperature 0.7 on both instances (4 calls).
    assert [e.get("refused") for e in log] == [
        None,
        "loop_not_completed",
        None,
        "resume_mismatch",
        None,
        "already_run",
        "no_derivation",
        "n_over_plan_max",
        None,
    ]
    assert [len(e["sent"]) for e in log] == [4, 0, 1, 0, 1, 0, 0, 0, 4]
    assert {(m, temp) for m, temp, _ in log[8]["sent"]} == {(GLM, 0.7)}
    assert log[2]["result"]["decisions"] == {"abstain:compile_failed": 1, "accept:clean": 1}
    assert log[4]["result"]["complete"] is True
    check_golden("e2e_m4/steps.json", steps_text(log))
    check_golden("e2e_m4/run_files.txt", tree_text(tmp_path / "runs" / "m4-dev"))
    check_golden("e2e_m4/spans.jsonl", (tmp_path / "spans.jsonl").read_text())


# --- the orchestrator: escalation, the guard's refusal of the mid model, a hard limit ----------------------------------


def test_orchestrator_scripted_run_escalates_and_the_guard_refuses_the_mid_model(tmp_path):
    """Escalation through the real client: GLM's reply fails V2 with no repair left, so the loop escalates; the guard
    refuses the mid model (not on the allow-list) before anything is reserved or sent. A second instance hits the
    per-instance $ limit before its repair. Spans and the rendered trace are golden."""
    t = Scripted({(GLM, 0.0, "d1", None): BAD_L1, (GLM, 0.0, "d2", None): WRONG_L2})
    led = Ledger(tmp_path / "ledger.sqlite")
    cl = client(tmp_path, t, led)
    spans = SpanWriter(tmp_path / "orchestrator.jsonl")
    template = ir_prompt.load_template(Path(root_with_prompts(tmp_path)) / m3plan_mod.PROMPT_PATH)
    settings = {"reasoning": {"effort": "low"}, "max_tokens": 16384}
    outcomes = []
    for label, doc, limits in (("L1", "d1", Limits(4, 1.0, 1e9)), ("L2", "d2", Limits(4, 0.0013, 1e9))):
        by = {r["label"]: r for r in ROWS}
        first = ir_prompt.build_messages(template, desc(by[label]), PAGES[doc])
        guard = SliceGuard(1.0)
        cheap = Tier(
            "cheap", GLM, "z-ai", ClientSender(cl, "dev_runs", GLM, settings, 0.0, 0, guard), 0.0356, 0.0815, 16384
        )
        mid = Tier(
            "mid",
            MID,
            "openai",
            ClientSender(cl, "dev_runs", MID, {"reasoning": None, "max_tokens": 4096}, 0.0, 0, guard),
            1.0,
            5.0,
            4096,
        )
        r_max = 0 if label == "L1" else 1
        out = Orchestrator(
            Config("scripted-e2e", r_max, v4=False, v5=False, tau_v4=None, limits=limits),
            [cheap, mid],
            template,
            first,
            InstanceVerifier(PAGES[doc], Meta(utility_eia_id=by[label]["eiaid"])),
            emit=spans.write,
            label=label,
        ).run()
        outcomes.append(out.as_dict())
    reasons = [[(x["from"], x["to"], x["reason"]) for x in o["transitions"]] for o in outcomes]
    assert reasons[0] == [
        ("Compile", "Verify1", "reply"),
        ("Verify1", "Escalate", "repairs_exhausted"),
        ("Escalate", "Compile", "next_tier"),
        ("Compile", "CompileFailed", "refused:ModelNotAllowed"),
        ("CompileFailed", "Abstain", "compile_failed"),
    ]
    # L2: spent one GLM call (500 in, 300 out = $0.0000423) + the repair's worst case (prompt estimate + 16384 out at
    # $0.0815/M = $0.00134 or more) > $0.0013: the limit ends the loop before the repair
    assert reasons[1][-1] == ("Verify1", "Abstain", "budget:usd_per_instance")
    assert [b["model"] for b in t.calls] == [GLM, GLM] and set(led.by_model()) == {f"{GLM}|dev_runs"}
    check_golden("e2e_orchestrator/outcomes.json", steps_text(outcomes))
    check_golden("e2e_orchestrator/spans.jsonl", (tmp_path / "orchestrator.jsonl").read_text())
    check_golden(
        "e2e_orchestrator/trace_L1.html",
        render_trace(
            outcomes[0], title="Trace — L1", label="L1", why="escalation refused by the guard", banner="FAKE TRANSPORT"
        ),
    )
