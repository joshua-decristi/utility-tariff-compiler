"""The agent loop through a scripted fake model (``tests/agent_world.py``): limits, hard fails, spans, the slice, the
$0 replay from the cache, the answer key's absence from every tool result, and the agent as a compile of the existing
machine. No network, no key, no spend.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from agent_world import FIRST, GOOD_RUN, META, PAGES, SETTINGS, TURN_USD, Model, make_ws, tc
from c0_world import BAD_L1, FLAT, GLM, GOOD_L1, client
from tariff_compiler import paths
from tariff_compiler.agent import tools
from tariff_compiler.agent.loop import CacheChat, ClientChat, Limits, Task, agent_send, run_agent
from tariff_compiler.compiler import prompt as ir_prompt
from tariff_compiler.compiler.baselines import Attempt, SliceGuard
from tariff_compiler.devrun.score import score_one
from tariff_compiler.engine.contract import ProbeContext
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.ir.roundtrip import ir_leg
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.orchestrator.machine import Config, Orchestrator, Tier
from tariff_compiler.orchestrator.machine import Limits as MachineLimits
from tariff_compiler.verify.checks import InstanceVerifier

LIMITS = Limits(max_steps=10, max_usd=0.05, wall_clock_s=60.0, clock=lambda: 0.0)


@pytest.fixture(scope="module")
def engine():
    with BillEngine(cache_path=None, workers=1) as e:
        yield e


@pytest.fixture
def ws(tmp_path, engine):
    return make_ws(tmp_path, engine)


def _out(r: tools.ToolResult) -> dict[str, Any]:
    return json.loads(r.text)


def _chat(tmp_path, transport, guard=None) -> tuple[ClientChat, Any]:
    c = client(tmp_path, transport)
    c.ledger.set_budget("agent", 1.50)
    return ClientChat(c, "agent", GLM, SETTINGS, guard or SliceGuard(1.0)), c


def test_a_run_reads_checks_bills_and_submits_and_its_counts_are_the_scripts(tmp_path, ws):
    model = Model(GOOD_RUN)
    chat, _ = _chat(tmp_path, model)
    spans: list[tuple[str, dict[str, Any]]] = []
    o = run_agent(chat, Task(ws, FIRST, "L1"), LIMITS, lambda kind, **f: spans.append((kind, f)))
    assert (o.end, o.valid, o.turns, o.steps, o.program) == ("submitted", True, 6, 7, GOOD_L1)
    assert o.tools == {"search": 1, "read_page": 2, "check": 2, "bill": 1, "submit": 1}
    assert o.usd == pytest.approx(6 * TURN_USD) and (o.prompt_tokens, o.completion_tokens) == (6000, 600)
    checks = [e for e in o.trace if e.get("tool") == "check"]
    assert [(c["clean"], c["v2_failures"]) for c in checks] == [(False, 1), (True, 0)]
    # each request repeats the history: the assistant's tool calls, then one tool message per call, in order
    last = model.bodies[-1]["messages"]
    assert [m["role"] for m in last] == ["system", "user"] + ["assistant", "tool"] + ["assistant", "tool", "tool"] + \
        ["assistant", "tool"] * 3
    assert last[3] == {"role": "tool", "tool_call_id": "c0",
                       "content": tools.call(ws, "search", {"query": "energy charge"}).text}
    assert last[2]["tool_calls"] == GOOD_RUN[0] and last[2]["content"] == ""
    assert all(b["tools"] == tools.TOOL_SCHEMAS for b in model.bodies)
    # the instruction-like passage on page 3 is logged by page and pattern; no document text reaches a span or trace
    assert ("agent_instruction_hits", {"label": "L1", "step": 3, "hits": [[3, "ignore_instructions"]]}) in spans
    logged = json.dumps(spans, ensure_ascii=False) + json.dumps(o.as_dict(), ensure_ascii=False)
    assert not any(text in logged for text in ("Customer Charge", "Energy Charge", "Ignore all", "10.0¢"))


def test_a_finished_run_replays_from_the_cache_at_zero_with_no_transport(tmp_path, ws):
    chat, c = _chat(tmp_path, Model(GOOD_RUN))
    paid = run_agent(chat, Task(ws, FIRST), LIMITS)
    replay = CacheChat(ResponseCache(tmp_path / "cache.sqlite"), GLM, SETTINGS)
    again = run_agent(replay, Task(ws, FIRST), LIMITS)
    assert replay.misses == 0 and again.cached_turns == again.turns == 6 and again.charged_usd == 0.0
    def strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("cached_turns", "charged_usd", "trace")}

    assert strip(again.as_dict()) == strip(paid.as_dict()) and again.program == paid.program
    assert [{k: v for k, v in e.items() if k != "cached"} for e in again.trace] == \
        [{k: v for k, v in e.items() if k != "cached"} for e in paid.trace]
    # a request the run never made is a counted miss, never a call
    other = run_agent(replay, Task(ws, [*FIRST, {"role": "user", "content": "more"}]), LIMITS)
    assert (other.end, replay.misses) == ("call_not_sent:cache_miss", 1)


@pytest.mark.parametrize(("script", "limits", "want"), [  # want: (end code, requests sent)
    (GOOD_RUN, Limits(2, 0.05, 60.0, lambda: 0.0), ("limit:steps", 2)),  # the second turn's second call is over
    (GOOD_RUN, Limits(10, 0.0012, 60.0, lambda: 0.0), ("limit:usd", 0)),  # the first call's worst case is over
    ([[tc(0, "fetch_url", {"url": "x"})]], LIMITS, ("unknown_tool", 1)),
    ([[tc(0, "read_page", "{not json")]], LIMITS, ("malformed_tool_call", 1)),
    ([[{"type": "function", "function": {"name": "search", "arguments": "{}"}}]], LIMITS, ("malformed_tool_call", 1)),
    (["Here is the program: {}"], LIMITS, ("no_tool_call", 1)),
])
def test_limits_and_malformed_calls_end_the_run_as_a_hard_fail_never_retried(tmp_path, ws, script, limits, want):
    model = Model(script)
    chat, _ = _chat(tmp_path, model)
    o = run_agent(chat, Task(ws, FIRST), limits)
    assert (o.end, len(model.bodies), o.program, o.hard_fail) == (*want, None, True)


def test_the_cost_cap_counts_what_the_run_has_already_spent(tmp_path, ws):
    """Each reply reports 100,000 prompt and 1,000 completion tokens: (100000 x 0.0356 + 1000 x 0.0815) / 1e6 =
    $0.0036415 at GLM's list price. A call's worst case is at least max_tokens at the output price, 16384 x 0.0815 /
    1e6 = $0.0013353, and at most a few thousand prompt tokens more here. Under a $0.008 cap the first two calls fit
    (at most about $0.0017 and $0.0053), and the third does not ($0.007283 spent + at least $0.0013353), though its
    worst case alone would."""
    model = Model(GOOD_RUN)
    model.usage = {"prompt_tokens": 100_000, "completion_tokens": 1000}
    chat, _ = _chat(tmp_path, model)
    o = run_agent(chat, Task(ws, FIRST), Limits(10, 0.008, 60.0, lambda: 0.0))
    assert (o.end, len(model.bodies), o.turns, o.program) == ("limit:usd", 2, 2, None)
    assert o.usd == pytest.approx(2 * 0.0036415)


def test_a_submitted_program_that_fails_v0_or_v1_is_an_output_and_a_hard_fail(tmp_path, ws):
    chat, _ = _chat(tmp_path, Model([[tc(0, "submit", {"program": {"seasons": "all year"}})]]))
    o = run_agent(chat, Task(ws, FIRST), LIMITS)
    assert (o.end, o.valid, o.hard_fail, json.loads(o.program)) == ("submitted", False, True, {"seasons": "all year"})


def test_wall_clock_cut_reply_and_failed_call_end_the_run(tmp_path, ws):
    ticks = iter([0.0, 0.0, 61.0])  # start, before turn 1, before turn 2
    chat, _ = _chat(tmp_path / "a", Model(GOOD_RUN))
    o = run_agent(chat, Task(ws, FIRST), Limits(10, 0.05, 60.0, lambda: next(ticks)))
    assert (o.end, o.turns) == ("limit:wall_clock", 1)
    chat, _ = _chat(tmp_path / "b", Model(["{\"seasons\": ["], finish="length"))
    assert run_agent(chat, Task(ws, FIRST), LIMITS).end == "truncated"
    model = Model(GOOD_RUN, status=503)
    chat, _ = _chat(tmp_path / "c", model)
    o = run_agent(chat, Task(ws, FIRST), LIMITS)
    assert (o.end, len(model.bodies)) == ("call_failed:http_503", 1)


def test_the_slice_keeps_what_a_call_was_charged_and_a_refusal_stops_the_run(tmp_path, ws):
    guard = SliceGuard(1.0)
    chat, _ = _chat(tmp_path, Model(GOOD_RUN), guard)
    run_agent(chat, Task(ws, FIRST), LIMITS)
    assert guard.held_usd == pytest.approx(6 * TURN_USD)  # each call's worst case was released down to its charge
    tight = SliceGuard(0.0001)  # under the first call's worst case: refused before sending, and the run stops
    model = Model(GOOD_RUN)
    chat, _ = _chat(tmp_path / "t", model, tight)
    o = run_agent(chat, Task(ws, FIRST), LIMITS)
    assert (o.end, model.bodies, chat.stop.is_set()) == ("call_refused:SliceExhausted", [], True)


def test_answer_key_changes_leave_every_tool_result_unchanged(tmp_path, ws, engine):
    """The tools read the workspace alone; two answer keys for the same instance give the same run, step for step,
    while scoring tells them apart."""
    def key(rate: float) -> dict[str, Any]:
        return {"label": "L1", "eiaid": 1, "sector": "Residential", "name": "Schedule R", "fixedchargefirstmeter": 10.0,
                "fixedchargeunits": "$/month", "energyratestructure": [[{"rate": rate}]],
                "energyweekdayschedule": FLAT, "energyweekendschedule": FLAT}

    runs, verdicts = [], []
    for i, rate in enumerate((0.10, 0.12)):
        record = key(rate)
        chat, _ = _chat(tmp_path / str(i), Model(GOOD_RUN))
        o = run_agent(chat, Task(ws, FIRST), LIMITS)
        runs.append([{k: v for k, v in e.items() if k != "cache_key"} for e in o.trace])
        s = score_one(Attempt(0, "ok", content=o.program, finish_reason="stop"), gt=ir_leg(record),
                      ctx=ProbeContext.build(ws.loads, record), pages=PAGES, meta=META, engine=engine, eia_price=None)
        verdicts.append(s.status)
    assert runs[0] == runs[1] and verdicts == ["correct", "incorrect"]


def test_the_agent_enters_the_existing_compile_machine_unchanged(tmp_path, ws):
    """As a tier's compile: attempt 0 submits a program V2 flags; the machine's repair feedback reaches a second
    agent run, which submits a clean program; the machine accepts it."""
    def script(feedback: bool) -> list[Any]:
        prog = GOOD_L1 if feedback else BAD_L1
        return [[tc(0, "submit", {"program": prog})]]

    class Repairing(Model):
        def post_json(self, url, body, timeout):
            self.script = script(any("provenance (V2)" in (m.get("content") or "") for m in body["messages"]))
            return super().post_json(url, body, timeout)

    model = Repairing([])
    chat, _ = _chat(tmp_path, model)
    send = agent_send(lambda first: run_agent(chat, Task(ws, first), LIMITS), FIRST)
    tier = Tier("cheap", GLM, "z-ai", send, 0.0356, 0.0815, 16384)
    template = ir_prompt.load_template(paths.ROOT / "prereg" / "m3-ir-prompt.md")
    cfg = Config("agent", 1, v4=False, v5=False, tau_v4=None, limits=MachineLimits(4, 1.0, 600.0))
    out = Orchestrator(cfg, [tier], template, FIRST, InstanceVerifier(PAGES, META)).run()
    assert (out.decision, out.reason) == ("accept", "clean")
    assert [t["reason"] for t in out.transitions] == ["reply", "v2_failures", "feedback", "reply", "clean"]
    assert out.best_attempt is not None and out.best_attempt.content == GOOD_L1
    assert out.usd == pytest.approx(2 * TURN_USD)
