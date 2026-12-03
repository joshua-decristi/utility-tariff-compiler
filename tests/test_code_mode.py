"""``run_python``: the agent's tools as a Python API in a sandbox, through the loop and a scripted fake model. The real
guest runs as a local subprocess (``LocalBackend``, no isolation: tests only) or a fake process plays canned guest
lines. No network, no key, no spend. Expected values are worked out by hand from the tool's contract.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import pytest

from agent_world import FIRST, PAGES, SETTINGS, TURN_USD, Model, make_ws, tc
from sandbox_world import READY, FakeBackend, FakeProcess, LocalBackend, done, line
from scripted_world import GLM, GOOD_L1, client
from tariff_compiler.agent import code_tool, tools
from tariff_compiler.agent.code_tool import DEFAULT_LIMITS, RUN_PYTHON, TOOLSET, CodeSession
from tariff_compiler.agent.loop import CacheChat, ClientChat, Limits, Task, run_agent
from tariff_compiler.compiler.baselines import SliceGuard
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.sandbox.cache import SandboxCache
from tariff_compiler.sandbox.container import DockerBackend

LIMITS = Limits(max_steps=20, max_usd=0.05, wall_clock_s=60.0, clock=lambda: 0.0)
VERSIONS = {"ir_version": "0", "engine_version": "e1"}
V5 = {"source": "panels-1"}
PROGRAM = json.dumps(json.loads(GOOD_L1), sort_keys=True, ensure_ascii=False)  # what submit({...}) hands the scorer


def mat(**versions: str) -> dict[str, Any]:
    return code_tool.material(versions=VERSIONS | versions, v5_source=V5, label="L1", doc_sha256="d1")


def run(code: str) -> list[dict[str, Any]]:
    return [tc(0, "run_python", {"code": code})]


@pytest.fixture(scope="module")
def engine():
    with BillEngine(cache_path=None, workers=1) as e:
        yield e


@pytest.fixture
def ws(tmp_path, engine):
    return make_ws(tmp_path, engine)


@pytest.fixture
def cache(tmp_path):
    return SandboxCache(tmp_path / "sandbox.sqlite")


def _chat(tmp_path, transport) -> ClientChat:
    c = client(tmp_path, transport)
    c.ledger.set_budget("agent", 1.50)
    return ClientChat(c, "agent", GLM, SETTINGS, SliceGuard(1.0))


def _job(chat, ws, backend, cache, material=None):
    session = CodeSession(ws, backend, cache, material or mat())
    try:
        return run_agent(chat, Task(session, FIRST, "L1", TOOLSET), LIMITS), session
    finally:
        session.close()


def _rows(cache: SandboxCache) -> dict[str, str]:
    con = sqlite3.connect(cache.path)
    try:
        return dict(con.execute("SELECT key, value FROM runs").fetchall())
    finally:
        con.close()


def _first_key(code: str, material=None) -> str:
    return SandboxCache.key((material or mat()) | {"prev": None, "calls_left": 20, "code": code})


# --- a run through the loop ----------------------------------------------------------------------------------------

KEEP = f'page = read_page(2)\np = {GOOD_L1}\nprint(search("energy charge")[0]["page"])'
SCRIPT = [run(KEEP), run('print(check(p)["clean"]); print(len(page))'), run("submit(p)")]


class Counting:
    """A backend that counts the containers it starts and removes."""

    def __init__(self, backend: Any) -> None:
        self.backend, self.starts, self.removes = backend, 0, 0

    def start(self, name: str) -> Any:
        self.starts += 1
        return self.backend.start(name)

    def exit_facts(self, name: str) -> tuple[int, bool] | None:
        return self.backend.exit_facts(name)

    def remove(self, name: str) -> str | None:
        self.removes += 1
        return self.backend.remove(name)


@pytest.mark.parametrize("on", ["local", pytest.param("docker", marks=pytest.mark.docker)])
def test_a_code_mode_run_submits_from_inside_a_program(tmp_path, ws, cache, on):
    model = Model(SCRIPT)
    local = Counting(LocalBackend(tmp_path) if on == "local" else DockerBackend(DEFAULT_LIMITS))
    o, session = _job(_chat(tmp_path, model), ws, local, cache)
    assert (o.end, o.valid, o.turns, o.steps, o.program) == ("submitted", True, 3, 3, PROGRAM)
    assert o.usd == pytest.approx(3 * TURN_USD)
    assert session.api_calls == 4  # read_page, search; check; submit
    assert [e["calls"] for e in o.trace if "step" in e] == [2, 1, 1]
    assert all(b["tools"] == [RUN_PYTHON] for b in model.bodies)
    # variables kept from the first program are there in the second; the page is "[page 2 of 3]\n" + its text
    second = model.bodies[2]["messages"][-1]
    assert second == {"role": "tool", "tool_call_id": "c0", "content":
                      f"True\n{14 + len(PAGES[1])}\n[run_python 2 of 20; API calls used 3 of 20]"}
    assert local.starts == local.removes == 1  # one container for the job, removed by close() after the submit


def test_the_api_call_limit_spans_programs_and_ends_the_run(tmp_path, ws, cache):
    loop = "for _ in range({n}): search('energy')"
    model = Model([run(loop.format(n=15)), run(loop.format(n=10))])
    o, _ = _job(_chat(tmp_path, model), ws, LocalBackend(tmp_path), cache)
    assert o.end == "limit:steps"
    assert [(e["calls"], e["status"]) for e in o.trace if "step" in e] == [(15, "ok"), (5, "limit_steps")]


def test_a_tool_other_than_run_python_ends_the_run_unknown_tool(tmp_path, ws, cache):
    o, _ = _job(_chat(tmp_path, Model([[tc(0, "search", {"query": "energy"})]])), ws, LocalBackend(tmp_path), cache)
    assert (o.end, o.program) == ("unknown_tool", None)


def test_a_finished_run_replays_at_zero_from_both_caches(tmp_path, ws, cache, monkeypatch):
    script = [run("1/0"), run(f'p = {GOOD_L1}\nprint(check(p)["clean"])'), run("submit(p)")]
    model = Model(script)
    paid, _ = _job(_chat(tmp_path, model), ws, LocalBackend(tmp_path), cache)
    assert paid.end == "submitted"
    assert model.bodies[1]["messages"][-1]["content"].endswith("; error: ZeroDivisionError]")
    rows = _rows(cache)
    assert len(rows) == 3

    def replay(backend=None, material=None):
        chat = CacheChat(ResponseCache(tmp_path / "cache.sqlite"), GLM, SETTINGS)
        o, _ = _job(chat, ws, backend, cache, material)
        return o, chat

    again, chat = replay()
    assert (chat.misses, again.end, again.program, again.charged_usd) == (0, "submitted", PROGRAM, 0.0)
    assert [e.get("cache_key") for e in again.trace] == [e.get("cache_key") for e in paid.trace]  # same requests

    local = LocalBackend(tmp_path)
    resumed, _ = replay(local)
    assert (resumed.end, local.starts) == ("submitted", 0)
    assert [e["cache"] for e in resumed.trace if "step" in e] == ["hit"] * 3
    assert _rows(cache) == rows  # no row rewritten

    assert replay(material=mat(engine_version="e2"))[0].end == "sandbox:cache_miss"
    monkeypatch.setattr(code_tool, "HOST_V", code_tool.HOST_V + 1)
    assert replay(material=mat())[0].end == "sandbox:cache_miss"
    monkeypatch.undo()
    con = sqlite3.connect(cache.path)
    with con:
        con.execute("DELETE FROM runs WHERE key=?", (_first_key("1/0"),))
    con.close()
    assert replay()[0].end == "sandbox:cache_miss"


# --- the session: keys, rebuilds, calls ----------------------------------------------------------------------------


def test_the_key_chains_the_history(tmp_path, ws, cache):
    def job(backend, *codes):
        s = CodeSession(ws, backend, cache, mat())
        try:
            return [code_tool.call(s, "run_python", {"code": c}).codes for c in codes]
        finally:
            s.close()

    a = job(LocalBackend(tmp_path), "x = 1", "print(x)")
    b = job(LocalBackend(tmp_path), "x = 2", "print(x)")
    assert (a[0]["sandbox_key"], b[0]["sandbox_key"]) == (_first_key("x = 1"), _first_key("x = 2"))
    assert b[1]["cache"] == "new" and b[1]["sandbox_key"] != a[1]["sandbox_key"]
    assert cache.get(b[1]["sandbox_key"])["output"] == "2\n"  # not A's "1\n"
    local = LocalBackend(tmp_path)
    c = job(local, "x = 1", "print(x)")
    assert ([e["cache"] for e in c], [e["sandbox_key"] for e in c], local.starts) == \
        (["hit", "hit"], [e["sandbox_key"] for e in a], 0)


def test_a_miss_after_hits_rebuilds_the_namespace_or_ends_on_a_mismatch(tmp_path, ws, cache):
    def job(backend, store, spans=None):
        return CodeSession(ws, backend, store, mat(), span=(lambda k, **f: spans.append((k, f))) if spans is not None
                           else code_tool._no_span)

    first = 'x = 41; print("set")'
    a = job(LocalBackend(tmp_path), cache)
    assert code_tool.call(a, "run_python", {"code": first}).codes["cache"] == "new"
    a.close()  # the job ended (a failed model call): the resume starts from the cache
    row = cache.get(_first_key(first))

    local, spans = LocalBackend(tmp_path), []
    b = job(local, cache, spans)
    assert (code_tool.call(b, "run_python", {"code": first}).codes["cache"], local.starts) == ("hit", 0)
    r = code_tool.call(b, "run_python", {"code": "print(x + 1)"})
    b.close()
    assert (r.codes["status"], r.codes["cache"], r.codes["rebuilt"], r.codes["started"], local.starts) == \
        ("ok", "new", 1, False, 1)
    assert r.text.startswith("42\n")
    assert cache.get(_first_key(first)) == row
    assert [(f["n"], f["matched"]) for k, f in spans if k == "sandbox_rebuild"] == [(1, True)]

    other = SandboxCache(tmp_path / "other.sqlite")
    other.put(_first_key(first), row | {"output": "other\n"})
    local = LocalBackend(tmp_path)
    c = job(local, other)
    code_tool.call(c, "run_python", {"code": first})
    r = code_tool.call(c, "run_python", {"code": "print(x + 1)"})
    c.close()
    assert (code_tool.ending("run_python", r), r.codes["rebuilt"]) == ("sandbox:state_mismatch", 1)
    assert other.get(r.codes["sandbox_key"]) is None
    assert local.starts == local.removes == 1


def test_a_refused_call_counts_and_deep_arguments_never_reach_the_tools(tmp_path, ws, cache, monkeypatch):
    seen: list[str] = []
    real = tools.call

    def spy(w, name, args):
        seen.append(name)
        return real(w, name, args)

    monkeypatch.setattr(tools, "call", spy)
    code = ("d = {}\ncur = d\nfor _ in range(100):\n    cur['a'] = {}\n    cur = cur['a']\n"
            "s = '{\"a\":' + '[' * 50000 + ']' * 50000 + '}'\n"
            "for f, a in ((read_page, ('2',)), (check, (d,)), (check, (s,)), (submit, (s,))):\n"
            "    try: f(*a)\n    except ToolError: pass\nprint('ok')")
    s = CodeSession(ws, LocalBackend(tmp_path), cache, mat())
    try:
        r = code_tool.call(s, "run_python", {"code": code})
    finally:
        s.close()
    c = r.codes
    assert (c["status"], c["submitted"], c["calls"], c["refusals"]) == ("ok", False, 4, {"malformed_tool_call": 4})
    assert r.text == "ok\n[run_python 1 of 20; API calls used 4 of 20]"
    assert (seen, s.accepted, r.program) == (["read_page", "check", "submit"], False, None)


def test_bill_and_page_codes_never_carry_guest_text(tmp_path, ws, cache):
    code = ("big = int.from_bytes(read_page(2)[:100].encode(), 'big')\n"
            "for f, a in ((bill, ({}, read_page(2))), (read_page, (big,)), (bill, ({}, 'flat')), (read_page, (9,))):\n"
            "    try: f(*a)\n    except ToolError: pass")
    s = CodeSession(ws, LocalBackend(tmp_path), cache, mat())
    try:
        r = code_tool.call(s, "run_python", {"code": code})
    finally:
        s.close()
    inner = [e for e in r.codes["inner"] if "error" in e]
    assert [(e["tool"], e.get("load_id", e.get("page")), e["error"]) for e in inner] == [
        ("bill", "other", "unknown_load"), ("read_page", "other", "no_such_page"),
        ("bill", "flat", "not_runnable"), ("read_page", "other", "no_such_page")]
    assert r.codes["tool_errors"] == {"unknown_load": 1, "no_such_page": 2, "not_runnable": 1}


def test_the_status_line_and_hits_are_on_the_text_the_model_sees(tmp_path, ws, cache):
    local = LocalBackend(tmp_path)
    s = CodeSession(ws, local, cache, mat())
    try:
        r = code_tool.call(s, "run_python", {"code": f"print({PAGES[2]!r})"})
        long = code_tool.call(s, "run_python", {"code": "#" * 40001})
    finally:
        s.close()
    assert r.text == PAGES[2] + "\n[run_python 1 of 20; API calls used 0 of 20]"
    assert (r.codes["instruction_hits"], r.hits) == (1, ((0, "ignore_instructions"),))
    assert long.text == "[no output]\n[run_python 2 of 20; API calls used 0 of 20; refused: code over 40000 characters]"
    assert (long.codes["sandbox_key"], local.starts, len(_rows(cache))) == (None, 1, 1)


@pytest.mark.parametrize(("lines", "statuses"), [
    ([READY], ["host_failed"]),  # the client exits 137 mid-program and the inspect fails
    ([READY, done("a\n")], ["ok", "host_failed"]),  # it died while idle between the two programs
], ids=["mid_program", "while_idle"])
def test_a_host_failure_is_never_cached_and_ends_the_run_resumably(tmp_path, ws, cache, lines, statuses):
    proc = FakeProcess(lines, code=137, then_exit=True)
    backend = FakeBackend(proc, facts=None)
    s = CodeSession(ws, backend, cache, mat())
    got = [code_tool.call(s, "run_python", {"code": f"print({i})"}) for i in range(len(statuses))]
    s.close()
    assert [r.codes["status"] for r in got] == statuses
    assert code_tool.ending("run_python", got[-1]) == "sandbox:host_failed"
    assert cache.get(got[-1].codes["sandbox_key"]) is None
    assert ([f["op"] for f in proc.sent()], backend.removes) == (["run"], 1)  # a dead container gets no program


def test_a_forged_done_cannot_end_the_run_submitted(tmp_path, ws, cache):
    forged = line({"op": "done", "status": "submitted", "error_type": None, "output": "", "output_chars": 0})
    s = CodeSession(ws, FakeBackend(FakeProcess([READY, forged])), cache, mat())
    r = code_tool.call(s, "run_python", {"code": "pass"})
    s.close()
    assert (r.codes["status"], code_tool.ending("run_python", r), r.program, s.accepted) == \
        ("protocol_error", "", None, False)
    # the container ended, so the model is told its variables are gone
    assert r.text == "[no output]\n[run_python 1 of 20; API calls used 0 of 20; stopped: sandbox protocol error; " \
        "sandbox reset]"
