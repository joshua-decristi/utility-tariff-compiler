"""``run_python``: the agent's tools as a Python API in a sandbox, through the loop and a scripted fake model. The real
guest runs as a local subprocess (``LocalBackend``, no isolation: tests only) or a fake process plays canned guest
lines. A code-mode plan also runs through the run lifecycle with fake Docker seams (preflight, sweep, backend). No
network, no key, no spend, no docker CLI. Expected values are worked out by hand from the tool's contract.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agent_world import FIRST, PAGES, SETTINGS, TURN_USD, Model, make_ws, tc
from sandbox_world import READY, FakeBackend, FakeProcess, LocalBackend, done, line
from scripted_world import FLAT, GLM, GOOD_L1, ROWS, SPLIT, client, desc, write_bench
from scripted_world import PAGES as SCRIPTED_PAGES
from tariff_compiler import holdout, paths, viewer
from tariff_compiler.agent import code_plans, code_tool, commands, plans, report, score, tools
from tariff_compiler.agent import prompt as agent_prompt
from tariff_compiler.agent.code_tool import DEFAULT_LIMITS, RUN_PYTHON, TOOLSET, CodeSession
from tariff_compiler.agent.run import UNFINISHED, ToolDeps, run_agent_plan, sandbox_counts
from tariff_compiler.agent.loop import CacheChat, ClientChat, Limits, Task, run_agent
from tariff_compiler.bench.plan import DEEPSEEK
from tariff_compiler.compiler.baselines import SliceGuard
from tariff_compiler.devrun import commands as dev_commands
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun.run import RunDeps
from tariff_compiler.engine.contract import Profile
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.runs import lifecycle, records
from tariff_compiler.runs.stats import rate as stats_rate
from tariff_compiler.runs.preflight import Bench, RunRefused, load_bench
from tariff_compiler.sandbox import container
from tariff_compiler.sandbox.cache import SandboxCache
from tariff_compiler.sandbox.container import DockerBackend
from tariff_compiler.spike import wiring as spike_wiring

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
    assert not code_tool.ending("run_python", r).startswith(UNFINISHED)  # a resume would replay the same mismatch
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
            "    try: f(*a)\n    except ToolError as e: print(str(e).split(':')[0])")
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
    assert r.text.splitlines()[:4] == ["unknown_load", "no_such_page", "not_runnable", "no_such_page"]


def test_a_reset_clears_the_namespace_so_a_later_miss_rebuilds_nothing(tmp_path, ws, cache):
    s = CodeSession(ws, LocalBackend(tmp_path), cache, mat())
    try:
        r = [code_tool.call(s, "run_python", {"code": c}) for c in ("x = 1", "import os; os._exit(3)", "print(x)")]
    finally:
        s.close()
    assert [e.codes["status"] for e in r] == ["ok", "exited", "error"]
    assert (r[2].codes["rebuilt"], r[2].codes["started"]) == (0, True)
    assert "error: NameError" in r[2].text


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


# --- the plans and the prompt -----------------------------------------------------------------------------------------
# An invented bench: utilities 1 to 4 are dev tune, 5 is dev holdout, 6 is test; 12 GT-R instances, two of them on
# documents over 20k tokens. Expected orders come from sha256(label) computed here, dollars from $0.01 per job by hand.

PLAN_LABELS = [f"C{i:02d}" for i in range(12)]
PLAN_UTILITY = {lab: (5 if i in (2, 9) else 6 if i == 11 else 1 + i % 4) for i, lab in enumerate(PLAN_LABELS)}
PLAN_LONG = {"C01", "C06"}
PLAN_ROWS = [{"label": lab, "eiaid": PLAN_UTILITY[lab], "doc_sha256": f"d{lab}", "status": "gtr", "complexity": "flat",
              "approx_tokens": 30_000 if lab in PLAN_LONG else 500, "n_pages": 3, "utility": f"U{PLAN_UTILITY[lab]}",
              "sector": "Residential", "name": f"Schedule {lab}"} for lab in PLAN_LABELS]
PLAN_SPLIT = {"sha256": "S" * 64, "utilities": {str(u): "test" if u == 6 else "dev" for u in range(1, 7)},
              "instances": {lab: "test" if PLAN_UTILITY[lab] == 6 else "dev" for lab in PLAN_LABELS}}


def _sha_order(lab: str) -> str:
    return hashlib.sha256(lab.encode()).hexdigest()


PLAN_TUNE = sorted((lab for lab in PLAN_LABELS if PLAN_UTILITY[lab] <= 4), key=_sha_order)
PLAN_HOLDOUT = sorted((lab for lab in PLAN_LABELS if PLAN_UTILITY[lab] == 5), key=_sha_order)


@pytest.fixture
def root(tmp_path) -> Path:
    r = tmp_path / "root"
    (r / "prereg").mkdir(parents=True)
    shutil.copy(paths.ROOT / code_plans.PROMPT, r / code_plans.PROMPT)
    (r / holdout.HOLDOUT_FILE).write_text(json.dumps({"version": holdout.VERSION, "holdout_utilities": [5]}))
    (r / code_plans.DRIVER_PLAN).write_text(json.dumps({"calls_per_instance": [{"model": DEEPSEEK}]}))
    return r


@pytest.fixture
def src(root, monkeypatch) -> plans.Sources:
    monkeypatch.setattr(spike_wiring, "_pages_loader", lambda: lambda sha: ["Schedule. Energy 10.0¢ per kWh"])
    bench = Bench(PLAN_SPLIT, PLAN_ROWS, viewer.Index.build(PLAN_SPLIT, PLAN_ROWS), {})
    return plans.Sources(bench, frozenset({"5"}), json.loads((paths.ROOT / plan_mod.PLAN_FILE).read_text()), root)


def _labels(plan: dict[str, Any]) -> list[str]:
    return [i["label"] for i in plan["instances"]]


def _refused(fn, *args) -> str:
    with pytest.raises(RunRefused) as e:
        fn(*args)
    return e.value.reason


def _committed(root: Path, plan_file: str) -> dict[str, Any]:
    return json.loads((root / plan_file).read_text())


def test_the_code_mode_plans_take_their_instances_driver_and_money_from_the_rules(src, root):
    commands.plan_code_mode_smoke(src)
    smoke = _committed(root, code_plans.SMOKE_PLAN[0])
    tune, hold = code_plans.build_tune_plan(src, DEEPSEEK), code_plans.build_holdout_plan(src, DEEPSEEK)
    assert (_labels(smoke), _labels(tune), _labels(hold)) == (PLAN_TUNE[:5], PLAN_TUNE, PLAN_HOLDOUT)
    # $0.01 per job; the plans before the holdout keep its 2 jobs ($0.02) out of their headroom
    assert [p["worst_case_usd"] for p in (smoke, tune, hold)] == [
        {DEEPSEEK: 0.05, "total": 0.05}, {DEEPSEEK: 0.09, "total": 0.09}, {DEEPSEEK: 0.02, "total": 0.02}]
    assert [(p["slice_usd"], p["reserve_usd"], p["shrink_order"]) for p in (smoke, tune, hold)] == [
        (0.05, 0.02, []), (0.09, 0.02, ["long_documents"]), (0.02, 0.0, [])]
    assert [p["run_dir"] for p in (smoke, tune, hold)] == ["runs/code-mode-smoke", "runs/code-mode-tune",
                                                            "runs/code-mode-holdout"]
    for p in (smoke, tune, hold):
        assert (p["experiment"], p["sub_budget_usd"], p["calls_per_instance"]) == ("code_mode", 1.5,
                                                                                   [{"model": DEEPSEEK}])
        assert p["models"] == {DEEPSEEK: {"reasoning": {"enabled": False}, "max_tokens": 4096}}
        assert p["agent"]["tools"] == ["run_python"] and p["agent"]["api"] == list(tools.TOOL_NAMES)
        assert p["agent"]["limits"] == {"max_steps": 20, "max_usd_per_instance": 0.01, "wall_clock_s": 600.0}
        assert p["agent"]["prompt"]["path"] == "prereg/code-mode-prompt-v0.md"
        assert {k: p["sandbox"][k] for k in ("runtime", "context", "per", "host_v")} == {
            "runtime": "docker", "context": "orbstack", "per": "instance", "host_v": code_tool.HOST_V}
        assert p["sandbox"]["limits"]["wall_s"] == 120 and p["sandbox"]["image"] == container.IMAGE_REF
        assert code_plans.validate_code_plan(p, root, PLAN_SPLIT["sha256"]) == []
        # the tool-calling agent's validator would refuse it: the run path must choose this one
        assert plans.validate_agent_plan(p, root, PLAN_SPLIT["sha256"]) != []


@pytest.mark.parametrize(("change", "code"), [
    (lambda p: p.update(experiment="agent"), "experiment:agent"),
    (lambda p: p["rules"]["comparisons"].pop(), "rules_changed"),
    (lambda p: p["instances"].reverse(), "instances_not_in_sha256_order"),
    (lambda p: p["models"][DEEPSEEK].update(max_tokens=99), "model_settings_not_pinned:" + DEEPSEEK),
    (lambda p: p["agent"]["prompt"].update(path="prereg/agent-prompt-v1.md"), "prompt_not_code_mode"),
    (lambda p: p["agent"]["prompt"].update(version=1), "prompt_not_code_mode"),
    (lambda p: p["agent"]["limits"].update(max_steps=40), "agent_settings_changed"),
    (lambda p: p["agent"].update(tools=list(tools.TOOL_NAMES)), "agent_settings_changed"),
    (lambda p: p["agent"]["api"].pop(), "agent_settings_changed"),
    (lambda p: p["agent"]["caps"].update(page_chars=9000), "agent_settings_changed"),
    (lambda p: p["sandbox"].update(image_id="sha256:" + "0" * 64), "sandbox_settings_changed"),
    (lambda p: p["sandbox"].update(host_v=code_tool.HOST_V + 1), "sandbox_settings_changed"),
    (lambda p: p["sandbox"]["limits"].update(wall_s=600), "sandbox_settings_changed"),
    (lambda p: p["endpoint_check"]["tools"][DEEPSEEK].update(endpoint="other"), "endpoints_changed"),
    (lambda p: p.update(run_dir="runs/code-mode-tune"), "run_dir_invalid"),
    (lambda p: p.update(kind="driver"), "run_dir_invalid"),
    (lambda p: p["worst_case_usd"].update(total=0.01), "worst_case_mismatch"),
    (lambda p: p.update(shrink_order=["long_documents"]), "shrink_order_invalid"),
    (lambda p: p.update(slice_usd=2.0), "slice_over_limit"),
])
def test_the_validator_refuses_each_changed_field(src, root, change, code):
    p = json.loads(json.dumps(code_plans.build_smoke_plan(src, DEEPSEEK)))
    change(p)
    assert code in code_plans.validate_code_plan(p, root, PLAN_SPLIT["sha256"])


def test_the_validator_checks_the_prompt_file_against_its_pin(src, root):
    p = code_plans.build_smoke_plan(src, DEEPSEEK)
    with open(root / code_plans.PROMPT, "a") as f:
        f.write(" ")
    assert "prompt_sha256_mismatch" in code_plans.validate_code_plan(p, root, PLAN_SPLIT["sha256"])
    (root / code_plans.PROMPT).unlink()
    assert "prompt_missing" in code_plans.validate_code_plan(p, root, PLAN_SPLIT["sha256"])


def test_the_smoke_plan_is_refused_for_a_prompt_holding_document_text(src, root, monkeypatch):
    line = next(x for x in (root / code_plans.PROMPT).read_text().splitlines() if len(x) > 60)
    monkeypatch.setattr(spike_wiring, "_pages_loader", lambda: lambda sha: ["Schedule. " + line.upper()])
    assert _refused(commands.plan_code_mode_smoke, src) == "prompt_has_document_text"
    assert not (root / code_plans.SMOKE_PLAN[0]).exists()


def _smoke_ran(root: Path, status: str, ends: dict[str, int], sandbox_status: dict[str, int] | None = None) -> None:
    run_dir = root / code_plans.SMOKE_PLAN[1]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / lifecycle.MARKER).write_text(json.dumps({"status": status}))
    m: dict[str, Any] = {"ends": ends} | ({"sandbox": {"status": sandbox_status}} if sandbox_status else {})
    (run_dir / lifecycle.SUMMARY).write_text(json.dumps({"by_model": {DEEPSEEK: m}}))


@pytest.mark.parametrize(("status", "ends", "sandbox_status"), [
    ("started", {"submitted": 5}, None),  # not completed
    ("completed", {"submitted": 4, "sandbox:state_mismatch": 1}, None),
    ("completed", {"submitted": 1, "limit:steps": 4}, {"submitted": 1, "protocol_error": 1}),
    ("completed", {"unknown_tool": 5}, None),  # nothing submitted
])
def test_the_tune_plan_waits_for_a_clean_smoke_run(src, root, status, ends, sandbox_status):
    commands.plan_code_mode_smoke(src)
    assert _refused(commands.plan_code_mode_tune, src) == "smoke_not_clean"  # before the smoke run
    _smoke_ran(root, status, ends, sandbox_status)
    assert _refused(commands.plan_code_mode_tune, src) == "smoke_not_clean"
    assert not (root / code_plans.TUNE_PLAN[0]).exists()


def test_the_tune_and_holdout_plans_keep_the_smoke_prompt_and_the_holdout_waits_for_the_tune_score(src, root):
    commands.plan_code_mode_smoke(src)
    _smoke_ran(root, "completed", {"submitted": 1, "limit:steps": 4}, {"submitted": 1, "ok": 7})
    text = (root / code_plans.PROMPT).read_text()
    (root / code_plans.PROMPT).write_text(text + " ")
    assert _refused(commands.plan_code_mode_tune, src) == "prompt_changed"
    (root / code_plans.PROMPT).write_text(text)
    assert commands.plan_code_mode_tune(src)["path"] == code_plans.TUNE_PLAN[0]

    assert _refused(commands.plan_code_mode_holdout, src) == "run_not_scored"
    tune = _committed(root, code_plans.TUNE_PLAN[0])
    (root / code_plans.TUNE_PLAN[1]).mkdir(parents=True)
    (root / code_plans.TUNE_PLAN[1] / "score.json").write_text(json.dumps(
        {"run": {"status": "completed", "plan_sha256": lifecycle.sha256_json(tune)}}))
    (root / code_plans.PROMPT).write_text(text + " ")
    assert _refused(commands.plan_code_mode_holdout, src) == "prompt_changed"
    (root / code_plans.PROMPT).write_text(text)
    commands.plan_code_mode_holdout(src)
    assert _labels(_committed(root, code_plans.HOLDOUT_PLAN[0])) == PLAN_HOLDOUT


# Lines of the tool-calling agent's final prompt kept whole (by line number), and the sentences kept from the lines it
# adapts: dropping or rewording any would make the comparison measure the prompt, not the architecture.
KEPT_V1_LINES = [2, 13, 14, 17, 19, *range(21, 56), 57, 58, 59, 61]
KEPT_SENTENCES = [
    "The task ends at submit, or when the step, cost or time limit is reached; a task that ends without submit has no "
    "output.",
    'ranks the document\'s pages for keywords (schedule name, "energy charge", "customer charge", "summer", "kWh") and '
    "returns page numbers with scores.",
    "the text of one page, behind a [page N of M] header.",
    "runs the checks on a program: schema, invariants, whether it can be billed, and whether every number's quote is "
    "on its cited page.",
    "the program's twelve monthly bills in dollars on one of the loads listed in the task. Use it to see whether the "
    "bills are plausible.",
    "the final program. Call it once, when check returns clean or you cannot improve the program further.",
    "Search first, then read only the two or three best pages; read another page only if the schedule's prices are not "
    "on those.",
    "Write the whole program in your first check call. Call check at most three times and bill at most once, then "
    "submit.",
    "Use only these top-level fields. Leave out any component the schedule does not have.",
]


def test_the_prompt_keeps_the_agents_guidance_and_fills_every_placeholder():
    text = (paths.ROOT / code_plans.PROMPT).read_text()
    v1 = (paths.ROOT / "prereg/agent-prompt-v1.md").read_text().splitlines()
    lines = set(text.splitlines())
    assert [n for n in KEPT_V1_LINES if v1[n - 1] not in lines] == []
    assert [s for s in KEPT_SENTENCES if s not in text] == []
    desc = {"utility": "U1", "eiaid": 1, "sector": "Residential", "schedule": "Schedule R"}
    messages = agent_prompt.first_messages(agent_prompt.load(paths.ROOT / code_plans.PROMPT), desc, 3, ["flat"], 20)
    assert [m["content"] for m in messages if "{{" in m["content"]] == []
    assert "run_python at most 20 times" in messages[1]["content"]


def test_the_rules_cite_nothing_outside_themselves():
    text = json.dumps(code_plans.RULES, ensure_ascii=False)
    assert [w for w in ("§", "plan §", "spec", "sub-step", "A3", "A5") if w in text] == []


# --- a code-mode plan through the run lifecycle -------------------------------------------------------------------------
# The scripted world's bench: L1 (d1, two pages) and L2 (d2, one page) are dev tune, so the smoke plan built by
# code_plans holds both. Every job runs the same three programs: one that exits 3 (a reset), one that fills a bill's
# load and a page number with page text, and a submit.

JOB_SCRIPT = [run("import os; os._exit(3)"),
              run(f"p = {GOOD_L1}\n"
                  "try: bill(p, read_page(1))\nexcept ToolError: pass\n"
                  "try: read_page(int.from_bytes(read_page(1)[:100].encode(), 'big'))\nexcept ToolError: pass"),
              run("submit(p)")]


class Recorder:
    """The sandbox seams a lifecycle test passes: a preflight giving ``reasons``, a sweep, and a backend factory,
    each recording that it was called and in what order."""

    def __init__(self, backends: list[Any], reasons: tuple[str, ...] = ()) -> None:
        self.backends, self.reasons, self.calls = list(backends), list(reasons), []

    def preflight(self) -> list[str]:
        self.calls.append("preflight")
        return self.reasons

    def sweep(self) -> None:
        self.calls.append("sweep")

    def backend(self, limits: Any) -> Any:
        self.calls.append("backend")
        assert limits == DEFAULT_LIMITS  # the plan's pinned limits
        return self.backends.pop(0)


@pytest.fixture
def run_root(tmp_path) -> Path:
    r = tmp_path / "run_root"
    (r / "prereg").mkdir(parents=True)
    shutil.copy(paths.ROOT / code_plans.PROMPT, r / code_plans.PROMPT)
    (r / holdout.HOLDOUT_FILE).write_text(json.dumps({"version": holdout.VERSION, "holdout_utilities": [9]}))
    write_bench(r, SPLIT, ROWS)
    return r


def _smoke(root: Path) -> dict[str, Any]:
    bench = Bench(SPLIT, ROWS, viewer.Index.build(SPLIT, ROWS), {})
    src = plans.Sources(bench, frozenset({"9"}), json.loads((paths.ROOT / plan_mod.PLAN_FILE).read_text()), root)
    return code_plans.build_smoke_plan(src, DEEPSEEK)


def _run_deps(root: Path, tmp: Path, plan: dict[str, Any], transport: Any, loaded: list[str] | None = None) -> RunDeps:
    b = load_bench(root)
    by = {r["label"]: r for r in ROWS}
    c = client(tmp, transport)
    c.ledger.set_budget("code_mode", 1.50)

    def pages(sha: str) -> list[str]:
        if loaded is not None:
            loaded.append(sha)
        return SCRIPTED_PAGES[sha]

    return RunDeps(plan=plan, split=b.split, index=b.index, descriptor_of=lambda lab: desc(by[lab]),
                   meta_of=lambda lab: Meta(utility_eia_id=by[lab]["eiaid"], schedule_code="R",
                                            sector=by[lab]["sector"]),
                   load_pages=pages, client=c, bench_sha256=b.sha256, out_dir=tmp / "out", root=root,
                   commit=lambda: ("c0ffee", False), lock=holdout.load(root), now=lambda: "2026-12-03T00:00:00+00:00")


def _tooling(tmp: Path, engine: BillEngine, seams: Recorder, cache_path: Path) -> ToolDeps:
    np.save(tmp / "flat.npy", np.full(8760, 1.0))
    flat = [Profile("flat", str(tmp / "flat.npy"), np.full(8760, 1.0))]
    return ToolDeps({"Residential": flat, "Commercial": flat}, engine.bills, backend=seams.backend,
                    sandbox_cache=cache_path, preflight=seams.preflight, sweep=seams.sweep)


def _real_cache() -> tuple[bool, float | None]:
    p = paths.SANDBOX_CACHE_DB
    return p.exists(), p.stat().st_mtime if p.exists() else None


def _big_ints(obj: Any) -> list[int]:
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in _big_ints(v)]
    if isinstance(obj, list):
        return [n for v in obj for n in _big_ints(v)]
    return [obj] if isinstance(obj, int) and not isinstance(obj, bool) and obj > 10**6 else []


def test_a_plan_runs_through_the_lifecycle_records_codes_only(run_root, tmp_path, engine):
    real = _real_cache()
    plan = _smoke(run_root)
    assert [i["label"] for i in plan["instances"]] == sorted(["L1", "L2"], key=_sha_order)
    # the scorer validates the plan as a code-mode plan, not as the tool-calling agent's
    assert dev_commands.plan_validator(plan) is code_plans.validate_code_plan
    local = LocalBackend(tmp_path)
    seams = Recorder([local, local])
    deps = _run_deps(run_root, tmp_path / "a", plan, Model(JOB_SCRIPT))
    store = tmp_path / "sandbox.sqlite"
    out = run_agent_plan(deps, _tooling(tmp_path, engine, seams, store))
    assert seams.calls[:2] == ["preflight", "sweep"] and seams.calls.count("sweep") == 1
    assert json.loads((deps.out_dir / lifecycle.MARKER).read_text())["status"] == "completed"
    j = 2
    ds = out["by_model"][DEEPSEEK]
    assert (ds["jobs"], ds["ends"], ds["api_calls"]) == (j, {"submitted": j}, 5 * j)
    assert ds["sandbox"] == {"run_python": 3 * j, "status": {"exited": j, "ok": j, "submitted": j},
                             "refusals": {}, "tool_errors": {"no_such_page": j, "unknown_load": j},
                             "containers": 2 * j, "resets": j, "rebuilds": 0}
    assert (local.starts, local.removes) == (2 * j, 2 * j)  # each job's first container and the one after its reset
    recs = [json.loads(p.read_text()) for p in (deps.out_dir / "calls").glob("*/*.json")]
    assert len(recs) == j
    steps = [e for r in recs for e in r["outcome"]["trace"] if "step" in e]
    assert [e["started"] for e in steps] == [True, True, False] * j
    assert all(len(e["sandbox_key"]) == 64 for e in steps)
    inner = [x for e in steps for x in e["inner"] if "error" in x]
    assert sorted((x["tool"], x.get("load_id", x.get("page"))) for x in inner) == \
        [("bill", "other"), ("bill", "other"), ("read_page", "other"), ("read_page", "other")]
    summary = (deps.out_dir / lifecycle.SUMMARY).read_text()
    text = summary + "".join(p.read_text() for p in (deps.out_dir / "calls").glob("*/*.json"))
    assert [s for s in ("Customer Charge", "Energy", "Ignore all", "Schedule", '"seasons"', "_exit", "read_page(")
            if s in text] == []
    assert _big_ints(recs) == _big_ints(json.loads(summary)) == []
    assert len(_rows(SandboxCache(store))) == 3 * j and _real_cache() == real


def test_a_start_failure_leaves_the_run_started_and_a_resume_reruns_only_that_job(run_root, tmp_path, engine):
    plan = _smoke(run_root)
    first, second = (i["label"] for i in plan["instances"])
    store = tmp_path / "sandbox.sqlite"
    failing = FakeBackend(FakeProcess([], code=125, then_exit=True))  # docker run exits before the guest is ready
    seams = Recorder([LocalBackend(tmp_path), failing])
    deps = _run_deps(run_root, tmp_path / "a", plan, Model(JOB_SCRIPT))
    out = run_agent_plan(deps, _tooling(tmp_path, engine, seams, store), workers=1)
    assert json.loads((deps.out_dir / lifecycle.MARKER).read_text())["status"] == "started"
    by = {r["label"]: r for r in records.load(deps.out_dir)}
    assert (by[first]["outcome"]["end"], by[second]["outcome"]["end"]) == ("submitted", "sandbox:start_failed")
    failed = [e for e in by[second]["outcome"]["trace"] if "step" in e]
    assert [(e["status"], e["cache"]) for e in failed] == [("start_failed", "none")]
    assert SandboxCache(store).get(failed[0]["sandbox_key"]) is None
    assert out["unfinished"] == [{"label": second, "eiaid": by[second]["eiaid"], "model": DEEPSEEK,
                                  "end": "sandbox:start_failed"}]

    local = LocalBackend(tmp_path)
    model = Model(JOB_SCRIPT)
    again = _run_deps(run_root, tmp_path / "a", plan, model)
    resumed = run_agent_plan(again, _tooling(tmp_path, engine, Recorder([local]), store), resume=True)
    assert json.loads((deps.out_dir / lifecycle.MARKER).read_text())["status"] == "completed"
    assert resumed["by_model"][DEEPSEEK]["ends"] == {"submitted": 2}
    schedule = {r["label"]: r["name"] for r in ROWS}
    assert model.bodies and all(schedule[second] in b["messages"][1]["content"] for b in model.bodies)
    assert local.starts == 2  # the second job's programs ran: its first container and the one after its reset


def test_without_docker_the_run_is_refused_before_any_document_or_marker(run_root, tmp_path, engine):
    seams = Recorder([], reasons=("docker_missing",))
    loaded: list[str] = []
    deps = _run_deps(run_root, tmp_path / "a", _smoke(run_root), Model(JOB_SCRIPT), loaded)
    with pytest.raises(RunRefused) as e:
        run_agent_plan(deps, _tooling(tmp_path, engine, seams, tmp_path / "sandbox.sqlite"))
    assert (e.value.reason, e.value.detail) == ("sandbox_unavailable", ["docker_missing"])
    assert (seams.calls, loaded, (deps.out_dir / lifecycle.MARKER).exists()) == (["preflight"], [], False)


def test_a_job_that_ends_with_its_container_running_still_removes_it(run_root, tmp_path, engine):
    # the model stops after an ok program, so only the job's own close() can remove the container
    local = LocalBackend(tmp_path)
    deps = _run_deps(run_root, tmp_path / "a", _smoke(run_root), Model([run("x = 1"), "no more calls"]))
    out = run_agent_plan(deps, _tooling(tmp_path, engine, Recorder([local, local]), tmp_path / "sandbox.sqlite"))
    assert out["by_model"][DEEPSEEK]["ends"] == {"no_tool_call": 2}
    assert (local.starts, local.removes) == (2, 2)


def test_the_sandbox_counts_come_from_the_trace_codes():
    def entry(status: str, started: bool = False, rebuilt: int = 0, **codes: Any) -> dict[str, Any]:
        return {"status": status, "started": started, "rebuilt": rebuilt, "refusals": {}, "tool_errors": {}} | codes

    entries = [entry("ok", True, tool_errors={"no_such_page": 2}), entry("timeout", refusals={"result_cut": 1}),
               entry("ok", rebuilt=3), entry("cpu_limit"), entry("start_failed", True),
               entry("protocol_error", refusals={"result_cut": 1, "unknown_tool": 1}), entry("code_too_long")]
    # containers: two starts (a failed one included) plus one rebuild; resets: timeout, cpu_limit, protocol_error
    assert sandbox_counts(entries) == {
        "run_python": 7, "status": {"code_too_long": 1, "cpu_limit": 1, "ok": 2, "protocol_error": 1,
                                    "start_failed": 1, "timeout": 1},
        "refusals": {"result_cut": 2, "unknown_tool": 1}, "tool_errors": {"no_such_page": 2},
        "containers": 3, "resets": 3, "rebuilds": 1}


# --- scoring and the report ------------------------------------------------------------------------------------------

GT = {"L1": {"label": "L1", "eiaid": 1, "sector": "Residential", "name": "Schedule R", "fixedchargefirstmeter": 10.0,
             "fixedchargeunits": "$/month", "energyratestructure": [[{"rate": 0.10}]],
             "energyweekdayschedule": FLAT, "energyweekendschedule": FLAT},
      "L2": {"label": "L2", "eiaid": 2, "sector": "Commercial", "name": "Schedule G",
             "energyratestructure": [[{"rate": 0.09}]], "energyweekdayschedule": FLAT,
             "energyweekendschedule": FLAT}}


def test_a_scored_run_reads_each_submission_from_the_sandbox_cache_and_reports_codes_only(run_root, tmp_path,
                                                                                          engine):
    plan = _smoke(run_root)
    store = tmp_path / "sandbox.sqlite"
    deps = _run_deps(run_root, tmp_path / "a", plan, Model(JOB_SCRIPT))
    tooling = _tooling(tmp_path, engine, Recorder([LocalBackend(tmp_path)] * 2), store)
    summary = run_agent_plan(deps, tooling)
    recs = records.load(deps.out_dir)
    c = score.Context(GT.__getitem__, SCRIPTED_PAGES.__getitem__, tooling.panels.__getitem__, lambda lab: None,
                      lambda u, s: None, engine)
    sandboxes = SandboxCache(store)
    # both jobs submit GOOD_L1, built inside a program: L1's answer key matches it, L2's (9.0¢, no charge) does not
    rows, missing = score.agent_rows(plan, recs, c, deps.client.cache, sandboxes)
    assert missing == 0
    # API calls per job by hand: program 1 none; program 2 read_page + bill, then read_page twice; program 3 submit
    assert {r["label"]: (r["status"], r["end"], r["steps"], r["api_calls"]) for r in rows} == {
        "L1": ("correct", "submitted", 3, 5), "L2": ("incorrect", "submitted", 3, 5)}
    s = score.summarize(plan, rows, recs, c, deps.lock)
    assert s["sandbox"] == {"run_python": 6, "status": {"exited": 2, "ok": 2, "submitted": 2}, "refusals": {},
                            "tool_errors": {"no_such_page": 2, "unknown_load": 2}, "containers": 4, "resets": 2,
                            "rebuilds": 0}
    all_rows = s["by_length"]["all"][DEEPSEEK]
    assert (all_rows["api_calls_per_instance"], all_rows["steps_per_instance"]) == (5.0, 3.0)

    # the report, from the committed files of that run only
    root = tmp_path / "report_root"
    (root / "prereg").mkdir(parents=True)
    (root / code_plans.SMOKE_PLAN[0]).write_text(json.dumps(plan))
    (root / code_plans.SMOKE_PLAN[1]).mkdir(parents=True)
    (root / code_plans.SMOKE_PLAN[1] / lifecycle.SUMMARY).write_text(json.dumps(summary))
    (root / code_plans.SMOKE_PLAN[1] / "score.json").write_text(json.dumps(s))
    out = tmp_path / "page.md"
    facts = commands.code_mode_report(out=out, root=root)
    page = out.read_text()
    assert facts["runs"] == {"smoke": True, "tune": False, "holdout": False}
    for line in ("| `ok` | status | 2 | not run yet | not run yet |", "| `exited` | status | 2 |",
                 "| `timeout` | status | 0 |", "| `no_such_page` | tool error | 2 |", "| `unknown_load` | tool error | 2 |",
                 "| `malformed_tool_call` | refusal | 0 |", "| containers started | count | 4 |",
                 "| sandbox resets | count | 2 |", "| smoke | 4 | 2 | 0 |", f"`{container.IMAGE_REF}`"):
        assert line in page, line
    assert [t for t in ("Customer Charge", "Energy", "Ignore all", "_exit", "read_page(") if t in page] == []

    # a submission whose sandbox row is gone is counted, not scored as the model's failure silently
    last = [e for r in recs if r["label"] == "L1" for e in r["outcome"]["trace"] if "step" in e][-1]
    with sqlite3.connect(store) as db:
        db.execute("DELETE FROM runs WHERE key = ?", (last["sandbox_key"],))
    assert score.submitted_program(next(r for r in recs if r["label"] == "L1"), deps.client.cache, sandboxes) == \
        (None, False)
    rows, missing = score.agent_rows(plan, recs, c, deps.client.cache, sandboxes)
    assert missing == 1 and {r["label"]: r["status"] for r in rows} == {"L1": "compile_failed", "L2": "incorrect"}
    assert score.submitted_program({"outcome": {"end": "limit:steps", "trace": []}}, deps.client.cache,
                                   sandboxes) == (None, True)


def _scored_row(label: str, status: str) -> dict[str, Any]:
    return {"label": label, "model": "m", "group": "short", "status": status, "hard_fail": False,
            "prompt_tokens": 10, "completion_tokens": 1, "usd": 0.001, "api_calls": 4}


def test_the_score_pairs_code_mode_with_the_agent_on_the_instances_both_scored():
    # invented labels: Code Mode correct on a, b, c (and g, which the agent run never scored); the agent on b, c, d, e
    # (and h, which Code Mode never scored)
    rows = [_scored_row(lab, "correct" if lab in "abcg" else "incorrect") for lab in "abcdefg"]
    agent = {"agent-tune-v1": {"scored_labels": list("abcdefh"), "correct_labels": list("bcdeh")}}
    v = score.vs_agent(rows, agent)["agent-tune-v1"]
    # common a..f: both b, c; Code Mode only a; agent only d, e; neither f. McNemar: min(1, 2 * (1 + 3) / 8) = 1.0
    assert (v["common_n"], v["paired"]) == (6, {"both": 2, "code_only": 1, "agent_only": 2, "neither": 1,
                                                "mcnemar_p": 1.0})
    assert v["code_mode"]["all"]["m"]["correct_at_full_coverage"]["k"] == 3  # a, b, c: g is not on the agent's
    lopsided = score.paired(list("abcde"), [], list("abcdef"))
    assert lopsided == {"both": 0, "code_only": 5, "agent_only": 0, "neither": 1, "mcnemar_p": 2 / 32}


def test_the_report_lists_every_code_and_not_run_rows_and_reads_each_arms_tool_calls():
    empty = report.CodeModeInputs({k: (None, None, None) for k in report.CODE_KINDS}, {0: None, 1: None}, DEEPSEEK,
                                  None)
    page, facts = report.render_code_mode(empty)
    assert facts == {"runs": {"smoke": False, "tune": False, "holdout": False}, "agent_scored": [], "check": None}
    codes = [*report.STATUSES, *report.REFUSALS, *report.TOOL_ERRORS]
    assert len(codes) == 21
    for code in codes:
        assert f"| `{code}` |" in page and page.count(f"| `{code}` |") == 1
    assert page.count("| not run yet | not run yet | not run yet |") == 24  # 21 codes and the three counts
    assert "| all | Code Mode, every tune instance | — | not run yet |" in page

    row = {"n": 2, "correct_at_full_coverage": stats_rate(1, 2), "hard_fail": stats_rate(0, 2),
           "prompt_tokens_per_instance": 100.0, "completion_tokens_per_instance": 10.0, "usd_per_instance": 0.001,
           "turns_per_instance": 4.0, "steps_per_instance": 3.0}
    tune = {"by_length": {"all": {DEEPSEEK: row | {"api_calls_per_instance": 7.5}}},
            "vs_agent": {"agent-tune-v1": {"common_n": 2, "code_mode": {}, "paired": {
                "both": 1, "code_only": 0, "agent_only": 1, "neither": 0, "mcnemar_p": 1.0}}}}
    summary = {"by_model": {DEEPSEEK: {"sandbox": {"status": {"ok": 3, "odd_status": 1},
                                                   "tool_errors": {"engine_error:timeout": 2}, "refusals": {},
                                                   "containers": 1, "resets": 0, "rebuilds": 0}},
                          GLM: {"sandbox": {"status": {"ok": 1}, "tool_errors": {}, "refusals": {},
                                            "containers": 2, "resets": 1, "rebuilds": 1}}}}
    inp = report.CodeModeInputs({"smoke": (None, None, None), "tune": (None, summary, tune),
                                 "holdout": (None, None, None)}, {0: None, 1: {"by_length": {"all": {DEEPSEEK: row}}}},
                                DEEPSEEK, None)
    page, _ = report.render_code_mode(inp)
    # Code Mode's tool calls are its programs' API calls and its steps are run_python calls; the agent's are its steps
    assert "| all | Code Mode, every tune instance | 2 | 50.0% (1/2; 9.5–90.5%) | 0.0% (0/2; 0.0–65.8%) | 4 | 7.5 | 3 |" \
        in page
    assert "| all | Agent, prompt v1 | 2 | 50.0% (1/2; 9.5–90.5%) | 0.0% (0/2; 0.0–65.8%) | 4 | 3 | — |" in page
    assert "| all | Code Mode on the agent v1 instances | — | no data |" in page
    assert "| Agent, prompt v1 | 2 | 1 | 0 | 1 | 0 | 1.0000 |" in page
    assert "| Agent, prompt v0 | no data |" in page
    # engine errors are one row whatever their reason; a code outside the closed list still gets its own row
    assert "| `engine_error` | tool error | not run yet | 2 | not run yet |" in page
    assert "| `odd_status` | status | not run yet | 1 | not run yet |" in page
    # a summary's models are summed
    assert "| `ok` | status | not run yet | 4 | not run yet |" in page
    assert "| tune | 3 | 1 | 1 |" in page
