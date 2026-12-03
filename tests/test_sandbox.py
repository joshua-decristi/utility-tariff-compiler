"""The sandbox host and guest, offline: the real guest runs as a local subprocess (``LocalBackend``) or a fake process
plays canned guest lines (``FakeProcess``). Expected values are worked out by hand from the protocol and the limits.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from sandbox_world import READY, FakeBackend, FakeProcess, LocalBackend, docker_gate, done, line
from tariff_compiler.sandbox import container
from tariff_compiler.sandbox.container import GUEST_SHA256, GUEST_SOURCE, IMAGE_ID, IMAGE_REF, Limits, docker_args
from tariff_compiler.sandbox.session import Reply, RunReport, Sandbox

NAMES = frozenset({"search", "read_page", "check", "bill", "submit"})
GUEST_PATH = Path(container.__file__).with_name("guest.py")


class Stub:
    """An ``on_call`` that only answers, and records what reached it."""

    def __init__(self, read_delay: float = 0.0) -> None:
        self.seen: list[tuple[str, dict[str, Any]]] = []
        self.read_delay = read_delay

    def __call__(self, tool: str, args: dict[str, Any]) -> Reply:
        self.seen.append((tool, args))
        if tool == "search":
            return Reply(ok=True, value=[{"page": 2, "score": 1.5}], codes={"tool": tool})
        if tool == "read_page":
            time.sleep(self.read_delay)
            return Reply(ok=True, value=f"p{args['page']}", codes={"tool": tool})
        if tool == "submit":
            return Reply(ok=True, accepted=True, codes={"tool": tool})
        return Reply(ok=True, value={"clean": True, "problems": []}, codes={"tool": tool})


def never(tool: str, args: dict[str, Any]) -> Reply:
    raise AssertionError(f"on_call reached with {tool}")


@pytest.fixture
def local(tmp_path):
    return LocalBackend(tmp_path)


def run_once(backend, code: str, on_call=None, calls_left: int = 20, **limits: Any) -> RunReport:
    sb = Sandbox(backend, Limits(**limits), NAMES)
    try:
        return sb.run(code, calls_left, on_call or Stub())
    finally:
        sb.close()


# --- what comes back -----------------------------------------------------------------------------------------------


def test_printed_output_only_comes_back_and_api_calls_reach_the_host_typed(local):
    stub = Stub()
    r = run_once(local, 'print(search("energy")[0]["page"]); print(len(read_page(2))); '
                        'check({"max": null, "on": true, "off": false})', stub)
    assert (r.status, r.output, r.calls) == ("ok", "2\n2\n", 3)  # read_page(2) is "p2": length 2
    assert stub.seen == [("search", {"query": "energy"}), ("read_page", {"page": 2}),
                         ("check", {"program": {"max": None, "on": True, "off": False}})]

    # four threads wait on read_page at once: each must get its own reply, in a frame order the host accepts
    r = run_once(local, "from concurrent.futures import ThreadPoolExecutor\n"
                        "with ThreadPoolExecutor(4) as ex: print(list(ex.map(read_page, [1, 2, 3, 4])))",
                 Stub(read_delay=0.05))
    assert (r.status, r.output, r.calls) == ("ok", "['p1', 'p2', 'p3', 'p4']\n", 4)

    # an argument JSON cannot encode raises in the program and uses no id, so the next call is still in sequence
    stub = Stub()
    r = run_once(local, 'try: check({1, 2})\nexcept TypeError: pass\nprint(search("x")[0]["page"])', stub)
    assert (r.status, r.output, r.calls) == ("ok", "2\n", 1)
    assert stub.seen == [("search", {"query": "x"})]


def test_an_uncaught_error_returns_only_the_program_frames(local):
    r = run_once(local, "x")
    assert (r.status, r.error_type) == ("error", "NameError")
    assert r.output == ('Traceback (most recent call last):\n  File "<program>", line 1, in <module>\n'
                        "NameError: name 'x' is not defined\n")


@pytest.mark.parametrize(("n", "chars", "text"), [
    (7999, 8000, "a" * 7999 + "\n"),
    (8000, 8001, "a" * 6000 + "\n[1 characters cut]\n" + "a" * 1999 + "\n"),
    (10000, 10001, "a" * 6000 + "\n[2001 characters cut]\n" + "a" * 1999 + "\n"),
])
def test_output_over_the_cap_keeps_head_and_tail(local, n, chars, text):
    r = run_once(local, f'print("a" * {n})')
    assert (r.status, r.output_chars, r.output, r.cut) == ("ok", chars, text, chars > 8000)


def test_strings_that_cannot_be_utf8_never_leave_the_session(local):
    r = run_once(local, "print(chr(0xD800))")
    assert (r.status, r.output) == ("ok", "�\n")
    r.output.encode()

    r = run_once(local, "for a in ({'q': chr(0xD800)}, {chr(0xD800): 1}):\n"
                        "    try: check(a)\n    except ToolError: pass\nprint('ok')", never)
    assert (r.status, r.output, r.calls) == ("ok", "ok\n", 2)
    assert r.refusals == {"malformed_tool_call": 2}

    proc = FakeProcess([READY, line('{"op": "call", "id": 1, "tool": "\\ud800", "args": {}}'), done()])
    r = run_once(FakeBackend(proc), "pass", never)
    assert r.inner == ({"tool": "other", "refused": "unknown_tool"},)
    assert proc.sent()[1] == {"op": "reply", "id": 1, "ok": False, "error": "unknown_tool", "detail": ""}


def test_code_over_40000_characters_starts_nothing(local):
    r = run_once(local, "#" * 40001)
    assert (r.status, local.starts) == ("code_too_long", 0)
    assert run_once(local, "#" * 40000).status == "ok"


# --- frames the host refuses ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [
    line("not json"),
    line([1]),
    line({"op": "hello"}),
    line({"op": "call", "id": 2, "tool": "search", "args": {}}),
    b"x" * (1048576 + 1) + b"\n",
    READY,
    line({"op": "done", "status": "submitted", "error_type": None, "output": "", "output_chars": 0}),
    b"[" * 200000 + b"\n",
    line({"op": "done", "status": "ok", "error_type": None, "output": 5, "output_chars": 1}),
    line({"op": "done", "status": "ok", "error_type": None, "output": "", "output_chars": "9"}),
    line({"op": "done", "status": "ok", "error_type": None, "output": "", "output_chars": True}),
    line({"op": "done", "status": "ok", "error_type": None, "output": "", "output_chars": -1}),
    line({"op": "done", "status": "ok", "error_type": None, "output": "", "output_chars": 10**300}),
    line({"op": "done", "status": "ok", "error_type": None, "output": "a" * 8001, "output_chars": 8001}),
], ids=["not_json", "array", "unknown_op", "id_skipped", "over_1mib", "second_ready", "done_submitted",
        "deep_nesting", "output_not_str", "chars_str", "chars_bool", "chars_negative", "chars_huge",
        "output_over_cap"])
def test_a_malformed_or_oversized_frame_is_a_protocol_error(bad):
    proc = FakeProcess([READY, bad])
    backend = FakeBackend(proc)
    r = run_once(backend, "pass", never)
    assert (r.status, r.accepted, r.reset, backend.removes) == ("protocol_error", False, True, 1)


def test_a_frame_written_between_programs_is_a_protocol_error():
    proc = FakeProcess([READY, done("1\n"), done("forged\n")])
    backend = FakeBackend(proc)
    sb = Sandbox(backend, Limits(), NAMES)
    assert sb.run("print(1)", 20, never).status == "ok"
    assert proc.stdout.drained.wait(5)  # the reader has queued the stray line
    r = sb.run("print(2)", 20, never)
    assert (r.status, r.started, backend.removes, len(proc.stdin.writes)) == ("protocol_error", False, 1, 1)
    sb.close()
    assert backend.removes == 1


def test_a_forged_done_cannot_claim_a_submission():
    proc = FakeProcess([READY, line({"op": "done", "status": "submitted", "error_type": None, "output": "",
                                     "output_chars": 0})])
    r = run_once(FakeBackend(proc), "pass", never)
    assert (r.status, r.accepted) == ("protocol_error", False)


# --- exits and ends ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("client", "facts", "status"), [
    (152, (152, False), "cpu_limit"),
    (137, (137, True), "memory_limit"),
    (137, (137, False), "cpu_limit"),
    (137, None, "host_failed"),
    (125, None, "host_failed"),
    (125, (137, False), "host_failed"),
    (125, (125, False), "exited"),
    (1, (1, False), "exited"),
])
def test_exit_codes_map_to_statuses_from_host_facts(client, facts, status):
    proc = FakeProcess([READY], code=client, then_exit=True)
    backend = FakeBackend(proc, facts=facts)
    r = run_once(backend, "pass", never)
    assert (r.status, r.reset, backend.removes) == (status, True, 1)
    assert r.exit == client


def test_a_guest_that_exits_mid_call_ends_the_program_without_crashing_the_host():
    proc = FakeProcess([READY, line({"op": "call", "id": 1, "tool": "search", "args": {"query": "q"}})], code=1,
                       then_exit=True, write_faults={1: "break"})
    r = run_once(FakeBackend(proc), "pass", Stub())
    assert (r.status, r.exit, r.calls) == ("exited", 1, 1)


@pytest.mark.parametrize("eof", [True, False], ids=["stdout_closed", "stdout_still_open"])
@pytest.mark.parametrize(("client", "facts", "status"), [(137, None, "host_failed"), (3, (3, False), "exited")])
def test_a_container_that_died_while_idle_is_found_before_the_next_program(client, facts, status, eof):
    proc = FakeProcess([READY, done("a\n")], code=client, then_exit=True, eof=eof)
    backend = FakeBackend(proc, facts=facts)
    sb = Sandbox(backend, Limits(), NAMES)
    assert sb.run("print('a')", 20, never).status == "ok"
    r = sb.run("print('b')", 20, never)
    assert (r.status, r.reset, r.started, backend.removes) == (status, True, False, 1)
    assert [f["op"] for f in proc.sent()] == ["run"]  # the second program was never sent
    sb.close()
    assert backend.removes == 1


def test_the_container_outlives_ok_and_error_and_is_replaced_after_a_timeout(local):
    sb = Sandbox(local, Limits(wall_s=1), NAMES)
    got = [sb.run(code, 20, never) for code in ["x = 1", "1/0", "print(x)", "while True: pass", "print(x)"]]
    assert [r.status for r in got] == ["ok", "error", "ok", "timeout", "error"]
    assert got[2].output == "1\n"
    assert got[3].reset and got[4].error_type == "NameError"
    assert [r.started for r in got] == [True, False, False, False, True]
    sb.close()
    sb.close()
    assert local.starts == local.removes == 2


def test_an_exception_from_on_call_removes_the_container_before_it_leaves(local):
    def interrupt(tool, args):
        assert local.removes == 0
        raise KeyboardInterrupt

    sb = Sandbox(local, Limits(), NAMES)
    with pytest.raises(KeyboardInterrupt):
        sb.run('search("q")', 20, interrupt)
    assert (local.starts, local.removes, sb.live) == (1, 1, False)
    sb.close()
    assert local.removes == 1


@pytest.mark.parametrize("remove_raises", [None, subprocess.TimeoutExpired("docker rm", 10)])
def test_a_host_write_that_blocks_is_ended_by_the_watchdog(remove_raises):
    proc = FakeProcess([READY], write_faults={0: "block"})
    backend = FakeBackend(proc, remove_raises=remove_raises)
    spans: list[tuple[str, dict[str, Any]]] = []
    sb = Sandbox(backend, Limits(wall_s=1), NAMES, span=lambda kind, **f: spans.append((kind, f)))
    t = time.monotonic()
    r = sb.run("pass", 20, never)
    assert time.monotonic() - t < 2
    assert (r.status, backend.removes, proc.kills) == ("timeout", 1, 1)
    [container_span] = [f for k, f in spans if k == "sandbox_container"]
    if remove_raises is None:
        assert container_span["remove_error"] is None
    else:
        assert container_span["remove_error"].startswith("raised:")


@pytest.mark.parametrize("calls_left", [20, 1])
def test_an_accepted_submit_ends_the_program_at_once(local, calls_left):
    t = time.monotonic()
    r = run_once(local, "p = {'a': 1}\ntry: submit(p)\nexcept BaseException: pass\nwhile True: pass",
                 calls_left=calls_left, wall_s=20)
    assert time.monotonic() - t < 5
    assert (r.status, r.accepted, r.calls, r.output, r.reset, local.removes) == ("submitted", True, 1, "", True, 1)


def test_the_call_limit_refuses_the_call_over_it_and_ends_the_program(local):
    stub = Stub()
    r = run_once(local, 'search("a"); search("b")\nwhile True: pass', stub, calls_left=1, wall_s=20)
    assert (r.status, r.calls, len(stub.seen), r.reset) == ("limit_steps", 1, 1, True)


def test_arguments_deeper_than_64_levels_are_refused_before_on_call(local):
    stub = Stub()
    # {"program": nest(n)}: the outer list sits at depth 1, so nest(63) puts its 0 at depth 64 and nest(64) at 65
    r = run_once(local, "def nest(n):\n    v = 0\n    for _ in range(n): v = [v]\n    return v\n"
                        "for n in (63, 64):\n    try: print(n, check(nest(n))['clean'])\n"
                        "    except ToolError as e: print(n, e)", stub)
    assert (r.status, r.output, r.calls) == ("ok", "63 True\n64 malformed_tool_call: \n", 2)
    assert r.refusals == {"malformed_tool_call": 1}
    assert [t for t, _ in stub.seen] == ["check"]


# --- the command, the guest hash, the CLI around it ----------------------------------------------------------------


def test_the_docker_command_carries_every_isolation_flag_and_nothing_else():
    assert docker_args("n", "o", Limits()) == [
        "docker", "run", "-i", "--sig-proxy=false", "--pull", "never", "--platform", "linux/arm64",
        "--name", "n", "--label", "utc.sandbox.owner=o",
        "--network", "none", "--read-only", "--ipc", "none", "--log-driver", "none",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
        "--cpus", "1", "--memory", "512m", "--memory-swap", "512m", "--pids-limit", "64",
        "--ulimit", "cpu=60:720", "--ulimit", "nofile=64:64", "--ulimit", "core=0:0",
        "-e", "PYTHONHASHSEED=0",
        "--workdir", "/", IMAGE_REF, "python", "-s", "-P", "-u", "-B", "-c", GUEST_SOURCE]
    fresh = subprocess.run([sys.executable, "-c", "from tariff_compiler.sandbox.container import ARGS_SHA256; "
                            "print(ARGS_SHA256)"], capture_output=True, text=True, check=True)
    assert fresh.stdout.strip() == container.ARGS_SHA256
    assert hashlib.sha256(json.dumps(docker_args("-", "-", Limits())).encode()).hexdigest() == container.ARGS_SHA256


def test_the_guest_hash_ignores_comments_and_docstrings():
    src = GUEST_PATH.read_text()
    assert container.normalise(src) == GUEST_SOURCE and '"""' not in GUEST_SOURCE
    assert hashlib.sha256(GUEST_SOURCE.encode()).hexdigest() == GUEST_SHA256
    commented = src.replace("\ndef main() -> None:\n", "\n# note\ndef main() -> None:\n")
    documented = src.replace("def main() -> None:\n", 'def main() -> None:\n    """A docstring."""\n')
    assert commented != src and documented != src
    assert container.normalise(commented) == container.normalise(documented) == GUEST_SOURCE
    changed = src.replace("os._exit(152)", "os._exit(153)")
    assert changed != src and container.normalise(changed) != GUEST_SOURCE


def test_the_docker_cli_gets_a_minimal_environment(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-canary")
    monkeypatch.setenv("UTC_SANDBOX_CANARY", "1")
    seen: dict[str, Any] = {}

    class Spy:
        def __init__(self, args, **kw):
            seen.update(kw, args=args)
            self.stdin = self.stdout = self.stderr = object()

    monkeypatch.setattr(container.subprocess, "Popen", Spy)
    monkeypatch.setattr(container, "_register_atexit_sweep", lambda: None)
    container.DockerBackend(Limits()).start("n")
    env = seen["env"]
    assert set(env) <= {"PATH", "HOME", "DOCKER_CONTEXT", "DOCKER_HOST", "DOCKER_CONFIG"}
    assert not any("canary" in v or v == "1" and k.startswith("UTC") for k, v in env.items())
    assert seen["start_new_session"] is True
    assert seen["args"][seen["args"].index("--label") + 1] == f"utc.sandbox.owner={os.getpid()}"


def test_the_sweep_removes_only_containers_of_dead_owners():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    listing = f"a\t{os.getpid()}\nb\t{os.getppid()}\nc\t{child.pid}\nd\tx\n"
    calls: list[list[str]] = []

    def runner(args):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, listing if args[1] == "ps" else "", "")

    assert container.sweep_orphans(runner=runner) == ["c", "d"]
    assert [a for a in calls if a[1] == "rm"] == [["docker", "rm", "-f", "c", "d"]]
    calls.clear()
    assert container.sweep_orphans(only_owner=os.getpid(), runner=runner) == ["a"]
    assert [a for a in calls if a[1] == "rm"] == [["docker", "rm", "-f", "a"]]

    def missing(args):
        raise FileNotFoundError("docker")

    assert container.sweep_orphans(runner=missing) == []


def test_preflight_names_each_missing_piece():
    def fake(os_name="OrbStack", image_rc=0, image_id=IMAGE_ID, info_rc=0):
        def runner(args):
            if args[1] == "info":
                return subprocess.CompletedProcess(args, info_rc, os_name + "\n", "")
            return subprocess.CompletedProcess(args, image_rc, image_id + "\n" if image_rc == 0 else "", "")
        return runner

    def which(name):
        return "/usr/local/bin/docker"

    assert container.preflight(which=lambda n: None, runner=fake()) == ["docker_missing"]
    assert container.preflight(which=which, runner=fake(info_rc=1)) == ["docker_unreachable"]
    assert container.preflight(which=which, runner=fake(os_name="Docker Desktop")) == ["context_mismatch"]
    assert container.preflight(which=which, runner=fake(image_rc=1)) == ["image_missing"]
    assert container.preflight(which=which, runner=fake(image_id="sha256:other")) == ["image_mismatch"]
    assert container.preflight(which=which, runner=fake(os_name="Docker Desktop", image_rc=1)) == [
        "context_mismatch", "image_missing"]
    assert container.preflight(which=which, runner=fake()) == []


def test_the_docker_gate_skips_or_fails_on_missing_pieces():
    skip = docker_gate(["image_missing"], {})
    assert skip is not None and skip[0] == "skip" and "image_missing" in skip[1]
    fail = docker_gate(["image_missing"], {"UTC_REQUIRE_DOCKER": "1"})
    assert fail is not None and fail[0] == "fail"
    assert docker_gate([], {"UTC_REQUIRE_DOCKER": "1"}) is None


def test_the_sandbox_check_sweeps_only_after_a_clean_preflight_and_counts_each_probe(tmp_path, monkeypatch):
    from tariff_compiler.runs.preflight import RunRefused
    from tariff_compiler.sandbox import probes

    out = tmp_path / "check.json"
    sweeps: list[int] = []
    with pytest.raises(RunRefused) as refused:
        probes.sandbox_check(out, preflight=lambda: ["docker_missing"], sweep=lambda: sweeps.append(1))
    assert (refused.value.reason, refused.value.detail, sweeps, out.exists()) == (
        "sandbox_unavailable", ["docker_missing"], [], False)

    seen_canary: list[str | None] = []

    def canary_check(reports, host):
        seen_canary.append(os.environ.get(probes.CANARY))
        return None

    monkeypatch.delenv(probes.CANARY, raising=False)
    monkeypatch.setattr(probes, "PROBES", (
        probes.Probe("holds", probes._fixed("print(1)", "print(2)"), canary_check),
        probes.Probe("fails", probes._fixed("1/0"), probes._status(("ok", None))),
    ))
    doc = probes.sandbox_check(out, preflight=lambda: [], sweep=lambda: sweeps.append(1),
                               backend=lambda limits: LocalBackend(tmp_path),
                               facts=lambda: probes.HostFacts(frozenset(), ()))
    assert sweeps == [1]
    assert json.loads(out.read_text()) == doc
    assert (doc["passed"], doc["total"], doc["failed"]) == (1, 2, ["fails"])
    assert [(p["name"], p["passed"], p["statuses"], len(p["start_ms"])) for p in doc["probes"]] == [
        ("holds", True, ["ok", "ok"], 1), ("fails", False, ["error"], 1)]
    assert seen_canary == ["1"] and probes.CANARY not in os.environ  # set while probes run, then restored
