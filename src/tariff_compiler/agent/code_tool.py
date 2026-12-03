"""``run_python``: the agent's five tools as a Python API inside a sandbox, offered to the model as one tool.

The model's program runs in the instance's container (``sandbox.session.Sandbox``) where ``search``, ``read_page``,
``check``, ``bill`` and ``submit`` are defined; each call reaches ``CodeSession.on_call``, which runs it with
``tools.call``, so the caps, codes and instruction-hit scan are the tool-calling agent's. Only what the program
prints comes back, followed by one status line built from the host's counters.

A ``CodeSession`` is one job's state. Its cache is read-through, in runs as in replays: a program's key chains the
key of the program before it, so a row is served only to a program run after the same history. A miss after hits (a
resumed job) first re-runs the cached programs since the last container end in a fresh container and checks each
value against its row; a difference ends the job ``sandbox:state_mismatch``. With no sandbox (a replay) a miss ends
the job ``sandbox:cache_miss`` and nothing runs.

``HOST_V`` names the host code a ``run_python`` result depends on beyond the plan's versions. Any change to
``agent/code_tool.py``, ``agent/tools.py``, ``sandbox/session.py``, ``verify/``, ``compiler/parse.py``,
``llm/reply.py``, ``ir/`` or ``data/extract.py`` that can change what a ``run_python`` call returns bumps it in the
same commit, so stale rows miss instead of replaying.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Mapping
from typing import Any

from tariff_compiler.agent import plans, tools
from tariff_compiler.agent.loop import SUBMITTED, Toolset
from tariff_compiler.agent.tools import ToolError, ToolResult, Workspace
from tariff_compiler.data.extract import instruction_hits
from tariff_compiler.retrieval import index
from tariff_compiler.sandbox import container
from tariff_compiler.sandbox.cache import SandboxCache
from tariff_compiler.sandbox.container import Backend, Limits
from tariff_compiler.sandbox.session import KEEPS_CONTAINER, Reply, RunReport, Sandbox, Span

HOST_V = 1
NAME = "run_python"
MAX_STEPS = 20  # API calls per instance across its programs, as the tool-calling agent's tool calls
DEFAULT_LIMITS = Limits()

RUN_PYTHON: dict[str, Any] = {"type": "function", "function": {
    "name": NAME,
    "description": "Run a Python 3.13 program in a sandbox where search, read_page, check, bill and submit are already "
                   "defined. Only what the program prints (and an uncaught error's traceback) comes back, at most 8000 "
                   "characters. Standard library only; no network, no files. Variables persist between runs in this "
                   "task unless a run is stopped.",
    "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}}

RESETS = ("timeout", "cpu_limit", "memory_limit", "exited", "protocol_error")  # the job goes on in a fresh container
UNCACHED = ("start_failed", "host_failed")  # host faults: a resume runs them again
ENDINGS = {"submitted": SUBMITTED, "limit_steps": "limit:steps", "start_failed": "sandbox:start_failed",
           "host_failed": "sandbox:host_failed", "cache_miss": "sandbox:cache_miss",
           "state_mismatch": "sandbox:state_mismatch"}


def _no_span(kind: str, **fields: object) -> None:
    pass


def material(*, versions: Mapping[str, Any], v5_source: Mapping[str, Any], label: str, doc_sha256: str,
             limits: Limits = DEFAULT_LIMITS) -> dict[str, Any]:
    """What a program's result depends on besides its history: the image, guest, command, limits, tool caps, index,
    host code, the plan's versions and panel source, and the instance."""
    return {"v": 1, "image_id": container.IMAGE_ID, "guest_sha256": container.GUEST_SHA256,
            "args_sha256": container.ARGS_SHA256, "limits": limits.as_json(), "caps": plans.caps(),
            "index": index.VERSION, "host_v": HOST_V, "versions": dict(versions), "v5_source": dict(v5_source),
            "label": label, "doc_sha256": doc_sha256}


def _empty(status: str) -> dict[str, Any]:
    return {"status": status, "exit": None, "error_type": None, "output": "", "output_chars": 0, "inner": [],
            "calls": 0, "submitted_program": None, "valid": False, "page_hits": 0}


def _status_note(value: Mapping[str, Any], limits: Limits) -> str:
    s = value["status"]
    note = {"ok": "", "error": f"; error: {value['error_type']}", "submitted": "; submitted",
            "timeout": f"; stopped: wall clock {limits.wall_s:g} s", "cpu_limit": "; stopped: CPU limit",
            "memory_limit": "; stopped: memory limit", "exited": f"; stopped: process exited {value['exit']}",
            "protocol_error": "; stopped: sandbox protocol error",
            "code_too_long": f"; refused: code over {limits.code_chars} characters",
            "limit_steps": "; stopped: API call limit"}.get(s, f"; stopped: sandbox {s.replace('_', ' ')}")
    return note + ("; sandbox reset" if s in RESETS else "")


class CodeSession:
    """One job's ``run_python`` state: its workspace, its sandbox (None for a cache-only replay, when ``backend`` is
    None), the cache, the chain head, the programs since the last container end, and the host's counters. The
    sandbox's limits are the ones in ``material``, so a result is always keyed by the limits it ran under."""

    def __init__(self, ws: Workspace, backend: Backend | None, cache: SandboxCache, material: Mapping[str, Any], *,
                 span: Span = _no_span) -> None:
        self.ws, self.cache, self.span, self.max_steps = ws, cache, span, MAX_STEPS
        self.material = dict(material)
        limits = self.limits = Limits(**material["limits"])
        self.sandbox = None if backend is None else \
            Sandbox(backend, limits, frozenset(tools.TOOL_NAMES), span=span)
        self.prev: str | None = None
        self.segment: list[tuple[str, int, dict[str, Any]]] = []
        self.runs = self.api_calls = self.containers = self.rebuilds = 0
        self.accepted = False
        self.submitted_program: str | None = None
        self.valid = False
        self._pending: tuple[str | None, bool] = (None, False)

    def close(self) -> None:
        if self.sandbox is not None:
            self.sandbox.close()

    # --- one API call from inside a program ------------------------------------------------------------------------

    def on_call(self, tool: str, args: dict[str, Any]) -> Reply:
        """Run one valid API call with the agent's tools and answer it."""
        try:
            result = tools.call(self.ws, tool, args)
        except ToolError as e:
            return Reply(ok=False, error=e.code, codes={"tool": tool, "refused": e.code})
        except RecursionError:  # a program string nested deep enough to exhaust json.loads
            return Reply(ok=False, error="malformed_tool_call", codes={"tool": tool, "refused": "malformed_tool_call"})
        codes: dict[str, Any] = {"tool": tool, **result.codes}
        # tools.py copies these from the arguments as given; a program could fill them with text it holds
        if "load_id" in codes and not (isinstance(codes["load_id"], str) and codes["load_id"] in self.ws.load_ids):
            codes["load_id"] = "other"
        if "page" in codes:
            n = codes["page"]
            if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= len(self.ws.pages):
                codes["page"] = "other"
        if "error" in result.codes:
            return Reply(ok=False, error=str(result.codes["error"]), detail=result.text, codes=codes)
        if result.text.endswith(tools.CUT_NOTE.format(n=tools.RESULT_CHARS)):
            return Reply(ok=False, error="result_cut", codes={**codes, "refused": "result_cut"})
        if tool == "submit":
            self._pending = (result.program, bool(result.codes.get("valid")))
            return Reply(ok=True, accepted=True, codes=codes)
        value: object = result.text if tool == "read_page" else json.loads(result.text)
        if tool == "search":
            assert isinstance(value, dict)
            value = value["pages"]
        return Reply(ok=True, value=value, codes=codes)

    # --- one run_python call ---------------------------------------------------------------------------------------

    def _run(self, code: str, calls_left: int) -> RunReport:
        assert self.sandbox is not None
        self._pending = (None, False)
        return self.sandbox.run(code, calls_left, self.on_call)

    def _value(self, r: RunReport) -> dict[str, Any]:
        program, valid = self._pending if r.accepted else (None, False)
        v = {"status": r.status, "exit": r.exit, "error_type": r.error_type, "output": r.output,
             "output_chars": r.output_chars, "inner": [dict(e) for e in r.inner], "calls": r.calls,
             "submitted_program": program, "valid": valid,
             "page_hits": sum(n for e in r.inner
                              if e.get("tool") == "read_page" and isinstance(n := e.get("instruction_hits"), int))}
        out: dict[str, Any] = json.loads(json.dumps(v))  # the form a cached row reads back as
        return out

    def _rebuild(self) -> str | None:
        """Re-run the programs since the last container end in a fresh container; None when every value matches
        its row, else the status that ends this call."""
        t0, n = time.monotonic(), len(self.segment)
        why: str | None = None
        for code, c, want in self.segment:
            report = self._run(code, c)
            if report.status in UNCACHED:
                why = report.status
                break
            if self._value(report) != want:
                why = "state_mismatch"
                assert self.sandbox is not None
                self.sandbox.close()
                break
        self.span("sandbox_rebuild", n=n, matched=why is None, wall_ms=int((time.monotonic() - t0) * 1000))
        return why

    def call(self, arguments: Any) -> ToolResult:
        args = tools.parse_arguments(arguments)
        code = args.get("code")
        if not isinstance(code, str):
            raise ToolError("malformed_tool_call")
        self.runs += 1
        c = self.max_steps - self.api_calls
        key: str | None = None
        cache_state, started, rebuilt = "none", False, 0
        if len(code) > self.limits.code_chars:
            value = _empty("code_too_long")
        else:
            key = SandboxCache.key(self.material | {"prev": self.prev, "calls_left": c, "code": code})
            row = self.cache.get(key)
            if row is not None:
                value, cache_state = row, "hit"
                if self.sandbox is not None and self.sandbox.live:
                    self.sandbox.close()  # its namespace no longer matches the history
            elif self.sandbox is None:
                value = _empty("cache_miss")
            else:
                why = None
                if not self.sandbox.live and self.segment:
                    rebuilt = len(self.segment)
                    self.rebuilds += 1
                    self.containers += 1
                    why = self._rebuild()
                if why is not None:
                    value = _empty(why)
                else:
                    report = self._run(code, c)
                    started = report.started
                    self.containers += int(started)
                    value = self._value(report)
                    if value["status"] not in UNCACHED:
                        self.cache.put(key, value)
                        cache_state = "new"
            self.prev = key
        return self._apply(code, c, value,
                           {"sandbox_key": key, "cache": cache_state, "started": started, "rebuilt": rebuilt})

    def _apply(self, code: str, c: int, value: dict[str, Any], run: dict[str, Any]) -> ToolResult:
        """Apply one call's value to the host counters and build what the model sees and what the trace keeps."""
        status = value["status"]
        self.api_calls += int(value["calls"])
        if status == "submitted":
            self.accepted, self.submitted_program, self.valid = True, value["submitted_program"], bool(value["valid"])
        if run["sandbox_key"] is not None:
            if status in KEEPS_CONTAINER:
                self.segment.append((code, c, value))
            else:
                self.segment.clear()
        output = value["output"] or "[no output]"
        text = (output if output.endswith("\n") else output + "\n") + \
            f"[{NAME} {self.runs} of {self.max_steps}; API calls used {self.api_calls} of {self.max_steps}" \
            f"{_status_note(value, self.limits)}]"
        hits = tuple((0, name) for _, name in instruction_hits([text]))
        inner = value["inner"]
        program = value["submitted_program"] if status == "submitted" else None
        codes = {"code": tools.program_id(code), "code_chars": len(code), "status": status, "exit": value["exit"],
                 "calls": value["calls"], "by_tool": dict(Counter(e.get("tool") for e in inner)),
                 "refusals": dict(Counter(e["refused"] for e in inner if "refused" in e)),
                 "tool_errors": dict(Counter(e["error"] for e in inner if "error" in e)),
                 "output_chars": value["output_chars"], "cut": value["output_chars"] > self.limits.output_chars,
                 "submitted": status == "submitted", "valid": bool(value["valid"]) if program is not None else False,
                 "program": None if program is None else tools.program_id(program),
                 "instruction_hits": len(hits), "page_instruction_hits": value["page_hits"],
                 "inner": inner, **run}
        return ToolResult(text, codes, program=program, hits=hits)


def call(session: CodeSession, name: str, arguments: Any) -> ToolResult:
    """The loop's tool function: ``run_python`` only; any other name is ``unknown_tool``, as in the agent."""
    if name != NAME:
        raise ToolError("unknown_tool")
    return session.call(arguments)


def ending(name: str, result: ToolResult) -> str:
    """How a ``run_python`` result ends the run: '' when it goes on."""
    return ENDINGS.get(str(result.codes.get("status")), "")


TOOLSET = Toolset([RUN_PYTHON], call, NAME, ending)
