"""The host side of one instance's sandbox container: ``Sandbox.run`` sends one program and serves its API calls.

The host decides every status from its own facts (the frames it accepted, its counters, its deadline, the
process's exit and the container's own record), never from the guest's word. Guest data is only ``json.loads``-ed
and type-checked; any fault in it ends that program with ``protocol_error`` and never escapes ``run``.

Status order (first match wins): an accepted submit is ``submitted``; a program the host ended after ``ready`` is
``timeout`` (its deadline), ``protocol_error`` (a bad frame) or ``limit_steps`` (a call over the limit); a valid
``done`` gives its ``ok`` or ``error``; an end before ``ready`` is ``start_failed``; any other exit reads the
container's exit code and OOM flag once: unknown, or not the client's code, is ``host_failed``; 152 is
``cpu_limit`` (the guest's SIGXCPU handler); 137 with OOM is ``memory_limit``; 137 without it is ``cpu_limit`` (the
hard CPU rlimit's SIGKILL, since the host did not end it and an OOM kill sets the flag); anything else is
``exited``. ``ok`` and ``error`` leave the container running for the next program; every other status removes it.
"""

from __future__ import annotations

import contextlib
import json
import queue
import re
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import IO, Any

from tariff_compiler.sandbox.container import Backend, Limits, Process

OUTPUT_CHARS_MAX = 10**12  # ceiling on a done frame's output_chars, so a forged count cannot carry text
ARGS_DEPTH = 64
OUTPUT_HEAD = 6000
STDERR_KEEP = 2000
ERROR_TYPE_CHARS = 100
QUEUE_LINES = 4
IDLE_WAIT_S = 10
READER_JOIN_S = 2
KEEPS_CONTAINER = ("ok", "error")
EOF = object()  # the reader's end-of-stdout sentinel: never a line or an exception

_SURROGATE = re.compile("[\ud800-\udfff]")
_NOT_NAME = re.compile(r"[^A-Za-z0-9_.]")


@dataclass(frozen=True)
class Reply:
    """``on_call``'s answer to one valid call."""

    ok: bool
    value: object = None
    error: str = ""
    detail: str = ""
    accepted: bool = False  # an accepted submit: the program ends at once and gets no reply
    codes: Mapping[str, object] = field(default_factory=dict)  # one entry of RunReport.inner


OnCall = Callable[[str, dict[str, object]], Reply]
Span = Callable[..., None]  # (kind, **fields), as ``obs.SpanWriter.write``


@dataclass(frozen=True)
class RunReport:
    status: str
    exit: int | None  # the process's own exit code; None when the host ended it or it never exited
    error_type: str | None
    output: str  # with the cut note inserted and lone surrogates replaced
    output_chars: int
    cut: bool
    accepted: bool
    calls: int
    inner: tuple[Mapping[str, object], ...]
    refusals: Mapping[str, int]
    started: bool  # this frame called backend.start
    reset: bool  # the container ended in this frame
    start_ms: int
    wall_ms: int


def _no_span(kind: str, **fields: object) -> None:
    pass


def _new_name() -> str:
    return f"utc-sbx-{uuid.uuid4().hex[:12]}"


def clean_text(s: str) -> str:
    """Every lone surrogate becomes U+FFFD, so the text can be UTF-8 encoded wherever it goes next."""
    return _SURROGATE.sub("\ufffd", s)


def args_refusal(args: dict[str, object]) -> str | None:
    """``malformed_tool_call`` when ``args`` nests deeper than ARGS_DEPTH or holds a lone surrogate in a key or a
    string; one iterative walk, so no guest value can exhaust the host's recursion."""
    stack: list[tuple[object, int]] = [(args, 0)]
    while stack:
        v, depth = stack.pop()
        if depth > ARGS_DEPTH:
            return "malformed_tool_call"
        if isinstance(v, str):
            if _SURROGATE.search(v):
                return "malformed_tool_call"
        elif isinstance(v, dict):
            for k, x in v.items():
                if isinstance(k, str) and _SURROGATE.search(k):
                    return "malformed_tool_call"
                stack.append((x, depth + 1))
        elif isinstance(v, list):
            stack.extend((x, depth + 1) for x in v)
    return None


@dataclass
class _Frame:
    """One ``run`` frame's state, as the host sees it."""

    calls_left: int
    on_call: OnCall
    t0: float = field(default_factory=time.monotonic)
    deadline: float = 0.0
    timer: threading.Timer | None = None
    next_id: int = 1
    status: str | None = None
    exit: int | None = None
    error_type: str | None = None
    output: str = ""
    output_chars: int = 0
    accepted: bool = False
    calls: int = 0
    started: bool = False
    start_ms: int = 0
    inner: list[Mapping[str, object]] = field(default_factory=list)


class _Bad(Exception):
    """A frame the host refuses: the program ends ``protocol_error``."""


class _Container:
    """One started container: its process, reader threads, and the once-only end."""

    def __init__(self, name: str, process: Process, frame_bytes: int) -> None:
        self.name = name
        self.process = process
        self.queue: queue.Queue[object] = queue.Queue(maxsize=QUEUE_LINES)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.ended = False
        self.end_done = threading.Event()
        self.exited_self = False
        self.timed_out = False
        self.frames = 0
        self.start_ms = 0
        self.born = time.monotonic()
        self.stderr = ""
        self.reader = threading.Thread(target=self._read, args=(frame_bytes,), daemon=True)
        self.drain = threading.Thread(target=self._drain, daemon=True)
        self.reader.start()
        self.drain.start()

    def _put(self, item: object) -> bool:
        while not self.stop.is_set():
            try:
                self.queue.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    def _read(self, frame_bytes: int) -> None:
        try:
            while True:
                line = self.process.stdout.readline(frame_bytes + 1)
                if not line:
                    self._put(EOF)
                    return
                if not self._put(line):
                    return
        except Exception as e:
            self._put(e)

    def _drain(self) -> None:
        try:
            while True:
                chunk = self.process.stderr.read(4096)
                if not chunk:
                    return
                if len(self.stderr) < STDERR_KEEP:
                    self.stderr = (self.stderr + chunk.decode(errors="replace"))[:STDERR_KEEP]
        except Exception:
            return


def _frame(item: object, frame_bytes: int) -> dict[str, Any]:
    """One queue item as a frame object, or ``_Bad``."""
    if isinstance(item, BaseException):
        raise _Bad("reader")
    if not isinstance(item, bytes):
        raise _Bad("item")
    try:
        if len(item.rstrip(b"\n")) > frame_bytes:
            raise _Bad("size")
        obj = json.loads(item)
    except _Bad:
        raise
    except Exception as e:  # a deep line raises RecursionError, not ValueError
        raise _Bad("decode") from e
    if not isinstance(obj, dict):
        raise _Bad("not an object")
    return obj


class Sandbox:
    """One instance's container: started on the first ``run``, kept across ``ok`` and ``error`` programs, replaced
    after any other status, removed by ``close``."""

    def __init__(self, backend: Backend, limits: Limits, names: frozenset[str], *, span: Span = _no_span,
                 new_name: Callable[[], str] = _new_name) -> None:
        self.backend = backend
        self.limits = limits
        self.names = names
        self.span = span
        self.new_name = new_name
        self._c: _Container | None = None

    @property
    def live(self) -> bool:
        return self._c is not None

    def close(self) -> None:
        c, self._c = self._c, None
        if c is not None:
            self._end(c)

    def _end(self, c: _Container) -> None:
        """Remove the container and kill the client, exactly once whoever calls; never raises."""
        with c.lock:
            first = not c.ended
            c.ended = True
        if not first:
            c.end_done.wait()
            return
        remove_error: str | None = None
        try:
            remove_error = self.backend.remove(c.name)
        except Exception as e:
            remove_error = f"raised:{type(e).__name__}"
        finally:
            c.stop.set()
            with contextlib.suppress(Exception):
                c.process.kill()
            c.reader.join(READER_JOIN_S)
            with contextlib.suppress(Exception):
                self.span("sandbox_container", frames=c.frames, start_ms=c.start_ms,
                          alive_ms=int((time.monotonic() - c.born) * 1000), remove_error=remove_error,
                          stderr=c.stderr)
            c.end_done.set()

    def _fire(self, c: _Container) -> None:
        with c.lock:
            if not c.exited_self:
                c.timed_out = True
        self._end(c)

    def _exit_status(self, c: _Container, rc: int) -> str:
        """Rule 5 onward: an exit after ``ready`` that the host did not cause."""
        try:
            facts = self.backend.exit_facts(c.name)
        except Exception:
            facts = None
        if facts is None or facts[0] != rc:
            return "host_failed"
        code, oom = facts
        if code == 152:
            return "cpu_limit"
        if code == 137:
            return "memory_limit" if oom else "cpu_limit"
        return "exited"

    def run(self, code: str, calls_left: int, on_call: OnCall) -> RunReport:
        f = _Frame(calls_left=calls_left, on_call=on_call)
        if len(code) > self.limits.code_chars:
            f.status = "code_too_long"
            return self._report(f, reset=False)
        leaving_cleanly = False
        try:
            if self._c is None:
                f.started = True
                self._c = self._start(f)
            else:
                self._between_frames(self._c, f)
            if self._c is not None and f.status is None:
                self._serve(self._c, f, code)
            leaving_cleanly = True
            return self._finish(f)
        finally:
            if f.timer is not None:
                f.timer.cancel()
            if not leaving_cleanly and self._c is not None:
                # an exception (a KeyboardInterrupt, a host bug) leaves the namespace's state unknown
                gone, self._c = self._c, None
                self._end(gone)

    def _start(self, f: _Frame) -> _Container | None:
        name = self.new_name()
        try:
            process = self.backend.start(name)
        except Exception:
            f.status = "start_failed"
            with contextlib.suppress(Exception):
                self.backend.remove(name)
            return None
        c = _Container(name, process, self.limits.frame_bytes)
        try:
            item: object = c.queue.get(timeout=max(0.0, f.t0 + self.limits.wall_s - time.monotonic()))
        except queue.Empty:
            item = None
        ok = False
        if item is not None and item is not EOF:
            with contextlib.suppress(_Bad):
                ok = _frame(item, self.limits.frame_bytes).get("op") == "ready"
        c.start_ms = f.start_ms = int((time.monotonic() - f.t0) * 1000)
        if not ok:
            f.status = "start_failed"
            if item is EOF:
                with contextlib.suppress(Exception):
                    f.exit = process.wait(1)
        return c

    def _between_frames(self, c: _Container, f: _Frame) -> None:
        """Before ``run`` goes to a live container: a waiting line is a forgery, and an exit is a death while idle."""
        try:
            item: object = c.queue.get_nowait()
        except queue.Empty:
            item = None
            if c.process.poll() is None:
                return
        if item is not None and item is not EOF:
            f.status = "protocol_error"
            return
        try:
            rc = c.process.wait(IDLE_WAIT_S)
        except Exception:
            f.status = "host_failed"
            return
        with c.lock:
            c.exited_self = True
        f.exit, f.status = rc, self._exit_status(c, rc)

    def _write(self, c: _Container, frame: dict[str, object]) -> bool:
        try:
            stdin: IO[bytes] = c.process.stdin
            stdin.write(json.dumps(frame).encode() + b"\n")
            stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    def _process_ended(self, c: _Container, f: _Frame) -> None:
        """The process ended by itself, unless the watchdog got there first (then it is a timeout)."""
        try:
            rc: int | None = c.process.wait(max(0.0, f.deadline - time.monotonic()))
        except Exception:
            rc = None
        with c.lock:
            host_ended = c.ended or rc is None
            if not host_ended:
                c.exited_self = True
                if f.timer is not None:
                    f.timer.cancel()
        if host_ended or rc is None:
            f.status = "timeout"
            return
        f.exit, f.status = rc, self._exit_status(c, rc)

    def _serve(self, c: _Container, f: _Frame, code: str) -> None:
        f.deadline = (f.t0 if f.started else time.monotonic()) + self.limits.wall_s
        c.frames += 1
        f.timer = threading.Timer(max(0.0, f.deadline - time.monotonic()), self._fire, args=(c,))
        f.timer.daemon = True
        f.timer.start()
        if not self._write(c, {"op": "run", "code": code, "calls_left": f.calls_left}):
            self._process_ended(c, f)
            return
        while f.status is None:
            try:
                item = c.queue.get(timeout=max(0.0, f.deadline - time.monotonic()))
            except queue.Empty:
                f.status = "timeout"
                return
            if item is EOF:
                self._process_ended(c, f)
            elif c.timed_out:
                f.status = "timeout"
            else:
                try:
                    reply = self._answer(f, _frame(item, self.limits.frame_bytes))
                except _Bad:
                    f.status = "protocol_error"
                    return
                if reply is not None and not self._write(c, reply):
                    self._process_ended(c, f)

    def _answer(self, f: _Frame, frame: dict[str, Any]) -> dict[str, object] | None:
        """One frame inside a program: a ``done`` ends it; a ``call`` is limited, refused or passed to ``on_call``.
        Returns the reply to send, or None when the frame ended the program."""
        op = frame.get("op")
        if op == "done":
            self._take_done(frame, f)
            return None
        k, tool, args = frame.get("id"), frame.get("tool"), frame.get("args")
        if op != "call" or type(k) is not int or k != f.next_id or not isinstance(tool, str) \
                or not isinstance(args, dict):
            raise _Bad("call")
        f.next_id += 1
        if f.calls >= f.calls_left:
            f.status = "limit_steps"
            return {"op": "reply", "id": k, "ok": False, "error": "limit:steps", "detail": ""}
        f.calls += 1
        refused = "unknown_tool" if tool not in self.names else args_refusal(args)
        if refused is not None:
            f.inner.append({"tool": tool if tool in self.names else "other", "refused": refused})
            return {"op": "reply", "id": k, "ok": False, "error": refused, "detail": ""}
        answer = f.on_call(tool, args)
        f.inner.append(dict(answer.codes))
        if answer.accepted:
            f.accepted, f.status = True, "submitted"
            return None
        if answer.ok:
            return {"op": "reply", "id": k, "ok": True, "value": answer.value}
        return {"op": "reply", "id": k, "ok": False, "error": answer.error, "detail": answer.detail}

    def _take_done(self, frame: dict[str, Any], f: _Frame) -> None:
        status, et = frame.get("status"), frame.get("error_type")
        output, t = frame.get("output"), frame.get("output_chars")
        cap = self.limits.output_chars
        if status not in KEEPS_CONTAINER or not (et is None or isinstance(et, str)) or not isinstance(output, str) \
                or type(t) is not int or not len(output) <= min(t, cap) or t > OUTPUT_CHARS_MAX:
            raise _Bad("done")
        text = clean_text(output)
        if t > cap:
            text = text[:OUTPUT_HEAD] + f"\n[{t - cap} characters cut]\n" + text[OUTPUT_HEAD:]
        f.status, f.output, f.output_chars = status, text, t
        f.error_type = None if et is None else _NOT_NAME.sub("?", et[:ERROR_TYPE_CHARS])

    def _finish(self, f: _Frame) -> RunReport:
        reset = f.status not in KEEPS_CONTAINER
        if reset and self._c is not None:
            gone, self._c = self._c, None
            self._end(gone)
        return self._report(f, reset=reset)

    def _report(self, f: _Frame, *, reset: bool) -> RunReport:
        refusals: dict[str, int] = {}
        for entry in f.inner:
            r = entry.get("refused")
            if isinstance(r, str):
                refusals[r] = refusals.get(r, 0) + 1
        assert f.status is not None
        report = RunReport(
            status=f.status, exit=f.exit, error_type=f.error_type, output=f.output, output_chars=f.output_chars,
            cut=f.output_chars > self.limits.output_chars, accepted=f.accepted, calls=f.calls,
            inner=tuple(f.inner), refusals=refusals, started=f.started, reset=reset, start_ms=f.start_ms,
            wall_ms=int((time.monotonic() - f.t0) * 1000))
        with contextlib.suppress(Exception):
            self.span("sandbox_run", status=report.status, started=report.started, reset=report.reset,
                      calls=report.calls, start_ms=report.start_ms, wall_ms=report.wall_ms)
        return report
