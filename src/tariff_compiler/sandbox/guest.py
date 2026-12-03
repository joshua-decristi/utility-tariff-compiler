"""The program that runs inside the sandbox container, as PID 1. Standard library only.

The host never imports this module. It reads the text, strips docstrings, and passes the result as ``python -c``
(``container.GUEST_SOURCE``), so editing a comment or docstring here changes nothing the host pins.

Protocol (one JSON object per line on the saved stdin/stdout): the guest sends ``ready`` once, then for each ``run``
frame executes the code in one namespace kept for the container's life, sends one ``call`` frame per API function
call and blocks for its ``reply``, and ends the frame with ``done``. What the program prints is captured, never
written to the channel.
"""

from __future__ import annotations

import builtins
import contextlib
import io
import json
import math
import os
import random
import resource
import signal
import sys
import threading
import traceback
from typing import IO, Any, NoReturn

HEAD_CHARS = 6000
TAIL_CHARS = 2000
TRACEBACK_FRAMES = 10
PROGRAM_FILE = "<program>"


class ToolError(Exception):
    """An API function could not do what was asked. ``str(e)`` is ``"<code>: <detail>"``."""


class _Channel:
    """The protocol streams and the frame state, shared by the main thread and any thread a program starts."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.inp: IO[bytes] | None = None
        self.out: IO[bytes] | None = None
        self.in_run = False
        self.last_id = 0

    def write(self, frame: dict[str, Any]) -> None:
        assert self.out is not None
        self.out.write(json.dumps(frame).encode() + b"\n")
        self.out.flush()

    def read(self) -> bytes:
        assert self.inp is not None
        return self.inp.readline()


_CH = _Channel()


def _call(tool: str, args: dict[str, Any]) -> Any:
    with _CH.lock:
        if not _CH.in_run:
            raise ToolError("outside_run: no program is running")
        k = _CH.last_id + 1
        # Encode before taking the id: an argument JSON cannot hold raises here, writes nothing and uses no id.
        line = json.dumps({"op": "call", "id": k, "tool": tool, "args": args}).encode() + b"\n"
        _CH.last_id = k
        assert _CH.out is not None
        _CH.out.write(line)
        _CH.out.flush()
        raw = _CH.read()
        if not raw:
            os._exit(0)  # the host closed the channel: nothing more can be said
        reply = json.loads(raw)
    if reply.get("id") != k:
        raise RuntimeError("reply id mismatch")
    if reply.get("ok") is True:
        return reply.get("value")
    raise ToolError(f"{reply.get('error')}: {reply.get('detail', '')}")


def search(query: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = _call("search", {"query": query})
    return result


def read_page(page: int) -> str:
    result: str = _call("read_page", {"page": page})
    return result


def check(program: dict[str, Any] | str) -> dict[str, Any]:
    result: dict[str, Any] = _call("check", {"program": program})
    return result


def bill(program: dict[str, Any] | str, load_id: str) -> dict[str, Any]:
    result: dict[str, Any] = _call("bill", {"program": program, "load_id": load_id})
    return result


def submit(program: dict[str, Any] | str) -> NoReturn:
    _call("submit", {"program": program})
    # An accepted submit gets no reply (the host ends the container), so a return here means the host broke its side.
    raise RuntimeError("submit returned")


class Capture(io.TextIOBase):
    """What a program prints: the first HEAD_CHARS and a rolling last TAIL_CHARS, and the total count."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self.head = ""
        self.tail = ""
        self.total = 0

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        s = str(s)
        with self._lock:
            self.total += len(s)
            take = s[: max(0, HEAD_CHARS - len(self.head))]
            self.head += take
            rest = s[len(take):]
            if rest:
                self.tail = (self.tail + rest[-TAIL_CHARS:])[-TAIL_CHARS:]
        return len(s)

    def text(self) -> str:
        with self._lock:
            return self.head + self.tail


def _program_frames_only(te: traceback.TracebackException, seen: set[int]) -> None:
    if id(te) in seen:
        return
    seen.add(id(te))
    kept = [f for f in te.stack if f.filename == PROGRAM_FILE][-TRACEBACK_FRAMES:]
    te.stack = traceback.StackSummary.from_list(kept)
    for nxt in (te.__cause__, te.__context__, *(te.exceptions or [])):
        if nxt is not None:
            _program_frames_only(nxt, seen)


def _rearm_cpu(soft0: int, hard: int) -> None:
    """Give this program ``soft0`` seconds of CPU of its own: soft limit = time used so far + soft0, never above hard.

    ``RLIM_INFINITY`` is -1 on Linux and a large positive number on macOS; comparing with the constant covers both."""
    if soft0 == resource.RLIM_INFINITY:
        return
    ru = resource.getrusage(resource.RUSAGE_SELF)
    soft = math.ceil(ru.ru_utime + ru.ru_stime) + soft0
    if hard != resource.RLIM_INFINITY:
        soft = min(soft, hard)
    with contextlib.suppress(ValueError, OSError):  # the limit already in force still applies
        resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))


def _run(ns: dict[str, Any], code: str, soft0: int, hard: int) -> None:
    cap = Capture()
    sys.stdout = sys.stderr = cap
    random.seed(0)
    _rearm_cpu(soft0, hard)
    with _CH.lock:
        _CH.last_id = 0
        _CH.in_run = True
    status: str = "ok"
    error_type: str | None = None
    try:
        exec(compile(code, PROGRAM_FILE, "exec"), ns)
    except SystemExit:
        pass
    except BaseException as e:
        status, error_type = "error", type(e).__name__
        te = traceback.TracebackException.from_exception(e)
        _program_frames_only(te, set())
        cap.write("".join(te.format()))
    with _CH.lock:
        _CH.in_run = False
        _CH.write({"op": "done", "status": status, "error_type": error_type, "output": cap.text(),
                   "output_chars": cap.total})


def main() -> None:
    _CH.inp = os.fdopen(os.dup(0), "rb")
    _CH.out = os.fdopen(os.dup(1), "wb")
    devnull = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(devnull, fd)  # C-level writes cannot reach the channel
    # PID 1 ignores a signal left at its default action, so the CPU soft limit needs a handler to end anything.
    signal.signal(signal.SIGXCPU, lambda *_: os._exit(152))
    soft0, hard = resource.getrlimit(resource.RLIMIT_CPU)
    sys.stdin = io.StringIO("")
    ns: dict[str, Any] = {
        "__name__": "__main__", "__builtins__": builtins,
        "search": search, "read_page": read_page, "check": check, "bill": bill, "submit": submit,
        "ToolError": ToolError, "null": None, "true": True, "false": False,
    }
    with _CH.lock:
        _CH.write({"op": "ready"})
    while True:
        raw = _CH.read()
        if not raw:
            return
        frame = json.loads(raw)
        _run(ns, frame["code"], soft0, hard)


if __name__ == "__main__":
    main()
