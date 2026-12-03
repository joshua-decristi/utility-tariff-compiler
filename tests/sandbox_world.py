"""Support for the sandbox tests: a local backend that runs the real guest as a plain subprocess (tests only, not a
sandbox), a fake backend whose process plays canned guest lines, and the docker gate the ``docker`` marker applies.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tariff_compiler.sandbox.container import GUEST_SOURCE


def docker_gate(reasons: list[str], env: Mapping[str, str]) -> tuple[str, str] | None:
    """What a ``docker``-marked test does when the preflight gives ``reasons``: run (None), skip, or fail when
    ``UTC_REQUIRE_DOCKER=1`` says Docker must be there."""
    if not reasons:
        return None
    message = "sandbox unavailable: " + ", ".join(reasons)
    return ("fail", message) if env.get("UTC_REQUIRE_DOCKER") == "1" else ("skip", message)


class LocalBackend:
    """The guest as a host subprocess with the container's Python flags and hash seed. No isolation at all."""

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd
        self.starts = 0
        self.removes = 0
        self._procs: dict[str, subprocess.Popen[bytes]] = {}

    def start(self, name: str) -> subprocess.Popen[bytes]:
        self.starts += 1
        p = subprocess.Popen([sys.executable, "-s", "-P", "-u", "-B", "-c", GUEST_SOURCE], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={"PYTHONHASHSEED": "0"},
                             cwd=self.cwd)
        self._procs[name] = p
        return p

    def exit_facts(self, name: str) -> tuple[int, bool] | None:
        p = self._procs.get(name)
        rc = None if p is None else p.poll()
        return None if rc is None else (rc, False)

    def remove(self, name: str) -> str | None:
        p = self._procs.pop(name, None)
        if p is not None:
            self.removes += 1
            p.kill()
            p.wait()
        return None


def line(obj: Any) -> bytes:
    return (obj if isinstance(obj, str) else json.dumps(obj)).encode() + b"\n"


READY = line({"op": "ready"})


def done(output: str = "", status: str = "ok", **extra: Any) -> bytes:
    return line({"op": "done", "status": status, "error_type": None, "output": output, "output_chars": len(output),
                 **extra})


class _Out:
    """stdout of a fake process: the canned lines, then EOF (``then_exit``) or a block until ``kill``."""

    def __init__(self, proc: FakeProcess, lines: list[bytes]) -> None:
        self.proc, self.lines = proc, list(lines)
        self.drained = threading.Event()  # the reader asked for a line after the last one, so it queued them all

    def readline(self, limit: int = -1) -> bytes:
        if self.lines:
            item = self.lines.pop(0)
            self.proc.all_read = not self.lines
            return item
        self.drained.set()
        if self.proc.then_exit and self.proc.eof:
            return b""
        self.proc.killed.wait()
        return b""


class _In:
    def __init__(self, proc: FakeProcess) -> None:
        self.proc = proc
        self.writes: list[bytes] = []

    def write(self, b: bytes) -> int:
        n = len(self.writes)
        self.writes.append(b)
        fault = self.proc.write_faults.get(n)
        if fault == "block":
            self.proc.killed.wait()
        if fault is not None:
            raise BrokenPipeError
        return len(b)

    def flush(self) -> None:
        pass


class FakeProcess:
    """Plays ``lines`` as the guest. ``then_exit``: stdout ends after them and the process has exited with ``code``
    as soon as its last line has been read (so an exit check after the host took that line is deterministic);
    ``eof=False`` keeps its stdout open after that exit, as a client whose pipe has not closed yet. Otherwise it
    runs until killed. ``write_faults`` maps a host write (0 = the first ``run``)
    to ``"block"`` (block until kill, then break) or ``"break"`` (break at once)."""

    def __init__(self, lines: list[bytes], *, code: int = 0, then_exit: bool = False, eof: bool = True,
                 write_faults: Mapping[int, str] | None = None) -> None:
        self.code, self.then_exit, self.eof = code, then_exit, eof
        self.write_faults = dict(write_faults or {})
        self.killed = threading.Event()
        self.kills = 0
        self.all_read = False
        self.stdout = _Out(self, lines)
        self.stdin = _In(self)
        self.stderr = io.BytesIO(b"")

    def sent(self) -> list[dict[str, Any]]:
        return [json.loads(b) for b in self.stdin.writes]

    def poll(self) -> int | None:
        if self.killed.is_set():
            return -9
        return self.code if self.then_exit and self.all_read else None

    def wait(self, timeout: float | None = None) -> int:
        if self.then_exit and self.all_read:
            return self.code
        if not self.killed.wait(timeout):
            raise subprocess.TimeoutExpired("fake", timeout or 0)
        return -9

    def kill(self) -> None:
        self.kills += 1
        self.killed.set()


class FakeBackend:
    """Starts one canned ``FakeProcess``. ``facts`` is what the container's own record says after exit (None:
    the inspect failed); ``remove_raises`` breaks the never-raises contract."""

    def __init__(self, proc: FakeProcess, *, facts: tuple[int, bool] | None | str = "same", oom: bool = False,
                 remove_raises: BaseException | None = None) -> None:
        self.proc, self.oom, self.remove_raises = proc, oom, remove_raises
        self.facts = facts
        self.starts = 0
        self.removes = 0

    def start(self, name: str) -> FakeProcess:
        self.starts += 1
        return self.proc

    def exit_facts(self, name: str) -> tuple[int, bool] | None:
        if self.facts == "same":
            return (self.proc.code, self.oom)
        assert not isinstance(self.facts, str)
        return self.facts

    def remove(self, name: str) -> str | None:
        self.removes += 1
        if self.remove_raises is not None:
            raise self.remove_raises
        return None
