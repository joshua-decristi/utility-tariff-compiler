"""The pinned image, the ``docker run`` command, the backend seam, and the host checks around Docker.

``docker_args`` is pure: the container name and owner label are parameters, and ``ARGS_SHA256`` hashes it with both
set to ``"-"``, so the pinned hash never depends on the process. The guest travels as normalised ``-c`` source
(``GUEST_SOURCE``): its docstrings are removed and it is re-printed by ``ast.unparse``, so a comment or docstring
edit to ``guest.py`` changes neither ``GUEST_SHA256`` nor ``ARGS_SHA256``. ``ast.unparse`` output is fixed for one
Python minor version; ``pyproject.toml`` allows any 3.13 or later, so this stability rests on ``.python-version``
pinning 3.13.

Flags checked on OrbStack when the image was pinned: ``--log-driver none`` keeps the attached stdio and ``--ipc
none`` still starts Python, so both stay.
"""

from __future__ import annotations

import ast
import atexit
import dataclasses
import hashlib
import importlib.resources
import json
import os
import shutil
import subprocess
import threading
from collections.abc import Callable
from typing import IO, Protocol

IMAGE_REF = "python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7"
IMAGE_ID = "sha256:4be5d4ca113d1a039585fa443f597720537df7936dbd24c078a17aae840bbb1d"
IMAGE_PYTHON = "3.13.18"  # reported inside the image when it was pulled (2026-12-03)
OWNER_LABEL = "utc.sandbox.owner"
CLI_TIMEOUT_S = 10
CLI_ENV_KEYS = ("PATH", "HOME")
CLI_ENV_OPTIONAL = ("DOCKER_CONTEXT", "DOCKER_HOST", "DOCKER_CONFIG")


@dataclasses.dataclass(frozen=True)
class Limits:
    cpus: int = 1
    memory_mib: int = 512
    pids: int = 64
    cpu_s: int = 60  # CPU seconds per program: the soft limit the guest re-arms at each run frame
    cpu_hard_s: int = 720  # CPU seconds per container: the instance's 600 s plus one last 120 s program
    wall_s: float = 120  # wall clock per run frame
    output_chars: int = 8000
    code_chars: int = 40000
    frame_bytes: int = 1048576

    def as_json(self) -> dict[str, object]:
        return dataclasses.asdict(self)


def normalise(source: str) -> str:
    """``source`` without docstrings, re-printed by ``ast.unparse``: comments and docstrings leave it unchanged."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                del body[0]
                if not body:
                    body.append(ast.Pass())
    return ast.unparse(tree)


GUEST_SOURCE = normalise(importlib.resources.files("tariff_compiler.sandbox").joinpath("guest.py").read_text())
GUEST_SHA256 = hashlib.sha256(GUEST_SOURCE.encode()).hexdigest()


def docker_args(name: str, owner: str, limits: Limits) -> list[str]:
    """The full ``docker run`` command for one sandbox container.

    No ``--rm``: the container must outlive its exit so the host can read its exit code and OOM flag, and the host
    removes it. The one ``-e`` is a constant, not host environment; ``-I`` would ignore it, so Python runs with
    ``-s -P`` instead. ``--sig-proxy=false`` keeps a host Ctrl-C from reaching the program."""
    return [
        "docker", "run", "-i", "--sig-proxy=false", "--pull", "never", "--platform", "linux/arm64",
        "--name", name, "--label", f"{OWNER_LABEL}={owner}",
        "--network", "none", "--read-only", "--ipc", "none", "--log-driver", "none",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
        "--cpus", str(limits.cpus), "--memory", f"{limits.memory_mib}m", "--memory-swap", f"{limits.memory_mib}m",
        "--pids-limit", str(limits.pids),
        "--ulimit", f"cpu={limits.cpu_s}:{limits.cpu_hard_s}", "--ulimit", "nofile=64:64", "--ulimit", "core=0:0",
        "-e", "PYTHONHASHSEED=0",
        "--workdir", "/", IMAGE_REF, "python", "-s", "-P", "-u", "-B", "-c", GUEST_SOURCE,
    ]


ARGS_SHA256 = hashlib.sha256(json.dumps(docker_args("-", "-", Limits())).encode()).hexdigest()


class Process(Protocol):
    """What ``subprocess.Popen`` provides, narrowed to the pipes the sandbox uses."""

    @property
    def stdin(self) -> IO[bytes]: ...
    @property
    def stdout(self) -> IO[bytes]: ...
    @property
    def stderr(self) -> IO[bytes]: ...
    def poll(self) -> int | None: ...
    def wait(self, timeout: float | None = None) -> int: ...
    def kill(self) -> None: ...


class Backend(Protocol):
    def start(self, name: str) -> Process:
        """One fresh container (or test process) named ``name``."""
        ...

    def exit_facts(self, name: str) -> tuple[int, bool] | None:
        """(exit code, OOM killed) after exit and before removal; None when unknown. Never raises."""
        ...

    def remove(self, name: str) -> str | None:
        """Idempotent and never raises: None on success or no such container, else a failure code."""
        ...


def cli_env() -> dict[str, str]:
    """The docker CLI's whole environment: never the rest of the host's, so no API key or project setting."""
    env = {k: os.environ[k] for k in CLI_ENV_KEYS if k in os.environ}
    env.update({k: os.environ[k] for k in CLI_ENV_OPTIONAL if k in os.environ})
    return env


Runner = Callable[[list[str]], "subprocess.CompletedProcess[str]"]


def run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, env=cli_env(), capture_output=True, text=True, timeout=CLI_TIMEOUT_S, check=False)


class _Popen:
    """A started ``docker run`` client as a ``Process``."""

    def __init__(self, p: subprocess.Popen[bytes]) -> None:
        assert p.stdin is not None and p.stdout is not None and p.stderr is not None
        self._p, self.stdin, self.stdout, self.stderr = p, p.stdin, p.stdout, p.stderr

    def poll(self) -> int | None:
        return self._p.poll()

    def wait(self, timeout: float | None = None) -> int:
        return self._p.wait(timeout)

    def kill(self) -> None:
        self._p.kill()


_ATEXIT_LOCK = threading.Lock()
_atexit_registered = False


def _register_atexit_sweep() -> None:
    global _atexit_registered
    with _ATEXIT_LOCK:
        if not _atexit_registered:
            atexit.register(sweep_orphans, only_owner=os.getpid())
            _atexit_registered = True


class DockerBackend:
    def __init__(self, limits: Limits, runner: Runner = run_cli) -> None:
        self.limits = limits
        self.runner = runner

    def start(self, name: str) -> Process:
        _register_atexit_sweep()
        # its own session: a Ctrl-C to the host's process group never reaches the client
        p = subprocess.Popen(docker_args(name, str(os.getpid()), self.limits), stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=cli_env(), start_new_session=True)
        return _Popen(p)

    def exit_facts(self, name: str) -> tuple[int, bool] | None:
        try:
            p = self.runner(["docker", "inspect", "-f", "{{.State.ExitCode}} {{.State.OOMKilled}}", name])
        except (subprocess.TimeoutExpired, OSError):
            return None
        parts = p.stdout.split()
        if p.returncode != 0 or len(parts) != 2 or parts[1] not in ("true", "false"):
            return None
        try:
            return int(parts[0]), parts[1] == "true"
        except ValueError:
            return None

    def remove(self, name: str) -> str | None:
        try:
            p = self.runner(["docker", "rm", "-f", name])
        except subprocess.TimeoutExpired:
            return "timeout"
        except OSError:
            return "os_error"
        if p.returncode == 0 or "no such container" in p.stderr.lower():
            return None
        return f"exit {p.returncode}"


def preflight(*, which: Callable[[str], str | None] = shutil.which, runner: Runner = run_cli) -> list[str]:
    """Reasons the sandbox cannot run here, in order; [] when it can. Asks the engine, not the context name, so a
    ``DOCKER_HOST`` or ``DOCKER_CONTEXT`` pointing elsewhere is caught."""
    if which("docker") is None:
        return ["docker_missing"]
    try:
        info = runner(["docker", "info", "-f", "{{.OperatingSystem}}"])
    except (subprocess.TimeoutExpired, OSError):
        return ["docker_unreachable"]
    if info.returncode != 0:
        return ["docker_unreachable"]
    reasons = [] if "OrbStack" in info.stdout else ["context_mismatch"]
    try:
        img = runner(["docker", "image", "inspect", IMAGE_REF, "-f", "{{.Id}}"])
    except (subprocess.TimeoutExpired, OSError):
        return [*reasons, "image_missing"]
    if img.returncode != 0:
        reasons.append("image_missing")
    elif img.stdout.strip() != IMAGE_ID:
        reasons.append("image_mismatch")
    return reasons


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def sweep_orphans(only_owner: int | None = None, *, runner: Runner = run_cli) -> list[str]:
    """Remove sandbox containers (running or exited) whose owner process is gone, or with ``only_owner`` exactly
    that owner's. The no-argument form never removes this process's own. Returns the names removed; never raises."""
    try:
        ps = runner(["docker", "ps", "-a", "--filter", f"label={OWNER_LABEL}",
                     "--format", '{{.Names}}\t{{.Label "' + OWNER_LABEL + '"}}'])
        if ps.returncode != 0:
            return []
        doomed = []
        for line in ps.stdout.splitlines():
            name, _, owner = line.partition("\t")
            if not name:
                continue
            if only_owner is not None:
                if owner == str(only_owner):
                    doomed.append(name)
                continue
            pid = int(owner) if owner.isdecimal() else None
            if pid == os.getpid():
                continue
            if pid is None or pid <= 0 or not _alive(pid):
                doomed.append(name)
        if not doomed:
            return []
        rm = runner(["docker", "rm", "-f", *doomed])
        return doomed if rm.returncode == 0 else []
    except (subprocess.TimeoutExpired, OSError):
        return []
