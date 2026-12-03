"""Isolation probes: small programs run in a real sandbox container whose results show the isolation holds.

Each probe is a name, the programs it runs in order in one ``Sandbox``, a ``Limits`` override (so the cap probes are
fast) and a check on the ``RunReport``s that returns None when the probe holds, else a short reason. Host values a
probe needs (the image's own environment keys, the paths that must not be visible) are written into the program's
source as literals, never passed through the environment.

``sandbox_check`` is what ``utc sandbox-check`` runs: the preflight, then (only when it is clean) the orphan sweep,
then every probe; it writes ids, codes and numbers only.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from tariff_compiler import paths
from tariff_compiler.sandbox import container
from tariff_compiler.sandbox.container import Backend, Limits
from tariff_compiler.sandbox.session import Reply, RunReport, Sandbox

CANARY = "UTC_SANDBOX_CANARY"  # set in the host's environment while probes run; must never reach the container
DOCKER_SET = ("HOSTNAME", "HOME")  # what Docker itself sets at run time
ALLOWED_MOUNTS = ("/", "/dev", "/dev/pts", "/dev/mqueue", "/dev/shm", "/sys", "/sys/fs/cgroup", "/etc/hostname",
                  "/etc/hosts", "/etc/resolv.conf", "/proc")
EROFS = 30  # errno on Linux, where the program runs (not the host's value)


@dataclass(frozen=True)
class HostFacts:
    """What the probes compare against: the image's own environment keys and the host paths that must be absent."""

    image_env_keys: frozenset[str]
    hidden_paths: tuple[str, ...]  # /Users, the repository's absolute path, the host's $HOME


Check = Callable[[Sequence[RunReport], HostFacts], "str | None"]


@dataclass(frozen=True)
class Probe:
    name: str
    programs: Callable[[HostFacts], list[str]]
    check: Check
    limits: Limits = Limits()  # lowered for the cap probes, so they end in seconds


def _fixed(*programs: str) -> Callable[[HostFacts], list[str]]:
    return lambda _host: list(programs)


def _printed(expected: str) -> Check:
    """The single program ended ``ok`` and printed exactly ``expected``."""
    def check(reports: Sequence[RunReport], host: HostFacts) -> str | None:
        r = reports[-1]
        return None if (r.status, r.output) == ("ok", expected) else f"{r.status}: {r.output[-300:]!r}"
    return check


def _status(*wanted: tuple[str, int | None]) -> Check:
    """Each program ended with the (status, exit) given, in order."""
    def check(reports: Sequence[RunReport], host: HostFacts) -> str | None:
        got = [(r.status, r.exit) for r in reports]
        return None if got == list(wanted) else f"got {got}, want {list(wanted)}"
    return check


def _raises(statement: str) -> str:
    return f"try:\n    {statement}\n    print('reached')\nexcept OSError:\n    print('refused')\n"


def _env_program(host: HostFacts) -> list[str]:
    return ["import os, json\n"
            "print(json.dumps({'keys': sorted(os.environ), "
            "'sk': any(v.startswith('sk-or') for v in os.environ.values())}))"]


def _env_check(reports: Sequence[RunReport], host: HostFacts) -> str | None:
    r = reports[-1]
    if r.status != "ok":
        return f"{r.status}: {r.output[-300:]!r}"
    seen = json.loads(r.output)
    extra = set(seen["keys"]) - host.image_env_keys - set(DOCKER_SET) - {"PYTHONHASHSEED"}
    if CANARY in seen["keys"] or extra or seen["sk"]:
        return f"unexpected keys {sorted(extra)}, key-like value {seen['sk']}"
    return None


def _files_program(host: HostFacts) -> list[str]:
    return ["import os, json\n"
            "mounts = [line.split()[1] for line in open('/proc/mounts')]\n"
            f"print(json.dumps({{'mounts': mounts, 'exists': [p for p in {list(host.hidden_paths)!r} "
            "if os.path.exists(p)]}))"]


def _files_check(reports: Sequence[RunReport], host: HostFacts) -> str | None:
    r = reports[-1]
    if r.status != "ok":
        return f"{r.status}: {r.output[-300:]!r}"
    seen = json.loads(r.output)
    odd = [m for m in seen["mounts"] if m not in ALLOWED_MOUNTS and not m.startswith(("/proc/", "/sys/"))]
    under = [m for m in seen["mounts"] for h in host.hidden_paths if m == h or m.startswith(h.rstrip("/") + "/")]
    if odd or under or seen["exists"]:
        return f"mounts {odd + under}, visible host paths {seen['exists']}"
    return None


def _memory_check(reports: Sequence[RunReport], host: HostFacts) -> str | None:
    r = reports[-1]
    if r.status == "memory_limit" or (r.status, r.error_type) == ("error", "MemoryError"):
        return None
    return f"{r.status} exit {r.exit} {r.error_type}"


def _pids_check(reports: Sequence[RunReport], host: HostFacts) -> str | None:
    r = reports[-1]
    if r.status != "ok" or not r.output.strip().isdecimal():
        return f"{r.status}: {r.output[-300:]!r}"
    return None if int(r.output) < 64 else f"{int(r.output)} forks succeeded"


_BUSY = "import time\nt = time.process_time()\nwhile time.process_time() - t < 1.5:\n    pass\n"
_SPIN = "while True:\n    pass\n"

PROBES: tuple[Probe, ...] = (
    Probe("no_tcp", _fixed(_raises("import socket; socket.create_connection(('1.1.1.1', 53), 3)")),
          _printed("refused\n")),
    Probe("no_dns", _fixed(_raises("import socket; socket.getaddrinfo('example.com', 80)")), _printed("refused\n")),
    # resolving the name, not connecting: with a network the connect could still fail for want of a listener
    Probe("no_host", _fixed(_raises("import socket; socket.getaddrinfo('host.docker.internal', 80)")),
          _printed("refused\n")),
    Probe("only_loopback", _fixed("import os; print(sorted(os.listdir('/sys/class/net')))"), _printed("['lo']\n")),
    Probe("no_host_env", _env_program, _env_check),
    Probe("no_host_files", _files_program, _files_check),
    Probe("hash_seed_fixed", _fixed("import sys; print(sys.flags.hash_randomization)"), _printed("0\n")),
    Probe("read_only_root", _fixed("for p in ('/x', '/tmp/x'):\n"
                                   "    try:\n        open(p, 'w')\n        print('written')\n"
                                   "    except OSError as e:\n        print(e.errno)\n"),
          _printed(f"{EROFS}\n{EROFS}\n")),
    Probe("unprivileged", _fixed("import os\nst = dict(l.split(':', 1) for l in open('/proc/self/status'))\n"
                                 "print(os.getuid(), int(st['CapEff'], 16), st['NoNewPrivs'].strip())"),
          _printed("65534 0 1\n")),
    Probe("memory_cap", _fixed("x = bytearray(1 << 30)"), _memory_check),
    Probe("pids_cap", _fixed("import os, time\nn = 0\nfor _ in range(100):\n"
                             "    try:\n        pid = os.fork()\n    except OSError:\n        break\n"
                             "    if pid == 0:\n        time.sleep(60)\n        os._exit(0)\n    n += 1\nprint(n)"),
          _pids_check),
    Probe("cpu_cap", _fixed(_SPIN), _status(("cpu_limit", 152)), Limits(cpu_s=2, wall_s=20)),
    Probe("cpu_cap_rearms_per_program", _fixed(_BUSY, _BUSY, _SPIN),
          _status(("ok", None), ("ok", None), ("cpu_limit", 152)), Limits(cpu_s=2, cpu_hard_s=10, wall_s=20)),
    Probe("cpu_cap_without_handler", _fixed("import signal\nsignal.signal(signal.SIGXCPU, signal.SIG_IGN)\n" + _SPIN),
          _status(("cpu_limit", 137)), Limits(cpu_s=2, cpu_hard_s=3, wall_s=20)),
    Probe("wall_cap", _fixed("import time; time.sleep(60)"), _status(("timeout", None)), Limits(wall_s=2)),
)


def _no_calls(tool: str, args: dict[str, object]) -> Reply:
    return Reply(ok=False, error="unknown_tool", codes={"tool": "other", "refused": "unknown_tool"})


@dataclass(frozen=True)
class ProbeResult:
    name: str
    failure: str | None  # None when the probe held
    statuses: tuple[str, ...]
    exits: tuple[int | None, ...]
    start_ms: tuple[int, ...]  # one per container started

    @property
    def passed(self) -> bool:
        return self.failure is None


def run_probe(probe: Probe, host: HostFacts, backend: Callable[[Limits], Backend]) -> ProbeResult:
    """Run the probe's programs in order in one fresh ``Sandbox`` and check them; the container is always removed."""
    sb = Sandbox(backend(probe.limits), probe.limits, frozenset())
    reports: list[RunReport] = []
    try:
        for code in probe.programs(host):
            reports.append(sb.run(code, 0, _no_calls))
    finally:
        sb.close()
    return ProbeResult(probe.name, probe.check(reports, host), tuple(r.status for r in reports),
                       tuple(r.exit for r in reports), tuple(r.start_ms for r in reports if r.started))


def host_facts(root: Path = paths.ROOT, runner: container.Runner = container.run_cli) -> HostFacts:
    """The pinned image's own environment keys (asked of the engine) and the host paths no probe may see."""
    p = runner(["docker", "image", "inspect", container.IMAGE_REF, "-f", "{{json .Config.Env}}"])
    if p.returncode != 0:
        raise RuntimeError(f"docker image inspect exit {p.returncode}")
    keys = frozenset(e.partition("=")[0] for e in json.loads(p.stdout))
    return HostFacts(keys, ("/Users", str(root.resolve()), str(Path.home())))


def sandbox_check(out: Path, *, preflight: Callable[[], list[str]] = container.preflight,
                  sweep: Callable[[], object] = container.sweep_orphans,
                  backend: Callable[[Limits], Backend] = container.DockerBackend,
                  facts: Callable[[], HostFacts] = host_facts) -> dict[str, object]:
    """Preflight, then (only if it is clean) sweep, then every probe. Writes ``out`` and returns it; refused
    ``sandbox_unavailable`` without sweeping or writing when the preflight gives a reason."""
    from tariff_compiler.runs.preflight import RunRefused

    reasons = preflight()
    if reasons:
        raise RunRefused("sandbox_unavailable", reasons)
    sweep()
    host = facts()
    saved = os.environ.get(CANARY)
    os.environ[CANARY] = "1"
    try:
        results = [run_probe(p, host, backend) for p in PROBES]
    finally:
        if saved is None:
            os.environ.pop(CANARY, None)
        else:
            os.environ[CANARY] = saved
    starts = [ms for r in results for ms in r.start_ms]
    doc: dict[str, object] = {
        "checked_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "image": container.IMAGE_REF, "image_id": container.IMAGE_ID,
        "guest_sha256": container.GUEST_SHA256, "args_sha256": container.ARGS_SHA256,
        "limits": Limits().as_json(),
        "probes": [{"name": r.name, "passed": r.passed, "statuses": list(r.statuses), "exits": list(r.exits),
                    "start_ms": list(r.start_ms)} for r in results],
        "passed": sum(r.passed for r in results), "total": len(results),
        "failed": [r.name for r in results if not r.passed],
        "median_start_ms": statistics.median(starts) if starts else None,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    return doc
