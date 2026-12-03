"""The sandbox on the real engine (OrbStack) and the pinned image. Marked ``docker``: skipped where Docker or the
image is missing, failed instead when ``UTC_REQUIRE_DOCKER=1``. Expected values come from the ``docker run`` line
and the limits the sandbox was approved with.
"""

from __future__ import annotations

import json
import os
import uuid
from typing import Any

import pytest

from tariff_compiler.sandbox import container, probes
from tariff_compiler.sandbox.container import IMAGE_REF, DockerBackend, Limits
from tariff_compiler.sandbox.session import Reply, Sandbox

PROBE_NAMES = {"no_tcp", "no_dns", "no_host", "only_loopback", "no_host_env", "no_host_files", "hash_seed_fixed",
               "read_only_root", "unprivileged", "memory_cap", "pids_cap", "cpu_cap", "cpu_cap_rearms_per_program",
               "cpu_cap_without_handler", "wall_cap"}


def _cli(*args: str) -> Any:
    p = container.run_cli(list(args))
    assert p.returncode == 0, p.stderr
    return p.stdout


def _mine() -> list[str]:
    return _cli("docker", "ps", "-aq", "--filter", f"label={container.OWNER_LABEL}={os.getpid()}").split()


def _never(tool: str, args: dict[str, object]) -> Reply:
    raise AssertionError(f"on_call reached with {tool}")


def test_the_probes_cover_every_isolation_property():
    assert {p.name for p in probes.PROBES} == PROBE_NAMES


@pytest.mark.docker
def test_the_running_container_has_the_isolation_settings():
    names: list[str] = []

    def new_name() -> str:
        names.append(f"utc-sbx-{uuid.uuid4().hex[:12]}")
        return names[-1]

    sb = Sandbox(DockerBackend(Limits()), Limits(), frozenset(), new_name=new_name)
    try:
        assert sb.run("x = 1", 0, _never).status == "ok"  # the guest now waits for the next program
        info = json.loads(_cli("docker", "inspect", names[0]))[0]
    finally:
        sb.close()
    image_env = json.loads(_cli("docker", "image", "inspect", IMAGE_REF, "-f", "{{json .Config.Env}}"))
    hc = info["HostConfig"]
    assert hc["NetworkMode"] == "none"
    assert hc["ReadonlyRootfs"] is True
    assert hc["Memory"] == hc["MemorySwap"] == 512 * 1024 * 1024
    assert hc["NanoCpus"] == 10**9
    assert hc["PidsLimit"] == 64
    assert hc["CapDrop"] == ["ALL"]
    assert hc["SecurityOpt"] == ["no-new-privileges"]
    assert not hc["Binds"]
    assert info["Mounts"] == []
    assert hc.get("Init") is not True
    assert {"Name": "cpu", "Soft": 60, "Hard": 720} in hc["Ulimits"]
    assert info["Config"]["User"] == "65534:65534"
    env = dict(e.split("=", 1) for e in info["Config"]["Env"])
    assert set(env) == {e.split("=", 1)[0] for e in image_env} | {"PYTHONHASHSEED"}
    assert env["PYTHONHASHSEED"] == "0"
    assert _mine() == []


@pytest.mark.docker
@pytest.mark.parametrize("probe", probes.PROBES, ids=[p.name for p in probes.PROBES])
def test_each_probe_holds(probe, monkeypatch):
    monkeypatch.setenv(probes.CANARY, "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-canary")  # a fake value: it must not reach the container either
    result = probes.run_probe(probe, probes.host_facts(), DockerBackend)
    assert result.failure is None, result.failure
    assert _mine() == []


@pytest.mark.docker
def test_no_container_outlives_its_instance():
    sb = Sandbox(DockerBackend(Limits()), Limits(), frozenset())
    assert [sb.run(c, 0, _never).status for c in ("x = 1", "print(x)")] == ["ok", "ok"]
    sb.close()
    assert _mine() == []

    limits = Limits(wall_s=2)
    sb = Sandbox(DockerBackend(limits), limits, frozenset())
    assert sb.run("while True: pass", 0, _never).status == "timeout"
    assert _mine() == []
    assert sb.run("print(1)", 0, _never).status == "ok"  # a fresh container
    sb.close()
    assert _mine() == []

    def interrupt(tool: str, args: dict[str, object]) -> Reply:
        raise KeyboardInterrupt

    sb = Sandbox(DockerBackend(Limits()), Limits(), frozenset({"search"}))
    with pytest.raises(KeyboardInterrupt):
        sb.run("search('x')", 20, interrupt)
    assert _mine() == []
