"""Default-suite safety net: no paid calls and no network unless a test is marked for it, and Docker tests only
where the pinned sandbox image can run."""

from __future__ import annotations

import os
import socket

import pytest


@pytest.fixture(autouse=True)
def _offline_and_unpaid(request, monkeypatch):
    monkeypatch.delenv("UTC_ALLOW_PAID", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)  # a key exported in the shell never reaches a test
    if request.node.get_closest_marker("network") is None:
        def refuse(*args, **kwargs):
            raise RuntimeError("network access in a test not marked @pytest.mark.network")

        monkeypatch.setattr(socket.socket, "connect", refuse)
        monkeypatch.setattr(socket, "create_connection", refuse)
        monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture(autouse=True)
def _docker_or_skip(request):
    if request.node.get_closest_marker("docker") is None:
        return
    from sandbox_world import docker_gate
    from tariff_compiler.sandbox import container

    decision = docker_gate(container.preflight(), os.environ)
    if decision is not None:
        action, message = decision
        (pytest.fail if action == "fail" else pytest.skip)(message)
