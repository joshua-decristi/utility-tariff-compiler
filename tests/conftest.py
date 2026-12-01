"""Default-suite safety net: no paid calls and no network unless a test is marked for it."""

from __future__ import annotations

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
