"""P0.0: budget guard, ledger, cache and secret hygiene through the public client interface.

All calls use a fake transport: no network, no key, no spend.
"""

from __future__ import annotations

import sqlite3
import threading
from typing import Any

import httpx
import pytest

from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.llm.client import CallFailed, HttpxTransport, OpenCodeClient, PaidCallsDisabled
from tariff_compiler.llm.ledger import BudgetRefused, Ledger
from tariff_compiler.obs import SpanWriter

SENTINEL_KEY = "oc_sk_TESTSENTINEL_0123456789abcdef"
MSG = [{"role": "user", "content": "x" * 2000}]  # estimate = ceil(2000/2) + 16 = 1016 tokens


class FakeTransport:
    def __init__(self, usage: dict[str, Any] | None = None, status: int = 200, exc: Exception | None = None):
        self.calls = 0
        self.usage = usage if usage is not None else {"prompt_tokens": 1000, "completion_tokens": 200}
        self.status = status
        self.exc = exc

    def post_json(self, url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
        self.calls += 1
        if self.exc:
            raise self.exc
        return self.status, {"choices": [{"message": {"content": "ok"}}], "usage": self.usage}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCODE_API_KEY", SENTINEL_KEY)
    ledger = Ledger(tmp_path / "ledger.sqlite")
    ledger.set_budget("p0", 2.75)
    return tmp_path, ledger


def make_client(tmp_path, ledger, transport) -> OpenCodeClient:
    return OpenCodeClient(
        ledger=ledger, cache=ResponseCache(tmp_path / "cache.sqlite"), spans=SpanWriter(tmp_path / "spans.jsonl"), transport=transport
    )


def test_reservation_boundary_is_inclusive_at_soft_cap_and_refuses_above(env):
    _, ledger = env
    assert ledger.soft_cap() == 2.75  # spec §14.3 Phase 0 soft cap
    ledger.reserve("p0", "glm-5.3-flash", 10, 10, 2.0)
    ledger.reserve("p0", "glm-5.3-flash", 10, 10, 0.75)  # committed+held+worst == 2.75: allowed
    with pytest.raises(BudgetRefused, match="global soft cap"):
        ledger.reserve("p0", "glm-5.3-flash", 10, 10, 0.0001)


def test_client_refuses_at_cap_without_sending(env):
    tmp_path, ledger = env
    # Fill the ledger to $2.74 committed.
    rid = ledger.reserve("p0", "glm-5.3-flash", 1, 1, 2.74)
    ledger.commit(rid, prompt_tokens=1, completion_tokens=1, computed_cost_usd=2.74, provider_cost_usd=None)
    t = FakeTransport()
    client = make_client(tmp_path, ledger, t)
    # glm-5.3-flash worst case: 1016 * 0.15/1e6 + 40000 * 0.50/1e6 = 0.0201524 > 0.01 headroom
    with pytest.raises(BudgetRefused):
        client.chat(experiment="p0", model="glm-5.3-flash", messages=MSG, max_tokens=40_000)
    assert t.calls == 0
    # A call whose worst case fits is admitted: 1016*0.15e-6 + 1000*0.5e-6 = 0.0006524
    client.chat(experiment="p0", model="glm-5.3-flash", messages=MSG, max_tokens=1000)
    assert t.calls == 1


def test_reconciliation_charges_max_of_provider_cost_and_list_price(env):
    tmp_path, ledger = env
    client = make_client(tmp_path, ledger, FakeTransport({"prompt_tokens": 1000, "completion_tokens": 200, "cost": 0.001}))
    r = client.chat(experiment="p0", model="glm-5.3-flash", messages=MSG, max_tokens=500)
    assert r.charged_usd == pytest.approx(0.001)  # provider cost > 1000*0.15e-6 + 200*0.5e-6 = 0.00025
    client2 = make_client(tmp_path, ledger, FakeTransport({"prompt_tokens": 1000, "completion_tokens": 200, "cost": 0.00001}))
    r2 = client2.chat(experiment="p0", model="glm-5.3-flash", messages=MSG, max_tokens=501)
    assert r2.charged_usd == pytest.approx(0.00025)  # provider under list price: list price wins
    t = ledger.totals()
    assert t.committed_usd == pytest.approx(0.00125) and t.held_usd == 0


def test_errored_call_holds_reservation_until_reconciled(env):
    tmp_path, ledger = env
    client = make_client(tmp_path, ledger, FakeTransport(exc=httpx.ReadTimeout("timed out")))
    with pytest.raises(CallFailed):
        client.chat(experiment="p0", model="glm-5.3-flash", messages=MSG, max_tokens=1000)
    worst = (1016 * 0.15 + 1000 * 0.50) / 1e6
    t = ledger.totals()
    assert t.committed_usd == 0 and t.held_usd == pytest.approx(worst)
    # The held amount blocks a reservation that would otherwise fit exactly.
    with pytest.raises(BudgetRefused):
        ledger.reserve("p0", "glm-5.3-flash", 1, 1, 2.75 - worst / 2)
    (rid, _exp, status, _usd, err) = ledger.open_reservations()[0]
    assert status == "errored" and err == "transport:ReadTimeout"
    ledger.reconcile_errored(rid, 0.0, "provider usage page shows no charge")
    assert ledger.totals().held_usd == 0
    # Only an errored reservation can be reconciled: a settled charge is never overwritten.
    with pytest.raises(KeyError):
        ledger.reconcile_errored(rid, 0.25, "second reconcile of a committed id")
    assert ledger.totals().committed_usd == 0
    ledger.reserve("p0", "glm-5.3-flash", 1, 1, 2.75 - worst / 2)


def test_http_error_without_usage_is_held_and_with_usage_is_settled(env):
    tmp_path, ledger = env
    with pytest.raises(CallFailed, match="http_500"):
        make_client(tmp_path, ledger, FakeTransport(usage={}, status=500)).chat(
            experiment="p0", model="glm-5.3-flash", messages=MSG, max_tokens=100)
    assert ledger.totals().held_usd > 0 and ledger.totals().committed_usd == 0
    with pytest.raises(CallFailed, match="http_400"):
        make_client(tmp_path, ledger, FakeTransport(usage={"prompt_tokens": 1000, "completion_tokens": 0}, status=400)).chat(
            experiment="p0", model="glm-5.3-flash", messages=MSG, max_tokens=101)
    assert ledger.totals().committed_usd == pytest.approx(1000 * 0.15 / 1e6)  # billed by provider usage


def test_sub_budgets_isolate_experiments_and_unknown_experiment_is_refused(env):
    _, ledger = env
    ledger.set_budget("small", 0.10)
    ledger.reserve("small", "m", 1, 1, 0.06)
    with pytest.raises(BudgetRefused, match="sub-budget 'small'"):
        ledger.reserve("small", "m", 1, 1, 0.05)
    ledger.reserve("p0", "m", 1, 1, 0.05)  # another experiment still has room
    with pytest.raises(BudgetRefused, match="no sub-budget"):
        ledger.reserve("nobody", "m", 1, 1, 0.01)


def test_cache_replays_identical_requests_for_free_and_keys_on_full_request(env):
    tmp_path, ledger = env
    t = FakeTransport()
    client = make_client(tmp_path, ledger, t)
    a = client.chat(experiment="p0", model="glm-5.3-flash", messages=MSG, max_tokens=100)
    committed = ledger.totals().committed_usd
    b = client.chat(experiment="p0", model="glm-5.3-flash", messages=MSG, max_tokens=100)
    assert (t.calls, b.cached, b.charged_usd, b.content) == (1, True, 0.0, a.content)
    assert ledger.totals().committed_usd == committed
    for kw in ({"sample_index": 1}, {"temperature": 0.7}, {"max_tokens": 101}, {"model": "qwen3.8-flash"},
               {"reasoning_effort": "low"}, {"messages": [{"role": "user", "content": "y"}]}):
        args = {"experiment": "p0", "model": "glm-5.3-flash", "messages": MSG, "max_tokens": 100} | kw
        assert client.chat(**args).cached is False, kw


def test_reservation_check_and_insert_are_atomic_across_connections(env, monkeypatch):
    """Forces another writer to try to reserve *between* the cap check and the insert."""
    tmp_path, _ = env
    a = Ledger(tmp_path / "ledger.sqlite", busy_timeout_s=0.2)
    b = Ledger(tmp_path / "ledger.sqlite", busy_timeout_s=0.2)
    outcome: list[str] = []
    real_sums = Ledger._sums

    def interleave(con, experiment=None):
        if not outcome:
            def other() -> None:
                try:
                    b.reserve("p0", "m", 1, 1, 2.0)
                    outcome.append("interleaved")
                except sqlite3.OperationalError:
                    outcome.append("blocked")
            th = threading.Thread(target=other)
            th.start()
            th.join()
        return real_sums(con, experiment)

    monkeypatch.setattr(Ledger, "_sums", staticmethod(interleave))
    a.reserve("p0", "m", 1, 1, 2.0)
    assert outcome == ["blocked"]


def test_api_key_never_reaches_spans_cache_ledger_or_errors(env):
    tmp_path, ledger = env
    leaky = httpx.ConnectError(f"failed with Authorization: Bearer {SENTINEL_KEY}")
    with pytest.raises(CallFailed) as ei:
        make_client(tmp_path, ledger, FakeTransport(exc=leaky)).chat(
            experiment="p0", model="glm-5.3-flash", messages=MSG, max_tokens=100)
    assert SENTINEL_KEY not in str(ei.value) and ei.value.__cause__ is None
    make_client(tmp_path, ledger, FakeTransport()).chat(experiment="p0", model="glm-5.3-flash", messages=MSG, max_tokens=100)
    SpanWriter(tmp_path / "spans.jsonl").write("debug", note=f"accidental {SENTINEL_KEY}")
    for f in ("spans.jsonl", "cache.sqlite", "ledger.sqlite"):
        assert SENTINEL_KEY.encode() not in (tmp_path / f).read_bytes(), f


def test_live_transport_requires_explicit_opt_in_before_touching_the_key(env, monkeypatch):
    tmp_path, ledger = env
    monkeypatch.delenv("UTC_ALLOW_PAID", raising=False)
    client = OpenCodeClient(ledger=ledger, cache=ResponseCache(tmp_path / "c.sqlite"), spans=SpanWriter(tmp_path / "s.jsonl"))
    with pytest.raises(PaidCallsDisabled):
        client.chat(experiment="p0", model="glm-5.3-flash", messages=MSG, max_tokens=10)
    assert ledger.open_reservations() == [] and ledger.totals().held_usd == 0  # refused before reserving


def test_httpx_transport_sends_bearer_key_to_chat_completions(monkeypatch):
    monkeypatch.setenv("OPENCODE_API_KEY", SENTINEL_KEY)
    monkeypatch.setenv("UTC_ALLOW_PAID", "1")
    seen: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["auth"] = req.headers.get("authorization")
        seen["url"] = str(req.url)
        return httpx.Response(200, json={"choices": [], "usage": {}})

    t = HttpxTransport(client=httpx.Client(transport=httpx.MockTransport(handler)))
    status, _ = t.post_json("https://opencode.ai/inference/openai/v1/chat/completions", {"model": "m"}, 5)
    assert status == 200 and seen == {"auth": f"Bearer {SENTINEL_KEY}", "url": "https://opencode.ai/inference/openai/v1/chat/completions"}
