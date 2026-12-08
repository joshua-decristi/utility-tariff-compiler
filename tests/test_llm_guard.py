"""Budget guard, ledger, cache, pinned routes, probe and secret hygiene through the public client.

All calls use a fake transport: no network, no key, no spend. Expected limits are the owner's, raised 2026-12-07:
ceiling $10.00, soft cap $9.75, sub-budgets seeded in a new ledger spike $1.00 / dev_runs $3.25 / unallocated $0.50,
three models only (GLM, DeepSeek, Qwen). Prices are the OpenRouter listing read 2026-12-01: GLM 0.0356 / 0.0815,
DeepSeek 0.051 / 0.567 per 1M; Qwen 0.15 / 0.47, read 2026-12-02.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest

from tariff_compiler import cli
from tariff_compiler.llm import client as client_mod
from tariff_compiler.llm import models
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.llm.client import (
    CallFailed,
    HttpxTransport,
    KeyNotFound,
    OpenRouterClient,
    PaidCallsDisabled,
    ReasoningRequired,
    live_transport,
    load_key,
)
from tariff_compiler.llm.ledger import BudgetRefused, Ledger, PaidWorkStopped
from tariff_compiler.llm.models import ModelNotAllowed
from tariff_compiler.llm.probe import probe
from tariff_compiler.obs import SpanWriter

SENTINEL_KEY = "sk-or-v1-TESTSENTINEL0123456789abcdef"
GLM, DS, QWEN = "z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash", "qwen/qwen3.8-flash"
OUTSIDE = "qwen/qwen3.8-plus"  # a sibling of an allowed model: not on the roster
MSG = [{"role": "user", "content": "x" * 2000}]  # estimate = ceil(2000/2) + 16 = 1016 tokens
GLM_IN, GLM_OUT = 0.0356e-6, 0.0815e-6


class FakeTransport:
    def __init__(self, usage: dict[str, Any] | None = None, status: int = 200, exc: Exception | None = None,
                 provider: str | None = "Relace", payload: dict[str, Any] | None = None):
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.payload = payload  # returned as-is when given (e.g. an error body)
        self.usage = usage if usage is not None else {"prompt_tokens": 1000, "completion_tokens": 200}
        self.status = status
        self.exc = exc
        self.provider = provider

    def post_json(self, url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
        self.calls.append((url, body))
        if self.exc:
            raise self.exc
        if self.payload is not None:
            return self.status, self.payload
        payload: dict[str, Any] = {"choices": [{"message": {"content": "ok"}}], "usage": self.usage}
        if self.provider is not None:
            payload["provider"] = self.provider
        return self.status, payload


@pytest.fixture
def ledger(tmp_path):
    return Ledger(tmp_path / "ledger.sqlite")


def make_client(tmp_path, ledger, transport) -> OpenRouterClient:
    return OpenRouterClient(
        ledger=ledger, cache=ResponseCache(tmp_path / "cache.sqlite"), spans=SpanWriter(tmp_path / "spans.jsonl"),
        transport=transport,
    )


def test_run_limits_are_the_owners_and_cannot_be_raised(tmp_path, ledger):
    assert ledger.soft_cap() == 9.75
    assert ledger.budgets() == {"dev_runs": 3.25, "spike": 1.00, "unallocated": 0.50}
    with pytest.raises(ValueError):
        Ledger(tmp_path / "other.sqlite", soft_cap_usd=9.76)
    with pytest.raises(BudgetRefused, match="sum to 9.85"):
        ledger.set_budget("spike", 6.10)  # 6.10 + 3.25 + 0.50 > 9.75
    ledger.set_budget("spike", 0.90)  # moving money down is allowed
    ledger.set_budget("unallocated", 0.60)
    assert ledger.budgets()["unallocated"] == 0.60
    # A ledger file whose stored cap was raised by hand still enforces the run's soft cap.
    con = sqlite3.connect(ledger.path)
    con.execute("UPDATE meta SET value='9.99' WHERE key='soft_cap_usd'")
    con.commit()
    con.close()
    assert (ledger.soft_cap(), Ledger(ledger.path).totals().soft_cap_usd) == (9.75, 9.75)


def test_owner_raises_a_stored_soft_cap_up_to_the_constant_and_never_past_it(tmp_path):
    """A ledger file made under the old limits keeps its stored $4.75 until the owner raises it; the raise is refused
    above the in-code $9.75 and below what the sub-budgets already hold."""
    old = Ledger(tmp_path / "old.sqlite", soft_cap_usd=4.75)
    assert old.soft_cap() == 4.75
    with pytest.raises(BudgetRefused, match="sum to 4.85"):
        old.set_budget("spike", 1.10)  # the stored cap still binds
    with pytest.raises(BudgetRefused, match="outside"):
        old.set_soft_cap(9.76)
    with pytest.raises(BudgetRefused, match="outside"):
        old.set_soft_cap(-0.01)
    with pytest.raises(BudgetRefused, match="sub-budgets sum to 4.75"):
        old.set_soft_cap(4.74)  # the seeded sub-budgets sum to 4.75
    assert old.soft_cap() == 4.75  # every refusal left the file as it was
    assert old.set_soft_cap(9.75) == 9.75
    assert (old.soft_cap(), Ledger(old.path).totals().soft_cap_usd) == (9.75, 9.75)
    old.set_budget("diagnosis", 0.80)
    old.set_budget("rerun_reserve", 4.20)  # 4.75 + 0.80 + 4.20 = 9.75: allowed
    with pytest.raises(BudgetRefused, match="sum to 9.76"):
        old.set_budget("agent", 0.01)


def test_reservation_boundary_is_inclusive_at_the_sub_budget_and_refuses_above(ledger):
    ledger.reserve("dev_runs", GLM, 10, 10, 3.0)
    ledger.reserve("dev_runs", GLM, 10, 10, 0.25)  # held == 3.25 exactly: allowed
    with pytest.raises(BudgetRefused, match="sub-budget 'dev_runs'"):
        ledger.reserve("dev_runs", GLM, 10, 10, 0.0001)
    ledger.reserve("spike", GLM, 10, 10, 0.5)  # another experiment still has room
    with pytest.raises(BudgetRefused, match="no sub-budget"):
        ledger.reserve("p0", GLM, 1, 1, 0.01)


def test_global_soft_cap_refuses_when_overcharges_eat_the_headroom(ledger):
    """A provider charge above the reservation can push committed spend past a sub-budget; the global
    soft cap must still refuse a reservation that fits its own sub-budget."""
    rid = ledger.reserve("spike", DS, 1, 1, 0.5)
    ledger.commit(rid, prompt_tokens=1, completion_tokens=1, computed_cost_usd=0.5, provider_cost_usd=7.0)
    ledger.reserve("dev_runs", DS, 1, 1, 2.75)  # 7.0 + 2.75 == 9.75: allowed
    with pytest.raises(BudgetRefused, match="global soft cap"):
        ledger.reserve("unallocated", DS, 1, 1, 0.01)


def test_a_model_off_the_roster_is_refused_by_client_and_ledger_without_reserving_or_sending(tmp_path, ledger):
    t = FakeTransport()
    client = make_client(tmp_path, ledger, t)
    with pytest.raises(ModelNotAllowed):
        client.chat(experiment="spike", model=OUTSIDE, messages=MSG, max_tokens=10)
    with pytest.raises(BudgetRefused, match="allow-list"):
        ledger.reserve("spike", OUTSIDE, 1, 1, 0.0001)
    with pytest.raises(BudgetRefused, match="allow-list"):
        ledger.reserve("spike", "glm-5.3-flash", 1, 1, 0.0001)  # the old OpenCode id is not an alias
    assert t.calls == [] and ledger.open_reservations() == [] and ledger.totals().committed_usd == 0


def test_concurrent_reservations_never_exceed_the_cap_and_never_admit_a_model_off_the_roster(tmp_path):
    path = tmp_path / "ledger.sqlite"
    Ledger(path)
    n = 16
    barrier = threading.Barrier(n + 4)
    ok: list[str] = []
    refused: list[str] = []
    errors: list[BaseException] = []

    def worker(model: str) -> None:
        led = Ledger(path)
        barrier.wait()
        try:
            led.reserve("dev_runs", model, 1, 1, 0.30)
            ok.append(model)
        except BudgetRefused as e:
            refused.append(str(e))
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker, args=((GLM, DS, QWEN)[i % 3],)) for i in range(n)]
    threads += [threading.Thread(target=worker, args=(OUTSIDE,)) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert errors == []
    assert len(ok) == 10 and OUTSIDE not in ok  # floor(3.25 / 0.30) = 10 fit the dev_runs sub-budget
    assert sum("allow-list" in r for r in refused) == 4 and len(refused) == 10
    t = Ledger(path).totals("dev_runs")
    assert t.held_usd == pytest.approx(3.0) and t.held_usd <= 3.25


def test_client_refuses_past_the_cap_without_sending(tmp_path, ledger):
    rid = ledger.reserve("spike", GLM, 1, 1, 0.99)
    ledger.commit(rid, prompt_tokens=1, completion_tokens=1, computed_cost_usd=0.99, provider_cost_usd=None)
    t = FakeTransport()
    client = make_client(tmp_path, ledger, t)
    # worst case: 1016 * 0.0356e-6 + 200_000 * 0.0815e-6 = 0.0163362 > 0.01 left in the spike sub-budget
    with pytest.raises(BudgetRefused):
        client.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=200_000)
    assert t.calls == []
    # 1016 * 0.0356e-6 + 4096 * 0.0815e-6 = 0.000370 fits
    client.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=4096)
    assert len(t.calls) == 1


def test_request_pins_the_route_and_records_it_with_the_serving_provider(tmp_path, ledger):
    t = FakeTransport(provider="Wafer")
    r = make_client(tmp_path, ledger, t).chat(experiment="spike", model=DS, messages=MSG, max_tokens=100)
    url, body = t.calls[0]
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert body["model"] == DS and body["provider"] == {"order": ["wafer/us"], "allow_fallbacks": False}
    assert body["usage"] == {"include": True}
    con = sqlite3.connect(tmp_path / "ledger.sqlite")
    route, served = con.execute("SELECT route, served_provider FROM calls").fetchone()
    assert json.loads(route) == {"order": ["wafer/us"], "allow_fallbacks": False} and served == "Wafer"
    span = json.loads((tmp_path / "spans.jsonl").read_text().splitlines()[-1])
    assert span["route"]["order"] == ["wafer/us"] and span["served_by"] == "Wafer"
    assert r.reserved_usd == pytest.approx((1016 * 0.051 + 100 * 0.567) / 1e6)


def test_reconciliation_charges_max_of_provider_cost_and_list_price(tmp_path, ledger):
    client = make_client(tmp_path, ledger, FakeTransport({"prompt_tokens": 1000, "completion_tokens": 200, "cost": 0.001}))
    r = client.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=500)
    assert r.charged_usd == pytest.approx(0.001)  # provider cost > 1000*0.0356e-6 + 200*0.0815e-6 = 0.0000519
    client2 = make_client(tmp_path, ledger, FakeTransport({"prompt_tokens": 1000, "completion_tokens": 200, "cost": 1e-7}))
    r2 = client2.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=501)
    assert r2.charged_usd == pytest.approx(0.0000519)  # provider under list price: list price wins
    t = ledger.totals()
    assert t.committed_usd == pytest.approx(0.0010519) and t.held_usd == 0


def test_errored_call_holds_reservation_until_reconciled(tmp_path, ledger):
    client = make_client(tmp_path, ledger, FakeTransport(exc=httpx.ReadTimeout("timed out")))
    with pytest.raises(CallFailed):
        client.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=1000)
    worst = 1016 * GLM_IN + 1000 * GLM_OUT
    t = ledger.totals()
    assert t.committed_usd == 0 and t.held_usd == pytest.approx(worst)
    # The held amount blocks a reservation that would otherwise fit exactly.
    with pytest.raises(BudgetRefused):
        ledger.reserve("spike", GLM, 1, 1, 1.00 - worst / 2)
    (rid, _exp, status, _usd, err) = ledger.open_reservations()[0]
    assert status == "errored" and err == "transport:ReadTimeout"
    ledger.reconcile_errored(rid, 0.0, "provider usage page shows no charge")
    assert ledger.totals().held_usd == 0
    # Only an errored reservation can be reconciled: a settled charge is never overwritten.
    with pytest.raises(KeyError):
        ledger.reconcile_errored(rid, 0.25, "second reconcile of a committed id")
    assert ledger.totals().committed_usd == 0
    ledger.reserve("spike", GLM, 1, 1, 1.00 - worst / 2)


def test_http_error_without_usage_is_held_and_with_usage_is_settled(tmp_path, ledger):
    with pytest.raises(CallFailed, match="http_500"):
        make_client(tmp_path, ledger, FakeTransport(usage={}, status=500)).chat(
            experiment="spike", model=GLM, messages=MSG, max_tokens=100)
    assert ledger.totals().held_usd > 0 and ledger.totals().committed_usd == 0
    with pytest.raises(CallFailed, match="http_400"):
        make_client(tmp_path, ledger, FakeTransport(usage={"prompt_tokens": 1000, "completion_tokens": 0}, status=400)).chat(
            experiment="spike", model=GLM, messages=MSG, max_tokens=101)
    assert ledger.totals().committed_usd == pytest.approx(1000 * GLM_IN)  # billed by provider usage


FAKE_KEY = "sk-or-v1-FAKEERRORBODYKEY9876543210fedcba"  # not the sentinel: only the environment makes it a secret


def test_a_failed_call_keeps_the_providers_error_text_scrubbed_and_capped(tmp_path, ledger, monkeypatch):
    """OpenRouter's 400 body {"error": {"code", "message", "metadata"}} reaches CallFailed, the span and the ledger
    row; the key it echoes is redacted, and the 300-char cap applies after redaction (no key prefix survives)."""
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    msg = f"Reasoning is mandatory for this endpoint and cannot be disabled. (auth: Bearer {FAKE_KEY})"
    head = ("code=400 message=Reasoning is mandatory for this endpoint and cannot be disabled. "
            "(auth: Bearer [REDACTED]) provider_name=Relace raw=")
    # The upstream raw text puts a second copy of the key across the cap: redacted it ends exactly at char 300.
    raw = "r" * (300 - len(head) - len("[REDACTED]")) + FAKE_KEY + " trailing text past the cap"
    body = {"error": {"code": 400, "message": msg, "metadata": {"provider_name": "Relace", "raw": raw}}}
    with pytest.raises(CallFailed) as ei:
        make_client(tmp_path, ledger, FakeTransport(status=400, payload=body)).chat(
            experiment="spike", model=GLM, messages=MSG, max_tokens=100)
    detail = head + "r" * (300 - len(head) - len("[REDACTED]")) + "[REDACTED]"
    assert len(detail) == 300 and str(ei.value) == "http_400:no_usage: " + detail
    span = json.loads((tmp_path / "spans.jsonl").read_text().splitlines()[-1])
    assert span["kind"] == "llm_error" and span["error"] == "http_400:no_usage: " + detail
    ((_rid, _exp, status, _held, err),) = ledger.open_reservations()
    assert status == "errored" and err == ("http_400:no_usage: " + detail)[:200]  # the ledger column is capped at 200
    for text in (str(ei.value), span["error"], err, (tmp_path / "spans.jsonl").read_text()):
        assert FAKE_KEY[:10] not in text  # neither the key nor a cut-off prefix of it


def test_a_non_json_error_body_is_kept_as_scrubbed_text(tmp_path, ledger):
    page = f"<html><body>502 Bad Gateway upstream said Bearer {SENTINEL_KEY}</body></html>"
    client = _streaming_client(tmp_path, ledger, httpx.Response(502, text=page))
    with pytest.raises(CallFailed) as ei:
        client.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100)
    assert str(ei.value) == "http_502:no_usage: <html><body>502 Bad Gateway upstream said Bearer [REDACTED]</body></html>"
    assert SENTINEL_KEY.encode() not in (tmp_path / "spans.jsonl").read_bytes()


def test_reasoning_cannot_be_disabled_on_a_mandatory_reasoning_model_and_is_refused_at_zero_cost(tmp_path, ledger):
    """Listing (2026-12-01): GLM 5.3 Flash reasoning {"mandatory": true, "supported_efforts": ["max", "high", "low"]};
    DeepSeek V4.1 Flash {"mandatory": false, ... "none"}. OpenRouter docs: when mandatory, do not send a disable."""
    t = FakeTransport()
    client = make_client(tmp_path, ledger, t)
    for off in ({"enabled": False}, {"effort": "none"}):
        with pytest.raises(ReasoningRequired):
            client.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100, reasoning=off)
    assert t.calls == [] and ledger.open_reservations() == [] and ledger.totals().committed_usd == 0
    out = probe(client, GLM, reasoning={"enabled": False})  # prereg-v0's setting on GLM: refused before sending
    assert out["ok"] is False and out["stopped"] is True and out["problems"][0].startswith("reasoning_required:")
    assert t.calls == [] and "reasoning_required" in (ledger.stop_reason() or "")
    ledger.clear_stop("test")
    client.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100, reasoning={"effort": "low"})
    assert t.calls[-1][1]["reasoning"] == {"effort": "low"}


def test_probe_request_body_has_the_documented_openrouter_shape(tmp_path, ledger):
    """Chat Completions body per the OpenRouter API reference: provider {"order": [endpoint slug
    provider[/variant]], "allow_fallbacks": false}, reasoning object, max_tokens, temperature, messages, model."""
    t = FakeTransport({"prompt_tokens": 20, "completion_tokens": 5, "cost": 1e-6}, provider="Wafer")
    probe(make_client(tmp_path, ledger, t), DS, reasoning={"enabled": False}, max_tokens=256)
    ((url, body),) = t.calls
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert body == {
        "model": "deepseek/deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": "Reply with the single word OK."}],
        "max_tokens": 256, "temperature": 0.0,
        "provider": {"order": ["wafer/us"], "allow_fallbacks": False},
        "usage": {"include": True},  # deprecated with no effect per the usage-accounting docs; kept (cache keys)
        "reasoning": {"enabled": False},
    }


def test_cache_replays_identical_requests_for_free_and_keys_on_full_request(tmp_path, ledger):
    t = FakeTransport()
    client = make_client(tmp_path, ledger, t)
    a = client.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100)
    committed = ledger.totals().committed_usd
    b = client.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100)
    assert (len(t.calls), b.cached, b.charged_usd, b.content) == (1, True, 0.0, a.content)
    assert ledger.totals().committed_usd == committed
    for kw in ({"sample_index": 1}, {"temperature": 0.7}, {"max_tokens": 101}, {"model": DS},
               {"reasoning": {"effort": "low"}}, {"messages": [{"role": "user", "content": "y"}]}):
        args = {"experiment": "spike", "model": GLM, "messages": MSG, "max_tokens": 100} | kw
        assert client.chat(**args).cached is False, kw
    assert client.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100, read_cache=False).cached is False


TOOLS = [{"type": "function", "function": {"name": "read_page", "description": "one page",
                                           "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}}]
CALL = {"id": "call_1", "type": "function", "function": {"name": "read_page", "arguments": "{\"n\": 2}"}}


def test_a_tool_call_reply_round_trips_through_the_cache_and_replays_with_no_transport(tmp_path, ledger):
    reply = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [CALL]},
                          "finish_reason": "tool_calls"}],
             "usage": {"prompt_tokens": 900, "completion_tokens": 40}, "provider": "Relace"}
    t = FakeTransport(payload=reply)
    history = [*MSG, {"role": "assistant", "content": None, "tool_calls": [CALL]},
               {"role": "tool", "tool_call_id": "call_1", "content": "[page 2] Energy 9.0 cents"}]
    live = make_client(tmp_path, ledger, t)
    first = live.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100, tools=TOOLS)
    after = live.chat(experiment="spike", model=GLM, messages=history, max_tokens=100, tools=TOOLS)
    assert t.calls[0][1]["tools"] == TOOLS and t.calls[1][1]["messages"] == history
    assert client_mod.reply_message(first.raw)["tool_calls"] == [CALL] and first.content == ""

    class Disabled:
        def post_json(self, *a: Any) -> Any:
            raise AssertionError("a replay must not send")

    replay = make_client(tmp_path, ledger, Disabled())
    again = [replay.chat(experiment="spike", model=GLM, messages=m, max_tokens=100, tools=TOOLS)
             for m in (MSG, history)]
    assert [(r.cached, r.charged_usd, r.cache_key) for r in again] == [(True, 0.0, first.cache_key),
                                                                        (True, 0.0, after.cache_key)]
    assert client_mod.reply_message(again[1].raw) == {"role": "assistant", "content": None, "tool_calls": [CALL]}
    # the same messages without the tools are another request
    assert live.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100).cached is False


def test_the_reservation_counts_the_tool_schemas_and_the_whole_tool_call_history(tmp_path, ledger):
    """By hand: each extra field is its sorted-key JSON at 2 bytes per token; the schemas likewise, plus 16."""
    history = [*MSG, {"role": "assistant", "content": None, "tool_calls": [CALL]},
               {"role": "tool", "tool_call_id": "call_1", "content": "abcd"}]
    calls_json = json.dumps({"tool_calls": [CALL]}, sort_keys=True, ensure_ascii=False)
    id_json = json.dumps({"tool_call_id": "call_1"}, sort_keys=True, ensure_ascii=False)
    tools_json = json.dumps(TOOLS, sort_keys=True, ensure_ascii=False)
    want = (1016 + (0 + 16 + -(-len(calls_json) // 2)) + (2 + 16 + -(-len(id_json) // 2))
            + -(-len(tools_json) // 2) + 16)
    assert client_mod.estimate_prompt_tokens(history, TOOLS) == want
    assert client_mod.estimate_prompt_tokens(MSG) == 1016  # a plain message counts as it always did
    r = make_client(tmp_path, ledger, FakeTransport()).chat(experiment="spike", model=GLM, messages=history,
                                                             max_tokens=100, tools=TOOLS)
    assert r.prompt_tokens_est == want
    assert r.reserved_usd == pytest.approx((want * 0.0356 + 100 * 0.0815) / 1e6)


def test_reservation_check_and_insert_are_atomic_across_connections(tmp_path, monkeypatch):
    """Forces another writer to try to reserve *between* the cap check and the insert."""
    Ledger(tmp_path / "ledger.sqlite")
    a = Ledger(tmp_path / "ledger.sqlite", busy_timeout_s=0.2)
    b = Ledger(tmp_path / "ledger.sqlite", busy_timeout_s=0.2)
    outcome: list[str] = []
    real_sums = Ledger._sums

    def interleave(con, experiment=None):
        if not outcome:
            def other() -> None:
                try:
                    b.reserve("dev_runs", GLM, 1, 1, 2.0)
                    outcome.append("interleaved")
                except sqlite3.OperationalError:
                    outcome.append("blocked")
            th = threading.Thread(target=other)
            th.start()
            th.join()
        return real_sums(con, experiment)

    monkeypatch.setattr(Ledger, "_sums", staticmethod(interleave))
    a.reserve("dev_runs", GLM, 1, 1, 2.0)
    assert outcome == ["blocked"]


def test_api_key_never_reaches_spans_cache_ledger_or_errors(tmp_path, ledger, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", SENTINEL_KEY)
    leaky = httpx.ConnectError(f"failed with Authorization: Bearer {SENTINEL_KEY}")
    with pytest.raises(CallFailed) as ei:
        make_client(tmp_path, ledger, FakeTransport(exc=leaky)).chat(experiment="spike", model=GLM, messages=MSG,
                                                                     max_tokens=100)
    assert SENTINEL_KEY not in str(ei.value) and ei.value.__cause__ is None
    echo = FakeTransport(usage={"prompt_tokens": 1, "completion_tokens": 1, "note": f"echo {SENTINEL_KEY}"})
    make_client(tmp_path, ledger, echo).chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100)
    SpanWriter(tmp_path / "spans.jsonl").write("debug", note=f"accidental {SENTINEL_KEY}")
    for f in ("spans.jsonl", "cache.sqlite", "ledger.sqlite"):
        assert SENTINEL_KEY.encode() not in (tmp_path / f).read_bytes(), f


def test_httpx_transport_sends_bearer_key_and_body_to_the_given_url():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"choices": [], "usage": {}})

    t = HttpxTransport(SENTINEL_KEY, client=httpx.Client(transport=httpx.MockTransport(handler)))
    status, payload = t.post_json(client_mod.CHAT_URL, {"model": GLM}, timeout=5)
    assert status == 200 and payload == {"choices": [], "usage": {}}
    (req,) = seen
    assert str(req.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert req.headers["authorization"] == f"Bearer {SENTINEL_KEY}" and json.loads(req.content) == {"model": GLM}
    # Each blocking phase is bounded by min(deadline, per-read cap), so a deadline check is never more than one
    # per-read wait away; a 300 s deadline must not become a 300 s per-read wait.
    assert set(req.extensions["timeout"].values()) == {5}
    t.post_json(client_mod.CHAT_URL, {"model": GLM}, timeout=300)
    assert max(seen[1].extensions["timeout"].values()) < 300


class _Endless(httpx.SyncByteStream):
    """A response body that does not end on its own: each chunk runs ``tick`` first (advance a fake clock).
    A guard ends it after 2x the size cap (or 1000 chunks) with an error, so a transport that reads on fails the
    test instead of hanging the suite."""

    def __init__(self, chunk: bytes, tick=lambda: None) -> None:
        self.chunk, self.tick, self.sent = chunk, tick, 0
        self.limit = max(1000, 2 * client_mod.MAX_RESPONSE_BYTES // len(chunk))

    def __iter__(self):
        while True:
            if self.sent >= self.limit:
                raise RuntimeError("test guard: the transport kept reading an endless body")
            self.tick()
            self.sent += 1
            yield self.chunk


def _streaming_client(tmp_path, ledger, response: httpx.Response, **transport_kw) -> OpenRouterClient:
    mock = httpx.Client(transport=httpx.MockTransport(lambda request: response))
    return make_client(tmp_path, ledger, HttpxTransport(SENTINEL_KEY, client=mock, **transport_kw))


def _assert_failed_and_held(ledger, error: str) -> None:
    worst = 1016 * GLM_IN + 100 * GLM_OUT
    ((_rid, _exp, status, held, err),) = ledger.open_reservations()
    assert (status, err) == ("errored", error) and held == pytest.approx(worst)
    assert ledger.totals().held_usd == pytest.approx(worst) and ledger.totals().committed_usd == 0


def test_a_response_kept_alive_past_the_wall_clock_deadline_fails_and_holds_the_reservation(tmp_path, ledger):
    """Keep-alive whitespace every 100 s never trips httpx's per-read timeout; the total deadline (300 s) must."""
    now = [0.0]
    body = _Endless(b" ", tick=lambda: now.__setitem__(0, now[0] + 100.0))
    client = _streaming_client(tmp_path, ledger, httpx.Response(200, stream=body), clock=lambda: now[0])
    assert client.timeout == 300.0
    with pytest.raises(CallFailed, match="transport:DeadlineExceeded"):
        client.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100)
    assert body.sent == 4 and now[0] == 400.0  # aborted at the first chunk past 300 s, not read on
    _assert_failed_and_held(ledger, "transport:DeadlineExceeded")


def test_an_oversized_response_is_aborted_unread_and_holds_the_reservation(tmp_path, ledger):
    body = _Endless(b"x" * 65536)
    client = _streaming_client(tmp_path, ledger, httpx.Response(200, stream=body))
    with pytest.raises(CallFailed, match="transport:ResponseTooLarge"):
        client.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100)
    assert body.sent == client_mod.MAX_RESPONSE_BYTES // 65536 + 1  # stopped at the first chunk over the cap
    _assert_failed_and_held(ledger, "transport:ResponseTooLarge")


def test_a_declared_oversized_body_is_refused_before_reading_it(tmp_path, ledger):
    body = _Endless(b"x")
    big = httpx.Response(200, headers={"content-length": str(client_mod.MAX_RESPONSE_BYTES + 1)}, stream=body)
    with pytest.raises(CallFailed, match="transport:ResponseTooLarge"):
        _streaming_client(tmp_path, ledger, big).chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100)
    assert body.sent == 0
    _assert_failed_and_held(ledger, "transport:ResponseTooLarge")


def test_live_transport_refuses_without_the_switch_before_any_key_lookup(tmp_path, ledger, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(f"OPENROUTER_API_KEY={SENTINEL_KEY}\n")
    monkeypatch.setattr(client_mod, "load_key", lambda *_a, **_k: pytest.fail("key looked up without the switch"))
    with pytest.raises(PaidCallsDisabled):
        live_transport(env_file)
    client = OpenRouterClient(ledger=ledger, cache=ResponseCache(tmp_path / "c.sqlite"), spans=SpanWriter(tmp_path / "s.jsonl"))
    with pytest.raises(PaidCallsDisabled):
        client.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=10)
    assert ledger.open_reservations() == [] and ledger.totals().held_usd == 0  # refused before reserving


def test_load_key_reads_env_file_without_exporting_it_and_fails_closed(tmp_path, monkeypatch):
    from tariff_compiler import obs
    from tariff_compiler.obs import scrub

    # a fresh redaction list: the test registers file_key itself, so a second run in one process (mutmut's stats and
    # clean runs) must not find it already registered
    monkeypatch.setattr(obs, "_REGISTERED", set())
    file_key = "sk-or-v1-FILEONLYSENTINEL-9876543210"  # registered nowhere else in the suite
    env_file = tmp_path / ".env"
    with pytest.raises(KeyNotFound):
        load_key(env_file)  # no file
    env_file.write_text("OTHER=1\n")
    with pytest.raises(KeyNotFound):
        load_key(env_file)  # wrong name
    env_file.write_text(f"OPENROUTER_API_KEY={file_key}\n")
    assert scrub(file_key) == file_key  # not on the redaction list before the client loads it
    assert load_key(env_file) == file_key
    assert "OPENROUTER_API_KEY" not in os.environ
    assert scrub(f"x {file_key} y") == "x [REDACTED] y"  # a key read from the file is still redacted


def test_importing_the_client_and_cli_never_loads_dotenv(tmp_path):
    (tmp_path / ".env").write_text(f"OPENROUTER_API_KEY={SENTINEL_KEY}\n")
    code = (
        "import os, sys\n"
        "import tariff_compiler.cli, tariff_compiler.llm.client as c, tariff_compiler.llm.probe\n"
        "try:\n    c.live_transport()\nexcept c.PaidCallsDisabled:\n    pass\n"
        "print(os.environ.get('OPENROUTER_API_KEY'), 'dotenv' in sys.modules)\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("OPENROUTER_API_KEY", "UTC_ALLOW_PAID")}
    env["UTC_ROOT"] = str(tmp_path)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True, cwd=tmp_path)
    assert out.stdout.split() == ["None", "False"]


# --- probe ---------------------------------------------------------------------------------------------

PROBE_EST = 31  # "Reply with the single word OK." = 29 bytes -> ceil(29/2) + 16
PROBE_WORST = (PROBE_EST * 0.0356 + 256 * 0.0815) / 1e6  # 2.19676e-05


# The usage/route/cost checks below run on GLM with a setting its listing accepts ("low") and a 256-token cap.
GLM_PROBE = {"reasoning": {"effort": "low"}, "max_tokens": 256}
DS_PROBE = {"reasoning": {"enabled": False}, "max_tokens": 256}


def test_probe_passes_when_route_usage_and_cost_check_out(tmp_path, ledger):
    t = FakeTransport({"prompt_tokens": 20, "completion_tokens": 5, "cost": 1.2e-6})
    out = probe(make_client(tmp_path, ledger, t), GLM, **GLM_PROBE)
    assert out["ok"] is True and out["problems"] == [] and ledger.stop_reason() is None
    assert out["reserved_worst_case_usd"] == pytest.approx(PROBE_WORST) and out["prompt_tokens_est"] == PROBE_EST
    assert out["list_price_cost_usd"] == pytest.approx((20 * 0.0356 + 5 * 0.0815) / 1e6)
    assert t.calls[0][1]["provider"] == {"order": ["relace/fp4"], "allow_fallbacks": False}
    t.usage = {"prompt_tokens": 20, "completion_tokens": 256, "cost": 1.2e-6}  # exactly max_tokens is within bounds
    again = probe(make_client(tmp_path, ledger, t), GLM, **GLM_PROBE)  # a second probe is sent live, not replayed from the cache
    assert len(t.calls) == 2 and again["ok"] is True and ledger.stop_reason() is None
    t.usage = {"prompt_tokens": 20, "completion_tokens": 900, "cost": 1.2e-6}  # within the plan's 1024 for GLM's probe
    wide = probe(make_client(tmp_path, ledger, t), GLM, reasoning={"effort": "low"}, max_tokens=1024)
    assert wide["ok"] is True and wide["max_tokens"] == 1024 and t.calls[-1][1]["max_tokens"] == 1024


def test_a_probe_reserves_at_the_input_price_and_records_the_listed_prompt_price(tmp_path, ledger, monkeypatch):
    """A pin whose input price (here 0.05) is above its endpoint's listed prompt price (0.0356): the reservation and
    the list $ use the input price, and the record states the listed prices the probe was sent on."""
    glm = models.ROSTER[GLM]
    monkeypatch.setitem(models.ROSTER, GLM, models.ModelPrice(GLM, glm.vendor, glm.role, glm.endpoint,
                                                              glm.provider_name, 0.05, 0.0815, usd_per_m_prompt=0.0356))
    out = probe(make_client(tmp_path, ledger, FakeTransport({"prompt_tokens": 20, "completion_tokens": 5,
                                                              "cost": 1.2e-6})), GLM, **GLM_PROBE)
    assert out["ok"] is True
    assert out["reserved_worst_case_usd"] == pytest.approx((PROBE_EST * 0.05 + 256 * 0.0815) / 1e6)
    assert out["list_price_cost_usd"] == pytest.approx((20 * 0.05 + 5 * 0.0815) / 1e6)
    assert (out["price_in_per_m"], out["price_out_per_m"]) == (0.0356, 0.0815)


@pytest.mark.parametrize(
    ("usage", "provider", "problem"),
    [
        ({"prompt_tokens": 20, "completion_tokens": 5}, "Relace", "missing:usage.cost"),
        ({"completion_tokens": 5, "cost": 1e-6}, "Relace", "missing:usage.prompt_tokens"),
        ({"prompt_tokens": 20, "cost": 1e-6}, "Relace", "missing:usage.completion_tokens"),
        ({"prompt_tokens": 20, "completion_tokens": 5, "cost": 1e-6}, None, "missing:provider"),
        ({"prompt_tokens": 20, "completion_tokens": 5, "cost": 1e-6}, "Novita", "route:served_by=Novita"),
        ({"prompt_tokens": 20, "completion_tokens": 5, "cost": PROBE_WORST * 1.01}, "Relace", "cost_over_worst_case"),
        ({"prompt_tokens": PROBE_EST + 1, "completion_tokens": 5, "cost": 1e-6}, "Relace", "prompt_tokens_over_estimate"),
        # Reasoning billed outside max_tokens at a discounted cost: cost 1.9e-5 < PROBE_WORST, prompt 15 < estimate,
        # yet 400 > 256 means every later reservation under-counts (max_tokens must cover reasoning).
        ({"prompt_tokens": 15, "completion_tokens": 400, "cost": 1.9e-5}, "Relace", "completion_tokens_over_max_tokens:400>256"),
        ({"prompt_tokens": 15, "completion_tokens": 257, "cost": 1e-6}, "Relace", "completion_tokens_over_max_tokens:257>256"),
    ],
)
def test_probe_stops_all_paid_work_on_a_missing_field_or_cost_over_worst_case(tmp_path, ledger, usage, provider, problem):
    out = probe(make_client(tmp_path, ledger, FakeTransport(usage, provider=provider)), GLM, **GLM_PROBE)
    assert out["ok"] is False and out["stopped"] is True
    assert any(p.startswith(problem) for p in out["problems"]), out["problems"]
    assert problem.split(":")[0] in (ledger.stop_reason() or "")
    with pytest.raises(PaidWorkStopped):
        ledger.reserve("dev_runs", DS, 1, 1, 0.0001)
    ledger.clear_stop("owner checked the probe")
    ledger.reserve("dev_runs", DS, 1, 1, 0.0001)


def test_probe_stops_paid_work_when_the_call_fails(tmp_path, ledger):
    out = probe(make_client(tmp_path, ledger, FakeTransport(usage={}, status=404)), DS, **DS_PROBE)
    assert out["ok"] is False and out["problems"] == ["call_failed:http_404:no_usage"]
    assert ledger.stop_reason() is not None


def test_probe_without_the_switch_stops_nothing_and_a_missing_key_stops_paid_work(tmp_path, ledger):
    client = OpenRouterClient(ledger=ledger, cache=ResponseCache(tmp_path / "c.sqlite"), spans=SpanWriter(tmp_path / "s.jsonl"))
    out = probe(client, DS, **DS_PROBE)
    assert (out["ok"], out["problems"], out["stopped"]) == (False, ["paid_calls_disabled"], False)
    assert ledger.stop_reason() is None and ledger.open_reservations() == []

    class NoKey(OpenRouterClient):
        @property
        def transport(self):
            raise KeyNotFound("OPENROUTER_API_KEY not found")

    out = probe(NoKey(ledger=ledger, cache=ResponseCache(tmp_path / "c.sqlite"), spans=SpanWriter(tmp_path / "s.jsonl")), DS,
                **DS_PROBE)
    assert out["ok"] is False and out["problems"][0].startswith("key_not_found") and "key_not_found" in ledger.stop_reason()
    assert ledger.open_reservations() == []


def test_cli_probe_sends_the_plans_reasoning_setting_and_exits_nonzero_when_the_probe_fails(tmp_path, monkeypatch, capsys):
    """Amendment 1: the GLM probe sends the spike's GLM setting, reasoning effort "low", with 1024 tokens;
    the DeepSeek probe keeps reasoning off and 256 tokens (the probe already run before the spike)."""
    led = Ledger(tmp_path / "ledger.sqlite")
    good = FakeTransport({"prompt_tokens": 20, "completion_tokens": 5, "cost": 1e-6})
    monkeypatch.setattr(client_mod, "default_client", lambda *a, **k: make_client(tmp_path, led, good))
    cli.main(["probe", "--model", GLM])
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert (good.calls[-1][1]["reasoning"], good.calls[-1][1]["max_tokens"]) == ({"effort": "low"}, 1024)
    good.provider = "Wafer"
    cli.main(["probe", "--model", DS])
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert (good.calls[-1][1]["reasoning"], good.calls[-1][1]["max_tokens"]) == ({"enabled": False}, 256)
    bad = FakeTransport({"prompt_tokens": 20, "completion_tokens": 5})
    monkeypatch.setattr(client_mod, "default_client", lambda *a, **k: make_client(tmp_path, led, bad))
    with pytest.raises(SystemExit) as ei:
        cli.main(["probe", "--model", GLM])
    assert ei.value.code == 1


def test_cli_probe_reads_another_plans_probes_and_its_fallback_only_when_asked(tmp_path, monkeypatch, capsys):
    """A plan other than the spike's names Qwen's probe settings: the primary ones (reasoning off, 256 tokens) by
    default and the pre-stated fallback only with ``--variant fallback``; the call goes to Qwen's pinned route and is
    charged to the sub-budget given. A model the plan has no probe for is refused before any call."""
    led = Ledger(tmp_path / "ledger.sqlite")
    led.set_budget("diagnosis", 0.80)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"probes": [
        {"model": QWEN, "variant": "primary", "reasoning": {"enabled": False}, "max_tokens": 256},
        {"model": QWEN, "variant": "fallback", "reasoning": {"effort": "low"}, "max_tokens": 1024}]}))
    t = FakeTransport({"prompt_tokens": 20, "completion_tokens": 5, "cost": 1e-6}, provider="Alibaba")
    monkeypatch.setattr(client_mod, "default_client", lambda *a, **k: make_client(tmp_path, led, t))
    cli.main(["probe", "--model", QWEN, "--plan", str(plan), "--experiment", "diagnosis"])
    assert json.loads(capsys.readouterr().out)["ok"] is True
    body = t.calls[-1][1]
    assert (body["reasoning"], body["max_tokens"], body["provider"]) == (
        {"enabled": False}, 256, {"order": ["alibaba/us-east-1"], "allow_fallbacks": False})
    cli.main(["probe", "--model", QWEN, "--plan", str(plan), "--experiment", "diagnosis", "--variant", "fallback"])
    capsys.readouterr()
    assert (t.calls[-1][1]["reasoning"], t.calls[-1][1]["max_tokens"]) == ({"effort": "low"}, 1024)
    assert set(led.by_model()) == {f"{QWEN}|diagnosis"} and led.by_model()[f"{QWEN}|diagnosis"]["calls"] == 2
    with pytest.raises(SystemExit) as ei:
        cli.main(["probe", "--model", GLM, "--plan", str(plan)])
    assert ei.value.code == 1 and len(t.calls) == 2



def test_a_none_temperature_is_left_out_of_the_body_and_keys_apart_from_0_and_0_0(tmp_path, ledger):
    """A model whose listing names no temperature parameter is sent none; the replay key is built from the same body."""
    t = FakeTransport()
    client = make_client(tmp_path, ledger, t)
    low = {"effort": "low"}
    client.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100, temperature=None, reasoning=low)
    material, _ = client_mod.request_material(client.url, GLM, MSG, max_tokens=100, temperature=None, sample_index=0,
                                              reasoning=low)
    assert "temperature" not in t.calls[0][1] and material["body"] == t.calls[0][1]
    keys = {client_mod.request_material(client.url, GLM, MSG, max_tokens=100, temperature=x, sample_index=0,
                                        reasoning=low)[1] for x in (None, 0.0, 0)}
    assert len(keys) == 3


def test_probe_sends_the_given_temperature_times_the_call_and_reports_a_ledger_refusal_unsent(tmp_path, ledger):
    t = FakeTransport({"prompt_tokens": 20, "completion_tokens": 5, "cost": 1e-6}, provider="Wafer")
    ticks = iter([10.0, 11.0, 12.0, 13.5])  # probe start, the client's own start and end, probe end
    client = OpenRouterClient(ledger=ledger, cache=ResponseCache(tmp_path / "c.sqlite"),
                              spans=SpanWriter(tmp_path / "s.jsonl"), transport=t, clock=lambda: next(ticks))
    out = probe(client, DS, temperature=None, **DS_PROBE)
    assert out["ok"] is True and out["temperature"] is None and "temperature" not in t.calls[0][1]
    assert out["latency_s"] == 3.5
    ledger.stop("x")
    stopped = probe(make_client(tmp_path, ledger, t), DS, **DS_PROBE)
    assert (stopped["problems"], stopped["stopped"], "latency_s" in stopped) == (["paid_work_stopped"], False, False)
    assert len(t.calls) == 1 and ledger.stop_reason().endswith(" x")
    ledger.clear_stop("test")
    other = probe(make_client(tmp_path, ledger, t), DS, experiment="no_such_budget", **DS_PROBE)
    assert (other["problems"], other["stopped"], len(t.calls)) == (["budget_refused"], False, 1)
    assert ledger.stop_reason() is None


def test_cli_probe_out_writes_the_record_once_and_never_for_a_probe_that_was_not_sent(tmp_path, monkeypatch, capsys):
    led = Ledger(tmp_path / "ledger.sqlite")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"probes": [
        {"model": DS, "variant": "primary", "reasoning": {"enabled": False}, "max_tokens": 256, "temperature": None},
        {"model": DS, "variant": "zero", "reasoning": {"enabled": False}, "max_tokens": 256}]}))
    t = FakeTransport({"prompt_tokens": 20, "completion_tokens": 5, "cost": 1e-6}, provider="Wafer")
    monkeypatch.setattr(client_mod, "default_client", lambda *a, **k: make_client(tmp_path, led, t))
    rec = tmp_path / "probes" / "ds-primary.json"
    cli.main(["probe", "--model", DS, "--plan", str(plan), "--out", str(rec)])
    printed = capsys.readouterr().out
    assert rec.read_text() == printed and json.loads(printed)["ok"] is True and "temperature" not in t.calls[-1][1]
    with pytest.raises(SystemExit) as ei:
        cli.main(["probe", "--model", DS, "--plan", str(plan), "--out", str(rec)])
    assert ei.value.code == 2 and len(t.calls) == 1 and json.loads(capsys.readouterr().err) == {"refused": "out_exists"}
    cli.main(["probe", "--model", DS, "--plan", str(plan), "--variant", "zero"])  # no temperature key: 0.0, as before
    capsys.readouterr()
    assert t.calls[-1][1]["temperature"] == 0.0

    class NoKey(OpenRouterClient):
        @property
        def transport(self):
            raise KeyNotFound("OPENROUTER_API_KEY not found")

    monkeypatch.delenv("UTC_ALLOW_PAID", raising=False)
    unsent = {"paid_calls_disabled": lambda *a, **k: OpenRouterClient(
                  ledger=led, cache=ResponseCache(tmp_path / "c.sqlite"), spans=SpanWriter(tmp_path / "s.jsonl")),
              "key_not_found": lambda *a, **k: NoKey(
                  ledger=led, cache=ResponseCache(tmp_path / "c.sqlite"), spans=SpanWriter(tmp_path / "s.jsonl"))}
    for problem, make in unsent.items():
        monkeypatch.setattr(client_mod, "default_client", make)
        out = tmp_path / f"{problem}.json"
        with pytest.raises(SystemExit) as ei:
            cli.main(["probe", "--model", DS, "--plan", str(plan), "--out", str(out)])
        assert ei.value.code == 1 and json.loads(capsys.readouterr().out)["problems"][0].startswith(problem)
        assert not out.exists()
    led.clear_stop("test")  # the missing key stopped paid work
    led.stop("x")
    monkeypatch.setattr(client_mod, "default_client", lambda *a, **k: make_client(tmp_path, led, t))
    out = tmp_path / "stopped.json"
    with pytest.raises(SystemExit) as ei:
        cli.main(["probe", "--model", DS, "--plan", str(plan), "--out", str(out)])
    assert ei.value.code == 1 and json.loads(capsys.readouterr().out)["problems"] == ["paid_work_stopped"]
    assert not out.exists() and len(t.calls) == 2

_ISSUED_KEY = re.compile(r"sk-or-v1-[0-9a-f]{64}")


def _files_with_issued_keys(repo, paths) -> list[str]:
    """Paths (never contents) whose text holds a string in the shape OpenRouter issues keys in."""
    return [p for p in paths if _ISSUED_KEY.search((repo / p).read_bytes().decode("utf-8", "replace"))]


def test_no_tracked_file_holds_a_key_in_the_issued_shape(tmp_path):
    """The suite's own key strings are invented sentinels (short, upper-case words); a key OpenRouter issues is
    ``sk-or-v1-`` and 64 lower-case hex digits. No file git tracks may hold one. The scan is shown to find a planted
    key-shaped string in an invented file, so an empty result means none, not a blind scan."""
    repo = Path(__file__).resolve().parents[1]
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=repo, capture_output=True, check=True).stdout
    paths = [p for p in tracked.decode().split("\0") if p and (repo / p).is_file()]
    assert len(paths) > 100
    assert _files_with_issued_keys(repo, paths) == []
    (tmp_path / "planted.txt").write_text("x " + "sk-or-v1-" + "0a" * 32 + " y")
    (tmp_path / "sentinel.txt").write_text(SENTINEL_KEY)
    assert _files_with_issued_keys(tmp_path, ["planted.txt", "sentinel.txt"]) == ["planted.txt"]
