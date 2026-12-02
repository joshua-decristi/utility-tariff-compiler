"""C0 (hillclimb v10 §12.1 G): checks for behaviour the mutation baseline found unchecked in the spend ledger, the
client guard and the response cache. Protected from contraction-base on.

Each test states a behaviour of the public interface (spec §14.3, hillclimb §2.1, the module docstrings); expected
values are literals worked out by hand, never read from the code's output.
"""

from __future__ import annotations

import json
import re
import sqlite3

import httpx
import pytest

from tariff_compiler import obs, paths
from tariff_compiler.llm import client as client_mod
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.llm.client import (
    RAW_BODY_FIELD,
    CallFailed,
    HttpxTransport,
    OpenRouterClient,
    default_client,
    error_detail,
    estimate_prompt_tokens,
    load_key,
    request_material,
)
from tariff_compiler.llm.ledger import BudgetRefused, Ledger, Totals
from tariff_compiler.obs import SpanWriter, scrub

GLM, DS = "z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash"
STAMP = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00"  # UTC, whole seconds


# --- ledger -----------------------------------------------------------------------------------------------------------

def test_a_new_ledger_creates_its_directories_and_accepts_a_zero_soft_cap(tmp_path):
    path = tmp_path / "data" / "ledger" / "spend.sqlite"
    Ledger(path)
    assert path.is_file()
    zero = Ledger(tmp_path / "zero.sqlite", soft_cap_usd=0.0)  # [0, 4.75] is closed at 0
    assert zero.budgets() == {"dev_runs": 0.0, "spike": 0.0, "unallocated": 0.0}
    with pytest.raises(BudgetRefused):
        zero.reserve("spike", GLM, 10, 10, 0.000001)


def test_reservation_inputs_are_checked_at_their_boundaries_and_a_bad_one_reserves_nothing(tmp_path):
    led = Ledger(tmp_path / "ledger.sqlite")
    led.reserve("spike", GLM, prompt_tokens_est=0, max_tokens=1, worst_case_usd=0.0)  # all at the valid edge
    for bad in ({"worst_case_usd": -0.01}, {"prompt_tokens_est": -1}, {"max_tokens": 0}):
        args = {"prompt_tokens_est": 0, "max_tokens": 1, "worst_case_usd": 0.0} | bad
        with pytest.raises(ValueError):
            led.reserve("spike", GLM, **args)
    assert len(led.open_reservations()) == 1


def test_totals_of_an_experiment_use_its_sub_budget_and_an_unknown_one_has_none(tmp_path):
    led = Ledger(tmp_path / "ledger.sqlite")
    rid = led.reserve("spike", GLM, 100, 100, 0.25)
    led.commit(rid, prompt_tokens=10, completion_tokens=10, computed_cost_usd=0.125, provider_cost_usd=None)
    led.reserve("spike", GLM, 100, 100, 0.0625)
    assert led.totals("spike") == Totals(0.125, 0.0625, 1.0)
    assert led.totals("no_such_experiment") == Totals(0.0, 0.0, 0.0)
    assert led.totals() == Totals(0.125, 0.0625, 4.75)


def test_by_model_counts_every_call_and_sums_only_committed_charges_rounded_to_six_places(tmp_path):
    led = Ledger(tmp_path / "ledger.sqlite")
    a = led.reserve("spike", GLM, 100, 100, 0.01)
    led.commit(a, prompt_tokens=1, completion_tokens=1, computed_cost_usd=0.0012345678, provider_cost_usd=None)
    led.reserve("spike", GLM, 100, 100, 0.01)  # held, not committed: counted as a call, charges nothing
    b = led.reserve("dev_runs", DS, 100, 100, 0.01)
    led.commit(b, prompt_tokens=1, completion_tokens=1, computed_cost_usd=0.0001, provider_cost_usd=0.0002)
    assert led.by_model() == {
        f"{DS}|dev_runs": {"calls": 1, "committed_usd": 0.0002},
        f"{GLM}|spike": {"calls": 2, "committed_usd": 0.001235},
    }


def test_stop_and_clear_record_a_utc_stamp_and_at_most_300_characters(tmp_path):
    led = Ledger(tmp_path / "ledger.sqlite")
    led.stop("s" * 400)
    assert re.fullmatch(STAMP + " " + "s" * 300, led.stop_reason())
    led.clear_stop("c" * 400)
    assert led.stop_reason() is None
    con = sqlite3.connect(led.path)
    try:
        cleared = con.execute("SELECT value FROM meta WHERE key='paid_stop_cleared'").fetchone()[0]
    finally:
        con.close()
    assert re.fullmatch(STAMP + " " + "c" * 300, cleared)


def test_an_errored_calls_error_and_reconcile_note_are_kept_to_200_characters(tmp_path):
    led = Ledger(tmp_path / "ledger.sqlite")
    rid = led.reserve("spike", GLM, 100, 100, 0.01)
    led.mark_errored(rid, "e" * 300)
    assert led.open_reservations() == [(rid, "spike", "errored", 0.01, "e" * 200)]
    led.reconcile_errored(rid, 0.005, "n" * 300)
    con = sqlite3.connect(led.path)
    try:
        error, created = con.execute("SELECT error, created_at FROM calls WHERE id=?", (rid,)).fetchone()
    finally:
        con.close()
    assert error == "e" * 200 + " | reconciled: " + "n" * 200
    assert re.fullmatch(STAMP, created)
    assert led.totals() == Totals(0.005, 0.0, 4.75)


# --- response cache ---------------------------------------------------------------------------------------------------

def test_the_cache_creates_its_directories_and_stores_sorted_scrubbed_json_with_a_utc_stamp(tmp_path):
    cache = ResponseCache(tmp_path / "data" / "cache" / "responses.sqlite")
    cache.put("k1", {"z": 1, "a": [2]}, {"usage": {}, "choices": []})
    con = sqlite3.connect(cache.path)
    try:
        request, response, created = con.execute("SELECT request, response, created_at FROM responses").fetchone()
    finally:
        con.close()
    assert (request, response) == ('{"a": [2], "z": 1}', '{"choices": [], "usage": {}}')
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}\+00:00", created)
    assert cache.get("k1") == {"usage": {}, "choices": []} and cache.get("k2") is None


# --- client -----------------------------------------------------------------------------------------------------------

GLM_ROUTE = {"order": ["relace/fp4"], "allow_fallbacks": False}
GLM_IN, GLM_OUT = 0.0356e-6, 0.0815e-6
MSG = [{"role": "user", "content": "x" * 2000}]  # estimate: ceil(2000 / 2) + 16 = 1016
WORST_100 = 1016 * GLM_IN + 100 * GLM_OUT


class _Clock:
    """Stands in for the client module's ``time``: each call to ``monotonic`` returns the next value."""

    def __init__(self, *values: float) -> None:
        self.values = list(values)

    def monotonic(self) -> float:
        return self.values.pop(0)


class _Transport:
    def __init__(self, status: int = 200, payload=None, exc: Exception | None = None) -> None:
        self.status, self.payload, self.exc, self.bodies = status, payload, exc, []

    def post_json(self, url, body, timeout):
        self.bodies.append(body)
        if self.exc:
            raise self.exc
        return self.status, self.payload


def _client(tmp_path, transport, ledger=None) -> OpenRouterClient:
    return OpenRouterClient(ledger=ledger or Ledger(tmp_path / "ledger.sqlite"),
                            cache=ResponseCache(tmp_path / "cache.sqlite"),
                            spans=SpanWriter(tmp_path / "spans.jsonl"), transport=transport)


def _spans(tmp_path) -> list[dict]:
    rows = [json.loads(line) for line in (tmp_path / "spans.jsonl").read_text().splitlines()]
    for r in rows:
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}\+00:00", r.pop("ts"))
    return rows


def _key(max_tokens=100, **kw) -> str:
    return request_material(client_mod.CHAT_URL, GLM, MSG, max_tokens=max_tokens, temperature=0.0, sample_index=0,
                            **kw)[1]


def _row(ledger, cols: str):
    con = sqlite3.connect(ledger.path)
    try:
        return con.execute(f"SELECT {cols} FROM calls").fetchall()
    finally:
        con.close()


def test_a_served_call_writes_one_complete_span_and_records_tokens_route_and_provider(tmp_path, monkeypatch):
    monkeypatch.setattr(client_mod, "time", _Clock(10.0, 10.12345))
    usage = {"prompt_tokens": 1000, "completion_tokens": 200, "cost": 0.001}
    t = _Transport(payload={"choices": [{"message": {"content": "ok"}}], "usage": usage, "provider": "Relace"})
    c = _client(tmp_path, t)
    r = c.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100)  # temperature left at its default
    assert t.bodies[0]["temperature"] == 0.0
    (rid,) = [x[0] for x in _row(c.ledger, "id")]
    (span,) = _spans(tmp_path)
    floats = {k: span.pop(k) for k in ("reserved_usd", "charged_usd")}
    assert span == {"kind": "llm_call", "experiment": "spike", "model": GLM, "cache_key": _key(), "sample_index": 0,
                    "route": GLM_ROUTE, "cache_hit": False, "reservation_id": rid, "prompt_tokens_est": 1016,
                    "prompt_tokens": 1000, "completion_tokens": 200, "provider_cost": 0.001, "served_by": "Relace",
                    "latency_s": 0.123}
    assert floats == {"reserved_usd": pytest.approx(WORST_100), "charged_usd": pytest.approx(0.001)}
    assert _row(c.ledger, "route, served_provider, prompt_tokens, completion_tokens") == [
        ('{"allow_fallbacks": false, "order": ["relace/fp4"]}', "Relace", 1000, 200)]
    assert (r.content, r.prompt_tokens, r.completion_tokens, r.cached, r.route) == ("ok", 1000, 200, False, GLM_ROUTE)
    con = sqlite3.connect(c.cache.path)
    try:
        ((stored,),) = con.execute("SELECT request FROM responses").fetchall()
    finally:
        con.close()
    material = request_material(client_mod.CHAT_URL, GLM, MSG, max_tokens=100, temperature=0.0, sample_index=0)[0]
    assert json.loads(stored) == material  # the cache keeps the key material, so a replay can re-derive the key


def test_missing_token_counts_count_as_zero_and_a_non_string_provider_is_not_recorded(tmp_path):
    t = _Transport(payload={"choices": [{"message": {"content": None}}], "usage": {"completion_tokens": 200},
                            "provider": {"name": "Relace"}})
    c = _client(tmp_path, t)
    r = c.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100)
    assert (r.content, r.prompt_tokens, r.completion_tokens) == ("", 0, 200)
    assert r.charged_usd == pytest.approx(200 * GLM_OUT)  # no prompt tokens billed
    t.payload = {"choices": [{"message": {"content": "x"}}], "usage": {"prompt_tokens": 1000}}
    r2 = c.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=101)
    assert (r2.prompt_tokens, r2.completion_tokens) == (1000, 0)
    assert r2.charged_usd == pytest.approx(1000 * GLM_IN)
    assert _row(c.ledger, "served_provider, prompt_tokens, completion_tokens") == [(None, 0, 200), (None, 1000, 0)]


def test_a_cache_hit_reads_the_stored_reply_and_defaults_missing_usage_to_zero(tmp_path):
    c = _client(tmp_path, _Transport(exc=AssertionError("a cache hit must not send")))
    c.cache.put(_key(), {"stored": True}, {"provider": "Relace", "choices": []})  # no usage, no content
    r = c.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100)
    assert (r.content, r.prompt_tokens, r.completion_tokens, r.charged_usd, r.cached, r.route) == (
        "", 0, 0, 0.0, True, GLM_ROUTE)
    assert _spans(tmp_path) == [{"kind": "llm_call", "experiment": "spike", "model": GLM, "cache_key": _key(),
                                 "sample_index": 0, "route": GLM_ROUTE, "cache_hit": True, "charged_usd": 0.0,
                                 "served_by": "Relace", "prompt_tokens": None, "completion_tokens": None}]
    assert _row(c.ledger, "id") == []


def test_a_refused_reservation_writes_a_refusal_span_with_the_guards_reason(tmp_path):
    led = Ledger(tmp_path / "ledger.sqlite", soft_cap_usd=0.0)
    c = _client(tmp_path, _Transport(exc=AssertionError("a refused call must not send")), ledger=led)
    with pytest.raises(BudgetRefused) as e:
        c.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100)
    (span,) = _spans(tmp_path)
    assert span.pop("worst_case_usd") == pytest.approx(WORST_100)
    assert span == {"kind": "llm_refused", "experiment": "spike", "model": GLM, "cache_key": _key(), "sample_index": 0,
                    "route": GLM_ROUTE, "reason": str(e.value)}


def test_a_transport_failure_holds_the_reservation_and_writes_an_error_span(tmp_path):
    c = _client(tmp_path, _Transport(exc=httpx.ConnectError("refused")))
    with pytest.raises(CallFailed):
        c.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100)
    ((rid, *_),) = c.ledger.open_reservations()
    (span,) = _spans(tmp_path)
    assert span.pop("held_usd") == pytest.approx(WORST_100)
    assert span == {"kind": "llm_error", "experiment": "spike", "model": GLM, "cache_key": _key(), "sample_index": 0,
                    "route": GLM_ROUTE, "reservation_id": rid, "error": "transport:ConnectError"}


@pytest.mark.parametrize("case", [
    (400, {"usage": {"prompt_tokens": 1000}, "provider": "Relace"}, "http_400", True),
    (200, {"usage": {"prompt_tokens": 1000}, "provider": "Relace"}, "http_200", True),  # billed, but no choices
    (200, {"choices": [], "provider": "Relace"}, "http_200:no_usage", False),
    (502, ["not", "a", "dict"], "http_502:no_usage", False),
])
def test_a_failed_reply_is_settled_from_usage_when_billed_and_held_otherwise(tmp_path, monkeypatch, case):
    status, payload, error, settled = case
    monkeypatch.setattr(client_mod, "time", _Clock(5.0, 5.5004))
    c = _client(tmp_path, _Transport(status=status, payload=payload))
    with pytest.raises(CallFailed) as e:
        c.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100)
    assert str(e.value) == error
    (span,) = _spans(tmp_path)
    (rid,) = [x[0] for x in _row(c.ledger, "id")]
    served = "Relace" if isinstance(payload, dict) else None
    assert span == {"kind": "llm_error", "experiment": "spike", "model": GLM, "cache_key": _key(), "sample_index": 0,
                    "route": GLM_ROUTE, "reservation_id": rid, "error": error, "latency_s": 0.5, "served_by": served}
    status_row = _row(c.ledger, "status, served_provider")
    assert status_row == ([("committed", "Relace")] if settled else [("errored", None)])


def test_reasoning_and_response_format_reach_the_request_body_and_the_key(tmp_path):
    t = _Transport(payload={"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 1}})
    c = _client(tmp_path, t)
    fmt, reasoning = {"type": "json_object"}, {"effort": "low"}
    r = c.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=100, reasoning=reasoning, response_format=fmt)
    assert (t.bodies[0]["response_format"], t.bodies[0]["reasoning"]) == (fmt, reasoning)
    assert r.cache_key == _key(reasoning=reasoning, response_format=fmt) != _key()
    material, _ = request_material(client_mod.CHAT_URL, GLM, MSG, max_tokens=100, temperature=0.0, sample_index=0,
                                   response_format=fmt)
    assert material["body"]["response_format"] == fmt


def test_error_detail_skips_empty_fields_and_falls_back_to_a_plain_error_or_the_raw_body():
    assert error_detail({"error": {"code": "", "message": "bad", "metadata": {"provider_name": "", "raw": "up"}}}) \
        == "message=bad raw=up"
    assert error_detail({"error": "boom"}) == "boom"
    assert error_detail({"error": "", RAW_BODY_FIELD: "proxy page"}) == "proxy page"


def test_prompt_estimate_counts_a_missing_content_as_empty_and_other_content_by_its_text():
    assert estimate_prompt_tokens([{"role": "user"}]) == 16
    parts = [{"type": "text", "text": "ab"}]
    assert estimate_prompt_tokens([{"role": "user", "content": parts}]) == -(-len(str(parts)) // 2) + 16 == 32


def _mock(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_the_http_transport_posts_with_a_bounded_per_phase_timeout_and_keeps_bad_bodies_readable(monkeypatch):
    monkeypatch.setattr(obs, "_REGISTERED", set())  # the key must be registered by this transport, not an earlier run
    seen: list[httpx.Request] = []
    bodies = iter([b'{"ab": 12}', b"", b"\xff not json"])

    def handler(request):
        seen.append(request)
        return httpx.Response(200, content=next(bodies))

    t = HttpxTransport("sk-or-v1-C0TRANSPORTKEY0123456789", client=_mock(handler), max_bytes=10)
    assert t.post_json("https://example.invalid/x", {"m": 1}, timeout=12) == (200, {"ab": 12})  # exactly at the cap
    assert (seen[0].method, seen[0].headers["content-type"]) == ("POST", "application/json")
    assert set(seen[0].extensions["timeout"].values()) == {12}
    assert t.post_json("https://example.invalid/x", {}, timeout=12) == (200, {})
    assert t.post_json("https://example.invalid/x", {}, timeout=12) == (200, {RAW_BODY_FIELD: "\ufffd not json"})
    assert scrub("key sk-or-v1-C0TRANSPORTKEY0123456789 here") == "key [REDACTED] here"


def test_load_key_prefers_the_environment_over_the_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / "env"
    env_file.write_text("OPENROUTER_API_KEY=sk-or-v1-FROMFILE000000000000\n")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-FROMENVIRONMENT00000")
    assert load_key(env_file) == "sk-or-v1-FROMENVIRONMENT00000"


def test_the_default_client_uses_the_project_ledger_cache_and_span_paths_and_sends_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEDGER_DB", tmp_path / "l" / "ledger.sqlite")
    monkeypatch.setattr(paths, "RESPONSE_CACHE_DB", tmp_path / "c" / "responses.sqlite")
    monkeypatch.setattr(paths, "SPANS_DIR", tmp_path / "s")
    c = default_client()
    assert (c.ledger.path, c.cache.path, c.spans.path) == (
        tmp_path / "l" / "ledger.sqlite", tmp_path / "c" / "responses.sqlite", tmp_path / "s" / "llm.jsonl")
    assert c._transport is None
    assert default_client(tmp_path / "other.jsonl").spans.path == tmp_path / "other.jsonl"
