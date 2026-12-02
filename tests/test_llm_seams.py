"""The typed edges of the model client: the latency clock a caller may pass, the finish reason of a reply, the reasoning
setting, the route every result carries, the list-price rules and the prompt descriptor. Expected values are worked
out by hand."""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import pytest

from tariff_compiler.llm import client as client_mod
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.llm.client import ChatResult, OpenRouterClient, disables_reasoning, reply_finish_reason
from tariff_compiler.llm.ledger import Ledger
from tariff_compiler.llm.models import ListPrice, price_for
from tariff_compiler.llm.template import DESCRIPTOR_FIELDS, Descriptor, descriptor_values
from tariff_compiler.obs import SpanWriter

GLM = "z-ai/glm-5.3-flash"
MSG = [{"role": "user", "content": "hello"}]


class _Transport:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def post_json(self, url, body, timeout):
        return 200, self.payload


def _client(tmp_path, payload: dict, clock=None) -> OpenRouterClient:
    return OpenRouterClient(ledger=Ledger(tmp_path / "ledger.sqlite"), cache=ResponseCache(tmp_path / "cache.sqlite"),
                            spans=SpanWriter(tmp_path / "spans.jsonl"), transport=_Transport(payload), clock=clock)


def _latency(tmp_path) -> float:
    (span,) = [json.loads(line) for line in (tmp_path / "spans.jsonl").read_text().splitlines()]
    return span["latency_s"]


PAID = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.0}, "provider": "Relace"}


class _NoClock:
    def monotonic(self) -> float:
        raise AssertionError("the module clock is not read when a clock is passed")


def test_a_clock_passed_to_the_client_measures_the_latency_of_a_sent_call(tmp_path, monkeypatch):
    monkeypatch.setattr(client_mod, "time", _NoClock())
    ticks = iter([100.0, 102.5])
    c = _client(tmp_path, PAID, clock=lambda: next(ticks))
    c.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=50)
    assert _latency(tmp_path) == 2.5


def test_without_a_clock_the_client_reads_the_module_clock_at_call_time(tmp_path, monkeypatch):
    c = _client(tmp_path, PAID)
    ticks = iter([7.0, 7.25])
    monkeypatch.setattr(client_mod, "time", SimpleNamespace(monotonic=lambda: next(ticks)))  # after the client is built
    c.chat(experiment="spike", model=GLM, messages=MSG, max_tokens=50)
    assert _latency(tmp_path) == 0.25


def test_every_result_carries_its_route_and_cannot_be_built_without_one():
    route = price_for(GLM).route()
    r = ChatResult("x", 1, 2, 0.0, True, "key", {}, route=route)
    assert r.route == {"order": ["relace/fp4"], "allow_fallbacks": False}
    assert (r.reserved_usd, r.prompt_tokens_est) == (0.0, 0)
    assert [f.name for f in dataclasses.fields(ChatResult)][-1] == "route"
    with pytest.raises(TypeError):
        ChatResult("x", 1, 2, 0.0, True, "key", {})


@pytest.mark.parametrize(("payload", "expected"), [
    ({"choices": [{"finish_reason": "length"}]}, "length"),
    ({"choices": [{"message": {"content": "x"}}]}, None),
    ({"choices": []}, None),
    ({"choices": [None]}, None),
    ({"choices": "x"}, None),
    ({}, None),
])
def test_the_finish_reason_is_the_first_choices_and_none_when_there_is_no_choice(payload, expected):
    assert reply_finish_reason(payload) == expected


@pytest.mark.parametrize(("reasoning", "disables"), [
    (None, False),
    ({}, False),
    ({"effort": "low"}, False),
    ({"enabled": True}, False),
    ({"effort": "none"}, True),
    ({"enabled": False}, True),
    ({"enabled": True, "effort": "none"}, True),
])
def test_reasoning_is_disabled_by_enabled_false_or_effort_none(reasoning, disables):
    assert disables_reasoning(reasoning) is disables


def test_a_list_price_cannot_exist_without_the_two_prices_its_owner_declares():
    with pytest.raises(TypeError):
        ListPrice()
    glm = price_for(GLM)
    assert ListPrice in type(glm).__mro__
    assert glm.usage_usd(1_000_000, 1_000_000) == pytest.approx(0.0356 + 0.0815)


def test_the_descriptor_fields_are_the_four_keys_of_the_descriptor_in_order():
    assert DESCRIPTOR_FIELDS == ("utility", "eiaid", "sector", "schedule")
    assert set(DESCRIPTOR_FIELDS) == Descriptor.__required_keys__
    d: Descriptor = {"utility": "U", "eiaid": 7, "sector": "Residential", "schedule": "R-1"}
    assert descriptor_values(d) == {"utility": "U", "eiaid": 7, "sector": "Residential", "schedule": "R-1"}
    with pytest.raises(KeyError):
        descriptor_values({"utility": "U", "eiaid": 7, "sector": "Residential"})
