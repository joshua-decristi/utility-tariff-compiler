"""The reasoning-effort comparison's effort rule, listing exclusions, route and price table and probe plan, with
expected values worked by hand from the saved listing."""

from __future__ import annotations

import json

import pytest

from tariff_compiler import cli
from tariff_compiler.bench.plan import DEEPSEEK, GLM
from tariff_compiler.devrun import reasoning_plans as rp
from tariff_compiler.devrun.plan import QWEN
from tariff_compiler.llm import client as client_mod
from tariff_compiler.llm import models
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.llm.ledger import Ledger
from tariff_compiler.obs import SpanWriter
from test_llm_guard import FakeTransport

OFF = {"reasoning": {"enabled": False}, "max_tokens": 4096}
LOW = {"reasoning": {"effort": "low"}, "max_tokens": 16384}


@pytest.mark.parametrize(("supported", "committed", "first", "fallback"), [
    (("max", "high", "low"), OFF, "high", "low"),
    (("max", "high", "low"), LOW, "high", None),
    (None, OFF, "high", "medium"),
    ((), OFF, "high", "medium"),
    (("low", "medium"), OFF, "medium", "low"),
    (("max", "low"), OFF, "max", "low"),  # the highest named
    (("max",), OFF, "max", None),
    (("low",), OFF, "low", None),
    (("low",), LOW, None, None),  # nothing above the committed setting
    (("none", "low"), OFF, "low", None),  # a name outside the ranking is ignored
])
def test_the_effort_and_its_fallback(supported, committed, first, fallback) -> None:
    assert rp.effort_for(supported, committed) == first
    assert rp.fallback_effort(supported, committed) == fallback


def test_the_constants_follow_the_saved_listing() -> None:
    """The 2026-12-08T12:14Z listing: GLM (committed low; max, high, low), DeepSeek (committed off; max, high, low,
    none), Qwen (committed off; no efforts named)."""
    assert rp.EFFORT == {GLM: "high", DEEPSEEK: "high", QWEN: "high"}
    assert rp.FALLBACK_EFFORT == {GLM: None, DEEPSEEK: "low", QWEN: "medium"}
    # 267,687 x 0.5605 = 150,038.56 -> 150,039; + 2 x 32,768 + 1,101
    assert rp.context_need(GLM, "long") == 216_676
    for m in rp.MODELS:
        assert rp.listing_exclusion(m) == []
        assert rp.LISTING[m]["endpoint"] == rp.price_of(m).endpoint
        assert all(rp.cell_exclusion(m, g) is None for g in ("short", "long"))
    assert rp.LISTING[DEEPSEEK]["endpoint"] == models.ROSTER[DEEPSEEK].endpoint and DEEPSEEK not in rp.OVERRIDES


def test_the_override_prices_are_the_higher_of_the_pin_and_the_listing() -> None:
    """GLM: in max(0.0356, 0.0399), out max(0.0815, 0.0784). Qwen on alibaba: in max(0.15, prompt 0.113, cache write
    0.177), out max(0.47, 0.382). The roster is untouched."""
    glm, qwen = rp.OVERRIDES[GLM], rp.OVERRIDES[QWEN]
    assert (glm.endpoint, glm.usd_per_m_in, glm.usd_per_m_out, glm.listed_prompt_per_m) == \
        ("relace/fp4", 0.0399, 0.0815, 0.0399)
    assert (qwen.endpoint, qwen.provider_name, qwen.usd_per_m_in, qwen.usd_per_m_out, qwen.listed_prompt_per_m) == \
        ("alibaba", "Alibaba", 0.177, 0.47, 0.113)
    assert qwen.route() == {"order": ["alibaba"], "allow_fallbacks": False}
    assert (models.ROSTER[GLM].usd_per_m_in, models.ROSTER[QWEN].endpoint) == (0.0356, "alibaba/us-east-1")
    # without the table the listing leaves both out
    assert rp.listing_exclusion(GLM, {}) == ["price_above_roster"]
    assert rp.listing_exclusion(QWEN, {}) == ["endpoint_not_listed", "cache_write_price_above_input"]


def test_a_plan_sends_at_its_price_table_only_when_it_is_the_rules() -> None:
    plan = rp.build_probe_plan("split-sha")
    assert rp.plan_prices(plan) == rp.OVERRIDES
    assert rp.plan_prices({"experiment": "frontier_models"}) == {}
    for edit in ({"price_overrides": {**plan["price_overrides"], QWEN: {**plan["price_overrides"][QWEN],
                                                                         "usd_per_m_in": 0.15}}},
                 {"experiment": "frontier_models"}):
        with pytest.raises(rp.RunRefused) as e:
            rp.plan_prices(plan | edit)
        assert e.value.reason == "price_overrides_not_the_rule's"


def _probes(plan: dict) -> list[tuple]:
    return [(e["model"], e["variant"], e["reasoning"], e["max_tokens"], e["temperature"], e["out"])
            for e in plan["probes"]]


def test_the_probe_plan_sends_the_runs_settings_and_leaves_out_what_the_listing_rules_out(monkeypatch) -> None:
    plan = rp.build_probe_plan("split-sha")
    assert _probes(plan) == [
        (GLM, "primary", {"effort": "high"}, 32768, 0.0, "runs/reasoning-high-probes/z-ai-glm-5.3-flash-primary.json"),
        (DEEPSEEK, "primary", {"effort": "high"}, 32768, 0.0,
         "runs/reasoning-high-probes/deepseek-deepseek-v4.1-flash-primary.json"),
        (DEEPSEEK, "fallback", {"effort": "low"}, 32768, 0.0,
         "runs/reasoning-high-probes/deepseek-deepseek-v4.1-flash-fallback.json"),
        (QWEN, "primary", {"effort": "high"}, 32768, 0.0,
         "runs/reasoning-high-probes/qwen-qwen3.8-flash-primary.json"),
        (QWEN, "fallback", {"effort": "medium"}, 32768, 0.0,
         "runs/reasoning-high-probes/qwen-qwen3.8-flash-fallback.json")]
    assert all(plan[k] == v for k, v in rp.RULES.items())
    assert (plan["experiment"], plan["split_sha256"], plan["listing"]) == ("reasoning_high", "split-sha", rp.LISTING)
    assert plan["price_overrides"][QWEN]["route"] == {"order": ["alibaba"], "allow_fallbacks": False}
    assert plan["settings"][GLM] == {"committed": LOW,
                                     "primary": {"reasoning": {"effort": "high"}, "max_tokens": 32768},
                                     "fallback": None, "effort": "high", "fallback_effort": None}
    assert (plan["not_run"], plan["cell_exclusions"]) == ({}, {})
    assert plan["context_need"][GLM]["long"] == 216_676
    assert json.dumps(plan)  # writable as it stands

    def excluded(model: str, **listing) -> dict:
        with monkeypatch.context() as mp:
            mp.setitem(rp.LISTING, model, rp.LISTING[model] | listing)
            p = rp.build_probe_plan("split-sha")
        return {"not_run": p["not_run"], "cells": p["cell_exclusions"], "models": [e["model"] for e in p["probes"]]}

    every = [GLM, DEEPSEEK, DEEPSEEK, QWEN, QWEN]
    assert excluded(QWEN, endpoint_lists_reasoning=False) == {
        "not_run": {QWEN: ["endpoint_lists_no_reasoning"]}, "cells": {}, "models": every[:3]}
    assert excluded(QWEN, max_completion_tokens=16384, cache_write_per_m=0.2)["not_run"] == {
        QWEN: ["max_completion_below_32768", "cache_write_price_above_input"]}
    assert excluded(GLM, usd_per_m_in=0.04) == {  # above the price the plans use (0.0399)
        "not_run": {GLM: ["price_above_roster"]}, "cells": {}, "models": every[1:]}
    assert excluded(GLM, usd_per_m_out=0.0815)["not_run"] == {}  # exactly the price used
    assert excluded(DEEPSEEK, usd_per_request=0.001, internal_reasoning_per_m=0.6)["not_run"] == {
        DEEPSEEK: ["per_request_price", "internal_reasoning_price_above_completion"]}
    assert excluded(GLM, context_length=202_000) == {
        "not_run": {}, "cells": {GLM: {"long": "context_below_need"}}, "models": every}
    assert excluded(GLM, context_length=216_676)["cells"] == {}  # exactly the need
    assert excluded(GLM, supported_efforts=["low"])["not_run"] == {GLM: ["no_effort_above_committed"]}

    # a plan without the table for GLM: the listing's prompt price is above the roster's
    monkeypatch.delitem(rp.OVERRIDES, GLM)
    p = rp.build_probe_plan("split-sha")
    assert p["not_run"] == {GLM: ["price_above_roster"]} and GLM not in p["price_overrides"]
    assert [e["model"] for e in p["probes"]] == every[1:]


def _client(tmp_path, transport, prices=None) -> client_mod.OpenRouterClient:
    return client_mod.OpenRouterClient(ledger=Ledger(tmp_path / "ledger.sqlite"),
                                       cache=ResponseCache(tmp_path / "cache.sqlite"),
                                       spans=SpanWriter(tmp_path / "spans.jsonl"), transport=transport, prices=prices)


def test_the_probe_command_sends_qwen_on_the_tables_route_and_prices(tmp_path, monkeypatch, capsys) -> None:
    plan = rp.build_probe_plan("split-sha")
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    t = FakeTransport({"prompt_tokens": 20, "completion_tokens": 300, "cost": 1e-5}, provider="Alibaba")
    monkeypatch.setattr(client_mod, "default_client", lambda prices=None: _client(tmp_path, t, prices))
    out = tmp_path / "rec.json"
    cli.main(["probe", "--model", QWEN, "--plan", str(path), "--experiment", "spike", "--out", str(out)])
    ((_, body),) = t.calls
    assert body["provider"] == {"order": ["alibaba"], "allow_fallbacks": False}
    assert (body["reasoning"], body["max_tokens"], body["temperature"]) == ({"effort": "high"}, 32768, 0.0)
    rec = json.loads(out.read_text())
    assert rec["ok"] is True and (rec["pinned_endpoint"], rec["price_in_per_m"], rec["price_out_per_m"]) == \
        ("alibaba", 0.113, 0.47)
    # est 31 tokens at 0.177 + 32,768 at 0.47; usage 20 at 0.177 + 300 at 0.47
    assert rec["reserved_worst_case_usd"] == pytest.approx((31 * 0.177 + 32768 * 0.47) / 1e6)
    assert rec["list_price_cost_usd"] == pytest.approx((20 * 0.177 + 300 * 0.47) / 1e6)

    # a plan whose table is not the rule's sends nothing
    plan["price_overrides"][QWEN]["route"] = {"order": ["alibaba/us-east-1"], "allow_fallbacks": False}
    path.write_text(json.dumps(plan))
    capsys.readouterr()
    with pytest.raises(SystemExit) as e:
        cli.main(["probe", "--model", QWEN, "--plan", str(path), "--experiment", "spike"])
    assert e.value.code == 2 and json.loads(capsys.readouterr().err)["refused"] == "price_overrides_not_the_rule's"
    assert len(t.calls) == 1


def test_a_client_without_the_table_keeps_the_roster_route(tmp_path) -> None:
    t = FakeTransport({"prompt_tokens": 20, "completion_tokens": 5, "cost": 1e-6}, provider="Alibaba")
    _client(tmp_path, t).chat(experiment="spike", model=QWEN, messages=[{"role": "user", "content": "x"}],
                              max_tokens=16)
    assert t.calls[0][1]["provider"] == {"order": ["alibaba/us-east-1"], "allow_fallbacks": False}
    with pytest.raises(ValueError):
        _client(tmp_path, t, {GLM: rp.OVERRIDES[QWEN]})
