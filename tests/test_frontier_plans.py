"""The frontier-model plans: the probe plan and the pre-stated rules it carries."""

from __future__ import annotations

import inspect

import pytest

from tariff_compiler.devrun import frontier_plans as fp
from tariff_compiler.llm import models
from tariff_compiler.llm.client import OpenRouterClient

SOL, GEMINI = "openai/gpt-6.2-sol", "google/gemini-4-neon"
OFF = {"enabled": False}
LOW = {"effort": "low"}


def _price(model: str, mandatory: bool = False) -> models.ModelPrice:
    return models.ModelPrice(model, "Vendor", "frontier", "ep", "Provider", 2.0, 10.0, reasoning_mandatory=mandatory)


def _entries(plan: dict, model: str) -> list[tuple]:
    return [(e["variant"], e["reasoning"], e["max_tokens"], e["temperature"], e["out"])
            for e in plan["probes"] if e["model"] == model]


def test_probe_plan_entries_follow_the_temperature_settings_and_batch_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = fp.build_probe_plan("split-sha")
    assert [e["model"] for e in plan["probes"]] == [SOL, SOL, GEMINI, GEMINI]
    assert _entries(plan, SOL) == [
        ("primary", OFF, 256, None, "runs/frontier-probes/openai-gpt-6.2-sol-primary.json"),
        ("fallback", LOW, 1024, None, "runs/frontier-probes/openai-gpt-6.2-sol-fallback.json")]
    assert _entries(plan, GEMINI) == [
        ("primary", OFF, 256, 0.0, "runs/frontier-probes/google-gemini-4-neon-primary.json"),
        ("fallback", LOW, 1024, 0.0, "runs/frontier-probes/google-gemini-4-neon-fallback.json")]
    assert plan["split_sha256"] == "split-sha" and plan["experiment"] == "frontier_models"
    assert all(plan[k] == v for k, v in fp.RULES.items())

    # Gemini's listing marks reasoning mandatory and Sol's :batch id is on the roster.
    monkeypatch.setitem(models.ROSTER, GEMINI, _price(GEMINI, mandatory=True))
    monkeypatch.setitem(models.ROSTER, SOL + ":batch", _price(SOL + ":batch"))
    plan = fp.build_probe_plan("split-sha")
    assert _entries(plan, GEMINI) == [
        ("primary", LOW, 1024, 0.0, "runs/frontier-probes/google-gemini-4-neon-primary.json")]
    assert plan["settings"][GEMINI]["primary"] == {"reasoning": LOW, "max_tokens": 8192}
    assert _entries(plan, SOL + ":batch") == [
        ("primary", OFF, 256, None, "runs/frontier-probes/openai-gpt-6.2-sol-batch-primary.json"),
        ("fallback", LOW, 1024, None, "runs/frontier-probes/openai-gpt-6.2-sol-batch-fallback.json")]
    assert plan["settings"][SOL]["batch_id"] == SOL + ":batch" and plan["settings"][GEMINI]["batch_id"] is None
    assert not any(e["model"] == GEMINI + ":batch" for e in plan["probes"])


def test_batch_latency_limit_is_a_fifth_of_the_runners_deadline() -> None:
    default = inspect.signature(OpenRouterClient.__init__).parameters["timeout"].default
    assert default == fp.RUNNER_DEADLINE_S
    assert default / 5 == fp.BATCH_LATENCY_LIMIT_S


@pytest.mark.parametrize(("out", "passes"), [
    ({"ok": True, "problems": []}, True),
    ({"ok": False, "problems": ["prompt_tokens_over_estimate:63>31"]}, True),  # 32 over: the slack
    ({"ok": False, "problems": ["prompt_tokens_over_estimate:64>31"]}, False),
    ({"ok": False, "problems": ["prompt_tokens_over_estimate:40>31", "route:served_by=X"]}, False),
    ({"ok": False, "problems": ["call_failed:http_400: bad"]}, False),
])
def test_probe_passes_on_ok_or_an_estimate_overrun_within_the_slack(out: dict, passes: bool) -> None:
    assert fp.probe_passes(out) is passes
