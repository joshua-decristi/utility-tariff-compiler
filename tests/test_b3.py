"""B3 (spec §13.2, frontier single-shot + schema retry): the guard refuses its model (hillclimb §2.1), and the runner
is M3's runner on a B3 plan. Fake transport only; no plan is written or run against the network.
"""

from __future__ import annotations

import json

import pytest
from test_devrun import DS, GLM, GOOD_L1, SPLIT, Fake, _deps

from tariff_compiler.compiler.baselines import ClientSender, SliceGuard
from tariff_compiler.devrun import b3
from tariff_compiler.runs.preflight import RunRefused
from tariff_compiler.llm import ledger as ledger_mod
from tariff_compiler.llm import models
from tariff_compiler.llm.ledger import Ledger


def _b3_deps(tmp_path, transport, ledger=None):
    deps = _deps(tmp_path, transport, ledger=ledger)
    deps.plan = b3.build_plan(deps.plan, slice_usd=1.0)
    deps.out_dir = tmp_path / "runs" / "b3"
    return deps


def test_the_guard_refuses_the_frontier_model_before_anything_is_loaded_reserved_or_sent(tmp_path):
    t = Fake()
    deps = _b3_deps(tmp_path, t)
    assert (b3.FRONTIER, b3.FRONTIER_FALLBACK) == ("anthropic/claude-opus-5.5:batch", "anthropic/claude-opus-5.5")  # §14.2
    for model in b3.FRONTIER_MODELS:
        deps.plan = b3.build_plan(deps.plan, model=model, slice_usd=1.0)
        with pytest.raises(RunRefused) as e:
            b3.run_b3(deps)
        assert (e.value.reason, e.value.detail) == ("model_not_allowed", [model])
    assert t.calls == [] and deps.load_pages.calls == [] and deps.descriptor_of.calls == []
    assert not deps.out_dir.exists() and deps.client.ledger.open_reservations() == []
    # the sender the runner would use refuses it on its own too: nothing held, nothing sent
    guard = SliceGuard(1.0)
    a = ClientSender(deps.client, b3.EXPERIMENT, b3.FRONTIER, b3.SETTINGS, 0.0, 0, guard)([{"role": "user", "content": "x"}], 0)
    assert (a.status, a.error, guard.held_usd, t.calls) == ("refused", "ModelNotAllowed", 0.0, [])


def test_the_plan_is_at_most_five_dev_instances_in_sha256_label_order_with_the_pinned_prompt(tmp_path):
    deps = _deps(tmp_path, Fake())
    plan = b3.build_plan(deps.plan)
    assert [i["label"] for i in plan["instances"]] == ["L2", "L1"]  # sha256("L2") = "d763..." < sha256("L1") = "dffe..."
    assert (plan["baselines"], plan["max_schema_retries"], plan["models"]) == (["B3"], 1, {b3.FRONTIER: b3.SETTINGS})
    assert b3.validate_plan(plan, deps.root, SPLIT["sha256"]) == []
    bad = b3.build_plan(deps.plan, model=GLM) | {"experiment": "dev_runs"}
    assert b3.validate_plan(bad, deps.root, SPLIT["sha256"]) == ["experiment:dev_runs", "calls_not_one_frontier_single_shot"]
    many = b3.build_plan({**deps.plan, "instances": deps.plan["instances"] * 3}, n=6)
    assert b3.validate_plan(many, deps.root, SPLIT["sha256"]) == ["over_max_instances"]


def test_if_the_owner_allowed_the_model_the_runner_is_b2_on_it_through_the_guard(tmp_path, monkeypatch):
    """The path a future owner decision would open, on the fake transport: the frontier model added to the allow-list
    (spec §14.2 batch price $2.00 / $10.00 per M) and a b3 sub-budget set."""
    price = models.ModelPrice(b3.FRONTIER, "Anthropic", "frontier B3", "anthropic", "Anthropic", 2.00, 10.00)
    monkeypatch.setitem(models.ROSTER, b3.FRONTIER, price)
    monkeypatch.setattr(ledger_mod, "ALLOWED_MODELS", frozenset({GLM, DS, b3.FRONTIER}))
    led = Ledger(tmp_path / "ledger.sqlite")
    led.set_budget("dev_runs", 2.0)
    led.set_budget(b3.EXPERIMENT, 1.0)
    t = Fake()
    t.replies[b3.FRONTIER] = ["no JSON", GOOD_L1]
    deps = _b3_deps(tmp_path, t, led)
    out = b3.run_b3(deps)
    assert (out["jobs"], out["calls"], out["complete"]) == (2, 4, True)  # 2 instances x (single shot + 1 schema retry)
    assert {(b["model"], b["temperature"], b["max_tokens"], json.dumps(b["reasoning"])) for b in t.calls} == {
        (b3.FRONTIER, 0.0, 4096, '{"enabled": false}')}
    assert led.totals(b3.EXPERIMENT).committed_usd == pytest.approx(4 * (500 * 2.00 + 300 * 10.00) / 1e6)
    assert led.totals("dev_runs").committed_usd == 0
    rec = json.loads((deps.out_dir / "calls" / "L1" / "anthropic-s0.json").read_text())
    assert [a["parse_reason"] for a in rec["attempts"]] == ["no_json_object", "ok"]

