"""The error breakdown on the synthetic loop world of tests/test_loop_runs.py (fake transport, invented documents and
GT): which outputs are wrong, their reason codes, the verifier layers that fired, what the committed result lists
and withholds, and the model-read queue. Expected values are derived by hand from that world's script:

- L1 (utility 1, GT energy 0.10 $/kWh + $10/month): GLM's B1 = B2 = BAD_L1 prices energy at 0.12 $/kWh. Same
  single period, 20% off (not a unit factor): wrong_value. The bills differ on the panel (730 kWh x $0.02) and on
  every hour probe (an added kWh costs 0.12 vs 0.10). V2 fails (the quote prints 10.0¢) and two-family V4 > 0
  (DeepSeek is right). The printed numbers ($10.00, 10.0¢) cannot explain +$0.02: no convention mismatch.
- L2 (utility 2, GT 0.09 $/kWh, no fixed charge): DeepSeek's B1 = B2 = WRONG_L2 (0.12 $/kWh, quoting 9.0¢) and
  B2-n's selected GLM sample 1 (the same reply at temperature 0.7) are wrong the same way: wrong_value and V2.
  DeepSeek's V4 is > 0 (GLM's B2 is right), but B2-n's GLM output agrees with DeepSeek's equally wrong reply: V4 = 0.
"""

from __future__ import annotations

import json

import tariff_compiler.devrun.plan as plan_mod
from tariff_compiler import holdout
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.devrun import m4score
from tariff_compiler.devrun.run import run_b2n, run_dev, run_loop
from tariff_compiler.diagnosis import breakdown, misses, outputs
from tariff_compiler.engine.engine import BillEngine
from test_devrun import GT, PAGES, ROWS, desc
from test_loop_runs import Chain, _panel, _sources, _world

GLM, DS = "z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash"


def test_wrong_outputs_get_hand_derived_codes_and_layers_and_holdout_items_are_counted_not_listed(tmp_path):
    t = Chain()
    m3, m3deps, plan, deps = _world(tmp_path, t)
    run_dev(m3deps, workers=1)
    run_loop(deps, workers=1)
    (deps.out_dir / "derivation.json").write_text(json.dumps({"n": 3}))
    run_b2n(deps, workers=1)
    template = prompt_mod.load_template(deps.root / plan["prompt"]["path"])
    insts = m4score.build_insts(plan, template, gt_for=GT.__getitem__, pages_for=PAGES.__getitem__,
                                panel_for=lambda s: _panel(tmp_path), meta_for=deps.meta_of,
                                eia_price_for=lambda u, s: None,
                                descriptor_for=lambda lab: desc(next(r for r in ROWS if r["label"] == lab)))
    lp, dp = plan_mod.LoopPlan.from_json(plan), plan_mod.DevPlan.from_json(m3)
    rows = []
    with BillEngine(cache_path=tmp_path / "bills.sqlite", workers=1) as engine:
        src = _sources(deps, m3deps, True)
        for i in insts:
            io = m4score.score_instance_outputs(i, src, lp, dp, template, engine, r_max=1, n=3, tau=None)
            assert io.item == m4score.score_instance(i, src, lp, dp, template, engine, r_max=1, n=3, tau=None)
            rows += breakdown.diagnose(i, io, engine)
    assert len(rows) == 14  # 2 instances x 7 configurations, all scored
    wrong = {(r["label"], r["config"]): r for r in rows if r["status"] != "correct"}
    assert set(wrong) == {("L1", f"B1|{GLM}"), ("L1", f"B2|{GLM}"), ("L2", f"B1|{DS}"), ("L2", f"B2|{DS}"),
                          ("L2", "B2-n")}
    for r in wrong.values():
        assert (r["codes"], r["primary"], r["basis"], r["families"]) == (
            ["wrong_value"], "wrong_value", "program", ["panel", "hour"])
        assert r["layers"] == (["v2"] if r["config"] == "B2-n" else ["v2", "v4"])
    assert wrong[("L1", f"B1|{GLM}")]["run"] == "m3-dev" and wrong[("L2", "B2-n")]["run"] == "m4-dev"
    assert all(r["codes"] == [] and r["primary"] is None for r in rows if r["status"] == "correct")
    # V2 failed on every wrong output: no V2 miss. B2-n's V4 is 0 against DeepSeek's equally wrong reply: a V4 miss
    # where both families agree on the same wrong answer
    assert all(r["v2_miss"] is None for r in rows)
    assert {k: r["v4_miss"] for k, r in wrong.items() if r["v4_miss"]} == {
        ("L2", "B2-n"): {"class": "behaves_as_pinned", "detail": "families_agree_on_wrong"}}
    assert all(r["v4_miss"] is None for r in rows if r["status"] == "correct")
    assert wrong[("L1", f"B1|{GLM}")]["cache_key"] == wrong[("L1", f"B2|{GLM}")]["cache_key"]  # no retry: one reply

    no_lock = holdout.Lock(frozenset(), False)
    s = breakdown.summarize(rows, no_lock, {"m3-dev": "c0ffee"})
    assert (s["outputs_scored"], s["wrong"]["k"], s["wrong"]["n"], s["holdout_withheld"]) == (14, 5, 14, 0)
    assert s["by_primary"] == {"wrong_value": {"k": 5, "n": 5, "rate": 1.0, "wilson95": [0.5655, 1.0]}}  # Wilson 5/5
    assert s["by_primary_model"] == {"wrong_value": {DS: 2, GLM: 3}}
    assert s["by_primary_layers"] == {"wrong_value": {"v2": 1, "v2+v4": 4}} and s["no_layer_fired"]["k"] == 0
    assert s["by_config"]["loop"]["wrong"]["k"] == 0 and s["by_config"][f"B2|{DS}"]["wrong"]["k"] == 1
    # one queue entry per distinct reply: B1 and B2 share theirs; B2-n's sample 1 is another reply
    assert s["model_read_queue"] == [
        {"run": "m3-dev", "label": "L1", "config": f"B1|{GLM}", "same_output_as": [f"B2|{GLM}"]},
        {"run": "m3-dev", "label": "L2", "config": f"B1|{DS}", "same_output_as": [f"B2|{DS}"]},
        {"run": "m4-dev", "label": "L2", "config": "B2-n", "same_output_as": []}]
    # utility 2 held out: its three wrong outputs are counted, never listed or queued
    locked = breakdown.summarize(rows, holdout.Lock(frozenset({"2"}), True), {})
    assert locked["wrong"]["k"] == 5 and locked["holdout_withheld"] == 3
    assert {i["label"] for i in locked["items"]} == {"L1"} and [q["label"] for q in locked["model_read_queue"]] == ["L1"]
    assert '"L2"' not in json.dumps(locked)
    m = misses.summarize(rows, no_lock)
    assert (m["incorrect_outputs"], m["v2"]["misses"], m["v4"]["misses"]) == (5, 0, 1)
    assert m["v4"]["by_class"] == {"behaves_as_pinned": {"k": 1, "n": 1, "rate": 1.0, "wilson95": [0.2065, 1.0]}}
    assert m["v4"]["items"] == [{"label": "L2", "config": "B2-n", "class": "behaves_as_pinned",
                                 "detail": "families_agree_on_wrong"}]
    assert misses.summarize(rows, holdout.Lock(frozenset({"2"}), True))["v4"]["items"] == []
    # the saved-output index round-trips one row with its reply read back from the cache
    outputs.write(rows, tmp_path / "items.jsonl")
    shown = outputs.load("m3-dev", "L1", f"B2|{GLM}", index=tmp_path / "items.jsonl", cache=deps.client.cache)
    assert shown.head["primary"] == "wrong_value" and shown.findings["layers"] == ["v2", "v4"] and "0.12" in shown.text
    assert outputs.load("m3-dev", "L1", "loop", index=tmp_path / "items.jsonl", cache=deps.client.cache) is None
