"""The loop dev runs (repair loop and B2-n) end to end on synthetic data and a fake transport: the plan and its worst
cases, the loop and B2-n runners (once, dev only, through the guard and the cache), the pre-registered R_max / n / tau
rules, and the $0 scorer that replays every configuration from the cache.

Synthetic world (shared with tests/test_devrun.py): utilities 1 and 2 are dev, 3 is test; L1 and L2 are the plan's
instances. The fake transport answers by (model, temperature, document, previous reply):
- L1: GLM's first reply prices energy at 0.12 $/kWh quoting "10.0¢" (V2 value_not_in_quote; wrong vs GT 0.10);
  after the V2 feedback GLM answers the right program. DeepSeek is right first time. At temperature 0.7 GLM is right.
- L2: GLM is right first time (9.0 ¢/kWh); DeepSeek and GLM at 0.7 say 0.12 $/kWh (wrong).
Expected outcomes follow from the loop's rules applied to that script by hand (see each assertion).
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

import tariff_compiler.devrun.commands as _rn_0
import tariff_compiler.devrun.plan as _rn_1
from tariff_compiler import holdout, paths, viewer
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.devrun import m4score
from tariff_compiler.devrun import plan as m3plan_mod
from tariff_compiler.devrun import plan as m4plan
from tariff_compiler.devrun.run import RunDeps as DevDeps
from tariff_compiler.devrun.run import RunDeps as M4Deps
from tariff_compiler.devrun.run import run_b2n, run_dev, run_loop
from tariff_compiler.devrun.wiring import load_records
from tariff_compiler.engine.contract import Profile
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.ledger import Ledger
from tariff_compiler.runs.preflight import RunRefused
from tariff_compiler.spike.run import load_bench
from test_devrun import GOOD_L1, GT, PAGES, ROWS, SPLIT, WRONG_L2, Spy, _client, _root, _write_bench, desc, reply

GLM, DS = "z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash"
BAD_L1 = reply(0.12, "$/kWh")  # quotes "Energy Charge: 10.0¢ per kWh": V2 value_not_in_quote
GOOD_L2 = reply(9.0, "¢/kWh", ("Energy 9.0¢ per kWh", 1), fixed=False)
TABLE = {(GLM, 0.0, "d1", None): BAD_L1, (GLM, 0.0, "d1", BAD_L1): GOOD_L1, (GLM, 0.0, "d2", None): GOOD_L2,
         (DS, 0.0, "d1", None): GOOD_L1, (DS, 0.0, "d2", None): WRONG_L2,
         (GLM, 0.7, "d1", None): GOOD_L1, (GLM, 0.7, "d2", None): WRONG_L2}
CALL_USD = {GLM: (500 * 0.0356 + 300 * 0.0815) / 1e6, DS: (500 * 0.051 + 300 * 0.567) / 1e6}


class Chain:
    def __init__(self, table=TABLE, fail=False, prompt_per_message=None):
        self.table, self.calls, self.fail, self.ppm = table, [], fail, prompt_per_message

    def post_json(self, url, body, timeout):
        self.calls.append(body)
        if self.fail:
            return 503, {"error": {"code": 503, "message": "upstream unavailable"}}
        user = body["messages"][1]["content"]
        doc = "d1" if "Customer Charge" in user else "d2"
        prev = next((m["content"] for m in reversed(body["messages"]) if m["role"] == "assistant"), None)
        r = self.table.get((body["model"], body["temperature"], doc, prev), "no JSON")
        return 200, {"choices": [{"message": {"content": r}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": self.ppm * len(body["messages"]) if self.ppm else 500,
                               "completion_tokens": 300}, "provider": "Relace"}


def _world(tmp_path, transport, *, ledger=None, rows=ROWS, split=SPLIT):
    """Baselines plan + baselines run (fake) in a synthetic root, then the loop plan and deps sharing one client and
    cache."""
    root = _root(tmp_path)
    plan_rows = [r for r in ROWS if r["label"] in ("L1", "L2")]
    m3 = m3plan_mod.build_plan(plan_rows, SPLIT, viewer.Index.build(SPLIT, plan_rows), root=root, descriptor_of=desc,
                               eia861_zip_sha256=None)
    (root / m4plan.PLAN_FILE).write_text(json.dumps(m3, indent=2) + "\n")
    _write_bench(root, split, rows)
    b = load_bench(root)
    by = {r["label"]: r for r in rows}
    client = _client(tmp_path, transport, ledger)
    meta = Spy(lambda lab: Meta(utility_eia_id=by[lab]["eiaid"], schedule_code=by[lab]["name"].lower()))
    m3deps = DevDeps(plan=m3, split=b.split, index=b.index, bench_sha256=b.sha256, descriptor_of=lambda lab: desc(by[lab]),
                     meta_of=meta, load_pages=PAGES.__getitem__, client=client, commit=lambda: ("c0ffee", False),
                     out_dir=tmp_path / "runs" / "m3-dev", root=root)
    plan = m4plan.build_loop_plan(m3, root)
    deps = M4Deps(plan=plan, split=b.split, index=b.index, bench_sha256=b.sha256, descriptor_of=Spy(lambda lab: desc(by[lab])),
                  meta_of=meta, load_pages=Spy(PAGES.__getitem__), client=client, commit=lambda: ("c0ffee", False),
                  out_dir=tmp_path / "runs" / "m4-dev", root=root)
    return m3, m3deps, plan, deps


def _panel(tmp_path):
    d = tmp_path / "panel"
    d.mkdir(exist_ok=True)
    np.save(d / "c.npy", np.full(8760, 1.0))
    return [Profile("c", str(d / "c.npy"), np.full(8760, 1.0))]


def _sources(deps, m3deps, with_b2n):
    cache = deps.client.cache
    m3recs, _ = load_records(m3deps.out_dir, cache)
    loop = {p.parent.name: json.loads(p.read_text()) for p in (deps.out_dir / "loop" / "calls").glob("*/loop.json")}
    b2n = {}
    if with_b2n:
        recs, _ = load_records(deps.out_dir / "b2n", cache)
        b2n = {(r["label"], r["sample_index"]): r for r in recs}
    return m4score.Sources(cache, {(r["label"], r["model"]): r for r in m3recs}, loop, b2n)


def test_plan_worst_cases_from_the_listed_price_and_the_rules():
    m3 = {"split_sha256": "S", "prompt": {"path": m3plan_mod.PROMPT_PATH, "sha256": "x", "retry_overhead_tokens_est": 300},
          "instances": [{"label": "L1", "eiaid": 1, "doc_sha256": "d1", "complexity": "flat", "approx_tokens": 10,
                         "n_pages": 1, "prompt_tokens_est": 1000}]}
    plan = m4plan.build_loop_plan(m3)
    first = (1000 * 0.0356 + 16384 * 0.0815) / 1e6  # GLM, max_tokens 16384 (amendment 1)
    retry = ((1000 + 2 * 16384 + 300) * 0.0356 + 16384 * 0.0815) / 1e6
    assert plan["loop"]["worst_case_usd"] == pytest.approx(first + 3 * retry, abs=1e-6)
    assert plan["instances"][0]["loop_worst_usd"] == pytest.approx(first + 3 * retry, abs=1e-9)
    assert plan["b2n"]["worst_case_usd_by_n"] == {"3": pytest.approx(2 * (first + retry), abs=1e-6)}  # samples 1, 2
    assert plan["combined_worst_case_usd"] == pytest.approx(first + 3 * retry + 2 * (first + retry), abs=1e-6)
    # R_max: most correct, tie -> smaller; n: smallest odd >= 3 covering the loop's $; tau: smallest reaching 80%
    assert m4plan.choose_r_max({1: 40, 2: 44, 3: 44}) == 2
    assert m4plan.derive_n(loop_mean_usd=0.0009, b2_mean_usd=0.0003) == 3
    assert m4plan.derive_n(loop_mean_usd=0.00091, b2_mean_usd=0.0003) == 5
    assert m4plan.derive_n(loop_mean_usd=1.0, b2_mean_usd=0.0, limit=9) is None
    cov = {0: 0.5, 1: 0.7, 2: 0.8, 3: 0.85, 5: 0.9, 10: 0.9, None: 0.95}
    assert m4plan.choose_tau(cov) == 2
    assert m4plan.choose_tau(cov | {None: 0.6, 10: 0.6, 5: 0.6, 3: 0.6, 2: 0.6, 1: 0.55}) == 2  # target = coverage(None)


def test_committed_loop_plan_is_valid_and_rebuilds_from_the_baselines_plan():
    plan = json.loads(m4plan.LOOP_PLAN_PATH.read_text())
    bench = load_bench(paths.ROOT)
    assert m4plan.validate_loop_plan(plan, paths.ROOT, bench.split["sha256"]) == []
    m3 = json.loads((paths.ROOT / m4plan.PLAN_FILE).read_text())
    assert plan == m4plan.build_loop_plan(m3)
    assert plan["loop"]["worst_case_usd"] <= plan["loop"]["slice_usd"] == 0.75
    assert plan["b2n"]["worst_case_usd"] <= plan["b2n"]["slice_usd"] == 0.70
    assert plan["combined_worst_case_usd"] <= plan["combined_limit_usd"] == 1.50
    assert len(plan["instances"]) == 74 and set(plan["procedures"]) >= {"r_max", "n", "tau_v4"}


def test_plan_validation_catches_changes(tmp_path):
    _, _, plan, deps = _world(tmp_path, Chain())
    cases = [(lambda p: p["loop"].update(r_max_run=4), ["loop_mismatch"]),
             (lambda p: p["b2n"].update(slice_usd=0.80), ["b2n_mismatch", "slices_over_combined_limit"]),
             (lambda p: p.update(settings={"reasoning": {"enabled": False}, "max_tokens": 4096}), ["model_or_settings_changed"]),
             (lambda p: p["instances"].pop(), ["instances_not_m3", "instances_mismatch"]),
             (lambda p: p.update(experiment="spike"), ["experiment:spike"]),
             (lambda p: p["procedures"].pop("full_system"), ["procedures_mismatch"])]
    for change, want in cases:
        p = copy.deepcopy(plan)
        change(p)
        assert m4plan.validate_loop_plan(p, deps.root, SPLIT["sha256"]) == want
    (deps.root / m4plan.PLAN_FILE).write_text((deps.root / m4plan.PLAN_FILE).read_text() + " ")
    assert m4plan.validate_loop_plan(plan, deps.root, SPLIT["sha256"]) == ["m3_plan_changed"]


def test_loop_and_b2n_runs_then_the_derivation_and_the_zero_dollar_scorer(tmp_path):
    t = Chain()
    m3, m3deps, plan, deps = _world(tmp_path, t)
    run_dev(m3deps, workers=1)
    assert len(t.calls) == 4  # baselines run: GLM + DeepSeek on L1, L2, all V0/V1-clean

    out = run_loop(deps, workers=1)
    # attempt 0 replays the baselines run's GLM call; only L1's V2 repair is sent
    assert (out["complete"], out["calls"], out["cached_calls"], len(t.calls)) == (True, 3, 2, 5)
    assert t.calls[4]["messages"][2]["content"] == BAD_L1
    assert "provenance (V2): value_not_in_quote at /energy/0/tiers/0/prices/0 (value 0.12 $/kWh; cited page 2)" \
        in t.calls[4]["messages"][3]["content"]
    assert out["decisions"] == {"accept:clean": 2} and out["repairs"] == {"0": 1, "1": 1}
    assert deps.client.ledger.totals("dev_runs").committed_usd == pytest.approx(5 * CALL_USD[GLM] - 2 * CALL_USD[GLM]
                                                                                 + 2 * CALL_USD[DS])
    rec = json.loads((deps.out_dir / "loop" / "calls" / "L1" / "loop.json").read_text())
    assert [x["reason"] for x in rec["outcome"]["transitions"]] == ["reply", "v2_failures", "feedback", "reply", "clean"]
    with pytest.raises(RunRefused) as e:
        run_loop(deps)
    assert e.value.reason == "already_run"
    spans = [json.loads(x) for x in (tmp_path / "spans.jsonl").read_text().splitlines()]
    assert sum(s["kind"] == "transition" for s in spans) == 5 + 2 and sum(s["kind"] == "prompt_instruction_hits" for s in spans) >= 2

    # derivation ($0): R_max 1 = 2 = 3 correct (L1 fixed by the first repair): tie -> 1. Loop mean $ = 1.5 GLM calls,
    # GLM B2 mean $ = 1 call: n = 3 (3 x 1 >= 1.5).
    insts_args = dict(gt_for=GT.__getitem__, pages_for=PAGES.__getitem__, panel_for=lambda s: _panel(tmp_path),
                      meta_for=deps.meta_of, eia_price_for=lambda u, s: None, descriptor_for=lambda lab: desc(
                          next(r for r in ROWS if r["label"] == lab)))
    template = prompt_mod.load_template(deps.root / plan["prompt"]["path"])
    insts = m4score.build_insts(plan, template, **insts_args)
    with BillEngine(cache_path=tmp_path / "bills.sqlite", workers=1) as engine:
        src = _sources(deps, m3deps, False)
        der = m4score.derive(_rn_1.LoopPlan.from_json(plan), insts, src, template, engine)
    assert der["correct_by_r"] == {"1": 2, "2": 2, "3": 2} and der["r_max"] == 1
    assert der["loop_mean_usd"] == pytest.approx(1.5 * CALL_USD[GLM]) and der["b2_glm_mean_usd"] == pytest.approx(CALL_USD[GLM])
    assert (der["n"], der["b2n_runnable"], der["replay_differs_from_run"]) == (3, True, [])
    assert sum(der["cache_misses"].values()) == 0
    # the R_max = R_MAX_RUN replay must retrace the paid run: a record whose path differs is listed
    rec_path = deps.out_dir / "loop" / "calls" / "L1" / "loop.json"
    saved = rec_path.read_text()
    rec = json.loads(saved)
    rec["outcome"]["transitions"] = rec["outcome"]["transitions"][:1] + rec["outcome"]["transitions"][-1:]  # no repair
    rec_path.write_text(json.dumps(rec))
    with BillEngine(cache_path=tmp_path / "bills.sqlite", workers=1) as engine:
        assert m4score.derive(_rn_1.LoopPlan.from_json(plan), insts, _sources(deps, m3deps, False), template, engine)["replay_differs_from_run"] == ["L1"]
    rec_path.write_text(saved)

    with pytest.raises(RunRefused) as e:
        run_b2n(deps)
    assert e.value.reason == "no_derivation" and len(t.calls) == 5
    (deps.out_dir / "derivation.json").write_text(json.dumps(der | {"n": 5}))
    with pytest.raises(RunRefused) as e:
        run_b2n(deps)
    assert (e.value.reason, e.value.detail) == ("n_over_plan_max", {"n": 5, "n_max": 3})
    (deps.out_dir / "derivation.json").write_text(json.dumps(der))
    out = run_b2n(deps, workers=1)
    assert (out["complete"], out["n"], len(t.calls)) == (True, 3, 9)  # samples 1, 2 on two instances
    assert {(b["temperature"], b["model"]) for b in t.calls[5:]} == {(0.7, GLM)}

    with BillEngine(cache_path=tmp_path / "bills.sqlite", workers=1) as engine:
        src = _sources(deps, m3deps, True)
        tau = m4score.choose_tau(_rn_1.LoopPlan.from_json(plan), _rn_1.DevPlan.from_json(m3), insts, src, template, engine, der["r_max"])
        items = [m4score.score_instance(i, src, _rn_1.LoopPlan.from_json(plan), _rn_1.DevPlan.from_json(m3), template, engine, r_max=1, n=3, tau=tau["tau_v4"]) for i in insts]
    assert sum(src.misses.values()) == 0
    # full system: both reach Select; L1 agrees with DeepSeek (V4 0), L2 does not (0.09 vs 0.12 $/kWh: V4 > 10)
    assert tau["coverage_by_tau"]["0"] == 0.5 and tau["coverage_by_tau"]["None"] == 1.0 and tau["tau_v4"] is None
    rows = {(it["label"], r["config"]): r for it in items for r in it["rows"]}
    status = {k: r["status"] for k, r in rows.items()}
    assert status == {
        ("L1", f"B1|{GLM}"): "incorrect", ("L1", f"B1|{DS}"): "correct", ("L1", f"B2|{GLM}"): "incorrect",
        ("L1", f"B2|{DS}"): "correct", ("L1", "loop"): "correct", ("L1", "B2-n"): "correct", ("L1", "full_system"): "correct",
        ("L2", f"B1|{GLM}"): "correct", ("L2", f"B1|{DS}"): "incorrect", ("L2", f"B2|{GLM}"): "correct",
        ("L2", f"B2|{DS}"): "incorrect", ("L2", "loop"): "correct", ("L2", "B2-n"): "incorrect",
        ("L2", "full_system"): "correct"}
    # B2-n: L1 samples 1 and 2 (right) outvote sample 0; L2 samples 1 and 2 (wrong) outvote the right sample 0
    assert (rows[("L1", "B2-n")]["b2n_selected"], rows[("L1", "B2-n")]["b2n_selection"]) == ("s1", "majority")
    assert rows[("L2", "B2-n")]["b2n_selected"] == "s1" and rows[("L2", "B2-n")]["usd"] == pytest.approx(3 * CALL_USD[GLM])
    # two-family V4: 0 where the item agrees with the other family's baseline B2, a finite count of units where it
    # does not
    assert rows[("L1", "loop")]["v4"] == 0 and rows[("L1", f"B2|{DS}")]["v4"] > 0 and rows[("L2", "loop")]["v4"] > 0
    assert rows[("L1", "loop")]["S"] == [0, 0, 0, 0] and rows[("L1", f"B2|{GLM}")]["S"][:2] == [0, 1]
    assert rows[("L1", f"B2|{GLM}")]["S_prime"] == [0, rows[("L1", f"B2|{GLM}")]["v4"], 0]
    assert rows[("L1", f"B2|{GLM}")]["v4_same_model_proxy"] > 0 and rows[("L2", f"B2|{GLM}")]["v4_same_model_proxy"] > 0
    assert rows[("L1", "loop")]["usd"] == pytest.approx(2 * CALL_USD[GLM])
    assert rows[("L1", "full_system")]["usd"] == pytest.approx(2 * CALL_USD[GLM] + CALL_USD[DS])
    assert (rows[("L2", "full_system")]["decision"], rows[("L2", "full_system")]["decision_reason"]) == ("accept", "v4_within_tau")

    s = m4score.summarize(items)["table"]
    half = {"k": 1, "n": 2, "rate": 0.5, "wilson95": [0.0945, 0.9055]}  # Wilson 1/2 by hand
    assert s["loop"]["correct_at_full_coverage"]["k"] == 2 and s["B2-n"]["correct_at_full_coverage"] == half
    assert s[f"B2|{GLM}"]["correct_at_full_coverage"] == half and s["loop"]["usd_per_instance"] == pytest.approx(1.5 * CALL_USD[GLM])
    # B2 GLM: the wrong item (L1) has S (0, 1, v4, 0) > the right item's (0, 0, v4', 0): AUROC 1.0; 80% coverage = both
    assert s[f"B2|{GLM}"]["auroc_S"] == {"auroc": 1.0, "items": 2, "errors": 1}
    assert s[f"B2|{GLM}"]["selective_at_80_S"]["coverage"] == 1.0
    assert s["full_system"]["accepted"]["coverage"]["k"] == 2
    assert (s["loop"]["replay_cache_miss"], s["full_system"]["replay_cache_miss"]) == (0, 0)
    assert "replay_cache_miss" not in s[f"B2|{GLM}"]  # not a replay through the orchestrator
    assert (tau["instances_in_coverage"], tau["replay_cache_miss"]) == (2, 0)
    text = m4score.render({"instances": 2, "utilities": 2, "table": s}, der, tau, {"runs": {}, "cache_misses": {}})
    assert "| Repair loop (GLM, H1) | 2 | 100.0% (2/2;" in text and "two-family V4" in text and "Energy" not in text
    assert "| AUROC two-family V4 | Replay misses |" in text and "| Full system, dev proxy (" in text


def test_selective_accuracy_and_the_curve_from_hand_ranked_items():
    rows = [{"S": [0, 0, 0, 0], "status": "correct"}, {"S": [0, 0, 0, 0], "status": "incorrect"},
            {"S": [0, 1, 0, 0], "status": "correct"}, {"S": [0, 2, 0, 0], "status": "correct"},
            {"S": [1, 0, float("inf"), 0], "status": "compile_failed"}]
    # thresholds: 2 items (40%), 3 (60%), 4 (80%) -> accuracy 3/4 at 80%; all 5 at 100%
    sel = m4score.selective(rows, "S")
    assert (sel["coverage"], sel["accuracy"]["k"], sel["accuracy"]["n"]) == (0.8, 3, 4)
    assert [(p["coverage"], p["k"]) for p in m4score.curve(rows, "S")] == [(0.4, 1), (0.6, 2), (0.8, 3), (1.0, 3)]


def test_b2n_tie_goes_to_the_sample_with_fewer_v2_failures():
    """Spec H1: B2-n's behavioural majority with the fewest-V2-failures tie-break. Sample 0 (BAD_L1, a V2
    value_not_in_quote) and sample 1 (GOOD_L1, V2-clean) disagree, sample 2 never parsed: two clusters of one tie, and
    sample 1 wins on V2 failures, not on order."""
    inst = m4score.Inst({"label": "L1"}, None, "", None, PAGES["d1"], None, None, [])

    def rec(content):
        return {"attempts": [{"index": 0, "status": "ok", "content": content, "finish_reason": "stop",
                              "prompt_tokens": 500, "completion_tokens": 300}]}
    src = m4score.Sources(None, {("L1", GLM): rec(BAD_L1)}, {}, {("L1", 1): rec(GOOD_L1), ("L1", 2): rec("no JSON")})
    cmp = m4score.Comparator(lambda a, b: (a == b, 0.0 if a == b else 50.0))
    a, usd, info = m4score.b2n_output(inst, src, 3, cmp)
    assert (info["b2n_selected"], info["b2n_selection"], a.content) == ("s1", "tie:v2_failures", GOOD_L1)
    assert (info["b2n_samples_with_output"], usd) == (3, pytest.approx(3 * CALL_USD[GLM]))


def test_summary_reports_s_s_prime_and_two_family_v4_each_from_its_own_score():
    """Hand-ranked rows where S, S' and V4 order the items differently (errors: i1, i4).
    S  : i0 (0,0,0,0) < i1 (0,0,2,0) < i2 (0,1,0,1) < i4 (0,2,0,0) < i3 (0,3,1,0)
    S' : i0 = i4 (0,0,0) < i2 (0,0,1) < i3 (0,1,0) < i1 (0,2,0)
    V4 : i0 = i2 = i4 (0) < i3 (1) < i1 (2)
    AUROC (error > correct, ties 1/2) over 6 pairs: S i1 beats i0, i4 beats i0 and i2 = 3/6; S' i1 beats all three,
    i4 ties i0 = 3.5/6; V4 i1 beats all three, i4 ties i0 and i2 = 4/6. At 80% (4 of 5 items): S keeps i0 i1 i2 i4
    (2/4 correct), S' keeps i0 i4 i2 i3 (3/4)."""
    spec = [("i0", "correct", 0, 0, 0), ("i1", "incorrect", 0, 2, 0), ("i2", "correct", 1, 0, 1),
            ("i3", "correct", 3, 1, 0), ("i4", "incorrect", 2, 0, 0)]
    items = []
    for label, status, v2f, d4, v5f in spec:
        rows = [{"config": c, "label": label, "eiaid": 1, "status": status, "hard_fail": False, "usd": 0.001, "reason": "x",
                 "v4": d4, "S": [0, v2f, d4, v5f], "S_prime": [0, d4, v5f], "decision": "accept", "decision_reason": "clean"}
                for c in ("loop", "full_system")]
        items.append({"label": label, "rows": rows})
    t = m4score.summarize(items)["table"]
    for c in ("loop", "full_system"):
        r = t[c]
        assert (r["auroc_S"]["auroc"], r["auroc_S_prime"]["auroc"], r["auroc_v4_two_family"]["auroc"]) == (0.5, 0.5833, 0.6667)
        assert [(x["coverage"], x["accuracy"]["k"], x["accuracy"]["n"]) for x in (r["selective_at_80_S"], r["selective_at_80_S_prime"])] \
            == [(0.8, 2, 4), (0.8, 3, 4)]
        assert [(p["coverage"], p["k"]) for p in r["risk_coverage_S"]] == [(0.2, 1), (0.4, 1), (0.6, 2), (0.8, 2), (1.0, 3)]
        assert [(p["coverage"], p["k"]) for p in r["risk_coverage_S_prime"]] == [(0.4, 1), (0.6, 2), (0.8, 3), (1.0, 3)]


def test_b2n_and_loop_runner_refusals_before_anything_is_sent(tmp_path):
    t = Chain()
    _, m3deps, plan, deps = _world(tmp_path / "a", t)
    with pytest.raises(RunRefused) as e:
        run_b2n(deps)
    assert e.value.reason == "loop_not_completed"
    # non-dev instance: refused before any document is loaded or prompt built
    split = copy.deepcopy(SPLIT)
    split["instances"]["L2"] = "test"
    _, _, _, deps = _world(tmp_path / "b", t, split=split)
    with pytest.raises(RunRefused) as e:
        run_loop(deps)
    assert (e.value.reason, deps.load_pages.calls, deps.descriptor_of.calls) == ("non_dev_instance", [], [])
    # the loop's worst case with the real prompts must fit the dev_runs headroom
    led = Ledger(tmp_path / "c-ledger.sqlite")
    led.set_budget("dev_runs", 1e-4)
    _, _, _, deps = _world(tmp_path / "c", t, ledger=led)
    with pytest.raises(RunRefused) as e:
        run_loop(deps)
    assert e.value.reason == "worst_case_over_headroom" and e.value.detail["headroom_usd"] == pytest.approx(1e-4)
    assert t.calls == [] and not (deps.out_dir / "loop" / "run_marker.json").exists()
    # uncommitted changes
    _, _, _, deps = _world(tmp_path / "d", t)
    deps.commit = lambda: ("c0ffee", True)
    with pytest.raises(RunRefused) as e:
        run_loop(deps)
    assert e.value.reason == "uncommitted_changes"


def test_an_outage_leaves_the_loop_started_and_a_resume_replays_finished_calls(tmp_path):
    t = Chain()
    _, m3deps, plan, deps = _world(tmp_path, t)
    run_dev(m3deps, workers=1)
    t.fail = True
    out = run_loop(deps, workers=1)  # attempt 0 replays from the cache; L1's repair hits the outage
    assert not out["complete"] and out["decisions"] == {"abstain:compile_failed": 1, "accept:clean": 1}
    t.fail = False
    before = len(t.calls)
    # a started run is resumed only on request, only on the same commit, and only if it exists; nothing is sent
    with pytest.raises(RunRefused) as e:
        run_loop(deps, workers=1)
    assert e.value.reason == "already_started"
    deps.commit = lambda: ("other", False)
    with pytest.raises(RunRefused) as e:
        run_loop(deps, resume=True, workers=1)
    assert (e.value.reason, e.value.detail) == ("resume_mismatch", {"marker_commit": "c0ffee", "commit": "other"})
    deps.commit, out_dir = (lambda: ("c0ffee", False)), deps.out_dir
    deps.out_dir = tmp_path / "fresh"
    with pytest.raises(RunRefused) as e:
        run_loop(deps, resume=True, workers=1)
    assert e.value.reason == "nothing_to_resume" and len(t.calls) == before
    deps.out_dir = out_dir
    out = run_loop(deps, resume=True, workers=1)
    assert out["complete"] and out["decisions"] == {"accept:clean": 2} and len(t.calls) == before + 1


def test_loop_wiring_on_the_committed_plan_with_a_fake_transport(tmp_path):
    """$0 smoke test of `utc m4-loop-run`'s wiring: the real plan, bench, documents and descriptors; the fake never
    answers JSON, so every instance repairs R_MAX_RUN times. The real prompts' worst case stays within the plan's
    bound. Batch only: aggregates."""
    from tariff_compiler.devrun import commands as m4wiring
    from tariff_compiler.engine.panels import PANEL_DIR

    if not (paths.ROOT / "data" / "raw").exists() or not PANEL_DIR.exists():
        pytest.skip("needs the git-ignored data/ tree")
    t = Chain(table={})
    deps = m4wiring.m4_deps(client=_client(tmp_path, t))
    deps.commit, deps.out_dir = (lambda: ("test", False)), tmp_path / "m4-dev"
    out = run_loop(deps, workers=4)
    plan = deps.plan
    sent = len(t.calls)  # counts only in assertion messages, never an item
    # 4 calls per instance; repairs 2 and 3 repeat repair 1's request exactly (same reply, same feedback), so they
    # replay from the cache: 2 sent per instance
    assert (out["jobs"], out["calls"], out["complete"], out["cached_calls"], sent) == (74, 74 * 4, True, 74 * 2, 74 * 2)
    assert out["decisions"] == {"abstain:compile_failed": 74}  # V0 fails with no repair left: CompileFailed
    assert out["marker"]["preflight_worst_case_usd"] <= plan["loop"]["worst_case_usd"]
    assert out["slice_held_usd"] <= plan["loop"]["slice_usd"]


def _item(label, b1, loop, full, repaired, decision, reason="x", eiaid=1):
    tr = [{"step": 0, "tier": "cheap", "from": "Compile", "to": "Verify1", "reason": "reply"}]
    if repaired:
        tr.append({"step": 1, "tier": "cheap", "from": "Verify1", "to": "Repair", "reason": "v2_failures"})
    outcome = {"decision": decision, "reason": reason, "tier_reached": "cheap", "best_guess": {"id": "system:cheap:0"},
               "calls": 1, "usd": 0.0, "transitions": tr, "attempts": [], "selection": None, "v4": 0}
    return {"label": label, "rows": [{"config": f"B1|{GLM}", "status": b1, "eiaid": eiaid},
                                     {"config": "loop", "status": loop, "eiaid": eiaid},
                                     {"config": "full_system", "status": full, "eiaid": eiaid}],
            "loop_outcome": outcome, "full_outcome": outcome}


LOCKED = holdout.Lock(frozenset({"9"}), True)  # synthetic holdout: utility 9; the items above are utility 1


def test_traces_follow_the_pick_rules_and_the_escalation_trace_is_labelled_fake(tmp_path, monkeypatch):
    from tariff_compiler.devrun import commands as m4wiring

    items = [_item("K0", "incorrect", "correct", "correct", False, "accept"),  # fixed, but not by a repair
             _item("K1", "compile_failed", "correct", "correct", True, "accept"),  # the repair that fixed an error
             _item("K2", "correct", "correct", "correct", True, "abstain"),  # abstained on a right answer
             _item("K3", "incorrect", "incorrect", "incorrect", True, "abstain")]  # the correct abstain
    picked = m4wiring.pick_traces(items, LOCKED)
    assert (picked["repair_fixed"]["label"], picked["correct_abstain"]["label"]) == ("K1", "K3")
    assert m4wiring.pick_traces(items[:1], LOCKED) == {"repair_fixed": None, "correct_abstain": None}
    # a replay that needed a call the run never made shows no decision of the system: never picked, even first
    misses = [_item("A00", "incorrect", "correct", "incorrect", True, "abstain", "replay_cache_miss")]
    assert m4wiring.pick_traces(misses + items, LOCKED) == picked
    assert m4wiring.pick_traces(misses, LOCKED) == {"repair_fixed": None, "correct_abstain": None}
    # Dev-holdout lock: holdout items (utility 9) qualify first by label but are never picked
    # while the lock is on, nor is an item whose utility cannot be told; with the lock off they are.
    held = [_item("A01", "compile_failed", "correct", "correct", True, "accept", eiaid=9),
            _item("A02", "incorrect", "incorrect", "incorrect", True, "abstain", eiaid=9),
            _item("A03", "incorrect", "incorrect", "incorrect", True, "abstain", eiaid=None)]
    assert m4wiring.pick_traces(held + items, LOCKED) == picked
    off = m4wiring.pick_traces(held + items, holdout.Lock(frozenset({"9"}), False))
    assert (off["repair_fixed"]["label"], off["correct_abstain"]["label"]) == ("A01", "A02")
    monkeypatch.setattr(m4wiring, "ITEMS", tmp_path / "items.jsonl")
    monkeypatch.setattr(m4wiring, "TRACES", tmp_path / "traces")
    with pytest.raises(RunRefused):
        m4wiring.m4_traces(LOCKED)
    (tmp_path / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in held + items))
    assert m4wiring.m4_traces(LOCKED) == {"repair_fixed": "K1", "correct_abstain": "K3", "escalation_fake": "synthetic",
                                          "holdout_withheld": 3, "lock_on": True}
    assert not any(lab in (tmp_path / "traces" / f).read_text() for lab in ("A01", "A02", "A03")
                   for f in ("repair_fixed.html", "correct_abstain.html"))
    esc = m4wiring.fake_escalation()
    assert [t["reason"] for t in esc["transitions"]] == [
        "reply", "v2_failures", "feedback", "reply", "clean", "references", "v4_over_tau", "next_tier", "reply", "clean",
        "references", "cluster_has_reference"]
    assert (esc["decision"], esc["tier_reached"], esc["best_guess"]["id"]) == ("accept", "mid", "system:mid:0")
    html = (tmp_path / "traces" / "escalation_fake.html").read_text()
    assert "FAKE TRANSPORT" in html and "cluster_has_reference" in html
    assert "K1" in (tmp_path / "traces" / "repair_fixed.html").read_text()


def test_derivation_counts_every_call_at_list_price_and_uses_the_chosen_r_max(tmp_path):
    """GLM's repairs never fix L1 (the same wrong reply each time, replayed from the cache after the first repair);
    DeepSeek's first L2 reply is not JSON and its B2 retry answers. The fake bills 500 prompt tokens per message, so a
    first call (2 messages) costs f = (1000 x 0.0356 + 300 x 0.0815)/1e6 and a repair (4 messages)
    r = (2000 x 0.0356 + 300 x 0.0815)/1e6. Correct is 1 for every R_max, so R_max = 1; loop mean $ at R_max 1 =
    (f + r + f) / 2 and GLM B2 mean $ = f, so n = 3 (3f >= that). At R_max 3 the mean, (f + 3r + f) / 2, would need
    n = 5: n must come from the chosen R_max."""
    table = dict(TABLE)
    table[(GLM, 0.0, "d1", BAD_L1)] = BAD_L1
    del table[(DS, 0.0, "d2", None)]
    table[(DS, 0.0, "d2", "no JSON")] = WRONG_L2
    t = Chain(table, prompt_per_message=500)
    m3, m3deps, plan, deps = _world(tmp_path, t)
    run_dev(m3deps, workers=1)
    run_loop(deps, workers=1)
    template = prompt_mod.load_template(deps.root / plan["prompt"]["path"])
    insts = m4score.build_insts(plan, template, gt_for=GT.__getitem__, pages_for=PAGES.__getitem__,
                                panel_for=lambda s: _panel(tmp_path), meta_for=deps.meta_of, eia_price_for=lambda u, s: None,
                                descriptor_for=lambda lab: desc(next(r for r in ROWS if r["label"] == lab)))
    with BillEngine(cache_path=tmp_path / "bills.sqlite", workers=1) as engine:
        src = _sources(deps, m3deps, False)
        der = m4score.derive(_rn_1.LoopPlan.from_json(plan), insts, src, template, engine)
        item = m4score.score_instance(insts[1], src, _rn_1.LoopPlan.from_json(plan), _rn_1.DevPlan.from_json(m3), template, engine, r_max=1, n=None, tau=None)
    f = (1000 * 0.0356 + 300 * 0.0815) / 1e6
    r = (2000 * 0.0356 + 300 * 0.0815) / 1e6
    assert der["correct_by_r"] == {"1": 1, "2": 1, "3": 1} and der["r_max"] == 1
    assert der["loop_mean_usd_by_r"] == {"1": pytest.approx((2 * f + r) / 2), "2": pytest.approx((2 * f + 2 * r) / 2),
                                         "3": pytest.approx((2 * f + 3 * r) / 2)}
    assert 3 * f < (2 * f + 3 * r) / 2 <= 5 * f  # the hand check that R_max 3 would give n = 5
    assert (der["loop_mean_usd"], der["b2_glm_mean_usd"], der["n"]) == (pytest.approx((2 * f + r) / 2), pytest.approx(f), 3)
    ds_first = (1000 * 0.051 + 300 * 0.567) / 1e6
    ds_retry = (2000 * 0.051 + 300 * 0.567) / 1e6
    usd = {x["config"]: x["usd"] for x in item["rows"] if "usd" in x}
    assert usd[f"B1|{DS}"] == pytest.approx(ds_first) and usd[f"B2|{DS}"] == pytest.approx(ds_first + ds_retry)
    assert [x["status"] for x in item["rows"] if x["config"] == "B2-n"] == ["not_run"]

    # Full system (V5 on) vs the H1 loop (V5 off): an EIA price of $10/kWh puts GLM's right L2 bill (9 ¢/kWh) at a ratio
    # of 0.009 < 0.1, so V5 flags it and asks for a repair the paid loop never made. It is a counted cache miss (never
    # a call), and the instance abstains with its own reason code (not compile_failed: the replay cannot say what the
    # system would have done) and GLM's first reply as its best guess. L1's first reply (0.12 $/kWh + $10/month) is
    # flagged too, so its V2 repair carries a V5 line the loop never sent: both instances miss.
    insts = m4score.build_insts(plan, template, gt_for=GT.__getitem__, pages_for=PAGES.__getitem__,
                                panel_for=lambda s: _panel(tmp_path), meta_for=deps.meta_of, eia_price_for=lambda u, s: 10.0,
                                descriptor_for=lambda lab: desc(next(r for r in ROWS if r["label"] == lab)))
    sent = len(t.calls)
    with BillEngine(cache_path=tmp_path / "bills.sqlite", workers=1) as engine:
        src = _sources(deps, m3deps, False)
        item = m4score.score_instance(insts[1], src, _rn_1.LoopPlan.from_json(plan), _rn_1.DevPlan.from_json(m3), template, engine, r_max=1, n=None, tau=None)
    assert len(t.calls) == sent and src.misses["full_system"] == 1 and src.misses["loop:r1"] == 0
    assert [x["reason"] for x in item["full_outcome"]["transitions"]] == [
        "reply", "v5_flag", "feedback", "not_sent:cache_miss", "replay_cache_miss"]
    full = next(x for x in item["rows"] if x["config"] == "full_system")
    assert (full["decision"], full["decision_reason"], full["status"]) == ("abstain", "replay_cache_miss", "correct")
    loop = next(x for x in item["rows"] if x["config"] == "loop")
    assert (full["replay_cache_miss"], loop["replay_cache_miss"]) == (True, False)
    s = m4score.summarize([item])["table"]
    assert (s["full_system"]["replay_cache_miss"], s["loop"]["replay_cache_miss"]) == (1, 0)
    assert s["full_system"]["accepted"]["decisions"] == {"abstain:replay_cache_miss": 1}
    with BillEngine(cache_path=tmp_path / "bills.sqlite", workers=1) as engine:
        tau = m4score.choose_tau(_rn_1.LoopPlan.from_json(plan), _rn_1.DevPlan.from_json(m3), insts, _sources(deps, m3deps, False), template, engine, 1)
    # nothing is left to cover: coverage 0 everywhere, so the target min(0.8, 0) is met by the smallest tau
    assert (tau["instances_in_coverage"], tau["replay_cache_miss"], tau["coverage_by_tau"]["None"], tau["tau_v4"]) == (0, 2, 0.0, 0)
    assert len(t.calls) == sent
    # a loop replay against a cache without the run's calls misses on attempt 0: the loop row says so too
    from tariff_compiler.llm.cache import ResponseCache
    src = _sources(deps, m3deps, False)
    with BillEngine(cache_path=tmp_path / "bills.sqlite", workers=1) as engine:
        bare = m4score.score_instance(insts[1], m4score.Sources(ResponseCache(tmp_path / "empty.sqlite"), src.m3, src.loop),
                                      _rn_1.LoopPlan.from_json(plan), _rn_1.DevPlan.from_json(m3), template, engine, r_max=1, n=None, tau=None)
    bare_loop = next(x for x in bare["rows"] if x["config"] == "loop")
    assert (bare_loop["decision_reason"], bare_loop["replay_cache_miss"], bare_loop["status"]) == (
        "replay_cache_miss", True, "compile_failed")
    text = m4score.render({"instances": 1, "utilities": 1, "table": s}, der, tau, {"runs": {}, "cache_misses": {}})
    full_line = next(x for x in text.splitlines() if x.startswith("| Full system, dev proxy"))
    assert full_line.endswith("| 1 |") and "replay_cache_miss" in text


def test_tau_coverage_counts_only_instances_that_reach_select():
    from types import SimpleNamespace as NS
    outs = [NS(selection={"x": 1}, v4=0.0, reason="v4_within_tau"), NS(selection={"x": 1}, v4=3.0, reason="v4_within_tau"),
            NS(selection=None, v4=None, reason="repairs_exhausted"),
            NS(selection={"x": 1}, v4=float("inf"), reason="v4_within_tau"),
            NS(selection=None, v4=None, reason="replay_cache_miss")]  # out of numerator and denominator
    cov = m4score.tau_coverage(outs)
    assert (cov[0], cov[2], cov[3], cov[10], cov[None]) == (0.25, 0.25, 0.5, 0.5, 0.75)
    assert m4score.tau_coverage(outs[-1:])[None] == 0.0


def test_cache_sender_finds_exactly_the_calls_the_client_made(tmp_path):
    from tariff_compiler.compiler.baselines import CacheSender
    client = _client(tmp_path, Chain())
    settings = {"reasoning": {"effort": "low"}, "max_tokens": 16384}
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "Customer Charge"}]
    client.chat(experiment="dev_runs", model=GLM, messages=msgs, max_tokens=16384, temperature=0.7, sample_index=1,
                reasoning=settings["reasoning"])
    hit = CacheSender(client.cache, GLM, settings, 0.7, 1)(msgs, 0)
    assert (hit.status, hit.cached, hit.content, hit.prompt_tokens) == ("ok", True, GOOD_L1, 500)
    for temp, s in ((0.0, 1), (0.7, 2)):
        miss = CacheSender(client.cache, GLM, settings, temp, s)
        assert (miss(msgs, 0).status, miss.misses) == ("not_sent", 1)


def test_the_verifier_feeds_back_v1_as_b2_does_then_runnable_v2_and_v5_only_when_enabled():
    from tariff_compiler.compiler.baselines import Attempt
    from tariff_compiler.verify.checks import InstanceVerifier
    flag = InstanceVerifier(PAGES["d1"], None, v5_status=lambda canon: "flag")
    a = Attempt(0, "ok", content=GOOD_L1, finish_reason="stop")
    assert flag(a, False).clean and flag(a, False).v5_status == "off"
    on = flag(a, True)
    assert (on.clean, on.failing_layers(), on.problems) == (False, ["v5_flag"], [
        "plausibility (V5): bill per kWh outside 0.1-3.0 x the utility's EIA-861 average price"])
    bad = flag(Attempt(0, "ok", content=BAD_L1, finish_reason="stop"), False)
    assert bad.failing_layers() == ["v2_failures"] and bad.problems == [
        "provenance (V2): value_not_in_quote at /energy/0/tiers/0/prices/0 (value 0.12 $/kWh; cited page 2)"]
    # a V1 failure is fed back exactly as B2's retry sends it (so a V0/V1-only repair replays B2's cached call)
    from test_devrun import OVERLAP_L1
    v1 = flag(Attempt(0, "ok", content=OVERLAP_L1, finish_reason="stop"), False)
    assert v1.problems[0] == "invariant (V1): cell_overlap at energy@weekday/m1/h14 (72 cells)"
    # V1-clean but not runnable: tier maxima differ between periods in one month (non_padable)
    def c(v, unit="¢/kWh"):
        return {"value": v, "unit": unit, "charge_class": "base",
                "provenance": {"spans": [{"page": 2, "quote": "Energy Charge: 10.0¢ per kWh"}], "op": "identity"}}
    prog = {"seasons": [{"name": "year", "months": list(range(1, 13))}],
            "periods": [{"period": "peak", "season": "year", "daytypes": ["weekday"], "hours": [14, 20]},
                        {"period": "off", "season": "year", "daytypes": ["weekday"], "hours": [20, 14]},
                        {"period": "off", "season": "year", "daytypes": ["weekend"], "hours": [0, 24]}],
            "energy": [{"period": "peak", "tiers": [{"max": c(500, "kWh"), "prices": [c(10.0)]}, {"max": None, "prices": [c(12.0)]}]},
                       {"period": "off", "tiers": [{"max": c(1000, "kWh"), "prices": [c(10.0)]}, {"max": None, "prices": [c(11.0)]}]}]}
    np_ = flag(Attempt(0, "ok", content=json.dumps(prog), finish_reason="stop"), False)
    assert (np_.v1, np_.canon, np_.runnable_reason, np_.problems[0]) == ({}, None, "non_padable", "runnable (P): non_padable")
    # not runnable = hard fail, not clean; its other prices and maxima are not "10.0¢": V2 fails as well
    assert np_.failing_layers() == ["hard_fail", "v2_failures"] and not np_.clean
    v0 = flag(Attempt(0, "ok", content="no JSON", finish_reason="stop"), True)
    assert v0.failing_layers() == ["hard_fail"] and v0.problems == ["format: no_json_object (reply with one JSON object only)"]


def test_loop_score_wiring_on_the_committed_plan_with_fake_replies(tmp_path, monkeypatch):
    """$0 smoke test of `utc m4-derive-n`, `utc m4-dev-score` and `utc m4-traces` on the real plan, bench, documents,
    GT records, panels and EIA table: a baselines run and a loop run on a fake transport that never answers JSON fill a
    temporary cache, then every configuration is replayed from it. Batch only: aggregates."""
    from tariff_compiler.data import eia861
    from tariff_compiler.devrun import commands as m4wiring
    from tariff_compiler.devrun import run as m3run
    from tariff_compiler.devrun import run as m4run
    from tariff_compiler.devrun import wiring as m3wiring
    from tariff_compiler.engine.panels import PANEL_DIR

    if not (paths.ROOT / "data" / "raw").exists() or not PANEL_DIR.exists() or not eia861.TABLE.exists():
        pytest.skip("needs the git-ignored data/ tree and the EIA-861 table")
    t = Chain(table={})
    client = _client(tmp_path, t)
    monkeypatch.setattr(paths, "RESPONSE_CACHE_DB", tmp_path / "cache.sqlite")  # the client's cache (see _client)
    monkeypatch.setattr(paths, "BILL_CACHE_DB", tmp_path / "bills.sqlite")
    monkeypatch.setattr(m3run, "DEV_DIR", tmp_path / "m3-dev")
    monkeypatch.setattr(m4run, "M4_DIR", tmp_path / "m4-dev")
    for name, value in (("SCORE", "score.json"), ("ITEMS", "items.jsonl"), ("SPANS_DB", "spans.duckdb"), ("TRACES", "traces")):
        monkeypatch.setattr(m4wiring, name, tmp_path / "m4-dev" / value)
    monkeypatch.setattr(m4wiring, "RESULTS", tmp_path / "results.md")
    monkeypatch.setattr(m4wiring, "SPANS", tmp_path / "spans.jsonl")
    with pytest.raises(RunRefused) as e:
        m4wiring.derive_n()
    assert e.value.reason == "loop_not_completed"
    m3deps = _rn_0.dev_deps(client=client)
    m3deps.commit, m3deps.out_dir = (lambda: ("test", False)), tmp_path / "m3-dev"
    run_dev(m3deps, workers=4)
    deps = m4wiring.m4_deps(client=client)
    deps.commit, deps.out_dir = (lambda: ("test", False)), tmp_path / "m4-dev"
    run_loop(deps, workers=4)
    sent = len(t.calls)
    der = m4wiring.derive_n()
    assert (der["correct_by_r"], der["r_max"], der["replay_differs_from_run"]) == ({"1": 0, "2": 0, "3": 0}, 1, [])
    assert der["replay_differs_from_run_holdout_withheld"] == 0
    assert sum(der["cache_misses"].values()) == 0 and der["n"] == 3 and der["record_replay"]["m3"]["missing_in_cache"] == 0
    out = m4wiring.m4_score()
    assert out["derivation"]["replay_differs_from_run_holdout_withheld"] == 0
    assert len(t.calls) == sent  # every replay came from the cache
    assert out["instances"] == 74 and sum(out["meta"]["cache_misses"].values()) == 0
    for c in m4score.CONFIGS:
        row = out["table"][c]
        if c == "B2-n":
            assert row == {"n": 0, "not_run": 74}
        else:
            assert (row["n"], row["correct_at_full_coverage"]["k"], row["hard_fail"]["k"]) == (74, 0, 74)
    assert out["table"]["full_system"]["accepted"]["decisions"] == {"abstain:compile_failed": 74}
    assert out["meta"]["spans_by_kind"]["transition"] > 0 and "| B2-n (GLM) | not run |" in (tmp_path / "results.md").read_text()
    traces = m4wiring.m4_traces()
    # nothing is repaired into a right answer; every instance abstains on a wrong best guess: the first tune label
    # qualifies (the committed dev holdout's 15 plan instances are withheld while the lock is on)
    lock = holdout.load()
    first = min(i["label"] for i in deps.plan["instances"] if str(i["eiaid"]) not in lock.holdout)
    assert traces == {"repair_fixed": None, "correct_abstain": first, "escalation_fake": "synthetic",
                      "holdout_withheld": 15, "lock_on": True}
    # `utc error-breakdown` at the parameters the score just written holds: every reply lacks JSON, so all 74 x 6
    # scored outputs (B2-n not run) are compile_failed; the 15 holdout instances' 90 are counted, never named
    committed = {p: p.read_bytes() for p in (m4wiring.BREAKDOWN, m4wiring.MISSES) if p.exists()}
    bd = m4wiring.error_breakdown(out=tmp_path / "bd.json", index=tmp_path / "bd-items.jsonl",
                                  misses_out=tmp_path / "misses.json")
    assert {p: p.read_bytes() for p in committed} == committed  # the committed results are never written by a test
    assert (bd["outputs_scored"], bd["wrong"]["k"], bd["by_primary"]["compile_failed"]["k"]) == (444, 444, 444)
    assert (bd["holdout_withheld"], len(bd["items"]), bd["sources"]["m4-dev"]["n"]) == (90, 354, None)
    held_labels = {i["label"] for i in deps.plan["instances"] if str(i["eiaid"]) in lock.holdout}
    text = (tmp_path / "bd.json").read_text()
    named = any(f'"{lab}"' in text for lab in held_labels)  # a boolean only: a failure must not print a label
    assert (named, len(held_labels)) == (False, 15)
    assert len(t.calls) == sent
    # a holdout instance whose replay differs is counted, never named, in the derivation both commands write while
    # the committed lock is on; a tune one is named. Injected into the real derivation (a fake replay cannot differ).
    held = min(i["label"] for i in deps.plan["instances"] if str(i["eiaid"]) in lock.holdout)
    real_derive = m4score.derive
    monkeypatch.setattr(m4score, "derive", lambda *a, **kw: real_derive(*a, **kw) | {"replay_differs_from_run": [held, first]})
    # (booleans only: a failure must not print the holdout label)
    der = m4wiring.derive_n()
    named = held in (m4run.M4_DIR / m4run.DERIVATION).read_text()
    assert (der["replay_differs_from_run"] == [first], der["replay_differs_from_run_holdout_withheld"], named) == (True, 1, False)
    der = m4wiring.m4_score()["derivation"]
    named = held in m4wiring.SCORE.read_text() or held in (tmp_path / "results.md").read_text()
    assert (der["replay_differs_from_run"] == [first], der["replay_differs_from_run_holdout_withheld"], named) == (True, 1, False)
