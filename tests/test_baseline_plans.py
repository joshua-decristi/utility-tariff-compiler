"""The further single-call baseline plans (Qwen on the short dev documents; GLM, DeepSeek and Qwen on the long ones):
selection, order, worst cases, validation, the shared runner on a fake transport (with its pre-stated shrink rule)
and the scorer's wiring for a plan run.

Fake transport only: no network, no key, no spend. Synthetic world of tests/test_devrun.py: L1 and L2 are the short
dev instances, L4 (20,001 tokens, dev utility 1) is the only long one, L3 is test. Expected prices are the pinned
listing's literals (Qwen 0.15 / 0.47, GLM 0.0356 / 0.0815, DeepSeek 0.051 / 0.567 $ per 1M tokens) and the settings
the plan pins (Qwen: reasoning off, 4096 tokens; fallback effort low, 16384).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil

import pytest
from test_devrun import PAGES, ROWS, SPLIT, Spy, _att, _client, _deps, desc

import tariff_compiler.devrun.commands as commands
from tariff_compiler import paths, viewer
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun.run import run_dev
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.llm.client import estimate_prompt_tokens
from tariff_compiler.llm.ledger import Ledger
from tariff_compiler.runs.preflight import RunRefused, load_bench

GLM, DS, QWEN = "z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash", "qwen/qwen3.8-flash"
PRICE = {GLM: (0.0356, 0.0815), DS: (0.051, 0.567), QWEN: (0.15, 0.47)}
MAX_TOKENS = {GLM: 16384, DS: 4096, QWEN: 4096}
PAGES_L4 = PAGES | {"d4": ["Schedule big. Energy Charge: 11.0¢ per kWh"] * 3}


def sha(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def call_worst(model: str, est: int, retry: int, max_tokens: int | None = None) -> float:
    pin, pout = PRICE[model]
    mt = MAX_TOKENS[model] if max_tokens is None else max_tokens
    return (est * pin + mt * pout) / 1e6 + ((est + 2 * mt + retry) * pin + mt * pout) / 1e6


def _plans(tmp_path, holdout=frozenset({"2"}), fallback=False):
    deps = _deps(tmp_path)  # the baselines plan on L1, L2 and a pinned synthetic bench with every row
    (deps.root / plan_mod.PLAN_FILE).write_text(json.dumps(deps.plan))
    b = load_bench(deps.root)
    plans = plan_mod.build_baseline_plans(b.rows, b.split, b.index, deps.plan, descriptor_of=desc,
                                          holdout_utilities=holdout, root=deps.root, fallback=fallback)
    return deps, plans


def test_plans_take_the_short_instances_and_the_long_ones_in_sha256_order_with_hand_worst_cases(tmp_path):
    deps, plans = _plans(tmp_path)
    short, long = plans["qwen-short"], plans["long"]
    assert [i["label"] for i in short["instances"]] == sorted(["L1", "L2"], key=sha)
    assert [i["label"] for i in long["instances"]] == ["L4"]  # over 20,000 tokens, dev; L3 is test
    assert (short["selection"]["holdout_instances"], long["selection"]["holdout_instances"]) == (1, 0)  # L2: utility 2
    assert short["models"] == {QWEN: {"reasoning": {"enabled": False}, "max_tokens": 4096}}
    assert long["models"] == {GLM: {"reasoning": {"effort": "low"}, "max_tokens": 16384},
                              DS: {"reasoning": {"enabled": False}, "max_tokens": 4096},
                              QWEN: {"reasoning": {"enabled": False}, "max_tokens": 4096}}
    assert [c["model"] for c in long["calls_per_instance"]] == [GLM, DS, QWEN] and long["shrink_order"] == [QWEN, DS]
    assert (short["experiment"], long["experiment"], short["sub_budget_usd"]) == ("diagnosis", "diagnosis", 0.80)
    retry = short["prompt"]["retry_overhead_tokens_est"]
    want = sum(call_worst(QWEN, i["prompt_tokens_est"], retry) for i in short["instances"])
    assert short["worst_case_usd"][QWEN] == pytest.approx(want, abs=1e-6)
    assert short["slice_usd"] == math.ceil(want * 100) / 100  # the worst case rounded up to the cent
    est = long["instances"][0]["prompt_tokens_est"]
    for m in (GLM, DS, QWEN):
        assert long["worst_case_usd"][m] == pytest.approx(call_worst(m, est, retry), abs=1e-6)
    assert long["slice_usd"] == 0.79  # the sub-budget less the $0.01 kept for Qwen's probes
    assert [(p["variant"], p["reasoning"], p["max_tokens"]) for p in short["probes"]] == [
        ("primary", {"enabled": False}, 256), ("fallback", {"effort": "low"}, 1024)]
    for p in (short, long):
        assert plan_mod.validate_baseline_plan(p, deps.root, SPLIT["sha256"]) == []


def test_under_qwens_fallback_the_short_plan_keeps_the_prefix_that_fits_the_primary_ceiling(tmp_path):
    """The fallback variant keeps the primary plan's ceiling and takes the longest sha256-order prefix that fits it.
    On these tiny documents one fallback call pair (16384 tokens out at 0.47, twice with the retry, ~$0.021) costs
    more than the whole primary ceiling (two primary pairs, ~$0.012, rounded up to $0.02): no instance fits."""
    deps, primary = _plans(tmp_path / "p")
    _, fb = _plans(tmp_path / "f", fallback=True)
    short = primary["qwen-short"]
    first = call_worst(QWEN, short["instances"][0]["prompt_tokens_est"], short["prompt"]["retry_overhead_tokens_est"],
                       16384)
    assert fb["qwen-short"]["slice_usd"] == short["slice_usd"] == 0.02 < first
    assert fb["qwen-short"]["models"] == {QWEN: {"reasoning": {"effort": "low"}, "max_tokens": 16384}}
    assert (fb["qwen-short"]["selection"]["n"], fb["qwen-short"]["selection"]["of"]) == (0, 2)
    assert fb["long"]["models"][QWEN]["max_tokens"] == 16384
    assert plan_mod.validate_baseline_plan(fb["long"], deps.root, SPLIT["sha256"]) == []


@pytest.mark.parametrize(("change", "problems"), [
    (lambda p: p["models"][QWEN].update(max_tokens=8192), [f"model_settings_not_pinned:{QWEN}", "worst_case_mismatch"]),
    (lambda p: p["models"][GLM].update(max_tokens=4096), [f"model_settings_not_pinned:{GLM}", "worst_case_mismatch"]),
    (lambda p: p["calls_per_instance"].append({"model": "qwen/qwen3.8-plus", "sample_index": 0, "temperature": 0.0}),
     ["model_not_allowed:qwen/qwen3.8-plus"]),
    (lambda p: p["calls_per_instance"][0].update(temperature=0.7), ["calls_not_sample_0_at_temperature_0"]),
    (lambda p: p["worst_case_usd"].update(total=0.0), ["worst_case_mismatch"]),
    (lambda p: p.update(shrink_order=[GLM, DS, QWEN]), ["shrink_order_invalid"]),
    (lambda p: p.update(slice_usd=1e-6), ["worst_case_over_slice_after_shrink"]),
    (lambda p: p.update(slice_usd=0.81), ["slice_over_limit"]),
    (lambda p: p.update(run_dir="runs/m3-dev"), ["run_dir_invalid"]),
    (lambda p: p.update(experiment="dev_runs"), ["experiment:dev_runs"]),
])
def test_long_plan_validation_catches_changes(tmp_path, change, problems):
    deps, plans = _plans(tmp_path)
    p = copy.deepcopy(plans["long"])
    change(p)
    assert plan_mod.validate_baseline_plan(p, deps.root, SPLIT["sha256"]) == problems


def test_short_plan_validation_catches_an_order_change(tmp_path):
    deps, plans = _plans(tmp_path)
    p = copy.deepcopy(plans["qwen-short"])
    p["instances"].reverse()
    assert plan_mod.validate_baseline_plan(p, deps.root, SPLIT["sha256"]) == ["instances_not_in_sha256_order"]


class Fake:
    """Answers every model with ``reply``; ``fail`` models get a 503 (a call that fails for any reason)."""

    def __init__(self, reply="no JSON", fail=()):
        self.calls, self.reply, self.fail = [], reply, fail

    def post_json(self, url, body, timeout):
        self.calls.append(body)
        if body["model"] in self.fail:
            return 503, {"error": {"code": 503, "message": "upstream timed out"}}
        return 200, {"choices": [{"message": {"content": self.reply}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 500, "completion_tokens": 300}, "provider": "Alibaba"}


def _run_deps(tmp_path, plans, name, transport, ledger):
    deps = _deps(tmp_path, transport)
    deps.plan = plans[name]
    deps.client = _client(tmp_path / "c", transport, ledger)
    deps.load_pages = Spy(PAGES_L4.__getitem__)
    deps.out_dir = tmp_path / plans[name]["run_dir"]
    return deps


def test_the_qwen_plan_runs_once_on_qwens_pinned_route_in_sha256_order_charged_to_diagnosis(tmp_path):
    _, plans = _plans(tmp_path / "w")
    led = Ledger(tmp_path / "ledger.sqlite")
    led.set_budget("diagnosis", 0.80)
    t = Fake()
    deps = _run_deps(tmp_path, plans, "qwen-short", t, led)
    out = run_dev(deps, workers=1, validate=plan_mod.validate_baseline_plan)
    assert (out["jobs"], out["calls"], out["complete"]) == (2, 4, True)  # no JSON: B2 retries once per instance
    assert {(b["model"], json.dumps(b["reasoning"]), b["max_tokens"], b["temperature"]) for b in t.calls} == {
        (QWEN, '{"enabled": false}', 4096, 0.0)}
    assert t.calls[0]["provider"] == {"order": ["alibaba/us-east-1"], "allow_fallbacks": False}
    first_docs = ["d1" if "Customer Charge" in b["messages"][1]["content"] else "d2" for b in t.calls[::2]]
    assert first_docs == [{"L1": "d1", "L2": "d2"}[lab] for lab in sorted(["L1", "L2"], key=sha)]
    assert led.totals("diagnosis").committed_usd == pytest.approx(4 * (500 * 0.15 + 300 * 0.47) / 1e6)
    assert led.totals("dev_runs").committed_usd == 0
    assert (deps.out_dir / "calls" / "L1" / "qwen-s0.json").exists()
    with pytest.raises(RunRefused) as e:
        run_dev(deps, validate=plan_mod.validate_baseline_plan)
    assert e.value.reason == "already_run" and len(t.calls) == 4


def _long_worsts(deps, plan):
    template = prompt_mod.load_template(deps.root / plan_mod.PROMPT_PATH)
    retry = prompt_mod.retry_overhead_tokens(template)
    row = next(r for r in ROWS if r["label"] == "L4")
    est = estimate_prompt_tokens(prompt_mod.build_messages(template, desc(row), PAGES_L4["d4"]))
    return {m: call_worst(m, est, retry) for m in (GLM, DS, QWEN)}


def test_the_long_plan_is_refused_when_its_worst_case_does_not_fit_and_shrinks_in_its_order_when_asked(tmp_path):
    """Headroom between GLM's worst case and GLM's plus DeepSeek's (hand-computed from the real prompt): without
    --shrink nothing is sent; with it Qwen, then DeepSeek, are dropped and only GLM runs; the marker names them."""
    _, plans = _plans(tmp_path / "w")
    t = Fake()
    led = Ledger(tmp_path / "ledger.sqlite")
    deps = _run_deps(tmp_path, plans, "long", t, led)
    w = _long_worsts(deps, plans["long"])
    led.set_budget("diagnosis", (w[GLM] + (w[GLM] + w[DS])) / 2)
    with pytest.raises(RunRefused) as e:
        run_dev(deps, validate=plan_mod.validate_baseline_plan)
    assert e.value.reason == "worst_case_over_headroom" and t.calls == []
    assert e.value.detail["worst_case_usd"] == pytest.approx(sum(w.values()), abs=1e-6)
    out = run_dev(deps, workers=1, validate=plan_mod.validate_baseline_plan, shrink=True)
    assert {b["model"] for b in t.calls} == {GLM} and out["jobs"] == 1
    marker = json.loads((deps.out_dir / "run_marker.json").read_text())
    assert marker["dropped_models"] == f"{QWEN},{DS}"
    assert marker["preflight_worst_case_usd"] == pytest.approx(w[GLM], abs=1e-6)


def test_shrinking_stops_as_soon_as_the_rest_fits():
    worst = {GLM: 0.4, DS: 0.6, QWEN: 1.3}
    assert plan_mod.shrunk([GLM, DS, QWEN], worst, [QWEN, DS], 2.3) == []
    assert plan_mod.shrunk([GLM, DS, QWEN], worst, [QWEN, DS], 1.0) == [QWEN]
    assert plan_mod.shrunk([GLM, DS, QWEN], worst, [QWEN, DS], 0.99) == [QWEN, DS]
    assert plan_mod.shrunk([GLM, DS, QWEN], worst, [QWEN, DS], 0.1) == [QWEN, DS]  # never past the order


def test_a_call_that_fails_is_not_retried_and_leaves_the_run_incomplete(tmp_path):
    _, plans = _plans(tmp_path / "w")
    led = Ledger(tmp_path / "ledger.sqlite")
    led.set_budget("diagnosis", 0.80)
    t = Fake(fail=(QWEN,))
    deps = _run_deps(tmp_path, plans, "qwen-short", t, led)
    out = run_dev(deps, workers=1, validate=plan_mod.validate_baseline_plan)
    assert (out["complete"], out["by_status"], len(t.calls)) == (False, {"failed": 2}, 2)  # one call each, no retry
    assert json.loads((deps.out_dir / "run_marker.json").read_text())["status"] == "started"


# --- the committed plans and the real-data wiring (batch, counts only) ----------------------------------------------

def test_committed_plans_are_valid_and_are_what_the_rule_gives_today():
    from tariff_compiler import holdout
    from tariff_compiler.devrun import wiring

    bench = load_bench(paths.ROOT)
    m3 = json.loads((paths.ROOT / plan_mod.PLAN_FILE).read_text())
    rebuilt = plan_mod.build_baseline_plans(bench.rows, bench.split, bench.index, m3, descriptor_of=wiring.row_descriptor,
                                            holdout_utilities=holdout.load().holdout)
    for name, (path, run_dir) in plan_mod.BASELINE_PLANS.items():
        plan = json.loads((paths.ROOT / path).read_text())
        assert plan_mod.validate_baseline_plan(plan, paths.ROOT, bench.split["sha256"]) == []
        assert plan == rebuilt[name] and plan["run_dir"] == run_dir
    short = json.loads((paths.ROOT / plan_mod.BASELINE_PLANS["qwen-short"][0]).read_text())
    long = json.loads((paths.ROOT / plan_mod.BASELINE_PLANS["long"][0]).read_text())
    assert sorted(i["label"] for i in short["instances"]) == sorted(i["label"] for i in m3["instances"])
    assert (len(short["instances"]), short["selection"]["holdout_instances"]) == (74, 15)
    assert (len(long["instances"]), long["selection"]["holdout_instances"]) == (39, 0)  # 113 dev GT-R - 74
    assert short["worst_case_usd"]["total"] <= short["slice_usd"]
    assert short["slice_usd"] + long["slice_usd"] > 0.80 >= long["slice_usd"] + plan_mod.PROBE_ALLOWANCE_USD


def test_dev_score_of_a_plan_run_scores_the_models_that_ran_into_its_run_dir(tmp_path, monkeypatch):
    """$0 smoke test of `utc dev-score --plan` on the committed long plan with synthetic records: GLM ran (DeepSeek
    and Qwen were dropped by --shrink); one GLM call failed and is scored compile_failed, the rest are non-JSON
    replies. Batch only: aggregates."""
    from tariff_compiler.data import eia861
    from tariff_compiler.devrun import wiring
    from tariff_compiler.engine.panels import PANEL_DIR

    if not (paths.ROOT / "data" / "raw").exists() or not PANEL_DIR.exists() or not eia861.TABLE.exists():
        pytest.skip("needs the git-ignored data/ tree and the EIA-861 table")
    real_root = paths.ROOT
    bench = wiring.pinned_bench()
    plan_path = real_root / plan_mod.BASELINE_PLANS["long"][0]
    plan = json.loads(plan_path.read_text())
    root = tmp_path / "root"
    (root / "prereg").mkdir(parents=True)
    shutil.copy(real_root / plan_mod.PROMPT_PATH, root / plan_mod.PROMPT_PATH)
    monkeypatch.setattr(paths, "ROOT", root)
    monkeypatch.setattr(wiring, "pinned_bench", lambda: bench)
    monkeypatch.setattr(paths, "RESPONSE_CACHE_DB", tmp_path / "responses.sqlite")
    monkeypatch.setattr(paths, "BILL_CACHE_DB", tmp_path / "bills.sqlite")
    run = root / plan["run_dir"]
    cache = ResponseCache(tmp_path / "responses.sqlite")
    for k, inst in enumerate(plan["instances"]):
        (run / "calls" / inst["label"]).mkdir(parents=True)
        key = f"{inst['label']}-glm"
        cache.put(key, {"k": key}, {"choices": [{"message": {"content": "no JSON here"}, "finish_reason": "stop"}]})
        att = _att(0, "failed") if k == 0 else _att(0, "ok", "saved") | {"cache_key": key}
        rec = {"label": inst["label"], "model": GLM, "sample_index": 0, "attempts": [att]}
        (run / "calls" / inst["label"] / "z-ai-s0.json").write_text(json.dumps(rec))
    (run / "run_marker.json").write_text(json.dumps({"status": "started", "commit": "test",
                                                     "dropped_models": f"{QWEN},{DS}"}))
    with pytest.raises(RunRefused) as e:
        commands.dev_score(plan_path=plan_path)
    assert e.value.reason == "dev_run_incomplete"
    s = commands.dev_score(allow_incomplete=True, plan_path=plan_path)
    assert (s["instances"], s["rows"]) == (39, 78) and set(s["table"]) == {f"B1|{GLM}", f"B2|{GLM}"}
    assert s["table"][f"B2|{GLM}"]["reasons"] == {"no_output": 1, "parse:no_json_object": 38}
    assert s["run"]["dropped_models"] == [QWEN, DS]
    assert json.loads((run / "score.json").read_text())["rows"] == 78 and (run / "results.md").exists()
    assert len((run / "items.jsonl").read_text().splitlines()) == 78



# Hand table of the synthetic baselines runs below: (label, model) -> (program id the reply names, status).
BASELINE_REPLIES = {("S1", GLM): ("A", "correct"), ("S1", DS): ("A", "correct"), ("S1", QWEN): ("B", "incorrect"),
                    ("S2", GLM): ("C", "incorrect"), ("S2", DS): ("D", "incorrect"), ("S2", QWEN): ("D", "correct"),
                    ("L1", GLM): ("A", "correct"), ("L2", GLM): ("X", "incorrect")}


def _baseline_plan(labels, models, run_dir):
    return {"run_dir": run_dir, "calls_per_instance": [{"model": m, "sample_index": 0} for m in models],
            "instances": [{"label": lab, "doc_sha256": "d", "eiaid": 1, "complexity": "flat"} for lab in labels]}


def _write_baseline_run(run, plan, cache, dropped=""):
    """Each (instance, model) of the hand table that the plan holds: one ok B2 attempt whose reply, replayed from the
    cache, is ``<program>@<model>``. A model --shrink dropped made no call."""
    for inst in plan["instances"]:
        for m in (c["model"] for c in plan["calls_per_instance"] if (inst["label"], c["model"]) in BASELINE_REPLIES):
            key = f"{inst['label']}-{m}"
            content = f"{BASELINE_REPLIES[inst['label'], m][0]}@{m}"
            cache.put(key, {"k": key}, {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})
            rec = {"label": inst["label"], "model": m, "sample_index": 0,
                   "attempts": [_att(0, "ok", "saved") | {"cache_key": key}]}
            (run / "calls" / inst["label"]).mkdir(parents=True, exist_ok=True)
            (run / "calls" / inst["label"] / f"{m.split('/')[0]}-s0.json").write_text(json.dumps(rec))
    marker = {"status": "completed", "commit": "test", "dropped_models": dropped}
    (run / "run_marker.json").write_text(json.dumps(marker))


def _stub_score_one(att, *, gt, **_):
    """The scorer, stubbed by the reply: no reply is compile_failed; else the hand table's status and program."""
    from types import SimpleNamespace

    if att is None:
        return SimpleNamespace(status="compile_failed", hard_fail=True, v2_failures=0, v5_flag=False, canon=None)
    program, model = att.content.split("@")
    return SimpleNamespace(status=BASELINE_REPLIES[gt["label"], model][1], hard_fail=False, v2_failures=0,
                           v5_flag=False, canon={"id": program})


class _NoEngine:
    def __init__(self, **_):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def _committed_b2(glm_k, ds_k):
    return json.dumps({"table": {f"B2|{GLM}": {"correct_at_full_coverage": {"k": glm_k}},
                                 f"B2|{DS}": {"correct_at_full_coverage": {"k": ds_k}}}})


def _leg_refusing_l3(record):
    """The GT leg, stubbed: the record itself, except that L3 has no GT program."""
    from tariff_compiler.ir.importer import ImportFailed

    if record["label"] == "L3":
        raise ImportFailed("malformed")
    return record


def test_dev_baselines_puts_each_run_in_its_length_group_and_leaves_dropped_models_not_run(tmp_path, monkeypatch):
    """$0 test of `utc dev-baselines` on three synthetic runs in a temp root: the baselines run (GLM, DeepSeek on S1,
    S2), the Qwen short run (S1, S2) and the long run (L1, L2, L3) whose marker says --shrink dropped Qwen and
    DeepSeek. Scoring is stubbed by the reply (``BASELINE_REPLIES``); two programs differ by a ratio of 3 (3 tolerance
    units) unless they are the same id (0). The baselines scorer's GT path refuses L3 (no reply saved), so L3 is no
    output at all, not a hard fail: the outputs come from that scorer's own loop.

    By hand: two-family V4 (GLM vs DeepSeek): S1 0, S2 3. Three-family (vs DeepSeek and Qwen, the larger): GLM S1
    max(0, 3) = 3, S2 max(3, 3) = 3; Qwen S1 3, S2 max(3, 0) = 3. So GLM's one right short output (S1) is flagged by
    three-family V4 and not by two-family. Long: only GLM ran, so neither V4 is defined there; DeepSeek and Qwen long
    are not run, and so is their "all" row; GLM "all" n = 2 short + 2 long. Then the refusal when the baselines
    run's re-scored GLM correct count (1) is not the committed one (2)."""
    from types import SimpleNamespace

    from tariff_compiler.engine.contract import ProbeContext

    root = tmp_path / "root"
    cache = ResponseCache(tmp_path / "responses.sqlite")
    m3 = _baseline_plan(["S1", "S2"], [GLM, DS], "runs/m3-dev")
    plans = {"qwen-short": _baseline_plan(["S1", "S2"], [QWEN], plan_mod.BASELINE_PLANS["qwen-short"][1]),
             "long": _baseline_plan(["L1", "L2", "L3"], [GLM, DS, QWEN], plan_mod.BASELINE_PLANS["long"][1])}
    (root / "prereg").mkdir(parents=True)
    (root / plan_mod.PLAN_FILE).write_text(json.dumps(m3))
    for name, p in plans.items():
        (root / plan_mod.BASELINE_PLANS[name][0]).write_text(json.dumps(p))
    _write_baseline_run(root / "runs/m3-dev", m3, cache)
    _write_baseline_run(root / plans["qwen-short"]["run_dir"], plans["qwen-short"], cache)
    _write_baseline_run(root / plans["long"]["run_dir"], plans["long"], cache, dropped=f"{QWEN},{DS}")
    dev_score = tmp_path / "score.json"
    dev_score.write_text(_committed_b2(1, 1))
    ctx = SimpleNamespace(gt={lab: {"sector": "res", "label": lab} for lab in ("S1", "S2", "L1", "L2", "L3")},
                          panels={"res": None}, docs={"d": []}, rows=SimpleNamespace(meta=lambda _: None),
                          table=SimpleNamespace(price=lambda *_: None))
    monkeypatch.setattr(paths, "ROOT", root)
    monkeypatch.setattr(paths, "RESPONSE_CACHE_DB", tmp_path / "responses.sqlite")
    monkeypatch.setattr(paths, "BILL_CACHE_DB", tmp_path / "bills.sqlite")
    monkeypatch.setattr(plan_mod, "PLAN_PATH", root / plan_mod.PLAN_FILE)
    monkeypatch.setattr(commands.run_mod, "DEV_DIR", root / "runs" / "m3-dev")
    monkeypatch.setattr(commands, "DEV_SCORE", dev_score)
    monkeypatch.setattr(commands, "BillEngine", _NoEngine)
    monkeypatch.setattr(commands, "_scoring", lambda *_: ctx)
    monkeypatch.setattr(commands.score_mod, "score_one", _stub_score_one)
    monkeypatch.setattr(commands.score_mod, "ir_leg", _leg_refusing_l3)
    monkeypatch.setattr(commands.score_mod, "canonicalize", lambda record: record)
    monkeypatch.setattr(ProbeContext, "build", staticmethod(lambda panel, record: record["label"]))
    monkeypatch.setattr(commands, "contract_verdict",
                        lambda engine, label: lambda a, b: (a["id"] == b["id"], 1.0 if a["id"] == b["id"] else 3.0))

    s = commands.dev_baselines(out=tmp_path / "summary.json")
    t = s["table"]
    assert s["sources"]["long-dev"]["dropped_models"] == [QWEN, DS]
    assert {(g, m): t[g][m].get("n", "not_run") for g in ("short", "long", "all") for m in (GLM, DS, QWEN)} == {
        ("short", GLM): 2, ("short", DS): 2, ("short", QWEN): 2,
        ("long", GLM): 2, ("long", DS): "not_run", ("long", QWEN): "not_run",
        ("all", GLM): 4, ("all", DS): "not_run", ("all", QWEN): "not_run"}
    assert [t["short"][m]["correct_at_full_coverage"]["k"] for m in (GLM, DS, QWEN)] == [1, 1, 1]
    assert t["long"][GLM]["correct_at_full_coverage"]["k"] == 1 and t["all"][GLM]["correct_at_full_coverage"]["k"] == 2
    g = t["short"][GLM]
    assert (g["v4_two"]["flags_right"]["k"], g["v4_three"]["flags_right"]["k"]) == (0, 1)  # S1: 0 vs 3 units
    assert (g["v4_two"]["flags_wrong"]["k"], g["v4_three"]["flags_wrong"]["k"]) == (1, 1)  # S2: 3 either way
    assert t["short"][QWEN]["v4_two"] is None and t["short"][QWEN]["v4_three"]["flags_wrong"] == \
        {"k": 1, "n": 1, "rate": 1.0, "wilson95": [0.2065, 1.0]}  # Wilson 95% of 1/1 by hand: 1/(1+1.96^2)
    assert t["long"][GLM]["v4_two"] is None and t["long"][GLM]["v4_three"] is None
    assert t["long"][GLM]["hard_fail"]["k"] == 0  # GLM's long rows are its own outputs, not dropped models' gaps

    dev_score.write_text(_committed_b2(2, 1))
    with pytest.raises(RunRefused) as e:
        commands.dev_baselines(out=tmp_path / "summary2.json")
    assert e.value.reason == "differs_from_committed_score"
