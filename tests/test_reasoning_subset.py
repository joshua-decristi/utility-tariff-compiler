"""The reasoning-effort comparison's sizing rule, its measure of the representative runs and its subset plans, on an
invented root and a fake transport."""

from __future__ import annotations

import copy
import json

import pytest

from tariff_compiler import cli
from tariff_compiler.bench.plan import DEEPSEEK, GLM
from tariff_compiler.devrun import commands
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun import reasoning_plans as rp
from tariff_compiler.devrun.plan import QWEN
from tariff_compiler.devrun.run import run_dev
from tariff_compiler.llm.ledger import Ledger
from tariff_compiler.runs import records
from tariff_compiler.runs.preflight import RunRefused
from test_oracle import _oracle_run
from test_reasoning_representative import OK, _client, _probes, _reprice, _sha, _world, _written
from test_retrieval_plans import Fake

GL, DL, QS, GS, DS, QL = rp.CELLS  # GLM long, DeepSeek long, Qwen short, GLM short, DeepSeek short, Qwen long

# --- the sizing rule by hand ------------------------------------------------------------------------------------------

# core sum 0.022 ($0.033 per N at the 1.5 margin); set 2 sum 0.015 ($0.0225 per N)
CELLS = {GL: 0.002, DL: 0.008, GS: 0.001, DS: 0.006, QS: 0.005, QL: 0.006}


def _sets(*sets: tuple[list, int]) -> list[dict]:
    return [{"cells": [list(c) for c in cells], "n": n} for cells, n in sets]


CORE, SET2 = [GL, DL, QS, GS, DS], [GL, DL, QS]


@pytest.mark.parametrize(("cells", "available", "sets", "chosen", "anecdotal"), [
    (CELLS, 0.70, _sets((CORE, 21)), dict.fromkeys(CORE, 21), False),  # 22 costs 0.726; 0.007 left: no Qwen long
    (CELLS, 0.30, _sets((CORE, 9), (SET2, 13)), dict.fromkeys(SET2, 13), False),  # 14 costs 0.315
    (CELLS, 0.15, _sets((CORE, 4), (SET2, 6)), dict.fromkeys(SET2, 6), True),  # 7 costs 0.1575
    # N capped at 39 (cost 1.287); 0.113 left gives Qwen long 12 (0.108; 13 costs 0.117)
    (CELLS, 1.40, _sets((CORE, 39)), dict.fromkeys(CORE, 39) | {QL: 12}, False),
    # DeepSeek without cells: GLM long, Qwen short, GLM short at 0.012 per N, 25 costs 0.30 exactly
    ({k: v for k, v in CELLS.items() if k[0] != DEEPSEEK}, 0.30, _sets(([GL, QS, GS], 25)),
     dict.fromkeys([GL, QS, GS], 25), False),
    # only Qwen: set 2 is set 1, not evaluated again; N 7 (0.0525; 8 costs 0.06) anecdotal; 0.0025 left, no Qwen long
    ({QS: 0.005, QL: 0.006}, 0.055, _sets(([QS], 7)), {QS: 7}, True),
    # the thresholds at their edges: set 1 at N 10 is not anecdotal (11 costs 0.363) ...
    (CELLS, 0.33, _sets((CORE, 10)), dict.fromkeys(CORE, 10), False),
    # ... set 2 runs at N 5 (0.1125; 6 costs 0.135), set 1 N 3 ...
    (CELLS, 0.1125, _sets((CORE, 3), (SET2, 5)), dict.fromkeys(SET2, 5), True),
    # ... and set 1 runs at N 5 when set 2 is set 1 (0.0375)
    ({QS: 0.005}, 0.0375, _sets(([QS], 5)), {QS: 5}, True),
])
def test_the_sizing_rule_by_hand(cells, available, sets, chosen, anecdotal) -> None:
    sized = rp.size(cells, available)
    assert sized["sets"] == sets
    assert sized["chosen"] == {m: {g: n for (m2, g), n in chosen.items() if m2 == m} for m in {m for m, _ in chosen}}
    assert sized["anecdotal"] is anecdotal
    order = [c for c in rp.CELLS if c in chosen]
    assert [s["name"] for s in sized["sequence"]] == [rp.subset_name(*c) for c in order]


def test_the_sized_dollars_and_the_sequence_by_hand() -> None:
    sized = rp.size(CELLS, 0.70)
    assert sized["sequence"] == [
        {"name": "reasoning-high-glm-long", "sized_usd": 0.063},
        {"name": "reasoning-high-deepseek-long", "sized_usd": 0.252},
        {"name": "reasoning-high-qwen-short", "sized_usd": 0.1575},
        {"name": "reasoning-high-glm-short", "sized_usd": 0.0315},
        {"name": "reasoning-high-deepseek-short", "sized_usd": 0.189},
    ]
    assert sized["sized_usd"] == {GLM: {"long": 0.063, "short": 0.0315}, DEEPSEEK: {"long": 0.252, "short": 0.189},
                                  QWEN: {"short": 0.1575}}


@pytest.mark.parametrize(("cells", "available", "refusal"), [
    (CELLS, 0.10, "subset_unaffordable"),  # set 1 N 3, set 2 N 4
    ({}, 0.70, "no_model_has_cells"),
    ({QL: 0.006}, 0.70, "no_model_has_cells"),  # Qwen long runs only beside a chosen set
    ({GS: 0.001, DS: 0.006}, 0.05, "subset_unaffordable"),  # set 1 N 4; set 2 holds no cell
])
def test_the_sizing_rule_refuses(cells, available, refusal) -> None:
    with pytest.raises(RunRefused) as e:
        rp.size(cells, available)
    assert e.value.reason == refusal


# --- measure on invented representative runs --------------------------------------------------------------------------
#
# Each representative job is one ok attempt of 1,000 prompt and 500 completion tokens with 100 reasoning tokens,
# charged its list $ at these plans' prices and served by the plans' provider: GLM (0.0399 / 0.0815 per 1M)
# 0.00008065, DeepSeek (0.051 / 0.567) 0.0003345, Qwen (0.177 / 0.47) 0.000412. Each primary probe charged $0.001 and
# a failed one $0.0005.

LIST = {GLM: 0.00008065, DEEPSEEK: 0.0003345, QWEN: 0.000412}
PROVIDER = {GLM: "Relace", DEEPSEEK: "Wafer", QWEN: "Alibaba"}
PAID = {f"{k}_primary": OK | {"charged_usd": 0.001} for k in ("glm", "deepseek", "qwen")}


def _att(model: str, index: int = 0, **kw) -> dict:
    return {"index": index, "status": "ok", "finish_reason": "stop", "cached": False, "prompt_tokens": 1000,
            "prompt_tokens_est": 2000, "completion_tokens": 500, "reasoning_tokens": 100,
            "served_by": PROVIDER[model], "charged_usd": LIST[model]} | kw


def _failed(error: str, index: int = 0) -> dict:
    return {"index": index, "status": "failed", "error": error, "served_by": None}


def _rep_world(tmp_path, edits: dict | None = None):
    """The written representative plans and their runs' records; ``edits``: cell -> that job's attempts."""
    osrc, src = _world(tmp_path, _probes(**PAID))
    failed = src.root / rp.PROBE_DIR / "failed"
    failed.mkdir(parents=True)
    (failed / "x-1.json").write_text(json.dumps({"charged_usd": 0.0005}))
    commands.plan_reasoning_representative(src)
    for cell in rp.CELLS:
        p = _written(src)[rp.rep_name(*cell)]
        out = src.root / p["run_dir"]
        out.mkdir(parents=True)
        (out / "run_marker.json").write_text(json.dumps({"status": "completed", "plan_sha256": "p"}))
        attempts = (edits or {}).get(cell, [_att(cell[0])])
        records.write(out, [{"label": p["instances"][0]["label"], "model": cell[0], "sample_index": 0,
                             "attempts": attempts}], lambda r: "B2")
    return osrc, src


def _hand_b2_worst(src, cell) -> float:
    """B2's worst case by hand at 32768: the first call, then a retry whose prompt adds the reply (2 estimator tokens
    per reply token) and the retry template."""
    p = _written(src)[rp.rep_name(*cell)]
    est, ro = p["instances"][0]["prompt_tokens_est"], p["prompt"]["retry_overhead_tokens_est"]
    pin, pout = {GLM: (0.0399, 0.0815), DEEPSEEK: (0.051, 0.567), QWEN: (0.177, 0.47)}[cell[0]]
    return (est * pin + 32768 * pout + (est + 2 * 32768 + ro) * pin + 32768 * pout) / 1e6


def test_measure_by_hand(tmp_path) -> None:
    _, src = _rep_world(tmp_path)
    m = rp.measure(src)
    # GLM charged at 0.0399 in is at its list $ here, though above the roster's 0.0356
    assert m.excluded_after_representative == {} and m.cap_refused_jobs == 0
    assert list(m.cells) == list(rp.CELLS)
    assert [m.cells[c] for c in rp.CELLS] == pytest.approx([LIST[c[0]] for c in rp.CELLS])
    assert m.probe_spend_usd == pytest.approx(0.0035)
    assert m.representative_spend_usd == pytest.approx(0.0016543)
    assert m.available_usd == 0.694846  # 0.70 - 0.0035 - 0.0016543
    assert set(m.representative_plans) == set(m.representative_runs) == {rp.rep_name(*c) for c in rp.CELLS}


@pytest.mark.parametrize(("edits", "excluded"), [
    ({QS: [_att(QWEN, reasoning_tokens=0)], QL: [_att(QWEN, reasoning_tokens=0)]}, {QWEN: ["no_reasoning_at_high"]}),
    ({QS: [_att(QWEN, reasoning_tokens=0)], QL: [_att(QWEN, reasoning_tokens=None)]}, {}),  # unreported, not 0
    ({DS: [_failed("http_400: bad")]}, {DEEPSEEK: ["endpoint_rejected_request:http_400"]}),
    ({GL: [_failed("transport:DeadlineExceeded")]}, {GLM: ["transport_failed_at_high"]}),
    ({DL: [_att(DEEPSEEK, charged_usd=LIST[DEEPSEEK] * 1.02 * 2)], DS: [_att(DEEPSEEK, charged_usd=0.0)]},
     {DEEPSEEK: ["charged_over_list_price"]}),  # 1.02 x the list $ of both calls in all
    ({DL: [_att(DEEPSEEK, charged_usd=LIST[DEEPSEEK] * 1.005)]}, {}),
    # every code that applies, in the rule's order
    ({GL: [_failed("transport:ReadTimeout")], GS: [_att(GLM, reasoning_tokens=0)]},
     {GLM: ["transport_failed_at_high", "no_reasoning_at_high"]}),
])
def test_measure_leaves_out_only_the_model_its_representative_runs_rule_out(tmp_path, edits, excluded) -> None:
    _, src = _rep_world(tmp_path, edits)
    m = rp.measure(src)
    assert m.excluded_after_representative == excluded
    assert {c[0] for c in m.cells} == set(rp.MODELS) - set(excluded)
    for c in rp.CELLS:
        if c[0] not in excluded and c not in edits:
            assert m.cells[c] == pytest.approx(LIST[c[0]])


def test_a_failed_job_counts_at_its_b2_worst_case_and_an_over_list_charge_at_the_charge(tmp_path) -> None:
    _, src = _rep_world(tmp_path / "a", {GL: [_failed("transport:DeadlineExceeded")]})
    m = rp.measure(src)
    worst = _hand_b2_worst(src, GL)
    assert m.representative_spend_usd == pytest.approx(0.0016543 - LIST[GLM] + worst)
    assert m.available_usd == round(0.70 - 0.0035 - m.representative_spend_usd, 6)
    _, src = _rep_world(tmp_path / "b", {DL: [_att(DEEPSEEK, charged_usd=LIST[DEEPSEEK] * 1.03)]})
    m = rp.measure(src)
    assert m.excluded_after_representative == {DEEPSEEK: ["charged_over_list_price"]}
    assert m.representative_spend_usd == pytest.approx(0.0016543 + 0.03 * LIST[DEEPSEEK])
    assert m.cells == pytest.approx({GL: LIST[GLM], QS: LIST[QWEN], GS: LIST[GLM], QL: LIST[QWEN]})


def test_a_model_kept_after_a_failed_or_cap_refused_job_prices_that_cell_at_its_b2_worst_case(tmp_path) -> None:
    refused = {"index": 1, "status": "refused", "error": "InstanceCapExceeded"}
    _, src = _rep_world(tmp_path, {DS: [_failed("http_500: x")], GS: [_att(GLM), refused]})
    m = rp.measure(src)
    assert m.excluded_after_representative == {}
    assert m.cells[DS] == pytest.approx(_hand_b2_worst(src, DS))
    assert m.cells[GS] == pytest.approx(LIST[GLM] + _hand_b2_worst(src, GS))
    assert m.cap_refused_jobs == 1


@pytest.mark.parametrize(("edits", "refusal"), [
    ({QS: [_att(QWEN, served_by="Other")]}, "route_changed"),
    ({DL: [_att(DEEPSEEK, prompt_tokens=2001)]}, "prompt_tokens_over_estimate"),
    ({GS: [_failed("http_402: credits")]}, "representative_call_unauthorized"),
])
def test_measure_refuses_a_broken_representative_run(tmp_path, edits, refusal) -> None:
    _, src = _rep_world(tmp_path, edits)
    with pytest.raises(RunRefused) as e:
        rp.measure(src)
    assert e.value.reason == refusal


def test_the_command_refuses_before_any_representative_plan(tmp_path, monkeypatch, capsys) -> None:
    _, src = _world(tmp_path, probes={})  # no probe record either: the missing plans are refused first
    monkeypatch.setattr(commands.paths, "ROOT", src.root)
    monkeypatch.setattr(commands.wiring, "pinned_bench",
                        lambda: type("B", (), {"split": {"sha256": src.split_sha256}})())
    with pytest.raises(SystemExit) as ex:
        cli.main(["plan-reasoning-subset"])
    assert ex.value.code == 2 and json.loads(capsys.readouterr().err)["refused"] == "representative_plans_missing"


# --- the subset plans -------------------------------------------------------------------------------------------------

SUBSET = [rp.subset_name(*c) for c in rp.CELLS]


def _subset_world(tmp_path):
    osrc, src = _rep_world(tmp_path)
    out = commands.plan_reasoning_subset(src)
    plans = {n: json.loads((src.root / rp.plan_file(n)).read_text()) for n in SUBSET
             if (src.root / rp.plan_file(n)).exists()}
    return osrc, src, out, plans


def test_the_subset_plans_carry_the_sizing_and_pass_the_validator(tmp_path) -> None:
    _, src, out, plans = _subset_world(tmp_path)
    assert list(plans) == SUBSET  # 1,242.3 µ$ per core N: N 39 fits, and Qwen long from what is left
    core = 1.5 * 39 * (2 * LIST[GLM] + 2 * LIST[DEEPSEEK] + LIST[QWEN])
    assert out["sizing"] == {
        "available_usd": 0.694846, "probe_spend_usd": 0.0035, "representative_spend_usd": 0.0016543, "margin": 1.5,
        "cells": {GLM: {"long": LIST[GLM], "short": LIST[GLM]}, DEEPSEEK: {"long": LIST[DEEPSEEK],
                                                                           "short": LIST[DEEPSEEK]},
                  QWEN: {"short": LIST[QWEN], "long": LIST[QWEN]}},
        "excluded_after_representative": {}, "cap_refused_jobs": 0,
        "sets": [{"cells": [list(c) for c in rp.CORE], "n": 39}],
        "chosen": {GLM: {"long": 39, "short": 39}, DEEPSEEK: {"long": 39, "short": 39},
                   QWEN: {"short": 39, "long": 39}},
        "anecdotal": False, "sequence": out["sizing"]["sequence"]}
    assert 0.694846 - core > 1.5 * 39 * LIST[QWEN]
    assert [s["name"] for s in out["sizing"]["sequence"]] == SUBSET
    for (m, g), (name, p) in zip(rp.CELLS, plans.items(), strict=True):
        assert rp.validate_reasoning_plan(p, src.root, src.split_sha256) == [], name
        assert [i["label"] for i in p["instances"]] == sorted(src.labels(g), key=_sha)  # all of N = 39
        assert p["slice_usd"] == 0.694846 and p["models"] == {m: rp.high(m)}
        assert p["sizing"]["sized_usd"] == round(1.5 * 39 * LIST[m], 6)
        b = p["reasoning_effort"]
        assert (b["step"], b["model"], b["group"]) == ("subset", m, g)
        assert b["representative_plans"] == {n: rp._sha256_file(src.root / rp.plan_file(n))
                                             for n in (rp.rep_name(*c) for c in rp.CELLS)}
    # a second write rewrites nothing
    commands.plan_reasoning_subset(src)
    assert {n: json.loads((src.root / rp.plan_file(n)).read_text()) for n in SUBSET} == plans


def test_the_subset_takes_the_first_instances_of_the_population_in_sha256_order(tmp_path) -> None:
    labels = [f"s{i}" for i in range(9)]
    src = rp.ReasoningSources(tmp_path, "s", {}, {"short": [{"label": lab} for lab in labels], "long": []}, {}, {})
    by_sha = sorted(labels, key=_sha)
    assert by_sha[:4] != sorted(labels)[:4]  # the order matters for these labels
    assert rp.subset_labels(src, "short", 4) == by_sha[:4]
    assert rp.subset_labels(src, "short", 39) == by_sha


def _drop_first(p: dict, src) -> None:
    """The cell's first instance dropped and the plan repriced: N = 39 asks for both."""
    p["instances"] = p["instances"][1:]
    _reprice(p)
    p["slice_usd"] = p["sizing"]["available_usd"]


@pytest.mark.parametrize(("change", "problems"), [
    (lambda p, s: p["sizing"]["cells"][GLM].update(long=p["sizing"]["cells"][GLM]["long"] * 2), ["sizing_mismatch"]),
    (lambda p, s: p["sizing"]["chosen"][GLM].update(long=20), ["sizing_mismatch"]),
    (lambda p, s: p["sizing"].update(anecdotal=True), ["sizing_mismatch"]),
    (lambda p, s: p["sizing"].update(sized_usd=0.001), ["sizing_mismatch"]),
    (_drop_first, ["instances_not_the_rule's"]),
    (lambda p, s: p.update(slice_usd=0.7), ["sized_over_slice"]),  # above the available $
    (lambda p, s: p.update(slice_usd=0.001), ["sized_over_slice"]),  # below its sized $
    (lambda p, s: p["reasoning_effort"].update(step="representative"), ["step_changed"]),
    (lambda p, s: p.pop("sizing"), ["sizing_mismatch"]),
])
def test_the_validator_rederives_a_subset_plans_sizing(tmp_path, change, problems) -> None:
    _, src, _, plans = _subset_world(tmp_path)
    p = copy.deepcopy(plans[rp.subset_name(GLM, "long")])
    change(p, src)
    assert rp.validate_reasoning_plan(p, src.root, src.split_sha256) == problems


def test_a_written_subset_plan_runs_to_completion_on_the_fake_transport(tmp_path) -> None:
    osrc, src, _, plans = _subset_world(tmp_path / "w")
    plan = plans[rp.subset_name(DEEPSEEK, "long")]
    headroom = 0.03  # above the plan's sized $, below its worst case
    assert plan["sizing"]["sized_usd"] < headroom < plan["worst_case_usd"]["total"]
    led = Ledger(tmp_path / "ledger.sqlite")
    led.set_budget(rp.EXPERIMENT, headroom)
    t = Fake()
    deps = _oracle_run(tmp_path, osrc, plan, t, led)
    deps.client = _client(tmp_path, t, led, rp.plan_prices(plan))
    out = run_dev(deps, workers=1, validate=commands.plan_validator(plan))
    assert (out["jobs"], out["complete"]) == (2, True)
    assert json.loads((tmp_path / "run" / "run_marker.json").read_text())["status"] == "completed"
    assert all((b["model"], b["reasoning"], b["max_tokens"]) == (DEEPSEEK, {"effort": "high"}, 32768)
               for b in t.calls)
    assert plan_mod.DevPlan.from_json(plan).sized_usd == plan["sizing"]["sized_usd"]
