"""Scoring path in URDB-JSON space: canonicalization, padding, PySAM subprocess, the scoring contract,
materiality, mutation operators and identity re-encodings. Real PySAM runs (fast, offline).

Expected values are hand-computed from the contract's rules and the tariff numbers, never read
back from the code.
"""

from __future__ import annotations

import copy
import json
import sqlite3
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from tariff_compiler.engine import sensitivity as sens
from tariff_compiler.engine.canon import NotScorable, canonicalize, lossy_reasons
from tariff_compiler.engine.contract import (
    ProbeContext,
    Profile,
    applicability_scale,
    compare,
    is_material,
    rung,
    score,
)
from tariff_compiler.engine.engine import BillEngine, EngineError, Job
from tariff_compiler.engine.mutate import identity_encodings, material_mutants
from tariff_compiler.engine.sensitivity import summarize

FX = json.loads((Path(__file__).parent / "fixtures" / "pnm_1a.json").read_text())
PNM = copy.deepcopy(FX["record"])
PNM["fixedchargefirstmeter"] = 10.94  # the printed value (as the GT-R filter admitted it)
FLAT = [[0] * 24 for _ in range(12)]


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    e = BillEngine(cache_path=tmp_path_factory.mktemp("c") / "bills.sqlite", workers=2)
    yield e
    e.close()


@pytest.fixture(scope="module")
def panel(tmp_path_factory) -> list[Profile]:
    d = tmp_path_factory.mktemp("panel")
    hours = np.arange(8760)
    shapes = {"const1kw": np.full(8760, 1.0), "evening": 0.6 + 0.8 * ((hours % 24) >= 17) * ((hours % 24) < 22)}
    out = []
    for name, arr in shapes.items():
        np.save(d / f"{name}.npy", arr)
        out.append(Profile(name, str(d / f"{name}.npy"), arr))
    return out


def test_unit_canonicalization_worked_examples():
    c = canonicalize({"fixedchargefirstmeter": 0.40, "fixedchargeunits": "$/day"})
    assert c["fixed_monthly"] == pytest.approx(12.1667, abs=1e-4)  # worked example: $0.40/day -> $12.1667/month
    assert canonicalize({"fixedchargefirstmeter": 120, "fixedchargeunits": "$/year"})["fixed_monthly"] == pytest.approx(10.0)
    assert canonicalize({"fixedchargefirstmeter": 950, "fixedchargeunits": "¢/month"})["fixed_monthly"] == pytest.approx(9.50)
    assert canonicalize({"mincharge": 500, "minchargeunits": "¢/month"})["min_monthly"] == pytest.approx(5.00)
    assert canonicalize({"mincharge": 0.5, "minchargeunits": "$/day"})["min_monthly"] == pytest.approx(15.2083, abs=1e-4)
    c = canonicalize({"energyratestructure": [[{"rate": 11.873, "currency": "¢", "adj": 0.02}]],
                      "energyweekdayschedule": FLAT, "energyweekendschedule": FLAT})
    assert c["energy"]["tiers"] == [[(1e38, pytest.approx(0.11873))]]  # cents -> dollars; adj dropped (base only)
    with pytest.raises(NotScorable, match="lossy"):
        canonicalize({"energyratestructure": [[{"rate": 0.1, "unit": "kWh daily"}]], "energyweekdayschedule": FLAT})


def test_pysam_bills_match_hand_computed_pnm_1a(engine, panel):
    bills = engine.bills(canonicalize(PNM), [Job(panel[0].path)])[0]
    jan = 10.94 + 450 * 0.0822519 + (744 - 450) * 0.1176461  # 744 kWh non-summer
    jul = 10.94 + 450 * 0.0822519 + (744 - 450) * 0.1363443  # summer second block
    feb = 10.94 + 450 * 0.0822519 + (672 - 450) * 0.1176461
    assert bills[[0, 1, 6]] == pytest.approx([jan, feb, jul], abs=1e-6)


def test_pysam_bills_match_hand_computed_tou_demand_weekend_seasonal_and_minimum(engine, tmp_path):
    """Pins the PySAM field mapping for the components the PNM record lacks: TOU demand, weekend
    schedules that differ from weekday ones, seasonal flatdemandmonths, and a binding minimum.

    Calendar facts (2018, the year PySAM's 8760 starts on: Jan 1 = Monday): Jan has 23 weekdays and
    8 weekend days, Feb 20 + 8, Jul 22 + 9 (Jul 1 = Sunday).
    """
    days = np.arange(8760) // 24
    weekend_heavy = np.where(days % 7 < 5, 1.0, 2.0)  # 1 kW on weekdays, 2 kW on weekends, every hour
    np.save(tmp_path / "wh.npy", weekend_heavy)
    peak = [[0] * 16 + [1] * 5 + [0] * 3 for _ in range(12)]  # weekday on-peak 16:00-21:00
    summer = [1 if 5 <= m <= 8 else 0 for m in range(12)]  # Jun..Sep
    rec = {"fixedchargefirstmeter": 5.0, "fixedchargeunits": "$/month",
           "energyratestructure": [[{"rate": 0.10}], [{"rate": 0.30}], [{"rate": 0.05}]],
           "energyweekdayschedule": peak, "energyweekendschedule": [[2] * 24 for _ in range(12)],
           "demandratestructure": [[{"rate": 2.0}], [{"rate": 5.0}]],
           "demandweekdayschedule": peak, "demandweekendschedule": FLAT,
           "flatdemandstructure": [[{"rate": 3.0}], [{"rate": 6.0}]], "flatdemandmonths": summer}
    weekday_energy = 19 * 1 * 0.10 + 5 * 1 * 0.30  # $3.40 per weekday
    weekend_energy = 24 * 2 * 0.05  # $2.40 per weekend day (weekend-only period 2)
    tou_demand = 2 * 2.0 + 1 * 5.0  # off-peak period peaks at 2 kW (weekends); on-peak only sees weekdays (1 kW)
    expected = [5.0 + n_wd * weekday_energy + n_we * weekend_energy + tou_demand + 2 * flat
                for n_wd, n_we, flat in ((23, 8, 3.0), (20, 8, 3.0), (22, 9, 6.0))]  # Jan, Feb, Jul
    bills = engine.bills(canonicalize(rec), [Job(str(tmp_path / "wh.npy"))])[0]
    assert bills[[0, 1, 6]] == pytest.approx(expected, abs=1e-6)  # 117.40, 107.20, 122.40

    # Minimum charge (no fixed charge, so "a floor on the monthly bill" is unambiguous): $0.05/kWh on a
    # constant 1 kW load is Jan 744 kWh = $37.20 (above the $37 floor), Feb 672 kWh = $33.60 and
    # Apr 720 kWh = $36.00 (both lifted to $37.00).
    np.save(tmp_path / "c1.npy", np.full(8760, 1.0))
    floor = {"mincharge": 37.0, "minchargeunits": "$/month", "energyratestructure": [[{"rate": 0.05}]],
             "energyweekdayschedule": FLAT, "energyweekendschedule": FLAT}
    bills = engine.bills(canonicalize(floor), [Job(str(tmp_path / "c1.npy"))])[0]
    assert bills[[0, 1, 3]] == pytest.approx([37.20, 37.00, 37.00], abs=1e-6)


def test_padding_is_bill_neutral_and_non_padable_is_refused(engine, panel):
    tou = [[0] * 12 + [1] * 12 for _ in range(12)]
    implicit = {"energyratestructure": [[{"rate": 0.10, "max": 300}, {"rate": 0.20}], [{"rate": 0.30}]],
                "energyweekdayschedule": tou, "energyweekendschedule": tou}
    explicit = copy.deepcopy(implicit)
    explicit["energyratestructure"][1] = [{"rate": 0.30, "max": 300}, {"rate": 0.30}]
    jobs = [Job(p.path) for p in panel]
    assert engine.bills(canonicalize(implicit), jobs) == pytest.approx(engine.bills(canonicalize(explicit), jobs), abs=1e-9)
    bad = copy.deepcopy(implicit)
    bad["energyratestructure"][1] = [{"rate": 0.30, "max": 500}, {"rate": 0.40}]
    with pytest.raises(NotScorable, match="non_padable"):
        canonicalize(bad)


def test_panel_tolerance_is_max_half_percent_or_fifty_cents(engine, panel):
    ctx = ProbeContext.build(panel)
    gt = canonicalize(PNM)
    for delta, correct in ((0.40, True), (0.60, False)):
        cand = copy.deepcopy(PNM)
        cand["fixedchargefirstmeter"] = 10.94 + delta
        assert compare(engine, gt, canonicalize(cand), ctx).correct is correct, delta


@pytest.mark.parametrize("cand_fixed,correct", [
    (1004.90, True),   # $4.90 apart: over the $0.50 floor, inside 0.5% x $1004.90 = $5.0245
    (1005.10, False),  # $5.10 apart: outside 0.5% x $1005.10 = $5.0255
    (1005.02, True),   # candidate is the larger bill: eps = $5.0251 > $5.02 (GT-only eps would be $5.00)
    (995.01, True),    # GT is the larger bill: eps = $5.00 > $4.99 (candidate-only eps would be $4.975)
])
def test_panel_tolerance_relative_part_binds_on_large_bills(engine, panel, cand_fixed, correct):
    """Fixed-charge-only programs: every panel bill is exactly the fixed charge, so eps = 0.5% x the larger bill."""
    gt = canonicalize({"fixedchargefirstmeter": 1000.0, "fixedchargeunits": "$/month"})
    cand = canonicalize({"fixedchargefirstmeter": cand_fixed, "fixedchargeunits": "$/month"})
    assert compare(engine, gt, cand, ProbeContext.build(panel)).correct is correct


def test_differential_probes_catch_hour_errors_hidden_in_panel_bills(engine, panel, tmp_path):
    tiny = np.full(8760, 0.05)
    np.save(tmp_path / "tiny.npy", tiny)
    ctx = ProbeContext.build([Profile("tiny", str(tmp_path / "tiny.npy"), tiny)])
    tou = [[0] * 16 + [1] * 5 + [0] * 3 for _ in range(12)]
    gt = {"fixedchargefirstmeter": 1000.0, "fixedchargeunits": "$/month",
          "energyratestructure": [[{"rate": 0.10}], [{"rate": 0.30}]], "energyweekdayschedule": tou, "energyweekendschedule": FLAT}
    wrong = copy.deepcopy(gt)
    wrong["energyweekdayschedule"] = [[0] * 17 + [1] * 5 + [0] * 2 for _ in range(12)]  # window shifted +1 h
    v = compare(engine, canonicalize(gt), canonicalize(wrong), ctx)
    assert v.panel_ratio <= 1.0 < v.probe_ratio and not v.correct


@pytest.mark.parametrize("field,value,correct,immaterial", [
    ("rate", 0.103, True, True),     # 0.003 / 0.103 = 2.9% < 4.0%: bill-immaterial, scored correct and counted
    ("rate", 0.105, False, False),   # 0.005 / 0.105 = 4.8% >= 4.0%: material, the bills decide (incorrect)
    ("rate", 0.10, True, False),     # no difference at all: correct, not an immaterial *error*
    ("fixed", 0.40, True, True),     # fixed charge $0.40/month apart < $0.50: immaterial
    ("fixed", 0.60, False, False),   # $0.60 >= $0.50: material, and outside the panel eps of $0.50
])
def test_bill_immaterial_errors_are_scored_correct_and_counted(engine, panel, field, value, correct, immaterial):
    """Scoring contract: price differences below 4.0% relative and fixed/minimum differences below $0.50/month are
    "scored correct by design and counted". On the constant 1 kW profile a 3% error is still visible in the
    bills (Jan: 744 kWh x $0.003 = $2.23 > eps = max(0.5% x $76.63, $0.50) = $0.50), so only the
    materiality rule can make it correct."""
    gt = {"fixedchargefirstmeter": 10.0, "fixedchargeunits": "$/month",
          "energyratestructure": [[{"rate": 0.10}]], "energyweekdayschedule": FLAT, "energyweekendschedule": FLAT}
    cand = copy.deepcopy(gt)
    if field == "rate":
        cand["energyratestructure"][0][0]["rate"] = value
    else:
        cand["fixedchargefirstmeter"] = 10.0 + value
    v = score(engine, canonicalize(gt), canonicalize(cand), ProbeContext.build(panel))
    assert (v.correct, v.bill_immaterial) == (correct, immaterial)
    if (field, value) == ("rate", 0.103):
        assert v.panel_ratio > 1.0  # the bills alone disagree; the verdict is the materiality rule's


def test_materiality_threshold_and_mutant_labels(engine, panel):
    ctx = ProbeContext.build(panel)
    gt = canonicalize(PNM)
    for factor, material in ((1.03, False), (1.05, True)):
        m = copy.deepcopy(PNM)
        m["energyratestructure"][0][1]["rate"] *= factor
        assert is_material(gt, canonicalize(m))[0] is material, factor
    for field, base in (("fixedchargefirstmeter", 10.94), ("mincharge", 0.0)):  # fixed/min < $0.50/month immaterial
        for delta, material in ((0.40, False), (0.60, True)):
            m = copy.deepcopy(PNM) | {"minchargeunits": "$/month"}
            m[field] = base + delta
            assert is_material(gt, canonicalize(m))[0] is material, (field, delta)
    rows = []
    for name, mut in material_mutants(PNM, on_page=[]) + identity_encodings(PNM):
        cand = canonicalize(mut)
        v = compare(engine, gt, cand, ctx)
        rows.append({"label": "pnm", "kind": "identity" if name.startswith("identity") else "mutant",
                     "op": name if name.startswith("identity") else name.split(":")[0],
                     "material": is_material(gt, cand)[0], "correct": v.correct, "disagreement": v.disagreement,
                     "worst": v.worst, "max_rel_change": 0})
    s = summarize(rows)
    assert s["identity_correct_rate"] == 1.0 and s["identity_encodings"] == 4
    assert s["material_mutants"] >= 4 and s["material_incorrect_rate"] == 1.0 and s["passed"]


def test_identity_encodings_are_genuine_re_encodings():
    names = {n for n, _ in identity_encodings(PNM)}
    assert names == {"identity:fixed_per_day", "identity:energy_cents", "identity:tier_padding", "identity:reorder:energy"}
    enc = dict(identity_encodings(PNM))
    assert canonicalize(enc["identity:fixed_per_day"])["fixed_monthly"] == pytest.approx(10.94, abs=1e-9)
    rates = lambda r: [x for t in canonicalize(r)["energy"]["tiers"] for tier in t for x in tier]  # noqa: E731
    assert rates(enc["identity:energy_cents"]) == pytest.approx(rates(PNM), rel=1e-12)
    reorder = enc["identity:reorder:energy"]
    assert reorder["energyratestructure"][0] == PNM["energyratestructure"][1]
    assert reorder["energyweekdayschedule"][6][0] == 1 - PNM["energyweekdayschedule"][6][0]


def test_mutation_operators_produce_the_documented_changes():
    tou = [[0] * 16 + [1] * 5 + [0] * 3 for _ in range(12)]
    r = {"energyratestructure": [[{"rate": 0.1, "max": 500}, {"rate": 0.12}], [{"rate": 0.3, "max": 500}, {"rate": 0.32}]],
         "energyweekdayschedule": tou, "energyweekendschedule": FLAT}
    muts = dict(material_mutants(r, on_page=[Decimal("600"), Decimal("450")]))
    assert muts["tou_shift:energy:16:+1"]["energyweekdayschedule"][0][16] == 0
    assert muts["tou_shift:energy:16:-1"]["energyweekdayschedule"][0][15] == 1
    assert muts["breakpoint_move:500->450"]["energyratestructure"][1][0]["max"] == 450  # moved in every period
    swaps = [k for k in muts if k.startswith("constant_swap")]
    assert len(swaps) == 3


def test_applicability_scaling_respects_listed_ranges():
    load = np.full(8760, 10.0)  # 10 kW peak, 7440 kWh in a 31-day month
    assert applicability_scale(load, {}) == 1.0
    assert applicability_scale(load, {"peakkwcapacitymax": 5}) == pytest.approx(0.45)
    assert applicability_scale(load, {"peakkwcapacitymin": 50}) == pytest.approx(5.5)


def test_engine_timeout_kills_and_recovers(panel):
    with BillEngine(workers=1, timeout_s=0.0001) as e:
        with pytest.raises(EngineError) as ei:
            e.bills(canonicalize(PNM), [Job(panel[0].path)] * 50)
        assert ei.value.reason == "timeout"
        e.timeout_s = 60
        assert e.bills(canonicalize(PNM), [Job(panel[0].path)]).shape == (1, 12)


def test_bill_cache_reuses_program_probe_results(tmp_path, panel):
    with BillEngine(cache_path=tmp_path / "b.sqlite", workers=1) as e:
        e.bills(canonicalize(PNM), [Job(panel[0].path)])
        e.bills(canonicalize(PNM), [Job(panel[0].path)])
        assert (e.stats["simulations"], e.stats["cache_hits"]) == (1, 1)


def test_cache_replay_projects_compute_gate_from_recorded_cold_timing(tmp_path, panel):
    """A run replayed wholly from the bill cache must project the same gate as the cold run
    (regression: the replay used its own 0 s timing and projected 0.0 CPU-h)."""
    cache = tmp_path / "b.sqlite"
    summaries, stats = [], []
    for _ in range(2):  # cold, then a fresh engine replaying from the same cache file
        with BillEngine(cache_path=cache, workers=1) as e:
            _, s = sens.run([PNM], lambda _s: panel, lambda _l: [Decimal("10.94")], e, threads=1)
        summaries.append(s)
        stats.append(e.stats)
    cold_rt, replay_rt = (s["runtime"] for s in summaries)
    cold, replay = cold_rt["this_run"], replay_rt["this_run"]
    assert stats[0]["jobs"] == stats[0]["simulations"] + stats[0]["cache_hits"] == stats[1]["cache_hits"]
    assert cold["simulations"] > 0 and cold["worker_sim_seconds"] > 0
    assert replay["simulations"] == 0 and replay["worker_sim_seconds"] == 0.0
    assert replay["cache_hits"] == cold["simulations"] + cold["cache_hits"]  # every job of the cold run, once
    assert replay["seconds_per_simulation"] is None  # nothing simulated now: no figure, not 0 s
    # The cold block is what the cold run measured, and a replay reproduces it (regression: a replay
    # rewrote the committed artifact with 0 simulations / 0.0 worker seconds and lost the cold figures).
    assert cold_rt["cold"]["simulations"] == cold["simulations"]  # each distinct row counted once
    assert cold_rt["cold"]["worker_sim_seconds"] == pytest.approx(cold["worker_sim_seconds"], abs=1.1e-3)
    assert cold_rt["cold"]["seconds_per_simulation"] == pytest.approx(cold["seconds_per_simulation"], abs=2e-6)
    assert replay_rt["cold"]["simulations"] == cold_rt["cold"]["simulations"]
    assert replay_rt["cold"]["jobs_per_comparison"] == cold_rt["cold"]["jobs_per_comparison"]
    assert replay_rt["cold"]["worker_sim_seconds"] == pytest.approx(cold_rt["cold"]["worker_sim_seconds"], abs=1.1e-3)
    assert replay_rt["cold"]["seconds_per_simulation"] == pytest.approx(cold_rt["cold"]["seconds_per_simulation"], abs=2e-6)
    assert replay_rt["cold"]["seconds_per_simulation"] > 0
    gates = [sens.compute_gate(s, test_instances=10**6) for s in summaries]
    assert gates[1]["projected_cpu_hours"] == pytest.approx(gates[0]["projected_cpu_hours"], abs=0.01)
    assert gates[1]["projected_cpu_hours"] > 0 and gates[1]["fits_one_night"] is False  # 10^6 instances: too big
    # The written artifact is what a replay reproduces: the replay's file is byte-identical to the cold
    # run's (regression: this_run.wall_seconds dirtied the committed sensitivity.json on every replay).
    for i, s in enumerate(summaries):
        sens.write_artifact(tmp_path / f"s{i}.json", s | {"compute_gate": gates[i]})
    written = [json.loads((tmp_path / f"s{i}.json").read_text()) for i in range(2)]
    assert (tmp_path / "s0.json").read_bytes() == (tmp_path / "s1.json").read_bytes()
    assert "this_run" not in written[1]["runtime"] and written[1]["runtime"]["cold"] == replay_rt["cold"]
    assert "this_run" in replay_rt  # the returned summary keeps it for the CLI printout


def test_compute_gate_fails_without_any_timing():
    rt = {"workers": 4, "cold": {"simulations": 0, "worker_sim_seconds": 0.0, "seconds_per_simulation": None,
                                  "jobs_per_comparison": 40.0}}
    g = sens.compute_gate({"runtime": rt}, test_instances=284)
    assert (g["fits_one_night"], g["projected_cpu_hours"], g["projected_simulations"]) == (False, None, 284 * 15 * 4 * 40)


@pytest.mark.parametrize("budget_hours,fits", [(0.01, True), (0.008, False)])
def test_compute_gate_compares_projected_wall_hours_with_budget(budget_hours, fits):
    # 100 instances x 15 candidates x 4 comparisons x 10 jobs = 60,000 simulations x 1 ms = 1/60 CPU-h,
    # over 2 workers = 1/120 h = 0.00833 h of wall clock.
    rt = {"workers": 2, "cold": {"simulations": 5, "worker_sim_seconds": 0.005, "seconds_per_simulation": 0.001,
                                  "jobs_per_comparison": 10.0}}
    g = sens.compute_gate({"runtime": rt}, test_instances=100, budget_hours=budget_hours)
    assert (g["projected_simulations"], g["projected_cpu_hours"], g["projected_wall_hours"]) == (60_000, 0.02, 0.01)
    assert g["fits_one_night"] is fits


def test_pre_timing_cache_file_is_migrated(tmp_path, panel):
    cache = tmp_path / "old.sqlite"
    con = sqlite3.connect(cache)
    con.execute("CREATE TABLE bills (program TEXT, job TEXT, bills TEXT, PRIMARY KEY (program, job))")
    con.close()
    with BillEngine(cache_path=cache, workers=1) as e:
        assert e.cold_timing() == (0, 0.0)  # nothing timed yet
        e.bills(canonicalize(PNM), [Job(panel[0].path)])
    with BillEngine(cache_path=cache, workers=1) as e:
        e.bills(canonicalize(PNM), [Job(panel[0].path)])
        assert (e.stats["cache_hits"], e.stats["cache_hits_timed"]) == (1, 1)
        n, seconds = e.cold_timing()
        assert n == 1 and seconds > 0


@pytest.mark.parametrize("gap,expected", [(0.05, (5, False)), (0.02, (10, False)), (0.004, (80, False)), (0.001, (160, True))])
def test_rung_is_smallest_ladder_step_resolving_four_times_the_floor(gap, expected):
    assert rung(gap) == expected  # |dp| x rung >= 4 x $0.05 on the ladder 5..160, capped and logged


def _tiny_ctx(tmp_path):
    tiny = np.full(8760, 0.05)  # ~37 kWh/month: below every breakpoint, negligible demand
    np.save(tmp_path / "tiny.npy", tiny)
    return ProbeContext.build([Profile("tiny", str(tmp_path / "tiny.npy"), tiny)])


def test_tier_probes_catch_breakpoint_moves_hidden_in_panel_bills(engine, tmp_path):
    gt = {"energyratestructure": [[{"rate": 0.10, "max": 500}, {"rate": 0.12}]], "energyweekdayschedule": FLAT, "energyweekendschedule": FLAT}
    moved = copy.deepcopy(gt)
    moved["energyratestructure"][0][0]["max"] = 450
    v = compare(engine, canonicalize(gt), canonicalize(moved), _tiny_ctx(tmp_path))
    assert v.panel_ratio <= 1.0 < v.probe_ratio and v.worst.startswith("tier:")


def test_hour_probes_come_from_both_programs_boundaries(engine, tmp_path):
    """Probes use the union of both programs' boundaries. GT is flat, so only the candidate's
    extra 16:00-17:00 weekday window reveals the wrong_period error."""
    gt = {"energyratestructure": [[{"rate": 0.10}], [{"rate": 0.30}]], "energyweekdayschedule": FLAT, "energyweekendschedule": FLAT}
    extra = copy.deepcopy(gt)
    extra["energyweekdayschedule"] = [[0] * 16 + [1] + [0] * 7 for _ in range(12)]
    v = compare(engine, canonicalize(gt), canonicalize(extra), _tiny_ctx(tmp_path))
    assert v.panel_ratio <= 1.0 < v.probe_ratio and v.worst.startswith("hour:weekday:")


def test_weekend_hour_probes_sit_on_weekend_days(engine, tmp_path):
    """Weekday windows agree; only the weekend window is shifted +1 h. Only an impulse placed on
    weekend days can see it."""
    tou = [[0] * 16 + [1] * 5 + [0] * 3 for _ in range(12)]
    gt = {"energyratestructure": [[{"rate": 0.10}], [{"rate": 0.30}]], "energyweekdayschedule": tou, "energyweekendschedule": tou}
    shifted = copy.deepcopy(gt)
    shifted["energyweekendschedule"] = [[0] * 17 + [1] * 5 + [0] * 2 for _ in range(12)]
    v = compare(engine, canonicalize(gt), canonicalize(shifted), _tiny_ctx(tmp_path))
    assert v.panel_ratio <= 1.0 < v.probe_ratio and v.worst.startswith("hour:weekend:")


def test_demand_probes_catch_demand_rate_errors_hidden_in_panel_bills(engine, tmp_path):
    gt = {"flatdemandstructure": [[{"rate": 10.0}]], "flatdemandmonths": [0] * 12}
    wrong = {"flatdemandstructure": [[{"rate": 15.0}]], "flatdemandmonths": [0] * 12}
    v = compare(engine, canonicalize(gt), canonicalize(wrong), _tiny_ctx(tmp_path))
    assert v.panel_ratio <= 1.0 < v.probe_ratio and v.worst.startswith("demand:")


def test_demand_probes_spike_every_demand_period_including_weekend_only_ones(engine, tmp_path):
    """Every demand period gets a spike. Weekday periods 0/1 split at 16:00; period 2 exists only on
    weekends and only its rate is wrong ($10 vs $15/kW). Boundary hours are all weekday hours, so only a
    weekend spike can see it; the tiny profile's 0.05 kW peak hides it in the panel ($0.25 < $0.50)."""
    wd = [[0] * 16 + [1] * 8 for _ in range(12)]
    we = [[2] * 24 for _ in range(12)]
    gt = {"demandratestructure": [[{"rate": 2.0}], [{"rate": 5.0}], [{"rate": 10.0}]],
          "demandweekdayschedule": wd, "demandweekendschedule": we}
    wrong = copy.deepcopy(gt)
    wrong["demandratestructure"][2][0]["rate"] = 15.0
    v = compare(engine, canonicalize(gt), canonicalize(wrong), _tiny_ctx(tmp_path))
    assert v.panel_ratio <= 1.0 < v.probe_ratio and v.worst.startswith("demand:weekend:")


def test_flat_price_errors_are_sized_from_the_materiality_floor(engine, tmp_path):
    """No adjacent gaps: the probe must still resolve a just-material (5%) price error."""
    gt = {"fixedchargefirstmeter": 1000.0, "fixedchargeunits": "$/month", "energyratestructure": [[{"rate": 0.10}]], "energyweekdayschedule": FLAT, "energyweekendschedule": FLAT}
    wrong = copy.deepcopy(gt)
    wrong["energyratestructure"][0][0]["rate"] = 0.105
    v = compare(engine, canonicalize(gt), canonicalize(wrong), _tiny_ctx(tmp_path))
    assert v.panel_ratio <= 1.0 < v.probe_ratio


@pytest.mark.parametrize("flagged,identity_ok,passed", [(19, 5, True), (18, 5, False), (20, 4, False)])
def test_sensitivity_gate_is_95pct_material_mutants_and_100pct_identities(flagged, identity_ok, passed):
    def row(kind, correct, material=True):
        return {"label": "r", "kind": kind, "op": "op", "material": material, "correct": correct,
                "disagreement": 0, "worst": "", "max_rel_change": 0}
    rows = [row("mutant", i >= flagged) for i in range(20)] + [row("mutant", True, material=False)]
    rows += [row("identity", i < identity_ok) for i in range(5)]
    s = summarize(rows)
    assert (s["passed"], s["immaterial_excluded"], s["material_mutants"]) == (passed, 1, 20)


def test_identities_and_material_mutants_without_a_label_count_as_failures():
    """The sensitivity test requires 100% of identity re-encodings labeled correct: one the scorer cannot score
    (NotScorable, EngineError) is not labeled correct. Likewise a material mutant that errored was not labeled
    incorrect."""
    ok = {"label": "r", "op": "op", "material": True, "disagreement": 0, "worst": "", "max_rel_change": 0}
    rows = [ok | {"kind": "mutant", "correct": False} for _ in range(20)]
    rows += [ok | {"kind": "identity", "correct": True}]
    s = summarize(rows)
    assert (s["passed"], s["identity_correct_rate"], s["material_incorrect_rate"]) == (True, 1.0, 1.0)
    for extra in ({"kind": "identity", "op": "identity:energy_cents", "outcome": "unscorable:non_padable"},
                  {"kind": "identity", "op": "identity:tier_padding", "outcome": "engine_error:timeout"}):
        s = summarize(rows + [{"label": "r"} | extra])
        assert (s["passed"], s["identity_encodings"], s["identity_correct_rate"]) == (False, 2, 0.5), extra
    s = summarize(rows + [ok | {"kind": "mutant", "outcome": "engine_error:timeout"}])  # 20 / 21 = 95.2%
    assert (s["material_mutants"], s["material_labeled_incorrect"], s["material_incorrect_rate"]) == (21, 20, 0.9524)
    # The errored material mutant is neither immaterial nor missing from the per-operator breakdown.
    assert s["immaterial_excluded"] == 0
    assert sum(c.get("material", 0) for c in s["by_operator"].values()) == s["material_mutants"] == 21
    assert s["by_operator"]["op"].get("material_unlabeled") == 1
    # An errored immaterial mutant is still an immaterial exclusion.
    s = summarize(rows + [ok | {"kind": "mutant", "material": False, "outcome": "engine_error:timeout"}])
    assert (s["material_mutants"], s["immaterial_excluded"], s["by_operator"]["op"]["immaterial"]) == (20, 1, 1)


@pytest.mark.parametrize("extra,reason", [
    ({"lookbackpercent": 0.8}, "ratchet"),
    ({"lookbackmonth3": "True"}, "ratchet"),
    ({"coincidentratestructure": [[{"rate": 2.0}]]}, "coincident_demand"),
    ({"demandreactivepowercharge": 0.5}, "reactive_power"),
    ({"energyratestructure": [[{"rate": 0.1, "unit": "kWh/kW"}]]}, "energy_unit:kWh/kW"),
    ({"flatdemandstructure": [[{"rate": 5.0}]], "flatdemandunit": "kVA"}, "flatdemandunit:kVA"),
    ({"demandratestructure": [[{"rate": 5.0, "unit": "hp"}]]}, "demand_unit:hp"),
    ({"mincharge": 120.0, "minchargeunits": "$/year"}, "min_unit:$/year"),
    ({"fixedchargefirstmeter": 5.0, "fixedchargeunits": None}, "fixed_unit:None"),
])
def test_urdb_field_lossy_detector(extra, reason):
    base = {"energyratestructure": [[{"rate": 0.1}]], "energyweekdayschedule": FLAT, "energyweekendschedule": FLAT}
    assert reason in lossy_reasons(base | extra)
    assert lossy_reasons(base) == []
