"""IR v0 (spec §7.1, ADR-001): V0 schema, period-rule expansion (property tests), projection P through the one
scoring path, the URDB importer, its drop report and the round-trip test (spec §7.3).

Expected values are hand-derived from the spec's rules and the fixtures' numbers, never read back from the code.
Real-data tests are batch-only (R1): they assert counts and print a label and a reason code on failure.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tariff_compiler import paths
from tariff_compiler.compiler.parse import parse_ir
from tariff_compiler.engine.canon import canonicalize, lossy_reasons
from tariff_compiler.engine.contract import ProbeContext, Profile
from tariff_compiler.engine.engine import BillEngine, Job
from tariff_compiler.ir import model
from tariff_compiler.ir.expand import DAYTYPES, expand, rule_hours
from tariff_compiler.ir.importer import ImportFailed, ImportResult, import_record, row_runs, rules_for, seasons_from
from tariff_compiler.ir.model import RateProgram
from tariff_compiler.ir.project import ProjectionError, canonical, to_urdb
from tariff_compiler.ir.roundtrip import drop_agreement, ir_leg, roundtrip
from tariff_compiler.verify.v1 import v1

FX = json.loads((Path(__file__).parent / "fixtures" / "pnm_1a.json").read_text())  # PNM 15473: dev-designated
PNM = copy.deepcopy(FX["record"])
PNM["fixedchargefirstmeter"] = 10.94  # the printed value (spec §12.1 admitted copy)
FLAT = [[0] * 24 for _ in range(12)]
PROV = {"spans": [{"page": 1, "quote": "x"}], "op": "identity"}


def c(value, unit, cls="base"):
    return {"value": value, "unit": unit, "charge_class": cls, "provenance": PROV}


def tier(price, unit="$/kWh", mx=None, mx_unit="kWh"):
    return {"max": None if mx is None else c(mx, mx_unit), "prices": [c(price, unit)]}


ALL_YEAR = [{"name": "year", "months": list(range(1, 13))}]
ALL_DAY = [{"period": "all", "season": "year", "daytypes": ["weekday", "weekend"], "hours": [0, 24]}]


def flat_program(**extra):
    return {"seasons": ALL_YEAR, "periods": ALL_DAY, "energy": [{"period": "all", "tiers": [tier(0.1)]}]} | extra


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    e = BillEngine(cache_path=None, workers=2)  # no bill cache: each leg is simulated on its own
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


# --- V0: the schema ----------------------------------------------------------------------------------------------

def test_committed_json_schema_is_the_exported_schema():
    assert model.SCHEMA_PATH == paths.ROOT / "docs" / "ir" / "rate-program-v0.schema.json"
    assert model.SCHEMA_PATH.read_text() == model.schema_text(), "re-export with `uv run utc ir-schema --write`"
    s = json.loads(model.SCHEMA_PATH.read_text())
    assert s["additionalProperties"] is False and "energy" in s["properties"]


@pytest.mark.parametrize(("obj", "error"), [
    (flat_program(fixed_charges=[c("10.00", "$/month")]), "/fixed_charges/0/value: float_type"),  # a string number
    (flat_program(fixed_charges=[c(True, "$/month")]), "/fixed_charges/0/value: float_type"),
    (flat_program(fixed_charges=[c(10, "$/fortnight")]), "/fixed_charges/0/unit: literal_error"),
    (flat_program(notes="x"), "/notes: extra_forbidden"),
    (flat_program(seasons=[{"name": "year", "months": [0, *range(1, 12)]}]), "/seasons/0/months/0: greater_than_equal"),
    (flat_program(periods=[ALL_DAY[0] | {"hours": [5, 5]}]), "/periods/0: value_error"),  # an empty interval
    (flat_program(periods=[ALL_DAY[0] | {"hours": [24, 3]}]), "/periods/0: value_error"),
    (flat_program(periods=[ALL_DAY[0] | {"daytypes": ["holiday"]}]), "/periods/0/daytypes/0: literal_error"),
    ({"seasons": ALL_YEAR, "periods": ALL_DAY}, "/: value_error"),  # no component at all
    (flat_program(energy=[{"period": f"p{i}", "tiers": [tier(0.1)]} for i in range(49)]), "/energy: too_long"),
    (flat_program(fixed_charges=[c(1, "$/month") | {"provenance": {"spans": [{"page": 1, "quote": "q" * 401}]}}]),
     "/fixed_charges/0/provenance/spans/0/quote: string_too_long"),
    # a raw 1e400 overflows to inf in json.loads (only the NaN/Infinity literals are refused there)
    (json.dumps(flat_program(fixed_charges=[c("RAW", "$/month")])).replace('"RAW"', "1e400"),
     "/fixed_charges/0/value: finite_number"),
])
def test_v0_refuses_malformed_programs_with_a_located_reason(obj, error):
    p = parse_ir(obj if isinstance(obj, str) else json.dumps(obj))
    assert p.reason == "v0_invalid" and error in p.v0_errors


@pytest.mark.parametrize(("text", "finish", "reason"), [
    ("", "stop", "empty_output"), ("Sure! Here it is.", "stop", "no_json_object"), ('{"seasons": [', "length", "truncated"),
    ('{"energy": NaN}', "stop", "json_invalid"), ("[1, 2]", "stop", "not_an_object"),
])
def test_reply_format_failures_get_reason_codes(text, finish, reason):
    assert parse_ir(text, finish).reason == reason


def test_a_valid_reply_parses_with_meta_from_the_descriptor_not_the_model():
    obj = flat_program(meta={"utility_eia_id": 999, "note": "not a meta field"}, fixed_charges=[c(10, "$/month")])
    meta = model.Meta(utility_eia_id=15473, schedule_code="1a")
    p = parse_ir("```json\n" + json.dumps(obj) + "\n```", "stop", meta)
    assert p.clean and p.program.meta == meta and p.program.fixed_charges[0].value == 10.0


# --- expansion ---------------------------------------------------------------------------------------------------

def test_hour_intervals_are_half_open_and_wrap_past_midnight():
    assert rule_hours(13, 19) == [13, 14, 15, 16, 17, 18]
    assert rule_hours(21, 7) == [21, 22, 23, 0, 1, 2, 3, 4, 5, 6]
    assert rule_hours(0, 24) == list(range(24))


def test_expansion_of_a_two_season_tou_example():
    """Summer (Jun-Sep) weekdays 14:00-20:00 on-peak, all other hours off-peak (the prompt's example)."""
    prog = RateProgram.model_validate({
        "seasons": [{"name": "summer", "months": [6, 7, 8, 9]}, {"name": "winter", "months": [1, 2, 3, 4, 5, 10, 11, 12]}],
        "periods": [{"period": "on", "season": "summer", "daytypes": ["weekday"], "hours": [14, 20]},
                    {"period": "off", "season": "summer", "daytypes": ["weekday"], "hours": [20, 14]},
                    {"period": "off", "season": "summer", "daytypes": ["weekend"], "hours": [0, 24]},
                    {"period": "off", "season": "winter", "daytypes": ["weekday", "weekend"], "hours": [0, 24]}],
        "energy": [{"period": "on", "tiers": [tier(0.2431)]}, {"period": "off", "tiers": [tier(0.0987)]}]})
    ex = expand(prog, ["on", "off"])
    summer_weekday = [1] * 14 + [0] * 6 + [1] * 4
    assert ex.ok
    assert ex.weekday == [summer_weekday if m in (5, 6, 7, 8) else [1] * 24 for m in range(12)]
    assert ex.weekend == [[1] * 24 for _ in range(12)]


def test_expansion_reports_uncovered_and_overlapping_cells():
    prog = RateProgram.model_validate(flat_program(periods=[
        {"period": "a", "season": "year", "daytypes": ["weekday"], "hours": [0, 13]},
        {"period": "b", "season": "year", "daytypes": ["weekday"], "hours": [12, 24]}],
        energy=[{"period": "a", "tiers": [tier(0.1)]}, {"period": "b", "tiers": [tier(0.2)]}]))
    ex = expand(prog, ["a", "b"])
    assert not ex.ok and ex.weekday is None
    assert len(ex.overlap) == 12 and set(ex.overlap) == {("weekday", m, 12) for m in range(12)}  # hour 12 in both
    assert len(ex.uncovered) == 12 * 24 and all(d == "weekend" for d, _, _ in ex.uncovered)  # no weekend rule


# property tests (hypothesis, derandomized so the default suite stays deterministic)
row_st = st.lists(st.integers(0, 3), min_size=24, max_size=24)


@settings(derandomize=True, max_examples=150, deadline=None)
@given(data=st.data(), pairs=st.lists(st.tuples(row_st, row_st), min_size=1, max_size=4))
def test_property_rules_built_from_any_matrices_expand_back_to_them(data, pairs):
    """Any pair of 12x24 matrices -> rules (importer) -> expansion gives the same matrices: one period per cell."""
    month_pair = data.draw(st.lists(st.integers(0, len(pairs) - 1), min_size=12, max_size=12))
    weekday = [list(pairs[i][0]) for i in month_pair]
    weekend = [list(pairs[i][1]) for i in month_pair]
    groups = seasons_from([(tuple(weekday[m]), tuple(weekend[m])) for m in range(12)])
    names = [f"S{i}" for i in range(len(groups))]
    prog = RateProgram(seasons=[model.Season(name=n, months=[m + 1 for m in g]) for n, g in zip(names, groups, strict=True)],
                       periods=rules_for(weekday, weekend, groups, names, lambda p: f"P{p}"),
                       energy=[model.PeriodTiers(period=f"P{p}", tiers=[model.Tier(prices=[model.Constant(value=0.1, unit="$/kWh")])])
                               for p in range(4)])
    ex = expand(prog, [f"P{p}" for p in range(4)])
    assert ex.ok and ex.weekday == weekday and ex.weekend == weekend
    for row in weekday:  # one rule per maximal run, a run through midnight counted once
        changes = sum(row[h] != row[h - 1] for h in range(24))
        assert len(row_runs(row)) == max(1, changes)


rule_st = st.fixed_dictionaries({
    "period": st.sampled_from(["a", "b", "c"]), "season": st.sampled_from(["s1", "s2"]),
    "daytypes": st.sampled_from([["weekday"], ["weekend"], ["weekday", "weekend"]]),
    "hours": st.tuples(st.integers(0, 23), st.integers(1, 24)).filter(lambda h: h[0] != h[1]).map(list)})


@settings(derandomize=True, max_examples=300, deadline=None)
@given(rules=st.lists(rule_st, min_size=1, max_size=8), split=st.integers(1, 11))
def test_property_expansion_assigns_exactly_one_period_per_cell_or_reports_the_cell(rules, split):
    """Oracle: count, per cell, the distinct periods whose rules cover it, straight from the rule definitions."""
    seasons = [{"name": "s1", "months": list(range(1, split + 1))}, {"name": "s2", "months": list(range(split + 1, 13))}]
    prog = RateProgram.model_validate({"seasons": seasons, "periods": rules,
                                       "energy": [{"period": n, "tiers": [tier(0.1)]} for n in ("a", "b", "c")]})
    covering: dict = {}
    for r in rules:
        months = range(split) if r["season"] == "s1" else range(split, 12)
        s, e = r["hours"]
        hours = [h for h in range(24) if (s <= h < e if s < e else (h >= s or h < e))]
        for d in r["daytypes"]:
            for m in months:
                for h in hours:
                    covering.setdefault((d, m, h), set()).add(r["period"])
    cells = [(d, m, h) for d in DAYTYPES for m in range(12) for h in range(24)]
    ex = expand(prog, ["a", "b", "c"])
    assert set(ex.uncovered) == {x for x in cells if not covering.get(x)}
    assert set(ex.overlap) == {x for x in cells if len(covering.get(x, ())) > 1}
    if ex.ok:
        for d, m, h in cells:
            mat = ex.weekday if d == "weekday" else ex.weekend
            assert {"abc"[mat[m][h]]} == covering[(d, m, h)]
    v1_cover = {f.code for f in v1(prog)} & {"cell_uncovered", "cell_overlap"}
    assert (not v1_cover) == ex.ok


# --- projection P -------------------------------------------------------------------------------------------------

def test_p_keeps_printed_units_and_canonicalization_converts_them():
    prog = RateProgram.model_validate(flat_program(
        energy=[{"period": "all", "tiers": [tier(11.873, "¢/kWh")]}], fixed_charges=[c(0.40, "$/day")],
        minimum_charges=[c(500, "¢/month")]))
    r = to_urdb(prog)
    assert (r["fixedchargefirstmeter"], r["fixedchargeunits"]) == (0.40, "$/day")  # P never converts
    assert r["energyratestructure"] == [[{"rate": 11.873, "currency": "¢"}]]
    canon = canonical(prog)
    assert canon["fixed_monthly"] == pytest.approx(12.1667, abs=1e-4)  # spec §12: $0.40/day -> $12.1667/month
    assert canon["min_monthly"] == pytest.approx(5.00)
    assert canon["energy"]["tiers"] == [[(1e38, pytest.approx(0.11873))]]


def test_p_scores_the_sum_of_base_constants_only():
    two = {"max": None, "prices": [c(0.05, "$/kWh"), c(0.03, "$/kWh")]}
    rider = {"max": None, "prices": [c(0.08, "$/kWh"), c(0.012, "$/kWh", "rider"), c(0.3, "¢/kWh", "adjustment")]}
    for t in (two, rider):
        r = to_urdb(RateProgram.model_validate(flat_program(energy=[{"period": "all", "tiers": [t]}])))
        assert r["energyratestructure"][0][0]["rate"] == pytest.approx(0.08)
    fixed = to_urdb(RateProgram.model_validate(flat_program(fixed_charges=[c(9.0, "$/month"), c(1.5, "$/month", "rider")])))
    assert fixed["fixedchargefirstmeter"] == 9.0
    mixed = RateProgram.model_validate(flat_program(energy=[{"period": "all", "tiers": [
        {"max": None, "prices": [c(0.05, "$/kWh"), c(3.0, "¢/kWh")]}]}]))
    with pytest.raises(ProjectionError) as e:
        to_urdb(mixed)
    assert e.value.reason == "mixed_units"


def test_p_gives_flat_demand_a_zero_period_in_seasons_without_a_charge():
    prog = RateProgram.model_validate({
        "seasons": [{"name": "summer", "months": [6, 7, 8, 9]}, {"name": "rest", "months": [1, 2, 3, 4, 5, 10, 11, 12]}],
        "demand_flat": [{"seasons": ["summer"], "tiers": [tier(12.5, "$/kW")]}]})
    r = to_urdb(prog)
    assert r["flatdemandstructure"] == [[{"rate": 12.5}], [{"rate": 0.0}]]
    assert r["flatdemandmonths"] == [1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1]


def test_p_refuses_a_tier_maximum_in_the_wrong_unit():
    prog = RateProgram.model_validate(flat_program(energy=[{"period": "all", "tiers": [tier(0.1, mx=50, mx_unit="kW"), tier(0.2)]}]))
    with pytest.raises(ProjectionError) as e:
        to_urdb(prog)
    assert e.value.reason == "invalid_unit:energy_max"


@pytest.mark.parametrize(("periods", "reason"), [
    ([ALL_DAY[0] | {"daytypes": ["weekday"]}], "uncovered_cells"),
    ([ALL_DAY[0], ALL_DAY[0] | {"period": "x"}], None),  # x is not an energy period: no overlap for energy
    ([ALL_DAY[0] | {"season": "nope"}], "unknown_season"),
])
def test_p_refuses_rules_that_do_not_give_one_period_per_cell(periods, reason):
    prog = RateProgram.model_validate(flat_program(periods=periods))
    if reason is None:
        assert to_urdb(prog)["energyweekdayschedule"] == FLAT
        return
    with pytest.raises(ProjectionError) as e:
        to_urdb(prog)
    assert e.value.reason == reason


# --- importer and round trip --------------------------------------------------------------------------------------

def _bills(engine, canon, panel):
    return engine.bills(canon, [Job(p.path) for p in panel])


def test_pnm_record_imports_to_rules_and_round_trips_bill_identical(engine, panel):
    imp = import_record(PNM)
    assert imp.dropped == [] and imp.program is not None
    prog = imp.program
    # PNM 1A fixture: period 0 (Jun-Aug) and period 1 (other months), each all day; blocks to 450 and 900 kWh;
    # every tier carries a URDB adj (the rider), imported as an adjustment constant
    assert sorted(s.months for s in prog.seasons) == [[1, 2, 3, 4, 5, 9, 10, 11, 12], [6, 7, 8]]
    assert all(r.hours == [0, 24] and r.daytypes == ["weekday", "weekend"] for r in prog.periods)
    assert [t.max.value if t.max else None for t in prog.energy[0].tiers] == [450.0, 900.0, None]
    assert [(p.value, p.charge_class) for p in prog.energy[0].tiers[0].prices] == [(0.0822519, "base"), (0.05463, "adjustment")]
    assert canonical(prog) == canonicalize(PNM)
    assert ir_leg(PNM) == canonicalize(PNM)
    assert np.array_equal(_bills(engine, canonicalize(PNM), panel), _bills(engine, canonical(prog), panel))
    assert roundtrip(PNM, engine, ProbeContext.build(panel, PNM)) == "identical"
    assert v1(prog) == []


TOU_DEMAND = {
    "label": "SYN1", "eiaid": 1, "name": "Synthetic TOU-D", "sector": "Commercial",
    "fixedchargefirstmeter": 0.55, "fixedchargeunits": "$/day", "mincharge": 25, "minchargeunits": "$/month",
    # energy: E0 off-peak (wraps 21:00-07:00), E1 on-peak 07-21 on summer weekdays, E2 never used
    "energyratestructure": [[{"rate": 0.08, "adj": -0.004, "max": 500}, {"rate": 0.09}],
                            [{"rate": 0.21, "adj": 0.01}], [{"rate": 0.5}]],
    "energyweekdayschedule": [[0] * 7 + [1] * 14 + [0] * 3 if 5 <= m <= 8 else [0] * 24 for m in range(12)],
    "energyweekendschedule": [[0] * 24 for _ in range(12)],
    "demandratestructure": [[{"rate": 0.0}], [{"rate": 9.75, "max": 100}, {"rate": 8.5}]],
    "demandweekdayschedule": [[0] * 12 + [1] * 6 + [0] * 6 for _ in range(12)],
    "demandweekendschedule": [[0] * 24 for _ in range(12)],
    "flatdemandstructure": [[{"rate": 3.0}], [{"rate": 1.25}]],
    "flatdemandmonths": [1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1],
}


def test_synthetic_tou_demand_record_round_trips_and_imports_to_the_expected_rules(engine, panel):
    imp = import_record(TOU_DEMAND)
    prog = imp.program
    assert imp.dropped == [] and prog is not None
    summer = next(s.name for s in prog.seasons if s.months == [6, 7, 8, 9])
    e_summer_wd = sorted((r.period, tuple(r.hours)) for r in prog.periods
                         if r.season == summer and r.period.startswith("E") and r.daytypes == ["weekday"])
    assert e_summer_wd == [("E0", (21, 7)), ("E1", (7, 21))]  # off-peak is one wrapping rule
    assert [p.period for p in prog.energy] == ["E0", "E1", "E2"]  # the unused URDB period keeps its place
    adj = prog.energy[0].tiers[0].prices[1]
    assert (adj.value, adj.charge_class) == (-0.004, "adjustment")
    assert [f.seasons for f in prog.demand_flat] == [[summer], [n.name for n in prog.seasons if n.name != summer]]
    assert canonical(prog) == canonicalize(TOU_DEMAND)
    ctx = ProbeContext.build(panel, TOU_DEMAND)
    assert roundtrip(TOU_DEMAND, engine, ctx) == "identical"
    assert v1(prog) == []  # the negative adj is not a base constant


@pytest.mark.parametrize(("extra", "dropped"), [
    ({"lookbackpercent": 0.8}, ["ratchet"]),
    ({"lookbackmonth3": "true"}, ["ratchet"]),
    ({"coincidentratestructure": [[{"rate": 2.0}]]}, ["coincident_demand"]),
    ({"demandreactivepowercharge": 0.35}, ["reactive_power"]),
    ({"energyratestructure": [[{"rate": 0.1, "unit": "kWh daily"}]]}, ["energy_unit:kWh daily"]),
    ({"energyratestructure": [[{"rate": 0.1, "max": 200, "unit": "kWh/kW"}, {"rate": 0.08}]]}, ["energy_unit:kWh/kW"]),
    ({"flatdemandstructure": [[{"rate": 4.0, "unit": "kVA"}]]}, ["demand_unit:kVA"]),
    ({"flatdemandstructure": [[{"rate": 4.0}]], "flatdemandunit": "hp"}, ["flatdemandunit:hp"]),
    ({"fixedchargefirstmeter": 5.0, "fixedchargeunits": None}, ["fixed_unit:None"]),
    ({"mincharge": 120.0, "minchargeunits": "$/year"}, ["min_unit:$/year"]),  # annual minimums are lossy
    ({"fixedchargefirstmeter": 0, "fixedchargeunits": "$/kWh"}, []),  # a zero charge holds nothing to drop
])
def test_drop_report_names_each_feature_ir_v0_cannot_hold_and_agrees_with_the_lossy_detector(extra, dropped):
    rec = {"label": "SYN2", "energyratestructure": [[{"rate": 0.1}]], "energyweekdayschedule": FLAT} | extra
    assert import_record(rec).dropped == dropped
    assert drop_agreement(rec) == (True, dropped, lossy_reasons(rec))
    assert roundtrip(rec) == ("lossy" if dropped else "identical")


def test_a_malformed_record_is_refused_with_its_drop_report_and_is_not_an_importer_failure():
    rec = {"label": "SYN3", "energyratestructure": [[{"rate": 0.1}]], "energyweekdayschedule": FLAT[:11],
           "lookbackrange": 12}
    with pytest.raises(ImportFailed) as e:
        import_record(rec)
    assert (e.value.reason, e.value.dropped) == ("malformed", ["ratchet"])
    assert drop_agreement(rec) == (True, ["ratchet"], ["ratchet"])
    assert roundtrip(copy.deepcopy(rec) | {"lookbackrange": 0}) == "raw_unscorable:malformed"


def test_drop_agreement_reports_an_importer_that_misses_a_lossy_feature(monkeypatch):
    from tariff_compiler.ir import roundtrip as rt

    rec = {"label": "SYN4", "energyratestructure": [[{"rate": 0.1}]], "energyweekdayschedule": FLAT, "lookbackpercent": 0.5}
    monkeypatch.setattr(rt, "import_record", lambda r: ImportResult(None, []))  # an importer that drops nothing
    assert drop_agreement(rec) == (False, [], ["ratchet"])


def test_round_trip_names_a_leg_that_differs_on_bills(engine, panel, monkeypatch):
    """A bug in P (it drops the fixed charge, $0.55/day = $16.73/month) is caught on the bills, with its own code;
    without an engine the differing canonical programs are reported, never passed."""
    from tariff_compiler.ir import roundtrip as rt

    real = rt.canonical

    def lossy_p(program):
        out = real(program)
        return out | {"fixed_monthly": 0.0}

    monkeypatch.setattr(rt, "canonical", lossy_p)
    assert roundtrip(TOU_DEMAND, engine, ProbeContext.build(panel, TOU_DEMAND)) == "bills_differ"
    assert roundtrip(TOU_DEMAND) == "canonical_differs"


# --- the real bench (batch, counts only) --------------------------------------------------------------------------

def _real():
    from tariff_compiler.engine.panels import PANEL_DIR

    if not (paths.ROOT / "data" / "raw").exists() or not PANEL_DIR.exists():
        pytest.skip("needs the git-ignored data/ tree")
    from tariff_compiler.pipeline import working_records
    from tariff_compiler.spike.run import load_bench

    bench = load_bench(paths.ROOT)
    dev = {r["label"] for r in bench.rows if r["status"] == "gtr" and bench.split["instances"].get(r["label"]) == "dev"}
    return working_records()[0], dev


def test_every_dev_gtr_record_round_trips_and_every_drop_report_agrees_with_the_detector():
    """Gate (spec §7.3, hillclimb §8.1): all 113 dev GT-R records round-trip with 0 unexplained failures (canonical
    programs equal, so bills equal; `utc roundtrip` also compares the bills of both legs); the importer's drop report
    equals the P0.2 lossy detector on every working record. Failures print label + reason code only (R1)."""
    records, dev = _real()
    dev_out = {r["label"]: roundtrip(r) for r in records if r["label"] in dev}
    assert len(dev_out) == len(dev) == 113
    bad = {lab: code for lab, code in dev_out.items() if code != "identical"}
    assert bad == {}
    disagree = [r["label"] for r in records if not drop_agreement(r)[0]]
    assert disagree == []
    not_clean = [r["label"] for r in records if r["label"] in dev and v1(import_record(r).program)]
    assert not_clean == []  # a program equal to GT passes V1
