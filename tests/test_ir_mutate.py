"""The IR mutation library (spec §10.3, hillclimb §8 item 2) on an invented importer program.

Each operator is checked for exactly its intended change: the mutant's JSON tree differs from the original at the
listed pointers, with the listed values, and nowhere else. Expected values are worked by hand from the invented
record below (a two-season, two-period TOU schedule), never from the operators' output.
"""

from __future__ import annotations

import json
from collections import Counter
from decimal import Decimal

from tariff_compiler.ir import mutate as mu
from tariff_compiler.ir.importer import import_record
from tariff_compiler.ir.model import Constant, PeriodRule, PeriodTiers, Provenance, RateProgram, Season, Tier

# Summer (Jun-Sep) weekdays 14:00-20:00 are period 1 (peak), everything else period 0. Importer output, by hand:
# seasons S1 = [1-5, 10-12], S2 = [6-9]; rules 0: E0 S1 both [0,24]; 1: E0 S2 weekday [20,14] (wraps);
# 2: E1 S2 weekday [14,20]; 3: E0 S2 weekend [0,24].
_WD = [[1 if 5 <= m <= 8 and 14 <= h < 20 else 0 for h in range(24)] for m in range(12)]


def _record(label="Lsyn", fixed=10.5, e00=0.10, e11=0.30):
    return {"label": label, "eiaid": 1, "sector": "Residential", "name": "Schedule TOU-1",
            "energyratestructure": [[{"rate": e00, "max": 500}, {"rate": 0.12}], [{"rate": 0.25, "max": 500}, {"rate": e11}]],
            "energyweekdayschedule": _WD, "energyweekendschedule": [[0] * 24 for _ in range(12)],
            "fixedchargefirstmeter": fixed, "fixedchargeunits": "$/month", "mincharge": 5.0, "minchargeunits": "$/month"}


def _imported(**kw) -> RateProgram:
    p = import_record(_record(**kw)).program
    assert p is not None
    return p


P = _imported()
SRC = "urdb:Lsyn#"


def _flat(x, prefix=""):
    if isinstance(x, dict):
        return {k: v for key, val in x.items() for k, v in _flat(val, f"{prefix}/{key}").items()}
    if isinstance(x, list):
        return {k: v for i, val in enumerate(x) for k, v in _flat(val, f"{prefix}/{i}").items()} or {prefix: []}
    return {prefix: x}


def diff(a: RateProgram, b: RateProgram) -> dict[str, tuple]:
    fa, fb = _flat(a.model_dump(mode="json")), _flat(b.model_dump(mode="json"))
    return {k: (fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)}


def by_name(ms):
    return {m.name: m for m in ms}


def test_tou_shift_moves_one_window_edge_by_1_to_3_hours_in_every_rule_that_meets_it():
    ms = by_name(mu.tou_shift(P))
    # boundaries (S2, 14) and (S2, 20), each +-1, +-2, +-3
    assert sorted(ms) == sorted(f"tou_shift:energy:S2:{h}:{d:+d}" for h in (14, 20) for d in (1, -1, 2, -2, 3, -3))
    assert diff(P, ms["tou_shift:energy:S2:14:+1"].program) == {"/periods/1/hours/1": (14, 15), "/periods/2/hours/0": (14, 15)}
    assert diff(P, ms["tou_shift:energy:S2:14:-3"].program) == {"/periods/1/hours/1": (14, 11), "/periods/2/hours/0": (14, 11)}
    assert diff(P, ms["tou_shift:energy:S2:20:+3"].program) == {"/periods/1/hours/0": (20, 23), "/periods/2/hours/1": (20, 23)}
    assert {m.klass for m in ms.values()} == {mu.PRESERVING}
    # an edge moved past the window's other edge is not a mutant: the 1-hour peak [14, 15) cannot lose 2 hours (it
    # would become the 23-hour wrap [14, 13), a partition but not a shifted window)
    narrow = P.model_copy(deep=True)
    narrow.periods[1].hours, narrow.periods[2].hours = [15, 14], [14, 15]
    names = set(by_name(mu.tou_shift(narrow, deltas=(2,))))
    assert names == {"tou_shift:energy:S2:14:-2", "tou_shift:energy:S2:15:+2"}


def test_a_tou_window_edge_is_where_two_different_periods_meet_and_not_in_a_period_shared_with_another_component():
    year = [Season(name="S", months=list(range(1, 13)))]
    tiers = [Tier(prices=[Constant(value=0.1, unit="$/kWh")])]
    rules = [PeriodRule(period="E0", season="S", daytypes=["weekday"], hours=[0, 12]),
             PeriodRule(period="E0", season="S", daytypes=["weekday"], hours=[12, 18]),  # E0 continues: no edge at 12
             PeriodRule(period="E1", season="S", daytypes=["weekday"], hours=[18, 24]),
             PeriodRule(period="E0", season="S", daytypes=["weekend"], hours=[0, 24])]
    p = RateProgram(seasons=year, periods=rules, energy=[PeriodTiers(period=n, tiers=tiers) for n in ("E0", "E1")])
    assert mu.boundaries(p, ["E0", "E1"]) == [("S", 18)]
    shared = p.model_copy(update={"demand_tou": [PeriodTiers(period=n, tiers=[Tier(prices=[Constant(value=5.0, unit="$/kW")])])
                                                 for n in ("E0", "E1")]})
    assert len(mu.tou_shift(p)) == 6 and mu.tou_shift(shared) == []  # its windows are also the demand charge's


def test_season_swap_exchanges_the_months_of_the_first_two_seasons_only():
    (m,) = mu.season_swap(P)
    d = diff(P, m.program)
    winter, summer = [1, 2, 3, 4, 5, 10, 11, 12], [6, 7, 8, 9]
    assert {k for k in d} == {f"/seasons/{s}/months/{i}" for s in (0, 1) for i in range(8)}  # 8 and 4 months trade places
    assert [s.months for s in m.program.seasons] == [summer, winter] and m.name == "season_swap:S1<->S2"


def test_constant_swap_moves_value_and_provenance_together_between_two_fields_of_one_kind():
    ms = mu.constant_swap(P)
    a, b = "/energy/0/tiers/0/prices/0", "/energy/0/tiers/1/prices/0"
    # pairs in document order with distinct values: (0.10, 0.12), (0.10, 0.25), (0.10, 0.30); capped at 3
    assert [m.name for m in ms] == [f"constant_swap:energy_price:{a}<->{b}",
                                    f"constant_swap:energy_price:{a}<->/energy/1/tiers/0/prices/0",
                                    f"constant_swap:energy_price:{a}<->/energy/1/tiers/1/prices/0"]
    assert diff(P, ms[0].program) == {
        f"{a}/value": (0.10, 0.12), f"{a}/provenance/source": (SRC + "/energyratestructure/0/0/rate",
                                                               SRC + "/energyratestructure/0/1/rate"),
        f"{b}/value": (0.12, 0.10), f"{b}/provenance/source": (SRC + "/energyratestructure/0/1/rate",
                                                               SRC + "/energyratestructure/0/0/rate")}
    # with no price pair that differs, the fixed and minimum charges swap
    flat = RateProgram(seasons=[Season(name="all", months=list(range(1, 13)))],
                       fixed_charges=[Constant(value=10.5, unit="$/month")], minimum_charges=[Constant(value=5.0, unit="$/month")])
    (m,) = mu.constant_swap(flat)
    assert diff(flat, m.program) == {"/fixed_charges/0/value": (10.5, 5.0), "/minimum_charges/0/value": (5.0, 10.5)}


def test_breakpoint_move_takes_the_nearest_on_page_number_that_keeps_tiers_increasing():
    (m,) = mu.breakpoint_move(P, [Decimal("600"), Decimal("400"), Decimal("0"), Decimal("500")])
    assert m.name == "breakpoint_move:500->400"  # 400 and 600 tie at 100 away: the smaller wins
    assert diff(P, m.program) == {"/energy/0/tiers/0/max/value": (500.0, 400.0), "/energy/1/tiers/0/max/value": (500.0, 400.0)}
    assert mu.breakpoint_move(P, [Decimal("500"), Decimal("0")]) == []
    # two maxima (500 < 1000): each moves only to a number between its neighbours. 500 may move to 450 (in (0, 1000));
    # 1000 may not take 450 (the nearer number, but below 500: the ladder would read [500, 450]); it takes 1600.
    two = import_record({"label": "L2", "eiaid": 1, "sector": "Residential", "name": "Schedule R-2",
                         "energyratestructure": [[{"rate": 0.10, "max": 500}, {"rate": 0.12, "max": 1000}, {"rate": 0.15}]],
                         "energyweekdayschedule": [[0] * 24 for _ in range(12)],
                         "energyweekendschedule": [[0] * 24 for _ in range(12)]}).program
    assert two is not None
    ms = mu.breakpoint_move(two, [Decimal("450"), Decimal("1600")])
    assert [m.name for m in ms] == ["breakpoint_move:500->450", "breakpoint_move:1000->1600"]
    assert [diff(two, m.program) for m in ms] == [{"/energy/0/tiers/0/max/value": (500.0, 450.0)},
                                                  {"/energy/0/tiers/1/max/value": (1000.0, 1600.0)}]


def test_sibling_variant_takes_the_siblings_constants_with_the_siblings_importer_provenance():
    sib = _imported(label="Lsib", fixed=11.25, e11=0.32)
    (m,) = mu.sibling_variant(P, [sib, P])  # P itself differs nowhere: no second mutant
    assert m.name == "sibling_variant:0:2"
    assert diff(P, m.program) == {
        "/energy/1/tiers/1/prices/0/value": (0.30, 0.32),
        "/energy/1/tiers/1/prices/0/provenance/source": (SRC + "/energyratestructure/1/1/rate",
                                                         "urdb:Lsib#/energyratestructure/1/1/rate"),
        "/fixed_charges/0/value": (10.5, 11.25),
        "/fixed_charges/0/provenance/source": (SRC + "/fixedchargefirstmeter", "urdb:Lsib#/fixedchargefirstmeter")}


def _provenances(p: RateProgram) -> Counter:
    out: Counter = Counter()

    def walk(x):
        if isinstance(x, dict):
            if "provenance" in x:
                out[json.dumps(x["provenance"], sort_keys=True)] += 1
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(p.model_dump(mode="json"))
    return out


def test_preserving_mutants_carry_exactly_the_importers_provenance():
    sib = _imported(label="Lsib", fixed=11.25)
    ms = mu.preserving(P, [Decimal("400")], [sib])
    assert {m.op for m in ms} == set(mu.PRESERVING_OPS)
    for m in ms:
        if m.op == "sibling_variant":
            assert set(_provenances(m.program)) <= set(_provenances(P)) | set(_provenances(sib)), m.name
        else:
            assert _provenances(m.program) == _provenances(P), m.name


def test_scale_changes_every_base_constant_of_one_kind_by_x100_or_x0_01():
    ms = by_name(mu.scale(P))
    assert sorted(ms) == sorted(f"scale:{k}:{t}" for k in ("energy_price", "fixed", "minimum") for t in ("x100", "x0.01"))
    d = diff(P, ms["scale:energy_price:x100"].program)
    assert d.keys() == {f"/energy/{p}/tiers/{t}/prices/0/value" for p in (0, 1) for t in (0, 1)}
    assert [round(new, 9) for _, new in d.values()] == [10.0, 12.0, 25.0, 30.0]
    assert diff(P, ms["scale:fixed:x0.01"].program) == {"/fixed_charges/0/value": (10.5, 0.105)}
    assert {m.klass for m in ms.values()} == {mu.BREAKING}


def test_cents_dollars_flips_the_currency_and_keeps_the_value():
    ms = by_name(mu.cents_dollars(P))
    assert sorted(ms) == ["cents_dollars:energy_price", "cents_dollars:fixed", "cents_dollars:minimum"]
    d = diff(P, ms["cents_dollars:energy_price"].program)
    assert d == {f"/energy/{p}/tiers/{t}/prices/0/unit": ("$/kWh", "¢/kWh") for p in (0, 1) for t in (0, 1)}
    assert diff(P, ms["cents_dollars:minimum"].program) == {"/minimum_charges/0/unit": ("$/month", "¢/month")}


def test_per_day_month_flips_the_charge_period_and_keeps_the_value():
    ms = by_name(mu.per_day_month(P))
    assert diff(P, ms["per_day_month:fixed"].program) == {"/fixed_charges/0/unit": ("$/month", "$/day")}
    assert diff(P, ms["per_day_month:minimum"].program) == {"/minimum_charges/0/unit": ("$/month", "$/day")}
    daily = P.model_copy(deep=True)
    daily.fixed_charges[0].unit = "¢/day"
    assert diff(daily, by_name(mu.per_day_month(daily))["per_day_month:fixed"].program) == {
        "/fixed_charges/0/unit": ("¢/day", "¢/month")}
    per_year = P.model_copy(deep=True)
    per_year.fixed_charges[0].unit, per_year.minimum_charges = "$/year", []
    assert mu.per_day_month(per_year) == []  # no day/month period to flip


def test_drop_component_removes_one_component_and_only_the_rules_it_alone_used():
    ms = by_name(mu.drop_component(P))
    assert sorted(ms) == ["drop_component:energy", "drop_component:fixed_charges", "drop_component:minimum_charges"]
    assert ms["drop_component:fixed_charges"].program.fixed_charges == []
    assert {k.split("/")[1] for k in diff(P, ms["drop_component:fixed_charges"].program)} == {"fixed_charges"}
    e = ms["drop_component:energy"].program
    assert (e.energy, e.periods, len(e.seasons)) == ([], [], 2)
    assert {k.split("/")[1] for k in diff(P, e)} == {"energy", "periods"}
    only_energy = P.model_copy(deep=True)
    only_energy.fixed_charges, only_energy.minimum_charges = [], []
    assert "drop_component:energy" not in by_name(mu.drop_component(only_energy))  # nothing would be left


def test_materiality_excludes_and_counts_mutants_under_4pct_and_50_cents():
    """Spec §10.4: a price change under 4.0% relative and a fixed change under $0.50/month are immaterial."""
    gt = P
    m1 = mu.sibling_variant(gt, [_imported(e00=0.1035)])  # 0.10 -> 0.1035: 3.38% < 4%
    m2 = mu.sibling_variant(gt, [_imported(e00=0.1045)])  # 4.3%: material
    m3 = mu.sibling_variant(gt, [_imported(fixed=10.95)])  # $0.45 < $0.50
    m4 = mu.sibling_variant(gt, [_imported(fixed=11.05)])  # $0.55: material
    mixed = gt.model_copy(deep=True)  # P refuses a tier whose base prices mix units
    mixed.energy[0].tiers[0].prices.append(Constant(value=1.0, unit="¢/kWh", provenance=Provenance()))
    bad = mu.Mutant("constant_swap", "constant_swap:synthetic", mu.PRESERVING, mixed)
    drop = mu.drop_component(gt)[:1]  # fixed charge dropped: $10.50/month
    rows = mu.classify(gt, m1 + m2 + m3 + m4 + [bad] + drop)
    assert [r["status"] for r in rows] == ["immaterial", "material", "immaterial", "material", "unscorable:mixed_units",
                                           "material"]
    assert [r.get("max_rel_change") for r in rows][:2] == [round(0.0035 / 0.1035, 6), round(0.0045 / 0.1045, 6)]
    s = mu.summarize(rows)
    assert {k: s[mu.PRESERVING][k] for k in ("generated", "material", "immaterial_excluded", "unscorable")} == {
        "generated": 5, "material": 2, "immaterial_excluded": 2, "unscorable": 1}
    assert s[mu.PRESERVING]["by_op"] == {"constant_swap": {"generated": 1, "unscorable": 1},
                                         "sibling_variant": {"generated": 4, "material": 2, "immaterial_excluded": 2}}
    assert (s[mu.BREAKING]["generated"], s[mu.BREAKING]["material"]) == (1, 1)


def test_the_library_is_both_classes_and_every_mutant_is_v0_valid():
    ms = mu.library(P, [Decimal("400")], [_imported(label="Lsib", fixed=11.25)])
    assert {m.op for m in ms} == set(mu.PRESERVING_OPS) | set(mu.BREAKING_OPS)
    assert all(RateProgram.model_validate(m.program.model_dump(mode="json")) == m.program for m in ms)
    # a single-season, single-period program has no TOU window and no season to swap
    flat = RateProgram(seasons=[Season(name="all", months=list(range(1, 13)))],
                       energy=[PeriodTiers(period="all", tiers=[Tier(prices=[Constant(value=0.1, unit="$/kWh")])])])
    assert mu.tou_shift(flat) == [] and mu.season_swap(flat) == []
