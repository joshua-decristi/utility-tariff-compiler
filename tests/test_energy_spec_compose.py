"""Composition: the retry baseline's program with its energy replaced by the spec's translation. Invented programs
and specs; expected per-cell prices are hand-derived from them, and every output goes through the scorer's own parse
and projection."""

from __future__ import annotations

import pytest

from spec_world import PAGES, ev, rate, spec_s
from tariff_compiler.compiler.parse import parse_ir
from tariff_compiler.energy_spec.compose import Composed, compose, program_text
from tariff_compiler.energy_spec.spec import EnergySpec
from tariff_compiler.energy_spec.translate import ALL_CELLS, Resolution, resolve
from tariff_compiler.ir.model import RateProgram
from tariff_compiler.ir.project import canonical
from tariff_compiler.verify.v1 import codes
from tariff_compiler.verify.v2 import v2

INF = 1e38  # canonicalization's unbounded tier
SUMMER = {5, 6, 7, 8}  # June-September, 0-based


def const(value, unit):
    return {"value": value, "unit": unit}


def rule(period, season, daytypes, hours):
    return {"period": period, "season": season, "daytypes": daytypes, "hours": hours}


def program_a() -> RateProgram:
    """Invented baseline program: flat 0.10 energy, flat demand 5.0 in summer, time-of-use demand 8.0 on summer
    weekdays 12-18 and 2.0 otherwise, a fixed 10 $/month."""
    both = ["weekday", "weekend"]
    return RateProgram.model_validate({
        "seasons": [{"name": "summer", "months": [6, 7, 8, 9]},
                    {"name": "winter", "months": [1, 2, 3, 4, 5, 10, 11, 12]}],
        "periods": [rule("E", "summer", both, [0, 24]), rule("E", "winter", both, [0, 24]),
                    rule("dpk", "summer", ["weekday"], [12, 18]), rule("doff", "summer", ["weekday"], [18, 12]),
                    rule("doff", "summer", ["weekend"], [0, 24]), rule("doff", "winter", both, [0, 24])],
        "fixed_charges": [const(10.0, "$/month")],
        "energy": [{"period": "E", "tiers": [{"prices": [const(0.10, "$/kWh")]}]}],
        "demand_tou": [{"period": "dpk", "tiers": [{"prices": [const(8.0, "$/kW")]}]},
                       {"period": "doff", "tiers": [{"prices": [const(2.0, "$/kW")]}]}],
        "demand_flat": [{"seasons": ["summer"], "tiers": [{"prices": [const(5.0, "$/kW")]}]}],
    })


def spec(obj) -> EnergySpec:
    return EnergySpec.model_validate(obj)


def composed(b2, obj, *, fallback=False) -> Composed:
    s = spec(obj)
    return compose(b2, s, resolve(s), fallback=fallback)


def scored(c: Composed):
    """The composed program as the scorer reads it: V0-parsed (asserted), then canonical."""
    assert c.program is not None
    parsed = parse_ir(program_text(c.program), "stop")
    assert parsed.reason == "ok", parsed.v0_errors
    return parsed, canonical(parsed.program)


def per_cell(component) -> dict:
    """Cell -> ((max, rate), ...) of a canonical time-of-use component."""
    return {(d, m, h): tuple(component["tiers"][component[d][m][h]]) for d, m, h in ALL_CELLS}


def flat_rate(cell_tiers) -> dict:
    assert all(len(t) == 1 and t[0][0] == INF for t in cell_tiers.values())
    return {c: t[0][1] for c, t in cell_tiers.items()}


def s_prices(summer=SUMMER) -> dict:
    return {(d, m, h): (0.07 if m not in summer else 0.12 if d == "weekday" and 13 <= h < 19 else 0.085)
            for d, m, h in ALL_CELLS}


def demand_tou_prices() -> dict:
    return {(d, m, h): 8.0 if d == "weekday" and m in SUMMER and 12 <= h < 18 else 2.0 for d, m, h in ALL_CELLS}


def flat_demand(canon) -> list[float]:
    f = canon["demand_flat"]
    return [f["tiers"][f["months"][m]][0][1] for m in range(12)]


def without_energy(canon) -> dict:
    return {**canon, "energy": None}


# -- test 7: translated, composed into the baseline's program -----------------------------------------------------

def test_energy_is_replaced_and_every_other_component_keeps_its_months() -> None:
    c = composed(program_a(), spec_s())
    parsed, canon = scored(c)
    assert c.refused is None and c.counts == {"prices_summed": 0}
    assert codes(parsed.v1) == {}
    assert flat_rate(per_cell(canon["energy"])) == pytest.approx(s_prices())
    assert flat_demand(canon) == [5.0 if m in SUMMER else 0.0 for m in range(12)]
    assert flat_rate(per_cell(canon["demand_tou"])) == demand_tou_prices()
    assert canon["fixed_monthly"] == 10.0
    assert all(r.period != "E" for r in parsed.program.periods)
    assert {p.period for p in parsed.program.energy} == {"spec_e1", "spec_e2", "spec_e3"}


def test_a_spec_season_crossing_the_baselines_splits_it_and_demand_stays_where_it_was() -> None:
    obj = spec_s()
    obj["seasons"][0]["months"] = [5, 6, 7, 8, 9]
    obj["seasons"][1]["months"] = [1, 2, 3, 4, 10, 11, 12]
    parsed, canon = scored(composed(program_a(), obj))
    assert sorted(s.months for s in parsed.program.seasons) == [[1, 2, 3, 4, 10, 11, 12], [5], [6, 7, 8, 9]]
    assert codes(parsed.v1) == {}
    assert flat_rate(per_cell(canon["energy"])) == pytest.approx(s_prices(SUMMER | {4}))
    assert flat_demand(canon) == [5.0 if m in SUMMER else 0.0 for m in range(12)]
    assert flat_rate(per_cell(canon["demand_tou"])) == demand_tou_prices()


def test_translated_prices_cite_their_evidence_and_pass_the_provenance_check() -> None:
    parsed, _ = scored(composed(program_a(), spec_s()))
    energy = {path: code for path, code in v2(parsed.program, PAGES).by_path.items() if path.startswith("/energy/")}
    assert len(energy) == 3 and set(energy.values()) == {"ok"}


# -- test 8: not translated, no baseline program, program limits ------------------------------------------------------

def refused_s() -> dict:
    obj = spec_s()
    obj["rates"][0]["period"] = "x"  # ref_unresolved: not translated
    return obj


def test_an_untranslated_spec_drops_energy_in_the_strict_arm_and_keeps_the_baselines_in_the_fallback() -> None:
    a = program_a()
    _, a_canon = scored(Composed(a.model_dump(mode="json")))
    strict = composed(a, refused_s())
    parsed, canon = scored(strict)
    assert strict.refused is None and parsed.program.energy == [] and codes(parsed.v1) == {}
    assert canon == without_energy(a_canon)
    _, fb_canon = scored(composed(a, refused_s(), fallback=True))
    assert fb_canon == a_canon


@pytest.mark.parametrize("fallback", [False, True])
def test_without_a_baseline_program_a_translated_spec_gives_the_energy_only_program(fallback) -> None:
    parsed, canon = scored(composed(None, spec_s(), fallback=fallback))
    assert codes(parsed.v1) == {}
    assert flat_rate(per_cell(canon["energy"])) == pytest.approx(s_prices())
    assert (canon["fixed_monthly"], canon["demand_tou"], canon["demand_flat"]) == (0.0, None, None)


def one_tier_resolution(n_distinct: int) -> Resolution:
    """Hand-built translated resolution: every cell one unbounded tier priced by r1, at one of ``n_distinct``
    prices (cell i gets price index i mod n)."""
    cells = {c: ((None, 0.01 * (1 + i % n_distinct), ("r1",)),) for i, c in enumerate(ALL_CELLS)}
    return Resolution(season_months={}, period_cells={}, tier_lists={}, tier_bounds={}, cells=cells)


@pytest.mark.parametrize("fallback", [False, True])
def test_without_a_baseline_program_an_untranslated_spec_gives_no_program(fallback) -> None:
    c = composed(None, refused_s(), fallback=fallback)
    assert (c.program, c.refused) == (None, None)
    s = spec(spec_s())
    c = compose(None, s, one_tier_resolution(49), fallback=fallback)
    assert (c.program, c.refused) == (None, "too_many_periods")


def test_more_than_48_periods_is_refused_and_treated_as_untranslated() -> None:
    a, s = program_a(), spec(spec_s())
    _, a_canon = scored(Composed(a.model_dump(mode="json")))
    at_cap = compose(a, s, one_tier_resolution(48), fallback=False)
    assert at_cap.refused is None and len(scored(at_cap)[0].program.energy) == 48
    strict = compose(a, s, one_tier_resolution(49), fallback=False)
    assert strict.refused == "too_many_periods"
    assert scored(strict)[1] == without_energy(a_canon)
    fb = compose(a, s, one_tier_resolution(49), fallback=True)
    assert fb.refused == "too_many_periods" and scored(fb)[1] == a_canon


def test_seasons_with_different_tier_bounds_never_share_a_period() -> None:
    obj = spec_s()
    obj["periods"] = []
    obj["tiers"] = [{"id": "a", "order": 1, "to_kwh": 500, "seasons": ["su"], "basis": "month", "evidence": ev(2, "q")},
                    {"id": "b", "order": 1, "to_kwh": 1000, "seasons": ["wi"], "basis": "month",
                     "evidence": ev(2, "q")},
                    {"id": "c", "order": 2, "basis": "month", "evidence": ev(2, "q")}]
    obj["rates"] = [rate("r1", 0.05, "q"), rate("r2", 0.03, "q", tier="c")]
    parsed, canon = scored(composed(None, obj))
    assert len(parsed.program.energy) == 2
    cells = per_cell(canon["energy"])
    for c, tiers in cells.items():
        upper = 500.0 if c[1] in SUMMER else 1000.0
        assert [x for t in tiers for x in t] == pytest.approx([upper, 0.05, INF, 0.08])


def test_more_than_five_parts_are_summed_into_one_constant_citing_five() -> None:
    obj = spec_s()
    obj["periods"] = []
    obj["rates"] = [rate(f"r{i}", i / 100, f"quote {i}") for i in range(1, 7)]
    c = composed(None, obj)
    parsed, canon = scored(c)
    assert c.counts == {"prices_summed": 1}
    [period] = parsed.program.energy
    [tier] = period.tiers
    [price] = tier.prices
    assert (price.value, price.unit, price.provenance.op) == (pytest.approx(0.21), "$/kWh", "sum")
    assert [s.quote for s in price.provenance.spans] == [f"quote {i}" for i in range(1, 6)]
    assert list(flat_rate(per_cell(canon["energy"])).values()) == pytest.approx([0.21] * 576)


def test_a_tier_mixing_cents_and_dollars_is_written_in_dollars() -> None:
    obj = spec_s()
    obj["rates"].append(rate("r5", 1.5, "q", unit="¢/kWh", seasons=["wi"]))  # winter: 0.07 $ + 1.5 ¢
    parsed, canon = scored(composed(None, obj))
    winter = next(p for p in parsed.program.energy if len(p.tiers[0].prices) == 2)
    assert [(c.value, c.unit) for c in winter.tiers[0].prices] == [(0.07, "$/kWh"), (pytest.approx(0.015), "$/kWh")]
    assert flat_rate(per_cell(canon["energy"]))[("weekend", 0, 0)] == pytest.approx(0.085)


def test_two_base_rates_sharing_an_id_are_priced_by_their_sum() -> None:
    obj = spec_s()
    obj["rates"].append(rate("r3", 0.02, "q", seasons=["wi"]))  # a second "r3": winter is 0.07 + 0.02
    c = composed(None, obj)
    _, canon = scored(c)
    assert c.counts == {"prices_summed": 1}
    assert flat_rate(per_cell(canon["energy"]))[("weekend", 0, 0)] == pytest.approx(0.09)
