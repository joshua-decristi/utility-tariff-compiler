"""Reason codes of wrong outputs, on invented canonical programs. Every expected code is derived by hand from the
scoring contract's list and the rules in ``diagnosis/reasons.py``'s docstring (written before any real output was
coded); the bill-level families come from a real PySAM run on a constant 1 kWh/h load, where the hand derivation is
given beside each case."""

from __future__ import annotations

import numpy as np
import pytest

from tariff_compiler.diagnosis import reasons
from tariff_compiler.diagnosis.reasons import (
    assign,
    differing_components,
    failing_families,
    for_unrunnable,
    program_codes,
    sibling_match,
)
from tariff_compiler.engine.canon import INF
from tariff_compiler.engine.contract import ProbeContext, Profile, compare
from tariff_compiler.engine.engine import BillEngine

FLAT = [[0] * 24 for _ in range(12)]


def tou(peak_hours: range, months: range = range(12)) -> list[list[int]]:
    """Period 1 on ``peak_hours`` in ``months``, period 0 elsewhere."""
    return [[1 if (m in months and h in peak_hours) else 0 for h in range(24)] for m in range(12)]


def energy(tiers: list[list[tuple[float, float]]], weekday=FLAT, weekend=None) -> dict:
    return {"tiers": tiers, "weekday": weekday, "weekend": weekend if weekend is not None else weekday}


def prog(e=None, fixed=0.0, minimum=0.0, demand_tou=None, demand_flat=None) -> dict:
    return {"fixed_monthly": fixed, "min_monthly": minimum, "energy": e, "demand_tou": demand_tou,
            "demand_flat": demand_flat}


FLAT_10 = prog(energy([[(INF, 0.10)]]), fixed=10.0)
TOU_GT = prog(energy([[(INF, 0.10)], [(INF, 0.20)]], tou(range(14, 20)), FLAT))  # weekday 14:00-20:00 peak
SEASON_GT = prog(energy([[(INF, 0.10)], [(INF, 0.15)]], tou(range(24), range(5, 9))))  # Jun-Sep all hours 0.15
TIER_GT = prog(energy([[(500.0, 0.10), (INF, 0.12)]]))


@pytest.mark.parametrize(("gt", "cand", "codes", "components"), [
    # 0.10 -> 0.12: the only period keeps its grouping, price 20% off, not a unit factor
    (FLAT_10, prog(energy([[(INF, 0.12)]]), fixed=10.0), {"wrong_value"}, ("energy",)),
    # 0.10 -> 10.0: x100, cents written as dollars
    (FLAT_10, prog(energy([[(INF, 10.0)]]), fixed=10.0), {"wrong_unit"}, ("energy",)),
    # $10/month read as $10/day: x365/12 on the fixed charge
    (FLAT_10, prog(energy([[(INF, 0.10)]]), fixed=10.0 * 365 / 12), {"wrong_unit"}, ("fixed_monthly",)),
    # 0.1 -> 0.103: inside the 4% materiality, so no price differs; the fixed charge is dropped
    (FLAT_10, prog(energy([[(INF, 0.103)]])), {"missing_component"}, ("fixed_monthly",)),
    # peak moved one hour later: same two prices, cells grouped differently in every month
    (TOU_GT, prog(energy([[(INF, 0.10)], [(INF, 0.20)]], tou(range(15, 21)), FLAT)), {"wrong_period"}, ("energy",)),
    # peak moved and repriced: grouping and prices both differ
    (TOU_GT, prog(energy([[(INF, 0.10)], [(INF, 0.25)]], tou(range(15, 21)), FLAT)), {"wrong_period", "wrong_value"},
     ("energy",)),
    # summer Jul-Oct instead of Jun-Sep: June gets a winter month's prices, October a summer month's
    (SEASON_GT, prog(energy([[(INF, 0.10)], [(INF, 0.15)]], tou(range(24), range(6, 10)))), {"wrong_season"},
     ("energy",)),
    # first block ends at 600 kWh instead of 500
    (TIER_GT, prog(energy([[(600.0, 0.10), (INF, 0.12)]])), {"wrong_tier"}, ("energy",)),
    # breakpoint and the first block's price both wrong
    (TIER_GT, prog(energy([[(600.0, 0.13), (INF, 0.12)]])), {"wrong_tier", "wrong_value"}, ("energy",)),
    # a demand charge GT has and the candidate leaves out
    (prog(energy([[(INF, 0.1)]]), demand_flat={"tiers": [[(INF, 8.0)]], "months": [0] * 12}),
     prog(energy([[(INF, 0.1)]])), {"missing_component"}, ("demand_flat",)),
    # a minimum charge the candidate adds
    (FLAT_10, prog(energy([[(INF, 0.10)]]), fixed=10.0, minimum=25.0), {"wrong_value"}, ("min_monthly",)),
    # energy repriced and the fixed charge doubled: two components, their price pairs pooled (neither a unit factor)
    (FLAT_10, prog(energy([[(INF, 0.12)]]), fixed=20.0), {"wrong_value"}, ("energy", "fixed_monthly")),
    # fixed charges $0.30 apart, under the $0.50 materiality: only energy differs
    (FLAT_10, prog(energy([[(INF, 0.12)]]), fixed=10.3), {"wrong_value"}, ("energy",)),
])
def test_program_codes_and_components_from_hand_derived_differences(gt, cand, codes, components):
    assert program_codes(gt, cand) == codes
    assert differing_components(gt, cand) == components


def test_sibling_match_needs_a_wrong_output_equal_to_another_instances_program():
    sib = prog(energy([[(INF, 0.12)]]), fixed=10.0)
    assert sibling_match(FLAT_10, [sib], sib) is True
    assert sibling_match(FLAT_10, [sib], prog(energy([[(INF, 0.20)]]), fixed=10.0)) is False
    assert sibling_match(FLAT_10, [], sib) is None
    # an output equal to its own GT is not wrong, so it matches no sibling even when GT is among them
    assert sibling_match(FLAT_10, [FLAT_10], FLAT_10) is False


def test_a_code_needs_a_failing_contract_check_that_can_see_it_else_the_family_decides():
    shifted = prog(energy([[(INF, 0.10)], [(INF, 0.20)]], tou(range(15, 21)), FLAT))
    a = assign(TOU_GT, shifted, ("hour",))
    assert (a.codes, a.primary, a.basis, a.families) == (("wrong_period",), "wrong_period", "program", ("hour",))
    # a tier probe cannot see an hour shift: the program code is dropped and the family maps to its code
    b = assign(TOU_GT, shifted, ("tier",))
    assert (b.codes, b.primary, b.basis) == (("wrong_tier",), "wrong_tier", "probe_family")
    c = assign(TIER_GT, prog(energy([[(600.0, 0.10), (INF, 0.12)]])), ("hour",))
    assert (c.codes, c.basis) == (("wrong_period",), "probe_family")
    with pytest.raises(ValueError):
        assign(TIER_GT, TIER_GT, ())


def test_primary_is_the_most_specific_code_and_convention_replaces_the_value_codes():
    both = assign(TOU_GT, prog(energy([[(INF, 0.10)], [(INF, 0.25)]], tou(range(15, 21)), FLAT)), ("panel", "hour"))
    assert (both.codes, both.primary) == (("wrong_period", "wrong_value"), "wrong_period")
    rider = prog(energy([[(INF, 0.10512)]]), fixed=10.0)
    assert assign(FLAT_10, rider, ("panel",)).codes == ("wrong_value",)
    conv = assign(FLAT_10, rider, ("panel",), convention_explained=True)
    assert (conv.codes, conv.primary) == (("convention_mismatch",), "convention_mismatch")
    assert assign(FLAT_10, prog(energy([[(INF, 0.12)]])), ("panel",)).primary == "missing_component"
    assert reasons.PRIMARY_ORDER[0] == "compile_failed" and set(reasons.PRIMARY_ORDER) == set(reasons.CODES)


@pytest.mark.parametrize(("reason", "code"), [
    ("unscorable:lossy", "unsupported_feature_used"), ("unscorable:lossy:ratchet", "unsupported_feature_used"),
    ("parse:no_json_object", "compile_failed"), ("no_output", "compile_failed"),
    ("unscorable:projection:mixed_units", "compile_failed"), ("engine_error:timeout", "compile_failed"),
])
def test_an_output_with_no_runnable_program_is_compile_failed_unless_a_lossy_feature_was_used(reason, code):
    a = for_unrunnable(reason)
    assert (a.codes, a.primary, a.basis, a.families) == ((code,), code, "refusal", ())


@pytest.fixture(scope="module")
def flat_ctx(tmp_path_factory):
    d = tmp_path_factory.mktemp("panel")
    np.save(d / "c.npy", np.full(8760, 1.0))
    return ProbeContext.build([Profile("c", str(d / "c.npy"), np.full(8760, 1.0))])


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    with BillEngine(cache_path=tmp_path_factory.mktemp("bills") / "bills.sqlite", workers=1) as e:
        yield e


@pytest.mark.parametrize(("gt", "cand", "families"), [
    # identical programs: nothing fails
    (TOU_GT, TOU_GT, ()),
    # fixed charge $10 -> $12 on a constant load: every monthly bill is $2 off (> eps $0.50); no differential moves
    (FLAT_10, prog(energy([[(INF, 0.10)]]), fixed=12.0), ("panel",)),
    # peak one hour later on a constant load: the same number of peak hours, so the panel bills agree; the hour
    # probes at 14:00 and 20:00 see opposite prices
    (TOU_GT, prog(energy([[(INF, 0.10)], [(INF, 0.20)]], tou(range(15, 21)), FLAT)), ("hour",)),
    # ~730 kWh a month is past both breakpoints: the bill differs by 100 kWh x $0.02 = $2 (panel), the tier probes at
    # 500 and 600 kWh differ, and an hour probe adds kWh at the same marginal price $0.12 on both sides
    (TIER_GT, prog(energy([[(600.0, 0.10), (INF, 0.12)]])), ("panel", "tier")),
])
def test_failing_families_match_hand_derived_bills_and_agree_with_the_contracts_verdict(engine, flat_ctx, gt, cand,
                                                                                         families):
    got = failing_families(engine, gt, cand, flat_ctx)
    assert got == families
    assert (got == ()) == compare(engine, gt, cand, flat_ctx).correct
