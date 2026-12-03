"""Checks on the pinned ``engine/canon.py`` at its public functions, for mutants an earlier suite let through.

``str(NotScorable)`` is persisted (``bench/build.py`` stores it in each instance row's ``detail``), so the exact refusal
text is part of the contract and is checked here as "<reason>: <detail>" (or "<reason>" with no detail). Other expected
values come from the module's documented rules: schedules are 12x24 integer matrices indexing the structure's periods,
a missing weekend schedule is the weekday one, a tier without a rate costs 0, uniform periods adopt the breakpoints of
the tiered period they share a month with, flat-demand months default to period 0 for all 12 months, the lossy detector
lists ratchets (lookback percent/range > 0 or any lookbackmonth0-11 true), non-kWh / non-kW units and unknown fixed or
minimum units; ``program_hash`` is the first 24 hex digits of the sha256 of compact sorted-key JSON; ``to_pysam_rates``
writes PySAM ElectricityRates inputs with 1-based periods and tiers (energy rows [period, tier, max, 0 = kWh, buy,
sell 0]). Every record is invented.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from tariff_compiler.engine import canon as cn
from tariff_compiler.engine.canon import INF, NotScorable

ZERO = [[0] * 24 for _ in range(12)]


def refusal(r: dict) -> str:
    with pytest.raises(NotScorable) as e:
        cn.canonicalize(r)
    return str(e.value)


def test_not_scorable_text_is_reason_then_detail():
    assert (str(NotScorable("lossy")), str(NotScorable("lossy", "ratchet"))) == ("lossy", "lossy: ratchet")
    assert NotScorable("malformed", "x").reason == "malformed"


@pytest.mark.parametrize(
    ("record", "text"),
    [
        (
            {"energyratestructure": [[{"rate": 0.1}]], "energyweekdayschedule": [[0] * 23 for _ in range(12)]},
            "malformed: energyweekdayschedule is not 12x24",
        ),
        (
            {
                "energyratestructure": [[{"rate": 0.1}]],
                "energyweekdayschedule": ZERO,
                "energyweekendschedule": [[0] * 24 for _ in range(11)],
            },
            "malformed: energyweekendschedule is not 12x24",
        ),
        (
            {"energyratestructure": [[{"rate": 0.1}]], "energyweekdayschedule": [[1] * 24 for _ in range(12)]},
            "malformed: energyweekdayschedule references period 1 of 1",
        ),
        (
            {"energyratestructure": [[{"rate": 0.1}]], "energyweekdayschedule": [[0.0] * 24 for _ in range(12)]},
            "malformed: energyweekdayschedule references period 0.0 of 1",
        ),
        (
            {"demandratestructure": [[{"rate": 5}]], "demandweekdayschedule": [[0] * 24 for _ in range(12)][:-1]},
            "malformed: demandweekdayschedule is not 12x24",
        ),
        (
            {
                "demandratestructure": [[{"rate": 5}]],
                "demandweekdayschedule": ZERO,
                "demandweekendschedule": [[2] * 24] * 12,
            },
            "malformed: demandweekendschedule references period 2 of 1",
        ),
        ({"energyratestructure": [[]]}, "malformed: empty energy period"),
        ({"demandratestructure": [[{"rate": 1}], []]}, "malformed: empty demand period"),
        ({"flatdemandstructure": [[]]}, "malformed: empty flat demand period"),
        ({"flatdemandstructure": [[{"rate": 1}]], "flatdemandmonths": [0] * 11}, "malformed: flatdemandmonths"),
        ({"flatdemandstructure": [[{"rate": 1}]], "flatdemandmonths": [0.0] * 12}, "malformed: flatdemandmonths"),
        ({"flatdemandstructure": [[{"rate": 1}]], "flatdemandmonths": [1] * 12}, "malformed: flatdemandmonths"),
        ({"lookbackpercent": 0.5, "coincidentratestructure": [[{"rate": 1}]]}, "lossy: coincident_demand,ratchet"),
    ],
)
def test_canonicalize_refusals_name_the_reason_and_the_field(record, text):
    assert refusal(record) == text


def test_rows_of_the_wrong_length_are_refused_even_with_valid_values():
    rows = [[0] * 24 for _ in range(11)] + [[0] * 23]
    assert refusal({"energyratestructure": [[{"rate": 0.1}]], "energyweekdayschedule": rows}) == (
        "malformed: energyweekdayschedule is not 12x24"
    )


def test_canonicalize_defaults_weekend_rates_and_flat_demand_months():
    two = [[0] * 12 + [1] * 12 for _ in range(12)]
    c = cn.canonicalize(
        {
            "demandratestructure": [[{"rate": 5}], [{"rate": 8}]],
            "demandweekdayschedule": two,
            "energyratestructure": [[{"max": 100}, {"rate": 0}]],
            "energyweekdayschedule": ZERO,
            "flatdemandstructure": [[{"rate": 3}]],
            "minchargeunits": "$/year",
        }
    )
    assert c["demand_tou"]["weekend"] == two  # no weekend schedule: the weekday one
    assert c["energy"]["tiers"] == [[(100.0, 0.0), (INF, 0.0)]]  # no rate, or a zero rate, costs 0
    assert c["demand_flat"] == {"tiers": [[(INF, 3.0)]], "months": [0] * 12}
    assert (c["fixed_monthly"], c["min_monthly"]) == (0.0, 0.0)  # no minimum charge, whatever its unit
    assert cn.canonicalize({"fixedchargefirstmeter": 2, "fixedchargeunits": "$/day"})["fixed_monthly"] == (2 * 365 / 12)
    assert cn.canonicalize({"fixedchargefirstmeter": 12, "fixedchargeunits": "$/year"})["fixed_monthly"] == 1.0


def schedule(month_periods: dict[int, list[int]]) -> list[list[int]]:
    """Month index -> the periods it uses (spread over the day); other months use period 0."""
    out = []
    for m in range(12):
        ps = month_periods.get(m, [0])
        out.append([ps[h * len(ps) // 24] for h in range(24)])
    return out


def test_pad_refuses_two_tiered_periods_with_different_breakpoints_in_one_month():
    r = {
        "energyratestructure": [[{"rate": 0.1, "max": 100}, {"rate": 0.2}], [{"rate": 0.1, "max": 200}, {"rate": 0.3}]],
        "energyweekdayschedule": schedule({2: [0, 1]}),
    }
    assert refusal(r) == "non_padable: energy tier maxima differ within month 3"
    r["demandratestructure"], r["demandweekdayschedule"] = r.pop("energyratestructure"), r.pop("energyweekdayschedule")
    assert refusal(r) == "non_padable: demand tier maxima differ within month 3"


def test_a_uniform_period_adopts_the_breakpoints_of_the_tiered_period_it_shares_a_month_with():
    tiered_100 = [{"rate": 0.1, "max": 100}, {"rate": 0.2}]
    tiered_200 = [{"rate": 0.1, "max": 200}, {"rate": 0.3}]
    uniform_100 = [{"rate": 0.5, "max": 100}, {"rate": 0.5}]
    r = {
        "energyratestructure": [tiered_100, tiered_200, uniform_100],
        "energyweekdayschedule": schedule({0: [0, 2], 1: [1, 2]}),
    }
    # month 1: period 2 already has period 0's breakpoints; month 2: it adopts period 1's
    assert cn.canonicalize(r)["energy"]["tiers"][2] == [(200.0, 0.5), (INF, 0.5)]
    r["energyratestructure"][2] = [{"rate": 0.5}]  # uniform with no breakpoints of its own: two different ones
    assert refusal(r) == "non_padable: energy period 2 shares months with different breakpoints"


@pytest.mark.parametrize(
    ("record", "reasons"),
    [
        ({"lookbackrange": 1}, ["ratchet"]),
        ({"lookbackmonth3": "1"}, ["ratchet"]),
        ({"lookbackmonth12": "true"}, []),  # only lookbackmonth0-11
        ({"flatdemandunit": "kVA", "flatdemandstructure": [[{"rate": 1}]]}, ["flatdemandunit:kVA"]),
        ({"demandrateunit": "hp", "demandratestructure": [[{"rate": 1}]]}, ["demandrateunit:hp"]),
        ({"demandrateunit": "kW", "demandratestructure": [[{"rate": 1}]]}, []),
        ({"fixedchargefirstmeter": 5, "fixedchargeunits": "$/week"}, ["fixed_unit:$/week"]),
    ],
)
def test_lossy_reasons(record, reasons):
    assert cn.lossy_reasons(record) == reasons


def test_program_hash_is_24_hex_digits_of_compact_sorted_json():
    c = {"b": [1.5, None], "a": {"y": 1, "x": "é"}}
    want = hashlib.sha256(b'{"a":{"x":"\\u00e9","y":1},"b":[1.5,null]}').hexdigest()[:24]
    assert (
        cn.program_hash(c)
        == want
        == hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:24]
    )


def test_to_pysam_rates_writes_one_based_matrices_and_flat_defaults():
    empty = {"fixed_monthly": 9.0, "min_monthly": 2.0, "energy": None, "demand_tou": None, "demand_flat": None}
    ones = [[1] * 24 for _ in range(12)]
    assert cn.to_pysam_rates(empty) == {
        "en_electricity_rates": 1,
        "ur_metering_option": 0,
        "ur_monthly_fixed_charge": 9.0,
        "ur_monthly_min_charge": 2.0,
        "ur_annual_min_charge": 0.0,
        "ur_enable_billing_demand": 0,
        "ur_ec_sched_weekday": ones,
        "ur_ec_sched_weekend": ones,
        "ur_ec_tou_mat": [[1, 1, INF, 0, 0.0, 0.0]],
        "ur_dc_enable": 0,
        "ur_dc_sched_weekday": ones,
        "ur_dc_sched_weekend": ones,
        "ur_dc_tou_mat": [[1, 1, INF, 0.0]],
        "ur_dc_flat_mat": [[m, 1, INF, 0.0] for m in range(12)],
    }
    full = empty | {
        "energy": {"tiers": [[(100.0, 0.1), (INF, 0.2)]], "weekday": ZERO, "weekend": ZERO},
        "demand_flat": {"tiers": [[(INF, 3.0)], [(50.0, 4.0), (INF, 5.0)]], "months": [0] * 6 + [1] * 6},
    }
    d = cn.to_pysam_rates(full)
    assert d["ur_ec_tou_mat"] == [[1, 1, 100.0, 0, 0.1, 0.0], [1, 2, INF, 0, 0.2, 0.0]]
    assert d["ur_dc_enable"] == 1 and d["ur_dc_tou_mat"] == [[1, 1, INF, 0.0]]
    assert d["ur_dc_flat_mat"] == [[m, 1, INF, 3.0] for m in range(6)] + [
        row for m in range(6, 12) for row in ([m, 1, 50.0, 4.0], [m, 2, INF, 5.0])
    ]
