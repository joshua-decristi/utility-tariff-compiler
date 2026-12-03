"""The baselines scorer on a reply that parses but is not runnable: P's refusal and canonicalization's refusal keep
their own reason codes (``unscorable:projection:<reason>`` / ``unscorable:<reason>``), the row is ``compile_failed`` and
a hard fail, V2 is still reported, and V5 abstains as not runnable. No engine is needed on this path."""

from __future__ import annotations

import json

from tariff_compiler.compiler.baselines import Attempt
from tariff_compiler.devrun.score import score_one

PAGES = ["Rate schedule", "Energy Charge: 10.0¢ per kWh"]
YEAR = [{"name": "year", "months": list(range(1, 13))}]


def const(value: float, unit: str = "¢/kWh") -> dict[str, object]:
    return {"value": value, "unit": unit, "charge_class": "base",
            "provenance": {"spans": [{"page": 2, "quote": "Energy Charge: 10.0¢ per kWh"}], "op": "identity"}}


def flat(price: dict[str, object]) -> str:
    period = {"period": "all", "season": "year", "daytypes": ["weekday", "weekend"], "hours": [0, 24]}
    return json.dumps({"seasons": YEAR, "periods": [period],
                       "energy": [{"period": "all", "tiers": [{"max": None, "prices": [price]}]}]})


def non_padable() -> str:
    """Tier maxima differ between two periods that share every month: canonicalization refuses (``non_padable``)."""
    return json.dumps({
        "seasons": YEAR,
        "periods": [{"period": "peak", "season": "year", "daytypes": ["weekday"], "hours": [14, 20]},
                    {"period": "off", "season": "year", "daytypes": ["weekday"], "hours": [20, 14]},
                    {"period": "off", "season": "year", "daytypes": ["weekend"], "hours": [0, 24]}],
        "energy": [{"period": "peak", "tiers": [{"max": const(500, "kWh"), "prices": [const(10.0)]},
                                                {"max": None, "prices": [const(12.0)]}]},
                   {"period": "off", "tiers": [{"max": const(1000, "kWh"), "prices": [const(10.0)]},
                                               {"max": None, "prices": [const(11.0)]}]}]})


def run(content: str) -> dict[str, object]:
    return score_one(Attempt(0, "ok", content=content, finish_reason="stop"), gt={}, ctx=None, pages=PAGES, meta=None,
                     engine=None, eia_price=0.15).to_json()


def test_a_flat_rate_reference_parses_and_is_runnable_so_the_unrunnable_cases_below_differ_only_in_one_field():
    from tariff_compiler.verify.checks import check
    checked = check(flat(const(10.0)), "stop", None, PAGES)
    assert checked.canon is not None and checked.unrunnable is None


def test_a_price_unit_p_cannot_project_is_scored_unscorable_projection():
    row = run(flat(const(10.0, "$/kW")))
    assert (row["status"], row["reason"], row["v0_ok"], row["hard_fail"]) == (
        "compile_failed", "unscorable:projection:invalid_unit:energy_price", True, True)
    assert (row["v1"], row["v5"]["status"], row["v5"]["reason"]) == ({"invalid_unit": 1}, "abstain", "not_runnable")


def test_tier_maxima_canonicalization_cannot_pad_are_scored_unscorable_with_its_reason():
    row = run(non_padable())
    assert (row["status"], row["reason"], row["v0_ok"], row["hard_fail"]) == (
        "compile_failed", "unscorable:non_padable", True, True)
    assert (row["v1"], row["v5"]["status"], row["v5"]["reason"]) == ({}, "abstain", "not_runnable")
    # six nonzero numbers; the quote holds only "10.0", so 500, 12.0, 1000 and 11.0 fail V2: S = (hard fail, 4, no flag)
    assert (row["v2"]["numbers"], row["v2"]["failures"], row["S"]) == (6, 4, [1, 4, 0])
