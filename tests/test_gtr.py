"""P0.2 GT-R filter (spec §12, §12.1) through ``evaluate`` / ``apply_collisions``.

Fixture: the real PNM 1A record and the text of its cited document (spec-mandated fixture).
Synthetic one-page documents cover the rule's other branches; expected outcomes come from §12.1.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tariff_compiler.bench.build import Row, apply_collisions, evaluate
from tariff_compiler.data.extract import Doc

FX = json.loads((Path(__file__).parent / "fixtures" / "pnm_1a.json").read_text())
FLAT = [[0] * 24 for _ in range(12)]


def run(record, pages):
    return evaluate(record, Doc("d" * 64, "pdf", pages), {"sha256": "d" * 64})


def rec(**kw):
    base = {"label": "x", "eiaid": 1, "sector": "Residential", "name": "R-1", "source": "u",
            "fixedchargefirstmeter": 9.37, "fixedchargeunits": "$/month",
            "energyratestructure": [[{"rate": 0.11873}]], "energyweekdayschedule": FLAT, "energyweekendschedule": FLAT}
    base.update(kw)
    return base


PAD = "\n" + "Terms and conditions of service apply. " * 6


def test_pnm_1a_real_record_is_excluded_for_alignment():
    row = run(FX["record"], FX["pages"])
    assert (row.status, row.reason, row.detail) == ("excluded", "alignment", ["missing:customer=12.79"])


def test_pnm_1a_copy_with_printed_customer_charge_is_admitted():
    r = copy.deepcopy(FX["record"])
    r["fixedchargefirstmeter"] = 10.94
    row = run(r, FX["pages"])
    assert (row.status, row.presence) == ("gtr", "present")


def test_role_conflict_in_region_fails_but_unknown_role_is_consistent():
    ok = ["Customer Charge: $9.37 per month\nEnergy Charge: $0.11873 per kWh\nAdvice No. 9.37 filed" + PAD]
    assert run(rec(), ok).status == "gtr"
    clash = ["Customer Charge: $9.37 per month\nEnergy Charge: $0.11873 per kWh\nDemand Charge: $9.37 per kW" + PAD]
    row = run(rec(), clash)
    assert row.reason == "alignment" and row.detail[0].startswith("role_conflict:9.37")


def test_minimum_charge_equal_to_customer_charge_matches_same_occurrence():
    text = ["Customer Charge: $9.37 per month\nEnergy Charge: $0.11873 per kWh" + PAD]
    assert run(rec(mincharge=9.37, minchargeunits="$/month"), text).status == "gtr"


def test_small_quantities_need_lexicon_adjacency_cumulative_or_block():
    tiers = [[{"rate": 0.11873, "max": 500}, {"rate": 0.13312, "max": 1500}, {"rate": 0.15}]]
    blocks = ["Customer Charge: $9.37 per month\nFirst 500 kWh $0.11873 per kWh\nNext 1,000 kWh $0.13312 per kWh\nOver 1,500 kWh $0.15 per kWh" + PAD]
    assert run(rec(energyratestructure=tiers), blocks).status == "gtr"
    bare = ["Customer Charge: $9.37 per month\nBlock A $0.11873 per kWh\nBlock B $0.13312 per kWh\nBlock C $0.15 per kWh\nSee 500 and 1500" + PAD]
    row = run(rec(energyratestructure=tiers), bare)
    assert row.reason == "alignment" and any(f.startswith("small_missing:energyratestructure.max") for f in row.detail)


def test_presence_absent_unknown_present_for_clock_times():
    tou = [[0] * 16 + [1] * 5 + [0] * 3 for _ in range(12)]  # on-peak 16:00-21:00
    r = rec(energyratestructure=[[{"rate": 0.11873}], [{"rate": 0.31873}]], energyweekdayschedule=tou)
    prices = "Customer Charge: $9.37 per month\nOff-peak $0.11873 per kWh\nOn-peak $0.31873 per kWh\n"
    assert run(r, [prices + "On-peak hours: 4:00 p.m. to 9:00 p.m. weekdays" + PAD]).status == "gtr"
    row = run(r, [prices + "On-peak hours: 3:00 p.m. to 8:00 p.m. weekdays" + PAD])
    assert (row.reason, row.presence) == ("structural_misalignment", "absent")
    row = run(r, [prices + "On-peak hours are defined in the Company's rules" + PAD])
    assert (row.status, row.presence) == ("gtr_unknown", "unknown")


def test_lossy_non_padable_and_token_cap_are_reason_coded():
    assert run(rec(lookbackpercent=0.8), ["x" * 300]).reason == "lossy"
    tou = [[0] * 12 + [1] * 12 for _ in range(12)]
    bad = rec(energyratestructure=[[{"rate": 0.1, "max": 100}, {"rate": 0.2}], [{"rate": 0.3, "max": 300}, {"rate": 0.4}]],
              energyweekdayschedule=tou, energyweekendschedule=tou)
    assert run(bad, ["x" * 300]).reason == "non_padable"
    assert run(rec(), ["word " * 130_000]).reason == "token_cap"


@pytest.mark.parametrize("same_program,expected", [(True, {"gtr", "excluded:duplicate"}), (False, {"excluded:collision"})])
def test_descriptor_collisions(same_program, expected):
    a, b = rec(label="a"), rec(label="b", fixedchargefirstmeter=9.37 if same_program else 8.00)
    rows = [Row(label=r["label"], url="u", doc_sha256="d", eiaid=1, utility="U", sector="Residential", name="R-1",
                status="gtr", program_hash="h" if same_program else r["label"]) for r in (a, b)]
    apply_collisions(rows, {"a": a, "b": b})
    assert {r.status if r.status == "gtr" else f"excluded:{r.reason}" for r in rows} == expected


def test_consistency_is_only_checked_inside_the_region():
    page0 = "Customer Charge: $9.37 per month\nEnergy Charge: $0.11873 per kWh" + PAD
    filler = "General rules." + PAD
    far = "Rider X Demand Charge: $9.37 per kW" + PAD  # 9.37 repeats, so it does not seed the region
    assert run(rec(), [page0, filler, filler, far]).status == "gtr"
    assert run(rec(), [page0, far]).reason == "alignment"  # page 1 is inside region (page 0 +- 1)


def test_presence_of_season_boundaries_accepts_either_side_month():
    sched = [[1] * 24 if 5 <= m <= 8 else [0] * 24 for m in range(12)]  # summer = Jun..Sep
    r = rec(energyratestructure=[[{"rate": 0.11873}], [{"rate": 0.13312}]], energyweekdayschedule=sched, energyweekendschedule=sched)
    prices = "Customer Charge: $9.37 per month\nWinter $0.11873 per kWh\nSummer $0.13312 per kWh\n"
    assert run(r, [prices + "Summer: June 1 through September 30" + PAD]).status == "gtr"
    row = run(r, [prices + "Summer: billing months of July and August" + PAD])
    assert (row.reason, row.presence) == ("structural_misalignment", "absent")


def test_cents_are_recognized_only_when_marked_next_to_the_number():
    marked = ["Customer Charge: $9.37 per month\nEnergy Charge: 11.873¢ per kWh" + PAD]
    assert run(rec(), marked).status == "gtr"
    header_only = ["Customer Charge: $9.37 per month\nEnergy Charge (cents per kWh): 11.873" + PAD]
    assert run(rec(), header_only).detail == ["missing:energy=0.11873"]
