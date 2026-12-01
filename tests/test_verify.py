"""Verifiers V1 (invariants), V2 (provenance) and V5 (plausibility) on synthetic programs and pages (spec §10.1).

Every V1 invariant has a violating fixture that is caught with its code and a valid fixture that passes. Expected
values are hand-derived (spec §10.1 rules, the pinned lexicon's keyword classes); synthetic pages only (R1).
"""

from __future__ import annotations

import copy
import io
import json
import zipfile

import numpy as np
import pytest

from tariff_compiler.data import eia861
from tariff_compiler.engine.canon import canonicalize
from tariff_compiler.engine.contract import ProbeContext, Profile
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.ir.model import Constant, RateProgram
from tariff_compiler.ir.project import canonical
from tariff_compiler.verify.v1 import Finding, v1
from tariff_compiler.verify.v2 import _Pages, check_constant, locate, v2
from tariff_compiler.verify.v5 import v5

P = {"spans": [{"page": 1, "quote": "x"}], "op": "identity"}


def c(value, unit, cls="base"):
    return {"value": value, "unit": unit, "charge_class": cls, "provenance": P}


def tier(price, unit="$/kWh", mx=None, mx_unit="kWh"):
    return {"max": None if mx is None else c(mx, mx_unit), "prices": [c(price, unit)]}


VALID = {
    "seasons": [{"name": "summer", "months": [6, 7, 8, 9]}, {"name": "winter", "months": [1, 2, 3, 4, 5, 10, 11, 12]}],
    "periods": [{"period": "on", "season": "summer", "daytypes": ["weekday"], "hours": [14, 20]},
                {"period": "off", "season": "summer", "daytypes": ["weekday"], "hours": [20, 14]},
                {"period": "off", "season": "summer", "daytypes": ["weekend"], "hours": [0, 24]},
                {"period": "off", "season": "winter", "daytypes": ["weekday", "weekend"], "hours": [0, 24]},
                {"period": "dmd", "season": "summer", "daytypes": ["weekday", "weekend"], "hours": [0, 24]},
                {"period": "dmd", "season": "winter", "daytypes": ["weekday", "weekend"], "hours": [0, 24]}],
    "energy": [{"period": "on", "tiers": [tier(0.2431)]},
               {"period": "off", "tiers": [tier(0.08, mx=500), tier(0.09, mx=1000), tier(0.10)]}],
    "demand_tou": [{"period": "dmd", "tiers": [tier(9.75, "$/kW")]}],
    "demand_flat": [{"seasons": ["summer"], "tiers": [tier(3.0, "$/kW", 100, "kW"), tier(2.5, "$/kW")]}],
    "fixed_charges": [c(0.55, "$/day"), c(-1.0, "$/month", "rider")],
    "minimum_charges": [c(25.0, "$/month")],
}


def edit(fn):
    p = copy.deepcopy(VALID)
    fn(p)
    return RateProgram.model_validate(p)


def test_the_valid_fixture_passes_every_invariant():
    assert v1(RateProgram.model_validate(VALID)) == []


def _set(path, value):
    def f(p):
        obj = p
        for k in path[:-1]:
            obj = obj[k]
        obj[path[-1]] = value
    return f


@pytest.mark.parametrize(("change", "expected"), [
    # 1. seasons partition the 12 months (a hole or a double month also shows in the cells it leaves)
    (_set(["seasons", 1, "months"], [1, 2, 3, 4, 5, 10, 11]),
     [Finding("season_month_missing", "/seasons@month12"), Finding("cell_uncovered", "energy@weekday/m12/h0", 48),
      Finding("cell_uncovered", "demand_tou@weekday/m12/h0", 48)]),
    (_set(["seasons", 1, "months"], [1, 2, 3, 4, 5, 6, 10, 11, 12]),
     [Finding("season_month_duplicate", "/seasons@month6"), Finding("cell_overlap", "energy@weekday/m6/h14", 6)]),
    (_set(["periods", 4, "season"], "spring"),
     [Finding("unknown_season", "/periods/4/season"), Finding("cell_uncovered", "demand_tou@weekday/m6/h0", 4 * 24 * 2)]),
    (_set(["demand_flat", 0, "seasons"], ["spring"]), [Finding("unknown_season", "/demand_flat/0/seasons")]),
    (_set(["seasons", 1, "name"], "summer"),
     [Finding("duplicate_name", "/seasons/summer"), Finding("unknown_season", "/periods/3/season"),
      Finding("unknown_season", "/periods/5/season")]),
    # 2. one period per cell, per component
    (_set(["periods", 2, "daytypes"], ["weekday"]),  # summer weekends lose their rule; weekdays get two
     [Finding("cell_uncovered", "energy@weekend/m6/h0", 4 * 24), Finding("cell_overlap", "energy@weekday/m6/h14", 4 * 6)]),
    (_set(["periods", 3, "daytypes"], ["weekday"]), [Finding("cell_uncovered", "energy@weekend/m1/h0", 8 * 24)]),
    (_set(["periods", 1, "hours"], [20, 13]), [Finding("cell_uncovered", "energy@weekday/m6/h13", 4)]),
    (_set(["demand_tou", 0, "period"], "on"), [Finding("cell_uncovered", "demand_tou@weekday/m1/h0", 2 * 12 * 24 - 4 * 6)]),
    (lambda p: p["energy"].append(copy.deepcopy(p["energy"][0])), [Finding("duplicate_name", "/energy/on")]),
    (_set(["demand_flat"], [{"seasons": ["summer"], "tiers": [tier(3.0, "$/kW")]},
                            {"seasons": ["summer", "winter"], "tiers": [tier(2.0, "$/kW")]}]),
     [Finding("flat_season_overlap", "/demand_flat@summer")]),
    # 3. tiers monotone
    (_set(["energy", 1, "tiers", 1, "max"], None), [Finding("tier_max_missing", "/energy/1/tiers/1/max")]),
    (_set(["energy", 1, "tiers", 1, "max"], c(400, "kWh")), [Finding("tier_not_increasing", "/energy/1/tiers/1/max")]),
    (_set(["energy", 1, "tiers", 1, "max"], c(500, "kWh")), [Finding("tier_not_increasing", "/energy/1/tiers/1/max")]),
    # 4. non-negative (base constants)
    (_set(["energy", 0, "tiers", 0, "prices", 0, "value"], -0.01), [Finding("negative_value", "/energy/0/tiers/0/prices/0")]),
    # 5. valid units
    (_set(["energy", 0, "tiers", 0, "prices", 0, "unit"], "$/kW"), [Finding("invalid_unit", "/energy/0/tiers/0/prices/0")]),
    (_set(["energy", 1, "tiers", 0, "max", "unit"], "kW"), [Finding("invalid_unit", "/energy/1/tiers/0/max")]),
    (_set(["demand_tou", 0, "tiers", 0, "prices", 0, "unit"], "¢/kWh"), [Finding("invalid_unit", "/demand_tou/0/tiers/0/prices/0")]),
    (_set(["fixed_charges", 0, "unit"], "$/kWh"), [Finding("invalid_unit", "/fixed_charges/0")]),
    (_set(["minimum_charges", 0, "unit"], "$/year"), [Finding("invalid_unit", "/minimum_charges/0")]),  # annual: lossy
    (lambda p: p["energy"][0]["tiers"][0]["prices"].append(c(3.0, "¢/kWh")),
     [Finding("mixed_units", "/energy/0/tiers/0/prices")]),
])
def test_each_invariant_violation_is_caught_with_its_code(change, expected):
    assert v1(edit(change)) == expected


def test_v1_valid_variants_pass():
    """Valid forms the invariants must not flag: a negative non-base constant, a rider in another unit, a last tier
    with a maximum, demand periods distinct from energy periods, a season without flat demand."""
    p = copy.deepcopy(VALID)
    p["energy"][0]["tiers"][0]["prices"].append(c(-0.4, "¢/kWh", "adjustment"))
    p["energy"][1]["tiers"][2]["max"] = c(5000, "kWh")
    assert v1(RateProgram.model_validate(p)) == []


# --- V2 ------------------------------------------------------------------------------------------------------------

PAGES = [
    "Schedule R. Customer   Charge:\n$10.00 per month\nEnergy Charge: 10.5¢ per kWh for the first 500 kWh\n"
    "Over 500 kWh: 12.25¢ per kWh\nBasic charge $0.40 per day",
    "Demand Charge: $9.75 per kW\nDistribution Charge 4.10¢ per kWh, Transmission Charge 2.15¢ per kWh\n"
    "Serving 500 customers\nFirst 50¢ per kWh\nDistribution 4.10¢ per kWh and Transmission $2.15 per kWh",
]


def k(value, unit, page, quote, op="identity"):
    return Constant.model_validate({"value": value, "unit": unit,
                                    "provenance": {"spans": [{"page": page, "quote": quote}], "op": op}})


@pytest.mark.parametrize(("kind", "const", "code"), [
    ("fixed", k(10.0, "$/month", 1, "Customer Charge: $10.00 per month"), "ok"),  # whitespace and line break differ
    ("fixed", k(10.0, "$/month", 2, "Customer Charge: $10.00 per month"), "quote_not_on_page"),
    ("fixed", k(10.0, "$/month", 3, "Customer Charge"), "bad_page"),
    ("fixed", k(10.0, "$/month", 1, "  "), "no_quote"),
    ("fixed", Constant(value=10.0, unit="$/month"), "no_span"),
    ("energy_price", k(0.105, "$/kWh", 1, "Energy Charge: 10.5¢ per kWh"), "ok"),  # cents printed, dollars given
    ("energy_price", k(10.5, "¢/kWh", 1, "Energy Charge: 10.5¢ per kWh"), "ok"),
    ("energy_price", k(0.105, "¢/kWh", 1, "Energy Charge: 10.5¢ per kWh"), "value_not_in_quote"),  # wrong unit
    ("energy_price", k(0.1225, "$/kWh", 1, "Energy Charge: 10.5¢ per kWh"), "value_not_in_quote"),
    ("energy_price", k(10.0, "$/kWh", 1, "Customer Charge: $10.00 per month"), "keyword_class_missing"),
    ("demand_price", k(9.75, "$/kW", 2, "Demand Charge: $9.75 per kW"), "ok"),
    ("energy_max", k(500, "kWh", 1, "for the first 500 kWh"), "ok"),
    ("energy_max", k(500, "kWh", 2, "Serving 500 customers"), "keyword_class_missing"),
    ("energy_price", k(6.25, "¢/kWh", 2, "Distribution Charge 4.10¢ per kWh, Transmission Charge 2.15¢ per kWh", "sum"), "ok"),
    ("energy_price", k(0.0625, "$/kWh", 2, "Distribution Charge 4.10¢ per kWh, Transmission Charge 2.15¢ per kWh", "sum"), "ok"),
    ("energy_price", k(0.0625, "$/kWh", 2, "Distribution Charge 4.10¢ per kWh, Transmission Charge 2.15¢ per kWh"),
     "value_not_in_quote"),  # the same value without the declared op
    ("fixed", k(12.1667, "$/month", 1, "Basic charge $0.40 per day", "unit_conversion"), "ok"),  # 0.40 x 365/12
    ("fixed", k(12.17, "$/month", 1, "Basic charge $0.40 per day", "unit_conversion"), "ok"),  # 12.1667 to 2 decimals
    ("fixed", k(12.20, "$/month", 1, "Basic charge $0.40 per day", "unit_conversion"), "value_not_in_quote"),
    ("fixed", k(12.1667, "$/month", 1, "Basic charge $0.40 per day"), "value_not_in_quote"),
    ("fixed", k(0.0, "$/month", 1, "nothing"), "zero_exempt"),
    ("energy_max", k(0.5, "kWh", 2, "First 50¢ per kWh"), "value_not_in_quote"),  # no cents form for a quantity
    ("energy_price", k(6.25, "¢/kWh", 2, "Distribution 4.10¢ per kWh and Transmission $2.15 per kWh", "sum"),
     "value_not_in_quote"),  # summands in different units
])
def test_v2_citation_cases(kind, const, code):
    assert check_constant(kind, const, _Pages(PAGES)) == code


CONV_PAGES = [
    "Facilities charge $120.00 per year\nBasic charge $0.40 per day\nBasic charge (cents per day): 40\n"
    "Facilities charge (cents per year): 1200\nEnergy (cents per kWh): 10.5\nEnergy $0.105 per kWh",
    "Generation 1.00¢ per kWh, Distribution 2.00¢ per kWh, Transmission 4.00¢ per kWh, Delivery 8.00¢ per kWh\n"
    "Energy Charge $0.04 per kWh\nServing 2 customers",
]


@pytest.mark.parametrize(("kind", "const", "code"), [
    # unit_conversion: only the spec §7.2 canonicalization factors (365/12, 1/12, cents <-> dollars, their products)
    ("fixed", k(10.0, "$/month", 1, "Facilities charge $120.00 per year", "unit_conversion"), "ok"),  # 120 / 12
    ("fixed", k(10.01, "$/month", 1, "Facilities charge $120.00 per year", "unit_conversion"), "value_not_in_quote"),
    ("fixed", k(12.0, "$/month", 1, "Basic charge $0.40 per day", "unit_conversion"), "value_not_in_quote"),  # 0.40 x 30
    ("fixed", k(12.1667, "$/month", 1, "Basic charge (cents per day): 40", "unit_conversion"), "ok"),  # 40 x 0.01 x 365/12
    ("fixed", k(1.0, "$/month", 1, "Facilities charge (cents per year): 1200", "unit_conversion"), "ok"),  # 1200 x 0.01/12
    ("energy_price", k(0.105, "$/kWh", 1, "Energy (cents per kWh): 10.5", "unit_conversion"), "ok"),  # 10.5 x 0.01
    ("energy_price", k(10.5, "¢/kWh", 1, "Energy $0.105 per kWh", "unit_conversion"), "ok"),  # 0.105 x 100
    # sum: at most three summands, each with the field's keyword class
    ("energy_price", k(0.07, "$/kWh", 2, "Generation 1.00¢ per kWh, Distribution 2.00¢ per kWh, Transmission 4.00¢ per kWh",
                       "sum"), "ok"),  # 1 + 2 + 4 cents
    ("energy_price", k(0.15, "$/kWh", 2, "Generation 1.00¢ per kWh, Distribution 2.00¢ per kWh, Transmission 4.00¢ per kWh, "
                       "Delivery 8.00¢ per kWh", "sum"), "value_not_in_quote"),  # 1 + 2 + 4 + 8: four summands
    ("energy_price", Constant.model_validate({"value": 2.04, "unit": "$/kWh", "provenance": {"op": "sum", "spans": [
        {"page": 2, "quote": "Energy Charge $0.04 per kWh"}, {"page": 2, "quote": "Serving 2 customers"}]}}),
     "keyword_class_missing"),  # 0.04 + 2: the customer count has no energy keyword
])
def test_v2_conversion_factors_and_sum_limits(kind, const, code):
    assert check_constant(kind, const, _Pages(CONV_PAGES)) == code


def test_v2_sum_must_stay_on_one_page():
    const = Constant.model_validate({"value": 0.1675, "unit": "$/kWh", "provenance": {"op": "sum", "spans": [
        {"page": 1, "quote": "Energy Charge: 10.5¢ per kWh"}, {"page": 2, "quote": "Distribution Charge 4.10¢ per kWh"}]}})
    assert check_constant("energy_price", const, _Pages(PAGES)) == "sum_pages_differ"


def test_v2_counts_failures_over_a_program_and_exempts_zero_values():
    prog = RateProgram.model_validate({
        "seasons": [{"name": "y", "months": list(range(1, 13))}],
        "periods": [{"period": "a", "season": "y", "daytypes": ["weekday", "weekend"], "hours": [0, 24]}],
        "energy": [{"period": "a", "tiers": [
            {"max": k(500, "kWh", 1, "for the first 500 kWh").model_dump(),
             "prices": [k(0.105, "$/kWh", 1, "Energy Charge: 10.5¢ per kWh").model_dump()]},
            {"max": None, "prices": [k(0.1300, "$/kWh", 1, "Over 500 kWh: 12.25¢ per kWh").model_dump()]}]}],
        "fixed_charges": [k(10.0, "$/month", 1, "Customer Charge: $10.00 per month").model_dump()],
        "minimum_charges": [{"value": 0, "unit": "$/month"}]})
    r = v2(prog, PAGES)
    assert (r.numbers, r.failures, r.zero_exempt) == (4, 1, 1)
    assert r.by_path["/energy/0/tiers/1/prices/0"] == "value_not_in_quote"
    assert dict(r.codes) == {"ok": 3, "value_not_in_quote": 1}


def test_locate_ignores_whitespace_differences_only():
    assert locate("Customer Charge: $10.00", PAGES[0]) == [(12, 37)]  # "Schedule R. " is 12 chars; 25 matched
    assert locate("Customer Charge $10.00", PAGES[0]) == []


# --- V5 ------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def flat_panel(tmp_path_factory):
    d = tmp_path_factory.mktemp("v5")
    np.save(d / "const.npy", np.full(8760, 1.0))
    return [Profile("const", str(d / "const.npy"), np.full(8760, 1.0))]


@pytest.fixture(scope="module")
def engine():
    e = BillEngine(cache_path=None, workers=1)
    yield e
    e.close()


FLAT = [[0] * 24 for _ in range(12)]
REC = {"fixedchargefirstmeter": 10.0, "fixedchargeunits": "$/month", "energyratestructure": [[{"rate": 0.10}]],
       "energyweekdayschedule": FLAT, "energyweekendschedule": FLAT}


@pytest.mark.parametrize(("eia", "status", "ratio"), [
    (0.12, "ok", (120 + 876) / 8760 / 0.12),  # 8760 kWh at $0.10 + 12 x $10 = $996 a year
    (0.0379, "ok", (120 + 876) / 8760 / 0.0379),  # 0.113699 / 0.0379 = 2.99996: inside the band
    (0.0378, "flag", (120 + 876) / 8760 / 0.0378),  # 3.0079: just above it
    (1.2, "flag", (120 + 876) / 8760 / 1.2),  # 0.0948 < 0.1
    (1.1369, "ok", (120 + 876) / 8760 / 1.1369),  # 0.1136986 / 1.1369 = 0.100008: inside the band
    (1.137, "flag", (120 + 876) / 8760 / 1.137),  # 0.0999988: just below it
    (None, "abstain", None),
    (0.0, "abstain", None),
])
def test_v5_ratio_of_panel_bill_per_kwh_to_the_eia_price(engine, flat_panel, eia, status, ratio):
    r = v5(engine, canonicalize(REC), ProbeContext.build(flat_panel, {}), eia)
    assert r.status == status
    if ratio is None:
        assert r.reason == "no_eia_price"
    else:
        assert r.ratio == pytest.approx(ratio, rel=1e-9)


def test_v5_uses_the_applicability_scaled_profile_and_abstains_without_a_program(engine, flat_panel):
    ctx = ProbeContext.build(flat_panel, {"peakkwcapacitymax": 0.5})  # peak 1 kW > 0.5: scaled to 0.9 x 0.5 = 0.45
    r = v5(engine, canonicalize(REC), ctx, 0.10)
    assert r.bill_per_kwh == pytest.approx((120 + 0.10 * 8760 * 0.45) / (8760 * 0.45))
    assert v5(engine, None, ctx, 0.10).reason == "not_runnable"


def test_v5_runs_on_the_projected_ir(engine, flat_panel):
    prog = RateProgram.model_validate({"seasons": [{"name": "y", "months": list(range(1, 13))}],
                                       "periods": [{"period": "a", "season": "y", "daytypes": ["weekday", "weekend"], "hours": [0, 24]}],
                                       "energy": [{"period": "a", "tiers": [{"prices": [{"value": 10.0, "unit": "¢/kWh"}]}]}],
                                       "fixed_charges": [{"value": 120.0, "unit": "$/year"}]})
    r = v5(engine, canonical(prog), ProbeContext.build(flat_panel, {}), 0.12)
    assert r.ratio == pytest.approx((120 + 876) / 8760 / 0.12)


# --- EIA-861 table ---------------------------------------------------------------------------------------------------

def _xlsx(rows):
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "States"
    for r in rows:
        ws.append(r)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


HEAD = ["Data Year", "Utility Number", "Utility Name", "Part", "Service Type", "Data Type\nO = Observed\nI = Imputed",
        "State", "Ownership", "BA Code"]
SHEET = [
    [None] * 9 + ["RESIDENTIAL", None, None, "COMMERCIAL", None, None],
    [None] * 9 + ["Revenues", "Sales", "Customers", "Revenues", "Sales", "Customers"],
    HEAD + ["Thousand Dollars", "Megawatthours", "Count", "Thousand Dollars", "Megawatthours", "Count"],
    [2025, 101, "Synthetic A", "A", "Bundled", "O", "NM", "x", "x", 1000, 8000, 900, 600, 4000, 50],
    [2025, 101, "Synthetic A", "A", "Bundled", "I", "TX", "x", "x", 500, 5000, 400, ".", ".", "."],
    [2025, 101, "Synthetic A", "C", "Delivery", "O", "NM", "x", "x", 9999, 1, 1, 9999, 1, 1],
    [2025, 202, "Synthetic B", "B", "Energy", "O", "NM", "x", "x", 300, 3000, 10, 300, 3000, 10],
    [2025, 303, "Synthetic C", "A", "Bundled", "O", "NM", "x", "x", 5, 0, 1, None, None, None],  # no sales: no price
    ["Total", None, None, None, None, None, None, None, None, 1, 1, 1, 1, 1, 1],
]


def test_eia861_prices_are_bundled_revenue_over_sales_summed_across_states(tmp_path):
    sales = eia861.parse_sales(_xlsx(SHEET))
    assert set(sales) == {(101, "Residential"), (101, "Commercial")}  # delivery-only and energy-only rows ignored
    res = sales[(101, "Residential")]
    assert (res["revenue_kusd"], res["sales_mwh"], res["rows"], res["imputed_rows"]) == (1500, 13000, 2, 1)
    assert sales[(101, "Commercial")]["rows"] == 1  # "." is no value
    z = tmp_path / "f.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr(eia861.MEMBER, _xlsx(SHEET))
    out = eia861.build_table(z, tmp_path / "t.json")
    assert (out["utility_sectors"], out["rows"], out["imputed_rows"]) == (2, 3, 1)
    t = eia861.load_table(tmp_path / "t.json")
    assert t.price(101, "Residential") == pytest.approx(1500 / 13000, abs=1e-6)  # 0.115385 $/kWh
    assert t.price("101", "Commercial") == pytest.approx(0.15)
    assert t.price(202, "Residential") is None and t.price(None, "Residential") is None
    assert json.loads((tmp_path / "t.json").read_text())["source"]["zip_sha256"] == out["zip_sha256"]


def test_eia861_refuses_an_unexpected_layout():
    bad = copy.deepcopy(SHEET)
    bad[1][10] = "Customers"
    with pytest.raises(eia861.EIAFormatError):
        eia861.parse_sales(_xlsx(bad))
