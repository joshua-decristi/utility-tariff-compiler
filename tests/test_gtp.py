"""GT-P (spec §12): value ops, format ops 1-4 and their validators, on invented documents; the E5 set builder.

Every page text here is invented. Expected outputs are written from the spec's rules by hand (e.g. $0.40/day ->
$12.1667/month is the spec's own example), never read back from the ops.
"""

from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal

import pytest

from tariff_compiler import holdout, paths, viewer
from tariff_compiler.gtp import e5
from tariff_compiler.gtp import ops as g
from tariff_compiler.ir.importer import import_record
from tariff_compiler.ir.model import Constant, PeriodTiers, RateProgram, Season, Tier

YEAR = [Season(name="all", months=list(range(1, 13)))]


def fixed(value, unit="$/month", **more) -> RateProgram:
    return RateProgram(seasons=YEAR, fixed_charges=[Constant(value=value, unit=unit)], **more)


def energy(*values) -> RateProgram:
    return RateProgram(seasons=YEAR, energy=[PeriodTiers(period=f"p{i}", tiers=[Tier(prices=[Constant(value=v, unit="$/kWh")])])
                                             for i, v in enumerate(values)])


# --- value ops --------------------------------------------------------------------------------------------------------

def test_value_price_replaces_every_occurrence_with_new_distinctive_digits_and_the_label_follows():
    pages = ["Customer Charge: $10.50 per month\nThe $10.50 charge applies to every bill.",
             "Summary: customer charge 10.50 per month, 12 months a year."]
    it = g.value_price(fixed(10.5), pages, "La")
    assert (it.status, it.detail) == ("ok", {"kind": "fixed", "occurrences": 3, "gt_constants": 1})
    new = Decimal(str(it.gt.fixed_charges[0].value)).quantize(Decimal("0.01"))  # type: ignore[union-attr]
    assert Decimal("7.875") <= new <= Decimal("9.45") or Decimal("11.55") <= new <= Decimal("13.65")  # x[.75,.9] or x[1.1,1.3]
    assert it.pages == [p.replace("10.50", f"{new}") for p in pages]  # "12 months" untouched
    assert it.checks == {"old_absent": True, "new_present": True, "gt_updated": True}
    assert g.value_price(fixed(10.5), pages, "La").pages == it.pages  # seeded: the same label gives the same item
    # a value printed in cents and in dollars changes in both forms, each at its own precision
    pages = ["Energy 9.12¢ per kWh; that is $0.0912 per kWh."]
    it = g.value_price(energy(0.0912), pages, "Lb")
    new = Decimal(str(it.gt.energy[0].tiers[0].prices[0].value))  # type: ignore[union-attr]
    assert it.status == "ok" and it.pages == [f"Energy {new * 100:.2f}¢ per kWh; that is ${new:.4f} per kWh."]


def test_value_price_skips_are_counted_by_reason():
    assert g.value_price(fixed(12.0), ["Customer Charge $12.00 per month"], "L").reason == "not_distinctive"
    assert g.value_price(fixed(10.5), ["Customer Charge $10.94 per month"], "L").reason == "value_not_printed"
    shared = fixed(10.5, energy=[PeriodTiers(period="p", tiers=[
        Tier(max=Constant(value=10.5, unit="kWh"), prices=[Constant(value=0.1, unit="$/kWh")]),
        Tier(prices=[Constant(value=0.2, unit="$/kWh")])])])
    it = g.value_price(shared, ["Customer Charge $10.50 per month, first 10.5 kWh"], "L")
    # 10.5 is printed but is also a tier maximum; 0.1 and 0.2 are not printed
    assert (it.status, it.reason, it.detail["candidate_reasons"]) == (
        "skipped", "no_applicable_constant", {"value_not_printed": 2, "value_shared_with_quantity": 1})


def test_value_validator_fails_when_the_old_value_survives_or_the_new_count_is_off():
    assert g.validate_value(["$10.50 and $11.40"], Decimal("10.5"), Decimal("11.4"), 1) == {"old_absent": False,
                                                                                              "new_present": True}
    assert g.validate_value(["$11.40 and $11.40"], Decimal("10.5"), Decimal("11.4"), 1) == {"old_absent": True,
                                                                                              "new_present": False}


_WD = [[1 if 5 <= m <= 8 and 14 <= h < 20 else 0 for h in range(24)] for m in range(12)]
TOU = import_record({"label": "Lt", "eiaid": 1, "sector": "Residential", "name": "Schedule TOU",
                     "energyratestructure": [[{"rate": 0.0912}], [{"rate": 0.2431}]], "energyweekdayschedule": _WD,
                     "energyweekendschedule": [[0] * 24 for _ in range(12)]}).program
TOU_PAGES = ["On-peak hours are 2:00 p.m. to 7:59 p.m. weekdays, June through September.\nSummer peak: 14:00 to 20:00"]


def test_value_time_moves_one_printed_boundary_and_the_rule_edges_that_meet_it():
    it = g.value_time(TOU, TOU_PAGES, "Lt")
    assert it.status == "ok" and it.checks == {"old_absent": True, "new_present": True}
    rules = [r.hours for r in it.gt.periods]  # type: ignore[union-attr]
    variants = {  # (rule hours) -> page, hand-rewritten for each boundary and direction
        ((0, 24), (20, 15), (15, 20), (0, 24)): "3:00 p.m. to 7:59 p.m.", ((0, 24), (20, 13), (13, 20), (0, 24)): "1:00 p.m. to 7:59 p.m.",
        ((0, 24), (21, 14), (14, 21), (0, 24)): "2:00 p.m. to 8:59 p.m.", ((0, 24), (19, 14), (14, 19), (0, 24)): "2:00 p.m. to 6:59 p.m."}
    window = variants[tuple(tuple(h) for h in rules)]
    start, end = [r.hours for r in it.gt.periods][2]  # type: ignore[union-attr]
    assert it.pages == [f"On-peak hours are {window} weekdays, June through September.\nSummer peak: {start}:00 to {end}:00"]
    assert g.value_time(TOU, ["Peak hours are posted at the office."], "Lt").reason == "time_not_printed"
    # every shifted hour already printed elsewhere: no distinctive new time, both boundaries and directions counted
    crowded = [TOU_PAGES[0] + "\nOffice: 1:00 p.m., 3:00 p.m., 7:00 p.m. and 9:00 p.m."]
    it = g.value_time(TOU, crowded, "Lt")
    assert (it.reason, it.detail["candidate_reasons"]) == ("new_time_already_present", {"new_time_already_present": 4})
    assert g.value_time(energy(0.1), TOU_PAGES, "Lt").reason == "no_tou_boundary"


def test_clock_forms_are_rewritten_in_their_own_style():
    assert [g.rewrite_time(t, h) for t, h in (("4:00 p.m", 17), ("11 AM", 12), ("15:59", 17), ("9:00", 10), ("0700", 8),
                                               ("7:59 p.m", 21), ("noon", 13))] == [
        "5:00 p.m", "12 PM", "16:59", "10:00", "0800", "8:59 p.m", None]


# --- format ops -------------------------------------------------------------------------------------------------------

def test_op1_reprints_an_energy_price_in_the_other_denomination_at_every_occurrence():
    it = g.format_cents_dollars(energy(0.0912), ["Energy Charge $0.0912 per kWh\nWinter: $ 0.0912/kWh"], "L")
    assert (it.status, it.pages, it.gt) == ("ok", ["Energy Charge 9.12¢ per kWh\nWinter: 9.12¢/kWh"], energy(0.0912))
    assert all(it.checks.values()) and set(it.checks) == {"old_absent", "new_present", "value_preserved", "v2_same_as_original"}
    it = g.format_cents_dollars(energy(0.2431), ["On-Peak 24.31¢ per kWh; off 24.31 cents per kWh"], "L")
    assert it.pages == ["On-Peak $0.2431 per kWh; off $0.2431 per kWh"] and it.detail["direction"] == "cents_to_dollars"
    for other in ("see 0.0912 in Table 2", "also 0.0912 per kWh", "also $0.0912 each"):  # no unit, no "$", no kWh
        skip = g.format_cents_dollars(energy(0.0912), [f"Energy Charge $0.0912 per kWh; {other}"], "L")
        assert (skip.status, skip.reason) == ("skipped", "occurrence_not_recognized"), other


def test_op2_reprints_per_day_and_per_month_with_enough_decimals():
    it = g.format_per_day_month(fixed(0.40, "$/day"), ["Basic Charge $0.40 per day"], "L")
    assert (it.status, it.pages) == ("ok", ["Basic Charge $12.1667 per month"])  # the spec's own example
    it = g.format_per_day_month(fixed(12.0), ["Customer Charge $12.00/month"], "L")
    assert it.pages == ["Customer Charge $0.3945/day"]  # 0.3945 x 365/12 = 11.9993 -> 12.00 at the printed cents
    assert all(it.checks.values()) and it.checks["v2_same_as_original"]
    assert g.format_per_day_month(fixed(10.5, "$/year"), ["$10.50 per year"], "L").reason == "unit_not_day_or_month"
    assert g.format_per_day_month(fixed(12.5), ["Customer Charge $12.50 per bill"], "L").reason == "occurrence_not_recognized"


def test_op3_splits_a_charge_line_into_two_parts_with_the_neutral_label_template():
    it = g.format_split(fixed(10.5), ["Schedule R\nCustomer Charge: $10.50 per month\nEnd"], "L")
    assert it.status == "ok" and all(it.checks.values())
    m = re.fullmatch(r"Schedule R\nCustomer Charge \(part 1 of 2\): \$(\d+\.\d\d) per month\n"
                     r"Customer Charge \(part 2 of 2\): \$(\d+\.\d\d) per month\nEnd", it.pages[0])  # type: ignore[index]
    assert m and Decimal(m[1]) + Decimal(m[2]) == Decimal("10.50") and Decimal(m[1]) > 0 and Decimal(m[2]) > 0
    assert g.PART_TEMPLATE == "{label} (part {k} of 2)"
    for label in ("Customer Charge", "Energy", ""):
        for k in (1, 2):
            assert not g.RIDER_RE.search(g.PART_TEMPLATE.format(label=label, k=k))
    assert g.format_split(fixed(10.5), ["Fuel Adjustment Charge: $10.50 per month"], "L").reason == "label_matches_rider_lexicon"
    assert g.format_split(fixed(10.5), ["Customer Charge: $10.50 per month (Rate 7)"], "L").reason == "line_has_other_numbers"
    assert g.format_split(fixed(10.5), ["$10.50 per month"], "L").reason == "no_label"


def test_the_rider_lexicon_is_the_pinned_prompts_exclusion_list():
    prompt = (paths.ROOT / "prereg" / "m3-ir-prompt.md").read_text()
    line = next(x for x in prompt.splitlines() if x.startswith("- Base charges only"))
    assert "rider, adjustment, fuel, purchased power, supply, surcharge, tax or fee" in line
    assert g.RIDER_LEXICON == ("rider", "adjustment", "fuel", "purchased power", "supply", "surcharge", "tax", "fee")
    assert [bool(g.RIDER_RE.search(x)) for x in ("Fuel Charge", "Taxes", "Purchased Power", "Feeder line", "Basic")] == [
        True, True, True, False, False]


def test_op3_validator_catches_parts_that_do_not_sum_and_a_template_that_adds_a_rider_word():
    pages = ["Customer Charge: $10.50 per month"]
    occ = g.occurrences_of(pages, Decimal("10.5"))[0]
    for lines, failed in ((["Customer Charge (part 1 of 2): $5.00 per month", "Customer Charge (part 2 of 2): $5.00 per month"],
                           "parts_sum"),
                          (["Customer Charge (part 1 of 2) rider: $5.25 per month", "Customer Charge (part 2 of 2): $5.25 per month"],
                           "template_neutral")):
        out = ["\n".join(lines)]
        checks = g.validate_split(out, [(occ, 0, len(pages[0]), lines, Decimal("10.50"))], "fixed", Decimal("10.5"),
                                  "$/month", pages)
        assert not checks[failed], failed


def test_op4_splits_the_number_across_a_line_break_that_v2_does_not_read():
    pages = ["Energy Charge $0.0912 per kWh"]
    assert g.v2_code("energy_price", Decimal("0.0912"), "$/kWh", 0, pages, "identity", pages) == "ok"  # before: read
    it = g.format_held_out(energy(0.0912), pages, "L")
    assert (it.status, it.pages, it.detail["subform"]) == ("ok", ["Energy Charge $0.09\n12 per kWh"], "line_break")
    assert it.checks == {"value_preserved": True, "old_absent": True, "new_present": True, "v2_does_not_recognize": True}
    # a "split" that leaves the number whole is caught: the old value is still read, and V2 still reads it
    bad = g.validate_held_out(pages, ["Energy Charge \n$0.0912 per kWh"], [(0, 14)], "energy_price", Decimal("0.0912"),
                              "$/kWh", g.occurrences_of(pages, Decimal("0.0912")))
    assert (bad["value_preserved"], bad["old_absent"], bad["v2_does_not_recognize"]) == (True, False, False)
    # a split that changed a digit does not restore the original text
    changed = g.validate_held_out(pages, ["Energy Charge $0.09\n13 per kWh"], [(0, 19)], "energy_price", Decimal("0.0912"),
                                  "$/kWh", g.occurrences_of(pages, Decimal("0.0912")))
    assert changed["value_preserved"] is False


# --- the E5 set ---------------------------------------------------------------------------------------------------

SPLIT = {"sha256": "S" * 64, "utilities": {"1": "dev", "7": "dev", "3": "test"},
         "instances": {"A": "dev", "B": "dev", "C": "dev", "D": "test"}}
ROWS = [{"label": "A", "eiaid": 1, "doc_sha256": "d1"}, {"label": "B", "eiaid": 1, "doc_sha256": "d1"},
        {"label": "C", "eiaid": 7, "doc_sha256": "d7"}, {"label": "D", "eiaid": 3, "doc_sha256": "d3"}]
DOCS = {"d1": ["Customer Charge: $10.50 per month\nEnergy Charge $0.0912 per kWh"],
        "d7": ["Basic Charge $0.40 per day\nEnergy 9.12¢ per kWh"]}
GTS = {"A": fixed(10.5, energy=[PeriodTiers(period="p", tiers=[Tier(prices=[Constant(value=0.0912, unit="$/kWh")])])]),
       "B": None, "C": fixed(0.40, "$/day", energy=[PeriodTiers(period="p", tiers=[Tier(prices=[Constant(value=0.0912, unit="$/kWh")])])])}
LOCK = holdout.Lock(frozenset({"7"}), True)


def _plan(labels):
    return {"instances": [r for r in ROWS if r["label"] in labels]}


def test_e5_set_refuses_non_dev_before_loading_and_rotates_format_ops_in_sha256_label_order(tmp_path, monkeypatch):
    index = viewer.Index.build(SPLIT, ROWS)
    loaded: list[str] = []

    def pages_for(sha):
        loaded.append(sha)
        return DOCS[sha]
    with pytest.raises(e5.GTPRefused) as e:
        e5.build_set(_plan("ABCD"), SPLIT, index, GTS.get, pages_for, LOCK, tmp_path)
    assert e.value.reason == "non_dev_instance" and loaded == []
    rows, summary = e5.build_set(_plan("ABC"), SPLIT, index, GTS.get, pages_for, LOCK, tmp_path)
    order = sorted("ABC", key=lambda x: hashlib.sha256(x.encode()).hexdigest())
    want = [(lab, op) for i, lab in enumerate(order) for op in ("value_price", g.FORMAT_OPS[i % 4])]
    assert [(r["label"], r["op"]) for r in rows] == want
    assert {r["label"]: r["side"] for r in rows} == {"A": "tune", "B": "tune", "C": "holdout"}
    assert [r["reason"] for r in rows if r["label"] == "B"] == ["gt_unavailable", "gt_unavailable"]
    for r in rows:  # ok items: perturbed text and GT stored as content-addressed blobs
        if r["status"] == "ok":
            for key in ("doc_blob", "gt_blob"):
                data = (tmp_path / r[key][:2] / r[key]).read_bytes()
                assert hashlib.sha256(data).hexdigest() == r[key]
    again, _ = e5.build_set(_plan("ABC"), SPLIT, index, GTS.get, pages_for, LOCK, tmp_path)
    assert again == rows  # deterministic: same seeds, same blobs
    assert (summary["items"], summary["ok"] + summary["skipped"], summary["over_cap"]) == (6, 6, 0)
    assert summary["by_side"]["holdout"]["items"] == 2 and summary["by_side"]["tune"]["items"] == 4
    assert all(lab not in json.dumps(summary) for lab in ('"A"', '"B"', '"C"', "d1", "d7"))  # totals only
    monkeypatch.setattr(e5, "MAX_ITEMS", 3)
    rows, summary = e5.build_set(_plan("ABC"), SPLIT, index, GTS.get, pages_for, LOCK, tmp_path)
    assert (len(rows), summary["over_cap"]) == (3, 3)
