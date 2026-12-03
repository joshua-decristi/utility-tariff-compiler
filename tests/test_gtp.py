"""GT-P: value ops, format ops 1-4 and their validators, on invented documents; the GT-P set builder.

Every page text here is invented. Expected outputs are written from the ops' rules by hand (e.g. $0.40/day ->
$12.1667/month, the design's own worked example), never read back from the ops.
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


def _spans(out: str, *needles: str) -> list[tuple[int, int, int]]:
    """(page 0, start, end) of each needle in ``out``, searched left to right: the re-printed spans of a hand-made
    output."""
    spans, pos = [], 0
    for n in needles:
        i = out.index(n, pos)
        spans.append((0, i, i + len(n)))
        pos = i + len(n)
    return spans


def test_op1_validator_fails_each_check_on_a_hand_made_bad_output():
    pages = ["Energy Charge $0.0912 per kWh\nWinter: $ 0.0912/kWh"]
    v = Decimal("0.0912")
    occs = g.occurrences_of(pages, v)
    good = "Energy Charge 9.12¢ per kWh\nWinter: 9.12¢/kWh"
    assert all(g.validate_cents_dollars(pages, [good], occs, _spans(good, "9.12¢", "9.12¢"), "energy_price", v, "$/kWh",
                                        True).values())
    rows = (  # (new page, re-printed spans, the checks that fail)
        (good + "\nNote: $0.0912 per kWh", ("9.12¢", "9.12¢"), ["old_absent"]),  # the old form left once
        ("Energy Charge 9.12¢ per kWh\nWinter: /kWh", ("9.12¢",),  # one re-print short (V2 has no second one to read)
         ["new_present", "v2_same_as_original"]),
        ("Energy Charge 9.13¢ per kWh\nWinter: 9.12¢/kWh", ("9.13¢", "9.12¢"),  # a cent off: V2 does not read 9.12 there
         ["value_preserved", "v2_same_as_original"]),
        ("Energy Charge $9.12 per kWh\nWinter: 9.12¢/kWh", ("9.12", "9.12¢"),  # no cents mark: $9.12, not 9.12¢
         ["new_present", "value_preserved", "v2_same_as_original"]),
        ("Energy Charge 9.12¢ per kW\nWinter: 9.12¢/kWh", ("9.12¢", "9.12¢"), ["v2_same_as_original"]))  # V2: kW is demand
    for out, needles, failed in rows:
        checks = g.validate_cents_dollars(pages, [out], occs, _spans(out, *needles), "energy_price", v, "$/kWh", True)
        assert [k for k, ok in checks.items() if not ok] == failed, (out, checks)


def test_op2_validator_fails_each_check_on_a_hand_made_bad_output():
    pages = ["Customer Charge $12.00/month\nAlso $12.00 per month"]
    v = Decimal("12")
    occs = g.occurrences_of(pages, v)
    good = "Customer Charge $0.3945/day\nAlso $0.3945 per day"  # 0.3945 x 365/12 = 11.9993 -> 12.00
    assert all(g.validate_per_day_month(pages, [good], occs, _spans(good, "0.3945", "0.3945"), "fixed", v, "$/month",
                                        True).values())
    rows = (
        (good + "\nTotal $12.00 per month", ("0.3945", "0.3945"), ["old_absent"]),  # the old form left once
        ("Customer Charge $0.3945/day\nAlso per day", ("0.3945",), ["new_present", "v2_same_as_original"]),  # one short
        ("Customer Charge $0.3945/day\nAlso $0.3945 per month", ("0.3945", "0.3945"),  # the period word not changed
         ["new_present", "v2_same_as_original"]),
        ("Customer Charge $0.4045/day\nAlso $0.3945 per day", ("0.4045", "0.3945"),  # a cent off: 12.30 back
         ["value_preserved", "v2_same_as_original"]),
        # 0.39452 x 365/12 = 12.0000 -> 12.00 converts back, but is not the re-print a transcription reads as 0.3945
        ("Customer Charge $0.39452/day\nAlso $0.3945 per day", ("0.39452", "0.3945"), ["v2_same_as_original"]))
    for out, needles, failed in rows:
        checks = g.validate_per_day_month(pages, [out], occs, _spans(out, *needles), "fixed", v, "$/month", True)
        assert [k for k, ok in checks.items() if not ok] == failed, (out, checks)


def test_op2_reprints_per_day_and_per_month_with_enough_decimals():
    it = g.format_per_day_month(fixed(0.40, "$/day"), ["Basic Charge $0.40 per day"], "L")
    assert (it.status, it.pages) == ("ok", ["Basic Charge $12.1667 per month"])  # the design's own worked example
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
    good = ["Customer Charge (part 1 of 2): $5.25 per month", "Customer Charge (part 2 of 2): $5.25 per month"]
    for lines, out, failed in (
            (["Customer Charge (part 1 of 2): $5.00 per month", "Customer Charge (part 2 of 2): $5.00 per month"], None,
             ["parts_sum", "v2_same_as_original"]),
            (["Customer Charge (part 1 of 2) rider: $5.25 per month", "Customer Charge (part 2 of 2): $5.25 per month"], None,
             ["template_neutral"]),
            (good, None, []),
            (good, "\n".join(good) + "\nCustomer Charge: $10.50 per month", ["old_absent"]),  # the original line left
            (good, good[0], ["new_present"])):  # the part-2 line missing
        out = out or "\n".join(lines)
        checks = g.validate_split([out], [(occ, 0, len(pages[0]), lines, Decimal("10.50"))], "fixed", Decimal("10.5"),
                                  "$/month", pages)
        assert [k for k, ok in checks.items() if not ok] == failed, (lines, out, checks)
    # parts V2 cannot read by ``sum``: with seven numbers in the label each part line holds ten numbers, more than a
    # summand span may hold (V2's MAX_SUM_SPAN_NUMBERS = 8); the original line is still read by identity
    pages = ["Customer Charge 1 2 3 4 5 6 7: $10.50 per month"]
    occ = g.occurrences_of(pages, Decimal("10.5"))[0]
    lines = [f"Customer Charge 1 2 3 4 5 6 7 (part {k} of 2): $5.25 per month" for k in (1, 2)]
    checks = g.validate_split(["\n".join(lines)], [(occ, 0, len(pages[0]), lines, Decimal("10.50"))], "fixed",
                              Decimal("10.5"), "$/month", pages)
    assert [k for k, ok in checks.items() if not ok] == ["v2_same_as_original"], checks


def test_op4_splits_the_number_across_a_line_break_that_v2_does_not_read():
    pages = ["Energy Charge $0.0912 per kWh"]
    assert g.v2_code("energy_price", Decimal("0.0912"), "$/kWh", 0, pages, "identity", pages) == "ok"  # before: read
    it = g.format_held_out(energy(0.0912), pages, "L")
    assert (it.status, it.pages, it.detail["subform"]) == ("ok", ["Energy Charge $0.09\n12 per kWh"], "line_break")
    assert it.checks == {"value_preserved": True, "old_absent": True, "new_present": True, "v2_does_not_recognize": True}
    # a "split" that leaves the number whole is caught: the old value is still read, and V2 still reads it
    bad = g.validate_held_out(pages, ["Energy Charge \n$0.0912 per kWh"], [(0, 14)], "energy_price", Decimal("0.0912"),
                              "$/kWh", g.occurrences_of(pages, Decimal("0.0912")))
    assert (bad["value_preserved"], bad["old_absent"], bad["new_present"], bad["v2_does_not_recognize"]) == (
        True, False, False, False)  # the break lands before the "$", outside the number
    for at, out in ((15, "Energy Charge $\n0.0912 per kWh"), (21, "Energy Charge $0.0912\n per kWh")):  # at its edges
        edge = g.validate_held_out(pages, [out], [(0, at)], "energy_price", Decimal("0.0912"), "$/kWh",
                                   g.occurrences_of(pages, Decimal("0.0912")))
        assert (edge["value_preserved"], edge["new_present"]) == (True, False), at
    # a split that changed a digit does not restore the original text
    changed = g.validate_held_out(pages, ["Energy Charge $0.09\n13 per kWh"], [(0, 19)], "energy_price", Decimal("0.0912"),
                                  "$/kWh", g.occurrences_of(pages, Decimal("0.0912")))
    assert changed["value_preserved"] is False
    # two occurrences: the first split right, the second break after the ";" (outside the second number, left whole)
    pages2 = ["Energy Charge $0.0912 per kWh; again $0.0912 per kWh"]
    occs2 = g.occurrences_of(pages2, Decimal("0.0912"))
    both = g.validate_held_out(pages2, ["Energy Charge $0.09\n12 per kWh;\n again $0.0912 per kWh"], [(0, 19), (0, 30)],
                               "energy_price", Decimal("0.0912"), "$/kWh", occs2)
    assert (both["value_preserved"], both["new_present"], both["old_absent"]) == (True, False, False)
    ok2 = g.validate_held_out(pages2, ["Energy Charge $0.09\n12 per kWh; again $0.09\n12 per kWh"], [(0, 19), (0, 42)],
                              "energy_price", Decimal("0.0912"), "$/kWh", occs2)
    assert all(ok2.values()), ok2


def test_op4_applies_only_where_every_occurrence_is_a_recognized_adjacent_pattern():
    """Format ops apply only to recognized adjacent patterns, skipped cases counted. Op 4's pattern is a
    currency mark before the number or a unit after it ("per month", "/kWh", "¢ per kWh"); a value also printed as a
    zone or section number, or as a block size ("first 100 kWh"), is skipped whole (every occurrence must change)."""
    zone = ["Customer Charge $1.25 per month\nService Area: Zone 1.25 of the district map, Section 1.25(b)."]
    it = g.format_held_out(fixed(1.25), zone, "L")
    assert (it.status, it.reason, it.pages) == ("skipped", "occurrence_not_recognized", None)
    block = ["Customer Charge $100.00 per month\nBlock 1: first 100 kWh"]
    it = g.format_held_out(fixed(100.0), block, "L")
    assert (it.status, it.reason, it.pages) == ("skipped", "occurrence_not_recognized", None)
    # the same values where every printing is a charge: a unit after (no "$"), or a "$" before, or a cents mark + unit
    it = g.format_held_out(fixed(1.25), ["Customer Charge 1.25 per month"], "L")
    assert (it.status, it.pages) == ("ok", ["Customer Charge 1.\n25 per month"])
    it = g.format_held_out(fixed(1.25), ["Customer Charge: $1.25"], "L")
    assert (it.status, it.pages) == ("ok", ["Customer Charge: $1.\n25"])
    it = g.format_held_out(energy(0.0912), ["Energy 9.12¢ per kWh"], "L")
    assert (it.status, it.pages) == ("ok", ["Energy 9.\n12¢ per kWh"])


# --- pinned seed (characterization) ---------------------------------------------------------------------------------

def test_characterization_the_pinned_seed_and_its_draws_on_one_invented_document():
    """CHARACTERIZATION (not a rule-derived expectation): these literals were recorded from the seeded ops once, under
    seed "gtp-v1" (pinned by prereg/AMENDMENTS.md amendment 9 before any paid call on the set). They fail if the seed,
    the seeding of ``rng_for`` (e.g. a per-process ``hash()``), or the order of draws changes, which would silently
    change the pinned GT-P set between the dry run and the paid run. Each literal still satisfies the op rule it comes
    from
    (checked alongside)."""
    assert g.SEED == "gtp-v1" and g.GTP_VERSION == "gtp-v1"
    assert g.rng_for("La", "value_price").random() == 0.8014581516831878
    it = g.value_price(fixed(10.5), ["Customer Charge: $10.50 per month"], "La")
    assert (it.pages, it.gt.fixed_charges[0].value) == (["Customer Charge: $8.61 per month"], 8.61)  # type: ignore[union-attr]
    assert Decimal("7.875") <= Decimal("8.61") <= Decimal("9.45")  # x[0.75, 0.90] of 10.50
    it = g.format_split(fixed(10.5), ["Schedule R\nCustomer Charge: $10.50 per month\nEnd"], "La")
    assert it.pages == [("Schedule R\nCustomer Charge (part 1 of 2): $3.65 per month\n"
                         "Customer Charge (part 2 of 2): $6.85 per month\nEnd")]
    assert Decimal("3.65") + Decimal("6.85") == Decimal("10.50")


# --- the GT-P set -------------------------------------------------------------------------------------------------

SPLIT = {"sha256": "S" * 64, "utilities": {"1": "dev", "7": "dev", "3": "test"},
         "instances": {"A": "dev", "B": "dev", "C": "dev", "D": "test", "E": "dev", "F": "dev"}}
ROWS = [{"label": "A", "eiaid": 1, "doc_sha256": "d1"}, {"label": "B", "eiaid": 1, "doc_sha256": "d1"},
        {"label": "C", "eiaid": 7, "doc_sha256": "d7"}, {"label": "D", "eiaid": 3, "doc_sha256": "d3"},
        {"label": "E", "eiaid": 1, "doc_sha256": "d1"}, {"label": "F", "eiaid": 7, "doc_sha256": "d7"}]
DOCS = {"d1": ["Customer Charge: $10.50 per month\nEnergy Charge $0.0912 per kWh"],
        "d7": ["Basic Charge $0.40 per day\nEnergy 9.12¢ per kWh"]}
GTS = {"A": fixed(10.5, energy=[PeriodTiers(period="p", tiers=[Tier(prices=[Constant(value=0.0912, unit="$/kWh")])])]),
       "B": None, "E": fixed(10.5), "F": fixed(0.40, "$/day"), "C": fixed(0.40, "$/day", energy=[PeriodTiers(period="p", tiers=[Tier(prices=[Constant(value=0.0912, unit="$/kWh")])])])}
LOCK = holdout.Lock(frozenset({"7"}), True)


def _plan(labels):
    return {"instances": [r for r in ROWS if r["label"] in labels]}


def test_perturbed_set_refuses_non_dev_before_loading_and_rotates_format_ops_in_sha256_label_order(tmp_path, monkeypatch):
    index = viewer.Index.build(SPLIT, ROWS)
    loaded: list[str] = []

    def pages_for(sha):
        loaded.append(sha)
        return DOCS[sha]
    with pytest.raises(e5.GTPRefused) as e:
        e5.build_set(_plan("ABCD"), SPLIT, index, GTS.get, pages_for, LOCK, tmp_path)
    assert e.value.reason == "non_dev_instance" and loaded == []
    rows, summary = e5.build_set(_plan("ABCEF"), SPLIT, index, GTS.get, pages_for, LOCK, tmp_path)
    order = sorted("ABCEF", key=lambda x: hashlib.sha256(x.encode()).hexdigest())
    want = [(lab, op) for i, lab in enumerate(order) for op in ("value_price", g.FORMAT_OPS[i % 4])]
    assert [(r["label"], r["op"]) for r in rows] == want
    # five instances: ops 1-4 each once, then the rotation wraps back to op 1 (op 4 is V2's false-reject stress row)
    assert [op for _, op in want[1::2]] == ["format_cents_dollars", "format_per_day_month", "format_split",
                                           "format_held_out", "format_cents_dollars"]
    assert {r["label"]: r["side"] for r in rows} == {"A": "tune", "B": "tune", "C": "holdout", "E": "tune", "F": "holdout"}
    assert [r["reason"] for r in rows if r["label"] == "B"] == ["gt_unavailable", "gt_unavailable"]
    for r in rows:  # ok items: perturbed text and GT stored as content-addressed blobs
        if r["status"] == "ok":
            for key in ("doc_blob", "gt_blob"):
                data = (tmp_path / r[key][:2] / r[key]).read_bytes()
                assert hashlib.sha256(data).hexdigest() == r[key]
    again, _ = e5.build_set(_plan("ABCEF"), SPLIT, index, GTS.get, pages_for, LOCK, tmp_path)
    assert again == rows  # deterministic: same seeds, same blobs
    assert (summary["items"], summary["ok"] + summary["skipped"], summary["over_cap"]) == (10, 10, 0)
    assert summary["by_side"]["holdout"]["items"] == 4 and summary["by_side"]["tune"]["items"] == 6
    assert all(lab not in json.dumps(summary) for lab in ('"A"', '"B"', '"C"', '"E"', '"F"', "d1", "d7"))  # totals only
    monkeypatch.setattr(e5, "MAX_ITEMS", 3)
    rows, summary = e5.build_set(_plan("ABCEF"), SPLIT, index, GTS.get, pages_for, LOCK, tmp_path)
    assert (len(rows), summary["over_cap"]) == (3, 7)
