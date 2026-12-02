"""Spike scoring on synthetic replies (real PySAM, offline), the statistics toolkit and the go/no-go generator.

Two synthetic dev instances: L1 flat ($10/month + 10.0¢/kWh, a 0.512¢ fuel rider printed beside it) and L2 TOU
($12/month, 20.0¢ weekdays 4-9 p.m., else 8.0¢). Every expected value below is derived by hand from those numbers
and the scoring rules (base convention, V4 units, recall, the scoring contract); none is read back from the code.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from tariff_compiler import paths
from tariff_compiler.bench import plan as plan_mod
from tariff_compiler.engine.contract import Profile
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.spike import gonogo
from tariff_compiler.runs import stats
from tariff_compiler.spike import score as sc
from tariff_compiler.spike.wiring import load_call_records
import tariff_compiler.runs.preflight as _rn_0
import tariff_compiler.runs.lifecycle as _rn_1

GLM, DS = "z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash"
FLAT = [[0] * 24 for _ in range(12)]
TOU = [[1 if 16 <= h < 21 else 0 for h in range(24)] for _ in range(12)]
TOU_LATE = [[1 if 17 <= h < 22 else 0 for h in range(24)] for _ in range(12)]

GT = {
    "L1": {"label": "L1", "sector": "Residential", "fixedchargefirstmeter": 10.0, "fixedchargeunits": "$/month",
           "energyratestructure": [[{"rate": 0.1}]], "energyweekdayschedule": FLAT, "energyweekendschedule": FLAT},
    "L2": {"label": "L2", "sector": "Residential", "fixedchargefirstmeter": 12.0, "fixedchargeunits": "$/month",
           "energyratestructure": [[{"rate": 0.08}], [{"rate": 0.2}]], "energyweekdayschedule": TOU,
           "energyweekendschedule": FLAT},
}
PAGES = {
    "d1": ["Schedule R\nCustomer Charge: $10.00 per month",
           "Energy Charge: 10.0¢ per kWh\nFuel Adjustment Rider: 0.512¢ per kWh"],
    "d2": ["Schedule TOU\nCustomer Charge $12.00 per month\nOn-peak energy 4 p.m. to 9 p.m. weekdays: 20.0¢ per kWh\n"
           "Off-peak energy: 8.0¢ per kWh"],
}
C_FIX1 = {"path": "/fixedchargefirstmeter", "page": 1, "quote": "Customer Charge: $10.00 per month"}
C_E1 = {"path": "/energyratestructure/0/0/rate", "page": 2, "quote": "Energy Charge: 10.0¢ per kWh"}
CITATIONS = [{"path": "/fixedchargefirstmeter", "page": 1, "quote": "Customer Charge $12.00 per month"},
      {"path": "/energyratestructure/0/0/rate", "page": 1, "quote": "Off-peak energy: 8.0¢ per kWh"},
      {"path": "/energyratestructure/1/0/rate", "page": 1, "quote": "4 p.m. to 9 p.m. weekdays: 20.0¢ per kWh"}]


def flat(rate: float, citations: list[dict]) -> str:
    return json.dumps({"fixedchargefirstmeter": 10.0, "fixedchargeunits": "$/month", "energyratestructure": [[{"rate": rate}]],
                       "energyweekdayschedule": FLAT, "energyweekendschedule": FLAT, "citations": citations})


def tou(weekday: list[list[int]]) -> str:
    return json.dumps({"fixedchargefirstmeter": 12.0, "fixedchargeunits": "$/month",
                       "energyratestructure": [[{"rate": 0.08}], [{"rate": 0.2}]], "energyweekdayschedule": weekday,
                       "energyweekendschedule": FLAT, "citations": CITATIONS})


REPLIES = {  # (label, model, arm, sample) -> reply text
    ("L1", GLM, "open_book", 0): flat(0.1, [C_FIX1, C_E1]),  # correct, cited
    ("L1", GLM, "open_book", 1): flat(0.10512, [C_FIX1, C_E1 | {}]),  # rider added: 10.0 + 0.512 cents; cite lacks it
    ("L1", GLM, "open_book", 2): flat(0.1, [C_FIX1, C_E1]).replace('"energyweekendschedule"', '"energyweekdayschedule": [], "x"'),
    ("L1", DS, "open_book", 0): flat(0.13, [C_FIX1]),  # wrong value, no on-page explanation; rate uncited
    ("L1", GLM, "closed_book", 0): flat(0.11, []),  # recalls the $10 fixed charge, not the 10.0¢ rate
    ("L2", GLM, "open_book", 0): tou(TOU),
    ("L2", GLM, "open_book", 1): tou(TOU),
    ("L2", GLM, "open_book", 2): tou(TOU_LATE),  # peak window shifted by one hour
    ("L2", DS, "open_book", 0): tou(TOU),
    ("L2", GLM, "closed_book", 0): '{"name": "TOU"}',  # no components
}
PLAN = {"instances": [{"label": "L1", "eiaid": 1, "doc_sha256": "d1", "complexity": "flat"},
                      {"label": "L2", "eiaid": 2, "doc_sha256": "d2", "complexity": "TOU"}],
        "calls_per_instance": list(plan_mod.CALLS)}


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    d = tmp_path_factory.mktemp("panel")
    hours = np.arange(8760)
    shapes = {"const1kw": np.full(8760, 1.0), "evening": 0.6 + 0.8 * ((hours % 24) >= 17) * ((hours % 24) < 22)}
    panel = []
    for name, arr in shapes.items():
        np.save(d / f"{name}.npy", arr)
        panel.append(Profile(name, str(d / f"{name}.npy"), arr))
    records = [{"label": k[0], "model": k[1], "arm": k[2], "sample_index": k[3], "status": "ok", "content": v,
                "finish_reason": "stop"} for k, v in REPLIES.items()]
    engine = BillEngine(cache_path=d / "bills.sqlite", workers=2)
    try:
        rows = sc.score_outputs(PLAN, records, gt_for=GT.__getitem__, pages_for=PAGES.__getitem__,
                                panel_for=lambda s: panel, engine=engine)
    finally:
        engine.close()
    return {(r["label"], r["model"], r["arm"], r["sample_index"]): r for r in rows}, rows


def test_each_reply_gets_a_contract_verdict_or_a_reason_code(scored):
    by, rows = scored
    assert len(rows) == 10
    status = {k: (r["status"], r["reason"]) for k, r in by.items()}
    assert status == {
        ("L1", GLM, "open_book", 0): ("correct", "ok"),
        ("L1", GLM, "open_book", 1): ("incorrect", "ok"),  # +5.1% price: material (>= 4%), $3.74 on 730 kWh > eps
        ("L1", GLM, "open_book", 2): ("compile_failed", "unscorable:malformed"),  # weekday schedule not 12 x 24
        ("L1", DS, "open_book", 0): ("incorrect", "ok"),
        ("L1", GLM, "closed_book", 0): ("incorrect", "ok"),
        ("L2", GLM, "open_book", 0): ("correct", "ok"),
        ("L2", GLM, "open_book", 1): ("correct", "ok"),
        ("L2", GLM, "open_book", 2): ("incorrect", "ok"),
        ("L2", DS, "open_book", 0): ("correct", "ok"),
        ("L2", GLM, "closed_book", 0): ("compile_failed", "parse:no_components"),
    }


def test_v2_citation_check_counts_numbers_without_a_verbatim_on_page_quote_holding_the_value(scored):
    by, _ = scored
    v2 = {k[0] + "/" + k[1][:2] + str(k[3]): r["v2"] for k, r in by.items() if "v2" in r}
    assert v2["L1/z-0"] == {"numbers": 2, "failures": 0, "codes": {"ok": 2}}  # 10.0¢ cited for 0.1 (cents form)
    assert v2["L1/z-1"] == {"numbers": 2, "failures": 1, "codes": {"ok": 1, "value_not_in_quote": 1}}
    assert v2["L1/de0"] == {"numbers": 2, "failures": 1, "codes": {"no_citation": 1, "ok": 1}}
    assert v2["L2/z-0"] == {"numbers": 3, "failures": 0, "codes": {"ok": 3}}
    assert "v2" not in by[("L1", GLM, "closed_book", 0)]  # no document, no V2
    assert by[("L1", GLM, "open_book", 2)]["v2"]["failures"] == 0  # checked, but not runnable: outside the V2 AUROC


@pytest.mark.parametrize(("value", "cit", "code"), [
    (0.10512, {"page": 2, "op": "sum", "quote": "Energy Charge: 10.0¢ per kWh Fuel Adjustment Rider: 0.512¢ per kWh"}, "ok"),
    (0.10512, {"page": 2, "quote": "Energy Charge: 10.0¢ per kWh Fuel Adjustment Rider: 0.512¢ per kWh"}, "value_not_in_quote"),
    (0.1, {"page": 1, "quote": "Energy Charge: 10.0¢ per kWh"}, "quote_not_on_page"),
    (0.1, {"page": 3, "quote": "Energy Charge: 10.0¢ per kWh"}, "bad_page"),
    (0.1, {"page": True, "quote": "Energy Charge: 10.0¢ per kWh"}, "bad_page"),
    (0.1, {"page": 2, "quote": "  "}, "no_quote"),
    (10.0, {"page": 1, "quote": "Customer   Charge:\n$10.00"}, "ok"),  # whitespace collapsed on both sides
    (10.5, {"page": 1, "quote": "Customer Charge: $10.00"}, "value_not_in_quote"),
])
def test_citation_check_cases(value, cit, code):
    assert sc.check_citation(value, cit, PAGES["d1"]) == code


def test_convention_mismatch_only_when_on_page_components_exactly_explain_the_delta(scored):
    by, _ = scored
    assert by[("L1", GLM, "open_book", 1)]["convention_mismatch"] is True  # 0.10512 - 0.1 = 0.512¢ printed (rider)
    assert by[("L1", DS, "open_book", 0)]["convention_mismatch"] is False  # 0.03 is no printed number or pair sum
    assert by[("L2", GLM, "open_book", 2)]["convention_mismatch"] is False  # hour shift: prices move both ways
    assert "convention_mismatch" not in by[("L1", GLM, "open_book", 0)]


def test_convention_mismatch_needs_gt_structure_and_accepts_a_sum_of_two_printed_components():
    from tariff_compiler.engine.canon import canonicalize

    def tiered(lo: float, hi: float, mx: float = 450) -> dict:
        return canonicalize({"energyratestructure": [[{"rate": lo, "max": mx}, {"rate": hi}]],
                             "energyweekdayschedule": FLAT, "energyweekendschedule": FLAT})

    pages = ["Block 1 (first 450 kWh): 8.0¢ per kWh; over 450 kWh: 11.0¢ per kWh",
             "Fuel rider 0.512¢ per kWh. Storm rider 0.2¢ per kWh"]
    gt = tiered(0.08, 0.11)
    assert sc.convention_mismatch(gt, tiered(0.08512, 0.11512), pages) is True  # + fuel rider on both blocks
    assert sc.convention_mismatch(gt, tiered(0.08712, 0.11712), pages) is True  # + fuel + storm (sum of two)
    assert sc.convention_mismatch(gt, tiered(0.08512, 0.11512, mx=500), pages) is False  # block size differs
    assert sc.convention_mismatch(gt, tiered(0.08512, 0.11), pages) is True  # only differing prices need explaining
    assert sc.convention_mismatch(gt, tiered(0.08812, 0.11), pages) is False  # 0.812¢: no one or two printed numbers


def test_v4_is_worst_without_a_runnable_comparator():
    assert sc.v4(None, None, {"fixed_monthly": 1.0}, None) == sc.v4(None, {"fixed_monthly": 1.0}, None, None) == float("inf")


def test_two_family_v4_and_the_same_model_proxy_are_kept_apart(scored):
    by, _ = scored
    l1g, l1d = by[("L1", GLM, "open_book", 0)], by[("L1", DS, "open_book", 0)]
    # Panel term dominates. Two-family: January, 1 kW constant, 744 kWh x (0.13 - 0.10) = $22.32 over
    # eps = 0.5% x (10 + 744 x 0.13) = $0.5336 -> 41.8 -> 41 units (probe term 80 kWh x 0.03 / 0.104 = 23.1 is lower).
    assert l1g["v4_two_family"] == l1d["v4_two_family"] == 41
    assert by[("L2", GLM, "open_book", 0)]["v4_two_family"] == by[("L2", DS, "open_book", 0)]["v4_two_family"] == 0
    # Proxy: 744 x 0.00512 = $3.809 over eps = max(0.5% x 88.21, $0.50) = $0.50 -> 7.6 -> 7 units
    assert l1g["v4_same_model_proxy"] == 7 and by[("L2", GLM, "open_book", 0)]["v4_same_model_proxy"] == 0
    assert "v4_two_family" not in by[("L1", GLM, "open_book", 1)] and "v4_same_model_proxy" not in l1d


def test_closed_book_recall_is_gt_constants_reproduced_in_the_same_field(scored):
    by, _ = scored
    l1, l2 = by[("L1", GLM, "closed_book", 0)], by[("L2", GLM, "closed_book", 0)]
    assert (l1["recall_hits"], l1["recall_total"]) == (1, 2)  # $10 fixed yes; 0.11 != 0.10
    assert (l2["recall_hits"], l2["recall_total"]) == (0, 3)  # no program: fixed 12, 0.08, 0.20 all missed


def test_recall_needs_the_right_field_not_just_the_value():
    gt = GT["L2"]
    from tariff_compiler.engine.canon import canonicalize

    swapped = copy.deepcopy(gt) | {"energyratestructure": [[{"rate": 0.2}], [{"rate": 0.08}]]}  # prices on the wrong hours
    assert sc.recall(gt, canonicalize(swapped)) == (1, 3)  # only the fixed charge is in its field
    as_fixed = copy.deepcopy(gt) | {"fixedchargefirstmeter": 0.08}
    assert sc.recall(gt, canonicalize(as_fixed)) == (2, 3)


class _EngineDown:
    """Every bill fails, as a PySAM error would: the reply canonicalizes but gets no verdict."""

    def bills(self, program, jobs):
        from tariff_compiler.engine.engine import EngineError

        raise EngineError("stub_failure")


def test_closed_book_recall_needs_no_bill_and_scores_the_charges_of_a_reply_that_does_not_canonicalize(tmp_path):
    """Owner-ratification M7: recall is a field-by-field match, so it is computed from the canonical reply
    whether or not PySAM runs, and from the fixed and minimum charges alone when the schedule is malformed."""
    arr = np.full(8760, 1.0)
    np.save(tmp_path / "c.npy", arr)
    panel = [Profile("const1kw", str(tmp_path / "c.npy"), arr)]
    # L1: $10/month written as 120/365 $/day (canonical 120/365 x 365/12 = 10), rate 0.1 right, 11-row weekend schedule
    l1 = json.loads(flat(0.1, [])) | {"fixedchargefirstmeter": 120 / 365, "fixedchargeunits": "$/day",
                                      "energyweekendschedule": FLAT[:11]}
    records = [{"label": "L1", "model": GLM, "arm": "closed_book", "sample_index": 0, "status": "ok",
                "content": json.dumps(l1), "finish_reason": "stop"},
               {"label": "L2", "model": GLM, "arm": "closed_book", "sample_index": 0, "status": "ok",
                "content": tou(TOU), "finish_reason": "stop"}]  # GT L2 exactly; the engine fails
    plan = {"instances": PLAN["instances"], "calls_per_instance": [c for c in plan_mod.CALLS if c["arm"] == "closed_book"]}
    rows = sc.score_outputs(plan, records, gt_for=GT.__getitem__, pages_for=PAGES.__getitem__,
                            panel_for=lambda s: panel, engine=_EngineDown())
    by = {r["label"]: r for r in rows}
    assert (by["L1"]["reason"], by["L2"]["reason"]) == ("unscorable:malformed", "engine_error:stub_failure")
    assert (by["L1"]["recall_hits"], by["L1"]["recall_total"]) == (1, 2)  # fixed $10 yes; the 0.1 rate is not scored
    assert (by["L2"]["recall_hits"], by["L2"]["recall_total"]) == (3, 3)  # fixed 12, 0.08 off-peak, 0.20 on-peak
    cb = sc.summarize(rows, test_instances=137, test_utilities=33)["closed_book_recall"]
    assert (cb["k"], cb["n"], cb["replies"], cb["parsed_not_canonicalizable"]) == (4, 5, 2, 1)


def test_summary_rates_signals_and_power_from_hand_counts(scored):
    _, rows = scored
    s = sc.summarize(rows, test_instances=137, test_utilities=33)
    cc = s["correct_at_full_coverage"]
    assert (cc[f"{GLM}|open_book|s0"]["k"], cc[f"{GLM}|open_book|s0"]["n"]) == (2, 2)
    assert (cc[f"{GLM}|open_book|s1"]["k"], cc[f"{GLM}|open_book|s2"]["k"], cc[f"{DS}|open_book|s0"]["k"]) == (1, 0, 1)
    assert (cc[f"{GLM}|open_book|all"]["k"], cc[f"{GLM}|open_book|all"]["n"]) == (3, 6)
    assert s["compile_failed"][f"{GLM}|open_book|s2"]["k"] == 1
    # V2 over 7 runnable open-book replies: errors have failures [1, 1, 0], correct ones [0, 0, 0, 0]
    # AUROC = (4 + 4 + 4 x 0.5) / 12 = 10/12
    assert s["v2"]["auroc"] == pytest.approx(10 / 12, abs=1e-4) and s["v2"]["items"] == 7
    assert (s["v2"]["error_rate_flagged"]["k"], s["v2"]["error_rate_flagged"]["n"]) == (2, 2)
    # two-family V4 over 4 replies: the error (L1 DeepSeek, d >= 1) vs correct d = [same d, 0, 0]: (0.5 + 1 + 1) / 3
    assert s["v4_two_family"]["auroc"] == pytest.approx(2.5 / 3, abs=1e-4)
    assert s["v4_same_model_proxy"]["auroc"] is None  # both GLM sample-0 replies are correct: no positives
    assert (s["closed_book_recall"]["k"], s["closed_book_recall"]["n"]) == (1, 5)
    conv = s["convention_mismatch"]["of_incorrect_runnable"]
    assert (conv["k"], conv["n"]) == (1, 3)
    h4 = s["power"]["h4_floor"]
    # GLM s0 errs on 0/2, DeepSeek on 1/2 (L1) -> any-error share 0.5 of instances and of utilities
    assert (h4["error_rate_glm_s0"], h4["error_rate_deepseek_s0"], h4["share_instances_any_error"]) == (0.0, 0.5, 0.5)
    assert h4["projected_distinct_errors"] == {"low": 68.5, "high": 68.5} and h4["projected_error_utilities"] == 16.5
    assert h4["feasible_on_gtr_a_alone"] is True
    assert s["power"]["h1_mde_mcnemar"]["measured_psi"]["psi"] == 0.5  # L1 GLM s0/s1 disagree, L2 agree


def _st(label: str, eiaid: int, model: str, s: int, status: str) -> dict:
    return {"label": label, "eiaid": eiaid, "model": model, "arm": "open_book", "sample_index": s, "status": status}


# Status-only rows (no PySAM). Utilities: L1, L2 -> 1; L3 -> 2; L4 -> 3.
# GLM s0 errs on L1 (1/4), DeepSeek s0 on L1 and L2 (2/4); GLM s1 errs on L3 only -> s0/s1 discordant on L1 and L3.
POWER_ROWS = [_st("L1", 1, GLM, 0, "incorrect"), _st("L2", 1, GLM, 0, "correct"), _st("L3", 2, GLM, 0, "correct"),
              _st("L4", 3, GLM, 0, "correct"), _st("L1", 1, DS, 0, "incorrect"), _st("L2", 1, DS, 0, "incorrect"),
              _st("L3", 2, DS, 0, "correct"), _st("L4", 3, DS, 0, "correct"), _st("L1", 1, GLM, 1, "correct"),
              _st("L2", 1, GLM, 1, "correct"), _st("L3", 2, GLM, 1, "incorrect"), _st("L4", 3, GLM, 1, "correct")]


@pytest.mark.parametrize(("test_utilities", "util_proj", "feasible"), [
    (33, 11.0, False),  # errors 68.5 >= 60 and instances 68.5 >= 30, but utilities 33 x 1/3 = 11 < 15
    (45, 15.0, True),   # 45 x 1/3 = 15: the utilities floor is met exactly
    (44, 14.7, False),
])
def test_h4_floor_needs_errors_instances_and_utilities(test_utilities, util_proj, feasible):
    p = sc.power(POWER_ROWS, test_instances=137, test_utilities=test_utilities)
    h4 = p["h4_floor"]
    assert (h4["error_rate_glm_s0"], h4["error_rate_deepseek_s0"]) == (0.25, 0.5)
    # any-error instances L1, L2 = 2/4; their utilities {1} = 1/3 of the 3 dev utilities
    assert (h4["share_instances_any_error"], h4["share_utilities_any_error"]) == (0.5, 0.3333)
    # low = 137 x 0.5 = 68.5; high = 137 x (2 x 0.25 + 0.5) = 137.0 (loop-GLM taken at B2-GLM's rate)
    assert h4["projected_distinct_errors"] == {"low": 68.5, "high": 137.0}
    assert (h4["projected_error_instances"], h4["projected_error_utilities"]) == (68.5, util_proj)
    assert h4["feasible_on_gtr_a_alone"] is feasible


def test_h4_floor_fails_below_60_errors_and_the_measured_psi_mde_round_trips_connor():
    assert sc.power(POWER_ROWS, test_instances=119, test_utilities=60)["h4_floor"]["feasible_on_gtr_a_alone"] is False  # low 59.5
    m = sc.power(POWER_ROWS, test_instances=137, test_utilities=45)["h1_mde_mcnemar"]["measured_psi"]
    assert m["psi"] == 0.5  # L1 and L3 discordant of 4 pairs
    d, za, zb = m["mde"], 1.959964, 0.841621
    # Connor (1987) at psi 0.5 and the rounded MDE gives back 137 pairs (rounding to 4 places moves n by < 0.1%)
    assert (za * 0.5 ** 0.5 + zb * (0.5 - d * d) ** 0.5) ** 2 / (d * d) == pytest.approx(137, rel=1e-3)
    assert 0.167 < d < 0.169  # by hand: n(0.168) = 136.7 and n(0.167) = 138.4, so d lies between


# --- statistics -----------------------------------------------------------------------------------------------

def test_wilson_interval_literals():
    lo, hi = stats.wilson(7, 33)
    # a worked example: 7/33 has a Wilson 95% CI of about 10–38%; by hand: centre 0.242138, half-width 0.135378
    assert (round(lo, 3), round(hi, 3)) == (0.107, 0.378)
    assert stats.wilson(0, 20) == (0.0, pytest.approx(3.8414588 / (20 + 3.8414588)))  # upper z^2/(n+z^2) = 0.1611
    lo, hi = stats.wilson(20, 20)
    assert (lo, hi) == (pytest.approx(20 / (20 + 3.8414588)), 1.0)
    lo, hi = stats.wilson(10, 20)
    assert (round(lo, 4), round(hi, 4)) == (0.2993, 0.7007)
    assert stats.wilson(0, 0) is None


def test_auroc_counts_ties_as_half():
    assert stats.auroc([0, 1, 2], [False, True, True]) == 1.0
    assert stats.auroc([1, 1], [True, False]) == 0.5
    assert stats.auroc([float("inf"), 3, 0], [True, False, False]) == 1.0
    assert stats.auroc([2, 0], [False, True]) == 0.0
    assert stats.auroc([1, 2], [True, True]) is None


def test_mde_inverts_connors_sample_size_formula():
    for n, psi in ((137, 0.2), (137, 0.3), (60, 0.5)):
        d = stats.mde_mcnemar(n, psi)
        za, zb = 1.959964, 0.841621
        assert (za * psi ** 0.5 + zb * (psi - d * d) ** 0.5) ** 2 / (d * d) == pytest.approx(n, rel=1e-4)
    assert stats.mde_mcnemar(137, 0.2) < stats.mde_mcnemar(60, 0.2)  # more pairs, smaller detectable difference
    # at delta = sqrt(psi) the formula gives n = z_a^2 = 3.84 pairs: 3 pairs cannot detect anything, 4 can
    assert stats.mde_mcnemar(3, 0.01) is None and stats.mde_mcnemar(4, 0.01) is not None


# --- go/no-go --------------------------------------------------------------------------------------------------

def _counts(docs: int, live: int, plus: int, present: int, absent: int, unknown: int = 0) -> dict:
    return {"gtr": {"docs": docs, "live": live, "wayback": docs - live},
            "gtr_with_plus": {"docs": plus, "live": plus, "wayback": 0},
            "presence": {"present": present, "absent": absent, "unknown": unknown}}


YIELD = {"gtr_role_based": {"instances": 250, "complexity": {"TOU": 102}}}
SENS = {"records": 66, "material_mutants": 232, "material_labeled_incorrect": 232, "identity_encodings": 223,
        "identity_correct_rate": 1.0, "passed": True,
        "compute_gate": {"projected_wall_hours": 0.02, "projected_cpu_hours": 0.2, "budget_hours": 8.0, "fits_one_night": True}}


def _col(table, start):
    (r,) = [r for r in table if r["signal"].startswith(start)]
    return r["column"], r["status"]


@pytest.mark.parametrize(("docs", "live", "plus", "all_col", "live_col"), [
    (120, 120, 120, "Go", "Go"), (123, 119, 150, "Go", "Pivot"), (59, 30, 60, "Pivot", "Pivot"), (59, 30, 59, "Stop", "Stop")])
def test_yield_rows_split_live_and_wayback_with_spec_thresholds(docs, live, plus, all_col, live_col):
    t = gonogo.rows(yield_json=YIELD, counts=_counts(docs, live, plus, 90, 10), sens_v0=SENS, sens_dev=None, score=None)
    assert _col(t, "GT-R yield, all") == (all_col, "measured")
    assert _col(t, "GT-R yield, live")[0] == live_col


@pytest.mark.parametrize(("present", "absent", "col"), [(85, 15, "Go"), (849, 151, "Pivot"), (70, 30, "Pivot"), (699, 301, "Stop")])
def test_presence_row_thresholds(present, absent, col):
    t = gonogo.rows(yield_json=YIELD, counts=_counts(123, 100, 130, present, absent), sens_v0=SENS, sens_dev=None, score=None)
    assert _col(t, "Presence")[0] == col


def _score(glm_k: int, ds_k: int, recall_k: int, v2_auc: float | None, v4_auc: float | None) -> dict:
    def sig(a):
        return {"auroc": a, "items": 40, "errors": 10, "above_chance": a is not None and a > 0.5,
                "error_rate_flagged": stats.rate(5, 10), "error_rate_not_flagged": stats.rate(5, 30)}
    return {"correct_at_full_coverage": {f"{GLM}|open_book|s0": stats.rate(glm_k, 20), f"{DS}|open_book|s0": stats.rate(ds_k, 20)},
            "v2": sig(v2_auc), "v4_two_family": sig(v4_auc), "v4_same_model_proxy": sig(0.9),
            "closed_book_recall": stats.rate(recall_k, 100)}


@pytest.mark.parametrize(("glm", "ds", "recall", "v2", "v4", "head", "verif", "cb"), [
    (17, 10, 19, 0.6, None, "Go", "Go", "Go"),  # 85% headroom is Go; recall 19% < 20%
    (18, 10, 20, 0.5, 0.5, "Pivot", "Pivot (Stop needs V5, not measured)", "Pivot"),  # 90%; AUROC 0.5 is not above chance
    (10, 20, 50, None, 0.7, "Pivot", "Go", "Pivot"),  # DeepSeek 100% sets the row; recall 50% is still Pivot
    (10, 10, 51, 0.4, 0.4, "Go", "Pivot (Stop needs V5, not measured)", "Stop"),
])
def test_spike_rows_columns_and_proxy_marking(glm, ds, recall, v2, v4, head, verif, cb):
    t = gonogo.rows(yield_json=YIELD, counts=_counts(123, 100, 130, 90, 10), sens_v0=SENS, sens_dev=None,
                    score=_score(glm, ds, recall, v2, v4))
    assert _col(t, "Headroom") == (head, "measured")
    assert _col(t, "Verifier signal") == (verif, "proxy")  # V4 across two families only
    assert _col(t, "Closed-book recall") == (cb, "measured")


def _row(table, start):
    (r,) = [r for r in table if r["signal"].startswith(start)]
    return r


def test_rows_carry_the_wilson_interval_of_their_rate_and_the_compute_gate_column():
    t = gonogo.rows(yield_json=YIELD, counts=_counts(123, 100, 130, 85, 15), sens_v0=SENS, sens_dev=None,
                    score=_score(10, 17, 19, 0.6, None))
    # Wilson 95% by hand: 85/100 -> centre 0.83705, half-width 0.06989 -> 0.76716, 0.90694
    assert _row(t, "Presence")["ci"] == "76.7–90.7%"
    # DeepSeek 17/20 is the higher rate: centre 0.79361, half-width 0.15403 -> 0.63958, 0.94763
    assert _row(t, "Headroom")["ci"] == "64.0–94.8%"
    assert _col(t, "Compute gate") == ("Go", "measured")
    partial = _score(10, 17, 19, 0.6, None)
    partial["closed_book_recall"] |= {"replies": 20, "parsed_not_canonicalizable": 3}
    t2 = gonogo.rows(yield_json=YIELD, counts=_counts(123, 100, 130, 85, 15), sens_v0=SENS, sens_dev=None, score=partial)
    assert "3 of 20 replies did not canonicalize" in _row(t2, "Closed-book recall")["value"]
    over = SENS | {"compute_gate": SENS["compute_gate"] | {"fits_one_night": False}}
    t = gonogo.rows(yield_json=YIELD, counts=_counts(123, 100, 130, 85, 15), sens_v0=over, sens_dev=None, score=None)
    assert _col(t, "Compute gate") == ("Pivot", "measured")
    t = gonogo.rows(yield_json=YIELD, counts=_counts(123, 100, 130, 85, 15), sens_v0=None, sens_dev=None, score=None)
    assert _col(t, "Compute gate") == ("—", "not measured")


def test_rows_before_the_spike_are_not_measured_and_a_failed_sensitivity_test_is_stop():
    failed = SENS | {"material_labeled_incorrect": 200, "passed": False}
    t = gonogo.rows(yield_json=YIELD, counts=_counts(123, 100, 130, 90, 10), sens_v0=SENS, sens_dev=failed, score=None)
    for sig in ("Headroom", "Verifier signal", "Closed-book recall"):
        assert _col(t, sig) == ("—", "not measured")
    assert _col(t, "Label sensitivity test, split-v0") == ("Go", "measured")
    assert _col(t, "Label sensitivity test, overlaid") == ("Stop", "measured")
    text = gonogo.render(t, sources={"x": None}, score=None)
    assert "- Rows in Stop: Label sensitivity test, overlaid dev (split.json, one re-run)" in text


def test_bench_counts_split_documents_by_fetch_source_and_count_presence():
    inst = [{"status": "gtr", "doc_sha256": "a", "presence": "present"},
            {"status": "gtr", "doc_sha256": "a", "presence": "present"},
            {"status": "gtr", "doc_sha256": "b", "presence": "present"},
            {"status": "gtr_unknown", "doc_sha256": "c", "presence": "unknown"},
            {"status": "excluded", "reason": "alignment", "gtr_plus": True, "doc_sha256": "d", "presence": ""},
            {"status": "excluded", "reason": "structural_misalignment", "doc_sha256": "e", "presence": "absent"}]
    manifest = [{"sha256": "a", "source": "live"}, {"sha256": "b", "source": "wayback"}, {"sha256": "b", "source": "live"},
                {"sha256": "d", "source": "wayback"}, {"sha256": None, "source": "live"}]
    c = gonogo.bench_counts(inst, manifest)
    assert c["gtr"] == {"docs": 2, "live": 2, "wayback": 0}  # b was also fetched live
    assert c["gtr_with_plus"] == {"docs": 3, "live": 2, "wayback": 1}
    assert c["presence"] == {"present": 3, "absent": 1, "unknown": 1}


def test_go_no_go_on_the_committed_bench_agrees_with_the_yield_artifact(tmp_path):
    """Batch over the real bench (counts only). The batch counts come from the instance table and docs manifest,
    independently of build.yields(), so they must reproduce yield.json's documents and presence rate."""
    from tariff_compiler.spike import wiring

    out = wiring.go_no_go(out=tmp_path / "gng.md")
    y = json.loads((paths.BENCH / "yield.json").read_text())
    text = (tmp_path / "gng.md").read_text()
    docs = y["gtr_role_based"]["docs"]
    assert f"| GT-R yield, all documents (role-based, after exclusions) | {docs} docs (" in text
    assert f"{100 * y['presence_rate_known']:.1f}%" in text
    status = {r["signal"]: r["status"] for r in out["rows"]}
    assert status["Label sensitivity test, split-v0 dev (pinned bench-v0/sensitivity.json)"] == "measured"


def test_scoring_replays_reply_text_from_the_response_cache(tmp_path):
    cache = ResponseCache(tmp_path / "c.sqlite")
    cache.put("k1", {"r": 1}, {"choices": [{"message": {"content": "from cache"}}]})
    calls = tmp_path / "calls" / "L1"
    calls.mkdir(parents=True)
    (calls / "a.json").write_text(json.dumps({"status": "ok", "cache_key": "k1", "content": "saved"}))
    (calls / "b.json").write_text(json.dumps({"status": "ok", "cache_key": "k2", "content": "saved"}))
    (calls / "c.json").write_text(json.dumps({"status": "failed"}))
    recs, replay = load_call_records(tmp_path, cache)
    assert replay == {"from_cache": 1, "missing_in_cache": 1, "differs_from_saved": 1}
    assert sorted(r.get("content", "") for r in recs) == ["", "from cache", "saved"]


def test_spike_score_wiring_on_the_committed_plan_with_synthetic_replies(tmp_path, monkeypatch):
    """$0 smoke test of the real-data wiring: the 20 dev plan instances' GT records, documents and panels load, and
    every reply comes back from the response cache. Replies are synthetic non-JSON text, so no bill is computed.
    Batch only: assertions are on aggregates. The one-time sensitivity re-run is stubbed (its output path
    pre-exists in tmp), so this test never consumes it. Skips without the git-ignored data."""
    from tariff_compiler.engine.panels import PANEL_DIR
    from tariff_compiler.spike import run as run_mod
    from tariff_compiler.spike import wiring

    if not (paths.ROOT / "data" / "raw").exists() or not PANEL_DIR.exists():
        pytest.skip("needs the git-ignored data/ tree")
    plan = json.loads(wiring.SPIKE_PLAN.read_text())
    p05, p06 = tmp_path / "p05", tmp_path / "p06"
    monkeypatch.setattr(run_mod, "P05_DIR", p05)
    monkeypatch.setattr(wiring, "P06_DIR", p06)
    monkeypatch.setattr(wiring, "SCORE", p06 / "score.json")
    monkeypatch.setattr(wiring, "ITEMS", p06 / "items.jsonl")
    monkeypatch.setattr(wiring, "SENS_DEV", tmp_path / "sens.json")
    (tmp_path / "sens.json").write_text("{}")
    monkeypatch.setattr(paths, "RESPONSE_CACHE_DB", tmp_path / "responses.sqlite")
    monkeypatch.setattr(paths, "BILL_CACHE_DB", tmp_path / "bills.sqlite")
    cache = ResponseCache(tmp_path / "responses.sqlite")
    for inst in plan["instances"]:
        (p05 / "calls" / inst["label"]).mkdir(parents=True)
        for c in plan["calls_per_instance"]:
            k = f"{inst['label']}-{run_mod.call_name(c)}"
            cache.put(k, {"k": k}, {"choices": [{"message": {"content": "no JSON here"}, "finish_reason": "stop"}]})
            rec = {"label": inst["label"], "status": "ok", "cache_key": k, "content": "saved", **c}
            (p05 / "calls" / inst["label"] / f"{run_mod.call_name(c)}.json").write_text(json.dumps(rec))
    (p05 / "run_marker.json").write_text(json.dumps({"status": "completed", "commit": "test"}))

    s = wiring.spike_score()
    assert (s["instances"], s["replies"]) == (20, 100)
    assert s["reasons"] == {"parse:no_json_object": 100}
    assert s["run"]["cache_replay"] == {"from_cache": 100, "missing_in_cache": 0, "differs_from_saved": 100}
    assert s["closed_book_recall"]["n"] > 0 and s["closed_book_recall"]["k"] == 0
    assert json.loads((p06 / "score.json").read_text())["replies"] == 100


@pytest.fixture
def synthetic_wiring(tmp_path, monkeypatch):
    """``wiring.spike_score`` over a synthetic plan, split and index (no real per-item file is read). Utility 1
    is dev, 3 is test; L3 is filed under dev in ``instances`` but its utility is test. Documents, GT rows and panels
    are stubs (document loads are recorded); ``pipeline.sensitivity`` is a recorder that writes only to ``out``."""
    from tariff_compiler import pipeline, viewer
    from tariff_compiler.spike import run as run_mod
    from tariff_compiler.spike import wiring

    p05, p06 = tmp_path / "p05", tmp_path / "p06"
    monkeypatch.setattr(run_mod, "P05_DIR", p05)
    monkeypatch.setattr(wiring, "P06_DIR", p06)
    monkeypatch.setattr(wiring, "SCORE", p06 / "score.json")
    monkeypatch.setattr(wiring, "ITEMS", p06 / "items.jsonl")
    monkeypatch.setattr(wiring, "SENS_DEV", p06 / "sensitivity-dev.json")
    monkeypatch.setattr(paths, "RESPONSE_CACHE_DB", tmp_path / "responses.sqlite")
    monkeypatch.setattr(paths, "BILL_CACHE_DB", tmp_path / "bills.sqlite")
    sp = {"utilities": {"1": "dev", "3": "test"}, "instances": {"L1": "dev", "L3": "dev"},
          "counts": {"test": {"gtr": {"instances": 137, "utilities": 33}}}}
    rows = [{"label": "L1", "eiaid": 1, "doc_sha256": "d1"}, {"label": "L3", "eiaid": 3, "doc_sha256": "d3"}]
    pinned = json.loads((paths.ROOT / "prereg" / "hashes.json").read_text())["artifacts"]
    st: dict = {"plan": {"instances": [], "calls_per_instance": []}, "loaded": [], "sens": [],
                "sha": {f: pinned[f] for f in ("bench-v0/split.json", "bench-v0/instances.jsonl")}}
    monkeypatch.setattr(wiring, "_context", lambda: (st["plan"], _rn_0.Bench(sp, rows, viewer.Index.build(sp, rows),
                                                                                st["sha"])))
    monkeypatch.setattr(wiring, "_pages_loader", lambda: (lambda sha: st["loaded"].append(sha) or []))
    monkeypatch.setattr(wiring.urdb, "iter_snapshot_rows", lambda: iter(()))
    monkeypatch.setattr(wiring, "panel_from_dir", lambda sector, d: [])

    def sensitivity(split_name, **kw):
        st["sens"].append((split_name, kw))
        kw["out"].write_text("{}")  # a call without out= fails here instead of writing the pinned file

    monkeypatch.setattr(pipeline, "sensitivity", sensitivity)

    def marker(status):
        p05.mkdir(parents=True, exist_ok=True)
        (p05 / _rn_1.MARKER).write_text(json.dumps({"status": status, "commit": "c0ffee"}))

    return wiring, run_mod, st, marker, p06


def test_spike_score_refuses_without_a_run_or_on_a_run_cut_short(synthetic_wiring):
    wiring, run_mod, st, marker, p06 = synthetic_wiring
    with pytest.raises(_rn_0.RunRefused) as e:
        wiring.spike_score()
    assert e.value.reason == "no_spike_run"
    marker("started")
    with pytest.raises(_rn_0.RunRefused) as e:
        wiring.spike_score()
    assert (e.value.reason, e.value.detail) == ("spike_run_incomplete", {"status": "started"})
    assert not p06.exists() and st["sens"] == []  # nothing scored, nothing written
    s = wiring.spike_score(allow_incomplete=True)  # the explicit override scores and records the marker status
    assert s["run"]["status"] == "started"


def test_spike_score_rechecks_dev_before_loading_any_document(synthetic_wiring):
    wiring, run_mod, st, marker, p06 = synthetic_wiring
    marker("completed")
    st["plan"] = {"instances": [{"label": "L1", "eiaid": 1, "doc_sha256": "d1"},
                                {"label": "L3", "eiaid": 3, "doc_sha256": "d3"}], "calls_per_instance": []}
    with pytest.raises(_rn_0.RunRefused) as e:
        wiring.spike_score()
    assert (e.value.reason, e.value.detail) == ("non_dev_instance", [{"label": "L3", "reason": "utility_not_dev"}])
    assert st["loaded"] == [] and st["sens"] == [] and not p06.exists()


def test_spike_score_refuses_a_bench_file_off_its_pin_and_a_document_without_text(synthetic_wiring):
    wiring, run_mod, st, marker, p06 = synthetic_wiring
    marker("completed")
    st["plan"] = {"instances": [{"label": "L1", "eiaid": 1, "doc_sha256": "d1"}], "calls_per_instance": []}
    good = dict(st["sha"])
    st["sha"] = good | {"bench-v0/split.json": "0" * 64}  # the split the scorer read is not the pinned one
    with pytest.raises(_rn_0.RunRefused) as e:
        wiring.spike_score()
    assert (e.value.reason, e.value.detail) == ("bench_unpinned", ["bench-v0/split.json"])
    assert st["loaded"] == [] and st["sens"] == [] and not p06.exists()
    st["sha"] = good  # the fixture's loader returns no pages for d1
    with pytest.raises(_rn_0.RunRefused) as e:
        wiring.spike_score()
    assert (e.value.reason, e.value.detail) == ("document_unavailable", [{"label": "L1", "cause": "no_text"}])
    assert st["loaded"] == ["d1"] and st["sens"] == [] and not p06.exists()


def test_label_sensitivity_on_the_overlaid_dev_split_runs_once_to_its_own_file(synthetic_wiring):
    wiring, _, st, marker, p06 = synthetic_wiring
    pinned = paths.BENCH / "sensitivity.json"
    before = pinned.read_bytes()
    marker("completed")
    wiring.spike_score()
    assert st["sens"] == [("dev", {"out": p06 / "sensitivity-dev.json"})]
    wiring.spike_score()
    assert len(st["sens"]) == 1  # the one measurement is not repeated
    assert pinned.read_bytes() == before
