"""C0 (hillclimb v10 §12.1 G): checks for selection, verifier and IR behaviour the mutation baseline found unchecked.
Protected from contraction-base on.

Invented programs and candidates only. Expected values are literals from spec §8.1 / §10.1 / §10.2 and the module
docstrings, worked out by hand.
"""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest

from tariff_compiler.engine import contract
from tariff_compiler.engine.contract import ProbeContext, Profile
from tariff_compiler.engine.engine import EngineError, Job
from tariff_compiler.ir.expand import expand, rule_hours
from tariff_compiler.ir.model import RateProgram
from tariff_compiler.orchestrator.select import (
    Candidate,
    Comparator,
    Selection,
    contract_verdict,
    price_rank,
    select,
    v4,
)
from tariff_compiler.verify.v1 import Finding, v1
from tariff_compiler.verify.v5 import V5Result, v5

GLM, DS = "z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash"


# --- selection and V4 -------------------------------------------------------------------------------------------------

def cand(cid, family="glm", runnable=True, order=0, model=GLM):
    return Candidate(cid, model, family, {"id": cid} if runnable else None, 0, order)


def test_each_unordered_pair_is_compared_once_and_never_a_candidate_with_itself():
    calls: list[tuple[str, str]] = []

    def verdict(a, b):
        calls.append((a["id"], b["id"]))
        return True, 0.0

    sel = select([cand("a", order=0), cand("b", order=1), cand("c", order=2)], Comparator(verdict))
    assert sorted(tuple(sorted(p)) for p in calls) == [("a", "b"), ("a", "c"), ("b", "c")]
    assert (sel.selected.id, sel.reason, sel.clusters) == ("a", "majority", [["a", "b", "c"]])
    assert sel.cluster_of("b") == ["a", "b", "c"] and sel.cluster_of("zz") == []
    assert Selection(None, "no_runnable_candidate").cluster_of("a") == []


def test_a_candidate_without_a_program_is_never_equivalent_and_is_worst_for_v4():
    cmp = Comparator(lambda a, b: (True, 0.0))
    broken, ref = cand("x", "glm", runnable=False), cand("r", "deepseek")
    assert cmp.equivalent(broken, ref) is False and cmp.d(broken, ref) == math.inf
    assert v4(broken, [broken, ref], cmp, ["glm", "deepseek"]) == math.inf


def test_v4_uses_only_runnable_members_of_the_other_reference_families():
    table = {frozenset(("g", "d1")): (False, 2.7), frozenset(("g", "x")): (False, 9.0)}
    cmp = Comparator(lambda a, b: table[frozenset((a["id"], b["id"]))])
    g, d1, x = cand("g", "glm"), cand("d1", "deepseek"), cand("x", "qwen")
    d_broken = cand("d2", "deepseek", runnable=False)
    assert v4(g, [g, d1, d_broken, x], cmp, ["glm", "deepseek"]) == 2.0  # floor(2.7); qwen and the broken one ignored


def test_v4_of_an_escalated_item_is_the_mean_of_the_leave_one_family_out_maxima():
    d = {"a": 1.0, "b": 3.0, "c": 7.0}  # tolerance units between the item and each reference family's member
    cmp = Comparator(lambda x, y: (False, d[y["id"] if x["id"] == "e" else x["id"]]))
    e = cand("e", "escalated")
    pool = [e, cand("a", "fa"), cand("b", "fb"), cand("c", "fc")]
    # leave out fa: max(3, 7) = 7; leave out fb: max(1, 7) = 7; leave out fc: max(1, 3) = 3; mean 17 / 3
    assert v4(e, pool, cmp, ["fa", "fb", "fc"]) == pytest.approx(17 / 3)


def test_price_rank_orders_unknown_models_last():
    assert price_rank("nobody/unknown") == math.inf
    assert price_rank("qwen/qwen3.8-flash") == pytest.approx(0.62)


def test_the_contract_verdict_scores_with_symmetric_sizing_and_an_engine_error_is_worst(monkeypatch):
    seen = []

    def fake_score(engine, a, b, ctx, **kw):
        seen.append(kw)
        if a == "boom":
            raise EngineError("pysam_failed")
        return SimpleNamespace(correct=False, disagreement=2.5)

    monkeypatch.setattr(contract, "score", fake_score)
    verdict = contract_verdict(engine=None, ctx=None)
    assert verdict("p", "q") == (False, 2.5) and seen == [{"symmetric_sizing": True}]
    assert verdict("boom", "q") == (False, math.inf)


# --- V5 ---------------------------------------------------------------------------------------------------------------

class _Engine:
    def __init__(self, annual=None, error=None):
        self.annual, self.error, self.jobs = annual, error, []

    def bills(self, canon, jobs):
        self.jobs += jobs
        if self.error:
            raise self.error
        return [np.full(12, self.annual / 12)]


CTX = ProbeContext((Profile("p", "p.npy", np.full(8760, 0.5)),), (2.0,))  # 4380 kWh a year, scaled x2: 8760


def test_v5_abstains_with_its_reason_and_keeps_the_eia_price():
    assert v5(_Engine(), None, CTX, 0.5) == V5Result("abstain", "not_runnable", eia_price=0.5)
    eng = _Engine(error=EngineError("pysam_failed", "detail"))
    assert v5(eng, {"c": 1}, CTX, 0.5) == V5Result("abstain", "engine_error:pysam_failed", eia_price=0.5)
    assert eng.jobs == [Job("p.npy", (2.0,) * 12)]  # the probe base, scaled in all twelve months


@pytest.mark.parametrize(("annual", "status"), [(438.0, "ok"), (13140.0, "ok"), (437.0, "flag"), (13141.0, "flag")])
def test_v5_band_is_closed_at_both_ends(annual, status):
    # 8760 kWh a year; bill per kWh = annual / 8760; ratio to $0.5: 438 -> 0.1 and 13140 -> 3.0, both inside
    assert v5(_Engine(annual), {"c": 1}, CTX, 0.5).status == status


# --- V1 and expansion -------------------------------------------------------------------------------------------------

P = {"spans": [{"page": 1, "quote": "x"}], "op": "identity"}


def c(value, unit):
    return {"value": value, "unit": unit, "charge_class": "base", "provenance": P}


BASE = {
    "seasons": [{"name": "summer", "months": [6, 7, 8, 9]}, {"name": "winter", "months": [1, 2, 3, 4, 5, 10, 11, 12]}],
    "periods": [{"period": "all", "season": "summer", "daytypes": ["weekday", "weekend"], "hours": [0, 24]},
                {"period": "all", "season": "winter", "daytypes": ["weekday", "weekend"], "hours": [0, 24]}],
    "energy": [{"period": "all", "tiers": [{"prices": [c(0.1, "$/kWh")]}]}],
    "fixed_charges": [c(0.55, "$/day")],
    "minimum_charges": [c(25.0, "$/month")],
}


def prog(**changes) -> RateProgram:
    p = copy.deepcopy(BASE) | changes
    return RateProgram.model_validate(p)


def test_v1_checks_january_like_every_other_month():
    missing = prog(seasons=[{"name": "summer", "months": [6, 7, 8, 9]},
                            {"name": "winter", "months": [2, 3, 4, 5, 10, 11, 12]}])
    assert v1(missing)[0] == Finding("season_month_missing", "/seasons@month1")
    double = prog(seasons=[{"name": "summer", "months": [1, 6, 7, 8, 9]},
                           {"name": "winter", "months": [1, 2, 3, 4, 5, 10, 11, 12]}])
    assert v1(double)[0] == Finding("season_month_duplicate", "/seasons@month1")


def test_v1_checks_demand_periods_when_there_is_no_energy_component():
    dmd = {"period": "all", "tiers": [{"prices": [c(9.75, "$/kW")]}]}
    assert v1(prog(energy=[], demand_tou=[dmd, copy.deepcopy(dmd)])) == [Finding("duplicate_name", "/demand_tou/all")]


def test_v1_reports_mixed_units_in_fixed_and_minimum_charges_by_their_own_paths():
    assert v1(prog(fixed_charges=[c(0.55, "$/day"), c(10.0, "$/month")])) == [Finding("mixed_units", "/fixed_charges")]
    mixed_minimum = prog(minimum_charges=[c(25.0, "$/month"), c(1.0, "$/day")])
    assert v1(mixed_minimum) == [Finding("mixed_units", "/minimum_charges")]


def test_a_rule_whose_start_equals_its_end_covers_the_whole_day():
    assert rule_hours(5, 5) == [*range(5, 24), *range(5)]


def test_expansion_keeps_the_names_and_reports_unknown_seasons():
    spring = {"period": "all", "season": "spring", "daytypes": ["weekday"], "hours": [0, 1]}
    p = prog(periods=[*BASE["periods"], spring])
    ex = expand(p, ["all"])
    assert (ex.names, ex.unknown_seasons, ex.ok) == (["all"], ["spring"], True)
