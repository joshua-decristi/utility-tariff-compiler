"""Energy-spec plans: the price table their calls are sent and reserved at, the population sets and stage selection,
job worst cases, the label-free plan validator, and sizing stage 1 from the representative run."""

from __future__ import annotations

import copy
import json
import shutil

import pytest

from tariff_compiler import holdout, paths
from tariff_compiler.analysis import long_failures
from tariff_compiler.bench.plan import GLM
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun import reasoning_plans as rp
from tariff_compiler.energy_spec import commands, plans
from tariff_compiler.retrieval import oracle
from tariff_compiler.runs import lifecycle


def test_an_energy_spec_plan_sends_glm_at_the_effort_high_table_only_when_it_records_it_unchanged() -> None:
    plan = {"name": "energy-spec-rep", "experiment": "spec_refinement", "price_overrides": rp.override_block()}
    glm = rp.plan_prices(plan)[GLM]
    # the effort-high route and price, not the roster's lower GLM input price
    assert (glm.endpoint, glm.usd_per_m_in, glm.usd_per_m_out) == ("relace/fp4", 0.0399, 0.0815)
    changed = {**plan["price_overrides"], GLM: {**plan["price_overrides"][GLM], "usd_per_m_out": 0.0784}}
    for edit in ({"price_overrides": changed}, {"experiment": "routing"}):
        with pytest.raises(rp.RunRefused) as e:
            rp.plan_prices(plan | edit)
        assert e.value.reason == "price_overrides_not_the_rule's"


# --- populations and stage selection ----------------------------------------------------------------------------------

def test_always_solved_is_solved_by_every_arm_that_scored_it_and_the_ceiling_is_energy_only_wrong_outputs() -> None:
    T, F = True, False
    # x unscored by one arm still counts; z solved by some arm only; w scored by none
    assert long_failures.solved_by_all(["x", "y", "z", "w"], [{"x": T, "y": T, "z": T}, {"y": T, "z": F},
                                                              {"x": T}]) == {"x", "y"}
    rescored = {"a": {"status": "incorrect", "components": ["energy"]},
                "b": {"status": "incorrect", "components": ["energy", "fixed_monthly"]},
                "c": {"status": "incorrect", "components": ["fixed_monthly", "min_monthly"]},
                "d": {"status": "compile_failed", "components": []},
                "e": {"status": "correct"}}
    assert long_failures.energy_only_labels(rescored) == {"a"}


L = sorted([f"lab{n}" for n in range(9)], key=plan_mod.sha_order)  # L[0] .. L[8] in sha256(label) order


def test_stage_one_draws_the_energy_only_set_first_and_spreads_each_set_over_its_documents(monkeypatch) -> None:
    monkeypatch.setattr(plans, "N_STAGE1", {"never_solved": 4, "always_solved": 2})
    # energy-only: D1 {L1, L5}, D2 {L2}; never-solved other: D3 {L0, L4}; always-solved: D4 {L3, L6}, D5 {L7, L8}
    cats = {L[1]: "never_solved_energy", L[5]: "never_solved_energy", L[2]: "never_solved_energy",
            L[0]: "never_solved_other", L[4]: "never_solved_other",
            L[3]: "always_solved", L[6]: "always_solved", L[7]: "always_solved", L[8]: "always_solved"}
    docs = {L[1]: 1, L[5]: 1, L[2]: 2, L[0]: 3, L[4]: 3, L[3]: 4, L[6]: 4, L[7]: 5, L[8]: 5}
    # never-solved: D1's first (L1), D2's first (L2), D1's second (L5): the energy-only set used up, then D3's first
    # (L0); always-solved: D4's first (L3), D5's first (L7)
    assert plans.stage1_labels(cats, docs) == [L[0], L[1], L[2], L[3], L[5], L[7]]


@pytest.mark.parametrize(("never", "always"), [(18, 9), (19, 8)])
def test_a_population_set_whose_size_is_not_the_diagnosis_summarys_refuses(tmp_path, monkeypatch, never,
                                                                          always) -> None:
    (tmp_path / "runs" / "dev-long-failures").mkdir(parents=True)
    (tmp_path / plans.LONG_FAILURES_SUMMARY).write_text(json.dumps(
        {"never_solved": {"n": 19}, "matrix": {"categories": {"all": {"all": {"k": 9}}}}}))
    monkeypatch.setattr(long_failures, "never_solved", lambda root: {f"n{i}" for i in range(never)})
    monkeypatch.setattr(long_failures, "always_solved", lambda root: {f"a{i}" for i in range(always)})
    with pytest.raises(rp.RunRefused) as e:
        plans.categories(tmp_path, lambda *a: {})
    assert e.value.reason == "stage_population_differs"


# --- money ------------------------------------------------------------------------------------------------------------

def test_a_job_worst_case_is_a_call_and_its_retry_at_max_tokens() -> None:
    # (100000 x 0.0399 + 32768 x 0.0815) / 1e6 + ((100000 + 2 x 32768 + 1000) x 0.0399 + 32768 x 0.0815) / 1e6
    assert plans.job_worst(100_000, 1000) == pytest.approx(0.006660592 + 0.0093153784, abs=1e-12)
    assert oracle.cap_of([plans.job_worst(100_000, 1000)]) == 0.0160


def test_stage_one_is_sized_at_one_and_a_half_times_the_representatives_cost_scaled_by_request_size() -> None:
    # 1.5 x 0.004 x 600000 / 50000 = 0.072
    assert plans.size_stage1(0.004, 50_000, 600_000, 0.08) == pytest.approx(0.072, abs=1e-12)
    with pytest.raises(rp.RunRefused) as e:
        plans.size_stage1(0.004, 50_000, 600_000, 0.05)
    assert e.value.reason == "stage1_unaffordable"
    # stage 2: mean $ 0.003, every estimate the mean, so projected(N) = 1.5 x 0.003 x N = 0.0045 N
    ests = [40_000] * 27
    assert plans.size_stage2(0.003, 40_000, ests, 0.10) == (22, pytest.approx(0.099, abs=1e-12))  # 23: 0.1035
    assert plans.size_stage2(0.003, 40_000, ests, 0.13)[0] == 27  # 0.1215
    with pytest.raises(rp.RunRefused) as e:
        plans.size_stage2(0.003, 40_000, ests, 0.04)  # 9 would fit: under the floor of 10
    assert e.value.reason == "stage2_unaffordable"


# --- the plans and their validator on an invented root ----------------------------------------------------------------
#
# Population (the comparator plan): P1, P2 in document d1, P3 in d2, P4 in d3; P4 is the long representative. K1 is a
# holdout utility's instance (utility 2), outside the population.

DOCS = {"d1": ["Rate book index", "Schedule A energy 9.0 cents per kWh"],
        "d2": ["Schedule B", "Summer energy 0.12 per kWh", "Winter energy 0.07 per kWh"],
        "d3": ["Schedule C energy 0.10 per kWh"], "d4": ["Schedule H energy 0.08 per kWh"]}


def _row(label: str, eiaid: int, doc: str, name: str) -> dict:
    return {"label": label, "eiaid": eiaid, "doc_sha256": doc, "complexity": "TOU", "approx_tokens": 25_000,
            "n_pages": len(DOCS[doc]), "utility": f"Synthetic {eiaid}", "sector": "Residential", "name": name}


ROWS = {r["label"]: r for r in [_row("P1", 1, "d1", "Schedule A"), _row("P2", 1, "d1", "Schedule A2"),
                                 _row("P3", 1, "d2", "Schedule B"), _row("P4", 1, "d3", "Schedule C"),
                                 _row("K1", 2, "d4", "Schedule H")]}
POPULATION = ("P1", "P2", "P3", "P4")
CATS = {"P1": "never_solved_energy", "P2": "other", "P3": "always_solved", "P4": "other"}
SPLIT_SHA = "S" * 64
OK = (10_000 * 0.0399 + 20_000 * 0.0815) / 1e6  # an ok attempt's list $ at 10000 in, 20000 out


def _desc(row) -> dict:
    return {"utility": row["utility"], "eiaid": row["eiaid"], "sector": row["sector"], "schedule": row["name"]}


def _world(tmp_path) -> plans.Sources:
    root = tmp_path / "root"
    (root / "prereg").mkdir(parents=True)
    for rel in (plan_mod.PROMPT_PATH, plans.PROMPT):
        shutil.copy(paths.ROOT / rel, root / rel)
    template = prompt_mod.load_template(root / plan_mod.PROMPT_PATH)
    prompt = {"path": plan_mod.PROMPT_PATH, "sha256": plan_mod.sha256_file(root / plan_mod.PROMPT_PATH),
              "retry_overhead_tokens_est": prompt_mod.retry_overhead_tokens(template)}
    (root / plan_mod.PLAN_FILE).write_text(json.dumps({"prompt": prompt, "versions": {"ir": "v0"},
                                                       "v5_source": {"table": "t"}}))
    (root / holdout.HOLDOUT_FILE).write_text(json.dumps({"version": holdout.VERSION, "holdout_utilities": ["2"]}))
    comparator = {"instances": [{k: ROWS[x][k] for k in plans.IDS} for x in POPULATION],
                  "models": {GLM: rp.high(GLM)}, "reasoning_effort": {"representative": {"long": {"label": "P4"}}}}
    (root / plans.COMPARATOR).write_text(json.dumps(comparator))
    return plans.load_sources(root, SPLIT_SHA, ROWS, DOCS.__getitem__, _desc)


def _no_categories(*_a, **_k):
    raise AssertionError("the validator computed a category")


def _ran_representative(src: plans.Sources, attempts: list[dict], status: str = "completed") -> None:
    rep = plans.build_representative_plan(src)
    (src.root / plans.plan_file(rep["name"])).write_text(json.dumps(rep))
    out = src.root / rep["run_dir"]
    (out / "calls" / "P4").mkdir(parents=True, exist_ok=True)
    (out / lifecycle.MARKER).write_text(json.dumps({"status": status, "plan_sha256": "p"}))
    rec = {"label": "P4", "attempts": attempts,
           "calls": [{"status": a["status"], "cache_key": None, "error": a.get("error", "")} for a in attempts]}
    (out / "calls" / "P4" / plans.RECORD).write_text(json.dumps(rec))


def _att(status: str, charged: float = OK, error: str = "") -> dict:
    ok = status == "ok"
    return {"status": status, "prompt_tokens": 10_000 if ok else 0, "completion_tokens": 20_000 if ok else 0,
            "charged_usd": charged if ok else 0.0, "cached": False, "error": error}


def _stage1(tmp_path, monkeypatch) -> tuple[plans.Sources, dict]:
    src = _world(tmp_path)
    _ran_representative(src, [_att("ok")])
    monkeypatch.setattr(plans, "N_STAGE1", {"never_solved": 1, "always_solved": 1})
    monkeypatch.setattr(plans, "categories", lambda root, rescore: dict(CATS))
    plan = plans.build_stage1_plan(src)
    monkeypatch.setattr(plans, "categories", _no_categories)
    return src, plan


def _swap_documents(p: dict) -> None:
    a, b = p["instances"]
    a["document"], b["document"] = b["document"], a["document"]


def _holdout_in(p: dict, src: plans.Sources) -> None:
    p["instances"][0] = plans.entries(src, ["K1"], "stage1", {"K1": 1})[0]


EDITS = {  # edit -> (its code, what it may also trip)
    "oracle": (lambda p, s: p.update(oracle=True), "oracle_plan", set()),
    "settings": (lambda p, s: p["models"][GLM].update(max_tokens=16384), "model_settings_not_pinned", set()),
    "rules": (lambda p, s: p["rules"].update(expansion_rule=p["rules"]["expansion_rule"] + " "), "rules_changed",
              set()),
    "order": (lambda p, s: p["instances"].reverse(), "instances_not_the_rule's", set()),
    "category key": (lambda p, s: p["instances"][0].update(category="always_solved"), "instances_not_the_rule's",
                     set()),
    "dropped": (lambda p, s: p["instances"].pop(), "instances_not_the_rule's",
                {"category_counts_invalid", "worst_case_mismatch", "sizing_mismatch"}),
    "documents": (lambda p, s: _swap_documents(p), "instances_not_the_rule's", set()),
    "counts": (lambda p, s: p["category_counts"]["stage"].update(other=1), "category_counts_invalid", set()),
    "holdout": (_holdout_in, "holdout_side_wrong",
                {"not_long", "instances_not_the_rule's", "worst_case_mismatch", "sizing_mismatch"}),
    "slice": (lambda p, s: p.update(slice_usd=p["slice_usd"] - 0.01), "slice_not_the_rule's", set()),
}


def test_the_plans_pass_their_label_free_validator_and_it_refuses_a_hand_edited_stage_plan(tmp_path,
                                                                                           monkeypatch) -> None:
    src, plan = _stage1(tmp_path, monkeypatch)
    rep = plans.build_representative_plan(src)
    assert [i["label"] for i in rep["instances"]] == ["P4"]
    assert plans.validate_spec_plan(rep, src.root, SPLIT_SHA) == []
    assert plans.validate_spec_plan(rep | {"slice_usd": rep["slice_usd"] + 0.01}, src.root, SPLIT_SHA) == [
        "slice_not_the_rule's"]

    assert plans.validate_spec_plan(plan, src.root, SPLIT_SHA) == []
    # documents are numbered by their first population label in sha256(label) order
    firsts = sorted({"d1": min(["P1", "P2"], key=plan_mod.sha_order), "d2": "P3", "d3": "P4"}.items(),
                    key=lambda kv: plan_mod.sha_order(kv[1]))
    number = {d: n for n, (d, _) in enumerate(firsts, 1)}
    assert [(i["label"], i["document"]) for i in plan["instances"]] == sorted(
        [("P1", number["d1"]), ("P3", number["d2"])], key=lambda kv: plan_mod.sha_order(kv[0]))
    assert set(plan["instances"][0]) == {"label", "eiaid", "doc_sha256", "complexity", "approx_tokens", "n_pages",
                                         "group", "stage", "document", "prompt_tokens_est", "worst_usd"}
    assert plan["category_counts"] == {
        "population": {"never_solved_energy": 1, "never_solved_other": 0, "always_solved": 1, "other": 2},
        "stage": {"never_solved_energy": 1, "never_solved_other": 0, "always_solved": 1, "other": 0}}
    s = plan["sizing"]
    assert (s["rep_usd"], s["representative_spend_usd"]) == pytest.approx((OK, OK), abs=1e-12)
    assert plan["slice_usd"] == s["available_usd"] == pytest.approx(1.50 - OK, abs=1e-9)
    for name, (edit, code, also) in EDITS.items():
        p = copy.deepcopy(plan)
        edit(p, src)
        got = plans.validate_spec_plan(p, src.root, SPLIT_SHA)
        assert code in got and set(got) - {code} <= also, (name, got)


@pytest.mark.parametrize(("attempts", "status", "code"), [
    ([_att("ok"), _att("refused", error="SliceExhausted: x")], "started", "representative_incomplete"),
    ([_att("ok", charged=1.02 * OK)], "completed", "charged_over_list_price"),
])
def test_stage_one_sizing_refuses_a_representative_run_that_stopped_short_or_was_overcharged(
        tmp_path, attempts, status, code) -> None:
    src = _world(tmp_path)
    with pytest.raises(rp.RunRefused) as e:
        plans.measure(src.root, "energy-spec-rep")
    assert e.value.reason == "representative_run_missing"
    _ran_representative(src, attempts, status)
    with pytest.raises(rp.RunRefused) as e:
        plans.measure(src.root, "energy-spec-rep")
    assert e.value.reason == code


def _ran_stage1(src: plans.Sources, plan: dict, matched: int | None) -> None:
    """Stage 1 (P1 never-solved, P3 always-solved) run to completion: P1 one ok attempt, P3's one call refused by
    its own cap (not sent); scored unless
    ``matched`` is None: P1 wrong, P3 right, each with 5 key facts, P1's final spec matching ``matched`` and P3's 0
    (pooled fact recall matched/10, so 8 meets the 80% clause and 7 does not)."""
    (src.root / plans.plan_file(plan["name"])).write_text(json.dumps(plan))
    out = src.root / plan["run_dir"]
    for x, a in (("P1", _att("ok")), ("P3", _att("refused", error="InstanceCapExceeded: x"))):
        (out / "calls" / x).mkdir(parents=True)
        (out / "calls" / x / plans.RECORD).write_text(json.dumps(
            {"label": x, "attempts": [a], "calls": [{"status": a["status"], "cache_key": None, "error": a["error"]}]}))
    (out / lifecycle.MARKER).write_text(json.dumps({"status": "completed", "plan_sha256": "p"}))
    if matched is None:
        return
    (out / "score.json").write_text("{}")
    rows = [{"label": x, "document": d, "status": st, "facts_b2": {"key_facts": 5},
             "facts_final_spec": {"key_facts": 5, "matched_key": m, "cand_facts": 5, "matched_cand": m}}
            for x, d, st, m in (("P1", 1, "incorrect", matched), ("P3", 2, "correct", 0))]
    (out / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _shrunk_estimates(p: dict) -> None:
    """The sizing's stage-2 estimates cut and its derived fields re-derived from them: N would grow."""
    p["sizing"]["stage2_ests"] = [1, 1]
    p["sizing"].update(plans._stage2_sizing(p["sizing"]))


def test_stage_two_is_written_only_when_the_scored_stage_one_expands_and_holds_the_rest_in_sha256_order(
        tmp_path, monkeypatch) -> None:
    src, stage1 = _stage1(tmp_path, monkeypatch)
    (src.root / plans.SEGMENTED).write_text("{}")
    monkeypatch.setattr(long_failures, "never_solved", lambda root: {"P1"})
    monkeypatch.setattr(long_failures, "always_solved", lambda root: {"P3"})
    out = tmp_path / "out"

    def refused() -> str:
        with pytest.raises(rp.RunRefused) as e:
            commands.plan_stage2(out_root=out, src=src)
        return e.value.reason

    assert refused() == "stage1_not_scored"  # no stage-1 plan
    _ran_stage1(src, stage1, matched=None)
    assert refused() == "stage1_not_scored"  # run, not scored
    shutil.rmtree(src.root / stage1["run_dir"])
    _ran_stage1(src, stage1, matched=7)
    assert refused() == "expansion_rule_not_met"  # 7/10 < 80%; one never-solved instance, wrong
    assert not out.exists()

    shutil.rmtree(src.root / stage1["run_dir"])
    _ran_stage1(src, stage1, matched=8)
    monkeypatch.setattr(plans, "categories", lambda root, rescore: dict(CATS))
    written = commands.plan_stage2(out_root=out, src=src)["plans"]["energy-spec-stage2"]
    assert written["problems"] == []
    plan = json.loads((out / plans.plan_file("energy-spec-stage2")).read_text())
    assert [i["label"] for i in plan["instances"]] == sorted(["P2", "P4"], key=plan_mod.sha_order)
    assert {i["stage"] for i in plan["instances"]} == {"stage2"}
    assert plan["category_counts"]["stage"] == {"never_solved_energy": 0, "never_solved_other": 0,
                                                "always_solved": 0, "other": 2}
    s = plan["sizing"]
    # one ok attempt at OK in the representative and in P1's job; P3's job was not sent, so the mean is P1's alone
    assert (s["mean_usd"], s["representative_spend_usd"], s["stage1_spend_usd"], s["n"]) == pytest.approx(
        (OK, OK, OK, 2), abs=1e-9)
    assert plan["slice_usd"] == s["available_usd"] == pytest.approx(1.50 - 2 * OK, abs=1e-9)

    monkeypatch.setattr(plans, "categories", _no_categories)
    for edit, code in ((lambda p: p["instances"].pop(), "instances_not_the_rule's"),
                       (lambda p: p["sizing"].update(n=1), "sizing_mismatch"),
                       (_shrunk_estimates, "sizing_mismatch"),
                       (lambda p: p.update(slice_usd=p["slice_usd"] - 0.01), "slice_not_the_rule's")):
        p = copy.deepcopy(plan)
        edit(p)
        assert code in plans.validate_spec_plan(p, src.root, SPLIT_SHA)

    # fewer by the N rule (floor lowered to 1): the sub-budget leaves room for the first stage-2 job's projection
    # (1.5 x the mean $ x its estimate / the mean estimate) and not for both
    first, second = (1.5 * OK * e / s["mean_est"] for e in s["stage2_ests"])
    monkeypatch.setattr(plans, "N2_FLOOR", 1)
    monkeypatch.setattr(plans, "SUB_BUDGET_USD", 2 * OK + first + second / 2)
    monkeypatch.setattr(plans, "categories", lambda root, rescore: dict(CATS))
    assert commands.plan_stage2(out_root=tmp_path / "cut", src=src)["plans"]["energy-spec-stage2"]["problems"] == []
    cut = json.loads((tmp_path / "cut" / plans.plan_file("energy-spec-stage2")).read_text())
    assert ([i["label"] for i in cut["instances"]], cut["sizing"]["n"]) == ([plan["instances"][0]["label"]], 1)
