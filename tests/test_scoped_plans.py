"""Scoped-worker plans: the price table their calls are sent and reserved at, the page source, job worst cases,
the free control job and the plan validator."""

from __future__ import annotations

import copy
import json
import shutil

import pytest

from tariff_compiler import holdout, paths
from tariff_compiler.bench.plan import GLM
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.compiler.baselines import Attempt
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun import reasoning_plans as rp
from tariff_compiler.llm.client import CHAT_URL, request_material
from tariff_compiler.retrieval import oracle
from tariff_compiler.scoped import job, plans


def test_a_scoped_plan_sends_glm_at_the_effort_high_table_only_when_it_records_it_unchanged() -> None:
    plan = {"name": "scoped-rep-typed", "experiment": "scoped_workers", "price_overrides": rp.override_block()}
    glm = rp.plan_prices(plan)[GLM]
    # the effort-high route and price, not the roster's lower GLM input price
    assert (glm.endpoint, glm.usd_per_m_in, glm.usd_per_m_out) == ("relace/fp4", 0.0399, 0.0815)
    changed = {**plan["price_overrides"], GLM: {**plan["price_overrides"][GLM], "usd_per_m_in": 0.0356}}
    with pytest.raises(rp.RunRefused) as e:
        rp.plan_prices(plan | {"price_overrides": changed})
    assert e.value.reason == "price_overrides_not_the_rule's"


# --- page source, worst cases, the free control job and the validator on an invented root ---------------------------
#
# Rows: S1 short, two pages, skipped by the locator (whole document); S2 short, four pages, located [2, 3]; G1 long,
# six pages, the locator failed and the compiler got the fallback pages [1, 3, 5]; K1 a holdout utility's short
# instance (utility 2). The comparator plans hold S1, S2 (short) and G1 (long); their representatives are S1 and G1.

def _rec(reason: str, pages: list[int], locate_usd: tuple[float, ...] = ()) -> dict:
    attempts = [{"kind": "locate", "usd": u} for u in locate_usd] + [{"kind": "compile", "usd": 0.002}]
    return {"outcome": {"located": {"reason": reason, "pages": pages}, "attempts": attempts}}


@pytest.mark.parametrize(("record", "n_pages", "expected"), [
    (_rec("located", [2, 3]), 4, ([2, 3], "located")),
    (_rec("located", [1, 2, 3]), 3, ([1, 2, 3], "whole_document")),
    (_rec("locate_skipped:short_document", [1, 2]), 2, ([1, 2], "whole_document")),
    (_rec("locate_failed:max_steps", [1, 3, 5]), 6, ([1, 3, 5], "bm25_fallback")),
])
def test_the_page_source_is_the_pages_the_existing_workers_compiler_was_given(record, n_pages, expected) -> None:
    assert plans.page_source(record, n_pages) == expected


def test_a_missing_record_or_page_list_refuses_and_only_locate_steps_count_as_locator_cost() -> None:
    for record in (None, {"outcome": {}}, _rec("locate_failed:max_steps", [])):
        with pytest.raises(rp.RunRefused) as e:
            plans.page_source(record, 6)
        assert e.value.reason == "page_source_missing"
    assert plans.locator_usd(_rec("located", [2], (0.001, 0.0005))) == pytest.approx(0.0015, abs=1e-12)
    assert plans.locator_usd(_rec("locate_skipped:short_document", [1])) == 0


def test_job_worst_cases_at_the_effort_high_table() -> None:
    # cw = (10000 x 0.0399 + 32768 x 0.0815) / 1e6 + ((10000 + 2 x 32768 + 1000) x 0.0399 + 32768 x 0.0815) / 1e6
    cw = 0.003069592 + 0.0057243784
    entry = {"est_bound": 10000, "planner_est": 10000, "prompt_tokens_est": 10000, "free": False}
    got = {arm: plans.job_worst(arm, entry, 1000, 1000) for arm in plans.ARMS}
    assert got == pytest.approx({"typed": cw, "fixed": 0.0351758816, "model": 8 * cw, "control": cw}, abs=1e-12)
    assert oracle.cap_of([got["fixed"], 0.01]) == 0.0352
    assert plans.job_worst("control", entry | {"free": True}, 1000, 1000) == 0.0
    assert plans.job_worst("control", entry | {"free": True}, 1000, 1000, free_at_zero=False) == pytest.approx(cw)


DOCS = {"d1": ["Schedule R. Customer charge $10.00", "Energy 10.0 cents per kWh. " * 400],  # S1 outweighs G1's pages
        "d2": ["Index", "Schedule G seasons", "Schedule G prices", "Appendix"],
        "d3": [f"Rate book page {n}" for n in range(1, 7)],
        "d4": ["Schedule H. Energy 9.0 cents per kWh"]}
ROWS = {r["label"]: r for r in [
    {"label": "S1", "eiaid": 1, "doc_sha256": "d1", "complexity": "flat", "approx_tokens": 30, "n_pages": 2,
     "utility": "Synthetic Light", "sector": "Residential", "name": "Schedule R"},
    {"label": "S2", "eiaid": 1, "doc_sha256": "d2", "complexity": "TOU", "approx_tokens": 60, "n_pages": 4,
     "utility": "Synthetic Light", "sector": "Commercial", "name": "Schedule G"},
    {"label": "G1", "eiaid": 1, "doc_sha256": "d3", "complexity": "TOU", "approx_tokens": 25_000, "n_pages": 6,
     "utility": "Synthetic Light", "sector": "Residential", "name": "Schedule seven"},
    {"label": "K1", "eiaid": 2, "doc_sha256": "d4", "complexity": "flat", "approx_tokens": 20, "n_pages": 1,
     "utility": "Synthetic Power", "sector": "Residential", "name": "Schedule H"}]}
RECORDS = {"S1": _rec("locate_skipped:short_document", [1, 2]), "S2": _rec("located", [2, 3], (0.001,)),
           "G1": _rec("locate_failed:max_steps", [1, 3, 5], (0.002,)), "K1": _rec("locate_skipped:short_document", [1])}
SPLIT_SHA = "S" * 64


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
    ids = ("label", "eiaid", "doc_sha256", "complexity", "approx_tokens", "n_pages")
    rep = {"short": {"label": "S1"}, "long": {"label": "G1"}}
    for g, labels in (("short", ["S1", "S2"]), ("long", ["G1"])):
        comparator = {"instances": [{k: ROWS[lab][k] for k in ids} for lab in labels], "models": {GLM: rp.high(GLM)},
                      "price_overrides": rp.override_block(), "reasoning_effort": {"representative": rep}}
        (root / plans.COMPARATOR[g]).write_text(json.dumps(comparator))
    for label, record in RECORDS.items():
        d = root / plans.WORKERS_RUN["tune"] / "calls" / label
        d.mkdir(parents=True)
        (d / plans.WORKERS_RECORD).write_text(json.dumps(record))
    return plans.load_sources(root, SPLIT_SHA, ROWS, DOCS.__getitem__, _desc)


def test_a_control_job_is_free_only_on_the_comparators_own_whole_document_request(tmp_path) -> None:
    assert plans.is_free([1, 2], 2, "S1", {"S1"})
    assert not plans.is_free([1], 2, "S1", {"S1"}) and not plans.is_free([1, 2], 2, "S1", {"S2"})
    src = _world(tmp_path)
    control = plans.build_representative_plans(src)[plans.rep_name("control")]
    g1, s1 = control["instances"]
    assert (g1["label"], g1["free"], s1["label"], s1["free"]) == ("G1", False, "S1", True)
    assert control["worst_case_usd"]["total"] == pytest.approx(g1["worst_usd"]["control"], abs=1e-9)  # S1 adds 0
    assert s1["worst_usd"]["control"] == 0
    # its calls are still held against the cap before the cache answers, so the cap covers its B2 worst case
    ro_ir = control["prompt"]["retry_overhead_tokens_est"]
    held = plans.job_worst("control", s1, 0, ro_ir, free_at_zero=False)
    assert held > g1["worst_usd"]["control"] and control["per_instance_cap_usd"] == oracle.cap_of([held])

    # the control's request on S1 is the committed comparator's whole-document request, key for key
    sent: list = []

    def capture(messages, k):
        sent.append(messages)
        return Attempt(k, "failed")

    templates = job.Templates(src.scoped_template, src.ir_template)
    job.run_job("control", job.Material("S1", DOCS["d1"], _desc(ROWS["S1"]), None), s1["pages"], capture, templates)
    committed = json.loads((paths.ROOT / plans.COMPARATOR["short"]).read_text())

    def key(messages, models, overrides) -> str:
        s = models[GLM]
        return request_material(CHAT_URL, GLM, messages, max_tokens=s["max_tokens"], temperature=0.0,
                                sample_index=0, reasoning=s["reasoning"], route=overrides[GLM]["route"])[1]

    whole = prompt_mod.build_messages(src.ir_template, _desc(ROWS["S1"]), DOCS["d1"])
    assert key(sent[0], control["models"], control["price_overrides"]) == \
        key(whole, committed["models"], committed["price_overrides"])


def _reprice(p: dict) -> None:
    ro_s, ro_ir = p["scoped"]["prompt"]["retry_overhead_tokens_est"], p["prompt"]["retry_overhead_tokens_est"]
    for i in p["instances"]:
        i["worst_usd"] = {a: plans.job_worst(a, i, ro_s, ro_ir) for a in plans.ARMS}
    arm = p["scoped"]["arm"]
    p["worst_case_usd"] = {"total": round(sum(i["worst_usd"][arm] for i in p["instances"]), 9)}
    p["per_instance_cap_usd"] = oracle.cap_of(
        [plans.job_worst(arm, i, ro_s, ro_ir, free_at_zero=False) for i in p["instances"]])
    p["slice_usd"] = min(plan_mod.ceil_cents(p["worst_case_usd"]["total"]), 1.50)


def _holdout_in(p: dict, src: plans.Sources) -> None:
    p["instances"][1] = plans.entries(src, ["K1"], plans.WORKERS_RUN["tune"])[0]
    _reprice(p)


def _bound_raised(p: dict, src: plans.Sources) -> None:
    p["instances"][0]["est_bound"] += 1


EDITS = {  # edit -> (its code, what it may also trip)
    "slice": (lambda p, s: p.update(slice_usd=p["slice_usd"] + 0.01), "slice_not_the_rule's", set()),
    "oracle": (lambda p, s: p.update(oracle=True), "oracle_plan", set()),
    "pages": (lambda p, s: p["instances"][0].update(pages=[1, 3]), "page_source_changed", set()),
    "settings": (lambda p, s: p["models"][GLM].update(max_tokens=16384), "model_settings_not_pinned", set()),
    "rules": (lambda p, s: p["rules"].update(scope_rule=p["rules"]["scope_rule"] + " "), "rules_changed", set()),
    "order": (lambda p, s: p["instances"].reverse(), "instances_not_the_rule's", set()),
    "holdout": (_holdout_in, "holdout_side_wrong", {"instances_not_the_rule's"}),
    "bound": (_bound_raised, "worst_case_mismatch", set()),
}


@pytest.mark.parametrize("arm", plans.ARMS)
def test_the_representative_plans_pass_their_validator_and_it_refuses_a_hand_edited_plan(tmp_path, arm) -> None:
    src = _world(tmp_path)
    written = plans.build_representative_plans(src)
    assert list(written) == [f"scoped-rep-{a}" for a in plans.ARMS]
    plan = written[plans.rep_name(arm)]
    assert plans.validate_scoped_plan(plan, src.root, SPLIT_SHA) == []
    assert [(i["label"], i["pages"], i["page_source"]) for i in plan["instances"]] == \
        [("G1", [1, 3, 5], "bm25_fallback"), ("S1", [1, 2], "whole_document")]
    assert plan["page_source"] == {"whole_document": 1, "located": 0, "bm25_fallback": 1}
    for name, (edit, code, also) in EDITS.items():
        p = copy.deepcopy(plan)
        edit(p, src)
        got = plans.validate_scoped_plan(p, src.root, SPLIT_SHA)
        assert code in got and set(got) - {code} <= also, (name, got)
