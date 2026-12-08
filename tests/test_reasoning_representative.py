"""The reasoning-effort comparison's effort rule on the probe records, its populations and representative plans, their
validator and their runs on a fake transport, on an invented root."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest

from tariff_compiler import cli, holdout
from tariff_compiler.bench.plan import DEEPSEEK, GLM
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.compiler.baselines import CappedGuard, ClientSender, SliceGuard
from tariff_compiler.devrun import commands
from tariff_compiler.devrun import frontier_plans as fp
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun import reasoning_plans as rp
from tariff_compiler.devrun import run as run_mod
from tariff_compiler.devrun.plan import QWEN, DevPlan
from tariff_compiler.devrun.run import run_dev
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.llm.client import OpenRouterClient, estimate_prompt_tokens
from tariff_compiler.llm.ledger import Ledger
from tariff_compiler.obs import SpanWriter
from tariff_compiler.retrieval import oracle
from tariff_compiler.retrieval import plans as rplans
from tariff_compiler.retrieval.commands import plan_oracle
from tariff_compiler.runs.preflight import RunRefused
from test_devrun import Spy
from test_oracle import D7, L7, RECORDS, _oracle_run, _oracle_world
from test_retrieval_plans import DOCS, RROWS, Fake, desc

OK = {"ok": True, "problems": [], "reasoning_tokens": 120}


def _failed(*problems: str) -> dict:
    return {"ok": False, "problems": list(problems)}


def _pin(model: str) -> dict:
    """What ``utc probe`` records of the route and prices these plans send at."""
    p = rp.price_of(model)
    return {"pinned_endpoint": p.endpoint, "price_in_per_m": p.listed_prompt_per_m, "price_out_per_m": p.usd_per_m_out}


def _probes(**records: dict | None) -> dict:
    """Probe records by path, keys ``<glm|deepseek|qwen>_<primary|fallback>``; every primary passes by default."""
    ids = {"glm": GLM, "deepseek": DEEPSEEK, "qwen": QWEN}
    out = {rp.probe_file(m, "primary"): _pin(m) | OK for m in rp.MODELS}
    for key, rec in records.items():
        who, variant = key.split("_")
        if rec is None:
            out.pop(rp.probe_file(ids[who], variant), None)
        else:
            out[rp.probe_file(ids[who], variant)] = _pin(ids[who]) | rec
    return out


def _probe_plan() -> dict:
    return rp.build_probe_plan("split-sha")


HIGH = {"reasoning": {"effort": "high"}, "max_tokens": 32768}


# --- the effort rule on the probe records -----------------------------------------------------------------------------

@pytest.mark.parametrize(("model", "probes", "expected"), [
    (GLM, _probes(), ("primary", HIGH)),
    (GLM, _probes(glm_primary=_failed("prompt_tokens_over_estimate:40>31")), ("primary", HIGH)),
    (GLM, _probes(glm_primary=_failed("prompt_tokens_over_estimate:70>31")),
     ("excluded", ("prompt_tokens_over_estimate:70>31",))),
    # GLM has no fallback effort: a refusal at high excludes it
    (GLM, _probes(glm_primary=_failed("call_failed:http_400: no")), ("excluded", ("call_failed:http_400: no",))),
    (DEEPSEEK, _probes(deepseek_primary=_failed("call_failed:http_422: x"), deepseek_fallback=OK),
     ("fallback", {"reasoning": {"effort": "low"}, "max_tokens": 32768})),
    (QWEN, _probes(qwen_primary=_failed("reasoning_required:x"), qwen_fallback=OK),
     ("fallback", {"reasoning": {"effort": "medium"}, "max_tokens": 32768})),
    # an outage is no reason to fall back; the fallback record is not read
    (DEEPSEEK, _probes(deepseek_primary=_failed("call_failed:http_500: x")),
     ("excluded", ("call_failed:http_500: x",))),
    (DEEPSEEK, _probes(deepseek_primary=_failed("call_failed:http_400: a"),
                       deepseek_fallback=_failed("call_failed:http_400: b")),
     ("excluded", ("call_failed:http_400: a", "call_failed:http_400: b"))),
])
def test_the_effort_rule_on_the_probe_records(model, probes, expected) -> None:
    c = rp.choose(_probe_plan(), probes)[model]
    if expected[0] == "excluded":
        assert (c.variant, c.settings, c.excluded) == (None, None, expected[1])
    else:
        assert (c.variant, c.settings, c.model_id) == (*expected, model)
        assert c.labels == {"reasoning_label": f"reasoning effort {expected[1]['reasoning']['effort']}, "
                                               "max_tokens 32768", "temperature_label": "temperature 0"}


@pytest.mark.parametrize(("probes", "refusal"), [
    (_probes(glm_primary=None), f"probe_missing:{GLM}"),
    # the fallback probe the rule calls for is still owed
    (_probes(deepseek_primary=_failed("call_failed:http_422: x")), f"probe_missing:{DEEPSEEK}"),
    (_probes(qwen_primary=OK | {"pinned_endpoint": "alibaba/us-east-1"}), f"probe_stale:{QWEN}"),
    (_probes(glm_primary=OK | {"price_in_per_m": 0.0356}), f"probe_stale:{GLM}"),  # the roster's, not the plans'
    (_probes(glm_primary=_failed("missing:provider"), deepseek_primary=_failed("route:served_by=X"),
             qwen_primary=_failed("call_failed:http_500: x")), "no_model_passed"),
])
def test_choosing_refuses_a_missing_or_stale_probe_or_no_passing_model(probes, refusal) -> None:
    with pytest.raises(RunRefused) as e:
        rp.choose(_probe_plan(), probes)
    assert e.value.reason == refusal


def test_a_model_the_listing_leaves_out_is_excluded_with_its_codes(monkeypatch) -> None:
    monkeypatch.setitem(rp.LISTING, QWEN, rp.LISTING[QWEN] | {"endpoint_lists_reasoning": False})
    c = rp.choose(_probe_plan(), _probes(qwen_primary=None))
    assert (c[QWEN].variant, c[QWEN].excluded) == (None, ("endpoint_lists_no_reasoning",))
    assert c[GLM].variant == c[DEEPSEEK].variant == "primary"


# --- populations ------------------------------------------------------------------------------------------------------

def _sha(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _holdout(root, utilities=("2",)) -> None:
    (root / holdout.HOLDOUT_FILE).write_text(json.dumps({"version": holdout.VERSION,
                                                         "holdout_utilities": list(utilities)}))


def test_the_populations_leave_out_the_holdout_and_give_the_frontier_representatives(tmp_path) -> None:
    """Short tune S1..S5 (1,000 to 5,000 tokens) and holdout S8, S9 (8,000, 9,000): with the holdout the median
    would be 4,000 and pick S4; without it, 3,000 picks S3."""
    root = tmp_path
    (root / "prereg").mkdir()
    short = [{"label": f"S{i}", "eiaid": 1, "approx_tokens": 1000 * i} for i in range(1, 6)]
    held = [{"label": f"S{i}", "eiaid": 2, "approx_tokens": 1000 * i} for i in (8, 9)]
    long = [{"label": "G1", "eiaid": 1, "approx_tokens": 30_000}]
    for path, instances in ((rp.ENTRY_PLAN["whole_document", "short"], [*short, *held]),
                            (rp.ENTRY_PLAN["whole_document", "long"], long),
                            (rp.ENTRY_PLAN["bm25_k5", "long"], long)):
        (root / path).write_text(json.dumps({"instances": instances}))
    _holdout(root)
    (root / rp.PROBE_PLAN).write_text(json.dumps({"probes": []}))
    src = rp.load_sources(root, "split")
    assert [i["label"] for i in src.populations["short"]] == ["S1", "S2", "S3", "S4", "S5"]
    assert fp.representative([*short, *held])["label"] == "S4"
    assert rp.representatives(src) == {"short": fp.representative(short), "long": long[0]}
    assert rp.representatives(src)["short"]["label"] == "S3"


# --- the representative plans on an invented world --------------------------------------------------------------------
#
# The oracle diagnostic's world (tests/test_oracle.py): L1 short tune (d1), L2 short holdout; L4 and L7 long tune
# (d4, D7), L6 long holdout. The baselines plan (L1, L2) stands in for the committed whole-document short entries, a
# long-document plan of the same build on L4, L6, L7 for the long ones, and the retrieval-default plan (BM25 k = 5)
# for the BM25 entries. Each population's representative is the only or the median instance.

NAMES = [rp.rep_name(m, g) for m, g in rp.CELLS]


def _long_plan(root, base: dict) -> dict:
    template = prompt_mod.load_template(root / plan_mod.PROMPT_PATH)
    rows = [r for r in [*RROWS, L7] if r["label"] in ("L4", "L6", "L7")]
    instances = [{"label": r["label"], "eiaid": r["eiaid"], "doc_sha256": r["doc_sha256"],
                  "complexity": r["complexity"], "approx_tokens": r["approx_tokens"], "n_pages": r["n_pages"],
                  "prompt_tokens_est": plan_mod.first_prompt_est(template, r, desc(r))}
                 for r in sorted(rows, key=lambda r: plan_mod.sha_order(r["label"]))]
    return base | {"name": "long", "run_dir": "runs/long-dev", "instances": instances}


def _world(tmp_path, probes: dict | None = None, **listing):
    """The invented root with every committed file the writer reads, and its sources. ``listing``: per model key,
    fields of its listing changed before the probe plan is written."""
    osrc, _ = _oracle_world(tmp_path)
    root, split = osrc.root, osrc.bench.split["sha256"]
    k_scores = {k: {"correct": int(k == 5), "n": 1, "status": "completed", "plan_sha256": "p"} for k in (3, 5, 10)}
    bm25 = rplans.build_default_plans(osrc, k_scores)["default"]
    for path, plan in ((rp.ENTRY_PLAN["whole_document", "short"], osrc.baselines_plan),
                       (rp.ENTRY_PLAN["whole_document", "long"], _long_plan(root, dict(osrc.baselines_plan))),
                       (rp.ENTRY_PLAN["bm25_k5", "long"], bm25)):
        (root / path).write_text(json.dumps(plan, indent=2) + "\n")
    _holdout(root)
    saved = {m: rp.LISTING[m] for m in rp.MODELS}
    try:
        for key, fields in listing.items():
            m = {"glm": GLM, "deepseek": DEEPSEEK, "qwen": QWEN}[key]
            rp.LISTING[m] = rp.LISTING[m] | fields
        (root / rp.PROBE_PLAN).write_text(json.dumps(rp.build_probe_plan(split, root), indent=2) + "\n")
    finally:
        rp.LISTING.update(saved)
    for path, rec in (_probes() if probes is None else probes).items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(json.dumps(rec))
    return osrc, rp.load_sources(root, split)


def _written(src) -> dict[str, dict]:
    return {n: json.loads((src.root / rp.plan_file(n)).read_text()) for n in NAMES
            if (src.root / rp.plan_file(n)).exists()}


def test_the_representative_plans_are_one_cell_each_and_pass_the_validator(tmp_path) -> None:
    _, src = _world(tmp_path)
    reps = {g: r["label"] for g, r in rp.representatives(src).items()}
    assert reps["short"] == "L1" and reps["long"] in ("L4", "L7")  # L2 and L6 are holdout
    commands.plan_reasoning_representative(src)
    plans = _written(src)
    assert list(plans) == NAMES  # GLM long, DeepSeek long, Qwen short, GLM short, DeepSeek short, Qwen long
    entries = {p: {i["label"]: i for i in json.loads((src.root / p).read_text())["instances"]}
               for p in rp.ENTRY_PLAN.values()}
    bm25 = json.loads((src.root / rp.ENTRY_PLAN["bm25_k5", "long"]).read_text())
    for (m, g), (name, p) in zip(rp.CELLS, plans.items(), strict=True):
        assert rp.validate_reasoning_plan(p, src.root, src.split_sha256) == [], name
        assert p["run_dir"] == f"runs/{name}" and [i["label"] for i in p["instances"]] == [reps[g]]
        assert p["calls_per_instance"] == [{"model": m, "sample_index": 0, "temperature": 0.0}]
        assert p["models"] == {m: HIGH}
        assert p["per_instance_cap_usd"] == oracle.cap_of(oracle.job_worsts(p, rp.price_of))
        assert p["price_overrides"] == rp.override_block() and "oracle" not in p
        whole = rp.CONDITION[m, g] == "whole_document"
        source = rp.ENTRY_PLAN["whole_document" if whole else "bm25_k5", g]
        assert p["instances"] == [entries[source][reps[g]]] and p["reasoning_effort"]["entries_from"] == source
        assert ("retrieval" not in p) if whole else (p["retrieval"] == bm25["retrieval"])
        assert (p["reasoning_effort"]["step"], p["reasoning_effort"]["model"], p["reasoning_effort"]["group"]) == \
            ("representative", m, g)
    assert plans[rp.rep_name(QWEN, "short")]["price_overrides"][QWEN]["route"] == \
        {"order": ["alibaba"], "allow_fallbacks": False}
    # the worst case is priced at the plans' own prices (GLM at 0.0399 in), not the roster's
    glm = plans[rp.rep_name(GLM, "long")]
    est = glm["instances"][0]["prompt_tokens_est"]
    assert glm["worst_case_usd"][GLM] == pytest.approx(
        rp.OVERRIDES[GLM].compile_worst_usd(est, 32768, 1101, 1), abs=1e-6)
    assert glm["worst_case_usd"][GLM] > rp.price_for(GLM).compile_worst_usd(est, 32768, 1101, 1)
    # a second write rewrites nothing
    commands.plan_reasoning_representative(src)
    assert _written(src) == plans


def test_a_model_its_probe_excludes_or_a_cell_its_context_leaves_out_gets_no_plan(tmp_path) -> None:
    _, src = _world(tmp_path / "a", _probes(qwen_primary=_failed("missing:provider")))
    commands.plan_reasoning_representative(src)
    plans = _written(src)
    assert list(plans) == [rp.rep_name(m, g) for m, g in rp.CELLS if m != QWEN]
    assert all(p["reasoning_effort"]["excluded"] == {QWEN: ["missing:provider"]} for p in plans.values())
    assert all(rp.validate_reasoning_plan(p, src.root, src.split_sha256) == [] for p in plans.values())

    need = rp.context_need(GLM, "long", src.root)
    _, src = _world(tmp_path / "b", glm={"context_length": need - 1})
    assert src.probe_plan["cell_exclusions"] == {GLM: {"long": "context_below_need"}}
    commands.plan_reasoning_representative(src)
    plans = _written(src)
    assert list(plans) == NAMES[1:]
    assert all(p["reasoning_effort"]["cell_exclusions"] == {GLM: {"long": "context_below_need"}}
               for p in plans.values())


def _client(tmp_path, transport, ledger, prices) -> OpenRouterClient:
    return OpenRouterClient(ledger=ledger, cache=ResponseCache(tmp_path / "cache.sqlite"),
                            spans=SpanWriter(tmp_path / "spans.jsonl"), transport=transport, prices=prices)


def _ledger(tmp_path) -> Ledger:
    led = Ledger(tmp_path / "ledger.sqlite")
    led.set_budget(rp.EXPERIMENT, rp.SUB_BUDGET_USD)
    return led


@pytest.mark.parametrize("cell", [(GLM, "long"), (DEEPSEEK, "long"), (QWEN, "short")])
def test_a_written_representative_plan_runs_to_completion_on_the_fake_transport(tmp_path, cell) -> None:
    osrc, src = _world(tmp_path / "w")
    commands.plan_reasoning_representative(src)
    plan = _written(src)[rp.rep_name(*cell)]
    t, led = Fake(), _ledger(tmp_path)
    deps = _oracle_run(tmp_path, osrc, plan, t, led)
    deps.client = _client(tmp_path, t, led, rp.plan_prices(plan))  # what ``dev-run --plan`` builds for this plan
    out = run_dev(deps, workers=1, validate=commands.plan_validator(plan))
    assert (out["jobs"], out["complete"]) == (1, True)
    assert json.loads((tmp_path / "run" / "run_marker.json").read_text())["status"] == "completed"
    assert len(t.calls) == 2  # attempt 0 and the schema retry
    for body in t.calls:
        assert (body["model"], body["reasoning"], body["max_tokens"], body["temperature"]) == \
            (cell[0], {"effort": "high"}, 32768, 0.0)
        assert body["provider"] == rp.price_of(cell[0]).route()
    first = t.calls[0]["messages"][1]["content"]
    sent = [line for line in first.splitlines() if line.startswith("[page ")]
    inst = plan["instances"][0]
    doc = (DOCS | {"d7": D7})[inst["doc_sha256"]]
    if rp.CONDITION[cell] == "whole_document":
        assert all(page in first for page in doc)
    else:
        assert sent == [f"[page {n}]" for n in inst["pages_sent"]] and len(sent) < len(doc)
    if cell[0] == QWEN:
        assert t.calls[0]["provider"] == {"order": ["alibaba"], "allow_fallbacks": False}
    # the runner's job worst case: $0 once the cache holds the job on the plan's route; else B2 at the plan's prices
    dp = DevPlan.from_json(plan)
    template = prompt_mod.load_template(src.root / plan_mod.PROMPT_PATH)
    job = (dp.instances[0], dp.calls[0], t.calls[0]["messages"], 0)
    assert run_mod.job_worst(deps.client, deps.meta_of, dp, template, job) == 0.0
    fresh = _client(tmp_path / "fresh", t, led, rp.plan_prices(plan))
    est = estimate_prompt_tokens(t.calls[0]["messages"])
    assert run_mod.job_worst(fresh, deps.meta_of, dp, template, job) == \
        rp.price_of(cell[0]).compile_worst_usd(est, 32768, dp.retry_overhead, 1)


def test_a_call_is_held_against_the_per_instance_cap_at_the_plans_own_prices(tmp_path) -> None:
    _, src = _world(tmp_path / "w")
    commands.plan_reasoning_representative(src)
    plan = _written(src)[rp.rep_name(QWEN, "short")]
    settings = plan["models"][QWEN]
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u " * 5000}]
    est = estimate_prompt_tokens(messages)
    roster = rp.price_for(QWEN).worst_case_usd(est, settings["max_tokens"])
    table = rp.price_of(QWEN).worst_case_usd(est, settings["max_tokens"])
    assert roster < table
    t, led = Fake(), _ledger(tmp_path)
    send = ClientSender(_client(tmp_path, t, led, rp.plan_prices(plan)), rp.EXPERIMENT, QWEN, settings, 0.0, 0,
                        CappedGuard((roster + table) / 2, SliceGuard(plan["slice_usd"])))
    got = send(messages, 0)
    assert (got.status, got.error.split(":")[0]) == ("refused", "InstanceCapExceeded") and t.calls == []


def test_dev_run_builds_its_client_at_the_plans_own_prices(tmp_path, monkeypatch) -> None:
    _, src = _world(tmp_path)
    commands.plan_reasoning_representative(src)
    path = src.root / rp.plan_file(rp.rep_name(QWEN, "short"))
    seen = []
    monkeypatch.setattr(commands.paths, "ROOT", src.root)
    monkeypatch.setattr("tariff_compiler.llm.client.default_client",
                        lambda spans=None, prices=None: seen.append(prices) or object())
    commands._run_deps(path, tmp_path / "run", None, tmp_path / "spans.jsonl")
    assert seen == [rp.OVERRIDES]
    plan = json.loads(path.read_text())
    plan["price_overrides"][QWEN]["usd_per_m_in"] = 0.15
    path.write_text(json.dumps(plan))
    with pytest.raises(RunRefused) as e:
        commands._run_deps(path, tmp_path / "run", None, tmp_path / "spans.jsonl")
    assert e.value.reason == "price_overrides_not_the_rule's" and len(seen) == 1


# --- the validator ----------------------------------------------------------------------------------------------------

def _reprice(p: dict) -> None:
    """Recompute the plan's money from its own instances and calls, so a change shows only its own code."""
    p["worst_case_usd"] = plan_mod.worst_by_model(p["instances"], [c["model"] for c in p["calls_per_instance"]],
                                                  p["models"], p["prompt"]["retry_overhead_tokens_est"], rp.price_of)
    p["slice_usd"] = plan_mod.ceil_cents(p["worst_case_usd"]["total"])
    p["per_instance_cap_usd"] = oracle.cap_of(oracle.job_worsts(p, rp.price_of))


def _settings(model: str, settings: dict):
    def edit(p: dict, src) -> None:
        p["models"] = {model: settings}
        _reprice(p)
    return edit


def _swap_holdout(p: dict, src) -> None:
    """The group's holdout instance in place of the representative, its own entry copied whole."""
    g = p["reasoning_effort"]["group"]
    by = src.entries(p["reasoning_effort"]["model"], g)
    held = next(lab for lab in by if lab not in src.labels(g) and lab in {"L2", "L6"})
    p["instances"] = [by[held]]
    _reprice(p)


def _edit_probe_plan(p: dict, src) -> None:
    path = src.root / rp.PROBE_PLAN
    path.write_text(path.read_text().replace('"sub_budget_usd": 0.7', '"sub_budget_usd": 0.70'))


def _with_cell_excluded(p: dict, src) -> None:
    """GLM long in the probe plan's cell exclusions (as a smaller listed context would put it), the block's copy and
    its sha256 brought along, the plan otherwise unchanged."""
    path = src.root / rp.PROBE_PLAN
    probe_plan = json.loads(path.read_text())
    probe_plan["cell_exclusions"] = {GLM: {"long": "context_below_need"}}
    path.write_text(json.dumps(probe_plan, indent=2) + "\n")
    p["reasoning_effort"]["probe_plan_sha256"] = rp._sha256_file(path)
    p["reasoning_effort"]["cell_exclusions"] = copy.deepcopy(probe_plan["cell_exclusions"])


def _second_call(p: dict, src) -> None:
    p["calls_per_instance"].append({"model": DEEPSEEK, "sample_index": 0, "temperature": 0.0})
    p["models"][DEEPSEEK] = HIGH
    _reprice(p)


def _entry_changed(p: dict, src) -> None:
    p["instances"][0]["prompt_tokens_est"] += 1
    _reprice(p)


def _retrieval_toggled(p: dict, src) -> None:
    if "retrieval" in p:
        del p["retrieval"]
    else:
        p["retrieval"] = copy.deepcopy(src.entry_plans[rp.ENTRY_PLAN["bm25_k5", "long"]]["retrieval"])


EDITS = {
    "glm_medium": (lambda p, s: _settings(GLM, {"reasoning": {"effort": "medium"}, "max_tokens": 32768})(p, s),
                   f"model_settings_not_the_rule's:{GLM}"),
    "max_tokens_16384": (lambda p, s: _settings(GLM, {"reasoning": {"effort": "high"}, "max_tokens": 16384})(p, s),
                         f"model_settings_not_the_rule's:{GLM}"),
    "temperature_null": (lambda p, s: p["calls_per_instance"][0].update(temperature=None),
                         "calls_not_sample_0_at_temperature_0"),
    "retrieval_toggled": (_retrieval_toggled, "retrieval_settings_changed"),
    "entry_changed": (_entry_changed, "instance_entry_changed"),
    "holdout_swapped_in": (_swap_holdout, "instance_not_in_population"),
    "oracle_flag": (lambda p, s: p.update(oracle=True), "oracle_flag_mismatch"),
    "rule_edited": (lambda p, s: p.update(effort_rule=p["effort_rule"] + " "), "rules_changed"),
    "probe_plan_edited": (_edit_probe_plan, "probe_plan_changed"),
    "cap_changed": (lambda p, s: p.update(per_instance_cap_usd=p["per_instance_cap_usd"] + 0.0001),
                    "per_instance_cap_mismatch"),
    "second_call": (_second_call, "step_changed"),
    "price_table_edited": (lambda p, s: p["price_overrides"][GLM].update(usd_per_m_in=0.0356),
                           "price_overrides_not_the_rule's"),
    "not_the_representative": (lambda p, s: p["reasoning_effort"]["representative"]["long"].update(population_n=9),
                               "not_the_representative_instances"),
    "excluded_edited": (lambda p, s: p["reasoning_effort"].update(excluded={QWEN: ["x"]}), "settings_not_the_rule's"),
    "cached_jobs_not_free": (lambda p, s: p.update(cached_jobs_free=False), "rules_changed"),
    "shrink_order_set": (lambda p, s: p.update(shrink_order=[GLM]), "rules_changed"),
}


# what an edit also trips, besides its own code
ALSO = {"glm_medium": {"settings_not_the_rule's"}, "max_tokens_16384": {"settings_not_the_rule's"},
        "holdout_swapped_in": {"not_the_representative_instances"}, "shrink_order_set": {"shrink_order_invalid"},
        "second_call": {"settings_not_the_rule's", "worst_case_over_slice_after_shrink"}}


@pytest.mark.parametrize("cell", [(GLM, "long"), (DEEPSEEK, "long")])
@pytest.mark.parametrize("edit", list(EDITS))
def test_the_validator_refuses_a_hand_edited_plan(tmp_path, cell, edit) -> None:
    _, src = _world(tmp_path)
    commands.plan_reasoning_representative(src)
    plan = copy.deepcopy(_written(src)[rp.rep_name(*cell)])
    fn, code = EDITS[edit]
    if cell[0] == DEEPSEEK and edit in ("glm_medium", "max_tokens_16384"):
        fn = _settings(DEEPSEEK, {"reasoning": {"effort": "medium" if edit == "glm_medium" else "high"},
                                  "max_tokens": 32768 if edit == "glm_medium" else 16384})
        code = f"model_settings_not_the_rule's:{DEEPSEEK}"
    fn(plan, src)
    got = rp.validate_reasoning_plan(plan, src.root, src.split_sha256)
    assert code in got and set(got) - {code} <= ALSO.get(edit, set())


def test_the_validator_refuses_a_setting_the_probe_records_do_not_give(tmp_path) -> None:
    _, src = _world(tmp_path)
    commands.plan_reasoning_representative(src)
    plans = _written(src)
    # DeepSeek at its fallback effort while its primary probe passed: allowed settings, not the rule's choice
    p = copy.deepcopy(plans[rp.rep_name(DEEPSEEK, "long")])
    _settings(DEEPSEEK, rp.high(DEEPSEEK, "fallback"))(p, src)
    assert rp.validate_reasoning_plan(p, src.root, src.split_sha256) == ["settings_not_the_rule's"]
    # a frontier model in its place
    p = copy.deepcopy(plans[rp.rep_name(GLM, "short")])
    p["calls_per_instance"][0]["model"] = fp.SOL
    p["models"] = {fp.SOL: HIGH}
    assert f"model_not_in_this_comparison:{fp.SOL}" in rp.validate_reasoning_plan(p, src.root, src.split_sha256)
    # GLM long written, then the probe plan's context leaves GLM long out
    p = copy.deepcopy(plans[rp.rep_name(GLM, "long")])
    _with_cell_excluded(p, src)
    assert rp.validate_reasoning_plan(p, src.root, src.split_sha256) == ["cell_excluded"]


def test_each_plan_runs_only_under_its_own_comparisons_validator(tmp_path) -> None:
    osrc, src = _world(tmp_path)
    plan_oracle(osrc, Spy(RECORDS.__getitem__))  # the frontier validator's populations
    (src.root / fp.PROBE_PLAN).write_text(json.dumps(fp.build_probe_plan(src.split_sha256)))
    commands.plan_reasoning_representative(src)
    p = _written(src)[rp.rep_name(DEEPSEEK, "long")]
    assert commands.plan_validator(p) is rp.validate_reasoning_plan
    assert fp.validate_frontier_plan(p, src.root, src.split_sha256) != []
    assert plan_mod.validate_baseline_plan(p, src.root, src.split_sha256) != []
    # a frontier representative plan is not this comparison's
    frontier = copy.deepcopy(p) | {"name": "frontier-rep-bm25-gpt", "run_dir": "runs/frontier-rep-bm25-gpt",
                                   "frontier": p["reasoning_effort"]}
    del frontier["reasoning_effort"]
    assert commands.plan_validator(frontier) is fp.validate_frontier_plan
    assert "step_changed" in rp.validate_reasoning_plan(frontier, src.root, src.split_sha256)


def test_the_command_refuses_before_any_probe_record(tmp_path, monkeypatch, capsys) -> None:
    _, src = _world(tmp_path, probes={})
    with pytest.raises(RunRefused) as e:
        commands.plan_reasoning_representative(src)
    assert e.value.reason == f"probe_missing:{GLM}"
    monkeypatch.setattr(commands.paths, "ROOT", src.root)
    monkeypatch.setattr(commands.wiring, "pinned_bench",
                        lambda: type("B", (), {"split": {"sha256": src.split_sha256}})())
    with pytest.raises(SystemExit) as ex:
        cli.main(["plan-reasoning-representative"])
    assert ex.value.code == 2 and json.loads(capsys.readouterr().err)["refused"] == f"probe_missing:{GLM}"
    assert _written(src) == {}
