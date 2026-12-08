"""The frontier-model plans: the probe plan and the pre-stated rules it carries, the settings rule on the probe
records, the representative plans, their validator and their runs on a fake transport."""

from __future__ import annotations

import hashlib
import inspect
import json

import pytest

from tariff_compiler.bench.plan import GLM, MODEL_SETTINGS
from tariff_compiler.devrun import commands
from tariff_compiler.devrun import frontier_plans as fp
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun.run import run_dev
from tariff_compiler.llm import ledger as ledger_mod
from tariff_compiler.llm import models
from tariff_compiler.llm.client import OpenRouterClient
from tariff_compiler.llm.ledger import Ledger
from tariff_compiler.retrieval import oracle
from tariff_compiler.retrieval import plans as rplans
from tariff_compiler.retrieval.commands import plan_oracle
from tariff_compiler.runs import preflight
from tariff_compiler.runs.preflight import RunRefused
from test_oracle import VALUE_L1, VALUE_L7, _oracle_run, _oracle_world
from test_retrieval_plans import Fake

SOL, GEMINI = "openai/gpt-6.2-sol", "google/gemini-4-neon"
OFF = {"enabled": False}
LOW = {"effort": "low"}


def _price(model: str, mandatory: bool = False) -> models.ModelPrice:
    return models.ModelPrice(model, "Vendor", "frontier", "ep", "Provider", 2.0, 10.0, reasoning_mandatory=mandatory)


def _entries(plan: dict, model: str) -> list[tuple]:
    return [(e["variant"], e["reasoning"], e["max_tokens"], e["temperature"], e["out"])
            for e in plan["probes"] if e["model"] == model]


def test_probe_plan_entries_follow_the_temperature_settings_and_batch_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = fp.build_probe_plan("split-sha")
    assert [e["model"] for e in plan["probes"]] == [SOL, SOL, GEMINI, GEMINI]
    assert _entries(plan, SOL) == [
        ("primary", OFF, 256, None, "runs/frontier-probes/openai-gpt-6.2-sol-primary.json"),
        ("fallback", LOW, 1024, None, "runs/frontier-probes/openai-gpt-6.2-sol-fallback.json")]
    assert _entries(plan, GEMINI) == [
        ("primary", OFF, 256, 0.0, "runs/frontier-probes/google-gemini-4-neon-primary.json"),
        ("fallback", LOW, 1024, 0.0, "runs/frontier-probes/google-gemini-4-neon-fallback.json")]
    assert plan["split_sha256"] == "split-sha" and plan["experiment"] == "frontier_models"
    assert all(plan[k] == v for k, v in fp.RULES.items())

    # Gemini's listing marks reasoning mandatory and Sol's :batch id is on the roster.
    monkeypatch.setitem(models.ROSTER, GEMINI, _price(GEMINI, mandatory=True))
    monkeypatch.setitem(models.ROSTER, SOL + ":batch", _price(SOL + ":batch"))
    plan = fp.build_probe_plan("split-sha")
    assert _entries(plan, GEMINI) == [
        ("primary", LOW, 1024, 0.0, "runs/frontier-probes/google-gemini-4-neon-primary.json")]
    assert plan["settings"][GEMINI]["primary"] == {"reasoning": LOW, "max_tokens": 8192}
    assert _entries(plan, SOL + ":batch") == [
        ("primary", OFF, 256, None, "runs/frontier-probes/openai-gpt-6.2-sol-batch-primary.json"),
        ("fallback", LOW, 1024, None, "runs/frontier-probes/openai-gpt-6.2-sol-batch-fallback.json")]
    assert plan["settings"][SOL]["batch_id"] == SOL + ":batch" and plan["settings"][GEMINI]["batch_id"] is None
    assert not any(e["model"] == GEMINI + ":batch" for e in plan["probes"])


def test_batch_latency_limit_is_a_fifth_of_the_runners_deadline() -> None:
    default = inspect.signature(OpenRouterClient.__init__).parameters["timeout"].default
    assert default == fp.RUNNER_DEADLINE_S
    assert default / 5 == fp.BATCH_LATENCY_LIMIT_S


@pytest.mark.parametrize(("out", "passes"), [
    ({"ok": True, "problems": []}, True),
    ({"ok": False, "problems": ["prompt_tokens_over_estimate:63>31"]}, True),  # 32 over: the slack
    ({"ok": False, "problems": ["prompt_tokens_over_estimate:64>31"]}, False),
    ({"ok": False, "problems": ["prompt_tokens_over_estimate:40>31", "route:served_by=X"]}, False),
    ({"ok": False, "problems": ["call_failed:http_400: bad"]}, False),
])
def test_probe_passes_on_ok_or_an_estimate_overrun_within_the_slack(out: dict, passes: bool) -> None:
    assert fp.probe_passes(out) is passes


# --- the settings and batch rules on the probe records ----------------------------------------------------------------

OK = {"ok": True, "problems": [], "reasoning_tokens": 0, "latency_s": 2.0}


def _failed(*problems: str) -> dict:
    return {"ok": False, "problems": list(problems)}


def _probes(**records: dict | None) -> dict:
    """Probe records by path: keys ``<sol|gemini|solbatch>_<primary|fallback>``; Gemini's primary passes by default."""
    ids = {"sol": SOL, "gemini": GEMINI, "solbatch": SOL + ":batch"}
    out = {fp.probe_file(GEMINI, "primary"): OK}
    for key, rec in records.items():
        who, variant = key.split("_")
        if rec is None:
            out.pop(fp.probe_file(ids[who], variant), None)
        else:
            out[fp.probe_file(ids[who], variant)] = rec
    return out


def _probe_plan(batch: bool = False) -> dict:
    plan = fp.build_probe_plan("split-sha")
    if batch:
        plan["settings"][SOL]["batch_id"] = SOL + ":batch"
    return plan


FORCED = {"reasoning": LOW, "max_tokens": 8192}


@pytest.mark.parametrize(("probes", "expected"), [
    (_probes(sol_primary=OK), ("primary", fp.PRIMARY, SOL)),
    (_probes(sol_primary=OK | {"reasoning_tokens": 12}, sol_fallback=OK), ("fallback", FORCED, SOL)),
    (_probes(sol_primary=_failed("call_failed:http_400: reasoning cannot be disabled"), sol_fallback=OK),
     ("fallback", FORCED, SOL)),
    (_probes(sol_primary=_failed("reasoning_required:x"), sol_fallback=OK), ("fallback", FORCED, SOL)),
    (_probes(sol_primary=_failed("route:served_by=X"), sol_fallback=OK), ("excluded", ("route:served_by=X",))),
    (_probes(sol_primary=_failed("prompt_tokens_over_estimate:40>31")), ("primary", fp.PRIMARY, SOL)),
    (_probes(sol_primary=_failed("prompt_tokens_over_estimate:70>31"), sol_fallback=OK),
     ("excluded", ("prompt_tokens_over_estimate:70>31",))),
    (_probes(sol_primary=OK | {"reasoning_tokens": 12}, sol_fallback=_failed("call_failed:http_500: x")),
     ("excluded", ("call_failed:http_500: x",))),
])
def test_the_settings_rule_on_the_probe_records(probes: dict, expected: tuple) -> None:
    sol = fp.choose_models(_probe_plan(), probes)[SOL]
    if expected[0] == "excluded":
        assert (sol.variant, sol.settings, sol.excluded) == (None, None, expected[1])
    else:
        assert (sol.variant, sol.settings, sol.model_id) == expected
    assert sol.temperature is None and sol.labels["temperature_label"] == "provider default temperature"


@pytest.mark.parametrize(("batch_probe", "model_id"), [
    (OK | {"latency_s": 59.9}, SOL + ":batch"),
    (OK | {"latency_s": 60.0}, SOL + ":batch"),
    (OK | {"latency_s": 60.1}, SOL),
    (_failed("call_failed:transport:ReadTimeout"), SOL),
    (None, SOL),
])
def test_the_batch_rule_takes_the_batch_id_only_when_its_probe_passes_within_60_s(batch_probe, model_id) -> None:
    sol = fp.choose_models(_probe_plan(batch=True), _probes(sol_primary=OK, solbatch_primary=batch_probe))[SOL]
    assert (sol.model_id, sol.base, sol.settings) == (model_id, SOL, fp.PRIMARY)
    # the batch probe is the one at the settings the model runs: a primary-variant batch probe does not serve a
    # model that runs its fallback
    forced_sol = fp.choose_models(_probe_plan(batch=True), _probes(
        sol_primary=OK | {"reasoning_tokens": 3}, sol_fallback=OK, solbatch_primary=batch_probe))[SOL]
    assert forced_sol.model_id == SOL


@pytest.mark.parametrize(("probes", "refusal"), [
    (_probes(sol_primary=None), f"probe_missing:{SOL}"),
    (_probes(sol_primary=OK, gemini_primary=None), f"probe_missing:{GEMINI}"),
    (_probes(sol_primary=OK | {"reasoning_tokens": 5}), f"probe_missing:{SOL}"),  # the fallback probe is owed
    (_probes(sol_primary=_failed("route:served_by=X"), gemini_primary=_failed("missing:provider")),
     "no_frontier_model_passed"),
])
def test_choosing_models_refuses_a_missing_probe_or_no_passing_model(probes, refusal) -> None:
    with pytest.raises(RunRefused) as e:
        fp.choose_models(_probe_plan(), probes)
    assert e.value.reason == refusal


def test_a_mandatory_reasoning_model_runs_its_forced_settings_from_its_one_probe(monkeypatch) -> None:
    monkeypatch.setitem(models.ROSTER, GEMINI, _price(GEMINI, mandatory=True))
    probes = _probes(sol_primary=OK, gemini_primary=OK | {"reasoning_tokens": 40})
    g = fp.choose_models(fp.build_probe_plan("s"), probes)
    assert (g[GEMINI].variant, g[GEMINI].settings) == ("primary", FORCED)
    assert g[GEMINI].labels == {"reasoning_label": "reasoning effort low, max_tokens 8192",
                                "temperature_label": "temperature 0"}


# --- the representative rule ------------------------------------------------------------------------------------------


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def test_the_representative_is_closest_to_the_median_with_ties_to_the_smallest_sha256() -> None:
    short = [{"label": lab, "approx_tokens": n} for lab, n in
             (("s1", 5000), ("s2", 9000), ("s3", 12000), ("s4", 12000), ("s5", 18000))]
    assert fp.representative(short)["label"] == min(("s3", "s4"), key=_sha)  # median 12000, two at it
    long = [{"label": lab, "approx_tokens": n} for lab, n in
            (("l1", 21000), ("l2", 24000), ("l3", 26000), ("l4", 40000))]
    assert fp.representative(long)["label"] == min(("l2", "l3"), key=_sha)  # median 25000: 24000 and 26000 tie
    assert fp.representative(long[:3])["label"] == "l2"  # median 24000, whatever the hashes
    # the median, not the mean (27): a skewed population
    skewed = [{"label": f"m{i}", "approx_tokens": n} for i, n in enumerate((0, 10, 12, 13, 100))]
    assert fp.representative(skewed)["label"] == "m2"
    # an even population ties its two middle values; here the smaller sha256 is the lower one (e2)
    even = [{"label": f"e{i}", "approx_tokens": n} for i, n in enumerate((10, 20, 30, 40), 1)]
    assert fp.representative(even)["label"] == min(("e2", "e3"), key=_sha) == "e2"


# --- the representative plans on an invented world --------------------------------------------------------------------
#
# The oracle diagnostic's world (tests/test_oracle.py): its long population is L7 (value pages 3 and 8 of the 10-page
# D7), its short population L1 (value pages 1 and 2 of d1). The retrieval-default plan (BM25 k = 5) covers every dev
# instance passing the dev check. One instance per population, so each is its group's representative.

LISTS = {"L1": VALUE_L1, "L7": VALUE_L7}


@pytest.fixture
def roster(monkeypatch: pytest.MonkeyPatch) -> None:
    """The two frontier models on the roster at their listed prices ($2 / $10 and $3 / $15 per 1M tokens), served
    by the fake transport's provider."""
    for m, (pin, pout) in ((SOL, (2.0, 10.0)), (GEMINI, (3.0, 15.0))):
        monkeypatch.setitem(models.ROSTER, m, models.ModelPrice(m, "Vendor", "frontier", "ep", "Relace", pin, pout))
    monkeypatch.setattr(ledger_mod, "ALLOWED_MODELS", frozenset(models.ROSTER))
REP_NAMES = ["frontier-rep-bm25-gpt", "frontier-rep-bm25-gemini", "frontier-rep-oracle-gpt",
             "frontier-rep-oracle-gemini"]


def _world(tmp_path, probes: dict | None = None):
    """The invented root with every committed input the frontier writer reads, and its sources."""
    osrc, records = _oracle_world(tmp_path)
    plan_oracle(osrc, records)
    root, split = osrc.root, osrc.bench.split["sha256"]
    k_scores = {k: {"correct": int(k == 5), "n": 1, "status": "completed", "plan_sha256": "p"} for k in (3, 5, 10)}
    (root / fp.BM25_PLAN).write_text(json.dumps(rplans.build_default_plans(osrc, k_scores)["default"], indent=2) + "\n")
    (root / fp.PROBE_PLAN).write_text(json.dumps(fp.build_probe_plan(split), indent=2) + "\n")
    for path, rec in (_probes(sol_primary=OK) if probes is None else probes).items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(json.dumps(rec))
    return osrc, fp.load_sources(root, split)


def _written(src) -> dict[str, dict]:
    return {n: json.loads((src.root / fp.plan_file(n)).read_text()) for n in REP_NAMES
            if (src.root / fp.plan_file(n)).exists()}


def test_the_representative_plans_are_one_model_each_and_pass_the_validator(tmp_path, roster) -> None:
    _, src = _world(tmp_path)
    commands.plan_frontier_representative(src)
    plans = _written(src)
    assert list(plans) == REP_NAMES
    bm25 = {i["label"]: i for i in src.bm25_plan["instances"]}
    for name, p in plans.items():
        assert fp.validate_frontier_plan(p, src.root, src.split_sha256) == []
        assert p["run_dir"] == f"runs/{name}" and len(p["calls_per_instance"]) == 1
        assert [i["label"] for i in p["instances"]] == sorted(["L1", "L7"], key=_sha)
        model = p["calls_per_instance"][0]["model"]
        assert model == (SOL if name.endswith("gpt") else GEMINI) and list(p["models"]) == [model]
        assert p["calls_per_instance"][0]["temperature"] == (None if model == SOL else 0.0)
        assert p["per_instance_cap_usd"] == oracle.cap_of(oracle.job_worsts(p))
        if "bm25" in name:
            assert p["instances"] == [bm25[i["label"]] for i in p["instances"]] and "oracle" not in p
        else:
            assert p["oracle"] is True and all("pages_sent" not in i for i in p["instances"])
            text = (src.root / p["pages_file"]).read_text()
            assert json.loads(text) == LISTS and _sha(text) == p["pages_sha256"]
            assert p["pages_file"] == f"data/work/oracle-pages/{name}.json"
            assert "oracle-pages" not in json.dumps(p["instances"]) and "[3, 8]" not in json.dumps(p)
            # the oracle diagnostic's own validator refuses a frontier plan
            assert "step_changed" in oracle.validate_oracle_plan(p, src.root, src.split_sha256)
    # a second run rewrites nothing; with Gemini excluded by its probe only Sol's two plans are written
    commands.plan_frontier_representative(src)
    assert _written(src) == plans
    _, src2 = _world(tmp_path / "x", _probes(sol_primary=OK, gemini_primary=_failed("missing:provider")))
    commands.plan_frontier_representative(src2)
    sol_only = _written(src2)
    assert list(sol_only) == ["frontier-rep-bm25-gpt", "frontier-rep-oracle-gpt"]
    assert sol_only["frontier-rep-bm25-gpt"]["frontier"]["excluded"] == {GEMINI: ["missing:provider"]}


def _frontier_ledger(tmp_path):
    led = Ledger(tmp_path / "ledger.sqlite")
    led.set_budget(fp.EXPERIMENT, fp.SUB_BUDGET_USD)
    return led


@pytest.mark.parametrize("name", ["frontier-rep-bm25-gpt", "frontier-rep-oracle-gemini"])
def test_a_written_representative_plan_runs_to_completion_on_the_fake_transport(tmp_path, roster, name) -> None:
    osrc, src = _world(tmp_path / "w")
    commands.plan_frontier_representative(src)
    plan = _written(src)[name]
    t = Fake()
    out = run_dev(_oracle_run(tmp_path, osrc, plan, t, _frontier_ledger(tmp_path)), workers=1,
                  validate=commands.plan_validator(plan), oracle=preflight.is_oracle(plan))
    assert (out["jobs"], out["complete"]) == (2, True)
    marker = json.loads((tmp_path / "run" / "run_marker.json").read_text())
    assert marker["status"] == "completed"
    firsts = [c for c in t.calls if len(c["messages"]) == 2]  # B1: the first attempt of each job
    assert len(firsts) == 2 and all(c["model"] == plan["calls_per_instance"][0]["model"] for c in t.calls)
    assert all(("temperature" in c) is (name.endswith("gemini")) for c in t.calls)
    if "oracle" in name:
        sent = sorted([line for line in c["messages"][1]["content"].splitlines() if line.startswith("[page ")]
                      for c in firsts)
        assert sent == sorted([["[page 1]", "[page 2]"], ["[page 3]", "[page 8]"]])


def _reprice(p: dict) -> None:
    """Recompute the plan's money from its own instances and calls, so a change shows only its own code."""
    p["worst_case_usd"] = plan_mod.worst_by_model(p["instances"], [c["model"] for c in p["calls_per_instance"]],
                                                  p["models"], p["prompt"]["retry_overhead_tokens_est"])
    p["slice_usd"] = plan_mod.ceil_cents(p["worst_case_usd"]["total"])
    p["per_instance_cap_usd"] = oracle.cap_of(oracle.job_worsts(p))


def _set_model(p: dict, model: str, settings: dict, temperature: float | None) -> None:
    p["calls_per_instance"] = [{"model": model, "sample_index": 0, "temperature": temperature}]
    p["models"] = {model: settings}
    _reprice(p)


def _add_instance(p: dict, src) -> None:
    p["instances"] = sorted([*p["instances"], next(i for i in src.bm25_plan["instances"] if i["label"] == "L4")],
                            key=lambda i: _sha(i["label"]))
    _reprice(p)


def _add_gemini_call(p: dict) -> None:
    p["calls_per_instance"].append({"model": GEMINI, "sample_index": 0, "temperature": 0.0})
    p["models"][GEMINI] = dict(fp.PRIMARY)
    _reprice(p)


def _set_max_tokens(p: dict, n: int) -> None:
    (s,) = p["models"].values()
    s["max_tokens"] = n
    _reprice(p)


BM25_SOL, ORACLE_GEMINI = "frontier-rep-bm25-gpt", "frontier-rep-oracle-gemini"


@pytest.mark.parametrize(("name", "change", "problems"), [
    (BM25_SOL, lambda p, s: p["calls_per_instance"][0].update(temperature=0.0),
     ["calls_not_sample_0_at_pinned_temperature"]),
    (ORACLE_GEMINI, lambda p, s: p["calls_per_instance"][0].update(temperature=None),
     ["calls_not_sample_0_at_pinned_temperature"]),
    # no temperature key: not the same as Sol's null (sent as none)
    (BM25_SOL, lambda p, s: p["calls_per_instance"][0].pop("temperature"),
     ["calls_not_sample_0_at_pinned_temperature"]),
    (BM25_SOL, lambda p, s: _set_model(p, GLM, dict(MODEL_SETTINGS[GLM]), None),
     [f"model_not_frontier:{GLM}", "calls_not_sample_0_at_pinned_temperature", "step_changed",
      "settings_not_the_rule's"]),
    (BM25_SOL, lambda p, s: _set_max_tokens(p, 2048),
     [f"model_settings_not_frontier:{SOL}", "settings_not_the_rule's"]),
    (BM25_SOL, lambda p, s: _set_max_tokens(p, 8192), ["settings_not_the_rule's"]),  # a frontier setting, not Sol's
    (BM25_SOL, lambda p, s: p["instances"][0].update(pages_sent=[1]), ["instance_entry_changed"]),
    (BM25_SOL, lambda p, s: p["retrieval"].update(k=10), ["retrieval_settings_changed"]),
    (BM25_SOL, lambda p, s: p.update(oracle=True), ["oracle_flag_mismatch"]),
    (ORACLE_GEMINI, lambda p, s: p.pop("oracle"), ["oracle_flag_mismatch"]),
    (ORACLE_GEMINI, lambda p, s: p["instances"][0].update(pages_sent=[1]),
     ["instance_entry_changed", "pages_sent_in_plan"]),
    (ORACLE_GEMINI, lambda p, s: (s.root / p["pages_file"]).write_text('{"L1": [1], "L7": [3, 8]}\n'),
     ["pages_sent_changed"]),
    # re-pinned pages that are not the oracle diagnostic's value pages
    (ORACLE_GEMINI, lambda p, s: _repin(p, s, {"L1": [1, 2], "L7": [3, 9]}), ["pages_sent_changed"]),
    (BM25_SOL, lambda p, s: p.update(per_instance_cap_usd=round(p["per_instance_cap_usd"] + 0.0001, 4)),
     ["per_instance_cap_mismatch"]),
    (BM25_SOL, lambda p, s: p.update(sizing_rule=p["sizing_rule"].replace("1.5 ×", "1.2 ×")), ["rules_changed"]),
    (BM25_SOL, lambda p, s: p.update(cached_jobs_free=False), ["rules_changed"]),
    (BM25_SOL, lambda p, s: p.update(slice_usd=0.01), ["worst_case_over_slice_after_shrink"]),
    (BM25_SOL, lambda p, s: p.update(shrink_order=[SOL]), ["shrink_order_invalid", "rules_changed"]),
    # L4 is a long tune instance with no answer page: outside the population too
    (BM25_SOL, _add_instance, ["instance_not_in_population", "not_the_representative_instances"]),
    (BM25_SOL, lambda p, s: p["frontier"]["representative"]["long"].update(population_n=2),
     ["not_the_representative_instances"]),
    (ORACLE_GEMINI, lambda p, s: (s.root / fp.PROBE_PLAN).write_text((s.root / fp.PROBE_PLAN).read_text() + "\n"),
     ["probe_plan_changed"]),
    (BM25_SOL, lambda p, s: _add_gemini_call(p), ["step_changed", "settings_not_the_rule's"]),
    (BM25_SOL, lambda p, s: p.update(run_dir="runs/frontier-rep-bm25-gemini"), ["step_changed"]),
    (BM25_SOL, lambda p, s: p["frontier"].update(step="subset"), ["step_changed"]),
    # a subset plan is not yet one this validator passes
    (BM25_SOL, lambda p, s: (p.update(name="frontier-bm25-gpt", run_dir="runs/frontier-bm25-gpt"),
                             p["frontier"].update(step="subset")), ["step_changed"]),
    (BM25_SOL, lambda p, s: p["frontier"].update(excluded={GEMINI: ["x"]}), ["settings_not_the_rule's"]),
])
def test_the_frontier_validator_catches_changes(tmp_path, roster, name, change, problems) -> None:
    _, src = _world(tmp_path)
    commands.plan_frontier_representative(src)
    p = _written(src)[name]
    change(p, src)
    assert fp.validate_frontier_plan(p, src.root, src.split_sha256) == problems


def _repin(p: dict, src, lists: dict) -> None:
    text = oracle.pages_text(lists)
    (src.root / p["pages_file"]).write_text(text)
    p["pages_sha256"] = oracle.sha256_text(text)


def test_the_validator_rechecks_the_settings_against_the_probe_records(tmp_path, roster) -> None:
    _, src = _world(tmp_path)
    commands.plan_frontier_representative(src)
    p = _written(src)[BM25_SOL]
    # Sol's primary probe record now reports reasoning tokens: the rule would run its fallback (owed: not on disk)
    path = src.root / fp.probe_file(SOL, "primary")
    path.write_text(json.dumps(OK | {"reasoning_tokens": 9}))
    assert fp.validate_frontier_plan(p, src.root, src.split_sha256) == ["settings_not_the_rule's"]
