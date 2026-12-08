"""The frontier-model plans: the probe plan and the pre-stated rules it carries, the settings rule on the probe
records, the representative plans, their validator and their runs on a fake transport."""

from __future__ import annotations

import hashlib
import inspect
import json

import pytest

from tariff_compiler import cli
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
from tariff_compiler.runs import preflight, records
from tariff_compiler.runs.preflight import RunRefused
from test_oracle import VALUE_L1, VALUE_L7, _oracle_run, _oracle_world
from test_retrieval_plans import Fake

SOL, GEMINI = "openai/gpt-6.2-sol", "google/gemini-4-neon"
OFF = {"enabled": False}
LOW = {"effort": "low"}


def _price(model: str, mandatory: bool = False) -> models.ModelPrice:
    return models.ModelPrice(model, "Vendor", "frontier", "ep", "Provider", 2.0, 10.0, reasoning_mandatory=mandatory)


@pytest.fixture(autouse=True)
def _on_roster(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both frontier models on the roster, standard ids only, reasoning not mandatory."""
    for m in (SOL, GEMINI):
        monkeypatch.setitem(models.ROSTER, m, _price(m))
        if m + ":batch" in models.ROSTER:
            monkeypatch.delitem(models.ROSTER, m + ":batch")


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


def test_the_probe_plan_is_refused_for_a_model_off_the_roster(monkeypatch: pytest.MonkeyPatch, tmp_path,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.delitem(models.ROSTER, GEMINI)
    with pytest.raises(RunRefused) as e:
        fp.build_probe_plan("split-sha")
    assert e.value.reason == f"model_not_on_roster:{GEMINI}"
    # the command prints the refusal, exits 2 and writes nothing
    monkeypatch.setattr(commands.paths, "ROOT", tmp_path)
    monkeypatch.setattr(commands.wiring, "pinned_bench", lambda: type("B", (), {"split": {"sha256": "s"}})())
    with pytest.raises(SystemExit) as ex:
        cli.main(["plan-frontier-probes"])
    assert ex.value.code == 2
    assert json.loads(capsys.readouterr().err)["refused"] == f"model_not_on_roster:{GEMINI}"
    assert not (tmp_path / fp.PROBE_PLAN).exists()


def test_temperature_and_forced_effort_follow_the_saved_listing() -> None:
    """The temperature rule and the settings rule's lowest effort, applied to the saved listing of each model."""
    listing = json.loads((commands.paths.ROOT / "prereg" / "openrouter_prices.json").read_text())["models"]
    order = ("minimal", "low", "medium", "high", "xhigh", "max")
    for m in fp.MODELS:
        listed = listing[m]["reasoning"].get("supported_efforts") or []
        assert fp.FORCED_EFFORT[m] == next((e for e in order if e in listed), "low"), m
        assert fp.TEMPERATURE[m] == (0.0 if "temperature" in listing[m]["supported_parameters"] else None), m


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
    # a representative plan renamed as a subset plan has no sizing to re-derive
    (BM25_SOL, lambda p, s: (p.update(name="frontier-bm25-gpt", run_dir="runs/frontier-bm25-gpt"),
                             p["frontier"].update(step="subset")), ["sizing_mismatch"]),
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


# --- measured cost, the sizing rule and the subset plans --------------------------------------------------------------

BM, VP = "bm25_k5", "value_pages"
CELLS = {(SOL, BM): (0.010, 0.020), (SOL, VP): (0.008, 0.012), (GEMINI, BM): (0.015, 0.030),
         (GEMINI, VP): (0.012, 0.018)}


def test_the_sizing_rule_by_hand() -> None:
    # every cell at N = 30 (18 short, 12 long) costs 2.655; N = 31 costs 2.7225
    s = fp.size(CELLS, 2.70)
    assert [d["drops"] for d in s["sets"]] == [[], [[GEMINI, VP]], [[GEMINI, VP], [SOL, VP]]]
    assert (s["sets"][0]["n"], s["anecdotal"]) == (30, False)
    assert s["chosen"] == {SOL: {BM: 30, VP: 30}, GEMINI: {BM: 30, VP: 30}}
    assert s["sized_usd"] == {SOL: {BM: 0.63, VP: 0.432}, GEMINI: {BM: 0.945, VP: 0.648}}
    assert [x["name"] for x in s["sequence"]] == ["frontier-bm25-gpt", "frontier-bm25-gemini", "frontier-oracle-gpt",
                                                  "frontier-oracle-gemini"]
    # every cell reaches 17 (< 20); without Gemini's value pages 22 (14 short, 8 long: 1.437; N = 23 costs 1.53)
    s = fp.size(CELLS, 1.50)
    assert [d["n"] for d in s["sets"][:2]] == [17, 22]
    assert (s["chosen"], s["anecdotal"]) == ({SOL: {BM: 22, VP: 22}, GEMINI: {BM: 22}}, False)
    # 12 without Gemini's value pages (< 20); BM25 only 15 (9 short, 6 long: 0.7875; N = 16 costs 0.825), at least 10
    s = fp.size(CELLS, 0.80)
    assert [d["n"] for d in s["sets"][1:]] == [12, 15]
    assert (s["chosen"], s["anecdotal"]) == ({SOL: {BM: 15}, GEMINI: {BM: 15}}, False)
    # BM25 only reaches 7 (< 10): Sol at N = 10 (0.21), Gemini the largest N from 5 in the 0.19 left: 6 (0.18; N = 7
    # costs 0.2025)
    s = fp.size(CELLS, 0.40)
    assert s["sets"][-1]["n"] == 7
    assert (s["chosen"], s["sized_usd"], s["anecdotal"]) == (
        {SOL: {BM: 10}, GEMINI: {BM: 6}}, {SOL: {BM: 0.21}, GEMINI: {BM: 0.18}}, True)
    with pytest.raises(RunRefused) as e:
        fp.size(CELLS, 0.20)  # Sol at N = 10 costs 0.21
    assert e.value.reason == "subset_unaffordable"
    # removals of absent cells are skipped and a set already listed is not listed again
    bm25 = {k: v for k, v in CELLS.items() if k[1] == BM}
    assert [d["drops"] for d in fp.size(bm25, 0.80)["sets"]] == [[]]
    # Sol at N = 10 leaves 0.09: Gemini fits N = 3 (0.09) but none from 5 (0.1575), so it is not run
    assert fp.size(CELLS, 0.30)["chosen"] == {SOL: {BM: 10}}
    # equality at each boundary: every cell at N = 20 costs exactly 1.77 (N = 21 costs 1.8375), so 20 is reached
    s = fp.size(CELLS, 1.77)
    assert (s["sets"][0]["n"], s["chosen"], s["anecdotal"]) == (
        20, {SOL: {BM: 20, VP: 20}, GEMINI: {BM: 20, VP: 20}}, False)
    # BM25 only at N = 10 costs exactly 0.525 (N = 11 costs 0.5625): the last set at the floor, not anecdotal
    s = fp.size(CELLS, 0.525)
    assert ([d["n"] for d in s["sets"]], s["chosen"], s["anecdotal"]) == ([6, 7, 10], {SOL: {BM: 10}, GEMINI: {BM: 10}},
                                                                          False)
    # Sol at N = 10 costs exactly 0.21: it fits, nothing is left for Gemini
    s = fp.size(CELLS, 0.21)
    assert (s["chosen"], s["anecdotal"]) == ({SOL: {BM: 10}}, True)
    # only Gemini has cells: the fallback is its largest N from 5; none from 5 fits 0.15 (N = 4 costs 0.1125)
    s = fp.size({(GEMINI, BM): CELLS[(GEMINI, BM)]}, 0.19)
    assert (s["chosen"], s["anecdotal"]) == ({GEMINI: {BM: 6}}, True)
    with pytest.raises(RunRefused) as e:
        fp.size({(GEMINI, BM): CELLS[(GEMINI, BM)]}, 0.15)
    assert e.value.reason == "subset_unaffordable"


def test_a_jobs_measured_cost_by_hand() -> None:
    sol = models.ModelPrice(SOL, "OpenAI", "frontier", "ep", "P", 2.0, 10.0)
    at_4096 = {"models": {SOL: {"max_tokens": 4096}, SOL + ":batch": {"max_tokens": 4096}}}
    a0 = {"index": 0, "status": "ok", "prompt_tokens": 8000, "completion_tokens": 4096, "finish_reason": "length",
          "charged_usd": 0.057}  # list 0.05696
    a1 = {"index": 1, "status": "ok", "prompt_tokens": 12000, "completion_tokens": 2000, "finish_reason": "stop",
          "charged_usd": 0.044}  # list 0.044

    def usd(attempts: list, model: str = SOL, plan: dict = at_4096, cap_rule: bool = False) -> float:
        return fp.job_usd({"model": model, "attempts": attempts}, plan, sol, cap_rule=cap_rule, failed_worst=0.5)

    assert usd([a0, a1]) == pytest.approx(0.101)
    assert usd([a0, a1], cap_rule=True) == pytest.approx(0.14196)  # + (8192 - 4096) x $10 / 1M
    assert usd([a0, a1], plan={"models": {SOL: {"max_tokens": 8192}}}, cap_rule=True) == pytest.approx(0.101)
    assert usd([a0 | {"charged_usd": 0.01}]) == pytest.approx(0.05696)  # the list $ when the charge is below it
    # under the batch switch a :batch record is priced at the standard id's list $, its charge ignored
    assert usd([a0, a1], model=SOL + ":batch") == pytest.approx(0.10096)
    assert usd([a0, {"index": 1, "status": "failed", "error": "http_503: x"}]) == 0.5
    assert usd([a0, {"index": 1, "status": "refused", "error": "InstanceCapExceeded: x"}]) == pytest.approx(0.557)


# The representative runs as call records: unless a test edits a job, each job is one ok attempt of 100 prompt and
# 50 completion tokens charged at its list $ (GPT 6.2 Sol 0.0007, Gemini 4 Neon 0.00105), served by the pinned
# provider. The probes charged $0.001 (Sol) and $0.002 (Gemini).

BM25_GEMINI, ORACLE_SOL = "frontier-rep-bm25-gemini", "frontier-rep-oracle-gpt"
PAID_PROBES = _probes(sol_primary=OK | {"charged_usd": 0.001}, gemini_primary=OK | {"charged_usd": 0.002})
SUBSET_NAMES = ["frontier-bm25-gpt", "frontier-bm25-gemini", "frontier-oracle-gpt", "frontier-oracle-gemini"]


LISTED = {SOL: (2.0, 10.0), GEMINI: (3.0, 15.0), SOL + ":batch": (1.0, 5.0)}  # $ per 1M tokens in, out


def _att(model: str, index: int = 0, **kw) -> dict:
    prompt, completion = kw.pop("prompt", 100), kw.pop("completion", 50)
    pin, pout = LISTED[model]
    return {"index": index, "status": "ok", "finish_reason": "stop", "cached": False, "prompt_tokens": prompt,
            "prompt_tokens_est": 2000, "completion_tokens": completion, "served_by": "Relace",
            "charged_usd": (prompt * pin + completion * pout) / 1e6} | kw


def _not_ok(status: str, error: str = "", index: int = 1) -> dict:
    return {"index": index, "status": status, "error": error, "served_by": None}


def _rep_world(tmp_path, edits: dict | None = None, probes: dict | None = None):
    """The written representative plans and their runs' records; ``edits``: (plan name, label) -> that job's
    attempts, or None for no record."""
    osrc, src = _world(tmp_path, PAID_PROBES if probes is None else probes)
    commands.plan_frontier_representative(src)
    for name, p in _written(src).items():
        model = p["calls_per_instance"][0]["model"]
        jobs = {i["label"]: (edits or {}).get((name, i["label"]), [_att(model)]) for i in p["instances"]}
        out = src.root / p["run_dir"]
        out.mkdir(parents=True)
        (out / "run_marker.json").write_text(json.dumps({"status": "completed", "plan_sha256": "p"}))
        records.write(out, [{"label": lab, "model": model, "sample_index": 0, "attempts": a}
                            for lab, a in jobs.items() if a is not None], lambda r: "B2")
    return osrc, src


def _b2_worst(prices: tuple[float, float], est: int, ro: int, max_tokens: int) -> float:
    """B2's worst case by hand: the first call, then one retry whose prompt adds the reply (2 estimator tokens per
    reply token) and the retry template; each at max_tokens."""
    pin, pout = prices
    retry_est = est + 2 * max_tokens + ro
    return (est * pin + max_tokens * pout + retry_est * pin + max_tokens * pout) / 1e6


def _hand_worst(src, name: str, label: str, prices: tuple[float, float], max_tokens: int = 4096) -> float:
    p = _written(src)[name]
    est = next(i["prompt_tokens_est"] for i in p["instances"] if i["label"] == label)
    return _b2_worst(prices, est, p["prompt"]["retry_overhead_tokens_est"], max_tokens)


def test_measure_by_hand(tmp_path, roster) -> None:
    # L1 is the short representative, L7 the long one; Sol's short BM25 job had its retry refused by its own cap
    _, src = _rep_world(tmp_path, {(BM25_SOL, "L1"): [_att(SOL), _not_ok("refused", "InstanceCapExceeded: x")]})
    failed = src.root / "runs/frontier-probes/failed"
    failed.mkdir()
    (failed / "a-1.json").write_text(json.dumps({"charged_usd": 0.0005}))
    (failed / "b-1.json").write_text(json.dumps({"charged_usd": None}))
    m = fp.measure(src)
    worst = _hand_worst(src, BM25_SOL, "L1", (2.0, 10.0))
    order = [(SOL, BM), (GEMINI, BM), (SOL, VP), (GEMINI, VP)]
    assert sorted(m.cells) == sorted(order)
    assert [x for k in order for x in m.cells[k]] == pytest.approx(
        [0.0007 + worst, 0.0007, 0.00105, 0.00105, 0.0007, 0.0007, 0.00105, 0.00105])
    assert m.cap_refused_jobs == 1 and m.excluded_after_representative == {}
    assert m.probe_spend_usd == pytest.approx(0.0035)
    assert m.representative_spend_usd == pytest.approx(4 * 0.0007 + 4 * 0.00105)  # the refused call was not sent
    assert m.available_usd == pytest.approx(3.00 - 0.0035 - 0.007)
    assert (m.output_cap_rule, m.batch_switched) == ({SOL: "not_fired", GEMINI: "not_fired"},
                                                     {SOL: False, GEMINI: False})


def test_a_resumed_runs_cached_replies_count_at_their_list_price(tmp_path, roster) -> None:
    # job A finished on the first pass and replayed from the cache on the resume (charged 0, list 0.026); job B got a
    # 404 on the first pass and succeeded live on the resume (charged 0.030)
    _, src = _rep_world(tmp_path, {
        (BM25_SOL, "L1"): [_att(SOL, prompt=8000, completion=1000, cached=True, charged_usd=0.0)],
        (BM25_SOL, "L7"): [_att(SOL, prompt=10000, completion=1000, prompt_tokens_est=10000, charged_usd=0.030)]})
    m = fp.measure(src)
    assert m.excluded_after_representative == {}
    assert m.representative_spend_usd == pytest.approx(0.056 + 2 * 0.0007 + 4 * 0.00105)
    assert m.available_usd == pytest.approx(3.00 - 0.003 - (0.056 + 2 * 0.0007 + 4 * 0.00105))


@pytest.mark.parametrize(("edits", "refusal"), [
    ({(BM25_SOL, "L1"): [_att(SOL), _not_ok("not_sent")]}, "representative_run_incomplete"),
    ({(BM25_SOL, "L1"): [_att(SOL), _not_ok("refused", "SliceExhausted: x")]}, "representative_run_incomplete"),
    ({(ORACLE_SOL, "L7"): None}, "representative_run_incomplete"),  # a job with no record
    ({(ORACLE_GEMINI, "L7"): [_att(GEMINI), _not_ok("failed", "http_402: credits")]},
     "representative_call_unauthorized"),
    ({(BM25_SOL, "L1"): [_att(SOL, prompt=2001)]}, "prompt_tokens_over_estimate"),
    ({(BM25_GEMINI, "L1"): [_att(GEMINI, served_by="Other")]}, "route_changed"),
    # Sol's four calls charged 1.0125 x their list $ in all (one at 1.05 x)
    ({(BM25_SOL, "L7"): [_att(SOL, charged_usd=0.0007 * 1.05)]}, "charged_over_list_price"),
])
def test_measure_refuses_a_broken_representative_run(tmp_path, roster, edits, refusal) -> None:
    _, src = _rep_world(tmp_path, edits)
    with pytest.raises(RunRefused) as e:
        fp.measure(src)
    assert e.value.reason == refusal


def test_measure_refuses_a_missing_plan_or_run(tmp_path, roster) -> None:
    _, src = _rep_world(tmp_path)
    (src.root / "runs" / ORACLE_GEMINI / "run_marker.json").unlink()
    with pytest.raises(RunRefused) as e:
        fp.measure(src)
    assert e.value.reason == "representative_run_missing"
    (src.root / fp.plan_file(ORACLE_GEMINI)).unlink()
    with pytest.raises(RunRefused) as e:
        fp.measure(src)
    assert e.value.reason == "representative_plans_missing"


def test_measure_reads_the_estimate_route_and_charge_only_where_the_rule_does(tmp_path, roster) -> None:
    # a cached reply over its estimate, the pinned provider in other case and spacing, and an outage (no served_by)
    _, src = _rep_world(tmp_path, {
        (BM25_SOL, "L1"): [_att(SOL, prompt=2001, cached=True, charged_usd=0.0)],
        (BM25_GEMINI, "L1"): [_att(GEMINI, served_by="RELACE ")],
        (BM25_GEMINI, "L7"): [_not_ok("failed", "http_503: x", index=0)]})
    m = fp.measure(src)
    assert m.excluded_after_representative == {}
    assert m.cells[(GEMINI, BM)][1] == pytest.approx(_hand_worst(src, BM25_GEMINI, "L7", (3.0, 15.0)))


@pytest.mark.parametrize(("error", "excluded"), [
    ("http_400: bad request", {GEMINI: ["endpoint_rejected_request:http_400"]}),
    ("http_429: rate limited", {}),
    ("http_404:no_usage: code=404 message=No endpoints found", {}),
])
def test_an_endpoint_rejection_leaves_only_that_model_without_cells(tmp_path, roster, error, excluded) -> None:
    _, src = _rep_world(tmp_path, {(ORACLE_GEMINI, "L7"): [_att(GEMINI), _not_ok("failed", error)]})
    m = fp.measure(src)
    gemini_worst = _hand_worst(src, ORACLE_GEMINI, "L7", (3.0, 15.0))
    assert m.excluded_after_representative == excluded
    # a job with a failed attempt is spent at its ok attempts plus its B2 worst case, a left-out model's included
    assert m.representative_spend_usd == pytest.approx(4 * 0.0007 + 4 * 0.00105 + gemini_worst)
    assert [*m.cells[(SOL, BM)], *m.cells[(SOL, VP)]] == pytest.approx([0.0007] * 4)
    if excluded:
        assert not any(base == GEMINI for base, _ in m.cells)
    else:  # still failed after the resume: the job at its B2 worst case
        assert m.cells[(GEMINI, VP)][1] == pytest.approx(gemini_worst)


def _subset_plans(src) -> dict[str, dict]:
    return {n: json.loads((src.root / fp.plan_file(n)).read_text()) for n in SUBSET_NAMES
            if (src.root / fp.plan_file(n)).exists()}


def _max_tokens(plans: dict, key: str) -> set[int]:
    return {s["max_tokens"] for n, p in plans.items() if n.endswith(key) for s in p["models"].values()}


def test_the_output_cap_rule_in_the_subset_plans(tmp_path, roster) -> None:
    _, src = _rep_world(tmp_path, {(BM25_GEMINI, "L1"): [_att(GEMINI, finish_reason="length")]})
    out = commands.plan_frontier_subset(src)
    plans = _subset_plans(src)
    assert out["sizing"]["output_cap_rule"] == {SOL: "not_fired", GEMINI: "fired"}
    assert (_max_tokens(plans, "gemini"), _max_tokens(plans, "gpt")) == ({8192}, {4096})
    # the truncated call's output counted at 8192 tokens
    assert out["sizing"]["cells"][GEMINI][BM]["short_usd"] == pytest.approx(0.00105 + (8192 - 50) * 15 / 1e6)
    assert all(fp.validate_frontier_plan(p, src.root, src.split_sha256) == [] for p in plans.values())
    # a model already at 8192 (its forced settings) keeps 8192
    probes = PAID_PROBES | _probes(sol_primary=OK | {"reasoning_tokens": 3}, sol_fallback=OK)
    _, src = _rep_world(tmp_path / "forced", {(BM25_SOL, "L7"): [_att(SOL, finish_reason="length")]}, probes)
    out = commands.plan_frontier_subset(src)
    plans = _subset_plans(src)
    assert out["sizing"]["output_cap_rule"][SOL] == "fired_already_8192"
    assert _max_tokens(plans, "gpt") == {8192} and out["sizing"]["cells"][SOL][BM]["long_usd"] == pytest.approx(0.0007)
    assert all(fp.validate_frontier_plan(p, src.root, src.split_sha256) == [] for p in plans.values())


@pytest.mark.parametrize(("error", "switched"), [
    ("transport:DeadlineExceeded", True),
    ("transport:ReadTimeout", True),  # a :batch endpoint silent for 30 s
    ("http_500: x", False),
])
def test_the_batch_switch_in_the_subset_plans(tmp_path, roster, monkeypatch, error, switched) -> None:
    batch = SOL + ":batch"  # half price
    monkeypatch.setitem(models.ROSTER, batch, models.ModelPrice(batch, "Vendor", "frontier", "ep", "Relace", 1.0, 5.0))
    monkeypatch.setattr(ledger_mod, "ALLOWED_MODELS", frozenset(models.ROSTER))
    probes = PAID_PROBES | _probes(solbatch_primary=OK)
    _, src = _rep_world(tmp_path, {(BM25_SOL, "L1"): [_att(batch), _not_ok("failed", error)]}, probes)
    assert _written(src)[BM25_SOL]["calls_per_instance"][0]["model"] == batch
    out = commands.plan_frontier_subset(src)
    plans = _subset_plans(src)
    assert out["sizing"]["batch_switched"] == {SOL: switched, GEMINI: False}
    assert {p["calls_per_instance"][0]["model"] for n, p in plans.items() if n.endswith("gpt")} == {
        SOL if switched else batch}
    # the long job's ok attempt at the standard id's list $ (0.0007) when switched, else its own charge (0.00035)
    assert out["sizing"]["cells"][SOL][BM]["long_usd"] == pytest.approx(0.0007 if switched else 0.00035)
    assert all(fp.validate_frontier_plan(p, src.root, src.split_sha256) == [] for p in plans.values())


def test_the_subset_takes_the_first_instances_of_each_population_in_sha256_order(tmp_path) -> None:
    short = [f"s{i}" for i in range(9)]
    long_ = [f"l{i}" for i in range(9)]
    src = fp.FrontierSources(tmp_path, "s", {}, {"instances": [{"label": lab} for lab in long_]},
                             {"instances": [{"label": lab} for lab in short]}, {}, {}, {})
    expected = sorted([*sorted(short, key=_sha)[:3], *sorted(long_, key=_sha)[:2]], key=_sha)  # N = 5: 3 and 2
    assert fp.subset_labels(src, 5) == expected
    assert [fp.n_split(n) for n in (5, 10, 20, 22, 98)] == [(3, 2), (6, 4), (12, 8), (14, 8), (59, 39)]


def _sized_world(tmp_path):
    """Representative runs whose measured cost leaves the subset GPT 6.2 Sol and Gemini 4 Neon on BM25 and Sol on
    value pages: the probes' charges leave $0.10 available, where every cell reaches N = 19 and the set without
    Gemini's value pages N = 27."""
    probes = _probes(sol_primary=OK | {"charged_usd": 2.893}, gemini_primary=OK)
    osrc, src = _rep_world(tmp_path, probes=probes)
    out = commands.plan_frontier_subset(src)
    return osrc, src, out


def test_the_subset_plans_carry_the_sizing_and_pass_the_validator(tmp_path, roster) -> None:
    _, src, out = _sized_world(tmp_path)
    plans = _subset_plans(src)
    assert list(plans) == ["frontier-bm25-gpt", "frontier-bm25-gemini", "frontier-oracle-gpt"]
    sizing = out["sizing"]
    assert (sizing["available_usd"], [s["n"] for s in sizing["sets"][:2]]) == (0.1, [19, 27])
    for name, p in plans.items():
        assert fp.validate_frontier_plan(p, src.root, src.split_sha256) == []
        assert p["slice_usd"] == 0.1 and p["frontier"]["step"] == "subset"
        assert [i["label"] for i in p["instances"]] == sorted(["L1", "L7"], key=_sha)  # 17 short, 10 long asked
        assert p["sizing"]["sized_usd"] == round(1.5 * 27 * (0.00105 if name.endswith("gemini") else 0.0007), 6)


def _bump_cell(p: dict) -> None:
    p["sizing"]["cells"][SOL][BM]["short_usd"] *= 2


def _drop_long(p: dict) -> None:
    p["instances"] = [i for i in p["instances"] if i["label"] == "L1"]
    _reprice(p)
    p["slice_usd"] = 0.1


@pytest.mark.parametrize(("change", "problems"), [
    (_bump_cell, ["sizing_mismatch"]),
    (lambda p: p["sizing"]["chosen"][SOL].update({BM: 20}), ["sizing_mismatch"]),
    (lambda p: p["sizing"].update(anecdotal=True), ["sizing_mismatch"]),
    (lambda p: p["sizing"].update(sized_usd=0.05), ["sizing_mismatch"]),
    (_drop_long, ["instances_not_the_rule's"]),
    (lambda p: p.update(slice_usd=0.02), ["sized_over_slice"]),  # below its sized $ 0.02835
    (lambda p: p["sizing"].update(available_usd=0.09), ["sizing_mismatch", "sized_over_slice"]),
    (lambda p: p["sizing"]["output_cap_rule"].update({SOL: "fired"}), ["settings_not_the_rule's"]),
    (lambda p: p["frontier"].update(step="representative"), ["step_changed"]),
])
def test_the_validator_rederives_a_subset_plans_sizing(tmp_path, roster, change, problems) -> None:
    _, src, _ = _sized_world(tmp_path)
    p = _subset_plans(src)["frontier-bm25-gpt"]
    change(p)
    assert fp.validate_frontier_plan(p, src.root, src.split_sha256) == problems


def test_a_written_subset_plan_runs_to_completion_on_the_fake_transport(tmp_path, roster) -> None:
    osrc, src, _ = _sized_world(tmp_path / "w")
    plan = _subset_plans(src)["frontier-bm25-gpt"]
    led = Ledger(tmp_path / "ledger.sqlite")
    led.set_budget(fp.EXPERIMENT, 0.10)  # headroom above the plan's sized $, below its worst case
    assert plan["sizing"]["sized_usd"] < 0.10 < plan["worst_case_usd"]["total"]
    t = Fake()
    out = run_dev(_oracle_run(tmp_path, osrc, plan, t, led), workers=1, validate=commands.plan_validator(plan),
                  oracle=preflight.is_oracle(plan))
    assert (out["jobs"], out["complete"]) == (2, True)
    assert json.loads((tmp_path / "run" / "run_marker.json").read_text())["status"] == "completed"
    assert {c["model"] for c in t.calls} == {SOL} and all("temperature" not in c for c in t.calls)
