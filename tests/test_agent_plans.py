"""The agent's plans and their rules on an invented bench, and the committed driver-choice plan on the pinned one.

The invented bench: utilities 1 to 5 are dev tune, 6 is dev holdout, 7 is test; 15 GT-R instances, three of them on
documents over 20k tokens. Expected orders come from sha256(label) computed here, expected dollars from the plan's
pinned cap ($0.01 per job) by hand.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from scripted_world import client
from tariff_compiler import holdout, paths, viewer
from tariff_compiler.agent import commands, plans
from tariff_compiler.agent import score as score_mod
from tariff_compiler.agent.plans import DEEPSEEK, GLM, Sources
from tariff_compiler.compiler import prompt as ir_prompt
from tariff_compiler.compiler.baselines import ClientSender, SliceGuard, compile_b2
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.llm.client import estimate_prompt_tokens
from tariff_compiler.llm.ledger import Ledger
from tariff_compiler.runs import lifecycle
from tariff_compiler.runs.preflight import Bench, RunRefused, pinned_bench
from tariff_compiler.spike import wiring as spike_wiring

QWEN = plan_mod.QWEN
LABELS = [f"I{i:02d}" for i in range(15)]
UTILITY = {lab: (6 if i in (3, 7) else 7 if i == 14 else 1 + i % 5) for i, lab in enumerate(LABELS)}
LONG = {"I01", "I05", "I09"}


def _row(lab: str) -> dict[str, Any]:
    return {"label": lab, "eiaid": UTILITY[lab], "doc_sha256": f"d{lab}", "status": "gtr", "complexity": "flat",
            "approx_tokens": 30_000 + int(lab[1:]) if lab in LONG else 500, "n_pages": 3, "utility": f"U{UTILITY[lab]}",
            "sector": "Residential", "name": f"Schedule {lab}"}


ROWS = [_row(lab) for lab in LABELS]
SPLIT = {"sha256": "S" * 64, "utilities": {str(u): "test" if u == 7 else "dev" for u in range(1, 8)},
         "instances": {lab: "test" if UTILITY[lab] == 7 else "dev" for lab in LABELS}}


def _sha(lab: str) -> str:
    return hashlib.sha256(lab.encode()).hexdigest()


@pytest.fixture
def root(tmp_path) -> Path:
    r = tmp_path / "root"
    (r / "prereg").mkdir(parents=True)
    for rel in ("prereg/agent-prompt-v0.md", plan_mod.PROMPT_PATH):
        shutil.copy(paths.ROOT / rel, r / rel)
    for v in (1, 2):
        shutil.copy(paths.ROOT / "prereg/agent-prompt-v0.md", r / f"prereg/agent-prompt-v{v}.md")
    (r / holdout.HOLDOUT_FILE).write_text(json.dumps({"version": holdout.VERSION, "holdout_utilities": [6]}))
    return r


@pytest.fixture
def src(root) -> Sources:
    baselines_plan = json.loads((paths.ROOT / plan_mod.PLAN_FILE).read_text())
    bench = Bench(SPLIT, ROWS, viewer.Index.build(SPLIT, ROWS), {})
    return Sources(bench, frozenset({"6"}), baselines_plan, root)


TUNE = sorted((lab for lab in LABELS if UTILITY[lab] not in (6, 7)), key=_sha)
HOLDOUT = sorted((lab for lab in LABELS if UTILITY[lab] == 6), key=_sha)


def _labels(plan: dict[str, Any]) -> list[str]:
    return [i["label"] for i in plan["instances"]]


def test_the_driver_plan_is_the_first_ten_tune_instances_on_every_model(src, root):
    p = plans.build_driver_plan(src)
    assert _labels(p) == TUNE[:10] and [c["model"] for c in p["calls_per_instance"]] == [GLM, DEEPSEEK, QWEN]
    assert p["worst_case_usd"] == {DEEPSEEK: 0.1, QWEN: 0.1, GLM: 0.1, "total": 0.3} and p["slice_usd"] == 0.3
    assert p["reserve_usd"] == 0.02 and p["shrink_order"] == []  # 2 holdout instances x $0.01
    assert p["models"][QWEN] == {"reasoning": {"enabled": False}, "max_tokens": 4096}
    assert plans.validate_agent_plan(p, root, SPLIT["sha256"]) == []


def test_tune_revision_and_holdout_plans_split_the_dev_instances_and_carry_their_shrink_order(src, root):
    v0, v1, v2 = (plans.build_tune_plan(src, DEEPSEEK, v, {"driver": DEEPSEEK}) for v in (0, 1, 2))
    assert _labels(v0) == TUNE and v0["selection"]["long"] == 3 and v0["worst_case_usd"]["total"] == 0.12
    assert [p["shrink_order"] for p in (v0, v1, v2)] == [["long_documents"], ["long_documents"], ["whole_run"]]
    assert [p["agent"]["prompt"]["path"] for p in (v0, v2)] == ["prereg/agent-prompt-v0.md",
                                                                "prereg/agent-prompt-v2.md"]
    hold = plans.build_holdout_plan(src, DEEPSEEK, 1, {"version": 1})
    assert _labels(hold) == HOLDOUT and hold["reserve_usd"] == 0.0 and hold["selection"]["holdout_instances"] == 2
    assert all(plans.validate_agent_plan(p, root, SPLIT["sha256"]) == [] for p in (v0, v1, v2, hold))


@pytest.mark.parametrize(("change", "code"), [
    (lambda p: p["agent"]["limits"].update(max_steps=40), "agent_settings_changed"),
    (lambda p: p["rules"].update(driver="the cheapest"), "rules_changed"),
    (lambda p: p["instances"].reverse(), "instances_not_in_sha256_order"),
    (lambda p: p["instances"].append(_row(HOLDOUT[0]) | {}), "holdout_side_wrong"),
    (lambda p: p["models"][GLM].update(max_tokens=99), "model_settings_not_pinned:" + GLM),
    (lambda p: p["agent"]["prompt"].update(sha256="0" * 64), "prompt_sha256_mismatch"),
    (lambda p: p["agent"]["prompt"].update(path="prereg/other.md"), "prompt_not_a_version"),
    (lambda p: p["worst_case_usd"].update(total=0.01), "worst_case_mismatch"),
    (lambda p: p.update(run_dir="runs/m3-dev"), "run_dir_invalid"),
    (lambda p: p.update(slice_usd=2.0), "slice_over_limit"),
    (lambda p: p["endpoint_check"]["tools"][GLM].update(endpoint="other"), "endpoints_changed"),
])
def test_the_validator_refuses_a_changed_agent_plan(src, root, change, code):
    p = json.loads(json.dumps(plans.build_driver_plan(src)))
    change(p)
    assert code in plans.validate_agent_plan(p, root, SPLIT["sha256"])


def test_a_holdout_plan_must_hold_only_holdout_instances(src, root):
    hold = plans.build_holdout_plan(src, GLM, 0, {})
    hold["instances"].append({k: _row(TUNE[0])[k] for k in hold["instances"][0]})
    assert "holdout_side_wrong" in plans.validate_agent_plan(hold, root, SPLIT["sha256"])


def test_the_driver_rule_counts_valid_submissions_then_the_charge_then_the_model_order():
    by = {GLM: {"valid": 7, "charged_usd": 0.02}, DEEPSEEK: {"valid": 8, "charged_usd": 0.09},
          QWEN: {"valid": 8, "charged_usd": 0.05}}
    assert plans.choose_driver(by) == QWEN  # tie on 8 valid: Qwen was charged less
    by[QWEN]["charged_usd"] = 0.09
    assert plans.choose_driver(by) == DEEPSEEK  # tie in $ too: the earlier model in the plan's order
    by[GLM]["valid"] = 9
    assert plans.choose_driver(by) == GLM


def test_the_prompt_rule_takes_the_most_correct_and_a_tie_to_the_earlier_version():
    assert plans.choose_prompt({0: 40, 1: 44, 2: 44}) == 1
    assert plans.choose_prompt({0: 40}) == 0


@pytest.mark.parametrize(("agent", "single", "short_and_kept", "room", "want"), [
    (0.006, 0.002, (0.30, 4), 0.40, ("run", "")),  # exactly 3 single calls: equal spend is possible
    (0.0061, 0.002, (0.30, 4), 0.40, ("no_equal_spend_baseline", "agent_costs_more_than_3_single_calls")),
    (0.004, 0.002, (0.40, 4), 0.40, ("run", "")),  # the short part just fits; the long documents are shrunk away first
    (0.004, 0.002, (0.41, 4), 0.40, ("no_equal_spend_baseline", "baseline_does_not_fit_the_sub_budget")),
    # every short job cached, and no long instance it would pay for fits: the run would only replay what exists
    (0.004, 0.002, (0.0, 0), 0.40, ("no_equal_spend_baseline", "baseline_does_not_fit_the_sub_budget")),
    (0.004, None, (0.0, 4), 1.0, ("no_equal_spend_baseline", "no_single_call_cost")),
])
def test_the_equal_spend_rule(agent, single, short_and_kept, room, want):
    """``short_and_kept``: the worst case without long documents, and how many of the 5 instances the baseline
    would pay for stay after its shrink."""
    fit = plans.BaselineFit(0.9, short_and_kept[0], 5, short_and_kept[1])  # the whole $0.90 never fits: no matter
    d = plans.equal_spend_decision(agent, single, fit, room)
    assert (d["decision"], d["reason"]) == want


def test_the_shrink_rule_drops_long_documents_most_expensive_first_and_never_a_short_one():
    insts = [_row(lab) for lab in ("I00", "I01", "I05", "I09")]
    worst = {"I00": 0.5, "I01": 0.2, "I05": 0.3, "I09": 0.3}  # I05 and I09 tie on $: the larger document goes first

    def fit(w: dict[str, float], room: float, shrink: bool = True, before: tuple[str, ...] = ()) -> list[str]:
        return plan_mod.fit_long_documents(insts, w, room, shrink=shrink, dropped_before=before)

    assert fit(worst, 0.85) == ["I09", "I05"]
    assert fit(worst, 1.30) == []
    assert fit(worst, 0.10) == ["I09", "I05", "I01"]  # the short one stays even if over
    assert fit(worst, 0.10, shrink=False) == []  # without --shrink nothing is left out: the run is refused
    # a resume leaves out what its first start left out, with or without --shrink, and shrinks further only if asked
    assert fit(worst, 0.10, shrink=False, before=("I01",)) == ["I01"]
    assert fit(worst, 0.85, before=("I01",)) == ["I01", "I09"]  # $1.10 without I01; $0.80 without I09 too
    # a long job that costs nothing (finished before a resume, or replayed whole from the cache) is never left out
    assert fit(worst | {"I09": 0.0}, 0.10) == ["I05", "I01"]
    assert plan_mod.kept_worst(insts, worst, ["I09", "I05"]) == pytest.approx(0.7)


def test_the_equal_spend_plan_draws_three_samples_of_the_retry_baseline_on_every_tune_instance(src, root):
    p = plans.build_equal_spend_plan(src, GLM, lambda r: 2 * int(r["approx_tokens"]) + 1000)
    assert _labels(p) == TUNE and p["calls_per_instance"] == [
        {"model": GLM, "sample_index": 0, "temperature": 0.0}, {"model": GLM, "sample_index": 1, "temperature": 0.7},
        {"model": GLM, "sample_index": 2, "temperature": 0.7}]
    one = plan_mod.worst_by_model(p["instances"], [GLM], p["models"], p["prompt"]["retry_overhead_tokens_est"])
    assert p["worst_case_usd"]["total"] == round(3 * one[GLM], 6) and p["cached_jobs_free"] is True
    assert plans.validate_equal_spend_plan(p, root, SPLIT["sha256"]) == []
    assert "reserve_usd" not in p  # it runs after the holdout: nothing is kept back
    p["calls_per_instance"][2]["temperature"] = 0.0
    assert "samples_changed" in plans.validate_equal_spend_plan(p, root, SPLIT["sha256"])


def _score(root: Path, plan_file: str, run_dir: str, body: dict[str, Any], status: str = "completed") -> None:
    plan = {"name": run_dir, "instances": []}
    (root / plan_file).write_text(json.dumps(plan))
    (root / run_dir).mkdir(parents=True, exist_ok=True)
    (root / run_dir / "score.json").write_text(json.dumps(
        body | {"run": {"status": status, "plan_sha256": lifecycle.sha256_json(plan)}}))


def test_the_driver_and_prompt_choices_read_only_completed_scores_of_their_own_plans(root):
    with pytest.raises(RunRefused) as e:
        commands.driver_choice(root)
    assert e.value.reason == "run_not_scored"
    by = {GLM: {"valid": 9, "charged_usd": 0.03, "jobs": 10}, DEEPSEEK: {"valid": 9, "charged_usd": 0.02, "jobs": 10}}
    _score(root, *plans.DRIVER_PLAN, {"by_model": by}, status="started")
    with pytest.raises(RunRefused) as e:
        commands.driver_choice(root)
    assert e.value.reason == "run_not_completed"
    _score(root, *plans.DRIVER_PLAN, {"by_model": by})
    assert commands.driver_choice(root)["driver"] == DEEPSEEK
    (root / plans.DRIVER_PLAN[0]).write_text(json.dumps({"name": "edited"}))
    with pytest.raises(RunRefused) as e:
        commands.driver_choice(root)
    assert e.value.reason == "score_not_of_its_plan"
    # versions compared on the instances every run scored: v1 scored one fewer, so the tie is on the common two
    _score(root, *plans.tune_plan(0), {"scored_labels": ["a", "b", "c"], "correct_labels": ["a", "c"]})
    _score(root, *plans.tune_plan(1), {"scored_labels": ["a", "b"], "correct_labels": ["a", "b"]})
    choice = commands.prompt_choice(root)
    assert (choice["version"], choice["correct_on_common"], choice["common_instances"]) == (1, {0: 1, 1: 2}, 2)


def test_the_committed_driver_plan_is_valid_and_rebuilds_from_the_pinned_bench():
    committed = json.loads((paths.ROOT / plans.DRIVER_PLAN[0]).read_text())
    bench = pinned_bench()
    baselines_plan = json.loads((paths.ROOT / plan_mod.PLAN_FILE).read_text())
    assert plans.validate_agent_plan(committed, paths.ROOT, bench.split["sha256"]) == []
    assert plans.build_driver_plan(Sources(bench, holdout.load().holdout, baselines_plan)) == committed
    assert committed["selection"]["holdout_instances"] == 0 and len(committed["instances"]) == plans.DRIVER_N


_BASELINE_PAGE = "Schedule. Energy Charge: 10.0¢ per kWh"


def _baseline_pages(sha: str) -> list[str]:
    """An invented page per document; the long documents' prompts estimate higher."""
    return [_BASELINE_PAGE + " " + "x" * 2000 if sha[1:] in LONG else _BASELINE_PAGE]


def _baseline_messages(template: dict[str, str], lab: str) -> list[dict[str, str]]:
    return ir_prompt.build_messages(template, {"utility": f"U{UTILITY[lab]}", "eiaid": UTILITY[lab],
                                               "sector": "Residential", "schedule": f"Schedule {lab}"},
                                    _baseline_pages(f"d{lab}"))


def _baseline_worst(root: Path) -> dict[str, float]:
    """Each tune instance's equal-spend worst case by hand: 3 samples of B2 (one retry) at max_tokens, nothing
    cached."""
    template = ir_prompt.load_template(root / plan_mod.PROMPT_PATH)
    retry = ir_prompt.retry_overhead_tokens(template)
    return {lab: 3 * plan_mod.call_worst_usd(GLM, estimate_prompt_tokens(_baseline_messages(template, lab)), retry, 1,
                                             16384) for lab in TUNE}


def _tune_v0_scored(root: Path, agent_short: float) -> None:
    """A completed v0 tune score of GLM whose cost basis is the short tune instances at $0.00005 a single call."""
    tune_plan = {"name": "agent-tune-v0", "instances": [_row(lab) for lab in TUNE], "calls_per_instance": [
        {"model": GLM}]}
    (root / plans.tune_plan(0)[0]).write_text(json.dumps(tune_plan))
    score_path = root / plans.tune_plan(0)[1] / "score.json"
    score_path.parent.mkdir(parents=True, exist_ok=True)
    short = sum(lab not in LONG for lab in TUNE)
    score_path.write_text(json.dumps({
        "by_length": {"all": {GLM: {"usd_per_instance": 0.0003}}, "short": {GLM: {"usd_per_instance": 0.0001}}},
        "cost_basis": {"n": short, "short": short, "long": 0, "agent_usd_per_instance": agent_short,
                       "single_usd_per_instance": 0.00005},
        "run": {"status": "completed", "plan_sha256": lifecycle.sha256_json(tune_plan)}}))


class Replies:
    """A fake transport answering every request with text that is no program."""

    def post_json(self, url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
        return 200, {"choices": [{"message": {"role": "assistant", "content": "no program"}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 1000, "completion_tokens": 10}, "provider": "Relace"}


def _holdout_completed(root: Path) -> None:
    (root / plans.HOLDOUT_PLAN[1]).mkdir(parents=True, exist_ok=True)
    (root / plans.HOLDOUT_PLAN[1] / "run_marker.json").write_text(json.dumps({"status": "completed"}))


def test_the_equal_spend_decision_compares_the_agent_and_the_single_call_on_the_same_instances(src, root, tmp_path):
    """The committed tune score: the agent at $0.0003 per instance over every tune instance, long ones included, but
    $0.0001 on the short ones, the only ones with a single call ($0.00005 each). The rule compares the two on those
    same instances: $0.0001 against 3 x $0.00005 = $0.00015. Comparing $0.0003 over every instance with the short
    single calls would decline the baseline for a cost difference the instances alone make. The decision comes after
    the holdout run, so nothing is reserved; the baseline is declined only if its short-document part does not fit."""
    short = sum(lab not in LONG for lab in TUNE)
    c = client(tmp_path / "c", None)
    c.ledger.set_budget("agent", 1.50)
    pages = _baseline_pages
    _tune_v0_scored(root, 0.0001)  # under 3 single calls on the same instances
    with pytest.raises(RunRefused) as e:
        commands.equal_spend(root, src, c, pages)
    assert e.value.reason == "holdout_not_completed" and not (root / plans.DECISION).exists()
    (root / plans.HOLDOUT_PLAN[1]).mkdir(parents=True)
    (root / plans.HOLDOUT_PLAN[1] / "run_marker.json").write_text(json.dumps({"status": "started"}))
    with pytest.raises(RunRefused) as e:
        commands.equal_spend(root, src, c, pages)
    assert e.value.reason == "holdout_not_completed"
    (root / plans.HOLDOUT_PLAN[1] / "run_marker.json").write_text(json.dumps({"status": "completed"}))
    d = commands.equal_spend(root, src, c, pages)
    assert (d["decision"], d["reason"], d["agent_mean_usd"]) == ("run", "", 0.0001)
    assert d["three_single_calls_usd"] == pytest.approx(0.00015)
    assert (d["room_usd"], d["cost_basis"]["n"]) == (1.5, short)
    assert json.loads((root / plans.DECISION).read_text()) == {k: v for k, v in d.items() if k != "plan"}
    worst = _baseline_worst(root)
    want_short = sum(w for lab, w in worst.items() if lab not in LONG)
    assert d["baseline_worst_usd"] == pytest.approx(sum(worst.values()), abs=1e-6)  # nothing cached: all count
    assert d["baseline_short_worst_usd"] == pytest.approx(want_short, abs=1e-6)
    written = json.loads((root / plans.EQUAL_SPEND_PLAN[0]).read_text())
    assert "reserve_usd" not in written and [i["label"] for i in written["instances"]] == TUNE

    # the short part fits but the whole does not: the plan is written, and its run drops long documents to fit
    c.ledger.set_budget("agent", (want_short + sum(worst.values())) / 2)
    assert commands.equal_spend(root, src, c, pages)["decision"] == "run"
    c.ledger.set_budget("agent", want_short * 0.9)  # not even the short part fits
    d = commands.equal_spend(root, src, c, pages)
    assert (d["decision"], d["reason"]) == ("no_equal_spend_baseline", "baseline_does_not_fit_the_sub_budget")

    _tune_v0_scored(root, 0.00016)  # more than 3 single calls on the same instances
    c.ledger.set_budget("agent", 1.50)
    (root / plans.EQUAL_SPEND_PLAN[0]).unlink()
    d = commands.equal_spend(root, src, c, pages)
    assert (d["decision"], d["reason"]) == ("no_equal_spend_baseline", "agent_costs_more_than_3_single_calls")
    assert not (root / plans.EQUAL_SPEND_PLAN[0]).exists()


def test_the_equal_spend_baseline_is_declined_when_no_instance_it_would_pay_for_fits(src, root, tmp_path):
    """GLM's existing runs hold the three samples of every short tune instance, so those jobs replay whole from the
    cache and count $0: the short part fits any room. A room below the cheapest long instance's worst case would let
    the run's shrink drop every long instance and replay only what exists, which is no baseline; so the decision is
    'no equal-spend baseline'. With room for the cheapest long instance, it is 'run'."""
    _tune_v0_scored(root, 0.0001)
    _holdout_completed(root)
    template = ir_prompt.load_template(root / plan_mod.PROMPT_PATH)
    settings = plans.SETTINGS[GLM]
    filler = client(tmp_path / "c", Replies(), Ledger(tmp_path / "filler.sqlite"))  # the same cache, its own ledger
    filler.ledger.set_budget("agent", 1.50)
    for lab in (lab for lab in TUNE if lab not in LONG):
        for s in range(plans.SAMPLES):
            send = ClientSender(filler, "agent", GLM, settings, 0.0 if s == 0 else plans.SAMPLE_TEMPERATURE, s,
                                SliceGuard(1.50))
            attempts = compile_b2(send, template, _baseline_messages(template, lab), None, 1)
            assert [a.status for a in attempts] == ["ok", "ok"]  # the reply never parses: B2 retries once
    worst = _baseline_worst(root)
    cheapest_long = min(worst[lab] for lab in LONG if lab in TUNE)
    c = client(tmp_path / "c", None)
    c.ledger.set_budget("agent", cheapest_long * 0.9)
    d = commands.equal_spend(root, src, c, _baseline_pages)
    assert d["baseline_short_worst_usd"] == 0.0  # every short job replays whole
    assert (d["decision"], d["reason"]) == ("no_equal_spend_baseline", "baseline_does_not_fit_the_sub_budget")
    assert (d["paid_instances"], d["paid_instances_fitting"]) == (sum(lab in LONG for lab in TUNE), 0)
    assert not (root / plans.EQUAL_SPEND_PLAN[0]).exists()
    c.ledger.set_budget("agent", cheapest_long)
    d = commands.equal_spend(root, src, c, _baseline_pages)
    assert (d["decision"], d["paid_instances_fitting"]) == ("run", 1)


def test_the_cost_basis_holds_only_the_instances_with_both_an_agent_and_a_single_call_row():
    """Two short instances have both; a long one has only an agent row (no long single call); one agent row has no
    answer key and is not scored. Means by hand: agent (0.001 + 0.003) / 2, single (0.0005 + 0.0007) / 2."""
    def row(label: str, group: str, usd: float, status: str = "correct") -> dict[str, Any]:
        return {"label": label, "group": group, "usd": usd, "status": status}

    agent = [row("S1", "short", 0.001), row("S2", "short", 0.003, "compile_failed"), row("G1", "long", 0.02),
             row("S3", "short", 0.5, "gt_unavailable")]
    single = [row("S1", "short", 0.0005, "incorrect"), row("S2", "short", 0.0007), row("S3", "short", 0.0009)]
    assert score_mod.cost_basis(agent, single) == {"n": 2, "short": 2, "long": 0, "agent_usd_per_instance": 0.002,
                                                   "single_usd_per_instance": 0.0006}
    assert score_mod.cost_basis(agent, [])["agent_usd_per_instance"] is None


def test_a_revision_is_planned_only_after_the_previous_run_and_only_from_a_prompt_with_no_document_text(
        src, root, monkeypatch):
    """The line below is on a page of the test utility's document only (I14, utility 7): the scan reads every
    document of the instance table and refuses with a count."""
    copied = "Energy Charge applies to all kilowatt-hours used in the billing month"
    monkeypatch.setattr(paths, "ROOT", root)
    monkeypatch.setattr(commands, "_sources", lambda: src)
    monkeypatch.setattr(spike_wiring, "_pages_loader",
                        lambda: lambda sha: ["Schedule. " + (copied if sha == "dI14" else "Energy 10.0¢ per kWh")])
    v0 = (root / "prereg/agent-prompt-v0.md").read_text()
    for version in (0, 3):
        with pytest.raises(RunRefused) as e:
            commands.plan_agent_revision(version)
        assert e.value.reason == "revision_out_of_range"
    with pytest.raises(RunRefused) as e:
        commands.plan_agent_revision(1)
    assert e.value.reason == "run_not_scored"  # the v0 tune run has not been scored
    tune0 = plans.build_tune_plan(src, GLM, 0, {"driver": GLM})
    (root / plans.tune_plan(0)[0]).write_text(json.dumps(tune0))
    (root / plans.tune_plan(0)[1]).mkdir(parents=True)
    (root / plans.tune_plan(0)[1] / "score.json").write_text(json.dumps(
        {"run": {"status": "completed", "plan_sha256": lifecycle.sha256_json(tune0)}}))
    (root / "prereg/agent-prompt-v1.md").unlink()
    with pytest.raises(RunRefused) as e:
        commands.plan_agent_revision(1)
    assert e.value.reason == "prompt_missing"
    (root / "prereg/agent-prompt-v1.md").write_text(v0 + "\n" + copied.upper() + "\n")
    with pytest.raises(RunRefused) as e:
        commands.plan_agent_revision(1)
    assert (e.value.reason, e.value.detail) == ("prompt_has_document_text", {"lines": 1})
    assert not (root / plans.tune_plan(1)[0]).exists()
    (root / "prereg/agent-prompt-v1.md").write_text(v0 + "\nCheck every price against the page it came from.\n")
    out = commands.plan_agent_revision(1)
    written = json.loads((root / plans.tune_plan(1)[0]).read_text())
    assert (out["path"], written["agent"]["prompt"]["version"], _labels(written)) == (plans.tune_plan(1)[0], 1, TUNE)
    assert written["calls_per_instance"] == [{"model": GLM}] and written["driver_choice"] == {"driver": GLM}
    assert plans.validate_agent_plan(written, root, SPLIT["sha256"]) == []
    with pytest.raises(RunRefused) as e:
        commands.plan_agent_revision(2)
    assert e.value.reason == "run_not_scored"  # v1's run has not been scored
    (root / plans.HOLDOUT_PLAN[0]).write_text("{}")
    with pytest.raises(RunRefused) as e:
        commands.plan_agent_revision(2)
    assert e.value.reason == "holdout_planned"  # the prompt is final once the holdout plan is written
