"""The test-split run refuses unless UTC_ALLOW_TEST=1 and a committed analysis plan both hold, and once allowed it is
an ordinary run of its plan through the run lifecycle. The environment is an argument, so the real variable is never
set; the allowed path runs on the invented bench of ``test_devrun`` (utility 3 and instance L3 are test), invented
documents and a fake transport."""

from __future__ import annotations

import copy
import json
import subprocess
import types
from pathlib import Path

import pytest
from test_devrun import GLM, PAGES, ROWS, SPLIT, Fake, Spy, _client, _root, _write_bench, desc

from tariff_compiler import cli, viewer
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun.commands import target_run
from tariff_compiler.devrun.run import RunDeps, run_dev
from tariff_compiler.ir.model import Meta
from tariff_compiler.runs.preflight import ANALYSIS_PLAN, RunRefused, target_refusals
from tariff_compiler.spike.run import load_bench

ALLOWED = {"UTC_ALLOW_TEST": "1"}


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", *args], cwd=root, check=True,
                   capture_output=True)


def _init(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "README").write_text("invented\n")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    return root


def _commit_analysis_plan(root: Path) -> None:
    (root / ANALYSIS_PLAN).parent.mkdir(parents=True, exist_ok=True)
    (root / ANALYSIS_PLAN).write_text("invented analysis plan\n")
    _git(root, "add", ANALYSIS_PLAN)
    _git(root, "commit", "-q", "-m", "plan")


def _never(*a, **kw):  # a refused run must not reach a runner
    raise AssertionError("runner reached for a refused run")


@pytest.mark.parametrize(("env", "plan", "reasons"), [
    ({}, None, ["allow_test_not_set", "analysis_plan_missing"]),
    (ALLOWED, None, ["analysis_plan_missing"]),
    ({}, "committed", ["allow_test_not_set"]),
    ({"UTC_ALLOW_TEST": "true"}, "committed", ["allow_test_not_set"]),
    (ALLOWED, "untracked", ["analysis_plan_not_committed"]),
    (ALLOWED, "edited", ["analysis_plan_not_committed"]),
])
def test_each_missing_condition_is_named_and_nothing_is_read(tmp_path, env, plan, reasons):
    repo = _init(tmp_path / "repo")
    if plan == "untracked":
        (repo / ANALYSIS_PLAN).parent.mkdir(parents=True)
        (repo / ANALYSIS_PLAN).write_text("not committed\n")
    elif plan in ("committed", "edited"):
        _commit_analysis_plan(repo)
        if plan == "edited":
            (repo / ANALYSIS_PLAN).write_text("changed after the commit\n")
    assert target_refusals(env, repo) == reasons
    with pytest.raises(RunRefused) as e:
        target_run(env, repo / "no-such-plan.json", root=repo, run=_never)  # the plan file is never opened
    assert (e.value.reason, e.value.detail) == ("test_not_allowed", reasons)


def test_an_allowed_run_needs_a_plan_that_says_it_is_on_the_test_split(tmp_path):
    repo = _init(tmp_path / "repo")
    _commit_analysis_plan(repo)
    with pytest.raises(RunRefused) as e:
        target_run(ALLOWED, None, root=repo, run=_never)
    assert e.value.reason == "run_plan_not_given"
    dev_plan = repo / "dev-plan.json"
    dev_plan.write_text(json.dumps({"instances": [{"label": "L1"}]}))  # no "split": "test": dev has its own runner
    with pytest.raises(RunRefused) as e:
        target_run(ALLOWED, dev_plan, root=repo, run=_never)
    assert e.value.reason == "not_a_test_plan"


def _test_world(tmp_path: Path, transport, labels=("L3",), bench=(SPLIT, ROWS)) -> tuple[RunDeps, Path]:
    """A baselines plan for ``labels`` marked ``"split": "test"``, run against the pinned invented ``bench`` (by
    default L3 test)."""
    root = _root(tmp_path)
    _init(root)
    as_dev = copy.deepcopy(SPLIT)  # the plan writer selects dev rows, so the plan is built with utility 3 as dev
    as_dev["utilities"]["3"], as_dev["instances"]["L3"] = "dev", "dev"
    rows = [r for r in ROWS if r["label"] in labels]
    plan = plan_mod.build_plan(rows, as_dev, viewer.Index.build(as_dev, rows), root=root, descriptor_of=desc,
                               eia861_zip_sha256=None) | {"split": "test"}
    plan_path = root / "test-plan.json"
    plan_path.write_text(json.dumps(plan))
    _write_bench(root, *bench)
    b = load_bench(root)
    by = {r["label"]: r for r in ROWS}
    deps = RunDeps(plan=plan, split=b.split, index=b.index, bench_sha256=b.sha256,
                   descriptor_of=Spy(lambda lab: desc(by[lab])),
                   meta_of=lambda lab: Meta(utility_eia_id=by[lab]["eiaid"], schedule_code=by[lab]["name"].lower()),
                   load_pages=Spy(PAGES.__getitem__), client=_client(tmp_path, transport),
                   commit=lambda: ("c0ffee", False), out_dir=root / "runs" / "target", root=root)
    return deps, plan_path


def test_an_allowed_test_plan_is_run_once_through_the_lifecycle(tmp_path):
    t = Fake()
    deps, plan_path = _test_world(tmp_path, t)
    _commit_analysis_plan(deps.root)

    def run(**kw):
        deps.env = kw["env"]
        return run_dev(deps, resume=kw["resume"], workers=kw["workers"], shrink=kw["shrink"])

    out = target_run(ALLOWED, plan_path, root=deps.root, run=run)
    assert (out["jobs"], out["complete"]) == (2, True) and {b["model"] for b in t.calls} == {GLM, plan_mod.DEEPSEEK}
    marker = json.loads((deps.out_dir / "run_marker.json").read_text())
    assert (marker["status"], marker["commit"]) == ("completed", "c0ffee")
    assert sorted(p.name for p in (deps.out_dir / "calls" / "L3").glob("*.json")) == ["deepseek-s0.json", "z-ai-s0.json"]
    with pytest.raises(RunRefused) as e:  # run once
        target_run(ALLOWED, plan_path, root=deps.root, run=run)
    assert e.value.reason == "already_run"


@pytest.mark.parametrize(("kind", "loop_part", "runner"), [
    ({"loop": {}, "b2n": {}}, "loop", "loop"),
    ({"loop": {}, "b2n": {}}, "b2n", "b2n"),
    ({"workers": {}}, "loop", "workers"),
    ({"agent": {}}, "loop", "agent"),
    ({}, "loop", "single"),
])
def test_the_command_hands_its_environment_to_the_runner_of_the_plans_kind(tmp_path, monkeypatch, kind, loop_part,
                                                                         runner):
    # the default runner, not a stand-in: dev_run must pass the allowed environment on, or the runner's own gate
    # refuses every allowed test run
    from tariff_compiler.agent import commands as agent_commands
    from tariff_compiler.devrun import commands
    from tariff_compiler.devrun import run as run_mod
    from tariff_compiler.workers import commands as workers_commands

    repo = _init(tmp_path / "repo")
    _commit_analysis_plan(repo)
    plan_path = repo / "test-plan.json"
    plan_path.write_text(json.dumps({"split": "test", "run_dir": "runs/target", "instances": []} | kind))
    reached = []

    def recorder(name):
        def run(deps, **kw):
            reached.append((name, deps.env, kw))
            return {"runner": name}
        return run

    monkeypatch.setattr(commands, "_run_deps", lambda *a: types.SimpleNamespace(env=None))
    for mod, attr, name in ((run_mod, "run_loop", "loop"), (run_mod, "run_b2n", "b2n"), (run_mod, "run_dev", "single"),
                            (workers_commands, "run", "workers"), (agent_commands, "run", "agent")):
        monkeypatch.setattr(mod, attr, recorder(name))
    env = ALLOWED | {"OTHER": "x"}
    assert target_run(env, plan_path, root=repo, resume=True, workers=2, shrink=True, loop_part=loop_part) == {
        "runner": runner}
    [(name, got_env, kw)] = reached
    assert (name, got_env) == (runner, env) and (kw["resume"], kw["workers"]) == (True, 2)
    if runner in ("workers", "agent", "single"):
        assert kw["shrink"] is True
    if runner == "single":
        assert kw["validate"] is plan_mod.validate_baseline_plan


def test_a_loop_plan_with_an_unknown_part_is_refused_before_a_runner(tmp_path, monkeypatch):
    from tariff_compiler.devrun import commands
    from tariff_compiler.devrun import run as run_mod

    repo = _init(tmp_path / "repo")
    _commit_analysis_plan(repo)
    plan_path = repo / "test-plan.json"
    plan_path.write_text(json.dumps({"split": "test", "run_dir": "runs/target", "loop": {}, "b2n": {}}))
    monkeypatch.setattr(commands, "_run_deps", lambda *a: types.SimpleNamespace(env=None))
    for attr in ("run_loop", "run_b2n", "run_dev"):
        monkeypatch.setattr(run_mod, attr, _never)
    with pytest.raises(RunRefused) as e:
        target_run(ALLOWED, plan_path, root=repo, loop_part="b2")
    assert (e.value.reason, e.value.detail) == ("unknown_loop_part", "b2")


@pytest.mark.parametrize(("env", "commit_plan", "reasons", "requires"), [
    ({}, True, ["allow_test_not_set"], ["UTC_ALLOW_TEST=1"]),
    (ALLOWED, False, ["analysis_plan_missing"], ["prereg/analysis-plan.md committed"]),
])
def test_a_test_plan_given_to_a_dev_runner_is_refused_by_the_lifecycle(tmp_path, env, commit_plan, reasons, requires):
    t = Fake()
    deps, _ = _test_world(tmp_path, t)
    if commit_plan:
        _commit_analysis_plan(deps.root)
    deps.env = env
    with pytest.raises(RunRefused) as e:
        run_dev(deps)
    assert (e.value.reason, e.value.detail, e.value.requires) == ("test_not_allowed", reasons, requires)
    assert t.calls == [] and deps.load_pages.calls == [] and not deps.out_dir.exists()


# a second test utility (4, instance L6), so a test label carrying another test utility's id passes every other check
TWO_TEST = (copy.deepcopy(SPLIT) | {"utilities": SPLIT["utilities"] | {"4": "test"},
                                    "instances": SPLIT["instances"] | {"L6": "test"}},
            ROWS + [{**ROWS[2], "label": "L6", "eiaid": 4, "doc_sha256": "d6", "name": "Schedule S"}])
# the split names L3 test while its utility 3 is dev
UTILITY_DEV = (copy.deepcopy(SPLIT) | {"utilities": SPLIT["utilities"] | {"3": "dev"}}, ROWS)


@pytest.mark.parametrize(("labels", "edit", "bench", "expected"), [
    (("L1", "L3"), {}, (SPLIT, ROWS), [{"label": "L1", "reason": "label_not_test"}]),  # a dev instance
    (("L3",), {"label": "X9"}, (SPLIT, ROWS), [{"label": "X9", "reason": "label_not_test"}]),  # a typo
    (("L3",), {"eiaid": 1}, (SPLIT, ROWS), [{"label": "L3", "reason": "label_utility_mismatch"}]),  # a dev utility
    (("L3",), {"eiaid": 4}, TWO_TEST, [{"label": "L3", "reason": "label_utility_mismatch"}]),  # another test utility
    (("L3",), {"doc_sha256": "d9"}, (SPLIT, ROWS), [{"label": "L3", "reason": "unknown_doc"}]),
    (("L3",), {}, UTILITY_DEV, [{"label": "L3", "reason": "utility_not_test"}]),
])
def test_an_allowed_test_plan_with_a_non_test_instance_sends_nothing(tmp_path, labels, edit, bench, expected):
    t = Fake()
    deps, _ = _test_world(tmp_path, t, labels, bench)
    _commit_analysis_plan(deps.root)
    deps.plan["instances"][0].update(edit)
    deps.env = ALLOWED
    with pytest.raises(RunRefused) as e:
        run_dev(deps)
    assert (e.value.reason, e.value.detail) == ("non_test_instance", expected)
    assert t.calls == [] and deps.load_pages.calls == [] and not deps.out_dir.exists()


@pytest.mark.parametrize("run_plan", [True, False])
def test_the_command_refuses_in_this_repository_without_the_variable_or_the_plan(monkeypatch, capsys, tmp_path,
                                                                                  run_plan):
    # the refusal comes before argument checks: a bare `utc target-run` names both missing conditions
    monkeypatch.delenv("UTC_ALLOW_TEST", raising=False)
    with pytest.raises(SystemExit) as e:
        cli.main(["target-run", *(["--plan", str(tmp_path / "absent.json")] if run_plan else [])])
    assert e.value.code == 2
    err = json.loads(capsys.readouterr().err)
    assert (err["refused"], err["detail"]) == ("test_not_allowed", ["allow_test_not_set", "analysis_plan_missing"])
    # a person reading the refusal learns what to set and what to commit, not only the codes
    assert err["requires"] == ["UTC_ALLOW_TEST=1", "prereg/analysis-plan.md committed"]
