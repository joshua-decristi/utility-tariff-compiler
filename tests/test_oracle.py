"""The oracle diagnostic: the answer key's pages are read by its plan writer only, never by the system."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from tariff_compiler.agent.run import run_agent_plan
from tariff_compiler.bench.plan import MODEL_SETTINGS
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.compiler.baselines import (
    CappedGuard,
    ClientSender,
    InstanceCapExceeded,
    SliceExhausted,
    SliceGuard,
)
from tariff_compiler.devrun import commands, frontier_plans
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun.commands import target_run
from tariff_compiler.devrun.m4score import build_insts
from tariff_compiler.devrun.run import RunDeps, run_b2n, run_dev, run_loop
from tariff_compiler.energy_spec.run import run_spec_plan
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.client import estimate_prompt_tokens
from tariff_compiler.llm.ledger import Ledger
from tariff_compiler.llm.models import price_for
from tariff_compiler.retrieval import oracle
from tariff_compiler.retrieval.commands import plan_oracle
from tariff_compiler.retrieval.plans import Sources
from tariff_compiler.runs.preflight import RunRefused, load_bench
from tariff_compiler.scoped.run import run_scoped_plan
from tariff_compiler.spike.run import run_spike
from tariff_compiler.workers.run import run_workers_plan
from test_devrun import Spy, _client, _root, _write_bench, desc
from test_retrieval_plans import DOCS, DS, GLM, HOLDOUT, RROWS, RSPLIT, Fake, _baselines_plan, worst
from test_target_run import ALLOWED, _commit_analysis_plan, _init, _never

SRC = Path(__file__).resolve().parents[1] / "src"
PKG = SRC / "tariff_compiler"
ANSWER_KEY = {"tariff_compiler.bench.gtr", "tariff_compiler.retrieval.recall"}
ALLOWED_FILES = {"retrieval/recall.py", "retrieval/commands.py", "retrieval/oracle_plans.py"}


def _imports_answer_key(source: str, module: str) -> bool:
    """Whether a module (dotted name, e.g. ``tariff_compiler.retrieval.plans``) imports the answer key in any form:
    ``import x``, ``from pkg import gtr``, ``from x import name``, absolute or relative. Direct imports only: a module
    that imports something which itself imports the answer key is not counted, as that is no data flow of its own."""
    package = module.rsplit(".", 1)[0]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            if any(a.name in ANSWER_KEY for a in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                target = ".".join(base + ([node.module] if node.module else []))
            else:
                target = node.module or ""
            if target in ANSWER_KEY or any(f"{target}.{a.name}" in ANSWER_KEY for a in node.names):
                return True
    return False


def test_only_the_writer_imports_the_answer_key() -> None:
    # The scanner sees every import form (a scanner that missed one would pass any tree).
    forms = {
        "import tariff_compiler.bench.gtr": True,
        "import tariff_compiler.bench.gtr as g": True,
        "from tariff_compiler.bench import gtr": True,
        "from tariff_compiler.bench import lexicon, gtr": True,
        "from tariff_compiler.bench.gtr import match": True,
        "from tariff_compiler.retrieval import recall": True,
        "from . import recall": True,
        "from .recall import answer_pages": True,
        "from ..bench import gtr": True,
        "from ..bench.gtr import match": True,
        "def f():\n    from tariff_compiler.retrieval.recall import answer_pages": True,
        "from tariff_compiler.bench import lexicon": False,
        "from tariff_compiler.retrieval import query": False,
        "from .query import K_GRID": False,
        "import tariff_compiler.bench": False,
    }
    for source, expected in forms.items():
        assert _imports_answer_key(source, "tariff_compiler.retrieval.plans") is expected, source

    importers = set()
    for path in PKG.rglob("*.py"):
        rel = path.relative_to(PKG).as_posix()
        module = ".".join(path.relative_to(SRC).with_suffix("").parts)  # a package's is ``pkg.__init__``
        if _imports_answer_key(path.read_text(), module):
            importers.add(rel)
    outside = {r for r in importers if not r.startswith("bench/") and r not in ALLOWED_FILES}
    assert outside == set(), f"modules outside the benchmark, the recall measure and the oracle writer: {outside}"
    assert {"bench/build.py", "bench/books.py", "retrieval/recall.py", "retrieval/commands.py"} <= importers


# --- an oracle plan is refused by every runner and by the reference-set inputs ---------------------------------------


class _Deps:
    """A runner's inputs carrying only the plan, the run directory and the environment: a runner that reads anything
    else (a document, the bench, the client, the tree) before refusing fails the test."""

    def __init__(self, plan: dict, out_dir: Path) -> None:
        self.plan, self.out_dir, self.env = plan, out_dir, {}

    def __getattr__(self, name: str):
        raise AssertionError(f"read {name} before refusing an oracle plan")


class _Untouchable:
    def __getattr__(self, name: str):
        raise AssertionError(f"read {name} before refusing an oracle plan")


RUNNERS = [
    pytest.param({}, run_dev, id="run_dev"),
    pytest.param({}, run_loop, id="run_loop"),
    pytest.param({}, run_b2n, id="run_b2n"),
    pytest.param({"agent": {}}, lambda d: run_agent_plan(d, _Untouchable()), id="run_agent_plan"),
    pytest.param({"agent": {}, "sandbox": {}}, lambda d: run_agent_plan(d, _Untouchable()), id="code_mode"),
    pytest.param({"workers": {}}, lambda d: run_workers_plan(d, _Untouchable()), id="run_workers_plan"),
    pytest.param({"scoped": {}}, lambda d: run_scoped_plan(d), id="run_scoped_plan"),
    pytest.param({"energy_spec": {}}, lambda d: run_spec_plan(d), id="run_spec_plan"),
    pytest.param({}, run_spike, id="run_spike"),
]


@pytest.mark.parametrize(("extra", "run"), RUNNERS)
def test_every_runner_refuses_an_oracle_plan_before_reading_or_writing(tmp_path, extra, run):
    out = tmp_path / "out"
    with pytest.raises(RunRefused) as e:
        run(_Deps({"oracle": True, "instances": [], **extra}, out))
    assert e.value.reason == "oracle_not_a_system"
    assert not out.exists()


def test_the_oracle_path_refuses_a_test_split_oracle_plan(tmp_path):
    out = tmp_path / "out"
    with pytest.raises(RunRefused) as e:
        run_dev(_Deps({"oracle": True, "split": "test", "instances": []}, out), oracle=True)
    assert e.value.reason == "oracle_not_a_system"
    assert not out.exists()


def test_the_test_split_run_refuses_an_oracle_plan(tmp_path):
    repo = _init(tmp_path / "repo")
    _commit_analysis_plan(repo)
    plan_path = repo / "oracle-plan.json"
    plan_path.write_text(json.dumps({"split": "test", "oracle": True, "instances": [{"label": "L3"}]}))
    with pytest.raises(RunRefused) as e:
        target_run(ALLOWED, plan_path, root=repo, run=_never)
    assert e.value.reason == "oracle_not_a_system"


def test_the_reference_set_inputs_refuse_an_oracle_plan():
    def never(*a):
        raise AssertionError("an oracle plan's instance was read")

    plan = {"oracle": True, "instances": [{"label": "L1", "eiaid": 1, "doc_sha256": "a" * 64}]}
    with pytest.raises(RunRefused) as e:
        build_insts(plan, {"system": "", "user": ""}, gt_for=never, pages_for=never, panel_for=never,
                    meta_for=never, eia_price_for=never, descriptor_for=never)
    assert e.value.reason == "oracle_not_a_system"


# --- the oracle plans: population, page lists, money, texts and validator --------------------------------------------
#
# Synthetic world (tests/test_retrieval_plans.py's, plus L7): L1 short tune on d1; L2 short and L6 long are holdout
# (utility 2); L4 long tune whose record's values are printed nowhere (no answer page); L7 long tune on the 10-page
# document D7 below. By hand from the filter's rule (a value printed once seeds its page; the region is each seed
# page +-1): D7 prints 11.25 cents (the record's energy rate 0.1125) only on page 3 and $14.00 (its customer charge)
# only on page 8, so its region is pages 2, 3, 4, 7, 8, 9 and its value pages 3 and 8. D1 prints $10.00 on page 1 and
# 10.0 cents on page 2: 10.0 is printed twice (no seed), 0.10 once (page 2), so the region is pages 1-2, and both
# print a value: value pages 1 and 2.

D7 = ["Rate book", "General terms", "Energy charge 11.25¢ per kWh", "Summer season June to September",
      "Definitions", "Riders", "Billing terms", "Customer charge $14.00 per month", "Payment terms", "Appendix"]
L7 = {"label": "L7", "eiaid": 1, "doc_sha256": "d7", "status": "gtr", "complexity": "TOU", "approx_tokens": 30_000,
      "n_pages": 10, "utility": "Synthetic Light", "sector": "Residential", "name": "Schedule seven"}
RECORDS = {"L1": {"fixedchargefirstmeter": 10.0, "energyratestructure": [[{"rate": 0.10}]]},
           "L4": {"fixedchargefirstmeter": 99.0},
           "L7": {"fixedchargefirstmeter": 14.0, "energyratestructure": [[{"rate": 0.1125}]]}}
VALUE_L7, REGION_L7, VALUE_L1 = [3, 8], [2, 3, 4, 7, 8, 9], [1, 2]
STEP_NAMES = ["oracle-value-pages-long-glm", "oracle-value-pages-long-deepseek", "oracle-region-long-glm",
              "oracle-region-long-deepseek", "oracle-value-pages-short-deepseek"]


def _oracle_world(tmp_path):
    root = _root(tmp_path)
    _write_bench(root, RSPLIT | {"instances": RSPLIT["instances"] | {"L7": "dev"}}, [*RROWS, L7])
    records = Spy(RECORDS.__getitem__)
    src = Sources(load_bench(root), _baselines_plan(root), desc, HOLDOUT, (DOCS | {"d7": D7}).__getitem__, root)
    return src, records


def _written(src):
    plans = {n: json.loads((src.root / oracle.plan_file(n)).read_text()) for n in STEP_NAMES}
    sidecars = {n: (src.root / oracle.pages_file(n)).read_bytes() for n in STEP_NAMES}
    return plans, sidecars


def test_the_writer_takes_the_tune_instances_with_an_answer_page_and_writes_their_pages_outside_the_plans(tmp_path):
    src, records = _oracle_world(tmp_path)
    totals = plan_oracle(src, records)
    assert sorted(records.calls) == ["L1", "L4", "L7"]  # the holdout's records (L2, L6) are never read
    plans, sidecars = _written(src)
    assert list(plans) == STEP_NAMES and list(totals["steps"]) == STEP_NAMES
    long_pop = plans[STEP_NAMES[0]]["population"]["long"]
    counts = ("in_group", "holdout_left_out", "no_answer_pages", "n", "value_pages_total", "region_pages_total")
    assert [long_pop[c] for c in counts] == [3, 1, 1, 1, 2, 6]
    for name in STEP_NAMES[:4]:
        assert [i["label"] for i in plans[name]["instances"]] == ["L7"]
    short = plans[STEP_NAMES[4]]
    assert [i["label"] for i in short["instances"]] == ["L1"]
    assert [c["model"] for c in short["calls_per_instance"]] == [DS]
    assert all("pages_sent" not in i for p in plans.values() for i in p["instances"])

    hand = {STEP_NAMES[0]: {"L7": VALUE_L7}, STEP_NAMES[1]: {"L7": VALUE_L7}, STEP_NAMES[2]: {"L7": REGION_L7},
            STEP_NAMES[3]: {"L7": REGION_L7}, STEP_NAMES[4]: {"L1": VALUE_L1}}
    for name, lists in hand.items():
        assert json.loads(sidecars[name]) == lists
        assert hashlib.sha256(sidecars[name]).hexdigest() == plans[name]["pages_sha256"]
        assert plans[name]["pages_sent_total"] == sum(len(p) for p in lists.values())
    plan_oracle(src, records)
    assert _written(src) == (plans, sidecars)  # a second run rewrites nothing

    template = prompt_mod.load_template(src.root / plan_mod.PROMPT_PATH)
    retry = plans[STEP_NAMES[0]]["prompt"]["retry_overhead_tokens_est"]
    settings = {GLM: {"reasoning": {"effort": "low"}, "max_tokens": 16384},
                DS: {"reasoning": {"enabled": False}, "max_tokens": 4096}}
    rows = {"L7": (L7, D7), "L1": (next(r for r in RROWS if r["label"] == "L1"), DOCS["d1"])}
    models = [GLM, DS, GLM, DS, DS]
    step_worst = []
    for name, model in zip(STEP_NAMES, models, strict=True):
        p = plans[name]
        assert p["models"] == {model: settings[model]} and p["oracle"] is True
        (label, pages), = hand[name].items()
        row, doc = rows[label]
        est = estimate_prompt_tokens(prompt_mod.build_messages(template, desc(row), doc, pages))
        assert p["instances"][0]["prompt_tokens_est"] == est
        w = worst(model, est, retry)
        assert p["worst_case_usd"]["total"] == pytest.approx(w, abs=1e-6)
        assert p["per_instance_cap_usd"] == math.ceil(w * 1e4) / 1e4
        step_worst.append(p["worst_case_usd"]["total"])
    for p in plans.values():
        assert [s["name"] for s in p["steps"]] == STEP_NAMES
        assert [s["worst_case_usd"] for s in p["steps"]] == step_worst
        assert p["steps_worst_case_total_usd"] == pytest.approx(sum(step_worst), abs=1e-6)


def test_the_decision_rule_is_the_pre_registered_text():
    assert oracle.DECISION_RULE == (
        "Population: every long tune instance (document over 20k tokens, holdout utilities left out) with at least "
        "one answer page. Context limits accuracy if, on that long population, the better oracle condition beats BM25 "
        "k = 5 by at least 10 points averaged over the two models, with both differences positive. One-sided exact "
        "McNemar is reported, not gating. A \"no\" is written \"the answer key's pages do not lift accuracy over "
        "BM25\", and \"context is not the limit\" only if the region oracle also fails to beat GLM's whole-document "
        "row. On \"no\", the oracle study closes with its report.")


def _rewrite(plan, root, lists, total=None):
    """Replace the plan's page-list file and pin the new one's sha256 (and its total, if given)."""
    text = oracle.pages_text(lists)
    (root / plan["pages_file"]).write_text(text)
    plan["pages_sha256"] = oracle.sha256_text(text)
    if total is not None:
        plan["pages_sent_total"] = total


def _to_deepseek(plan, root):
    plan["calls_per_instance"][0]["model"] = DS
    plan["models"] = {DS: dict(MODEL_SETTINGS[DS])}
    plan["worst_case_usd"] = plan_mod.worst_by_model(plan["instances"], [DS], plan["models"],
                                                     plan["prompt"]["retry_overhead_tokens_est"])
    plan["per_instance_cap_usd"] = oracle.cap_of(oracle.job_worsts(plan))


@pytest.mark.parametrize(("change", "problems"), [
    (lambda p, r: p.pop("oracle"), ["not_an_oracle_plan"]),
    (lambda p, r: p.update(split="test"), ["oracle_on_test"]),
    (lambda p, r: (r / p["pages_file"]).write_text('{"L7": [3, 9]}\n'), ["pages_sent_changed"]),
    (lambda p, r: (r / p["pages_file"]).unlink(), ["pages_sent_changed"]),
    (lambda p, r: _rewrite(p, r, {"L9": VALUE_L7}), ["pages_sent_changed"]),  # not the plan's instance
    (lambda p, r: _rewrite(p, r, {"L7": []}, total=0), ["pages_sent_invalid"]),
    (lambda p, r: _rewrite(p, r, {"L7": [3, 11]}), ["pages_sent_invalid"]),  # D7 has 10 pages
    (lambda p, r: _rewrite(p, r, {"L7": [8, 3]}), ["pages_sent_invalid"]),
    (lambda p, r: _rewrite(p, r, {"L7": [3, 3]}), ["pages_sent_invalid"]),
    (lambda p, r: _rewrite(p, r, {"L7": [3, 8, 9]}), ["pages_sent_invalid"]),  # total still 2
    (lambda p, r: p["instances"][0].update(pages_sent=VALUE_L7), ["pages_sent_in_plan"]),
    (lambda p, r: p.update(decision_rule=p["decision_rule"].replace("10 points", "5 points")), ["rules_changed"]),
    (lambda p, r: p.update(cached_jobs_free=False), ["rules_changed"]),
    (lambda p, r: p.update(per_instance_cap_usd=round(p["per_instance_cap_usd"] - 0.0001, 4)),
     ["per_instance_cap_mismatch"]),
    # the steps table still records step 1's GLM worst case
    (_to_deepseek, ["step_changed", "steps_changed"]),
    (lambda p, r: p.update(run_dir="runs/oracle-region-long-glm"), ["step_changed"]),
    (lambda p, r: p["instances"][0].update(approx_tokens=19_000), ["instance_group_mismatch"]),
    (lambda p, r: p["steps"].reverse(), ["steps_changed"]),
])
def test_the_oracle_plan_validator_catches_changes(tmp_path, change, problems):
    src, records = _oracle_world(tmp_path)
    plan_oracle(src, records)
    plans, _ = _written(src)
    split = src.bench.split["sha256"]
    assert {n: oracle.validate_oracle_plan(p, src.root, split) for n, p in plans.items()} == {n: [] for n in plans}
    p = plans[STEP_NAMES[0]]
    change(p, src.root)
    assert oracle.validate_oracle_plan(p, src.root, split) == problems


# --- an oracle plan through the existing runner (fake transport) -----------------------------------------------------


def _oracle_run(tmp_path, src, plan, transport, ledger):
    """The runner's inputs on the oracle world's root (where the plans' page-list files are)."""
    bench = src.bench
    rows = {r["label"]: r for r in [*RROWS, L7]}
    return RunDeps(plan=plan, split=bench.split, index=bench.index, bench_sha256=bench.sha256,
                   descriptor_of=lambda lab: desc(rows[lab]),
                   meta_of=lambda lab: Meta(utility_eia_id=rows[lab]["eiaid"], schedule_code=rows[lab]["name"].lower()),
                   load_pages=(DOCS | {"d7": D7}).__getitem__, client=_client(tmp_path, transport, ledger),
                   commit=lambda: ("c0ffee", False), out_dir=tmp_path / "run", root=src.root)


def _oracle_ledger(tmp_path):
    led = Ledger(tmp_path / "ledger.sqlite")
    led.set_budget(oracle.EXPERIMENT, 0.40)
    return led


def _hits(tmp_path):
    spans = tmp_path / "spans.jsonl"
    rows = [json.loads(line) for line in spans.read_text().splitlines()] if spans.exists() else []
    return [s for s in rows if s["kind"] == "prompt_instruction_hits"]


def test_an_oracle_run_sends_the_answer_pages_in_the_retrieval_format(tmp_path):
    src, records = _oracle_world(tmp_path / "w")
    plan_oracle(src, records)
    plan = _written(src)[0][STEP_NAMES[0]]  # value pages, long, GLM: L7
    led, t = _oracle_ledger(tmp_path), Fake()
    deps = _oracle_run(tmp_path, src, plan, t, led)
    out = run_dev(deps, workers=1, validate=oracle.validate_oracle_plan, oracle=True)
    assert (out["jobs"], out["calls"], out["complete"]) == (1, 2, True)  # attempt 0 and the schema retry
    user = t.calls[0]["messages"][1]["content"]
    assert [line for line in user.splitlines() if line.startswith("[page ")] == ["[page 3]", "[page 8]"]
    assert user.index("[page 3]\nEnergy charge 11.25") < user.index("[page 8]\nCustomer charge $14.00")
    assert "Summer season" not in user and "General terms" not in user  # region pages that print no value
    assert [(s["label"], s["pages_sent"], s["experiment"]) for s in _hits(tmp_path)] == [
        ("L7", VALUE_L7, oracle.EXPERIMENT)]
    assert led.totals(oracle.EXPERIMENT).committed_usd == pytest.approx(2 * (500 * 0.0356 + 300 * 0.0815) / 1e6)
    with pytest.raises(RunRefused) as e:
        run_dev(deps, validate=oracle.validate_oracle_plan, oracle=True)
    assert e.value.reason == "already_run" and len(t.calls) == 2


def test_dev_run_sends_an_oracle_plan_down_the_oracle_path_only(tmp_path, monkeypatch):
    plan = {"oracle": True, "run_dir": oracle.run_dir(STEP_NAMES[0]), "instances": []}
    frontier = {"oracle": True, "run_dir": "runs/frontier-rep-oracle-gpt", "instances": [],
                "frontier": {"step": "representative", "condition": "value_pages"}}
    seen = []
    monkeypatch.setattr(commands, "_run_deps", lambda *a: SimpleNamespace(env=None))
    monkeypatch.setattr(commands.run_mod, "run_dev", lambda deps, **kw: seen.append(kw) or {})
    for p in (plan, frontier):
        plan_path = tmp_path / "plan.json"
        plan_path.write_text(json.dumps(p))
        commands.dev_run(plan_path=plan_path)
    assert [(kw.get("oracle"), kw.get("validate")) for kw in seen] == [
        (True, oracle.validate_oracle_plan), (True, frontier_plans.validate_frontier_plan)]
    assert commands.plan_validator(plan) is oracle.validate_oracle_plan
    assert commands.plan_validator(plan | {"retrieval": {"k": 5}}) is oracle.validate_oracle_plan
    bm25 = {k: v for k, v in frontier.items() if k != "oracle"} | {"retrieval": {"k": 5}}
    assert commands.plan_validator(bm25) is frontier_plans.validate_frontier_plan


def _edit_pages(p, root):
    (root / p["pages_file"]).write_text('{"L7": [3, 9]}\n')


@pytest.mark.parametrize(("change", "refusal"), [
    (_edit_pages, ("pages_sent_changed", None)),  # the file changed after the plan pinned it
    (lambda p, r: _rewrite(p, r, {"L7": [3, 11]}), ("pages_sent_out_of_range", ["L7"])),  # D7 has 10 pages
    (lambda p, r: p.update(per_instance_cap_usd=0.0001), ("over_per_instance_cap", ["L7"])),
])
def test_an_oracle_run_refuses_changed_pages_and_an_over_cap_job_before_sending(tmp_path, change, refusal):
    src, records = _oracle_world(tmp_path / "w")
    plan_oracle(src, records)
    plan = _written(src)[0][STEP_NAMES[0]]
    change(plan, src.root)
    t = Fake()
    with pytest.raises(RunRefused) as e:
        run_dev(_oracle_run(tmp_path, src, plan, t, _oracle_ledger(tmp_path)), workers=1, validate=lambda *a: [],
                oracle=True)
    assert (e.value.reason, e.value.detail) == refusal
    assert t.calls == [] and not (tmp_path / "run" / "run_marker.json").exists()
    if refusal[0] != "over_per_instance_cap":  # the pages are checked before any prompt is built or logged
        assert _hits(tmp_path) == []


def test_a_job_cap_refuses_that_jobs_call_alone_and_holds_on_both_guards_or_neither(tmp_path):
    run = SliceGuard(1.0)
    job = CappedGuard(0.5, run)
    job.hold(0.3)
    assert (job.held_usd, run.held_usd) == (0.3, 0.3)
    with pytest.raises(InstanceCapExceeded):
        job.hold(0.3)
    assert (job.held_usd, run.held_usd) == (0.3, 0.3)
    job.release(0.3)
    assert (job.held_usd, run.held_usd) == (0.0, 0.0)
    small = CappedGuard(0.5, SliceGuard(0.2))
    with pytest.raises(SliceExhausted) as e:
        small.hold(0.3)
    assert not isinstance(e.value, InstanceCapExceeded)
    assert (small.held_usd, small.run.held_usd) == (0.0, 0.0)

    t, run, stop = Fake(), SliceGuard(1.0), threading.Event()
    client = _client(tmp_path, t, _oracle_ledger(tmp_path))
    settings = dict(MODEL_SETTINGS[DS])
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u" * 1000}]
    w = price_for(DS).worst_case_usd(estimate_prompt_tokens(msgs), settings["max_tokens"])

    def sender(cap):
        return ClientSender(client, oracle.EXPERIMENT, DS, settings, 0.0, 0, CappedGuard(cap, run), stop)

    refused = sender(w / 2)(msgs, 0)
    assert refused.status == "refused" and refused.error.startswith("InstanceCapExceeded")
    assert not stop.is_set() and run.held_usd == 0.0 and t.calls == []
    sent = sender(1.0)([msgs[0], {"role": "user", "content": "v" * 1000}], 0)
    assert sent.status == "ok" and len(t.calls) == 1


# --- the committed plan files ----------------------------------------------------------------------------------------

REPO = Path(__file__).resolve().parents[1]


def test_the_committed_oracle_plans_pass_their_rules_and_hold_the_tune_populations():
    split = json.loads((REPO / "bench-v0" / "split.json").read_text())["sha256"]
    plans = {n: json.loads((REPO / oracle.plan_file(n)).read_text()) for n in STEP_NAMES}
    assert {n: oracle.plan_problems(p, REPO, split) for n, p in plans.items()} == {n: [] for n in STEP_NAMES}
    long_labels = [[i["label"] for i in plans[n]["instances"]] for n in STEP_NAMES[:4]]
    assert len(long_labels[0]) == 39 and all(labels == long_labels[0] for labels in long_labels)
    assert len(plans[STEP_NAMES[4]]["instances"]) == 59  # 74 short dev instances, 15 of them on holdout utilities
    for p in plans.values():
        assert p["oracle"] is True
        assert all("pages_sent" not in i for i in p["instances"])
        assert p["steps_worst_case_total_usd"] == pytest.approx(sum(s["worst_case_usd"] for s in p["steps"]), abs=1e-6)
