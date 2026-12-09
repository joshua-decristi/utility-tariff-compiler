"""An energy-spec plan's run on the invented root of ``tests/test_energy_spec_plans.py`` with a fake transport: its
dispatch from ``dev_run`` and refusal of an oracle plan, the runtime modules' imports, a two-instance stage-1 run
with every answer-key loader made to raise, a slice stop and its resume, and a changed document refused before
anything is sent; its $0 score through ``dev-score``'s own-scorer dispatch: a key-for-key replay composed with an
invented GLM effort high B2 output, category drift refused, a missing cache row and a cap-refused call. No network, no
key, no spend."""

from __future__ import annotations

import ast
import contextlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from scripted_world import FLAT, ir_reply, write_bench
from scripted_world import client as make_client
from tariff_compiler import holdout, paths
from tariff_compiler.analysis import long_failures
from tariff_compiler.bench.plan import GLM
from tariff_compiler.compiler.baselines import Attempt
from tariff_compiler.devrun import commands
from tariff_compiler.devrun import reasoning_plans as rp
from tariff_compiler.devrun.run import RunDeps
from tariff_compiler.energy_spec import commands as spec_commands
from tariff_compiler.energy_spec import plans
from tariff_compiler.energy_spec import score as score_mod
from tariff_compiler.energy_spec.run import run_spec_plan
from tariff_compiler.engine.contract import Profile
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.runs import lifecycle, records
from tariff_compiler.runs.preflight import RunRefused, load_bench
from test_energy_spec_plans import DOCS, ROWS, SPLIT_SHA, _desc, _ran_representative, _world

SRC = Path(__file__).resolve().parents[1] / "src"
NOW = "2026-12-09T00:00:00+00:00"
PROMPT_TOKENS, COMPLETION_TOKENS = 100, 16384  # every fake reply's usage
CHARGE = rp.price_of(GLM).usage_usd(PROMPT_TOKENS, COMPLETION_TOKENS)


def _spec(page: int, quote: str, value: float, unit: str, name: str) -> dict[str, Any]:
    ev = {"page": page, "quote": quote}
    return {"schedule": {"name": name, "first_page": page, "last_page": page, "evidence": ev},
            "rates": [{"id": "r1", "value": value, "unit": unit, "charge_class": "base", "seasons": [],
                       "period": None, "tier": None, "label": "energy", "evidence": ev}]}


# One spec per stage-1 document, quoted from it: each passes every check, so each job makes one call.
REPLIES = {"d1": _spec(2, "Schedule A energy 9.0 cents per kWh", 9.0, "¢/kWh", "Schedule A"),
           "d2": _spec(2, "Summer energy 0.12 per kWh", 0.12, "$/kWh", "Schedule B")}


class Transport:
    """Answers each call with its document's clean spec; logs which document each call was for."""

    def __init__(self) -> None:
        self.docs: list[str] = []

    def post_json(self, url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
        user = body["messages"][1]["content"]
        doc = "d1" if "Schedule A energy" in user else "d2"
        self.docs.append(doc)
        return 200, {"choices": [{"message": {"content": json.dumps(REPLIES[doc])}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": PROMPT_TOKENS, "completion_tokens": COMPLETION_TOKENS},
                     "provider": "Relace"}


def _raise(*_a: Any, **_k: Any) -> Any:
    raise AssertionError("the run reached the answer key")


def _stage1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[plans.Sources, dict[str, Any]]:
    """The stage-1 plan (P1 on d1, P3 on d2), sized from a cheap representative so its sized $ fits a small headroom;
    then every answer-key loader raises."""
    src = _world(tmp_path)
    write_bench(src.root, {"sha256": SPLIT_SHA, "utilities": {"1": "dev", "2": "dev"},
                           "instances": dict.fromkeys(ROWS, "dev")}, [r | {"status": "gtr"} for r in ROWS.values()])
    listed = rp.price_of(GLM).usage_usd(1000, 1000)
    _ran_representative(src, [{"status": "ok", "prompt_tokens": 1000, "completion_tokens": 1000,
                               "charged_usd": listed, "cached": False, "error": ""}])
    monkeypatch.setattr(plans, "N_STAGE1", {"never_solved": 1, "always_solved": 1})
    monkeypatch.setattr(plans, "categories", lambda root, rescore: {"P1": "never_solved_energy", "P2": "other",
                                                                    "P3": "always_solved", "P4": "other"})
    plan = json.loads(json.dumps(plans.build_stage1_plan(src)))
    for target, name in ((plans, "categories"), (long_failures, "_sources"), (commands, "long_failure_outputs")):
        monkeypatch.setattr(target, name, _raise)
    return src, plan


def _deps(src: plans.Sources, tmp: Path, plan: dict[str, Any], transport: Transport, budget: float) -> RunDeps:
    b = load_bench(src.root)
    c = make_client(tmp, transport)
    c.prices = rp.plan_prices(plan)
    c.ledger.set_budget(plans.EXPERIMENT, budget)
    return RunDeps(plan=plan, split=b.split, index=b.index, descriptor_of=lambda lab: _desc(ROWS[lab]),
                   meta_of=lambda lab: None, load_pages=DOCS.__getitem__, client=c, bench_sha256=b.sha256,
                   out_dir=tmp / "out", root=src.root, commit=lambda: ("c0ffee", False), lock=holdout.load(src.root),
                   now=lambda: NOW)


def test_a_spec_plan_is_sent_to_its_own_runner_which_refuses_an_oracle_plan(tmp_path, monkeypatch) -> None:
    t = Transport()
    c = make_client(tmp_path, t)
    out = tmp_path / "out"
    monkeypatch.setattr(commands, "_run_deps", lambda *a: SimpleNamespace(plan=json.loads(path.read_text()),
                                                                           out_dir=out, env={}, client=c))

    def oracle_path(*a, **kw):
        raise AssertionError("an energy-spec plan went down the oracle path")

    monkeypatch.setattr(commands.run_mod, "run_dev", oracle_path)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"oracle": True, "energy_spec": {"stage": "stage1"}, "run_dir": "runs/x",
                                "instances": []}))
    with pytest.raises(RunRefused) as e:
        commands.dev_run(plan_path=path)
    assert e.value.reason == "oracle_not_a_system" and t.docs == [] and not out.exists()
    assert commands.plan_validator({"energy_spec": {}, "oracle": True}) is plans.validate_spec_plan
    assert commands._own_scorer({"energy_spec": {}}) is spec_commands.score


# --- the runtime modules import nothing that reads the answer key ----------------------------------------------------

RUNTIME = ("spec", "checks", "translate", "compose", "job", "run")
FORBIDDEN = ("tariff_compiler.ir.roundtrip", "tariff_compiler.data.urdb", "tariff_compiler.energy_spec.facts",
             "tariff_compiler.diagnosis.reasons", "tariff_compiler.analysis", "tariff_compiler.bench.gtr",
             "tariff_compiler.retrieval.recall")


def _forbidden_imports(source: str, module: str) -> set[str]:
    """The forbidden modules (or packages) a module imports directly in any form, absolute or relative."""
    package = module.rsplit(".", 1)[0]
    targets: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            targets |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                head = ".".join(base + ([node.module] if node.module else []))
            else:
                head = node.module or ""
            targets |= {head} | {f"{head}.{a.name}" for a in node.names}
    return {f for f in FORBIDDEN for t in targets if t == f or t.startswith(f + ".")}


def test_the_runtime_modules_import_no_answer_key_module() -> None:
    forms = {
        "from tariff_compiler.analysis import long_failures": True,
        "import tariff_compiler.analysis.long_failures as lf": True,
        "def f():\n    from tariff_compiler.ir import roundtrip": True,
        "from . import facts": True,
        "from ..diagnosis.reasons import differing_components": True,
        "from tariff_compiler.data import urdb": True,
        "from tariff_compiler.ir import model": False,
        "from . import translate": False,
        "from tariff_compiler.analysis_tools import x": False,
    }
    for source, expected in forms.items():
        assert bool(_forbidden_imports(source, "tariff_compiler.energy_spec.job")) is expected, source
    for name in RUNTIME:
        path = SRC / "tariff_compiler" / "energy_spec" / f"{name}.py"
        assert _forbidden_imports(path.read_text(), f"tariff_compiler.energy_spec.{name}") == set(), name


# --- a stage-1 run ----------------------------------------------------------------------------------------------------

def test_a_stage_one_run_completes_without_the_answer_key_and_records_codes_only(tmp_path, monkeypatch) -> None:
    src, plan = _stage1(tmp_path, monkeypatch)
    assert [i["label"] for i in plan["instances"]] == sorted(["P1", "P3"], key=plans.plan_mod.sha_order)
    t = Transport()
    deps = _deps(src, tmp_path, plan, t, 1.50)
    summary = run_spec_plan(deps, workers=2)
    marker = lifecycle.read_marker(deps.out_dir)
    assert marker["status"] == "completed" and marker["sized_usd"] == f"{plan['sizing']['sized_usd']:.6f}"
    assert sorted(p.relative_to(deps.out_dir / records.CALLS_DIR).as_posix()
                  for p in (deps.out_dir / records.CALLS_DIR).glob("*/*.json")) == [
        "P1/energy_spec.json", "P3/energy_spec.json"]
    assert sorted(t.docs) == ["d1", "d2"]
    assert {k: summary[k] for k in ("jobs", "complete", "calls", "finish_reasons", "cap_refused", "first_spec",
                                    "final_spec", "flagged", "completion_tokens", "unfinished")} == {
        "jobs": 2, "complete": True, "calls": {"ok": 2}, "finish_reasons": {"stop": 2}, "cap_refused": 0,
        "first_spec": 2, "final_spec": 2, "flagged": 0, "completion_tokens": 2 * COMPLETION_TOKENS,
        "unfinished": []}
    assert summary["charged_usd"] == pytest.approx(2 * CHARGE, abs=1e-12)
    text = (deps.out_dir / "calls" / "P3" / "energy_spec.json").read_text()
    rec = json.loads(text)
    assert (rec["label"], rec["group"], rec["stage"], rec["model"]) == ("P3", "long", "stage1", GLM)
    assert rec["attempts"][0]["problems"] == {} and rec["first_ok"] and rec["final_ok"] and rec["complete"]
    assert "Summer energy" not in text and "0.12" not in text  # no quote, no value


def test_a_slice_stop_leaves_a_fair_prefix_and_a_resume_sends_only_the_unfinished_job(tmp_path, monkeypatch) -> None:
    src, plan = _stage1(tmp_path, monkeypatch)
    first, second = plan["instances"]
    w1, w2 = (rp.price_of(GLM).worst_case_usd(i["prompt_tokens_est"], plans.SETTINGS["max_tokens"])
              for i in (first, second))
    budget = w2 + CHARGE / 2
    # The first job's call (w1) is held and settles to CHARGE; the second's then needs CHARGE + w2 > the headroom.
    assert w1 <= budget < CHARGE + w2 and plan["sizing"]["sized_usd"] <= budget
    t = Transport()
    deps = _deps(src, tmp_path, plan, t, budget)
    out = run_spec_plan(deps, workers=1)
    assert lifecycle.read_marker(deps.out_dir)["status"] == "started"
    assert out["complete"] is False and out["calls"] == {"ok": 1, "refused": 1}
    assert out["unfinished"] == [{"label": second["label"], "eiaid": 1}]
    saved = (deps.out_dir / "calls" / first["label"] / "energy_spec.json").read_text()
    cut = json.loads((deps.out_dir / "calls" / second["label"] / "energy_spec.json").read_text())
    assert cut["complete"] is False and cut["calls"][0]["error"].startswith("SliceExhausted")

    t.docs.clear()
    deps.client.ledger.set_budget(plans.EXPERIMENT, 1.50)
    run_spec_plan(deps, resume=True, workers=1)
    assert t.docs == [second["doc_sha256"]]
    assert (deps.out_dir / "calls" / first["label"] / "energy_spec.json").read_text() == saved
    assert lifecycle.read_marker(deps.out_dir)["status"] == "completed"


def test_a_document_that_changed_since_the_plan_is_refused_before_anything_is_sent(tmp_path, monkeypatch) -> None:
    src, plan = _stage1(tmp_path, monkeypatch)
    t = Transport()
    deps = _deps(src, tmp_path, plan, t, 1.50)
    deps.load_pages = lambda sha: [p + " more words" for p in DOCS[sha]] if sha == "d2" else DOCS[sha]
    with pytest.raises(RunRefused) as e:
        run_spec_plan(deps)
    assert (e.value.reason, e.value.detail, t.docs) == ("estimate_changed", ["P3"], [])
    assert lifecycle.read_marker(deps.out_dir) is None


# --- the $0 score -----------------------------------------------------------------------------------------------------
#
# Answer keys price energy flat (URDB form): P1 at 0.09 $/kWh (its document prints 9.0 cents), P3 at 0.12. GLM effort
# high B2's invented output prices energy at 0.20 on both, so B2 is wrong in energy only and the arm, which replaces
# B2's energy with the spec's, is correct.

CATS_ = {"P1": "never_solved_energy", "P2": "other", "P3": "always_solved", "P4": "other"}  # the plan's counts


@pytest.fixture(scope="module")
def engine():
    with BillEngine(cache_path=None, workers=1) as e:
        yield e


def _urdb(label: str, rate: float) -> dict[str, Any]:
    return {"label": label, "eiaid": 1, "sector": "Residential", "name": "Schedule",
            "energyratestructure": [[{"rate": rate}]], "energyweekdayschedule": FLAT, "energyweekendschedule": FLAT}


def _b2_records(root: Path) -> None:
    """B2's sample-0 GLM job for P1 and P3 in the comparison's first run: one ok attempt pricing energy at 0.20."""
    for label in ("P1", "P3"):
        a = Attempt(0, "ok", content=ir_reply(0.20, "$/kWh", ("energy", 2), fixed=False), finish_reason="stop",
                    cache_key=f"absent-{label}", prompt_tokens=1000, completion_tokens=1000)
        d = root / score_mod.B2_RUNS[0] / "calls" / label
        d.mkdir(parents=True)
        (d / "b2.json").write_text(json.dumps({"label": label, "eiaid": 1, "model": GLM, "sample_index": 0,
                                               "attempts": [a.as_dict()]}))


def _scored_run(src: plans.Sources, tmp: Path, plan: dict[str, Any]) -> RunDeps:
    """The stage-1 run in the plan's own run directory under the invented root, and B2's records beside it."""
    deps = _deps(src, tmp, plan, Transport(), 1.50)
    deps.out_dir = src.root / plan["run_dir"]
    run_spec_plan(deps, workers=1)
    _b2_records(src.root)
    return deps


def _score(src: plans.Sources, plan: dict[str, Any], engine: BillEngine, monkeypatch: pytest.MonkeyPatch,
           cats: dict[str, str]) -> tuple[dict[str, Any], dict[str, dict[str, Any]], commands.ScoreOutputs]:
    tmp = src.root.parent  # the test's tmp_path
    monkeypatch.setattr(paths, "ROOT", src.root)
    monkeypatch.setattr(paths, "RESPONSE_CACHE_DB", tmp / "cache.sqlite")
    monkeypatch.setattr(spec_commands, "BillEngine", lambda cache_path: contextlib.nullcontext(engine))
    monkeypatch.setattr(plans, "categories", lambda root, rescore: cats)
    np.save(tmp / "flat.npy", np.full(8760, 1.0))
    flat = [Profile("flat", str(tmp / "flat.npy"), np.full(8760, 1.0))]
    ctx = SimpleNamespace(gt={"P1": _urdb("P1", 0.09), "P3": _urdb("P3", 0.12)}, docs=DOCS,
                          rows=SimpleNamespace(descriptor=lambda lab: _desc(ROWS[lab]), meta=lambda lab: None),
                          panels={"Residential": flat}, table=SimpleNamespace(price=lambda u, s: None))
    out = commands.ScoreOutputs(tmp / "score" / "score.json", tmp / "score" / "items.jsonl",
                                tmp / "score" / "results.md")
    summary = spec_commands.score(plan, {"status": "completed"}, ctx, out)
    items = {r["label"]: r for r in map(json.loads, out.items.read_text().splitlines())}
    return summary, items, out


def test_the_score_replays_each_job_composes_it_with_b2_and_refuses_category_drift(tmp_path, monkeypatch,
                                                                                   engine) -> None:
    src, plan = _stage1(tmp_path, monkeypatch)
    deps = _scored_run(src, tmp_path, plan)

    with pytest.raises(RunRefused) as e:  # one population count differs from the plan's: nothing is scored
        _score(src, plan, engine, monkeypatch, CATS_ | {"P2": "never_solved_other"})
    assert e.value.reason == "category_counts_differ" and not (tmp_path / "score").exists()

    summary, items, out = _score(src, plan, engine, monkeypatch, CATS_)
    assert (summary["replay_mismatches"], summary["cache_misses"]) == (0, 0)
    assert {lab: (r["status"], r["b2_status"], r["energy_correct"], r["replay_matches"], r["cache_misses"],
                  r["sent"], r["category"]) for lab, r in items.items()} == {
        "P1": ("correct", "incorrect", {"spec": True, "fb": True, "b2": False}, True, 0, True, "never_solved_energy"),
        "P3": ("correct", "incorrect", {"spec": True, "fb": True, "b2": False}, True, 0, True, "always_solved")}
    p1 = items["P1"]
    assert p1["facts_final_spec"] == {"key_facts": 1, "matched_key": 1, "cand_facts": 1, "matched_cand": 1}
    assert (p1["value_recall_spec"], p1["value_recall_b2"], p1["value_recall_arm"]) == ([1, 1], [0, 1], [1, 1])
    assert p1["b2_usd"] == pytest.approx(rp.price_of(GLM).usage_usd(1000, 1000), abs=1e-12)
    assert summary["by_category"]["all"]["correct"]["k"] == 2 and summary["by_category"]["all"]["b2_correct"] == 0
    text = out.score.read_text() + out.results.read_text()
    assert "P1" not in text and "P3" not in text  # totals only

    rec = records.load(deps.out_dir)
    p3 = next(r for r in rec if r["label"] == "P3")
    with sqlite3.connect(deps.client.cache.path) as con:
        con.execute("DELETE FROM responses WHERE key=?", (p3["calls"][0]["cache_key"],))
    summary, items, _ = _score(src, plan, engine, monkeypatch, CATS_)
    assert (items["P3"]["cache_misses"], items["P3"]["replay_matches"]) == (1, False)
    assert (items["P1"]["cache_misses"], items["P1"]["replay_matches"]) == (0, True)
    assert (summary["replay_mismatches"], summary["cache_misses"]) == (1, 1)


def test_a_job_whose_call_its_cap_refused_scores_with_no_cache_lookup_and_no_spec(tmp_path, monkeypatch,
                                                                                  engine) -> None:
    src, plan = _stage1(tmp_path, monkeypatch)
    deps = _scored_run(src, tmp_path, plan)
    refused = {"status": "refused", "cache_key": None, "error": "InstanceCapExceeded: worst case over the cap"}
    path = deps.out_dir / "calls" / "P3" / plans.RECORD
    rec = json.loads(path.read_text())
    rec |= {"attempts": [rec["attempts"][0] | refused | {"charged_usd": 0.0}], "calls": [refused],
            "first_ok": False, "final_ok": False, "flagged": True, "cap_refused": 1}
    path.write_text(json.dumps(rec))
    _, items, _ = _score(src, plan, engine, monkeypatch, CATS_)
    p3 = items["P3"]
    assert (p3["cache_misses"], p3["replay_matches"], p3["cap_refused"], p3["sent"]) == (0, True, 1, False)
    # no spec: the arm is B2 without energy (B2 has no other charge, so no valid program); the fallback is B2 unchanged
    assert (p3["status"], p3["reason"], p3["fb_status"]) == ("compile_failed", "parse:v0_invalid", "incorrect")
    assert p3["location"] == {"class": "no_spec", "sub_kind": None, "flags": []}
    # pooled over every row (P3 counted as sent here): P3's key fact counts, unmatched, as in the report's rule
    assert (p3["facts_final_spec"], p3["facts_b2"]["key_facts"], items["P1"]["facts_final_spec"]["matched_key"]) == (
        None, 1, 1)
    rows = [items["P1"], p3 | {"sent": True}]
    pooled = score_mod.summarize(plan, rows, holdout.Lock(frozenset(), False))["by_category"]["all"]
    assert (pooled["facts_final_spec"]["recall"]["k"], pooled["facts_final_spec"]["recall"]["n"]) == (1, 2)
