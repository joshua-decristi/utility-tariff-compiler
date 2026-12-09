"""The dev-run commands, wired to the committed plans and the git-ignored data: the baselines run (``utc
plan-dev-run``, ``utc dev-run``, ``utc dev-score``) and the loop plan's runs (``utc plan-m4``, ``utc m4-loop-run``,
``utc m4-derive-n``, ``utc m4-b2n-run``, ``utc m4-dev-score``, ``utc m4-traces``). Tests drive the modules behind
them with synthetic inputs.

Dev instances only (every scorer re-checks the split before any document is loaded); outputs are counts, IDs and
reason codes; per-item rows go to the git-ignored ``items.jsonl`` of each run directory.
Dev-holdout lock (``holdout.py``): every per-item ID or trace the loop plan's commands print or
write is for a tune utility; holdout items are counted (``holdout_withheld``), never named.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import holdout, paths, pipeline
from tariff_compiler.bench.plan import DEEPSEEK, GLM, MODEL_SETTINGS
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.compiler.baselines import Attempt
from tariff_compiler.data import eia861, urdb
from tariff_compiler.devrun import frontier_plans, m4score, reasoning_plans, wiring
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun import run as run_mod
from tariff_compiler.devrun import score as score_mod
from tariff_compiler.engine.canon import NotScorable
from tariff_compiler.engine.contract import Profile, panel_from_dir
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.ir.importer import ImportFailed
from tariff_compiler.ir.project import ProjectionError
from tariff_compiler.ir.roundtrip import ir_leg
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.llm.client import OpenRouterClient
from tariff_compiler.llm.models import price_for
from tariff_compiler.orchestrator.machine import (
    REPLAY_CACHE_MISS,
    Config,
    Limits,
    Member,
    Orchestrator,
    OutcomeRecord,
    ReferenceSet,
    Tier,
)
from tariff_compiler.orchestrator.select import SPEC_PRICES, Comparator, contract_verdict
from tariff_compiler.orchestrator.trace import jsonable, load_spans, render_trace
from tariff_compiler.retrieval import oracle
from tariff_compiler.runs import lifecycle, preflight
from tariff_compiler.runs import records as call_records
from tariff_compiler.runs.preflight import RunRefused
from tariff_compiler.spike import wiring as spike_wiring
from tariff_compiler.verify.checks import Verification

# The baselines run's outputs.
DEV_SCORE = run_mod.DEV_DIR / "score.json"
DEV_ITEMS = run_mod.DEV_DIR / "items.jsonl"  # git-ignored: one row per (instance, model, baseline); IDs and codes
DEV_RESULTS = paths.ROOT / "docs" / "m3-dev-results.md"

# The loop plan's outputs.
SPANS = paths.SPANS_DIR / "m4-dev.jsonl"
SCORE = run_mod.M4_DIR / "score.json"
ITEMS = run_mod.M4_DIR / "items.jsonl"  # git-ignored
SPANS_DB = run_mod.M4_DIR / "spans.duckdb"  # git-ignored (*.duckdb)
TRACES = run_mod.M4_DIR / "traces"
RESULTS = paths.ROOT / "docs" / "m4-dev-results.md"


@dataclass(frozen=True)
class ScoreOutputs:
    """Where a scorer writes: its score JSON, its git-ignored per-item rows and its results page. ``dev()`` and
    ``loop()`` give the committed paths above, read when called."""

    score: Path
    items: Path
    results: Path

    @classmethod
    def dev(cls) -> ScoreOutputs:
        return cls(DEV_SCORE, DEV_ITEMS, DEV_RESULTS)

    @classmethod
    def loop(cls) -> ScoreOutputs:
        return cls(SCORE, ITEMS, RESULTS)


# --- plans and runs ---------------------------------------------------------------------------------------------------

def plan_dev_run(out: Path | None = None) -> dict[str, Any]:
    """The baselines plan, written to ``out`` (default ``plan.PLAN_PATH``)."""
    bench = wiring.pinned_bench()
    zip_sha = eia861.load_table().zip_sha256 if eia861.TABLE.exists() else None
    p = plan_mod.build_plan(bench.rows, bench.split, bench.index, descriptor_of=wiring.row_descriptor,
                            eia861_zip_sha256=zip_sha)
    pipeline.write_plan_once(plan_mod.PLAN_PATH if out is None else out, p)
    return {k: p[k] for k in ("selection", "worst_case_usd", "slice_usd", "models", "max_schema_retries")}


def plan_m4(out: Path | None = None) -> dict[str, Any]:
    """The loop plan, built from the committed baselines plan and written to ``out`` (default
    ``plan.LOOP_PLAN_PATH``)."""
    m3 = json.loads((paths.ROOT / plan_mod.PLAN_FILE).read_text())
    p = plan_mod.build_loop_plan(m3)
    pipeline.write_plan_once(plan_mod.LOOP_PLAN_PATH if out is None else out, p)
    return {k: p[k] for k in ("loop", "b2n", "combined_worst_case_usd", "combined_limit_usd")} | {"instances": len(p["instances"])}


def plan_frontier_probes(root: Path | None = None) -> dict[str, Any]:
    """The frontier models' probe plan, written once to ``frontier_plans.PROBE_PLAN`` under ``root`` (default the
    project root). No document is loaded. Totals only."""
    root = paths.ROOT if root is None else root
    p = frontier_plans.build_probe_plan(wiring.pinned_bench().split["sha256"])
    pipeline.write_plan_once(root / frontier_plans.PROBE_PLAN, p)
    return {"path": frontier_plans.PROBE_PLAN, "probes": [{k: e[k] for k in ("model", "variant", "out")}
                                                          for e in p["probes"]]}


def plan_reasoning_probes(root: Path | None = None) -> dict[str, Any]:
    """The reasoning-effort comparison's probe plan, written once to ``reasoning_plans.PROBE_PLAN`` under ``root``
    (default the project root). Reads plan files only, no document. Totals only."""
    root = paths.ROOT if root is None else root
    p = reasoning_plans.build_probe_plan(wiring.pinned_bench().split["sha256"], root)
    pipeline.write_plan_once(root / reasoning_plans.PROBE_PLAN, p)
    return {"path": reasoning_plans.PROBE_PLAN, "not_run": p["not_run"], "cell_exclusions": p["cell_exclusions"],
            "probes": [{k: e[k] for k in ("model", "variant", "reasoning", "out")} for e in p["probes"]]}


def plan_reasoning_representative(src: reasoning_plans.ReasoningSources | None = None) -> dict[str, Any]:
    """$0: the reasoning-effort comparison's representative-tariff plans (``reasoning_plans.
    build_representative_plans``), each written once to ``prereg/`` under ``src.root``. Default ``src``: the committed
    files under the project root, on the pinned bench (no document is loaded). Totals only."""
    if src is None:
        src = reasoning_plans.load_sources(paths.ROOT, wiring.pinned_bench().split["sha256"])
    out: dict[str, Any] = {"plans": {}, "excluded": {}}
    for name, plan in reasoning_plans.build_representative_plans(src).items():
        pipeline.write_plan_once(src.root / reasoning_plans.plan_file(name), plan)
        model = plan["calls_per_instance"][0]["model"]
        out["plans"][name] = {"path": reasoning_plans.plan_file(name), "model": model,
                              "settings": plan["models"][model], "worst_case_usd": plan["worst_case_usd"],
                              "per_instance_cap_usd": plan["per_instance_cap_usd"], "slice_usd": plan["slice_usd"]}
        out["excluded"] = plan["reasoning_effort"]["excluded"]
    return out


def plan_reasoning_subset(src: reasoning_plans.ReasoningSources | None = None) -> dict[str, Any]:
    """$0: the reasoning-effort comparison's subset plans (``reasoning_plans.build_subset_plans``) sized from the
    representative runs' measured cost, each written once to ``prereg/`` under ``src.root``. Default ``src``: the
    committed files under the project root, on the pinned bench (no document is loaded). Totals only: the sizing
    block, and per plan its model, settings, instance count and money."""
    if src is None:
        src = reasoning_plans.load_sources(paths.ROOT, wiring.pinned_bench().split["sha256"])
    plans = reasoning_plans.build_subset_plans(src, reasoning_plans.measure(src))
    out: dict[str, Any] = {"plans": {}}
    for name, plan in plans.items():
        pipeline.write_plan_once(src.root / reasoning_plans.plan_file(name), plan)
        model = plan["calls_per_instance"][0]["model"]
        out["plans"][name] = {"path": reasoning_plans.plan_file(name), "model": model,
                              "settings": plan["models"][model], "instances": len(plan["instances"]),
                              "worst_case_usd": plan["worst_case_usd"], "sized_usd": plan["sizing"]["sized_usd"],
                              "slice_usd": plan["slice_usd"], "per_instance_cap_usd": plan["per_instance_cap_usd"]}
        out["sizing"] = {k: v for k, v in plan["sizing"].items() if k != "sized_usd"}
    return out


def plan_frontier_representative(src: frontier_plans.FrontierSources | None = None) -> dict[str, Any]:
    """$0: the representative-tariff plans (``frontier_plans.build_representative_plans``), each written once to
    ``prereg/`` under ``src.root``, then (value pages) its page lists to the git-ignored file it pins. Default
    ``src``: the committed files under the project root, on the pinned bench (no document is loaded). Totals only."""
    if src is None:
        src = frontier_plans.load_sources(paths.ROOT, wiring.pinned_bench().split["sha256"])
    out: dict[str, Any] = {"plans": {}}
    for name, (plan, lists) in frontier_plans.build_representative_plans(src).items():
        _write_frontier_plan(src.root, plan, lists)
        out["plans"][name] = {"path": frontier_plans.plan_file(name), "model": plan["calls_per_instance"][0]["model"],
                              "settings": plan["frontier"]["settings"], "worst_case_usd": plan["worst_case_usd"],
                              "per_instance_cap_usd": plan["per_instance_cap_usd"], "slice_usd": plan["slice_usd"]}
        out["excluded"] = plan["frontier"]["excluded"]
    return out


def _write_frontier_plan(root: Path, plan: Mapping[str, Any], lists: Mapping[str, list[int]] | None) -> None:
    """A frontier plan written once, then (value pages) its page lists to the git-ignored file it pins."""
    pipeline.write_plan_once(root / frontier_plans.plan_file(plan["name"]), plan)
    if lists is not None:
        side = root / plan["pages_file"]
        side.parent.mkdir(parents=True, exist_ok=True)
        side.write_text(oracle.pages_text(lists))


def plan_frontier_subset(src: frontier_plans.FrontierSources | None = None) -> dict[str, Any]:
    """$0: the subset plans (``frontier_plans.build_subset_plans``) sized from the representative runs' measured cost,
    each written once to ``prereg/`` under ``src.root`` with its page lists (value pages). Default ``src``: the
    committed files under the project root, on the pinned bench (no document is loaded). Totals only: the sizing
    block, and per plan its model, settings, instance count and money."""
    if src is None:
        src = frontier_plans.load_sources(paths.ROOT, wiring.pinned_bench().split["sha256"])
    plans = frontier_plans.build_subset_plans(src, frontier_plans.measure(src))
    out: dict[str, Any] = {"plans": {}}
    for name, (plan, lists) in plans.items():
        _write_frontier_plan(src.root, plan, lists)
        out["plans"][name] = {"path": frontier_plans.plan_file(name), "model": plan["calls_per_instance"][0]["model"],
                              "settings": plan["models"], "instances": len(plan["instances"]),
                              "worst_case_usd": plan["worst_case_usd"], "sized_usd": plan["sizing"]["sized_usd"],
                              "slice_usd": plan["slice_usd"], "per_instance_cap_usd": plan["per_instance_cap_usd"]}
        out["sizing"] = {k: v for k, v in plan["sizing"].items() if k != "sized_usd"}
    return out


def baseline_plan_path(name: str, fallback: bool = False) -> Path:
    path = paths.ROOT / plan_mod.BASELINE_PLANS[name][0]
    return path.with_name(path.stem + plan_mod.FALLBACK_SUFFIX + path.suffix) if fallback else path


def plan_baselines(fallback: bool = False) -> dict[str, Any]:
    """The two further baseline plans (Qwen on the short documents; all three models on the long ones), written once
    to ``prereg/`` (the fallback variants, with Qwen's pre-stated fallback settings, only when asked). Totals only."""
    bench = wiring.pinned_bench()
    m3 = json.loads((paths.ROOT / plan_mod.PLAN_FILE).read_text())
    plans = plan_mod.build_baseline_plans(bench.rows, bench.split, bench.index, m3, descriptor_of=wiring.row_descriptor,
                                          holdout_utilities=holdout.load().holdout, fallback=fallback)
    out = {}
    for name, p in plans.items():
        pipeline.write_plan_once(baseline_plan_path(name, fallback), p)
        dropped = plan_mod.shrunk([c["model"] for c in p["calls_per_instance"]], p["worst_case_usd"], p["shrink_order"],
                                  p["slice_usd"])
        out[name] = {"path": str(baseline_plan_path(name, fallback).relative_to(paths.ROOT)), "n": len(p["instances"]),
                     "holdout_instances": p["selection"]["holdout_instances"], "worst_case_usd": p["worst_case_usd"],
                     "ceiling_usd": p["slice_usd"], "dropped_if_shrunk_to_ceiling": dropped}
    return out


def _run_deps(plan_path: Path, out_dir: Path, client: OpenRouterClient | None, spans: Path) -> run_mod.RunDeps:
    from tariff_compiler.llm.client import default_client

    plan = json.loads(plan_path.read_text())
    bench = preflight.load_bench(paths.ROOT)
    rows = wiring.InstanceRows.of(bench, plan)
    return run_mod.RunDeps(plan=plan, split=bench.split, index=bench.index, descriptor_of=rows.descriptor,
                           meta_of=rows.meta, load_pages=spike_wiring.pages_loader(),
                           client=client or default_client(spans, prices=reasoning_plans.plan_prices(plan)),
                           bench_sha256=bench.sha256, out_dir=out_dir,
                           root=paths.ROOT)


def dev_deps(client: OpenRouterClient | None = None) -> run_mod.RunDeps:
    return _run_deps(plan_mod.PLAN_PATH, run_mod.DEV_DIR, client, paths.SPANS_DIR / "m3-dev.jsonl")


def m4_deps(client: OpenRouterClient | None = None) -> run_mod.RunDeps:
    return _run_deps(plan_mod.LOOP_PLAN_PATH, run_mod.M4_DIR, client, SPANS)


def plan_validator(plan: Mapping[str, Any]) -> lifecycle.Validator:
    """A further plan's own validator: a workers plan's (it names its workers), a code-mode plan's (it names its
    sandbox, and its agent), an agent plan's (it names its agent), the agent's equal-spend baseline's, a retrieval
    plan's (it names its retrieval) or a further baseline plan's. An agent or code-mode run validates its plan itself
    (``agent.run.run_agent_plan``); this serves the scorer. An oracle plan's is the oracle validator, before any
    other, except a frontier plan's (value pages or BM25), which is the frontier validator. A reasoning-effort plan's
    is its own, before any other but a scoped or energy-spec plan's, which are checked first."""
    from tariff_compiler.agent.code_plans import validate_code_plan
    from tariff_compiler.agent.plans import EQUAL_SPEND_PLAN, validate_agent_plan, validate_equal_spend_plan
    from tariff_compiler.energy_spec.plans import validate_spec_plan
    from tariff_compiler.retrieval.oracle import validate_oracle_plan
    from tariff_compiler.retrieval.plans import validate_retrieval_plan
    from tariff_compiler.scoped.plans import validate_scoped_plan
    from tariff_compiler.workers.plans import validate_workers_plan

    if "scoped" in plan or "energy_spec" in plan or "reasoning_effort" in plan or "frontier" in plan \
            or preflight.is_oracle(plan):
        return (validate_scoped_plan if "scoped" in plan
                else validate_spec_plan if "energy_spec" in plan
                else reasoning_plans.validate_reasoning_plan if "reasoning_effort" in plan
                else frontier_plans.validate_frontier_plan if "frontier" in plan else validate_oracle_plan)
    if "workers" in plan:
        return validate_workers_plan
    if "sandbox" in plan:
        return validate_code_plan
    if "agent" in plan:
        return validate_agent_plan
    if plan.get("run_dir") == EQUAL_SPEND_PLAN[1]:
        return validate_equal_spend_plan
    return validate_retrieval_plan if "retrieval" in plan else plan_mod.validate_baseline_plan


def _agent_scored(plan: Mapping[str, Any]) -> bool:
    """An agent plan or the agent's equal-spend baseline: scored by ``agent.commands.score``."""
    from tariff_compiler.agent.plans import EQUAL_SPEND_PLAN

    return "agent" in plan or plan.get("run_dir") == EQUAL_SPEND_PLAN[1]


def _own_scorer(plan: Mapping[str, Any]) -> Callable[..., dict[str, Any]] | None:
    """The scorer of a plan scored by its own package (energy spec, scoped, workers, agent), else None."""
    if "energy_spec" in plan:
        from tariff_compiler.energy_spec import commands as spec_commands

        return spec_commands.score
    if "scoped" in plan:
        from tariff_compiler.scoped import commands as scoped_commands

        return scoped_commands.score
    if "workers" in plan:
        from tariff_compiler.workers import commands as workers_commands

        return workers_commands.score
    if _agent_scored(plan):
        from tariff_compiler.agent import commands as agent_commands

        return agent_commands.score
    return None


def dev_run(resume: bool = False, workers: int = 4, plan_path: Path | None = None, shrink: bool = False,
            env: Mapping[str, str] | None = None, loop_part: str = run_mod.LOOP) -> dict[str, Any]:
    """The baselines run, or (``plan_path``) a further baseline, retrieval, agent, workers, scoped or loop plan run
    into its own ``run_dir`` under its own validator; ``shrink`` applies that plan's shrink order when its worst case
    does not fit. ``env``: what a test-split plan is checked against (None: nothing, so the lifecycle refuses such a
    plan). ``loop_part``: which of a loop plan's two runs (``loop``, then ``b2n``). An oracle plan runs on the oracle
    path of ``run_dev`` under its validator (the oracle diagnostic's, or the frontier one), and nowhere else; a scoped
    or energy-spec plan goes to its own runner before that branch, so that runner's refusal of an oracle plan
    applies."""
    if plan_path is None:
        return run_mod.run_dev(dev_deps(), resume=resume, workers=workers)
    plan = json.loads(plan_path.read_text())
    deps = _run_deps(plan_path, paths.ROOT / plan["run_dir"], None, paths.SPANS_DIR / f"{Path(plan['run_dir']).name}.jsonl")
    deps.env = dict(env or {})
    if "scoped" in plan or "energy_spec" in plan:
        from tariff_compiler.energy_spec import commands as spec_commands
        from tariff_compiler.scoped import commands as scoped_commands

        runner = scoped_commands.run if "scoped" in plan else spec_commands.run
        return runner(deps, resume=resume, workers=workers)
    if preflight.is_oracle(plan):
        return run_mod.run_dev(deps, resume=resume, workers=workers, validate=plan_validator(plan), shrink=shrink,
                               oracle=True)
    if "loop" in plan and "b2n" in plan:
        if loop_part not in (run_mod.LOOP, run_mod.B2N):
            raise RunRefused("unknown_loop_part", loop_part)
        run = run_mod.run_loop if loop_part == run_mod.LOOP else run_mod.run_b2n
        return run(deps, resume=resume, workers=workers)
    if "workers" in plan or "agent" in plan:
        from tariff_compiler.agent import commands as agent_commands
        from tariff_compiler.workers import commands as workers_commands

        own = workers_commands.run if "workers" in plan else agent_commands.run
        return own(deps, resume=resume, workers=workers, shrink=shrink)
    return run_mod.run_dev(deps, resume=resume, workers=workers, validate=plan_validator(plan), shrink=shrink)


def target_run(env: Mapping[str, str], plan_path: Path | None, *, root: Path | None = None, resume: bool = False,
               workers: int = 4, shrink: bool = False, loop_part: str = run_mod.LOOP,
               run: Callable[..., dict[str, Any]] | None = None) -> dict[str, Any]:
    """The test-split run: refuses ``test_not_allowed`` (naming every missing condition) before anything else is read,
    then ``run_plan_not_given``, ``not_a_test_plan`` (a plan without ``"split": "test"``: dev has ``dev-run``) and
    ``oracle_not_a_system`` (an oracle plan never runs on the test split), then
    hands the plan to the runner of its kind (``run``, ``dev_run`` by default), whose lifecycle checks the gate again
    and the rest: pinned bench, the plan's own validator, test instances only, committed tree, worst case against the
    run slice and the sub-budget's headroom, the run marker, per-call records and resume."""
    root = paths.ROOT if root is None else root
    if reasons := preflight.target_refusals(env, root):
        raise preflight.refuse_test_run(reasons)
    if plan_path is None:
        raise RunRefused("run_plan_not_given")
    plan = json.loads(plan_path.read_text())
    if not preflight.targets_test(plan):
        raise RunRefused("not_a_test_plan")
    preflight.refuse_oracle(plan)
    return (run or dev_run)(resume=resume, workers=workers, plan_path=plan_path, shrink=shrink, env=env,
                            loop_part=loop_part)


def loop_run(resume: bool = False, workers: int = 4) -> dict[str, Any]:
    return run_mod.run_loop(m4_deps(), resume=resume, workers=workers)


def b2n_run(resume: bool = False, workers: int = 4) -> dict[str, Any]:
    return run_mod.run_b2n(m4_deps(), resume=resume, workers=workers)


# --- scoring ----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class _Scoring:
    """What a scorer reads, once the plan has passed its checks."""

    table: eia861.PriceTable
    docs: dict[str, list[str]]
    gt: dict[str, dict[str, Any]]  # label -> URDB record
    rows: wiring.InstanceRows
    panels: dict[str, list[Profile]]


def _scoring(plan: dict[str, Any], pins: Mapping[str, Any], validate: lifecycle.Validator | None = None) -> _Scoring:
    """The checks, in order, before any document is loaded: the bench pin, the plan's own validator (if given), the
    dev re-check and the EIA-861 table against the zip ``pins`` (the baselines plan) names; then the documents, the
    GT records, the instance rows and the panels."""
    bench = wiring.pinned_bench()
    if validate is not None and (problems := validate(plan, paths.ROOT, bench.split["sha256"])):
        raise RunRefused("plan_invalid", problems)
    if bad := preflight.check_dev(plan, bench.split, bench.index):
        raise RunRefused("non_dev_instance", bad)
    table = eia861.load_table()
    if table.zip_sha256 != pins["v5_source"]["eia861_zip_sha256"]:
        raise RunRefused("eia861_table_differs_from_plan")
    docs = preflight.load_documents(plan, spike_wiring.pages_loader())
    wanted = {i["label"] for i in plan["instances"]}
    gt = {r["label"]: urdb.row_to_urdb_json(r) for r in urdb.iter_snapshot_rows() if r.get("label") in wanted}
    panels = pipeline.sector_panels(panel_from_dir)
    return _Scoring(table, docs, gt, wiring.InstanceRows.of(bench, plan), panels)


def _dropped(marker: Mapping[str, Any]) -> list[str]:
    """The models a run marker says ``--shrink`` dropped (none made a call)."""
    return [m for m in str(marker.get("dropped_models") or "").split(",") if m]


def baseline_outputs(plan: Mapping[str, Any]) -> ScoreOutputs:
    """Where a further baseline plan's score goes: its run directory's score.json, items.jsonl and results.md."""
    d = paths.ROOT / plan["run_dir"]
    return ScoreOutputs(d / "score.json", d / "items.jsonl", d / "results.md")


def dev_score(allow_incomplete: bool = False, outputs: ScoreOutputs | None = None, plan_path: Path | None = None
              ) -> dict[str, Any]:
    """The baselines run's score, written to ``outputs`` (default ``ScoreOutputs.dev()``); or (``plan_path``) a
    further baseline or retrieval plan's, from its run directory (default ``baseline_outputs``), checked by its own
    validator and without the models its run dropped. A further plan's score adds ``by_length``
    (``score.by_length``: its B2 rows by document length, compared across arms on the same instances). An oracle
    plan's score carries ``oracle_label``, which its results page prints under the title. A workers, agent, scoped
    or energy-spec plan is scored by its own package's ``score`` after the same checks."""
    run_dir, validate = run_mod.DEV_DIR, None
    plan = json.loads((plan_mod.PLAN_PATH if plan_path is None else plan_path).read_text())
    if plan_path is not None:
        run_dir, validate = paths.ROOT / plan["run_dir"], plan_validator(plan)
        outputs = baseline_outputs(plan) if outputs is None else outputs
    outputs = ScoreOutputs.dev() if outputs is None else outputs
    marker = lifecycle.read_marker(run_dir)
    if marker is None:
        raise RunRefused("no_dev_run")
    if not lifecycle.completed(marker) and not allow_incomplete:
        raise RunRefused("dev_run_incomplete", {"status": marker["status"]})
    ctx = _scoring(plan, plan, validate)
    if plan_path is not None and (own := _own_scorer(plan)) is not None:
        return own(plan, marker, ctx, outputs)
    if dropped := _dropped(marker):
        plan = plan | {"calls_per_instance": [c for c in plan["calls_per_instance"] if c["model"] not in dropped]}
    records, replay = wiring.load_records(run_dir, ResponseCache(paths.RESPONSE_CACHE_DB))
    with BillEngine(cache_path=paths.BILL_CACHE_DB) as engine:
        items = score_mod.score_dev(plan, records, gt_for=ctx.gt.__getitem__, pages_for=ctx.docs.__getitem__,
                                    panel_for=ctx.panels.__getitem__, engine=engine, meta_for=ctx.rows.meta,
                                    eia_price_for=ctx.table.price)
    summary = score_mod.summarize(items, records)
    if plan_path is not None:
        summary["by_length"] = score_mod.by_length(plan, items, records)
    run = {"commit": marker.get("commit"), "status": marker["status"], "plan_sha256": marker.get("plan_sha256"),
           "cache_replay": replay} | ({"dropped_models": dropped} if dropped else {})
    summary["run"] = run
    if preflight.is_oracle(plan):
        summary["oracle_label"] = preflight.ORACLE_LABEL
    outputs.score.parent.mkdir(parents=True, exist_ok=True)
    outputs.score.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    with open(outputs.items, "w") as f:
        for r in items:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    outputs.results.write_text(score_mod.render(summary, run))
    return summary


def _completed_loop() -> Mapping[str, Any]:
    """The loop run's marker; refuses ``loop_not_completed`` (with the status it has) unless that run completed."""
    m = lifecycle.read_marker(run_mod.M4_DIR / run_mod.LOOP)
    if lifecycle.completed(m):
        return m
    raise RunRefused("loop_not_completed", {"status": None if m is None else m.get("status")})


def _sources(cache: ResponseCache, with_b2n: bool) -> tuple[m4score.Sources, dict[str, Any]]:
    m3_recs, m3_replay = wiring.load_records(run_mod.DEV_DIR, cache)
    m3 = {(r["label"], r["model"]): r for r in m3_recs if r["sample_index"] == 0}
    loop = {rec["label"]: rec for rec in call_records.load(run_mod.M4_DIR / run_mod.LOOP)}
    b2n: dict[tuple[str, int], dict[str, Any]] = {}
    b2n_replay = None
    if with_b2n:
        recs, b2n_replay = wiring.load_records(run_mod.M4_DIR / run_mod.B2N, cache)
        b2n = {(r["label"], r["sample_index"]): r for r in recs}
    return m4score.Sources(cache, m3, loop, b2n), {"m3": m3_replay, "b2n": b2n_replay, "loop_records": len(loop)}


def _context() -> tuple[plan_mod.LoopPlan, plan_mod.DevPlan, dict[str, str], list[m4score.Inst]]:
    """The loop plan and the baselines plan it was built from, each parsed once its checks have passed, the prompt
    template and the scored instances."""
    plan = json.loads(plan_mod.LOOP_PLAN_PATH.read_text())
    m3plan = json.loads((paths.ROOT / plan_mod.PLAN_FILE).read_text())
    ctx = _scoring(plan, m3plan, plan_mod.validate_loop_plan)
    loop_plan = plan_mod.LoopPlan.from_json(plan)
    template = prompt_mod.load_template(paths.ROOT / loop_plan.prompt_path)
    insts = m4score.build_insts(plan, template, gt_for=ctx.gt.__getitem__, pages_for=ctx.docs.__getitem__,
                                panel_for=ctx.panels.__getitem__, meta_for=ctx.rows.meta,
                                eia_price_for=ctx.table.price, descriptor_for=ctx.rows.descriptor)
    return loop_plan, plan_mod.DevPlan.from_json(m3plan), template, insts


def derive_n(out: Path | None = None) -> m4score.Derivation:
    """$0: R_max and n by the plan's rules; writes them to ``out`` (default runs/m4-dev/derivation.json, read by
    ``utc m4-b2n-run``)."""
    loop_marker = _completed_loop()
    plan, _, template, insts = _context()
    src, replay = _sources(ResponseCache(paths.RESPONSE_CACHE_DB), with_b2n=False)
    with BillEngine(cache_path=paths.BILL_CACHE_DB) as engine:
        der = m4score.derive(plan, insts, src, template, engine)
    der |= {"loop_commit": loop_marker.get("commit"), "record_replay": replay}
    _withhold_ids(der, insts, holdout.load())
    out = run_mod.M4_DIR / run_mod.DERIVATION if out is None else out
    out.write_text(json.dumps(jsonable(der), indent=2, sort_keys=True) + "\n")
    return der


def m4_score(outputs: ScoreOutputs | None = None) -> dict[str, Any]:
    """The loop plan's score, written to ``outputs`` (default ``ScoreOutputs.loop()``)."""
    outputs = ScoreOutputs.loop() if outputs is None else outputs
    loop_marker = _completed_loop()
    b2n_marker = lifecycle.read_marker(run_mod.M4_DIR / run_mod.B2N)
    with_b2n = lifecycle.completed(b2n_marker)
    plan, m3plan, template, insts = _context()
    cache = ResponseCache(paths.RESPONSE_CACHE_DB)
    src, replay = _sources(cache, with_b2n)
    saved_path = run_mod.M4_DIR / run_mod.DERIVATION
    saved = json.loads(saved_path.read_text()) if saved_path.exists() else None
    with BillEngine(cache_path=paths.BILL_CACHE_DB) as engine:
        der = m4score.derive(plan, insts, src, template, engine)
        _withhold_ids(der, insts, holdout.load())
        tau = m4score.choose_tau(plan, m3plan, insts, src, template, engine, der["r_max"])
        n = der["n"] if lifecycle.completed(b2n_marker) and b2n_marker.get("n") == der["n"] else None
        items = [m4score.score_instance(i, src, plan, m3plan, template, engine, r_max=der["r_max"], n=n,
                                        tau=tau["tau_v4"]) for i in insts]
    summary = m4score.summarize(items)
    spans = load_spans([SPANS], SPANS_DB) if SPANS.exists() else {}
    runs = {"loop": {k: loop_marker.get(k) for k in ("commit", "status", "resumes")},
            "b2n": None if b2n_marker is None else {k: b2n_marker.get(k) for k in ("commit", "status", "n", "resumes")}}
    meta = {"runs": runs, "cache_misses": dict(src.misses), "record_replay": replay,
            "derivation_matches_saved": None if saved is None else (saved.get("r_max"), saved.get("n")) == (der["r_max"], der["n"]),
            "spans_by_kind": spans}
    out: dict[str, Any] = jsonable(summary | {"derivation": der, "tau": tau, "meta": meta})
    outputs.score.parent.mkdir(parents=True, exist_ok=True)
    outputs.score.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    with open(outputs.items, "w") as f:
        for it in items:
            f.write(json.dumps(jsonable(it), sort_keys=True) + "\n")
    outputs.results.write_text(m4score.render(out, out["derivation"], out["tau"], meta))
    return out


def _withhold_ids(der: m4score.Derivation, insts: list[m4score.Inst], lock: holdout.Lock) -> None:
    """The derivation's per-item ID list names tune instances only while the lock is on; holdout ones are counted."""
    eiaid = {i.label: i.plan.get("eiaid") for i in insts}
    ids = lock.report_ids(der["replay_differs_from_run"], eiaid.get)
    der["replay_differs_from_run"] = ids["tune"]
    der["replay_differs_from_run_holdout_withheld"] = ids["holdout_withheld"]


# --- error breakdown --------------------------------------------------------------------------------------------------

BREAKDOWN = paths.ROOT / "runs" / "dev-diagnosis" / "error-breakdown.json"
MISSES = paths.ROOT / "runs" / "dev-diagnosis" / "verifier-misses.json"


def error_breakdown(out: Path | None = None, index: Path | None = None, misses_out: Path | None = None
                    ) -> dict[str, Any]:
    """$0: the error breakdown of the baselines run and the loop plan's runs (``diagnosis/breakdown.py``), at the
    parameters the committed loop score holds (R_max, n, tau_v4). Refuses ``differs_from_committed_score`` if the
    re-scored outputs do not give that score's correct counts. Writes the committed results to ``out`` (default
    ``BREAKDOWN``) and ``misses_out`` (the verifier misses, ``diagnosis/misses.py``; default ``MISSES``), and the
    git-ignored saved-output index to ``index`` (default ``diagnosis.outputs.INDEX``)."""
    from tariff_compiler.diagnosis import breakdown, misses, outputs

    committed = json.loads(SCORE.read_text())
    r_max, tau = committed["derivation"]["r_max"], committed["tau"]["tau_v4"]
    b2n = committed["meta"]["runs"].get("b2n") or {}
    n = b2n.get("n") if b2n.get("status") == "completed" else None
    loop_marker = _completed_loop()
    plan, m3plan, template, insts = _context()
    src, _ = _sources(ResponseCache(paths.RESPONSE_CACHE_DB), with_b2n=n is not None)
    rows: list[dict[str, Any]] = []
    with BillEngine(cache_path=paths.BILL_CACHE_DB) as engine:
        for inst in insts:
            io = m4score.score_instance_outputs(inst, src, plan, m3plan, template, engine, r_max=r_max, n=n, tau=tau)
            rows += breakdown.diagnose(inst, io, engine)
    differs = sorted(c for c, t in committed["table"].items() if t.get("n")
                     and sum(r["config"] == c and r["status"] == "correct" for r in rows)
                     != t["correct_at_full_coverage"]["k"])
    if differs:
        raise RunRefused("differs_from_committed_score", differs)
    m3_marker = lifecycle.read_marker(run_mod.DEV_DIR) or {}
    sources = {"m3-dev": {"commit": m3_marker.get("commit"), "status": m3_marker.get("status")},
               "m4-dev": {"loop_commit": loop_marker.get("commit"), "b2n_commit": b2n.get("commit"), "r_max": r_max,
                          "n": n, "tau_v4": tau}, "loop_score": "runs/m4-dev/score.json"}
    lock = holdout.load()
    summary = breakdown.summarize(rows, lock, sources)
    out = BREAKDOWN if out is None else out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (MISSES if misses_out is None else misses_out).write_text(
        json.dumps(misses.summarize(rows, lock), indent=2, sort_keys=True) + "\n")
    outputs.write(rows, index)
    return summary


# --- baselines by document length, with two- and three-family agreement ------------------------------------------------

BASELINES_SUMMARY = paths.ROOT / "runs" / "dev-baselines" / "summary.json"


def dev_baselines(out: Path | None = None) -> dict[str, Any]:
    """$0: every model's retry baseline (B2, sample 0) on dev by document length, with two- and three-family V4 and
    the verifier scores built on them (``diagnosis/baselines.py``), from the baselines run and whichever further
    baseline plans have run (``utc dev-run --plan``); a run that has not happened is ``not_run``. Outputs are scored
    by the baselines scorer's own loop (``score.scores``). Refuses ``differs_from_committed_score`` if the baselines
    run's B2 correct counts are not the committed score's. Writes aggregates only to ``out`` (default
    ``BASELINES_SUMMARY``)."""
    from tariff_compiler.diagnosis import baselines as bl

    m3 = json.loads(plan_mod.PLAN_PATH.read_text())
    sources = [("m3-dev", "short", run_mod.DEV_DIR, m3, None)]
    for name, group in (("qwen-short", "short"), ("long", "long")):
        plan = json.loads(baseline_plan_path(name).read_text())
        sources.append((Path(plan["run_dir"]).name, group, paths.ROOT / plan["run_dir"], plan,
                        plan_mod.validate_baseline_plan))
    info: dict[str, Any] = {}
    cache = ResponseCache(paths.RESPONSE_CACHE_DB)
    with BillEngine(cache_path=paths.BILL_CACHE_DB) as engine:
        runs = []
        for name, group, run_dir, plan, validate in sources:
            marker = lifecycle.read_marker(run_dir)
            if marker is None:
                info[name] = None
                continue
            dropped = _dropped(marker)
            info[name] = {"status": marker.get("status"), "commit": marker.get("commit"), "dropped_models": dropped,
                          "group": group}
            ctx = _scoring(plan, plan, validate)
            records, _ = wiring.load_records(run_dir, cache)
            kept = plan | {"calls_per_instance": [c for c in plan["calls_per_instance"]
                                                  if c["model"] not in dropped and c["sample_index"] == 0]}
            runs.append((group, score_mod.scores(kept, records, gt_for=ctx.gt.__getitem__,
                                                 pages_for=ctx.docs.__getitem__, panel_for=ctx.panels.__getitem__,
                                                 engine=engine, meta_for=ctx.rows.meta,
                                                 eia_price_for=ctx.table.price, baselines=("B2",))))
        rows, ran = bl.collect(runs, lambda probes: Comparator(contract_verdict(engine, probes)))
    if differs := bl.differs_from_committed(rows, json.loads(DEV_SCORE.read_text())["table"]):
        raise RunRefused("differs_from_committed_score", differs)
    summary = bl.summarize(rows, ran) | {"sources": info}
    out = BASELINES_SUMMARY if out is None else out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


# --- the long-document failures' wrong outputs ---------------------------------------------------------------------

def long_failure_outputs(population_plan: Mapping[str, Any], sources: Sequence[tuple[str, str, Collection[str]]]
                         ) -> dict[tuple[str, str, str], dict[str, Any]]:
    """$0: per source ``(run directory, model, labels)``, each label's retry-baseline (B2, sample 0) output re-scored
    from the response cache by the baselines scorer's own loop (``score.scores``), keyed ``(run, model, label)``:
    its status and reason and, when wrong, its reason codes (``breakdown.assignment``), the program components that
    differ from GT and whether it matches a sibling's program (another population instance of the same document).
    The population plan is checked and loaded first; refuses ``outside_population`` (with the count) for a label
    outside it. Nothing is written or printed."""
    from tariff_compiler.diagnosis import breakdown, reasons

    pop = dict(population_plan)
    ctx = _scoring(pop, population_plan, None)
    doc_of = {i["label"]: i["doc_sha256"] for i in pop["instances"]}
    gts: dict[str, dict[str, Any]] = {}
    for label in doc_of:
        try:
            gts[label] = ir_leg(ctx.gt[label])
        except (ImportFailed, ProjectionError, NotScorable):
            continue  # the scorer skips it too (GtUnavailable)
    for _, _, labels in sources:
        if outside := len(set(labels) - doc_of.keys()):
            raise RunRefused("outside_population", outside)
    cache = ResponseCache(paths.RESPONSE_CACHE_DB)
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    with BillEngine(cache_path=paths.BILL_CACHE_DB) as engine:
        for run, model, labels in sources:
            plan = json.loads((paths.ROOT / "prereg" / f"{Path(run).name}-plan.json").read_text())
            wanted = set(labels)
            restricted = plan | {"instances": [i for i in plan["instances"] if i["label"] in wanted],
                                 "calls_per_instance": [c for c in plan["calls_per_instance"]
                                                        if c["model"] == model and c["sample_index"] == 0]}
            records, _ = wiring.load_records(paths.ROOT / run, cache)
            for s in score_mod.scores(restricted, records, gt_for=ctx.gt.__getitem__, pages_for=ctx.docs.__getitem__,
                                      panel_for=ctx.panels.__getitem__, engine=engine, meta_for=ctx.rows.meta,
                                      eia_price_for=ctx.table.price, baselines=("B2",)):
                if isinstance(s, score_mod.GtUnavailable):
                    continue
                label, status, reason = s.inst.label, s.score.status, s.score.reason
                row: dict[str, Any] = {"status": status, "reason": reason}
                if status in ("incorrect", "compile_failed"):
                    gt = gts[label]
                    canon = s.score.checks.canon if s.score.checks is not None else None
                    pages = ctx.docs[s.inst.doc_sha256]
                    row |= breakdown.assignment(status, reason, gt, canon, s.probes, pages, engine).to_json()
                    if status == "incorrect":
                        assert canon is not None  # an incorrect verdict needs a runnable program
                        siblings = [gts[y] for y, d in doc_of.items() if d == doc_of[label] and y != label and y in gts]
                        row |= {"components": list(reasons.differing_components(gt, canon)),
                                "sibling_match": reasons.sibling_match(gt, siblings, canon)}
                    else:
                        row |= {"components": [], "sibling_match": None}
                out[run, model, label] = row
    return out


# --- reports ----------------------------------------------------------------------------------------------------------

CAUSES = paths.ROOT / "runs" / "dev-diagnosis" / "model-read-causes.json"
ERROR_REPORT = paths.ROOT / "docs" / "dev-error-breakdown.md"
BASELINES_REPORT = paths.ROOT / "docs" / "dev-baselines.md"


def dev_reports() -> dict[str, Any]:
    """$0: ``docs/dev-error-breakdown.md`` and ``docs/dev-baselines.md`` from the committed result files (and the
    model-read causes file once it exists); nothing is re-scored."""
    from tariff_compiler.diagnosis import report

    bd, misses = json.loads(BREAKDOWN.read_text()), json.loads(MISSES.read_text())
    causes = json.loads(CAUSES.read_text()) if CAUSES.exists() else None
    ERROR_REPORT.write_text(report.render_error_breakdown(bd, misses, causes))
    BASELINES_REPORT.write_text(report.render_baselines(json.loads(BASELINES_SUMMARY.read_text())))
    merged = report.merge_causes(bd["model_read_queue"], causes)
    return {"written": [str(p.relative_to(paths.ROOT)) for p in (ERROR_REPORT, BASELINES_REPORT)],
            "model_read_causes": {"present": merged["present"], "accepted": len(merged["accepted"]),
                                  "rejected": merged["rejected"], "queued": len(bd["model_read_queue"])}}


# --- traces -----------------------------------------------------------------------------------------------------------

def item_eiaid(it: m4score.ScoredItem) -> Any:
    """The utility of a scored item (its rows carry it); None if it cannot be told (then it is withheld)."""
    rows = it.get("rows") or []
    return rows[0].get("eiaid") if rows else None


def pick_traces(items: list[m4score.ScoredItem], lock: holdout.Lock) -> dict[str, m4score.ScoredItem | None]:
    """The first tune instance (label order) meeting each rule; while the dev-holdout lock is on, holdout items are
    filtered out before any rule is tried. A repair that fixed a real error: B1 GLM (the loop's attempt 0) is not
    correct, the loop's best guess is correct, and the loop repaired. A correct abstain: the full system abstained
    and its best guess is not correct. A replay that ended ``replay_cache_miss`` (a call the run never made) shows
    no decision of the system and is never picked."""
    def row(it: m4score.ScoredItem, c: str) -> m4score.Row:
        return next(r for r in it["rows"] if r["config"] == c)
    repair = abstain = None
    tune, _ = lock.tune_only(items, item_eiaid)
    for it in sorted(tune, key=lambda x: x["label"]):
        if "loop_outcome" not in it:
            continue
        loop_miss = it["loop_outcome"]["reason"] == REPLAY_CACHE_MISS
        full_miss = it["full_outcome"]["reason"] == REPLAY_CACHE_MISS
        if repair is None and not loop_miss and row(it, f"B1|{GLM}")["status"] != "correct" \
                and row(it, "loop")["status"] == "correct" and any(t["to"] == "Repair" for t in it["loop_outcome"]["transitions"]):
            repair = it
        if abstain is None and not full_miss and it["full_outcome"]["decision"] == "abstain" \
                and row(it, "full_system")["status"] != "correct":
            abstain = it
    return {"repair_fixed": repair, "correct_abstain": abstain}


class _Script:
    def __init__(self, replies: list[str]) -> None:
        self.replies, self.n = replies, 0

    def __call__(self, messages: list[dict[str, str]], k: int) -> Attempt:
        r = self.replies[min(self.n, len(self.replies) - 1)]
        self.n += 1
        return Attempt(k, "ok", content=r, finish_reason="stop", prompt_tokens=8000, completion_tokens=2000)


def fake_escalation() -> OutcomeRecord:
    """An escalation path on fake senders and a fake comparator (no client, no transport, no money): the mid model is
    never called by the paid runs; this shows the machine's path only."""
    def verify(a: Attempt, v5_on: bool) -> Verification:
        v = Verification("ok", canon={"id": a.content})
        if a.content.startswith("v2"):
            v.v2_failures, v.problems = 1, ["provenance (V2): value_not_in_quote at /energy/0/tiers/0/prices/0"]
        return v

    def verdict(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, float]:
        r = {frozenset(("cheap", "ds")): 3.7, frozenset(("mid", "ds")): 0.4}.get(frozenset((a["id"], b["id"])), 9.0)
        return r <= 1.0, r

    def priced(model: str) -> tuple[float, float, int]:  # (in, out) list $ per 1M tokens and max_tokens of a member
        p = price_for(model)
        return p.usd_per_m_in, p.usd_per_m_out, MODEL_SETTINGS[model]["max_tokens"]

    first = [{"role": "system", "content": "(fake)"}, {"role": "user", "content": "(fake document)"}]
    members = [Member(plan_mod.FAMILIES[GLM], GLM, _Script(["glm"]), *priced(GLM)),
               Member(plan_mod.FAMILIES[DEEPSEEK], DEEPSEEK, _Script(["ds"]), *priced(DEEPSEEK))]
    refs = ReferenceSet(members, {}, first, None, verify, retry_overhead=0, b2=lambda send: [send(first, 0)])
    mid = "openai/gpt-6.1-terra"
    tiers = [Tier("cheap", GLM, plan_mod.FAMILIES[GLM], _Script(["v2", "cheap"]), *priced(GLM)),
             Tier("mid", mid, "openai", _Script(["mid"]), *SPEC_PRICES[mid], 4096)]
    template = prompt_mod.load_template(paths.ROOT / plan_mod.PROMPT_PATH)
    cfg = Config("full_system_fake", 1, v4=True, v5=False, tau_v4=0.0, limits=Limits(20, 10.0, 60.0))
    return Orchestrator(cfg, tiers, template, first, verify, references=refs, comparator=Comparator(verdict),
                        label="synthetic").run().as_dict()


def m4_traces(lock: holdout.Lock | None = None, items_path: Path | None = None, traces_dir: Path | None = None
              ) -> dict[str, Any]:
    """Static HTML traces for tune instances only while the dev-holdout lock is on (holdout items are counted), read
    from the loop plan's scored items (default ``ITEMS``) and written to ``traces_dir`` (default ``TRACES``)."""
    lock = lock or holdout.load()
    items_path = ITEMS if items_path is None else items_path
    traces_dir = TRACES if traces_dir is None else traces_dir
    if not items_path.exists():
        raise RunRefused("no_m4_score")
    items = [json.loads(line) for line in items_path.read_text().splitlines() if line.strip()]
    traces_dir.mkdir(parents=True, exist_ok=True)
    picked = pick_traces(items, lock)
    out: dict[str, Any] = {"holdout_withheld": lock.tune_only(items, item_eiaid)[1], "lock_on": lock.locked}
    for name, it in picked.items():
        if it is None:
            out[name] = None
            continue
        outcome, cfg = (it["loop_outcome"], "loop") if name == "repair_fixed" else (it["full_outcome"], "full_system")
        row = next(r for r in it["rows"] if r["config"] == cfg)
        verdict = {k: row.get(k) for k in ("status", "reason", "disagreement_vs_gt", "v4", "S", "S_prime")}
        title = {"repair_fixed": "Repair that fixed a real error", "correct_abstain": "Correct abstain"}[name]
        why = {"repair_fixed": "B1 GLM (attempt 0) was not correct; the loop's output is correct",
               "correct_abstain": "the full system abstained; its best guess is not correct"}[name]
        (traces_dir / f"{name}.html").write_text(render_trace(outcome, title=title, label=it["label"], why=why, verdict=verdict))
        out[name] = it["label"]
    (traces_dir / "escalation_fake.html").write_text(render_trace(
        fake_escalation(), title="Escalation (fake transport)", label="synthetic",
        why="cheap V4 over tau, escalation to mid, mid output agrees with a reference",
        banner="FAKE TRANSPORT: synthetic replies and a fake comparator. Escalation to mid is never run in this "
               "project's paid runs; the guard refuses the mid model."))
    out["escalation_fake"] = "synthetic"
    return out
