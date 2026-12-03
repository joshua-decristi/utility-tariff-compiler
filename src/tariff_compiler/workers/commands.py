"""The workers' commands, wired to the pinned bench, the extracted pages, the committed plans and the response cache.
Plans ($0, each written once to ``prereg/``): ``utc plan-workers-tune`` and, once the tune run has completed, ``utc
plan-workers-holdout``. Runs and scores are the existing runner's (``utc dev-run --plan``, ``utc dev-score --plan``),
which hand a workers plan to ``run`` and ``score`` here. ``utc dev-workers-report`` writes ``docs/dev-workers.md``;
``utc rate-sheet-counts`` prints the shape of the rate sheet one committed output would give the critic (numbers
only).

Dev instances only: every plan and score re-checks the split before a document is loaded. Outputs are IDs, counts
and numbers; holdout instances appear in totals only.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tariff_compiler import holdout, paths, pipeline
from tariff_compiler.agent import commands as agent_commands
from tariff_compiler.agent import prompt as agent_prompt
from tariff_compiler.agent import score as agent_score
from tariff_compiler.bench.plan import DEEPSEEK
from tariff_compiler.compiler.baselines import Attempt, final_attempt
from tariff_compiler.compiler.parse import parse_ir
from tariff_compiler.devrun import plan as dev_plan
from tariff_compiler.devrun import run as dev_run
from tariff_compiler.devrun import wiring
from tariff_compiler.engine.contract import panel_from_dir
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.runs import lifecycle, preflight
from tariff_compiler.runs import records as call_records
from tariff_compiler.runs.preflight import RunRefused
from tariff_compiler.spike import wiring as spike_wiring
from tariff_compiler.workers import plans, rate_sheet, report
from tariff_compiler.workers import run as run_mod
from tariff_compiler.workers import score as score_mod
from tariff_compiler.workers.instance import Material

if TYPE_CHECKING:
    from tariff_compiler.devrun.commands import ScoreOutputs, _Scoring

REPORT = Path("docs/dev-workers.md")
SINGLE_WHOLE, SINGLE_RETRIEVAL = ("runs/m3-dev",), ("runs/retrieval-default",)
AGENT_V1 = ("prereg/agent-tune-v1-plan.json", "runs/agent-tune-v1")


def _sources(root: Path) -> plans.Sources:
    bench = wiring.pinned_bench()
    baselines_plan = json.loads((root / dev_plan.PLAN_FILE).read_text())
    return plans.Sources(bench, holdout.load(root).holdout, baselines_plan, wiring.row_descriptor,
                         spike_wiring.pages_loader(), root)


def _clean_prompts(src: plans.Sources) -> None:
    """Refuses a worker prompt with a line copied from any bench document (a count only)."""
    load = spike_wiring.pages_loader()
    docs = []
    for sha in sorted({r["doc_sha256"] for r in src.bench.rows if r.get("doc_sha256")}):
        try:
            docs.append(load(sha))
        except preflight.DocumentUnavailable:
            continue
    for path in (plans.LOCATOR_PROMPT, plans.CRITIC_PROMPT):
        if found := agent_prompt.document_text_lines((src.root / path).read_text(), docs):
            raise RunRefused("prompt_has_document_text", {"prompt": path, "lines": found})


def _write(plan_file: str, plan: dict[str, Any], root: Path, out: Path | None) -> dict[str, Any]:
    target = root / plan_file if out is None else out
    pipeline.write_plan_once(target, plan)
    return {"path": str(target), "n": len(plan["instances"]), "long": plan["selection"]["long"],
            "holdout_instances": plan["selection"]["holdout_instances"], "worst_case_usd": plan["worst_case_usd"],
            "ceiling_usd": plan["slice_usd"], "holdout_reserve_usd": plan["holdout_reserve_usd"],
            "shrink_order": plan["shrink_order"],
            "problems": plans.validate_workers_plan(plan, root, plan["split_sha256"])}


def plan_workers_tune(out: Path | None = None, root: Path | None = None) -> dict[str, Any]:
    """$0: the tune plan, written once to ``prereg/`` (or ``out``)."""
    root = paths.ROOT if root is None else root
    src = _sources(root)
    _clean_prompts(src)
    return _write(plans.TUNE_PLAN[0], plans.build_tune_plan(src), root, out)


def plan_workers_holdout(out: Path | None = None, root: Path | None = None) -> dict[str, Any]:
    """$0, once the tune run has completed: the holdout plan at that run's settings."""
    root = paths.ROOT if root is None else root
    marker = lifecycle.read_marker(root / plans.TUNE_PLAN[1])
    if not lifecycle.completed(marker):
        raise RunRefused("tune_not_completed", plans.TUNE_PLAN[1])
    assert marker is not None
    tune = json.loads((root / plans.TUNE_PLAN[0]).read_text())
    repairs = 0 if marker.get(run_mod.DROPPED_REPAIR) else tune["workers"]["machine"]["critic_repairs"]
    facts = {"plan": plans.TUNE_PLAN[0], "plan_sha256": marker.get("plan_sha256"), "critic_repairs": repairs,
             "dropped_instances": marker.get("dropped_instances", 0)}
    return _write(plans.HOLDOUT_PLAN[0], plans.build_holdout_plan(_sources(root), repairs, facts), root, out)


# --- runs and scores (``utc dev-run --plan`` and ``utc dev-score --plan`` hand workers plans here) ------------------

def run(deps: dev_run.RunDeps, *, resume: bool, workers: int, shrink: bool) -> dict[str, Any]:
    with BillEngine(cache_path=paths.BILL_CACHE_DB) as engine:
        tooling = run_mod.ToolDeps(pipeline.sector_panels(panel_from_dir), engine.bills)
        return run_mod.run_workers_plan(deps, tooling, resume=resume, workers=workers, shrink=shrink)


def replay(plan: Mapping[str, Any], marker: Mapping[str, Any], root: Path, material_for: Any, bills: Any
           ) -> score_mod.Replay:
    """How the scorer replays each instance: the run's settings (the critic repair as its marker says)."""
    repair = bool(plan["workers"]["machine"]["critic_repairs"]) and not marker.get(run_mod.DROPPED_REPAIR)
    return score_mod.Replay(lambda inst: plans.settings_of(plan, root, int(repair),
                                                           plans.job_worst(inst["worst_usd"], repair)),
                            material_for, bills)


def comparisons(workers_rows: Sequence[Mapping[str, Any]], instances: list[Mapping[str, Any]], c: agent_score.Context,
                cache: ResponseCache, root: Path) -> dict[str, Any]:
    """The single call (whole document, retrieval top 5) and the agent with prompt v1 on ``instances`` (the workers'
    scored ones), by length: per arm its own rows (``arm``) and the workers' rows on exactly the instances that arm
    scored (``workers``), so each pair is compared on the same instances."""
    arms: dict[str, list[dict[str, Any]]] = {}
    for key, dirs in (("single_whole", SINGLE_WHOLE), ("single_retrieval", SINGLE_RETRIEVAL)):
        existing = agent_commands.existing_b2(root, cache, dirs)
        cc = agent_score.Context(c.gt_for, c.pages_for, c.panel_for, c.meta_for, c.eia_price_for, c.engine, existing)
        arms[key] = agent_score.baseline_rows(instances, DEEPSEEK, cc, 1)
    plan_file, run_dir = AGENT_V1
    if (root / plan_file).exists() and (root / run_dir / "calls").exists():
        agent_plan = json.loads((root / plan_file).read_text())
        wanted = {i["label"] for i in instances}
        agent_plan = agent_plan | {"instances": [i for i in agent_plan["instances"] if i["label"] in wanted]}
        arms["agent_v1"], _ = agent_score.agent_rows(agent_plan, call_records.load(root / run_dir), c, cache)
    out: dict[str, Any] = {}
    for key, rows in arms.items():
        both = {r["label"] for r in rows if r["status"] in score_mod.SCORED}
        out[key] = {"arm": agent_score.by_length(rows),
                    "workers": score_mod.by_length([r for r in workers_rows if r["label"] in both])}
    return out


@dataclass(frozen=True)
class Scoring:
    """What a workers run is scored with: the scorer's context, each instance's material, the response cache, the
    project root (the committed runs the comparisons read) and the holdout lock."""

    c: agent_score.Context
    material_for: Callable[[Mapping[str, Any]], Material]
    cache: ResponseCache
    root: Path
    lock: holdout.Lock


def scored(plan: Mapping[str, Any], marker: Mapping[str, Any], recs: list[dict[str, Any]], sc: Scoring
           ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """A workers run's rows and summary, each instance replayed as its marker says the run ran (the comparison arms
    on the same instances for a tune plan; the marker's facts under ``run``)."""
    rp = replay(plan, marker, sc.root, sc.material_for, sc.c.engine.bills)
    rows = score_mod.rows(plan, recs, sc.c, rp, sc.cache)
    summary = score_mod.summarize(plan, rows, recs, sc.lock)
    if plan["kind"] == "tune":
        labels = set(summary["scored_labels"])
        summary["comparisons"] = comparisons(rows, [i for i in plan["instances"] if i["label"] in labels], sc.c,
                                             sc.cache, sc.root)
    summary["run"] = {"commit": marker.get("commit"), "status": marker["status"],
                      "plan_sha256": marker.get("plan_sha256"),
                      **{k: marker[k] for k in ("dropped_instances", run_mod.DROPPED_REPAIR) if k in marker}}
    return rows, summary


def score(plan: dict[str, Any], marker: Mapping[str, Any], ctx: _Scoring, outputs: ScoreOutputs) -> dict[str, Any]:
    """A workers plan's score, written to ``outputs``."""
    cache = ResponseCache(paths.RESPONSE_CACHE_DB)
    root = paths.ROOT
    recs = call_records.load(root / plan["run_dir"])

    def material_for(inst: Mapping[str, Any]) -> Material:
        desc = ctx.rows.descriptor(inst["label"])
        return Material(inst["label"], ctx.docs[inst["doc_sha256"]], desc, ctx.rows.meta(inst["label"]),
                        ctx.panels[desc["sector"]])

    with BillEngine(cache_path=paths.BILL_CACHE_DB) as engine:
        c = agent_score.Context(ctx.gt.__getitem__, ctx.docs.__getitem__, ctx.panels.__getitem__, ctx.rows.meta,
                                ctx.table.price, engine)
        rows, summary = scored(plan, marker, recs, Scoring(c, material_for, cache, root, holdout.load()))
    outputs.score.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    with open(outputs.items, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    outputs.results.write_text(report.results_page(plan, summary))
    return summary


def first_tune_sheet(records: list[dict[str, Any]], dev: set[str], lock: holdout.Lock, model: str
                     ) -> dict[str, Any] | None:
    """The rate sheet's counts for the first dev tune instance, in sha256(label) order, whose saved B2 output of
    ``model`` parses: the model and the sheet's counts only (``rate_sheet.counts``), never the sheet or which
    instance it was."""
    tune, _ = lock.tune_only([r for r in records if r["label"] in dev and r["model"] == model
                              and r.get("sample_index", 0) == 0], lambda r: r.get("eiaid"))
    for r in sorted(tune, key=lambda r: dev_plan.sha_order(r["label"])):
        a = final_attempt([Attempt.from_json(x) for x in r["attempts"]], "B2")
        parsed = None if a is None else parse_ir(a.content, a.finish_reason, None)
        if parsed is not None and parsed.program is not None:
            return {"model": model, **rate_sheet.counts(rate_sheet.render(parsed.program))}
    return None


def rate_sheet_counts(run_dir: str = "runs/m3-dev", model: str = DEEPSEEK) -> dict[str, Any]:
    """$0: the rate sheet the critic would read for one dev tune instance's committed single-call output (replayed
    from the response cache), as counts of lines and sections only."""
    bench = wiring.pinned_bench()
    dev = {lab for lab, side in bench.split["instances"].items() if side == "dev"}
    recs, _ = wiring.load_records(paths.ROOT / run_dir, ResponseCache(paths.RESPONSE_CACHE_DB))
    return {"run": run_dir, "first_tune": first_tune_sheet(recs, dev, holdout.load(), model)}


def workers_report(out: Path | None = None, root: Path | None = None) -> dict[str, Any]:
    """$0: ``docs/dev-workers.md`` (default ``out``) from the committed plans and scores; a run not made yet is 'not
    run yet'."""
    root = paths.ROOT if root is None else root
    page, facts = report.render(report.Inputs.read(root))
    target = root / REPORT if out is None else out
    target.write_text(page)
    return facts
