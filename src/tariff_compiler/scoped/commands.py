"""The scoped arms' commands, wired to the pinned bench, the extracted pages and the committed plans. Plans ($0, each
written once to ``prereg/``, or under ``--out``): ``utc plan-scoped-representative``, then, once the representative
runs are in, ``utc plan-scoped-subset``, and once those are scored, ``utc plan-scoped-holdout``. A scoped plan
runs through ``utc dev-run --plan`` (``run``) and is scored at $0 through ``utc dev-score --plan`` (``score``).
Outputs are names, counts and money only.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tariff_compiler import holdout, paths, pipeline
from tariff_compiler.agent import prompt as agent_prompt
from tariff_compiler.agent import score as agent_score
from tariff_compiler.analysis import scoped_report
from tariff_compiler.compiler import prompt as ir_prompt
from tariff_compiler.data import urdb
from tariff_compiler.devrun import run as dev_run
from tariff_compiler.devrun import wiring
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.runs import preflight, records
from tariff_compiler.runs.preflight import RunRefused
from tariff_compiler.scoped import job, parts, plans
from tariff_compiler.scoped import run as run_mod
from tariff_compiler.scoped import score as score_mod
from tariff_compiler.spike import wiring as spike_wiring

if TYPE_CHECKING:
    from tariff_compiler.devrun.commands import ScoreOutputs, _Scoring


def sources(root: Path | None = None) -> plans.Sources:
    """The committed files under ``root`` (default the project root) on the pinned bench."""
    root = paths.ROOT if root is None else root
    bench = wiring.pinned_bench()
    utilities = holdout.holdout_utilities(root)
    held = [r["label"] for r in preflight.dev_checked(bench)[0] if str(r["eiaid"]) in utilities]
    return plans.load_sources(root, bench.split["sha256"], {r["label"]: r for r in bench.rows},
                              spike_wiring.pages_loader(), lambda row: wiring.row_descriptor(dict(row)), held)


def clean_prompt(src: plans.Sources) -> None:
    """Refuses ``prompt_has_document_text`` when the scoped prompt holds a line copied from any bench document (a
    count only)."""
    docs = []
    for sha in sorted({r["doc_sha256"] for r in src.rows.values() if r.get("doc_sha256")}):
        try:
            docs.append(src.pages_of(sha))
        except preflight.DocumentUnavailable:
            continue
    if found := agent_prompt.document_text_lines((src.root / plans.PROMPT).read_text(), docs):
        raise RunRefused("prompt_has_document_text", {"prompt": plans.PROMPT, "lines": found})


def _write(written: dict[str, dict[str, Any]], src: plans.Sources, out_root: Path | None) -> dict[str, Any]:
    """Each plan written once, under ``out_root`` at its relative path when given; totals only."""
    base = src.root if out_root is None else out_root
    out: dict[str, Any] = {}
    for name, plan in written.items():
        target = base / plans.plan_file(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        pipeline.write_plan_once(target, plan)
        out[name] = {"path": str(target), "n": len(plan["instances"]), "worst_case_usd": plan["worst_case_usd"],
                     "per_instance_cap_usd": plan["per_instance_cap_usd"], "slice_usd": plan["slice_usd"],
                     "page_source": plan["page_source"],
                     **({"sized_usd": plan["sizing"]["sized_usd"]} if "sizing" in plan else {}),
                     "problems": plans.validate_scoped_plan(plan, src.root, src.split_sha256)}
    return out


def plan_representative(out_root: Path | None = None, src: plans.Sources | None = None) -> dict[str, Any]:
    """$0: the four representative plans (typed, fixed, model, control), each with the long then the short
    representative. Refuses a prompt holding document text and an instance with no page source."""
    src = sources() if src is None else src
    clean_prompt(src)
    return {"plans": _write(plans.build_representative_plans(src), src, out_root)}


def plan_subset(out_root: Path | None = None, src: plans.Sources | None = None) -> dict[str, Any]:
    """$0, once the representative runs are in: the subset plans the sizing rule keeps, in sequence order, sized from
    the representative runs' measured cost. Refuses as ``plans.measure`` and ``plans.size`` do, and a prompt holding
    document text."""
    src = sources() if src is None else src
    measured = plans.measure(src)
    clean_prompt(src)
    written = plans.build_subset_plans(src, measured)
    sizing = next(iter(written.values()))["sizing"]
    totals = {k: sizing[k] for k in ("representative_spend_usd", "holdout_reserve_usd", "n_holdout", "available_usd",
                                     "shrink_steps", "n", "cost_usd", "measured_at_worst")}
    return {"sizing": totals, "plans": _write(written, src, out_root)}


def plan_holdout(out_root: Path | None = None, src: plans.Sources | None = None) -> dict[str, Any]:
    """$0, once every subset run with a run marker is scored: the best new arm on the dev holdout instances, sized at
    the subset plans' holdout reserve. Only a completed run is chosen from; a scored partial run is printed as left
    out. Refuses ``representative_plans_missing``, ``subset_not_scored``, ``no_best_new`` and a prompt holding
    document text."""
    src = sources() if src is None else src
    if missing := [n for n in map(plans.rep_name, plans.ARMS) if not (src.root / plans.plan_file(n)).is_file()]:
        raise RunRefused("representative_plans_missing", missing)
    new = scoped_report.holdout_choice(src.root)
    clean_prompt(src)
    arm = new["arm"]
    subset = json.loads((src.root / plans.plan_file(plans.subset_name(arm, "short"))).read_text())
    best = {k: v for k, v in new.items() if k != "q"}  # q holds labels
    written = {plans.HOLDOUT_NAME: plans.build_holdout_plan(
        src, arm, {"holdout_reserve_usd": subset["sizing"]["holdout_reserve_usd"], "best_new": best})}
    return {"best_new": arm, "candidates": best["candidates"], "q_n": best["q_n"], "left_out": best["left_out"],
            "plans": _write(written, src, out_root)}


def run(deps: dev_run.RunDeps, *, resume: bool, workers: int) -> dict[str, Any]:
    return run_mod.run_scoped_plan(deps, resume=resume, workers=workers)


def populations(plan: Mapping[str, Any], root: Path) -> dict[str, dict[str, Any]]:
    """Group -> the plan whose instances are the siblings' population: the comparator plan of each group (the
    holdout plan, which has none, is its own)."""
    if plan["kind"] == "holdout":
        return {"short": dict(plan)}
    return {g: json.loads((root / plans.COMPARATOR[g]).read_text()) for g in plans.GROUPS}


def score(plan: dict[str, Any], marker: Mapping[str, Any], ctx: _Scoring, outputs: ScoreOutputs) -> dict[str, Any]:
    """A scoped plan's score at $0, written to ``outputs``: each job replayed from its record and the response cache
    and scored by the existing scorer. The population plans are re-checked as dev before their answer keys (for
    siblings) are read."""
    root = paths.ROOT
    pops = populations(plan, root)
    bench = wiring.pinned_bench()
    for pop in pops.values():
        if bad := preflight.check_dev(pop, bench.split, bench.index):
            raise RunRefused("non_dev_instance", bad)
    wanted = {i["label"] for p in pops.values() for i in p["instances"]} - ctx.gt.keys()
    gt = ctx.gt | {r["label"]: urdb.row_to_urdb_json(r) for r in urdb.iter_snapshot_rows() if r.get("label") in wanted}
    templates = job.Templates(parts.load(root / plan["scoped"]["prompt"]["path"]),
                              ir_prompt.load_template(root / plan["prompt"]["path"]))

    def material_for(inst: Mapping[str, Any]) -> job.Material:
        label = inst["label"]
        return job.Material(label, ctx.docs[inst["doc_sha256"]], ctx.rows.descriptor(label), ctx.rows.meta(label))

    with BillEngine(cache_path=paths.BILL_CACHE_DB) as engine:
        c = agent_score.Context(gt.__getitem__, ctx.docs.__getitem__, ctx.panels.__getitem__, ctx.rows.meta,
                                ctx.table.price, engine)
        rows = score_mod.rows(plan, records.load(root / plan["run_dir"]), c, material_for,
                              ResponseCache(paths.RESPONSE_CACHE_DB), pops, templates)
    summary = score_mod.summarize(plan, rows, holdout.load(root))
    summary["run"] = {"commit": marker.get("commit"), "status": marker["status"],
                      "plan_sha256": marker.get("plan_sha256")}
    outputs.score.parent.mkdir(parents=True, exist_ok=True)
    outputs.score.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    with open(outputs.items, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    outputs.results.write_text(score_mod.render(plan, summary))
    return summary
