"""The energy-spec arm's commands, wired to the pinned bench, the extracted pages and the committed plans. Plans ($0,
each written once to ``prereg/``, or under ``--out``): ``utc plan-spec-representative``, then, once the
representative run is in, ``utc plan-spec-stage1``, and, only when the expansion rule on the scored stage 1 says
expand, ``utc plan-spec-stage2``. Outputs are names, counts and money only. A plan's run goes
through ``run`` (``utc dev-run --plan``) and is scored at $0 through ``score`` (``utc dev-score --plan``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tariff_compiler import holdout, paths, pipeline
from tariff_compiler.agent import prompt as agent_prompt
from tariff_compiler.agent import score as agent_score
from tariff_compiler.compiler import prompt as ir_prompt
from tariff_compiler.devrun import wiring
from tariff_compiler.devrun.run import RunDeps
from tariff_compiler.energy_spec import job, plans
from tariff_compiler.energy_spec import run as run_mod
from tariff_compiler.energy_spec import score as score_mod
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.runs import preflight, records
from tariff_compiler.runs.preflight import RunRefused
from tariff_compiler.spike import wiring as spike_wiring

if TYPE_CHECKING:
    from tariff_compiler.devrun.commands import ScoreOutputs, _Scoring


def sources(root: Path | None = None) -> plans.Sources:
    """The committed files under ``root`` (default the project root) on the pinned bench."""
    root = paths.ROOT if root is None else root
    bench = wiring.pinned_bench()
    return plans.load_sources(root, bench.split["sha256"], {r["label"]: r for r in bench.rows},
                              spike_wiring.pages_loader(), lambda row: wiring.row_descriptor(dict(row)))


def clean_prompt(src: plans.Sources) -> None:
    """Refuses ``prompt_has_document_text`` when the spec prompt holds a line copied from any bench document (a count
    only)."""
    docs = []
    for sha in sorted({r["doc_sha256"] for r in src.rows.values() if r.get("doc_sha256")}):
        try:
            docs.append(src.pages_of(sha))
        except preflight.DocumentUnavailable:
            continue
    if found := agent_prompt.document_text_lines((src.root / plans.PROMPT).read_text(), docs):
        raise RunRefused("prompt_has_document_text", {"prompt": plans.PROMPT, "lines": found})


def not_oracle(src: plans.Sources) -> None:
    """Refuses ``oracle_plan`` when the comparator or the segmented plan is an oracle plan."""
    segmented: Mapping[str, Any] = json.loads((src.root / plans.SEGMENTED).read_text())
    if "oracle" in src.comparator or "oracle" in segmented:
        raise RunRefused("oracle_plan", [p for p, d in ((plans.COMPARATOR, src.comparator),
                                                        (plans.SEGMENTED, segmented)) if "oracle" in d])


def _write(plan: dict[str, Any], src: plans.Sources, out_root: Path | None) -> dict[str, Any]:
    """The plan written once, under ``out_root`` at its relative path when given; totals only."""
    target = (src.root if out_root is None else out_root) / plans.plan_file(plan["name"])
    target.parent.mkdir(parents=True, exist_ok=True)
    pipeline.write_plan_once(target, plan)
    out = {"path": str(target), "n": len(plan["instances"]), "worst_case_usd": plan["worst_case_usd"],
           "per_instance_cap_usd": plan["per_instance_cap_usd"], "slice_usd": plan["slice_usd"]}
    if "sizing" in plan:
        out["sizing"] = {k: v for k, v in plan["sizing"].items() if k in SIZING_SHOWN}
    if "category_counts" in plan:
        out["category_counts"] = plan["category_counts"]
        docs: dict[int, int] = {}
        for i in plan["instances"]:
            docs[i["document"]] = docs.get(i["document"], 0) + 1
        out["documents"] = {str(d): n for d, n in sorted(docs.items())}
    return {plan["name"]: out | {"problems": plans.validate_spec_plan(plan, src.root, src.split_sha256)}}


SIZING_SHOWN = ("rep_usd", "mean_usd", "representative_spend_usd", "stage1_spend_usd", "available_usd", "n",
                "sized_usd", "measured_at_worst")


def plan_representative(out_root: Path | None = None, src: plans.Sources | None = None) -> dict[str, Any]:
    """$0: the representative plan (the comparator's long representative). Refuses an oracle comparator or segmented
    plan and a prompt holding document text."""
    src = sources() if src is None else src
    not_oracle(src)
    clean_prompt(src)
    return {"plans": _write(plans.build_representative_plan(src), src, out_root)}


def plan_stage1(out_root: Path | None = None, src: plans.Sources | None = None) -> dict[str, Any]:
    """$0, once the representative run is in: the stage-1 plan, sized from the representative's measured cost.
    Refuses as ``plans.build_stage1_plan`` does, an oracle comparator or segmented plan and a prompt holding document
    text."""
    src = sources() if src is None else src
    not_oracle(src)
    plans.measure(src.root, plans.NAMES["representative"])  # refuses before the categories are recomputed
    clean_prompt(src)
    return {"plans": _write(plans.build_stage1_plan(src), src, out_root)}


def plan_stage2(out_root: Path | None = None, src: plans.Sources | None = None) -> dict[str, Any]:
    """$0, only when the expansion rule on the committed, scored stage-1 run says expand: the stage-2 plan, sized from
    the representative and stage-1 runs' measured cost. Refuses ``stage1_not_scored``, ``expansion_rule_not_met``
    (its counts, no labels), as ``plans.build_stage2_plan`` does, an oracle comparator or segmented plan and a prompt
    holding document text."""
    from tariff_compiler.analysis import spec_report

    src = sources() if src is None else src
    not_oracle(src)
    plan = plans.build_stage2_plan(src, spec_report.expansion(src.root))
    clean_prompt(src)
    return {"plans": _write(plan, src, out_root)}


def run(deps: RunDeps, *, resume: bool, workers: int) -> dict[str, Any]:
    return run_mod.run_spec_plan(deps, resume=resume, workers=workers)


def score(plan: dict[str, Any], marker: Mapping[str, Any], ctx: _Scoring, outputs: ScoreOutputs,
          rescore: plans.Rescore | None = None) -> dict[str, Any]:
    """An energy-spec plan's score at $0, written to ``outputs``: the categories recomputed first (``rescore``
    defaults to the long-document diagnosis' re-scorer) and a stage plan whose recorded counts differ refused
    ``category_counts_differ`` before anything is scored or written; then each job replayed from its record and the
    response cache, composed with GLM effort high B2's final output and scored by the existing scorer."""
    root = paths.ROOT
    if rescore is None:
        from tariff_compiler.devrun.commands import long_failure_outputs
        rescore = long_failure_outputs
    cats = plans.categories(root, rescore)
    score_mod.check_categories(plan, cats)
    template = ir_prompt.load_template(root / plan["energy_spec"]["prompt"]["path"])
    cache = ResponseCache(paths.RESPONSE_CACHE_DB)

    def material_for(inst: Mapping[str, Any]) -> job.Material:
        label = inst["label"]
        return job.Material(label, ctx.docs[inst["doc_sha256"]], ctx.rows.descriptor(label), ctx.rows.meta(label))

    with BillEngine(cache_path=paths.BILL_CACHE_DB) as engine:
        c = agent_score.Context(ctx.gt.__getitem__, ctx.docs.__getitem__, ctx.panels.__getitem__, ctx.rows.meta,
                                ctx.table.price, engine)
        rows = score_mod.rows(plan, records.load(root / plan["run_dir"]), score_mod.Inputs(
            c, material_for, cache, template, score_mod.b2_final(root, cache), cats))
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
