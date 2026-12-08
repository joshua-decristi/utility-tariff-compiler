"""The retrieval commands, wired to the pinned bench, the extracted pages and the committed plans:
``utc retrieval-recall`` (the free measure), ``utc plan-retrieval`` (the k plans), ``utc plan-retrieval-default``
(the default-k plan, after the k runs are scored), ``utc plan-oracle`` (the oracle diagnostic's plans and their
git-ignored page lists) and ``utc dev-retrieval-report`` (``docs/dev-retrieval.md``). The runs themselves are the
existing runner's: ``utc dev-run --plan`` and ``utc dev-score --plan``.

Dev instances only: every command re-checks the split (``preflight.check_dev``) before any document is loaded, and
writes IDs, counts and numbers only. Holdout instances appear in totals, never by ID.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import Any

from tariff_compiler import holdout, paths, pipeline
from tariff_compiler.data import urdb
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun import wiring
from tariff_compiler.retrieval import oracle, oracle_plans, plans, query, recall, report
from tariff_compiler.runs import preflight
from tariff_compiler.spike import wiring as spike_wiring

RECALL = Path("runs/dev-retrieval/recall.json")  # under the project root
REPORT = Path("docs/dev-retrieval.md")


def retrieval_recall(out: Path | None = None) -> dict[str, Any]:
    """$0: recall of the answer key's schedule pages in the top k pages (``recall.py``) on every dev GT-R instance,
    as totals by length group, with the holdout's own totals. Writes ``out`` (default ``RECALL``)."""
    bench = wiring.pinned_bench()
    rows, refused = preflight.dev_checked(bench)
    docs = preflight.load_documents({"instances": rows}, spike_wiring.pages_loader())
    records = _records({r["label"] for r in rows})
    lock = holdout.load()
    found = recall.measure(rows, descriptor_of=wiring.row_descriptor, record_of=records.__getitem__,
                           pages_of=docs.__getitem__, holdout_utilities=lock.holdout)
    summary = recall.summarize(found) | {
        "population": {"rule": "dev GT-R instances passing the dev check; test split never loaded",
                       "instances": len(rows), "refused_by_dev_check": refused, "docs": len(docs),
                       "holdout_instances": sum(f.holdout for f in found)},
        "answer_key_pages": "pages of the pinned GT-R filter's region (gtr.match) that print one of the record's "
                            "distinctive values (gtr.distinctive_values); the answer key grades the pages picked "
                            "and never chooses them",
        "settings": query.settings(), "split_sha256": bench.split["sha256"]}
    out = paths.ROOT / RECALL if out is None else out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def _records(labels: set[str]) -> dict[str, dict[str, Any]]:
    """The URDB records (the answer key) of the given labels."""
    return {r["label"]: urdb.row_to_urdb_json(r) for r in urdb.iter_snapshot_rows() if r.get("label") in labels}


def region_ambiguity(labels: Collection[str]) -> dict[str, bool]:
    """$0: per dev instance, whether the answer-key filter's region is the ambiguous union of its regions
    (``oracle_plans.answer_and_region``). Refuses ``non_dev_instance`` (with the count) if any label is not a
    dev-checked GT-R row, before any document or record is read. Returns flags only, never a page."""
    rows = {r["label"]: r for r in preflight.dev_checked(wiring.pinned_bench())[0]}
    wanted = set(labels)
    if outside := len(wanted - rows.keys()):
        raise preflight.RunRefused("non_dev_instance", outside)
    records = _records(wanted)
    load = spike_wiring.pages_loader()
    docs: dict[str, list[str]] = {}
    flags = {}
    for label in sorted(wanted):
        sha = rows[label]["doc_sha256"]
        if sha not in docs:
            docs[sha] = load(sha)
        flags[label] = oracle_plans.answer_and_region(records[label], docs[sha])[2]
    return flags


# --- the arm's plans ---------------------------------------------------------------------------------------------

def _sources() -> plans.Sources:
    """The real inputs of a retrieval plan; documents are loaded (through the run's own loader) only for instances
    that passed the dev check, since the builders ask for no other."""
    bench = wiring.pinned_bench()
    baselines_plan = json.loads((paths.ROOT / plan_mod.PLAN_FILE).read_text())
    load = spike_wiring.pages_loader()
    docs: dict[str, list[str]] = {}

    def pages_of(sha: str) -> list[str]:
        if sha not in docs:
            docs[sha] = load(sha)
        return docs[sha]

    return plans.Sources(bench, baselines_plan, wiring.row_descriptor, holdout.load().holdout, pages_of)


def _write(plan_file: str, plan: dict[str, Any]) -> dict[str, Any]:
    pipeline.write_plan_once(paths.ROOT / plan_file, plan)
    return {"path": plan_file, "n": len(plan["instances"]), "k": plan["retrieval"]["k"],
            "holdout_instances": plan["selection"]["holdout_instances"], "worst_case_usd": plan["worst_case_usd"],
            "ceiling_usd": plan["slice_usd"], "shrink_order": plan["shrink_order"]}


def plan_retrieval() -> dict[str, Any]:
    """The k = 3, 5, 10 plans (GLM, long tune instances), each written once to ``prereg/``. Totals only."""
    return {str(k): _write(plans.K_PLANS[k][0], p) for k, p in plans.build_k_plans(_sources()).items()}


def plan_retrieval_default() -> dict[str, Any]:
    """$0, after the three k runs are scored: the default k by the plans' rule from their committed scores, and the
    default-k plan (with the fallback plan when the default k is 10), each written once to ``prereg/``."""
    scores = plans.read_k_scores()
    built = plans.build_default_plans(_sources(), scores)
    files = {"default": plans.DEFAULT_PLAN[0], "fallback": plans.FALLBACK_PLAN[0]}
    return {"default_k": built["default"]["default_k"], **{name: _write(files[name], p) for name, p in built.items()}}


def plan_oracle(src: plans.Sources | None = None,
                record_of: Callable[[str], Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """$0: the oracle diagnostic's five plans (``oracle_plans.build_oracle_plans``), each written once to ``prereg/``
    under ``src.root``, then its page lists to the git-ignored file it pins (a plan refused as different is never
    followed by an overwritten page-list file). Defaults: the real inputs and the URDB records of the dev-checked
    instances. Totals only."""
    if src is None:
        src = _sources()
        records = _records({r["label"] for r in preflight.dev_checked(src.bench)[0]})
        record_of = records.__getitem__
    assert record_of is not None, "record_of comes with src"
    out: dict[str, Any] = {"steps": {}}
    for name, (plan, lists) in oracle_plans.build_oracle_plans(src, record_of).items():
        pipeline.write_plan_once(src.root / oracle.plan_file(name), plan)
        side = src.root / oracle.pages_file(name)
        side.parent.mkdir(parents=True, exist_ok=True)
        side.write_text(oracle.pages_text(lists))
        out["steps"][name] = {"path": oracle.plan_file(name), "n": len(plan["instances"]),
                              "worst_case_usd": plan["worst_case_usd"], "per_instance_cap_usd":
                                  plan["per_instance_cap_usd"]}
        out["steps_worst_case_total_usd"] = plan["steps_worst_case_total_usd"]
        out["population"] = plan["population"]
    return out


# --- the report --------------------------------------------------------------------------------------------------

def _json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def retrieval_report(out: Path | None = None) -> dict[str, Any]:
    """$0: ``docs/dev-retrieval.md`` (default ``out``) from the committed recall file, the retrieval runs' scores (an
    arm not scored yet is 'not run yet') and the whole-document baselines files, all under the project root as it is
    when called. Nothing is re-scored."""
    root = paths.ROOT
    k_arms = {k: (_json(root / d / "score.json") or {}).get("by_length") for k, (_, d) in plans.K_PLANS.items()}
    default = None
    if (root / plans.DEFAULT_PLAN[0]).exists():
        ran = [(f, d) for f, d in (plans.DEFAULT_PLAN, plans.FALLBACK_PLAN) if (root / d / "score.json").exists()]
        plan_file, run_dir = ran[-1] if ran else plans.DEFAULT_PLAN
        plan, score = json.loads((root / plan_file).read_text()), _json(root / run_dir / "score.json") or {}
        called = {c["model"] for c in plan["calls_per_instance"]}
        # the shrink rule's casualties: models --shrink dropped from this run, and those the plan run does not call
        dropped = set((score.get("run") or {}).get("dropped_models") or ()) | (set(report.MODEL_NAME) - called)
        default = {"k": plan["retrieval"]["k"], "plan": plan_file, "by_length": score.get("by_length"),
                   "dropped_models": sorted(dropped)}
    whole = report.whole_document(_json(root / "runs" / "dev-baselines" / "summary.json"),
                                  {name: _json(root / "runs" / name / "summary.json")
                                   for name in report.WHOLE_RUNS.values()})
    out = root / REPORT if out is None else out
    k_selection = (_json(root / plans.K_PLANS[min(plans.K_PLANS)][0]) or {}).get("selection")
    out.write_text(report.render(_json(root / RECALL), k_arms, default, whole, k_selection))
    return {"k_runs_scored": sorted(k for k, a in k_arms.items() if a),
            "default_k": None if default is None else default["k"],
            "default_scored": bool(default and default["by_length"])}
