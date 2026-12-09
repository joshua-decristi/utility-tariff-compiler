"""The scoped arms' commands, wired to the pinned bench, the extracted pages and the committed plans. Plans ($0, each
written once to ``prereg/``, or under ``--out``): ``utc plan-scoped-representative``. A scoped plan runs through ``utc
dev-run --plan`` (``run``). Outputs are names, counts and money only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tariff_compiler import paths, pipeline
from tariff_compiler.agent import prompt as agent_prompt
from tariff_compiler.devrun import run as dev_run
from tariff_compiler.devrun import wiring
from tariff_compiler.runs import preflight
from tariff_compiler.runs.preflight import RunRefused
from tariff_compiler.scoped import plans
from tariff_compiler.scoped import run as run_mod
from tariff_compiler.spike import wiring as spike_wiring


def sources(root: Path | None = None) -> plans.Sources:
    """The committed files under ``root`` (default the project root) on the pinned bench."""
    root = paths.ROOT if root is None else root
    bench = wiring.pinned_bench()
    return plans.load_sources(root, bench.split["sha256"], {r["label"]: r for r in bench.rows},
                              spike_wiring.pages_loader(), lambda row: wiring.row_descriptor(dict(row)))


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
                     "problems": plans.validate_scoped_plan(plan, src.root, src.split_sha256)}
    return out


def plan_representative(out_root: Path | None = None, src: plans.Sources | None = None) -> dict[str, Any]:
    """$0: the four representative plans (typed, fixed, model, control), each with the long then the short
    representative. Refuses a prompt holding document text and an instance with no page source."""
    src = sources() if src is None else src
    clean_prompt(src)
    return {"plans": _write(plans.build_representative_plans(src), src, out_root)}


def run(deps: dev_run.RunDeps, *, resume: bool, workers: int) -> dict[str, Any]:
    return run_mod.run_scoped_plan(deps, resume=resume, workers=workers)
