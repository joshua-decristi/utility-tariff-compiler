"""A scoped plan's run (``utc dev-run --plan``), through the run lifecycle (``runs/lifecycle.py``: its refusals,
marker, call records, summary and resume) in the plan's own run directory.

The plan's validator is the lifecycle's first check, so an oracle plan is refused before anything but the plan, the
run directory and the environment is read. Before anything is sent, each instance's pages are recomputed from the
existing workers' record (``page_source_changed``) and its request estimates from its document
(``estimate_changed``). Per instance, one job (``job.run_job`` under the plan's arm), in plan order; every call goes
through the client and its guard, held on the job's own cap and on one run guard shared by every job: min(the plan's
slice, the sub-budget's headroom less the plan's holdout reserve), read from the ledger once when the run (or a
resume) starts, so a run that would spend into the reserve stops as a fair prefix. A live reply keeps only its charge
held. A plan sized from measured cost starts when the smaller of its sized $ and its unfinished jobs' worst case fits.

A job's record (``<run dir>/calls/<label>/<arm>.json``, git-ignored) holds the instance's IDs, group and page source
and ``JobRun.record``: codes and numbers only. A job with a failed, slice-refused or unsent call leaves the run
``started``; ``--resume`` runs it again and keeps every complete job's record.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tariff_compiler import holdout
from tariff_compiler.compiler import prompt as ir_prompt
from tariff_compiler.compiler.baselines import CappedGuard, ClientSender, SliceGuard
from tariff_compiler.devrun.run import RunDeps
from tariff_compiler.runs import lifecycle, records
from tariff_compiler.runs.preflight import Instance, RunRefused
from tariff_compiler.scoped import job, parts, plans

ESTIMATES = ("prompt_tokens_est", "est_bound", "planner_est")


def _workers_run(plan: Mapping[str, Any]) -> str:
    return plans.WORKERS_RUN["holdout" if plan["kind"] == "holdout" else "tune"]


def check_entries(deps: RunDeps, templates: job.Templates, docs: Mapping[str, list[str]]) -> None:
    """Refuses ``page_source_changed`` or ``estimate_changed`` (the labels) when an instance's pages are no longer
    the existing workers' record's, or its request estimates no longer the plan's."""
    plan = deps.plan
    moved, grown = [], []
    for i in plan["instances"]:
        doc = docs[i["doc_sha256"]]
        try:
            pages, kind = plans.page_source(plans.read_record(deps.root, _workers_run(plan), i["label"]), len(doc))
        except RunRefused:
            pages, kind = [], ""
        if (pages, kind) != (i["pages"], i["page_source"]):
            moved.append(i["label"])
            continue
        est = plans.estimates(templates.scoped, templates.ir, deps.descriptor_of(i["label"]), doc, pages)
        if any(est[k] != i[k] for k in ESTIMATES):
            grown.append(i["label"])
    if moved:
        raise RunRefused("page_source_changed", moved)
    if grown:
        raise RunRefused("estimate_changed", grown)


def finished(out: Path) -> dict[str, dict[str, Any]]:
    """A started run's saved records that a resume keeps, by label: every complete job."""
    return {r["label"]: r for r in records.load(out) if r["complete"]}


def run_scoped_plan(deps: RunDeps, *, resume: bool = False, workers: int = 4) -> dict[str, Any]:
    opened = lifecycle.open_run(deps, Path(deps.out_dir), plans.validate_scoped_plan, resume=resume, env=deps.env)
    plan = deps.plan
    arm = plan["scoped"]["arm"]
    reserve = float(plan["holdout_reserve_usd"])
    sized = (plan.get("sizing") or {}).get("sized_usd")

    def calls(docs: dict[str, list[str]]) -> lifecycle.Calls[dict[str, Any]]:
        templates = job.Templates(parts.load(deps.root / plan["scoped"]["prompt"]["path"]),
                                  ir_prompt.load_template(deps.root / plan["prompt"]["path"]))
        check_entries(deps, templates, docs)
        kept = {} if opened.previous is None else finished(opened.out)
        run_guard = SliceGuard(min(plan["slice_usd"], lifecycle.room_usd(deps.client, plans.EXPERIMENT,
                                                                         plan["slice_usd"], reserve)))
        stop = threading.Event()  # a refusal by the run guard or the ledger: nothing more is sent

        def one(entry: dict[str, Any]) -> dict[str, Any]:
            if (saved := kept.get(entry["label"])) is not None:
                return dict(saved)
            inst = Instance.from_json(entry)
            send = ClientSender(deps.client, plans.EXPERIMENT, plans.MODEL, plans.SETTINGS, plans.TEMPERATURE, 0,
                                CappedGuard(plan["per_instance_cap_usd"], run_guard), stop, settle_to_charged=True)
            material = job.Material(inst.label, docs[inst.doc_sha256], deps.descriptor_of(inst.label),
                                    deps.meta_of(inst.label))

            def emit(kind: str, **fields: Any) -> None:
                deps.client.spans.write(kind, experiment=plans.EXPERIMENT, run=plan["name"], **fields)

            r = job.run_job(arm, material, entry["pages"], send, templates, emit)
            return {**inst.ids(), "group": entry["group"], "page_source": entry["page_source"], "model": plans.MODEL,
                    **r.record()}

        worst = sum(float(i["worst_usd"][arm]) for i in plan["instances"] if i["label"] not in kept)
        sized_tail: lifecycle.Pins = {} if sized is None else {"sized_usd": f"{sized:.6f}"}
        return lifecycle.Calls(experiment=plans.EXPERIMENT, slice_usd=plan["slice_usd"], jobs=list(plan["instances"]),
                               worst_usd=worst, send=one, record_name=lambda r: r["arm"],
                               summarize=lambda recs: lifecycle.Summary.of(
                                   summarize_run(recs, run_guard.held_usd, lock=deps.holdout_lock())),
                               marker_head={**lifecycle.plan_pins(plan),
                                            "scoped_prompt_sha256": plan["scoped"]["prompt"]["sha256"]},
                               marker_tail={"run_guard_usd": f"{run_guard.slice_usd:.6f}", **sized_tail},
                               reserve_usd=reserve, preflight_usd=sized)

    return lifecycle.execute(deps, opened, calls, workers=workers, now=deps.now)


def saved_attempts(rec: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """A saved job record's attempts: the planner's, each sub-task's, the control's."""
    planner = (rec.get("planner") or {}).get("attempts") or []
    return [*planner, *(a for s in rec["subtasks"] for a in s["attempts"]), *rec["control"]]


def summarize_run(recs: Sequence[Mapping[str, Any]], run_guard_held_usd: float = 0.0, *,
                  lock: holdout.Lock) -> dict[str, Any]:
    """Aggregates: jobs, calls by status, finish reasons, cap refusals, the planner's fallbacks, parts missing by
    kind, tokens and charges; an unfinished job by ID only for tune utilities while the holdout lock is on (holdout
    ones are counted)."""
    status: Counter[str] = Counter()
    finish: Counter[str] = Counter()
    fallbacks: Counter[str] = Counter()
    missing: Counter[str] = Counter()
    tokens = dict.fromkeys(("prompt_tokens", "completion_tokens", "reasoning_tokens"), 0)
    charged = 0.0
    unfinished = []
    for r in recs:
        status.update(c["status"] for c in r["calls"])
        if (fb := (r.get("planner") or {}).get("fallback")) is not None:
            fallbacks[fb] += 1
        missing.update(k for s in r["subtasks"] if not s["final_ok"] for k in s["kinds"])
        for a in saved_attempts(r):
            if a["status"] != "ok":
                continue
            finish[str(a["finish_reason"])] += 1
            for k in tokens:
                tokens[k] += a[k] or 0
            charged += a["charged_usd"]
        if not r["complete"]:
            unfinished.append({"label": r["label"], "eiaid": r.get("eiaid")})
    kept_ids, withheld = lock.tune_only(unfinished, lambda u: u["eiaid"])
    return {"jobs": len(recs), "complete": not unfinished, "calls": dict(sorted(status.items())),
            "finish_reasons": dict(sorted(finish.items())), "cap_refused": sum(r["cap_refused"] for r in recs),
            "fallbacks": dict(sorted(fallbacks.items())), "parts_missing": dict(sorted(missing.items())),
            **tokens, "charged_usd": round(charged, 9), "unfinished": kept_ids,
            "unfinished_holdout_withheld": withheld, "run_guard_held_usd": round(run_guard_held_usd, 6)}
