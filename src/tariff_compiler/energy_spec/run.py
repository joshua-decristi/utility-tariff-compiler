"""An energy-spec plan's run (``utc dev-run --plan``), through the run lifecycle (``runs/lifecycle.py``: its refusals,
marker, call records, summary and resume) in the plan's own run directory.

The plan's validator (``plans.validate_spec_plan``: label-free, it never computes a category nor reads the answer
key) is the lifecycle's first check after the oracle refusal, so an oracle plan is refused before anything but the
plan, the run directory and the environment is read. Before anything is sent, each instance's request estimate is
recomputed from its document (``estimate_changed``). Per instance, one job (``job.run_job``), in plan order; every
call goes through the client and its guard, held on the job's own cap and on one run guard shared by every job:
min(the plan's slice, the sub-budget's headroom), read from the ledger once when the run (or a resume) starts, so a
run stopped by it is a fair prefix. A live reply keeps only its charge held. A stage plan sized from measured cost
starts when the smaller of its sized $ and its unfinished jobs' worst case fits.

A job's record (``<run dir>/calls/<label>/energy_spec.json``, git-ignored) holds the instance's IDs, group, stage and
document number and ``SpecJob.record``: codes and numbers only. A job with a failed, slice-refused or unsent call
leaves the run ``started``; ``--resume`` runs it again and keeps every complete job's record.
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
from tariff_compiler.energy_spec import job, plans
from tariff_compiler.llm.client import estimate_prompt_tokens
from tariff_compiler.runs import lifecycle, records
from tariff_compiler.runs.preflight import Instance, RunRefused

RECORD_NAME = plans.RECORD.removesuffix(".json")


def check_estimates(deps: RunDeps, template: dict[str, str], docs: Mapping[str, list[str]]) -> None:
    """Refuses ``estimate_changed`` (the labels) when an instance's request estimate, recomputed from its document,
    is no longer the plan's."""
    grown = [i["label"] for i in deps.plan["instances"]
             if estimate_prompt_tokens(ir_prompt.build_messages(template, deps.descriptor_of(i["label"]),
                                                                docs[i["doc_sha256"]])) != i["prompt_tokens_est"]]
    if grown:
        raise RunRefused("estimate_changed", grown)


def finished(out: Path) -> dict[str, dict[str, Any]]:
    """A started run's saved records that a resume keeps, by label: every complete job."""
    return {r["label"]: r for r in records.load(out) if r["complete"]}


def run_spec_plan(deps: RunDeps, *, resume: bool = False, workers: int = 4) -> dict[str, Any]:
    opened = lifecycle.open_run(deps, Path(deps.out_dir), plans.validate_spec_plan, resume=resume, env=deps.env)
    plan = deps.plan
    sized = (plan.get("sizing") or {}).get("sized_usd")

    def calls(docs: dict[str, list[str]]) -> lifecycle.Calls[dict[str, Any]]:
        template = ir_prompt.load_template(deps.root / plan["energy_spec"]["prompt"]["path"])
        check_estimates(deps, template, docs)
        kept = {} if opened.previous is None else finished(opened.out)
        run_guard = SliceGuard(min(plan["slice_usd"], lifecycle.room_usd(deps.client, plans.EXPERIMENT,
                                                                         plan["slice_usd"])))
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

            r = job.run_job(material, send, template, emit)
            return {**inst.ids(), "group": entry["group"], "stage": entry["stage"], "document": entry["document"],
                    "model": plans.MODEL, **r.record()}

        worst = sum(float(i["worst_usd"]) for i in plan["instances"] if i["label"] not in kept)
        sized_tail: lifecycle.Pins = {} if sized is None else {"sized_usd": f"{sized:.6f}"}
        return lifecycle.Calls(experiment=plans.EXPERIMENT, slice_usd=plan["slice_usd"], jobs=list(plan["instances"]),
                               worst_usd=worst, send=one, record_name=lambda r: RECORD_NAME,
                               summarize=lambda recs: lifecycle.Summary.of(
                                   summarize_run(recs, run_guard.held_usd, lock=deps.holdout_lock())),
                               marker_head={**lifecycle.plan_pins(plan),
                                            "energy_spec_prompt_sha256": plan["energy_spec"]["prompt"]["sha256"]},
                               marker_tail={"run_guard_usd": f"{run_guard.slice_usd:.6f}", **sized_tail},
                               preflight_usd=sized)

    return lifecycle.execute(deps, opened, calls, workers=workers, now=deps.now)


def summarize_run(recs: Sequence[Mapping[str, Any]], run_guard_held_usd: float = 0.0, *,
                  lock: holdout.Lock) -> dict[str, Any]:
    """Aggregates: jobs, calls by status, finish reasons, cap refusals, how many jobs have a first and a final spec
    and how many were flagged, tokens and charges; an unfinished job by ID only for tune utilities while the holdout
    lock is on (holdout ones are counted)."""
    status: Counter[str] = Counter()
    finish: Counter[str] = Counter()
    tokens = dict.fromkeys(("prompt_tokens", "completion_tokens", "reasoning_tokens"), 0)
    charged = 0.0
    unfinished = []
    for r in recs:
        status.update(c["status"] for c in r["calls"])
        for a in r["attempts"]:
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
            "first_spec": sum(r["first_ok"] for r in recs), "final_spec": sum(r["final_ok"] for r in recs),
            "flagged": sum(r["flagged"] for r in recs), **tokens, "charged_usd": round(charged, 9),
            "unfinished": kept_ids, "unfinished_holdout_withheld": withheld,
            "run_guard_held_usd": round(run_guard_held_usd, 6)}
