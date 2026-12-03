"""An agent plan's run (``utc dev-run --plan``), through the existing run lifecycle (``runs/lifecycle.py``: its
refusals, marker, call records, summary and resume) in the plan's own run directory.

Per (instance, model) job: the instance's workspace (its document's pages, its IR meta, its sector's panel loads, the
bill engine), the prompt's first messages, and the loop (``loop.run_agent``) under the plan's limits, every call
through the client and the run's slice. The worst case is ``max_usd_per_instance`` per job still to run (a job a
resume keeps costs nothing), held by the lifecycle against min(slice, the sub-budget's headroom less
``reserve_usd``); under ``shrink`` a plan whose shrink order is ``long_documents`` leaves out its long-document
instances, largest worst case first, until it fits (``devrun.plan.fit_long_documents``; the count and labels go into
the marker, and a resume leaves out the same ones), and any other plan that does not fit is refused
``worst_case_over_headroom`` before anything is sent.

A job's record (``<run dir>/calls/<label>/<model>.json``, git-ignored) holds the instance's IDs, the model and the
outcome's codes and numbers (``AgentOutcome.as_dict``: the trace with each call's cache key), no program or text: the
scorer reads the submitted program back from the cache. The summary holds aggregates and identifiers only; a job
that ended on a failed, refused or unsent call leaves the run ``started`` for ``--resume``, which runs those jobs
again and keeps every other job's record as it was (``finished``).
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import holdout
from tariff_compiler.agent import plans
from tariff_compiler.agent import prompt as prompt_mod
from tariff_compiler.agent.loop import ClientChat, Limits, Task, run_agent
from tariff_compiler.agent.tools import Bills, Workspace
from tariff_compiler.compiler.baselines import SliceGuard
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun.run import RunDeps
from tariff_compiler.engine.contract import Profile
from tariff_compiler.runs import lifecycle, records
from tariff_compiler.runs.preflight import Instance

Job = tuple[Instance, str]  # (instance, model)


@dataclass(frozen=True)
class AgentPlan:
    """An agent plan as its run and its scorer read it, once its validator has passed."""

    name: str
    kind: str
    instances: tuple[Instance, ...]
    rows: tuple[Mapping[str, Any], ...]  # the plan's instance entries (sizes for the shrink rule)
    models: tuple[str, ...]
    settings: Mapping[str, dict[str, Any]]
    prompt_path: str
    max_steps: int
    max_usd: float
    wall_clock_s: float
    slice_usd: float
    reserve_usd: float
    shrink_order: tuple[str, ...]

    @classmethod
    def from_json(cls, p: Mapping[str, Any]) -> AgentPlan:
        lim = p["agent"]["limits"]
        return cls(p["name"], p["kind"], tuple(Instance.from_json(i) for i in p["instances"]), tuple(p["instances"]),
                   tuple(c["model"] for c in p["calls_per_instance"]), p["models"], p["agent"]["prompt"]["path"],
                   lim["max_steps"], lim["max_usd_per_instance"], lim["wall_clock_s"], p["slice_usd"],
                   p["reserve_usd"], tuple(p["shrink_order"]))

    def limits(self, clock: Callable[[], float] | None = None) -> Limits:
        return Limits(self.max_steps, self.max_usd, self.wall_clock_s) if clock is None else \
            Limits(self.max_steps, self.max_usd, self.wall_clock_s, clock)


@dataclass(frozen=True)
class ToolDeps:
    """What the tools need beyond a run's inputs: each sector's panel loads and the bill engine's ``bills``."""

    panels: Mapping[str, Sequence[Profile]]
    bills: Bills


def task_for(plan: AgentPlan, deps: RunDeps, tooling: ToolDeps, inst: Instance, pages: list[str]) -> Task:
    """One instance's workspace and first messages, built the same way by the run and its scorer."""
    template = prompt_mod.load(deps.root / plan.prompt_path)
    desc = deps.descriptor_of(inst.label)
    loads = tooling.panels[desc["sector"]]
    ws = Workspace(pages, deps.meta_of(inst.label), loads, tooling.bills)
    first = prompt_mod.first_messages(template, desc, len(pages), [p.id for p in loads], plan.max_steps)
    return Task(ws, first, inst.label)


def model_name(model: str) -> str:
    return model.split("/")[0]


def _owed(plan: AgentPlan, jobs: list[Job], kept: Mapping[tuple[str, str], Any]) -> dict[str, float]:
    """Per instance, the worst case of its jobs still to run: a job a resume keeps as it was costs nothing."""
    per: dict[str, float] = {}
    for inst, model in jobs:
        per[inst.label] = per.get(inst.label, 0.0) + (0.0 if (inst.label, model) in kept else plan.max_usd)
    return per


def run_agent_plan(deps: RunDeps, tooling: ToolDeps, *, resume: bool = False, workers: int = 4,
                   shrink: bool = False) -> dict[str, Any]:
    opened = lifecycle.open_run(deps, Path(deps.out_dir), plans.validate_agent_plan, resume=resume,
                                env=deps.env)
    plan = AgentPlan.from_json(deps.plan)

    def calls(docs: dict[str, list[str]]) -> lifecycle.Calls[Job]:
        kept = {} if opened.previous is None else finished(opened.out)
        jobs = [(i, m) for i in plan.instances for m in plan.models]
        per = _owed(plan, jobs, kept)
        # a resume leaves out what its first start left out; the refusal, if the rest does not fit, is the lifecycle's
        dropped = plan_mod.fit_long_documents(
            plan.rows, per, lifecycle.room_usd(deps.client, plans.EXPERIMENT, plan.slice_usd, plan.reserve_usd),
            shrink=shrink and plan.shrink_order == (plans.LONG,),
            dropped_before=[] if opened.previous is None else plan_mod.dropped_before(opened.previous.marker))
        jobs = [j for j in jobs if j[0].label not in dropped]
        guard, stop = SliceGuard(plan.slice_usd), threading.Event()

        def one(job: Job) -> dict[str, Any]:
            inst, model = job
            if (saved := kept.get((inst.label, model))) is not None:
                return saved
            chat = ClientChat(deps.client, plans.EXPERIMENT, model, dict(plan.settings[model]), guard, stop)

            def emit(kind: str, **f: Any) -> None:
                deps.client.spans.write(kind, experiment=plans.EXPERIMENT, run=plan.name, model=model, **f)

            o = run_agent(chat, task_for(plan, deps, tooling, inst, docs[inst.doc_sha256]), plan.limits(), emit)
            return {**inst.ids(), "model": model, "outcome": o.as_dict()}

        return lifecycle.Calls(experiment=plans.EXPERIMENT, slice_usd=plan.slice_usd, jobs=jobs,
                               worst_usd=plan_mod.kept_worst(plan.rows, per, dropped), send=one,
                               record_name=lambda r: model_name(r["model"]),
                               summarize=lambda recs: lifecycle.Summary.of(
                                   summarize_run(recs, guard.held_usd, lock=deps.holdout_lock())),
                               marker_head={"prompt_sha256": deps.plan["agent"]["prompt"]["sha256"],
                                            "split_sha256": deps.plan["split_sha256"]},
                               marker_tail=plan_mod.dropped_pins(dropped), reserve_usd=plan.reserve_usd)

    return lifecycle.execute(deps, opened, calls, workers=workers, now=deps.now)


UNFINISHED = ("call_failed", "call_refused", "call_not_sent")  # ends a resume may change


def finished(out: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """A started run's saved records that a resume keeps as they are: every job that ended other than on a failed,
    refused or unsent call. Re-running one would replay it from the cache, but a run its wall clock stopped could then
    go on past where it stopped."""
    return {(r["label"], r["model"]): r for r in records.load(out) if not r["outcome"]["end"].startswith(UNFINISHED)}


def summarize_run(records: list[dict[str, Any]], slice_held_usd: float = 0.0, *, lock: holdout.Lock
                  ) -> dict[str, Any]:
    """Aggregates per model; ``unfinished`` lists a job that ended on a failed, refused or unsent call by ID only for
    tune utilities while the holdout lock is on (holdout ones are counted)."""
    by: dict[str, dict[str, Any]] = {}
    unfinished = []
    for r in records:
        o = r["outcome"]
        m = by.setdefault(r["model"], {"jobs": 0, "valid": 0, "ends": Counter(), "turns": 0, "steps": 0,
                                       "prompt_tokens": 0, "completion_tokens": 0, "usd": 0.0, "charged_usd": 0.0,
                                       "cached_turns": 0, "instruction_hits": 0, "prompt_tokens_over_estimate": 0})
        m["jobs"] += 1
        m["valid"] += int(o["end"] == "submitted" and o["valid"])
        m["ends"][o["end"].split(":")[0] if o["end"].startswith("call_") else o["end"]] += 1
        for k in ("turns", "steps", "prompt_tokens", "completion_tokens", "cached_turns"):
            m[k] += o[k]
        m["usd"] = round(m["usd"] + o["usd"], 9)
        m["charged_usd"] = round(m["charged_usd"] + o["charged_usd"], 9)
        m["instruction_hits"] += sum(e.get("instruction_hits", 0) for e in o["trace"])
        # the estimator must bound every prompt it reserved for; a sent turn over it is counted for review
        m["prompt_tokens_over_estimate"] += sum(e["status"] == "ok" and not e["cached"] and
                                                e["prompt_tokens"] > e["prompt_tokens_est"]
                                                for e in o["trace"] if "step" not in e)
        if o["end"].startswith(UNFINISHED):
            unfinished.append({"label": r["label"], "eiaid": r.get("eiaid"), "model": r["model"], "end": o["end"]})
    kept, withheld = lock.tune_only(unfinished, lambda u: u["eiaid"])
    for m in by.values():
        m["ends"] = dict(sorted(m["ends"].items()))
    return {"jobs": len(records), "complete": not unfinished, "by_model": dict(sorted(by.items())),
            "unfinished": kept, "unfinished_holdout_withheld": withheld, "slice_held_usd": round(slice_held_usd, 6)}

