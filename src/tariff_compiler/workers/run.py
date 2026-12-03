"""A workers plan's run (``utc dev-run --plan``), through the existing run lifecycle (``runs/lifecycle.py``: its
refusals, marker, call records, summary and resume) in the plan's own run directory.

Per instance, one job: ``instance.run_instance`` with every call through the client, its guard and the run's slice.
Before anything is sent, each instance's compile bound is recomputed from its document and must equal the plan's
(``compile_bound_changed`` otherwise: the pages changed since the plan was written), and so is the tune plan's holdout
reserve, from the bench's dev holdout rows (``holdout_reserve_mismatch`` otherwise). The worst case is the plan's per
instance (a job a resume keeps costs nothing), held by the lifecycle against min(slice, the workers sub-budget's
headroom less the holdout reserve at the same settings). Under ``shrink`` the plan's shrink order applies: the
critic repair first (every instance's repair part and the reserve's), then the long-document instances, largest
worst case first (``devrun.plan.fit_long_documents``); the marker records both, and a resume keeps them. Without
``shrink`` a plan that does not fit is refused ``worst_case_over_headroom`` before anything is sent.

A job's record (``<run dir>/calls/<label>/deepseek.json``, git-ignored) holds the instance's IDs and
``InstanceRun.record``: the machine's outcome, each worker's run and every compile call, codes and numbers only (the
scorer replays the texts from the cache). A job with a failed, refused or unsent call leaves the run ``started`` for
``--resume``, which runs it again and keeps every finished job's record.
"""

from __future__ import annotations

import json
import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import holdout
from tariff_compiler.agent.tools import Bills
from tariff_compiler.compiler import prompt as ir_prompt
from tariff_compiler.compiler.baselines import SliceGuard
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun import wiring
from tariff_compiler.devrun.run import RunDeps
from tariff_compiler.engine.contract import Profile
from tariff_compiler.runs import lifecycle, records
from tariff_compiler.runs.preflight import Instance, RunRefused, load_bench
from tariff_compiler.workers import plans
from tariff_compiler.workers.instance import ClientTransports, Material, run_instance

DROPPED_REPAIR = "critic_repair"  # the marker's key when the shrink rule dropped the critic repair


@dataclass(frozen=True)
class ToolDeps:
    """What the workers need beyond a run's inputs: each sector's panel loads and the bill engine's ``bills``."""

    panels: Mapping[str, Sequence[Profile]]
    bills: Bills


def material(deps: RunDeps, tooling: ToolDeps, inst: Instance, pages: list[str]) -> Material:
    desc = deps.descriptor_of(inst.label)
    return Material(inst.label, pages, desc, deps.meta_of(inst.label), tooling.panels[desc["sector"]])


def check_bounds(deps: RunDeps, docs: Mapping[str, list[str]]) -> None:
    """Refuses ``compile_bound_changed`` (the labels) when an instance's compile bound is not the plan's."""
    template = ir_prompt.load_template(deps.root / deps.plan["workers"]["compiler"]["prompt"]["path"])
    changed = [i["label"] for i in deps.plan["instances"]
               if plans.compile_est_bound(template, deps.descriptor_of(i["label"]), docs[i["doc_sha256"]])
               != i["compile_prompt_tokens_est_bound"]]
    if changed:
        raise RunRefused("compile_bound_changed", changed)


def check_reserve(deps: RunDeps) -> None:
    """Refuses ``holdout_reserve_mismatch`` when the plan's holdout reserve is not the one the bench's dev holdout
    rows give now (none for the holdout plan itself): a wrong reserve would let the tune run spend the holdout's
    share of the sub-budget."""
    plan = deps.plan
    if plan["kind"] == "holdout":
        expected = {"with_critic_repair": 0.0, "without_critic_repair": 0.0}
    else:
        src = plans.Sources(load_bench(deps.root), deps.holdout_lock().holdout,
                            json.loads((deps.root / plan_mod.PLAN_FILE).read_text()), wiring.row_descriptor,
                            deps.load_pages, deps.root)
        expected = plans.holdout_reserve(src)
    if plan["holdout_reserve_usd"] != expected:
        raise RunRefused("holdout_reserve_mismatch", {"plan": plan["holdout_reserve_usd"], "bench": expected})


@dataclass(frozen=True)
class Fit:
    """What the shrink rule kept: whether the critic repair stays, the long documents left out, the reserve held."""

    critic_repair: bool
    dropped: list[str]
    reserve_usd: float
    worst: dict[str, float]  # per label, still owed

    def pins(self) -> dict[str, str | int]:
        return ({} if self.critic_repair else {DROPPED_REPAIR: "dropped"}) | plan_mod.dropped_pins(self.dropped)


def fit(plan: Mapping[str, Any], kept: Mapping[str, Any], room: Any, *, shrink: bool,
        previous: Mapping[str, Any] | None) -> Fit:
    """The shrink order on the plan's worst cases: ``room(reserve)`` is the headroom with that reserve held. A resume
    keeps what its first start dropped."""
    planned = bool(plan["workers"]["machine"]["critic_repairs"])
    repair = planned and not (previous or {}).get(DROPPED_REPAIR)
    reserves = plan["holdout_reserve_usd"]

    def owed(with_repair: bool) -> dict[str, float]:
        return {i["label"]: 0.0 if i["label"] in kept else plans.job_worst(i["worst_usd"], with_repair)
                for i in plan["instances"]}

    def reserve(with_repair: bool) -> float:
        return float(reserves["with_critic_repair" if with_repair else "without_critic_repair"])

    before = plan_mod.dropped_before(previous or {})
    if shrink and repair and plan_mod.kept_worst(plan["instances"], owed(True), before) > room(reserve(True)):
        repair = False
    worst = owed(repair)
    dropped = plan_mod.fit_long_documents(plan["instances"], worst, room(reserve(repair)),
                                          shrink=shrink and plans.LONG in plan["shrink_order"], dropped_before=before)
    return Fit(repair, dropped, reserve(repair), worst)


def run_workers_plan(deps: RunDeps, tooling: ToolDeps, *, resume: bool = False, workers: int = 4,
                     shrink: bool = False) -> dict[str, Any]:
    opened = lifecycle.open_run(deps, Path(deps.out_dir), plans.validate_workers_plan, resume=resume,
                                env=deps.env)
    plan = deps.plan

    def calls(docs: dict[str, list[str]]) -> lifecycle.Calls[Instance]:
        check_bounds(deps, docs)
        check_reserve(deps)
        kept = {} if opened.previous is None else {lab: r for (lab, _), r in finished(opened.out).items()}
        f = fit(plan, kept, lambda reserve: lifecycle.room_usd(deps.client, plans.EXPERIMENT, plan["slice_usd"],
                                                               reserve),
                shrink=shrink, previous=None if opened.previous is None else opened.previous.marker)
        insts = [Instance.from_json(i) for i in plan["instances"] if i["label"] not in f.dropped]
        worst = {i["label"]: plans.job_worst(i["worst_usd"], f.critic_repair) for i in plan["instances"]}
        transports = ClientTransports(deps.client, plans.EXPERIMENT, plans.MODEL, SliceGuard(plan["slice_usd"]),
                                      threading.Event())

        def one(inst: Instance) -> dict[str, Any]:
            if (saved := kept.get(inst.label)) is not None:
                return dict(saved)
            s = plans.settings_of(plan, deps.root, int(f.critic_repair), worst[inst.label])

            def emit(kind: str, **fields: Any) -> None:
                deps.client.spans.write(kind, experiment=plans.EXPERIMENT, run=plan["name"], **fields)

            r = run_instance(s, material(deps, tooling, inst, docs[inst.doc_sha256]), transports, tooling.bills, emit)
            return {**inst.ids(), "model": plans.MODEL, **r.record()}

        return lifecycle.Calls(experiment=plans.EXPERIMENT, slice_usd=plan["slice_usd"], jobs=insts,
                               worst_usd=plan_mod.kept_worst(plan["instances"], f.worst, f.dropped), send=one,
                               record_name=lambda r: r["model"].split("/")[0],
                               summarize=lambda recs: lifecycle.Summary.of(
                                   summarize_run(recs, transports.guard.held_usd, lock=deps.holdout_lock())),
                               marker_head={"split_sha256": plan["split_sha256"]}, marker_tail=f.pins(),
                               reserve_usd=f.reserve_usd)

    return lifecycle.execute(deps, opened, calls, workers=workers, now=deps.now)


def finished(out: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """A started run's saved records that a resume keeps: every job whose calls were all answered."""
    return {(r["label"], r["model"]): r for r in records.load(out) if r["complete"]}


def summarize_run(recs: list[dict[str, Any]], slice_held_usd: float = 0.0, *, lock: holdout.Lock) -> dict[str, Any]:
    """Aggregates: decisions and reasons, how Locate and Critic went, tokens and list-price $ per worker; an unfinished
    job by ID only for tune utilities while the holdout lock is on (holdout ones are counted)."""
    decisions: Counter[str] = Counter()
    located: Counter[str] = Counter()
    critic: Counter[str] = Counter()
    kept = dropped = repairs = 0
    usage: dict[str, dict[str, float]] = {}
    unfinished = []
    for r in recs:
        o = r["outcome"]
        decisions[f"{o['decision']}:{o['reason']}"] += 1
        located[(o.get("located") or {}).get("reason", "none").split(":")[0]] += 1
        for c in o.get("critiques", []):
            critic[c["reason"].split(":")[0]] += 1
            kept, dropped = kept + c["kept"], dropped + c["dropped"]
        repairs += sum(t["reason"] == "critic_feedback" for t in o["transitions"])
        for a in o["attempts"]:
            u = usage.setdefault(a["kind"], {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "usd": 0.0})
            u["calls"] += 1
            u["prompt_tokens"] += a["prompt_tokens"]
            u["completion_tokens"] += a["completion_tokens"]
            u["usd"] = round(u["usd"] + a["usd"], 9)
        if not r["complete"]:
            unfinished.append({"label": r["label"], "eiaid": r.get("eiaid")})
    kept_ids, withheld = lock.tune_only(unfinished, lambda u: u["eiaid"])
    return {"jobs": len(recs), "complete": not unfinished, "decisions": dict(sorted(decisions.items())),
            "located": dict(sorted(located.items())), "critiques": dict(sorted(critic.items())),
            "findings_kept": kept, "findings_dropped": dropped, "critic_repairs": repairs,
            "by_worker": dict(sorted(usage.items())), "unfinished": kept_ids,
            "unfinished_holdout_withheld": withheld, "slice_held_usd": round(slice_held_usd, 6)}
