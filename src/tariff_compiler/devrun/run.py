"""The dev runners. Each executes its plan exactly once through the run lifecycle
(``runs/lifecycle.py``: its refusals, marker, call records and summary), in a run directory of its own; every call
goes through the guard, the response cache and the run's ``SliceGuard``, so a run cut short (an outage, a refusal)
stays ``started`` and resumes on the same commit, replaying finished calls at $0. Per-call records (reply text
included) go to the git-ignored ``<run dir>/calls/``; the marker and the summary hold IDs and aggregates only.

- ``run_dev``, the baselines run (``prereg/m3-dev-plan.json``, ``runs/m3-dev/``; its plan check
  ``plan.validate_plan``: models, amendment-1 settings, prompt sha256, worst case <= slice; B3 passes its own,
  ``devrun/b3.py``): each (instance, model) runs B2 (``compiler.baselines.compile_b2``; B1 is its attempt 0). The
  worst case of every planned call with the real prompts (retries bounded as in the plan) is held against both the
  run slice and the ``dev_runs`` sub-budget's headroom. The oracle diagnostic's plans (``retrieval/oracle.py``) run
  here too, with ``oracle=True``: each prompt sends only the page list the plan pins by sha256 in its git-ignored
  page-list file, and each call is also held against the plan's per-instance cap.
- ``run_loop`` and ``run_b2n``, the loop plan's two runs (``prereg/m4-dev-plan.json``, each in its own directory
  under ``runs/m4-dev/``; their plan check ``plan.validate_loop_plan``; worst case held against min(run slice,
  ``dev_runs`` headroom)):
  (a) the repair loop, per instance: the orchestrator (``orchestrator.machine``) with the repair-loop config, one GLM
      tier, R_MAX_RUN repairs, and a per-instance $ limit equal to the instance's planned worst case; transitions
      and verifications go to the spans file.
  (b) B2-n, per instance and sample s = 1..n-1: B2 (``compile_b2``, one V0/V1 retry) at the plan's temperature.
      B2-n alone refuses, after the run marker and before any document is loaded: ``loop_not_completed``,
      ``no_derivation``, ``n_over_plan_max``.
"""

from __future__ import annotations

import json
import threading
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tariff_compiler import holdout, paths, viewer
from tariff_compiler.bench.plan import GLM
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.compiler.baselines import (
    Attempt,
    CacheSender,
    CappedGuard,
    ClientSender,
    Send,
    SliceGuard,
    compile_b2,
)
from tariff_compiler.data.extract import instruction_hits
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun.plan import Call, DevPlan, LoopInstance, LoopPlan, Settings
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.client import OpenRouterClient, estimate_prompt_tokens
from tariff_compiler.llm.models import price_for
from tariff_compiler.llm.template import Descriptor
from tariff_compiler.orchestrator.machine import Config, Limits, Orchestrator, Outcome, OutcomeRecord, Tier
from tariff_compiler.retrieval import oracle as oracle_mod
from tariff_compiler.retrieval.query import select_pages
from tariff_compiler.runs import lifecycle, preflight
from tariff_compiler.runs.preflight import Instance
from tariff_compiler.runs.records import token_totals
from tariff_compiler.verify.checks import InstanceVerifier

DEV_DIR = paths.ROOT / "runs" / "m3-dev"  # the baselines run
M4_DIR = paths.ROOT / "runs" / "m4-dev"  # the loop plan's runs, each in its own subdirectory
LOOP, B2N = "loop", "b2n"
DERIVATION = "derivation.json"

Job = tuple[Instance, Call, list[dict[str, str]], int]  # (instance, call, first prompt, hits)
LoopJob = tuple[LoopInstance, list[dict[str, str]]]  # (instance, first prompt)
B2nJob = tuple[Instance, list[dict[str, str]], int]  # (instance, first prompt, sample index)


@dataclass(frozen=True)
class B2Record:
    """One B2 job's call record (an instance, a model, a sample; B1 is its attempt 0), as the baselines run and B2-n
    write it to ``<run dir>/calls/``. ``to_json`` gives the file's keys in order."""

    inst: Instance
    call: Call
    attempts: list[Attempt]
    instruction_hits: int | None = None  # the baselines run's count for the document (B2-n does not record it)

    def to_json(self) -> dict[str, Any]:
        hits = {} if self.instruction_hits is None else {"instruction_hits": self.instruction_hits}
        return {**self.inst.ids(), "model": self.call.model, "sample_index": self.call.sample_index,
                "temperature": self.call.temperature, **hits, "attempts": [a.as_dict() for a in self.attempts]}


def saved_attempts(record: Mapping[str, Any]) -> list[Attempt]:
    """A saved B2 job record's attempts (``B2Record.to_json``), parsed."""
    return [Attempt.from_json(a) for a in record["attempts"]]


@dataclass(frozen=True)
class SavedB2Job:
    """A saved B2 job record (``B2Record.to_json``) as the run summary and the baselines scorer read it, parsed once:
    its IDs and its attempts. ``eiaid`` is None when the record does not name its utility (then a holdout report
    withholds it)."""

    label: str
    eiaid: int | None
    model: str
    sample_index: int
    attempts: list[Attempt]
    instruction_hits: int  # 0 when the record holds no count (B2-n)

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> SavedB2Job:
        return cls(d["label"], d.get("eiaid"), d["model"], d["sample_index"], saved_attempts(d),
                   d.get("instruction_hits", 0))


@dataclass(frozen=True)
class LoopRecord:
    """One instance's repair-loop record: the orchestrator's outcome at ``r_max_run`` repairs. ``complete``: every
    call of the outcome was answered."""

    inst: Instance
    r_max_run: int
    outcome: Outcome

    def to_json(self) -> dict[str, Any]:
        return {**self.inst.ids(), "model": GLM, "r_max_run": self.r_max_run, "outcome": self.outcome.as_dict(),
                "complete": all(a["status"] == "ok" for a in self.outcome.attempts)}


@dataclass(frozen=True)
class SavedLoop:
    """A saved repair-loop record (``LoopRecord.to_json``) as the loop summary and the scorer read it, parsed once."""

    label: str
    outcome: OutcomeRecord
    complete: bool

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> SavedLoop:
        return cls(d["label"], d["outcome"], d["complete"])


@dataclass
class RunDeps:
    """What a dev run reads (``lifecycle.Inputs``) and the directory it runs in (``DEV_DIR`` for the baselines run,
    ``M4_DIR`` for the loop plan's runs). ``lock``: the dev-holdout lock its summary reports under (None: the pinned
    lock, ``holdout.load()``, read when the run summarizes); ``now``: the clock of its marker (None: the wall clock);
    ``env``: the environment a plan on the test split must be allowed by (``preflight.target_refusals``)."""

    plan: dict[str, Any]
    split: dict[str, Any]
    index: viewer.Index
    descriptor_of: Callable[[str], Descriptor]  # label -> utility, eiaid, sector, schedule
    meta_of: Callable[[str], Meta]  # label -> IR meta (from the instance table; never from a model)
    load_pages: Callable[[str], list[str]]  # doc sha256 -> pages (only after check_dev)
    client: OpenRouterClient
    bench_sha256: dict[str, str]
    out_dir: Path
    root: Path
    commit: Callable[[], tuple[str, bool]] = lifecycle.git_commit
    lock: holdout.Lock | None = None
    now: Callable[[], str] | None = None
    env: Mapping[str, str] = field(default_factory=dict)  # what a test-split plan is checked against (empty: refused)

    def holdout_lock(self) -> holdout.Lock:
        return holdout.load() if self.lock is None else self.lock


def call_name(call: dict[str, Any]) -> str:
    return f"{call['model'].split('/')[0]}-s{call['sample_index']}"


def run_dev(deps: RunDeps, *, resume: bool = False, workers: int = 4,
            validate: lifecycle.Validator = plan_mod.validate_plan, shrink: bool = False,
            oracle: bool = False) -> dict[str, Any]:
    """``validate`` is the plan's own validator (the baselines plan's by default; B3 and the further baseline plans
    pass their own). ``shrink``: when the worst case with the real prompts does not fit min(run slice, the
    sub-budget's headroom), drop the plan's ``shrink_order`` models (or, for
    ``long_documents``, its long-document instances, ``plan.fit_long_documents``) in order until it does (what was
    dropped goes into the marker; a resume leaves out the long-document instances its first start left out); without
    it such a run is refused ``worst_case_over_headroom`` before anything is sent. ``oracle``: the plan is the oracle
    diagnostic's (the answer key's pages), the one path that may run one; every other call refuses such a plan. Its
    prompts send the pages of the plan's page-list file (``_oracle_pages``). A plan with ``per_instance_cap_usd`` is
    refused ``over_per_instance_cap`` (the labels) when a job's worst case passes it, and holds each call against both
    the run slice and its job's cap (``CappedGuard``): a call over its job's cap is refused alone. A plan sized from
    measured cost (``sizing.sized_usd``) starts when the smaller of its sized $ and its unfinished jobs' worst case
    fits (``sized_cost_over_headroom`` otherwise), and each live call keeps only its charge held on the run slice."""
    opened = lifecycle.open_run(deps, Path(deps.out_dir), validate, resume=resume, env=deps.env, oracle=oracle)
    plan = DevPlan.from_json(deps.plan)

    def calls(docs: dict[str, list[str]]) -> lifecycle.Calls[Job]:
        template = prompt_mod.load_template(deps.root / plan.prompt_path)
        jobs: list[Job] = []
        by_model: Counter[str] = Counter()
        by_label: dict[str, float] = {}
        cached = 0  # jobs that replay whole from the response cache (counted only when the plan says they cost $0)
        if oracle:
            sent = _oracle_pages(deps.root, deps.plan, docs)
        else:
            sent = None if plan.retrieval_k is None else _planned_pages(deps, plan, docs, plan.retrieval_k)
        for inst in plan.instances:
            pages = docs[inst.doc_sha256]
            if sent is None:
                first, n_hits = _first(deps, template, inst, pages, {"experiment": plan.experiment})
            else:
                first, n_hits = _first_retrieved(deps, template, inst, pages, sent[inst.label])
            for call in plan.calls:
                job = (inst, call, first, n_hits)
                w = _job_worst(deps, plan, template, job)
                cached += int(w == 0.0)
                by_model[call.model] += w
                by_label[inst.label] = by_label.get(inst.label, 0.0) + w
                jobs.append(job)
        worst = float(sum(by_model.values()))
        room = lifecycle.room_usd(deps.client, plan.experiment, plan.slice_usd)
        tail: lifecycle.Pins = {}
        if plan.shrink_order == (plan_mod.LONG_DOCUMENTS,):  # whole instances, not models
            before = [] if opened.previous is None else plan_mod.dropped_before(opened.previous.marker)
            dropped = plan_mod.fit_long_documents(deps.plan["instances"], by_label, room, shrink=shrink,
                                                  dropped_before=before)
            jobs = [j for j in jobs if j[0].label not in dropped]
            worst, tail = plan_mod.kept_worst(deps.plan["instances"], by_label, dropped), plan_mod.dropped_pins(dropped)
        elif shrink and plan.shrink_order:
            dropped = plan_mod.shrunk([c.model for c in plan.calls], by_model, list(plan.shrink_order), room)
            jobs = [j for j in jobs if j[1].model not in dropped]
            worst = float(sum(v for m, v in by_model.items() if m not in dropped))
            tail = {"dropped_models": ",".join(dropped)} if dropped else {}
        cap = plan.per_instance_cap_usd
        if cap is not None and (over := sorted(lab for lab, w in by_label.items() if w > cap + 1e-12)):
            raise preflight.RunRefused("over_per_instance_cap", over)
        guard = SliceGuard(plan.slice_usd)
        stop = threading.Event()  # a refusal (ledger or slice) stops every job: nothing more is sent

        def one(job: Job) -> dict[str, Any]:
            inst, call, first, n_hits = job
            held = guard if cap is None else CappedGuard(cap, guard)
            send = ClientSender(deps.client, plan.experiment, call.model, plan.settings[call.model], call.temperature,
                                call.sample_index, held, stop, settle_to_charged=plan.sized_usd is not None)
            attempts = compile_b2(send, template, first, deps.meta_of(inst.label), plan.max_schema_retries)
            return B2Record(inst, call, attempts, n_hits).to_json()

        return lifecycle.Calls(experiment=plan.experiment, slice_usd=plan.slice_usd, jobs=jobs, worst_usd=worst,
                               send=one, record_name=call_name,
                               summarize=lambda recs: lifecycle.Summary.of(
                                   summarize_run(recs, guard.held_usd, lock=deps.holdout_lock())),
                               marker_head=lifecycle.plan_pins(deps.plan),
                               marker_tail=tail | ({"cached_jobs": cached} if plan.cached_jobs_free else {})
                               | ({} if plan.sized_usd is None else {"sized_usd": f"{plan.sized_usd:.6f}"}),
                               preflight_usd=plan.sized_usd)

    return lifecycle.execute(deps, opened, calls, workers=workers, now=deps.now)


def _job_worst(deps: RunDeps, plan: DevPlan, template: dict[str, str], job: Job) -> float:
    return job_worst(deps.client, deps.meta_of, plan, template, job)


def job_worst(client: OpenRouterClient, meta_of: Callable[[str], Meta], plan: DevPlan, template: dict[str, str],
              job: Job) -> float:
    """A job's worst case in $: B2 at ``max_tokens`` on every call. A plan that says a cached job costs nothing
    (``cached_jobs_free``) first replays the job from the response cache alone ($0, nothing sent): if every attempt
    is found there, the run will replay the same requests and the job's worst case is $0. Both use the client's route
    and prices for the model (a plan's own, when the client carries them)."""
    inst, call, first, _ = job
    settings = plan.settings[call.model]
    own = client.prices.get(call.model)
    if plan.cached_jobs_free:
        replay = CacheSender(client.cache, call.model, settings, call.temperature, call.sample_index, url=client.url,
                             route=None if own is None else own.route())
        compile_b2(replay, template, first, meta_of(inst.label), plan.max_schema_retries)
        if replay.misses == 0:
            return 0.0
    if own is not None:
        return own.compile_worst_usd(estimate_prompt_tokens(first), settings["max_tokens"], plan.retry_overhead,
                                     plan.max_schema_retries)
    return plan_mod.call_worst_usd(call.model, estimate_prompt_tokens(first), plan.retry_overhead,
                                   plan.max_schema_retries, settings["max_tokens"])


def summarize_run(records: list[dict[str, Any]], slice_held_usd: float = 0.0, *, lock: holdout.Lock) -> dict[str, Any]:
    """Aggregates; ``failed_calls`` lists a failed or refused call by ID only for tune utilities while the dev-holdout
    ``lock`` is on (holdout ones are counted in ``failed_calls_holdout_withheld``)."""
    jobs = [SavedB2Job.from_json(r) for r in records]
    status: Counter[str] = Counter()
    first_parse: Counter[str] = Counter()
    retried: Counter[str] = Counter()
    failed = []
    for j in jobs:
        for a in j.attempts:
            status[a.status] += 1
            if a.status in ("failed", "refused"):
                failed.append({"label": j.label, "eiaid": j.eiaid, "model": j.model, "attempt": a.index,
                               "error": a.error[:120]})
        if j.attempts and j.attempts[0].status == "ok":
            first_parse[f"{j.model}|{j.attempts[0].parse_reason}"] += 1
        retried[f"{j.model}|retries={len(j.attempts) - 1}"] += 1
    complete = all(a.status == "ok" for j in jobs for a in j.attempts) and all(j.attempts for j in jobs)
    failed, withheld = lock.tune_only(failed, lambda f: f["eiaid"])
    return {
        "jobs": len(jobs), "calls": sum(status.values()), "by_status": dict(sorted(status.items())),
        "complete": complete, "attempt0_parse": dict(sorted(first_parse.items())),
        "retries": dict(sorted(retried.items())),
        "by_model": token_totals((j.model, a.as_dict()) for j in jobs for a in j.attempts),
        "failed_calls": failed,
        "failed_calls_holdout_withheld": withheld,
        "instruction_hits": sum(j.instruction_hits for j in jobs),
        "slice_held_usd": round(slice_held_usd, 6),
    }


# --- the loop plan's runs --------------------------------------------------------------------------------------------

def glm_tier(send: Send, settings: Settings) -> Tier:
    p = price_for(GLM)
    return Tier("cheap", GLM, plan_mod.FAMILIES[GLM], send, p.usd_per_m_in, p.usd_per_m_out, settings["max_tokens"])


def loop_config(r_max: int, max_usd: float, *, name: str = "loop-h1") -> Config:
    """The repair-loop configuration: one model, V0-V2 feedback, V5 disabled, V4 disabled (so no escalation)."""
    return Config(name, r_max, v4=False, v5=False, tau_v4=None,
                  limits=Limits(1 + r_max, max_usd, plan_mod.WALL_CLOCK_S))


def _first(deps: RunDeps, template: dict[str, str], inst: Instance, pages: list[str], tags: dict[str, str]
           ) -> tuple[list[dict[str, str]], int]:
    """The first prompt and how many instruction-like passages the document holds; those are logged under ``tags``
    (the experiment, and the run when a plan has several) by IDs and pattern names, and never obeyed."""
    hits = [[p + 1, name] for p, name in instruction_hits(pages)]
    deps.client.spans.write("prompt_instruction_hits", **tags, label=inst.label, doc_sha256=inst.doc_sha256, hits=hits)
    return prompt_mod.build_messages(template, deps.descriptor_of(inst.label), pages), len(hits)


def _planned_pages(deps: RunDeps, plan: DevPlan, docs: Mapping[str, list[str]], k: int) -> dict[str, list[int]]:
    """Per instance, the ``k`` pages the page index ranks best for its descriptor, in page order. Refuses
    ``pages_sent_changed`` (the labels), before any prompt is built or logged, when they are not the pages the plan
    names: a change to the index or to the extracted text would otherwise send pages the committed plan never named."""
    sent = {i.label: select_pages(deps.descriptor_of(i.label), docs[i.doc_sha256], k) for i in plan.instances}
    if changed := [lab for lab, numbers in sent.items() if tuple(numbers) != plan.pages_sent.get(lab)]:
        raise preflight.RunRefused("pages_sent_changed", changed)
    return sent


def _oracle_pages(root: Path, plan_json: Mapping[str, Any], docs: Mapping[str, list[str]]) -> dict[str, list[int]]:
    """An oracle plan's page lists, from its git-ignored page-list file, before any prompt is built or logged. The
    runner cannot re-derive them (it never reads the answer key), so it trusts the file the plan pins: refused
    ``pages_sent_changed`` if the file is missing, its sha256 is not the plan's ``pages_sha256`` or its labels are not
    the plan's instances'; then ``pages_sent_out_of_range`` (the labels) for a list that is empty, not strictly
    increasing, or holds a page outside the loaded document."""
    pages = oracle_mod.read_pages(plan_json, root)
    if pages is None:
        raise preflight.RunRefused("pages_sent_changed")
    n_pages = {i["label"]: len(docs[i["doc_sha256"]]) for i in plan_json["instances"]}
    if bad := oracle_mod.out_of_range(pages, n_pages):
        raise preflight.RunRefused("pages_sent_out_of_range", bad)
    return pages


def _first_retrieved(deps: RunDeps, template: dict[str, str], inst: Instance, pages: list[str], numbers: list[int]
                     ) -> tuple[list[dict[str, str]], int]:
    """``_first`` for a retrieval plan: the prompt sends only the pages ``numbers`` (``_planned_pages``), in page
    order, each behind its number in the whole document. Only those pages are scanned for instruction-like passages;
    the log line gives their page numbers in the whole document and names the pages sent."""
    descriptor = deps.descriptor_of(inst.label)
    hits = [[numbers[i], name] for i, name in instruction_hits([pages[n - 1] for n in numbers])]
    deps.client.spans.write("prompt_instruction_hits", experiment=deps.plan["experiment"], label=inst.label,
                            doc_sha256=inst.doc_sha256, hits=hits, pages_sent=numbers)
    return prompt_mod.build_messages(template, descriptor, pages, numbers), len(hits)


def run_loop(deps: RunDeps, *, resume: bool = False, workers: int = 4) -> dict[str, Any]:
    opened = lifecycle.open_run(deps, Path(deps.out_dir) / LOOP, plan_mod.validate_loop_plan, resume=resume,
                                env=deps.env)
    plan = LoopPlan.from_json(deps.plan)
    r_max = plan.loop.r_max_run

    def calls(docs: dict[str, list[str]]) -> lifecycle.Calls[LoopJob]:
        template = prompt_mod.load_template(deps.root / plan.prompt_path)
        tags = {"experiment": plan_mod.EXPERIMENT, "run": LOOP}
        jobs: list[LoopJob] = []
        worst = 0.0
        for inst in plan.instances:
            first, _ = _first(deps, template, inst, docs[inst.doc_sha256], tags)
            worst += plan_mod.call_worst_usd(GLM, estimate_prompt_tokens(first), plan.retry_overhead, r_max)
            jobs.append((inst, first))
        guard, stop = SliceGuard(plan.loop.slice_usd), threading.Event()

        def one(job: LoopJob) -> dict[str, Any]:
            inst, first = job
            send = ClientSender(deps.client, plan_mod.EXPERIMENT, GLM, plan.settings, 0.0, 0, guard, stop)
            verify = InstanceVerifier(docs[inst.doc_sha256], deps.meta_of(inst.label))  # V5 disabled in the repair loop
            o = Orchestrator(loop_config(r_max, inst.loop_worst_usd), [glm_tier(send, plan.settings)], template,
                             first, verify, emit=deps.client.spans.write, label=inst.label).run()
            return LoopRecord(inst, r_max, o).to_json()

        return lifecycle.Calls(experiment=plan_mod.EXPERIMENT, slice_usd=plan.loop.slice_usd, jobs=jobs,
                               worst_usd=worst, send=one, record_name=lambda r: LOOP,
                               summarize=lambda recs: lifecycle.Summary.of(summarize_loop(recs, guard.held_usd)),
                               marker_tail={"run": LOOP, "r_max_run": r_max})

    return lifecycle.execute(deps, opened, calls, workers=workers, now=deps.now)


def summarize_loop(records: list[dict[str, Any]], slice_held_usd: float = 0.0) -> dict[str, Any]:
    loops = [SavedLoop.from_json(r) for r in records]
    status: Counter[str] = Counter()
    decisions: Counter[str] = Counter()
    repairs: Counter[int] = Counter()
    charged = cached = 0.0
    for r in loops:
        o = r.outcome
        decisions[f"{o['decision']}:{o['reason']}"] += 1
        repairs[sum(t["to"] == "Repair" for t in o["transitions"])] += 1
        for a in o["attempts"]:
            status[a["status"]] += 1
            charged += a.get("charged_usd") or 0.0
            cached += int(bool(a.get("cached")))
    return {"jobs": len(loops), "calls": sum(status.values()), "by_status": dict(sorted(status.items())),
            "complete": all(r.complete for r in loops), "decisions": dict(sorted(decisions.items())),
            "repairs": {str(k): v for k, v in sorted(repairs.items())}, "cached_calls": int(cached),
            "charged_usd": round(charged, 6), "slice_held_usd": round(slice_held_usd, 6)}


def derived_n(base: Path, n_max: int) -> int:
    """B2-n's n, from ``derivation.json`` once the loop run is completed; refuses ``loop_not_completed``,
    ``no_derivation`` or ``n_over_plan_max`` (n must be odd, >= 3 and <= the plan's ``n_max``)."""
    if not lifecycle.completed(lifecycle.read_marker(base / LOOP)):
        raise preflight.RunRefused("loop_not_completed")
    dp = base / DERIVATION
    if not dp.exists():
        raise preflight.RunRefused("no_derivation")
    n: int | None = json.loads(dp.read_text()).get("n")
    if n is None or n > n_max or n < 3 or n % 2 == 0:
        raise preflight.RunRefused("n_over_plan_max", {"n": n, "n_max": n_max})
    return n


def run_b2n(deps: RunDeps, *, resume: bool = False, workers: int = 4) -> dict[str, Any]:
    base = Path(deps.out_dir)
    opened = lifecycle.open_run(deps, base / B2N, plan_mod.validate_loop_plan, resume=resume, env=deps.env)
    plan = LoopPlan.from_json(deps.plan)
    b2n = plan.b2n
    n = derived_n(base, b2n.n_max)

    def calls(docs: dict[str, list[str]]) -> lifecycle.Calls[B2nJob]:
        template = prompt_mod.load_template(deps.root / plan.prompt_path)
        tags = {"experiment": plan_mod.EXPERIMENT, "run": B2N}
        jobs: list[B2nJob] = []
        worst = 0.0
        for inst in plan.instances:
            first, _ = _first(deps, template, inst, docs[inst.doc_sha256], tags)
            for s in range(1, n):
                worst += plan_mod.call_worst_usd(GLM, estimate_prompt_tokens(first), plan.retry_overhead,
                                                 b2n.max_schema_retries)
                jobs.append((inst, first, s))
        guard, stop = SliceGuard(b2n.slice_usd), threading.Event()

        def one(job: B2nJob) -> dict[str, Any]:
            inst, first, s = job
            call = Call(GLM, s, b2n.temperature)
            send = ClientSender(deps.client, plan_mod.EXPERIMENT, GLM, plan.settings, call.temperature, s, guard, stop)
            atts = compile_b2(send, template, first, deps.meta_of(inst.label), b2n.max_schema_retries)
            return B2Record(inst, call, atts).to_json()

        return lifecycle.Calls(experiment=plan_mod.EXPERIMENT, slice_usd=b2n.slice_usd, jobs=jobs, worst_usd=worst,
                               send=one, record_name=lambda r: f"glm-s{r['sample_index']}",
                               summarize=lambda rs: lifecycle.Summary.of(
                                   summarize_run(rs, guard.held_usd, lock=deps.holdout_lock()) | {"n": n}),
                               marker_tail={"run": B2N, "n": n})

    return lifecycle.execute(deps, opened, calls, workers=workers, now=deps.now)
