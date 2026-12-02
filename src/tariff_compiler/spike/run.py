"""P0.5 runner: executes ``prereg/p05-plan.json`` exactly once (spec §19.2 P0.5, hillclimb v6 §2.1-2.2), in
``runs/p05/`` through the run lifecycle (``runs/lifecycle.py``: its refusals, marker, call records and summary).

The spike's own parts:
- its plan check (``validate_plan``): settings the provider accepts for every model, probe reasoning equal to the
  spike's, prompt file present with the pinned sha256 and its overhead within the plan's estimate, worst case
  consistent and within the sub-budget;
- a dirty tree is refused naming the watched paths (``lifecycle.WATCHED``);
- it has no run slice: the summed worst case of every planned call, with the real prompts, is held against the
  ``spike`` sub-budget's headroom alone;
- every call goes through the guard (experiment ``spike``) and the cache, so a resumed run replays finished calls
  for $0. Each call's record (reply text included) goes to the git-ignored ``runs/p05/calls/``; the summary and the
  marker hold aggregates and identifiers only.

The plan is parsed once its checks have passed (``SpikePlan``); a call's record is written from a ``SpikeRecord`` and
read back, by the run summary and by the scorer (``score.py``), as a ``SavedCall``.

``load_bench``, ``bench_unpinned`` and ``check_dev`` (``runs/preflight.py``) are imported here because the replay
check (``replay_keys.py``) imports them from this module (frozen names, docs/contraction.md).
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from tariff_compiler import holdout, paths, viewer
from tariff_compiler.bench import plan as plan_mod
from tariff_compiler.data.extract import instruction_hits
from tariff_compiler.llm.client import (
    CallFailed,
    ChatResult,
    KeyNotFound,
    OpenRouterClient,
    PaidCallsDisabled,
    estimate_prompt_tokens,
)
from tariff_compiler.llm.ledger import BudgetRefused
from tariff_compiler.llm.models import price_for
from tariff_compiler.runs import lifecycle, preflight
from tariff_compiler.runs.preflight import Instance, bench_unpinned, check_dev, load_bench
from tariff_compiler.runs.records import token_totals
from tariff_compiler.spike import prompt as prompt_mod
from tariff_compiler.spike.parse import Parsed, parse

EXPERIMENT = "spike"
P05_DIR = paths.ROOT / "runs" / "p05"

Arm = Literal["open_book", "closed_book"]
CallStatus = Literal["ok", "failed", "refused", "not_sent"]
Messages = list[dict[str, str]]
Key = tuple[str, str, str, int]  # (label, model, arm, sample index): one planned call of one instance

__all__ = ["EXPERIMENT", "P05_DIR", "NoReply", "Reply", "SavedCall", "SavedReply", "SpikeCall", "SpikeDeps",
           "SpikePlan", "SpikeRecord", "bench_unpinned", "call_name", "check_dev", "load_bench", "model_settings",
           "run_spike", "summarize_run", "validate_plan"]


def model_settings(plan: Mapping[str, Any], model: str) -> dict[str, Any]:
    """The plan's request settings for ``model``. prereg-v0's plan had one top-level ``reasoning`` / ``max_tokens``
    for every model; it is read the same way so that its GLM setting is reported, not skipped."""
    if "models" in plan:
        return plan["models"].get(model) or {}
    return {"reasoning": plan.get("reasoning"), "max_tokens": plan.get("max_tokens")}


def validate_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    def no_max_tokens(m: str, s: dict[str, Any]) -> list[str]:
        return [] if isinstance(s.get("max_tokens"), int) and s["max_tokens"] > 0 else [f"no_max_tokens:{m}"]

    problems = preflight.identity_problems(plan, EXPERIMENT, split_sha256)
    models = {c["model"] for c in plan.get("calls_per_instance", [])} | {p["model"] for p in plan.get("probes", [])}
    problems += preflight.model_problems(sorted(models), lambda m: model_settings(plan, m), no_max_tokens)
    for p in plan.get("probes", []):
        if p.get("reasoning") != model_settings(plan, p["model"]).get("reasoning"):
            problems.append(f"probe_reasoning_differs:{p['model']}")
    pr = plan.get("prompt") or {}
    if bad_prompt := preflight.prompt_problem(pr, root):
        problems.append(bad_prompt)
    else:
        tmpl = prompt_mod.load_template(root / pr["path"])
        desc = {"utility": "x" * 80, "eiaid": 999999, "sector": "Commercial", "schedule": "x" * 120}
        if prompt_mod.overhead_tokens(tmpl, 100, desc) > pr.get("overhead_tokens_est", 0):
            problems.append("prompt_overhead_over_estimate")
    wc = plan.get("worst_case_usd") or {}
    if preflight.worst_case_differs(plan_mod.worst_case_usd(plan.get("instances", [])), wc):
        problems.append("worst_case_mismatch")
    if wc.get("total", 0) > plan.get("sub_budget_usd", 0):
        problems.append("worst_case_over_sub_budget")
    return problems


# --- the plan and the call records, as the run and the scorer read them ----------------------------------------------

def _name(model: str, arm: str, sample_index: int) -> str:
    return f"{model.split('/')[0]}-{arm}-s{sample_index}"


def call_name(call: Mapping[str, Any]) -> str:
    """A planned call's name, which is also its record's file name under ``calls/<label>/``."""
    return _name(call["model"], call["arm"], call["sample_index"])


@dataclass(frozen=True)
class SpikeCall:
    """One planned call per instance (``calls_per_instance``): a model, an arm and a sample."""

    model: str
    arm: Arm
    sample_index: int
    temperature: float  # as the plan holds it: 0 and 0.0 give different cache keys

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> SpikeCall:
        return cls(d["model"], d["arm"], d["sample_index"], d["temperature"])

    def to_json(self) -> dict[str, Any]:
        return {"model": self.model, "arm": self.arm, "sample_index": self.sample_index,
                "temperature": self.temperature}


@dataclass(frozen=True)
class SpikePlan:
    """The spike plan as its run and its scorer read it, parsed once its checks have passed: the instances, the calls
    made for each, and each called model's request settings (``model_settings``)."""

    instances: tuple[Instance, ...]
    calls: tuple[SpikeCall, ...]  # per instance
    settings: Mapping[str, dict[str, Any]]

    @classmethod
    def from_json(cls, plan: Mapping[str, Any]) -> SpikePlan:
        calls = tuple(SpikeCall.from_json(c) for c in plan["calls_per_instance"])
        return cls(tuple(Instance.from_json(i) for i in plan["instances"]), calls,
                   {c.model: model_settings(plan, c.model) for c in calls})


def _finish_reason(raw: dict[str, Any]) -> str | None:
    try:
        return raw["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        return None


@dataclass(frozen=True)
class Reply:
    """An answered call as its record holds it: the cache key its reply is replayed by, usage and charge, how the
    reply parsed, and its text."""

    cache_key: str
    cached: bool
    finish_reason: str | None
    prompt_tokens: int
    prompt_tokens_est: int
    completion_tokens: int
    reasoning_tokens: int | None
    charged_usd: float
    served_by: str | None
    parse_reason: str
    content: str

    @classmethod
    def of(cls, r: ChatResult) -> Reply:
        finish = _finish_reason(r.raw)
        usage = r.raw.get("usage") or {}
        return cls(r.cache_key, r.cached, finish, r.prompt_tokens, r.prompt_tokens_est, r.completion_tokens,
                   (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"), r.charged_usd,
                   r.raw.get("provider"), parse(r.content, finish).reason, r.content)

    def to_json(self) -> dict[str, Any]:
        return {"status": "ok", "cache_key": self.cache_key, "cached": self.cached, "finish_reason": self.finish_reason,
                "prompt_tokens": self.prompt_tokens, "prompt_tokens_est": self.prompt_tokens_est,
                "completion_tokens": self.completion_tokens, "reasoning_tokens": self.reasoning_tokens,
                "charged_usd": self.charged_usd, "served_by": self.served_by, "parse_reason": self.parse_reason,
                "content": self.content}


@dataclass(frozen=True)
class NoReply:
    """A call with no reply: ``refused`` by the guard (nothing more is sent after it), ``failed``, or ``not_sent``
    after a refusal stopped the run. ``error`` is the refusal's type name, the failure (cut to 300 characters) or
    ``run_stopped``."""

    status: Literal["failed", "refused", "not_sent"]
    error: str

    def to_json(self) -> dict[str, Any]:
        return {"status": self.status, "error": self.error}


@dataclass(frozen=True)
class SpikeRecord:
    """One call's record as the run writes it to ``calls/<label>/<call_name>.json``. ``to_json`` gives the file's keys
    in order: the instance's IDs, the planned call, then the reply or why there is none."""

    inst: Instance
    call: SpikeCall
    outcome: Reply | NoReply

    def to_json(self) -> dict[str, Any]:
        return {**self.inst.ids(), **self.call.to_json(), **self.outcome.to_json()}


@dataclass(frozen=True)
class SavedReply:
    """A saved reply as the summary and the scorer read it: why generation stopped, and the reply text through
    ``parse`` (its reason code and, when it parsed, the program and its citations)."""

    finish_reason: str | None
    parsed: Parsed


@dataclass(frozen=True)
class SavedCall:
    """A saved call record (``SpikeRecord.to_json``) as the run summary and the scorer read it, parsed once: the call
    it answers, and its reply or why there is none. ``eiaid`` is None when the record does not name its utility (a
    holdout report then withholds it)."""

    label: str
    eiaid: int | None
    model: str
    arm: Arm
    sample_index: int
    outcome: SavedReply | NoReply

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> SavedCall:
        outcome: SavedReply | NoReply
        if d["status"] == "ok":
            outcome = SavedReply(d.get("finish_reason"), parse(d["content"], d.get("finish_reason")))
        else:
            outcome = NoReply(d["status"], d["error"])
        return cls(d["label"], d.get("eiaid"), d["model"], d["arm"], d["sample_index"], outcome)

    @property
    def key(self) -> Key:
        return self.label, self.model, self.arm, self.sample_index

    @property
    def name(self) -> str:
        return _name(self.model, self.arm, self.sample_index)

    @property
    def status(self) -> CallStatus:
        return "ok" if isinstance(self.outcome, SavedReply) else self.outcome.status


# --- the run --------------------------------------------------------------------------------------------------------

Job = tuple[Instance, SpikeCall, Messages]


@dataclass
class SpikeDeps:
    plan: dict[str, Any]
    split: dict[str, Any]
    index: viewer.Index
    descriptor_of: Callable[[str], dict[str, Any]]  # label -> utility, eiaid, sector, schedule
    load_pages: Callable[[str], list[str]]  # doc sha256 -> page texts or DocumentUnavailable (only after check_dev)
    client: OpenRouterClient
    bench_sha256: dict[str, str]  # Bench.sha256 of the files ``split`` and ``index`` were built from
    commit: Callable[[], tuple[str, bool]] = lifecycle.git_commit
    out_dir: Path = P05_DIR
    root: Path = paths.ROOT


def run_spike(deps: SpikeDeps, *, resume: bool = False, workers: int = 4) -> dict[str, Any]:
    def calls(docs: dict[str, list[str]]) -> lifecycle.Calls[Job]:
        plan = SpikePlan.from_json(deps.plan)
        template = prompt_mod.load_template(deps.root / deps.plan["prompt"]["path"])
        jobs: list[Job] = []
        hits_total = 0
        for inst in plan.instances:
            desc = deps.descriptor_of(inst.label)
            pages = docs[inst.doc_sha256]
            hits = [[p + 1, name] for p, name in instruction_hits(pages)]  # data, never obeyed (R6); IDs + pattern only
            hits_total += len(hits)
            deps.client.spans.write("prompt_instruction_hits", experiment=EXPERIMENT, label=inst.label,
                                    doc_sha256=inst.doc_sha256, hits=hits)
            for call in plan.calls:
                if call.arm == "open_book":
                    msgs = prompt_mod.build_messages(template, "open_book", desc, pages)
                else:
                    msgs = prompt_mod.build_messages(template, "closed_book", desc)
                jobs.append((inst, call, msgs))
        worst = sum(price_for(c.model).worst_case_usd(estimate_prompt_tokens(msgs),
                                                      plan.settings[c.model]["max_tokens"])
                    for _, c, msgs in jobs)
        stop = threading.Event()

        def send(call: SpikeCall, msgs: Messages) -> Reply | NoReply:
            if stop.is_set():
                return NoReply("not_sent", "run_stopped")
            s = plan.settings[call.model]
            try:
                r = deps.client.chat(experiment=EXPERIMENT, model=call.model, messages=msgs,
                                     max_tokens=s["max_tokens"], temperature=call.temperature,
                                     sample_index=call.sample_index, reasoning=s["reasoning"])
            except BudgetRefused as e:  # includes PaidWorkStopped: nothing more is sent
                stop.set()
                return NoReply("refused", type(e).__name__)
            except (CallFailed, PaidCallsDisabled, KeyNotFound) as e:
                return NoReply("failed", str(e)[:300])
            return Reply.of(r)

        def one(job: Job) -> dict[str, Any]:
            inst, call, msgs = job
            return SpikeRecord(inst, call, send(call, msgs)).to_json()

        return lifecycle.Calls(EXPERIMENT, None, jobs, worst, one, call_name,
                               lambda recs: lifecycle.Summary.of(summarize_run(recs, hits_total)),
                               marker_head=lifecycle.plan_pins(deps.plan))

    opened = lifecycle.open_run(deps, Path(deps.out_dir), validate_plan, resume=resume,
                                dirty_detail=list(lifecycle.WATCHED))
    return lifecycle.execute(deps, opened, calls, workers=workers)


def summarize_run(records: list[dict[str, Any]], instruction_hits_total: int = 0, lock: holdout.Lock | None = None
                  ) -> dict[str, Any]:
    """Aggregates; failed calls are listed by ID for tune utilities only while the dev-holdout lock is on."""
    lock = lock or holdout.load()
    saved = [SavedCall.from_json(r) for r in records]
    failed, withheld = lock.tune_only([(c, c.outcome) for c in saved if isinstance(c.outcome, NoReply)
                                       and c.outcome.status in ("failed", "refused")], lambda f: f[0].eiaid)
    by: dict[str, Counter[str]] = {}
    for c in saved:
        n = by.setdefault(c.name, Counter())
        n[c.status] += 1
        if isinstance(c.outcome, SavedReply):
            n[f"parse:{c.outcome.parsed.reason}"] += 1
            n["finish:" + str(c.outcome.finish_reason)] += 1
    status = Counter(c.status for c in saved)
    return {
        "calls": len(saved),
        "ok": status["ok"],
        "failed": status["failed"],
        "refused": status["refused"],
        "not_sent": status["not_sent"],
        "complete": all(c.status == "ok" for c in saved),
        "by_call": {k: dict(sorted(v.items())) for k, v in sorted(by.items())},
        "by_model": token_totals((r["model"], r) for r in records),
        "failed_calls": [{"label": c.label, "model": c.model, "arm": c.arm, "sample_index": c.sample_index,
                          "error": o.error} for c, o in failed],
        "failed_calls_holdout_withheld": withheld,
        "instruction_hits": instruction_hits_total,
    }
