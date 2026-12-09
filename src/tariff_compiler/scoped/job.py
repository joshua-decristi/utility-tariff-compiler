"""One scoped job: one instance through one arm, every call through a ``compiler.baselines.Send`` (a run's client
sender, a replay's cache sender, a fake in tests).

* ``typed``: one sub-task holding every kind; ``fixed``: identity, calendar, energy, the rest; ``model``: a planner
  call (one retry when its split is invalid) whose split runs, else the ``fixed`` split (``fallback``:
  ``plan_failed`` when every planner call answered, ``plan_not_answered`` when one got no reply); ``control``: the
  retry baseline B2 on the pinned IR prompt with the same pages.
* A sub-task is one call and, when its reply fails the format, its schema or its part checks, one retry shown the
  failed lines. Its first part is attempt 0's part when it passed the schema; its final part the latest attempt's
  part that passed it. A call with no reply (refused, failed, not sent) is never retried here, and the next
  sub-tasks still run (a stopped run's sender returns ``not_sent`` at no cost).
* Sub-tasks run in order, each given the context its kinds need from the earlier sub-tasks' final parts.
* The final output is the assembly of the final parts. The first output is the assembly of the first parts, known
  only when every sub-task's attempt 0 saw the context the first parts give (a retried part that feeds a later
  context and changed makes it unknown).

A job's record holds ids, codes and numbers only: never a reply, a page, the applicability or a program.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from tariff_compiler.compiler import prompt as ir_prompt
from tariff_compiler.compiler.baselines import Attempt, Send, compile_b2, final_attempt
from tariff_compiler.compiler.prompt import retry_messages
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.template import Descriptor
from tariff_compiler.scoped import decompose, parts
from tariff_compiler.scoped.decompose import Subtask

ARMS = ("typed", "fixed", "model", "control")
CAP_REFUSAL = "InstanceCapExceeded"  # the error prefix of a call refused by its own job's cap
COVERAGE_CODES = ("cell_uncovered", "cell_overlap")
CONTROL_RETRIES = 1

Emit = Callable[..., None]


def _noop(kind: str, **fields: Any) -> None:
    return None


@dataclass(frozen=True)
class Material:
    """One instance's own material: its label, document pages, descriptor and IR meta (none from the answer key)."""

    label: str
    pages: list[str]
    descriptor: Descriptor
    meta: Meta | None


@dataclass(frozen=True)
class Templates:
    scoped: dict[str, str]  # prereg/scoped-prompt-v0.md's sections
    ir: dict[str, str]  # the pinned IR prompt, for the control


def _codes(part: parts.Part, lines: Sequence[str]) -> list[str]:
    """A part's problem codes: its format reason, ``v0_invalid``, or each V1 code and ``calendar_cell_uncovered``."""
    if not part.ok:
        return [part.reason]
    out = []
    for line in lines:
        head, rest = line.split(": ", 1)
        code = rest.split(" ", 1)[0]
        out.append("calendar_" + code if head == "invariant (calendar)" else code)
    return out


@dataclass
class SubtaskRun:
    subtask: Subtask
    context: str
    attempts: list[Attempt] = field(default_factory=list)
    parts: list[parts.Part | None] = field(default_factory=list)  # None: the call got no reply
    codes: list[list[str]] = field(default_factory=list)  # the part-check codes of each attempt

    @property
    def first(self) -> dict[str, Any] | None:
        p = self.parts[0] if self.parts else None
        return p.values if p is not None and p.ok else None

    @property
    def final(self) -> dict[str, Any] | None:
        return next((p.values for p in reversed(self.parts) if p is not None and p.ok), None)

    @property
    def flagged(self) -> bool:
        return not self.attempts or self.attempts[0].status != "ok" or bool(self.codes[0])


def _attempt_record(a: Attempt, problems: list[str]) -> dict[str, Any]:
    return {"index": a.index, "status": a.status, "cache_key": a.cache_key, "cached": a.cached,
            "prompt_tokens": a.prompt_tokens, "prompt_tokens_est": a.prompt_tokens_est,
            "completion_tokens": a.completion_tokens, "reasoning_tokens": a.reasoning_tokens,
            "finish_reason": a.finish_reason, "charged_usd": a.charged_usd, "reserved_usd": a.reserved_usd,
            "served_by": a.served_by, "error": a.error[:120], "parse_reason": a.parse_reason, "problems": problems}


@dataclass
class JobRun:
    arm: str
    pages: tuple[int, ...]
    planner: list[Attempt] = field(default_factory=list)
    planner_codes: list[list[str]] = field(default_factory=list)
    fallback: str | None = None  # plan_failed | plan_not_answered (model arm only)
    subtasks: list[SubtaskRun] = field(default_factory=list)
    control: list[Attempt] = field(default_factory=list)

    @property
    def calls(self) -> list[Attempt]:
        """Every call of the job in the order it was made."""
        return [*self.planner, *(a for s in self.subtasks for a in s.attempts), *self.control]

    @property
    def first_known(self) -> bool:
        firsts = [s.first for s in self.subtasks]
        finals = [s.final for s in self.subtasks]
        return all(parts.context_for(s.subtask.kinds, [p for p in finals[:j] if p is not None]) ==
                   parts.context_for(s.subtask.kinds, [p for p in firsts[:j] if p is not None])
                   for j, s in enumerate(self.subtasks))

    def _assembled(self, values: Sequence[dict[str, Any] | None]) -> Attempt:
        ok = [a for a in self.calls if a.status == "ok"]
        reasoning = [a.reasoning_tokens for a in ok if a.reasoning_tokens is not None]
        text = parts.program_text(parts.assemble([v for v in values if v is not None]))
        return Attempt(0, "ok", content=text, finish_reason="stop", cached=bool(ok) and all(a.cached for a in ok),
                       charged_usd=sum(a.charged_usd for a in ok), prompt_tokens=sum(a.prompt_tokens for a in ok),
                       completion_tokens=sum(a.completion_tokens for a in ok),
                       reasoning_tokens=sum(reasoning) if reasoning else None)

    def first_output(self) -> Attempt | None:
        """The first output; None when it is unknown (or, for the control, when attempt 0 got no reply)."""
        if self.arm == "control":
            return self.control[0] if self.control and self.control[0].status == "ok" else None
        return self._assembled([s.first for s in self.subtasks]) if self.first_known else None

    def final_output(self) -> Attempt | None:
        if self.arm == "control":
            return final_attempt(self.control, "B2")
        return self._assembled([s.final for s in self.subtasks])

    @property
    def flagged(self) -> bool:
        """The job's own checks saw a problem on a first call: B2's retry condition for the control; else the
        planner's attempt 0 got no reply or an invalid split, or a sub-task's attempt 0 got no reply or failed."""
        if self.arm == "control":
            return not self.control or not self.control[0].clean
        planner = bool(self.planner) and (self.planner[0].status != "ok" or bool(self.planner_codes[0]))
        return planner or any(s.flagged for s in self.subtasks)

    @property
    def cap_refused(self) -> int:
        return sum(a.status == "refused" and a.error.startswith(CAP_REFUSAL) for a in self.calls)

    @property
    def complete(self) -> bool:
        """Every call answered or refused by this job's own cap; anything else (a failed call, the slice, the ledger,
        the run's stop) leaves it for a resume."""
        return all(a.status == "ok" or (a.status == "refused" and a.error.startswith(CAP_REFUSAL))
                   for a in self.calls)

    @property
    def coverage_retries_outside_calendar(self) -> int:
        """Retries of a sub-task without the calendar started by a coverage finding after the calendar ran: such a
        retry can fix a period name, not the calendar's hours."""
        n, calendar_ran = 0, False
        for s in self.subtasks:
            if "calendar" in s.subtask.kinds:
                calendar_ran = True
            elif calendar_ran and len(s.attempts) > 1 and set(s.codes[0]) & set(COVERAGE_CODES):
                n += 1
        return n

    def record(self) -> dict[str, Any]:
        """Codes and numbers only."""
        planner = None if self.arm != "model" else {
            "attempts": [_attempt_record(a, c) for a, c in zip(self.planner, self.planner_codes, strict=True)],
            "fallback": self.fallback}
        subtasks = [{"kinds": list(s.subtask.kinds), "pages": list(s.subtask.pages), "context_chars": len(s.context),
                     "attempts": [_attempt_record(a, c) for a, c in zip(s.attempts, s.codes, strict=True)],
                     "first_ok": s.first is not None, "final_ok": s.final is not None,
                     "problem_counts": dict(Counter(c for cs in s.codes for c in cs))} for s in self.subtasks]
        return {"arm": self.arm, "pages": list(self.pages), "planner": planner, "subtasks": subtasks,
                "control": [_attempt_record(a, sorted(a.v1)) for a in self.control], "first_known": self.first_known,
                "flagged": self.flagged, "cap_refused": self.cap_refused,
                "coverage_retries_outside_calendar": self.coverage_retries_outside_calendar,
                "complete": self.complete,
                "calls": [{"status": a.status, "cache_key": a.cache_key, "error": a.error[:120]} for a in self.calls]}


def saved_attempts(rec: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """A saved job record's attempts: the planner's, each sub-task's, the control's."""
    planner = (rec.get("planner") or {}).get("attempts") or []
    return [*planner, *(a for s in rec["subtasks"] for a in s["attempts"]), *rec["control"]]


def stopped(call: Mapping[str, Any]) -> bool:
    """A saved call cut by the run's stop: not sent, or refused by anything but its own job's cap."""
    return call["status"] == "not_sent" or (call["status"] == "refused"
                                            and not str(call.get("error", "")).startswith(CAP_REFUSAL))


def _sent(m: Material, pages: Sequence[int]) -> dict[int, str]:
    return {n: m.pages[n - 1] for n in pages}


@dataclass(frozen=True)
class _Calls:
    """How one job's calls are made: its material, sender, prompts and span sink."""

    m: Material
    send: Send
    t: Templates
    emit: Emit

    def plan(self, job: JobRun) -> list[Subtask]:
        """The planner's split in dependency order, or the fixed split with the reason in ``job.fallback``."""
        sent = _sent(self.m, job.pages)
        parts.log_instruction_hits(self.emit, self.m.label, (), sent, "none")
        first = decompose.planner_messages(self.t.scoped, self.m.descriptor, sent)
        messages = first
        for k in range(2):
            a = self.send(messages, k)
            job.planner.append(a)
            if a.status != "ok":
                job.planner_codes.append([])
                job.fallback = "plan_not_answered"
                return decompose.fixed(job.pages)
            reading = decompose.read_plan(a.content, a.finish_reason, job.pages)
            a.parse_reason = "ok" if reading.subtasks is not None else "invalid_plan"
            job.planner_codes.append(reading.codes)
            if reading.subtasks is not None:
                return reading.subtasks
            messages = retry_messages(self.t.scoped, first, a.content, reading.problems)
        job.fallback = "plan_failed"
        return decompose.fixed(job.pages)

    def subtask(self, s: Subtask, earlier: list[dict[str, Any]]) -> SubtaskRun:
        context = parts.context_for(s.kinds, earlier)
        sent = _sent(self.m, s.pages)
        parts.log_instruction_hits(self.emit, self.m.label, s.kinds, sent, context)
        first = parts.subtask_messages(self.t.scoped, self.m.descriptor, s.kinds, sent, context)
        run = SubtaskRun(s, context)
        messages = first
        for k in range(2):
            a = self.send(messages, k)
            run.attempts.append(a)
            if a.status != "ok":
                run.parts.append(None)
                run.codes.append([])
                break
            part = parts.parse_part(a.content, a.finish_reason, s.kinds)
            lines = parts.part_problems(s.kinds, part, earlier)
            a.parse_reason = part.reason
            run.parts.append(part)
            run.codes.append(_codes(part, lines))
            if not lines:
                break
            messages = retry_messages(self.t.scoped, first, a.content, lines)
        return run


def run_job(arm: str, m: Material, pages: Sequence[int], send: Send, templates: Templates,  # noqa: PLR0913
            emit: Emit = _noop) -> JobRun:
    """One instance through ``arm`` on the given 1-based ``pages`` (page order)."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    job = JobRun(arm, tuple(pages))
    if arm == "control":
        parts.log_instruction_hits(emit, m.label, (), _sent(m, job.pages), "none")
        first = ir_prompt.build_messages(templates.ir, m.descriptor, m.pages, list(job.pages))
        job.control = compile_b2(send, templates.ir, first, m.meta, CONTROL_RETRIES)
        return job
    calls = _Calls(m, send, templates, emit)
    split = {"typed": decompose.typed, "fixed": decompose.fixed}.get(arm)
    for s in split(job.pages) if split else calls.plan(job):
        earlier = [v for v in (r.final for r in job.subtasks) if v is not None]
        job.subtasks.append(calls.subtask(s, earlier))
    return job
