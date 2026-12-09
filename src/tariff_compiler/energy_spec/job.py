"""One energy-spec job: one instance's whole document, one call and, when its reply has a problem, one retry shown
the problem lines. Every call goes through a ``compiler.baselines.Send`` (a run's client sender, a replay's cache
sender, a fake in tests).

* Problems of an attempt are ``checks.problems``: a format or schema failure, unresolved references, base rates
  whose value or quote is not found, translator refusals. A call with no reply (refused, failed, not sent) is never
  retried here.
* The first spec is attempt 0's when it passed the schema; the final spec the latest attempt's that passed it.
* Pages are scanned for instruction-like passages, emitted as ``prompt_instruction_hits`` (logged, never obeyed).

A job's record holds ids, codes and numbers only: never a reply, a quote, page text or a value.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from tariff_compiler.compiler.baselines import Attempt, Send
from tariff_compiler.compiler.prompt import build_messages, retry_messages
from tariff_compiler.data.extract import instruction_hits
from tariff_compiler.energy_spec.checks import check, problems
from tariff_compiler.energy_spec.spec import EnergySpec, SpecReading, parse_spec
from tariff_compiler.energy_spec.translate import resolve
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.template import Descriptor

RETRIES = 1
CAP_REFUSAL = "InstanceCapExceeded"  # the error prefix of a call refused by its own job's cap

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


def problem_code(line: str) -> str:
    """The code of one retry line: a format reason, ``v0_invalid`` for a schema line, else the check's code."""
    head, rest = line.split(": ", 1)
    return "v0_invalid" if head == "schema (V0)" else rest.split(" ", 1)[0]


def _attempt_record(a: Attempt, lines: list[str]) -> dict[str, Any]:
    return {"index": a.index, "status": a.status, "cache_key": a.cache_key, "cached": a.cached,
            "prompt_tokens": a.prompt_tokens, "prompt_tokens_est": a.prompt_tokens_est,
            "completion_tokens": a.completion_tokens, "reasoning_tokens": a.reasoning_tokens,
            "finish_reason": a.finish_reason, "charged_usd": a.charged_usd, "reserved_usd": a.reserved_usd,
            "served_by": a.served_by, "error": a.error[:120], "parse_reason": a.parse_reason,
            "problems": dict(Counter(problem_code(x) for x in lines))}


@dataclass
class SpecJob:
    attempts: list[Attempt] = field(default_factory=list)
    readings: list[SpecReading | None] = field(default_factory=list)  # None: the call got no reply
    problems: list[list[str]] = field(default_factory=list)  # each attempt's retry lines

    @property
    def first(self) -> EnergySpec | None:
        r = self.readings[0] if self.readings else None
        return r.spec if r is not None else None

    @property
    def final(self) -> EnergySpec | None:
        return next((r.spec for r in reversed(self.readings) if r is not None and r.spec is not None), None)

    @property
    def flagged(self) -> bool:
        """Attempt 0 got no reply, or failed its format, schema, reference, evidence or translation checks."""
        return not self.attempts or self.attempts[0].status != "ok" or bool(self.problems[0])

    @property
    def cap_refused(self) -> int:
        return sum(a.status == "refused" and a.error.startswith(CAP_REFUSAL) for a in self.attempts)

    @property
    def complete(self) -> bool:
        """Every call answered or refused by this job's own cap; anything else (a failed call, the slice, the ledger,
        the run's stop) leaves it for a resume."""
        return all(a.status == "ok" or (a.status == "refused" and a.error.startswith(CAP_REFUSAL))
                   for a in self.attempts)

    def record(self) -> dict[str, Any]:
        """Codes and numbers only."""
        return {"attempts": [_attempt_record(a, p) for a, p in zip(self.attempts, self.problems, strict=True)],
                "calls": [{"status": a.status, "cache_key": a.cache_key, "error": a.error[:120]}
                          for a in self.attempts],
                "first_ok": self.first is not None, "final_ok": self.final is not None, "flagged": self.flagged,
                "cap_refused": self.cap_refused, "complete": self.complete}


def _read(content: str, finish_reason: str | None, pages: list[str]) -> tuple[SpecReading, list[str]]:
    reading = parse_spec(content, finish_reason)
    if reading.spec is None:
        return reading, problems(reading, None, None)
    res = resolve(reading.spec)
    return reading, problems(reading, check(reading.spec, pages, res), res)


def run_job(m: Material, send: Send, template: dict[str, str], emit: Emit = _noop) -> SpecJob:
    """One instance's spec on its whole document: attempt 0 and, when it has a problem, one retry."""
    emit("prompt_instruction_hits", label=m.label, pages_sent=list(range(1, len(m.pages) + 1)),
         hits=[[i + 1, name] for i, name in instruction_hits(m.pages)])
    first = build_messages(template, m.descriptor, m.pages)
    job = SpecJob()
    messages = first
    for k in range(RETRIES + 1):
        a = send(messages, k)
        job.attempts.append(a)
        if a.status != "ok":
            job.readings.append(None)
            job.problems.append([])
            break
        reading, lines = _read(a.content, a.finish_reason, m.pages)
        a.parse_reason = reading.reason
        job.readings.append(reading)
        job.problems.append(lines)
        if not lines:
            break
        messages = retry_messages(template, first, a.content, lines)
    return job
