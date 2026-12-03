"""One instance through the three workers, routed by the existing compile machine (``orchestrator.machine`` with
``workers``): Locate, Compile, the existing checks, the critic, then Repair with the critic's kept findings or the
existing guards. The same code runs a plan's job (every call through the client, its guard and the run's slice) and
replays a finished one from the response cache at $0 (``Transports``), so the replay takes the same path.

* **Locator** (``locator``): skipped for a document of at most ``skip_at_most_pages`` pages (all pages, reason
  ``locate_skipped:short_document``). Otherwise its pages; when it ends without a valid ``submit_pages`` the compile
  gets the page index's top ``fallback_k`` pages for the descriptor's query (``retrieval.query.select_pages``, the
  retrieval arm's pages; reason ``locate_failed:<end>``).
* **Compiler** (``B2Send``): the retry baseline B2 (attempt 0 and at most ``max_schema_retries`` V0/V1 retries,
  ``compiler.baselines.compile_b2``) on the pinned compile prompt with only the located pages, in page order behind
  their numbers in the whole document (as the retrieval arm sends them, so V2 still finds each quote's page). It is
  one compile of the machine: the machine sees B2's output and its summed usage; every call is kept for the record.
* **Critic** (``critic``): the located pages, the candidate as a rate sheet and ``bill``; kept findings repair.

Every page text a worker is sent is scanned for instruction-like passages and the hits are logged as spans (page
numbers and pattern names): ``prompt_instruction_hits`` (the compile), ``agent_instruction_hits`` (pages the locator
read), ``critic_instruction_hits`` (the critic's pages and rate sheet) and ``feedback_instruction_hits`` (kept findings
before a repair). Nothing a worker is given comes from the answer key: the descriptor, the IR meta and the panel
loads are the instance table's and the sector's.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from tariff_compiler.agent.loop import SUBMITTED, AgentOutcome, CacheChat, Chat, ClientChat, Limits, Task, run_agent
from tariff_compiler.agent.tools import Bills
from tariff_compiler.compiler import prompt as ir_prompt
from tariff_compiler.compiler.baselines import (
    Attempt,
    CacheSender,
    ClientSender,
    Send,
    SliceGuard,
    compile_b2,
    final_attempt,
)
from tariff_compiler.data.extract import instruction_hits
from tariff_compiler.engine.contract import Profile
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.llm.client import CHAT_URL, OpenRouterClient, estimate_prompt_tokens
from tariff_compiler.llm.models import ListPrice, price_for
from tariff_compiler.llm.template import Descriptor
from tariff_compiler.orchestrator.machine import Config, Critique, CritiqueRecord, Located, Orchestrator, Outcome, Tier
from tariff_compiler.orchestrator.machine import Limits as MachineLimits
from tariff_compiler.retrieval.query import select_pages
from tariff_compiler.verify.checks import InstanceVerifier, Verification
from tariff_compiler.workers import critic, locator, rate_sheet

Emit = Callable[..., None]


def _noop(kind: str, **fields: Any) -> None:
    return None


@dataclass(frozen=True)
class AgentSettings:
    """A tool-using worker's request settings and limits."""

    settings: dict[str, Any]  # {"reasoning": ..., "max_tokens": ...}
    max_steps: int
    max_usd: float
    wall_clock_s: float

    def limits(self, clock: Callable[[], float] | None = None) -> Limits:
        return Limits(self.max_steps, self.max_usd, self.wall_clock_s) if clock is None else \
            Limits(self.max_steps, self.max_usd, self.wall_clock_s, clock)


@dataclass(frozen=True)
class Settings:
    """Everything a plan fixes for its workers (``plans.settings_of`` reads it from the plan)."""

    model: str
    locator: AgentSettings
    critic: AgentSettings
    compile_settings: dict[str, Any]
    max_schema_retries: int
    retry_overhead: int  # estimator tokens of the compile prompt's retry section (the baselines plan's)
    max_pages: int  # pages the locator may return
    skip_at_most_pages: int  # a document this short is not located: all its pages
    fallback_k: int  # pages the compile gets when the locator gives none
    critic_repairs: int  # 0 once the shrink rule drops the repair with the critic's findings
    max_calls: int
    max_usd: float  # the instance's worst case (the machine's per-instance limit)
    wall_clock_s: float
    locator_prompt: dict[str, str]
    critic_prompt: dict[str, str]
    compile_prompt: dict[str, str]

    @property
    def price(self) -> ListPrice:
        return price_for(self.model)


class Transports(Protocol):
    """How the workers reach the model: a chat for a tool-using worker (its schemas and settings) and a sender for the
    compile (temperature 0, sample 0)."""

    def chat(self, schemas: list[dict[str, Any]], settings: dict[str, Any]) -> Chat: ...

    def sender(self, settings: dict[str, Any]) -> Send: ...


@dataclass
class ClientTransports:
    """A run's: every call through the client (allow-list, cache, ledger) and the run's slice; a refusal stops every
    later call of the run."""

    client: OpenRouterClient
    experiment: str
    model: str
    guard: SliceGuard
    stop: threading.Event = field(default_factory=threading.Event)

    def chat(self, schemas: list[dict[str, Any]], settings: dict[str, Any]) -> Chat:
        return ClientChat(self.client, self.experiment, self.model, settings, self.guard, self.stop, schemas)

    def sender(self, settings: dict[str, Any]) -> Send:
        return ClientSender(self.client, self.experiment, self.model, settings, 0.0, 0, self.guard, self.stop)


@dataclass
class CacheTransports:
    """A replay's: the response cache alone, $0, nothing sent; a request it does not hold is a counted miss."""

    cache: ResponseCache
    model: str
    url: str = CHAT_URL
    chats: list[CacheChat] = field(default_factory=list)
    senders: list[CacheSender] = field(default_factory=list)

    def chat(self, schemas: list[dict[str, Any]], settings: dict[str, Any]) -> Chat:
        self.chats.append(CacheChat(self.cache, self.model, settings, self.url, schemas=schemas))
        return self.chats[-1]

    def sender(self, settings: dict[str, Any]) -> Send:
        self.senders.append(CacheSender(self.cache, self.model, settings, 0.0, 0, url=self.url))
        return self.senders[-1]

    @property
    def misses(self) -> int:
        return sum(c.misses for c in self.chats) + sum(s.misses for s in self.senders)


@dataclass(frozen=True)
class Material:
    """One instance's own material: its label, document pages, descriptor, IR meta and sector loads."""

    label: str
    pages: list[str]
    descriptor: Descriptor
    meta: Meta | None
    loads: Sequence[Profile]


def _combined(k: int, atts: list[Attempt]) -> Attempt:
    """B2's attempts as one compile: its output (the latest attempt with a reply) with the summed usage; a refused or
    unsent call halts the instance as it would a single call."""
    usage: dict[str, Any] = {"prompt_tokens": sum(a.prompt_tokens for a in atts),
                             "completion_tokens": sum(a.completion_tokens for a in atts),
                             "charged_usd": sum(a.charged_usd for a in atts), "cached": all(a.cached for a in atts)}
    if halt := next((a for a in atts if a.status in ("refused", "not_sent")), None):
        return Attempt(k, halt.status, cache_key=halt.cache_key, error=halt.error, **usage)
    final = final_attempt(atts, "B2")
    if final is None:
        return Attempt(k, "failed", error=atts[-1].error if atts else "no_call", **usage)
    return Attempt(k, "ok", content=final.content, finish_reason=final.finish_reason, cache_key=final.cache_key,
                   parse_reason=final.parse_reason, v1=dict(final.v1), **usage)


@dataclass
class B2Send:
    """The compiler: B2 on whatever request the machine sends (the first compile, or a repair), one compile."""

    base: Send
    template: dict[str, str]
    meta: Meta | None
    max_retries: int
    calls: list[Attempt] = field(default_factory=list)  # every call made, in order
    compiles: list[Attempt] = field(default_factory=list)  # every compile as the machine got it, in order

    def __call__(self, messages: list[dict[str, str]], k: int) -> Attempt:
        atts = compile_b2(self.base, self.template, messages, self.meta, self.max_retries)
        self.calls += atts
        self.compiles.append(_combined(k, atts))
        return self.compiles[-1]


def run_attempt(o: AgentOutcome) -> Attempt:
    """A worker's agent run as one attempt for the machine's records: its summed usage; ``refused`` or ``not_sent``
    (halting the instance) when a call was, ``failed`` when one failed, else ``ok``."""
    status = next((s for s in ("refused", "not_sent", "failed") if o.end.startswith(f"call_{s}")), "ok")
    error = o.end.split(":", 1)[1] if status != "ok" and ":" in o.end else ("" if status == "ok" else o.end)
    return Attempt(0, status, cached=o.turns == o.cached_turns, charged_usd=o.charged_usd,
                   prompt_tokens=o.prompt_tokens, completion_tokens=o.completion_tokens, error=error)


def _end(o: AgentOutcome) -> str:
    return o.end.split(":")[0] if o.end.startswith("call_") else o.end


@dataclass
class InstanceWorkers:
    """The machine's ``Workers`` for one instance; keeps each worker's run (codes and numbers) for the record."""

    s: Settings
    m: Material
    transports: Transports
    bills: Bills
    emit: Emit = _noop
    model: str = field(init=False)
    price: ListPrice = field(init=False)
    critic_worst_usd: float = field(init=False)
    pages: list[int] = field(default_factory=list)
    located_run: dict[str, Any] | None = None
    critic_runs: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.model, self.price, self.critic_worst_usd = self.s.model, self.s.price, self.s.critic.max_usd

    def locate(self) -> Located:
        n = len(self.m.pages)
        spent = None
        if n <= self.s.skip_at_most_pages:
            pages, reason = list(range(1, n + 1)), "locate_skipped:short_document"
        else:
            first = locator.first_messages(self.s.locator_prompt, self.m.descriptor, n, self.s.locator.max_steps,
                                           self.s.max_pages)
            chat = self.transports.chat(locator.SCHEMAS, self.s.locator.settings)
            o = run_agent(chat, Task(locator.workspace(self.m.pages), first, self.m.label,
                                     locator.toolset(self.s.max_pages)), self.s.locator.limits(), self.emit)
            self.located_run, spent = o.as_dict(), run_attempt(o)
            if o.end == SUBMITTED and o.valid and o.program is not None:
                pages, reason = locator.Pages.read(o.program).pages, "located"
            else:
                why = _end(o) if o.end != SUBMITTED else "no_valid_page"
                pages, reason = select_pages(self.m.descriptor, self.m.pages, self.s.fallback_k), f"locate_failed:{why}"
        self.pages = pages
        hits = [[pages[i], name] for i, name in instruction_hits([self.m.pages[p - 1] for p in pages])]
        self.emit("prompt_instruction_hits", label=self.m.label, hits=hits, pages_sent=pages)
        first = ir_prompt.build_messages(self.s.compile_prompt, self.m.descriptor, self.m.pages, pages)
        return Located(reason, pages, first, spent)

    def compile_worst_usd(self, messages: list[dict[str, str]]) -> float:
        return self.price.compile_worst_usd(estimate_prompt_tokens(messages), self.s.compile_settings["max_tokens"],
                                            self.s.retry_overhead, self.s.max_schema_retries)

    def critique(self, attempt: Attempt, verification: Verification) -> Critique:
        assert verification.program is not None
        sheet = rate_sheet.render(verification.program)
        located = [(n, self.m.pages[n - 1]) for n in self.pages]
        first = critic.first_messages(self.s.critic_prompt, self.m.descriptor, located, sheet,
                                      {"loads": ", ".join(p.id for p in self.m.loads),
                                       "max_steps": self.s.critic.max_steps})
        if hits := critic.sent_hits(located, sheet):
            self.emit("critic_instruction_hits", label=self.m.label, hits=hits)
        ws = critic.CriticWorkspace(verification.canon, self.m.loads, self.bills)
        chat = self.transports.chat(critic.SCHEMAS, self.s.critic.settings)
        o = run_agent(chat, Task(ws, first, self.m.label, critic.TOOLS), self.s.critic.limits(), self.emit)
        self.critic_runs.append(o.as_dict())
        spent = run_attempt(o)
        if o.end != SUBMITTED or o.program is None:
            return Critique(f"critic_failed:{_end(o)}", [], 0, {}, None, spent)
        review = critic.Review.read(o.program)
        kept, dropped = critic.filter_findings(review.findings, self.m.pages, self.pages)
        feedback = [critic.feedback_line(f) for f in kept]
        if hits := [[i, name] for i, name in instruction_hits(feedback)]:
            self.emit("feedback_instruction_hits", label=self.m.label, hits=hits)
        reason = "critic_findings" if kept else "critic_findings_dropped" if dropped else "critic_no_findings"
        return Critique(reason, feedback, len(kept), dropped, review.score, spent)


def config(s: Settings) -> Config:
    """The machine's configuration for the workers: no repair from the checks alone (B2's own schema retry is the
    compile's), the critic's repairs, no fan-out (V4) and no V5 (its load is scaled from the answer key)."""
    return Config("workers", 0, v4=False, v5=False, tau_v4=None,
                  limits=MachineLimits(s.max_calls, s.max_usd, s.wall_clock_s), critic_repairs=s.critic_repairs)


@dataclass
class InstanceRun:
    """One instance's run: the machine's outcome and each worker's calls and runs (codes and numbers)."""

    outcome: Outcome
    workers: InstanceWorkers
    compiler: B2Send

    @property
    def compile_calls(self) -> list[Attempt]:
        return self.compiler.calls

    def critique_of(self, attempt: Attempt | None) -> CritiqueRecord | None:
        """The review of the compile that gave ``attempt`` (None: no such compile, or it was not reviewed)."""
        n = next((i + 1 for i, a in enumerate(self.compiler.compiles) if a is attempt), None)
        return next((c for c in reversed(self.outcome.critiques) if c["compile"] == n), None)

    def record(self) -> dict[str, Any]:
        """IDs, codes and numbers only: no page, reply, program or finding text."""
        calls = [{"index": a.index, "status": a.status, "cache_key": a.cache_key, "cached": a.cached,
                  "prompt_tokens": a.prompt_tokens, "completion_tokens": a.completion_tokens,
                  "charged_usd": a.charged_usd, "parse_reason": a.parse_reason, "error": a.error[:120]}
                 for a in self.compile_calls]
        return {"outcome": self.outcome.as_dict(), "locator": self.workers.located_run,
                "critic": self.workers.critic_runs, "compile_calls": calls, "complete": self.complete}

    @property
    def complete(self) -> bool:
        """Every call answered: no failed, refused or unsent call in any worker (a resume runs it again)."""
        runs = [r for r in (self.workers.located_run, *self.workers.critic_runs) if r is not None]
        return all(a.status == "ok" for a in self.compile_calls) and \
            not any(r["end"].startswith(("call_failed", "call_refused", "call_not_sent")) for r in runs)


def run_instance(s: Settings, m: Material, transports: Transports, bills: Bills, emit: Emit = _noop) -> InstanceRun:
    """One instance from Locate to Accept or Abstain."""
    w = InstanceWorkers(s, m, transports, bills, emit)
    send = B2Send(transports.sender(s.compile_settings), s.compile_prompt, m.meta, s.max_schema_retries)
    p = s.price
    tier = Tier("cheap", s.model, s.model.split("/")[0], send, p.usd_per_m_in, p.usd_per_m_out,
                s.compile_settings["max_tokens"])
    o = Orchestrator(config(s), [tier], s.compile_prompt, [], InstanceVerifier(m.pages, m.meta), emit=emit,
                     label=m.label, workers=w).run()
    return InstanceRun(o, w, send)


def load_prompts(root: Path, paths_: dict[str, str]) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """(locator, critic, compile) prompt templates from their plan paths."""
    return (locator.load(root / paths_["locator"]), critic.load(root / paths_["critic"]),
            ir_prompt.load_template(root / paths_["compile"]))
