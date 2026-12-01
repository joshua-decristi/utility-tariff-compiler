"""B1 and B2 (spec §13.2) on one instance and one model.

* **B1**: cheap single-shot structured output, no retry: attempt 0.
* **B2**: B1 + V0/V1 schema retry: attempt 0, then while the reply is not clean (a format failure, a V0 schema
  failure or any V1 finding) and retries remain, one more call with the previous reply and the failed checks
  (codes and locations only). B2's attempt 0 is B1's call itself, so the response cache serves it once.
  B2's output is its latest attempt that got a reply (spec §8.1 "the latest compile").

Calls go through a ``send(messages, attempt_index) -> Attempt`` callable; ``ClientSender`` is the real one (the
budget guard, the response cache and the ledger, via ``OpenRouterClient.chat``), tests pass a fake transport.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from tariff_compiler.compiler.parse import parse_ir
from tariff_compiler.compiler.prompt import retry_messages
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.client import CallFailed, KeyNotFound, OpenRouterClient, PaidCallsDisabled, estimate_prompt_tokens
from tariff_compiler.llm.ledger import BudgetRefused
from tariff_compiler.llm.models import price_for
from tariff_compiler.verify.v1 import codes

BASELINES = ("B1", "B2")


@dataclass
class Attempt:
    index: int
    status: str  # ok | failed | refused | not_sent
    content: str = ""
    finish_reason: str | None = None
    cache_key: str | None = None
    cached: bool = False
    charged_usd: float = 0.0
    reserved_usd: float = 0.0
    prompt_tokens: int = 0
    prompt_tokens_est: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int | None = None
    served_by: str | None = None
    error: str = ""
    parse_reason: str = ""
    v1: dict[str, int] = field(default_factory=dict)

    @property
    def clean(self) -> bool:
        return self.status == "ok" and self.parse_reason == "ok" and not self.v1

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


Send = Callable[[list[dict[str, str]], int], Attempt]


def compile_b2(send: Send, template: dict[str, str], first: list[dict[str, str]], meta: Meta | None,
               max_retries: int) -> list[Attempt]:
    """Every attempt B2 makes; B1 is ``attempts[0]``."""
    attempts: list[Attempt] = []
    messages = first
    for k in range(max_retries + 1):
        a = send(messages, k)
        attempts.append(a)
        if a.status != "ok":
            break
        parsed = parse_ir(a.content, a.finish_reason, meta)
        a.parse_reason, a.v1 = parsed.reason, codes(parsed.v1)
        if parsed.clean or k == max_retries:
            break
        messages = retry_messages(template, first, a.content, parsed.problems())
    return attempts


def final_attempt(attempts: list[Attempt], baseline: str) -> Attempt | None:
    """The attempt whose reply a baseline outputs: B1 attempt 0; B2 its latest attempt with a reply."""
    if baseline == "B1":
        return attempts[0] if attempts and attempts[0].status == "ok" else None
    ok = [a for a in attempts if a.status == "ok"]
    return ok[-1] if ok else None


class SliceExhausted(BudgetRefused):
    """The run's own sub-budget slice would be exceeded by this call's worst case; nothing was sent."""


class SliceGuard:
    """The dev run's slice of the ``dev_runs`` sub-budget, enforced on top of the ledger: each call's worst case is
    held before it is sent and released only if the reply came from the cache ($0). Thread-safe."""

    def __init__(self, slice_usd: float) -> None:
        self.slice_usd = slice_usd
        self.held_usd = 0.0
        self._lock = threading.Lock()

    def hold(self, usd: float) -> None:
        with self._lock:
            if self.held_usd + usd > self.slice_usd + 1e-12:
                raise SliceExhausted(f"worst case {usd:.6f} over the run slice ({self.held_usd:.6f} of {self.slice_usd:.2f} held)")
            self.held_usd += usd

    def release(self, usd: float) -> None:
        with self._lock:
            self.held_usd -= usd


@dataclass
class ClientSender:
    client: OpenRouterClient
    experiment: str
    model: str
    settings: dict[str, Any]  # {"reasoning": ..., "max_tokens": ...} from the plan
    temperature: float
    sample_index: int
    guard: SliceGuard
    stop: threading.Event = field(default_factory=threading.Event)

    def __call__(self, messages: list[dict[str, str]], k: int) -> Attempt:
        if self.stop.is_set():
            return Attempt(k, "not_sent", error="run_stopped")
        worst = price_for(self.model).worst_case_usd(estimate_prompt_tokens(messages), self.settings["max_tokens"])
        try:
            self.guard.hold(worst)
        except SliceExhausted as e:
            self.stop.set()
            return Attempt(k, "refused", error=f"SliceExhausted: {e}")
        try:
            r = self.client.chat(experiment=self.experiment, model=self.model, messages=messages,
                                 max_tokens=self.settings["max_tokens"], temperature=self.temperature,
                                 sample_index=self.sample_index, reasoning=self.settings["reasoning"])
        except BudgetRefused as e:  # includes PaidWorkStopped: nothing more is sent
            self.guard.release(worst)
            self.stop.set()
            return Attempt(k, "refused", error=type(e).__name__)
        except (CallFailed, PaidCallsDisabled, KeyNotFound) as e:
            return Attempt(k, "failed", error=str(e)[:300])
        if r.cached:
            self.guard.release(worst)
        raw = r.raw
        try:
            finish = raw["choices"][0].get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError):
            finish = None
        usage = raw.get("usage") or {}
        return Attempt(k, "ok", content=r.content, finish_reason=finish, cache_key=r.cache_key, cached=r.cached,
                       charged_usd=r.charged_usd, reserved_usd=r.reserved_usd, prompt_tokens=r.prompt_tokens,
                       prompt_tokens_est=estimate_prompt_tokens(messages), completion_tokens=r.completion_tokens,
                       reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                       served_by=raw.get("provider") if isinstance(raw.get("provider"), str) else None)
