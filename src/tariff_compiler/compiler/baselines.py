"""B1 and B2, the single-call baselines, on one instance and one model.

* **B1**: cheap single-shot structured output, no retry: attempt 0.
* **B2**: B1 + V0/V1 schema retry: attempt 0, then while the reply is not clean (a format failure, a V0 schema
  failure or any V1 finding) and retries remain, one more call with the previous reply and the failed checks
  (codes and locations only). B2's attempt 0 is B1's call itself, so the response cache serves it once.
  B2's output is its latest attempt that got a reply: the latest compile is the one scored.

Calls go through a ``send(messages, attempt_index) -> Attempt`` callable; ``ClientSender`` is the real one (the
budget guard, the response cache and the ledger, via ``OpenRouterClient.chat``), tests pass a fake transport.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, fields
from typing import Any

from tariff_compiler.compiler.parse import parse_ir
from tariff_compiler.compiler.prompt import retry_messages
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.llm.client import (
    CHAT_URL,
    CallFailed,
    KeyNotFound,
    OpenRouterClient,
    PaidCallsDisabled,
    estimate_prompt_tokens,
    reply_content,
    reply_finish_reason,
    request_material,
)
from tariff_compiler.llm.ledger import BudgetRefused
from tariff_compiler.llm.models import ListPrice, ModelNotAllowed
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

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Attempt:
        """An attempt as a call record saved it (``as_dict``); a field the record does not hold keeps its default."""
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})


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
    held before it is sent and released if the reply came from the cache ($0); a sender that settles to the charge
    (``ClientSender.settle_to_charged``) also releases a live reply's worst case less its charge. Thread-safe."""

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


class InstanceCapExceeded(SliceExhausted):
    """One job's own $ cap would be passed by this call's worst case; nothing was sent. Only that call is refused."""


class CappedGuard(SliceGuard):
    """One job's guard: each call's worst case is held against the job's own cap and against the run's guard, on both
    or on neither. Over the cap: ``InstanceCapExceeded``, nothing held; over the run's slice: the run's
    ``SliceExhausted``, the job's hold released."""

    def __init__(self, cap_usd: float, run: SliceGuard) -> None:
        super().__init__(cap_usd)
        self.run = run

    def hold(self, usd: float) -> None:
        with self._lock:
            if self.held_usd + usd > self.slice_usd + 1e-12:
                raise InstanceCapExceeded(f"worst case {usd:.6f} over the job's cap ({self.held_usd:.6f} of "
                                          f"{self.slice_usd:.4f} held)")
            self.held_usd += usd
        try:
            self.run.hold(usd)
        except SliceExhausted:
            super().release(usd)
            raise

    def release(self, usd: float) -> None:
        super().release(usd)
        self.run.release(usd)


@dataclass
class ClientSender:
    client: OpenRouterClient
    experiment: str
    model: str
    settings: dict[str, Any]  # {"reasoning": ..., "max_tokens": ...} from the plan
    temperature: float | None  # None: the request carries no temperature
    sample_index: int
    guard: SliceGuard
    stop: threading.Event = field(default_factory=threading.Event)
    settle_to_charged: bool = False  # a live reply keeps only its charge held on the guard, not its worst case

    def __call__(self, messages: list[dict[str, str]], k: int) -> Attempt:
        if self.stop.is_set():
            return Attempt(k, "not_sent", error="run_stopped")
        try:
            worst = self.client.price_for(self.model).worst_case_usd(estimate_prompt_tokens(messages),
                                                                     self.settings["max_tokens"])
        except ModelNotAllowed:  # the guard's allow-list of models: nothing reserved, nothing sent
            return Attempt(k, "refused", error="ModelNotAllowed")
        try:
            self.guard.hold(worst)
        except InstanceCapExceeded as e:  # this job's call alone: every other job is still sent
            return Attempt(k, "refused", error=f"InstanceCapExceeded: {e}")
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
        elif self.settle_to_charged:
            self.guard.release(worst - r.charged_usd)
        return _ok_attempt(k, r.raw, r.content, r.cache_key, r.cached, messages, charged_usd=r.charged_usd,
                           reserved_usd=r.reserved_usd)


def _ok_attempt(k: int, raw: dict[str, Any], content: str, cache_key: str, cached: bool, messages: list[dict[str, str]],
                *, charged_usd: float = 0.0, reserved_usd: float = 0.0) -> Attempt:
    usage = raw.get("usage") or {}
    return Attempt(k, "ok", content=content, finish_reason=reply_finish_reason(raw), cache_key=cache_key, cached=cached,
                   charged_usd=charged_usd, reserved_usd=reserved_usd, prompt_tokens=int(usage.get("prompt_tokens") or 0),
                   prompt_tokens_est=estimate_prompt_tokens(messages), completion_tokens=int(usage.get("completion_tokens") or 0),
                   reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                   served_by=raw.get("provider") if isinstance(raw.get("provider"), str) else None)


CACHE_MISS = "cache_miss"  # CacheSender's error code for a request the cache does not hold


@dataclass
class CacheSender:
    """Replays a request from the response cache only: never a transport, never the ledger, $0. A request that is not
    in the cache comes back ``not_sent`` with ``error="cache_miss"`` (used by the $0 scorers to re-run the
    orchestrator over a finished paid run; a miss means the replay needed a call the run never made)."""
    cache: ResponseCache
    model: str
    settings: dict[str, Any]
    temperature: float | None  # None: the request carries no temperature
    sample_index: int
    url: str = CHAT_URL
    misses: int = 0
    route: dict[str, object] | None = None  # None: the roster's pinned route

    def __call__(self, messages: list[dict[str, str]], k: int) -> Attempt:
        try:
            _, key = request_material(self.url, self.model, messages, max_tokens=self.settings["max_tokens"],
                                      temperature=self.temperature, sample_index=self.sample_index,
                                      reasoning=self.settings["reasoning"], route=self.route)
        except ModelNotAllowed:
            return Attempt(k, "refused", error="ModelNotAllowed")
        hit = self.cache.get(key)
        if hit is None:
            self.misses += 1
            return Attempt(k, "not_sent", cache_key=key, error=CACHE_MISS)
        return _ok_attempt(k, hit, reply_content(hit), key, True, messages)


def list_usd(price: ListPrice, attempt: Attempt) -> float:
    """What a call costs at list price from its reported usage, whether it was paid now or replayed from the cache
    (cached reference calls count when arms are compared at matched cost). Not the ledger's charge."""
    if attempt.status != "ok":
        return 0.0
    return price.usage_usd(attempt.prompt_tokens, attempt.completion_tokens)
