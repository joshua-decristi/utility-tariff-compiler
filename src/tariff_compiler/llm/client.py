"""OpenCode Zen chat client (OpenAI-compatible Chat Completions) behind the budget guard.

Order of operations for every call: cache lookup ($0) -> reservation (may refuse) -> send ->
commit from provider usage | mark errored (reservation stays held). Every outcome is a span.

The API key is read from the environment (``OPENCODE_API_KEY``, loaded from ``.env`` by
python-dotenv). It only ever goes into the Authorization header; it is never part of the
cache key, the ledger, a span, or an error message.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

from tariff_compiler import paths
from tariff_compiler.llm.cache import ResponseCache, request_key
from tariff_compiler.llm.ledger import BudgetRefused, Ledger
from tariff_compiler.llm.models import price_for
from tariff_compiler.obs import SpanWriter

BASE_URL = "https://opencode.ai/inference"
CHAT_PATH = "/openai/v1/chat/completions"


PAID_SWITCH = "UTC_ALLOW_PAID"


class PaidCallsDisabled(RuntimeError):
    """Live calls need an explicit opt-in, so reviewers and cache replays can never spend money."""


class Transport(Protocol):
    def post_json(self, url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]: ...


class HttpxTransport:
    """The only code that touches the key. Built lazily, on the first cache miss, and only when
    ``UTC_ALLOW_PAID=1`` is set; otherwise it raises before reading ``.env``."""

    def __init__(self, client: httpx.Client | None = None) -> None:
        if os.environ.get(PAID_SWITCH) != "1":
            raise PaidCallsDisabled(f"live inference is off; set {PAID_SWITCH}=1 in the shell that may spend money")
        if not os.environ.get("OPENCODE_API_KEY"):
            from dotenv import load_dotenv

            load_dotenv(paths.ROOT / ".env", override=False)
        if not os.environ.get("OPENCODE_API_KEY"):
            raise RuntimeError("OPENCODE_API_KEY is not set (expected in .env)")
        self._client = client or httpx.Client()

    def post_json(self, url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
        headers = {"Authorization": "Bearer " + os.environ["OPENCODE_API_KEY"], "Content-Type": "application/json"}
        r = self._client.post(url, json=body, headers=headers, timeout=timeout)
        try:
            payload = r.json()
        except ValueError:
            payload = {}
        return r.status_code, payload


class CallFailed(RuntimeError):
    """A paid call failed after its reservation; the reservation is held until reconciled."""


@dataclass(frozen=True)
class ChatResult:
    content: str
    prompt_tokens: int
    completion_tokens: int
    charged_usd: float
    cached: bool
    cache_key: str
    raw: dict[str, Any]


def estimate_prompt_tokens(messages: list[dict[str, Any]]) -> int:
    """Conservative upper estimate without a tokenizer: 1 token per 2 UTF-8 bytes, +16 per message.

    Typical English/tariff text runs ~3-4 bytes per token, so this over-reserves; the ledger
    reconciles to provider-reported usage afterwards.
    """
    total = 0
    for m in messages:
        content = m.get("content", "")
        text = content if isinstance(content, str) else str(content)
        total += math.ceil(len(text.encode()) / 2) + 16
    return total


class OpenCodeClient:
    def __init__(
        self,
        *,
        ledger: Ledger,
        cache: ResponseCache,
        spans: SpanWriter,
        transport: Transport | None = None,
        base_url: str = BASE_URL,
        timeout: float = 300.0,
    ):
        self.ledger = ledger
        self.cache = cache
        self.spans = spans
        self._transport = transport
        self.url = base_url + CHAT_PATH
        self.timeout = timeout

    @property
    def transport(self) -> Transport:
        if self._transport is None:
            self._transport = HttpxTransport()
        return self._transport

    def chat(
        self,
        *,
        experiment: str,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float = 0.0,
        sample_index: int = 0,
        reasoning_effort: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResult:
        price = price_for(model)
        body: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if reasoning_effort is not None:
            body["reasoning_effort"] = reasoning_effort
        if response_format is not None:
            body["response_format"] = response_format
        key_material = {"endpoint": self.url, "body": body, "sample_index": sample_index}
        key = request_key(key_material)
        span = {"experiment": experiment, "model": model, "cache_key": key, "sample_index": sample_index}

        hit = self.cache.get(key)
        if hit is not None:
            usage = hit.get("usage", {})
            self.spans.write("llm_call", **span, cache_hit=True, charged_usd=0.0,
                             prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"))
            return ChatResult(_content(hit), usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), 0.0, True, key, hit)

        transport = self.transport  # raises PaidCallsDisabled before anything is reserved
        prompt_est = estimate_prompt_tokens(messages)
        if price.max_context_tokens_at_price and prompt_est > price.max_context_tokens_at_price:
            raise BudgetRefused(f"prompt estimate {prompt_est} exceeds the pinned price tier for {model}")
        worst = price.worst_case_usd(prompt_est, max_tokens)
        try:
            rid = self.ledger.reserve(experiment, model, prompt_est, max_tokens, worst)
        except BudgetRefused as e:
            self.spans.write("llm_refused", **span, worst_case_usd=worst, reason=str(e))
            raise

        t0 = time.monotonic()
        try:
            status, payload = transport.post_json(self.url, body, self.timeout)
        except Exception as e:  # network errors: the request may have reached the provider
            err = f"transport:{type(e).__name__}"
            self.ledger.mark_errored(rid, err)
            self.spans.write("llm_error", **span, reservation_id=rid, error=err, held_usd=worst)
            raise CallFailed(err) from None
        latency = time.monotonic() - t0

        usage = payload.get("usage") if isinstance(payload, dict) else None
        if status != 200 or not usage or "choices" not in payload:
            err = f"http_{status}" + ("" if usage else ":no_usage")
            if usage:  # provider billed it: settle from usage even though the call failed
                self._settle(rid, usage, price)
            else:
                self.ledger.mark_errored(rid, err)
            self.spans.write("llm_error", **span, reservation_id=rid, error=err, latency_s=round(latency, 3))
            raise CallFailed(err)

        charged = self._settle(rid, usage, price)
        self.cache.put(key, key_material, payload)
        self.spans.write(
            "llm_call", **span, cache_hit=False, reservation_id=rid, reserved_usd=worst, charged_usd=charged,
            prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
            provider_cost=usage.get("cost"), latency_s=round(latency, 3),
        )
        return ChatResult(_content(payload), int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)),
                          charged, False, key, payload)

    def _settle(self, rid: str, usage: dict[str, Any], price: Any) -> float:
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        computed = (pt * price.usd_per_m_in + ct * price.usd_per_m_out) / 1e6
        provider = usage.get("cost")
        provider_cost = float(provider) if isinstance(provider, (int, float)) else None
        return self.ledger.commit(rid, prompt_tokens=pt, completion_tokens=ct, computed_cost_usd=computed,
                                  provider_cost_usd=provider_cost)


def _content(payload: dict[str, Any]) -> str:
    try:
        return payload["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError):
        return ""


def default_client(spans_path: Path | None = None) -> OpenCodeClient:
    return OpenCodeClient(
        ledger=Ledger(paths.LEDGER_DB),
        cache=ResponseCache(paths.RESPONSE_CACHE_DB),
        spans=SpanWriter(spans_path or paths.SPANS_DIR / "llm.jsonl"),
    )
