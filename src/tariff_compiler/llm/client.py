"""OpenRouter chat client (OpenAI-compatible Chat Completions) behind the budget guard (ADR-009).

Order of operations for every call: allow-list -> cache lookup ($0) -> live transport (needs the paid
switch) -> reservation (may refuse) -> send -> commit from provider usage | mark errored (reservation
stays held). Every outcome is a span.

Routes are pinned: each request carries ``provider = {"order": [<endpoint>], "allow_fallbacks": false}``
from ``models.ROSTER``, or from a client's own ``prices`` for a model a plan prices and routes itself; the route
goes into the cache key, the ledger row and the span, together with the
provider OpenRouter reports as having served the call.

A failed call keeps the provider's error text (``error_detail``: code, message, upstream provider and raw text, or
the start of a non-JSON body), scrubbed and capped at ``ERROR_DETAIL_CHARS``, in the span, the ledger row and
``CallFailed``. A request that disables reasoning on a model whose listing marks it mandatory is refused at $0.

The API key (``OPENROUTER_API_KEY``) is read only by ``live_transport()``, and only when
``UTC_ALLOW_PAID=1``: first from the environment, else from ``.env`` with ``dotenv_values`` (which does
not modify ``os.environ``). Importing this module never reads ``.env``. The key only ever goes into the
Authorization header; it is on the redaction list for spans, cached responses and error messages.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, TypedDict

import httpx

from tariff_compiler import paths
from tariff_compiler.llm.cache import ResponseCache, request_key
from tariff_compiler.llm.ledger import BudgetRefused, Ledger
from tariff_compiler.llm.models import ModelPrice, price_for
from tariff_compiler.obs import SpanWriter, register_secret, scrub

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
KEY_VAR = "OPENROUTER_API_KEY"
PAID_SWITCH = "UTC_ALLOW_PAID"


class PaidCallsDisabled(RuntimeError):
    """Live calls need an explicit opt-in, so reviewers and cache replays can never spend money."""


class KeyNotFound(RuntimeError):
    """The switch is on but ``OPENROUTER_API_KEY`` is in neither the environment nor ``.env``: stop paid work."""


class Transport(Protocol):
    def post_json(self, url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]: ...


def load_key(env_file: Path) -> str:
    """The key from the environment, else from ``env_file`` (read without touching ``os.environ``)."""
    key = os.environ.get(KEY_VAR)
    if not key and env_file.exists():
        from dotenv import dotenv_values

        key = dotenv_values(env_file).get(KEY_VAR)
    if not key:
        raise KeyNotFound(f"{KEY_VAR} not found in the environment or {env_file.name}; paid work stops here")
    register_secret(key)
    return key


MAX_RESPONSE_BYTES = 4 * 1024 * 1024  # a chat completion with max_tokens <= 4096 is a few tens of KB
ERROR_DETAIL_CHARS = 300  # cap on the provider's error text kept in spans, ledger rows and CallFailed
RAW_BODY_FIELD = "_raw_body_head"  # set by HttpxTransport when the body is not a JSON object (scrubbed, capped)


def _capped(text: str, limit: int = ERROR_DETAIL_CHARS) -> str:
    """Scrub first, then cap: capping first could cut the key in two and leave a prefix that ``scrub`` misses."""
    return scrub(text)[:limit]
PER_READ_TIMEOUT_S = 30.0  # bound on each blocking connect/read/write; the deadline is checked between reads


class DeadlineExceeded(RuntimeError):
    """The response was still arriving at the call's wall-clock deadline (e.g. keep-alive whitespace)."""


class ResponseTooLarge(RuntimeError):
    """The response body (declared or read so far) is larger than ``MAX_RESPONSE_BYTES``."""


class HttpxTransport:
    """Sends one JSON POST with the bearer key. Built only by ``live_transport()`` (or by a test with a
    sentinel key and an ``httpx.MockTransport``).

    ``timeout`` is a total wall-clock deadline, not httpx's per-phase inactivity timeout: the body is streamed,
    and the call aborts with ``DeadlineExceeded`` once the clock passes the deadline, or with ``ResponseTooLarge``
    once the body passes ``max_bytes``. Each blocking phase waits at most ``min(timeout, PER_READ_TIMEOUT_S)``, so
    a call ends within the deadline plus one per-read wait. The chat client turns either abort into ``CallFailed``
    with the reservation held."""

    def __init__(self, api_key: str, client: httpx.Client | None = None, *, max_bytes: int = MAX_RESPONSE_BYTES,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._key = api_key
        register_secret(api_key)
        self._client = client or httpx.Client()
        self._max_bytes = max_bytes
        self._clock = clock

    def post_json(self, url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
        headers = {"Authorization": "Bearer " + self._key, "Content-Type": "application/json"}
        deadline = self._clock() + timeout
        per_phase = httpx.Timeout(min(timeout, PER_READ_TIMEOUT_S))
        with self._client.stream("POST", url, json=body, headers=headers, timeout=per_phase) as r:
            declared = r.headers.get("content-length", "")
            if declared.isdigit() and int(declared) > self._max_bytes:
                raise ResponseTooLarge(f"declared {declared} bytes > {self._max_bytes}")
            buf = bytearray()
            for chunk in r.iter_bytes():
                buf += chunk
                if len(buf) > self._max_bytes:
                    raise ResponseTooLarge(f"> {self._max_bytes} bytes")
                if self._clock() > deadline:
                    raise DeadlineExceeded(f"> {timeout} s")
            status = r.status_code
        try:
            payload = json.loads(bytes(buf))
        except ValueError:
            payload = None
        if not isinstance(payload, dict):  # keep the start of a non-JSON body (e.g. a proxy's error page) for diagnosis
            return status, {RAW_BODY_FIELD: _capped(bytes(buf).decode("utf-8", "replace"))} if buf else {}
        return status, payload


def live_transport(env_file: Path | None = None) -> HttpxTransport:
    """The only way to a real network transport: refuses unless ``UTC_ALLOW_PAID=1``, before any key lookup."""
    if os.environ.get(PAID_SWITCH) != "1":
        raise PaidCallsDisabled(f"live inference is off; set {PAID_SWITCH}=1 in the shell that may spend money")
    return HttpxTransport(load_key(env_file or paths.ROOT / ".env"))


class CallFailed(RuntimeError):
    """A paid call failed after its reservation; the reservation is held until reconciled."""


class ReasoningRequired(ValueError):
    """The request disables reasoning on a model whose listing marks reasoning mandatory; refused before reserving."""


class Reasoning(TypedDict, total=False):
    """OpenRouter's ``reasoning`` request object, as a plan pins it per model. It is sent exactly as given, so the
    request body and its cache key do not depend on this type."""

    enabled: bool
    effort: str


def disables_reasoning(reasoning: Reasoning | None) -> bool:
    return reasoning is not None and (reasoning.get("enabled") is False or reasoning.get("effort") == "none")


def error_detail(payload: dict[str, Any]) -> str:
    """The provider's own explanation of a failed call, scrubbed and capped at ``ERROR_DETAIL_CHARS``.

    OpenRouter errors are ``{"error": {"code", "message", "metadata"?}}``; for upstream failures the metadata
    carries ``provider_name`` and the upstream ``raw`` text. A non-JSON body arrives as ``RAW_BODY_FIELD``."""
    err = payload.get("error")
    if isinstance(err, dict):
        parts = [f"{k}={err[k]}" for k in ("code", "message") if err.get(k) not in (None, "")]
        meta = err.get("metadata")
        if isinstance(meta, dict):
            parts += [f"{k}={meta[k]}" for k in ("provider_name", "raw") if meta.get(k) not in (None, "")]
        text = " ".join(str(p) for p in parts)
    elif err not in (None, ""):
        text = str(err)
    else:
        text = str(payload.get(RAW_BODY_FIELD) or "")
    return _capped(" ".join(text.split()))


@dataclass(frozen=True)
class ChatResult:
    content: str
    prompt_tokens: int
    completion_tokens: int
    charged_usd: float
    cached: bool
    cache_key: str
    raw: dict[str, Any]
    reserved_usd: float = 0.0
    prompt_tokens_est: int = 0
    route: dict[str, Any] = field(kw_only=True)  # the pinned ``provider`` object the request carried


def _est(text: str) -> int:
    return math.ceil(len(text.encode()) / 2)


def estimate_prompt_tokens(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> int:
    """Conservative upper estimate without a tokenizer: 1 token per 2 UTF-8 bytes, +16 per message.

    Typical English/tariff text runs ~3-4 bytes per token, so this over-reserves; the ledger
    reconciles to provider-reported usage afterwards, and the probe checks the estimate holds.

    A tool-calling conversation is counted whole: a message's fields besides ``role`` and ``content`` (an assistant's
    ``tool_calls``, a tool result's ``tool_call_id``) as their JSON, an absent or null content as empty, and the
    ``tools`` schemas as their JSON plus 16. A plain ``{role, content}`` message counts exactly as it always has.
    """
    total = 0
    for m in messages:
        content = m.get("content", "")
        text = "" if content is None else content if isinstance(content, str) else str(content)
        extra = {k: v for k, v in m.items() if k not in ("role", "content")}
        total += _est(text) + 16 + (_est(json.dumps(extra, sort_keys=True, ensure_ascii=False)) if extra else 0)
    if tools is not None:
        total += _est(json.dumps(tools, sort_keys=True, ensure_ascii=False)) + 16
    return total


def request_material(url: str, model: str, messages: list[dict[str, Any]], *, max_tokens: int,
                     temperature: float | None, sample_index: int, reasoning: Reasoning | None = None,
                     response_format: dict[str, Any] | None = None,
                     tools: list[dict[str, Any]] | None = None,
                     route: dict[str, object] | None = None) -> tuple[dict[str, Any], str]:
    """(cache key material, cache key) of one request: the body as sent (pinned route included) and the sample index.
    ``chat`` and the cache-only replay senders (``compiler.baselines.CacheSender``, the agent's cache chat) share it,
    so a replay finds exactly the calls a run made. ``tools`` (function schemas) goes into the body only when given,
    so a request without tools has the body, and the key, it always had. A ``temperature`` of None leaves the field
    out (the provider's default), for a model whose listing names no temperature parameter. ``route`` None is the
    roster's pinned route."""
    body: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if temperature is not None:
        body["temperature"] = temperature
    body |= {"provider": price_for(model).route() if route is None else route, "usage": {"include": True}}
    if reasoning is not None:
        body["reasoning"] = reasoning
    if response_format is not None:
        body["response_format"] = response_format
    if tools is not None:
        body["tools"] = tools
    material = {"endpoint": url, "body": body, "sample_index": sample_index}
    return material, request_key(material)


class OpenRouterClient:
    def __init__(
        self,
        *,
        ledger: Ledger,
        cache: ResponseCache,
        spans: SpanWriter,
        transport: Transport | None = None,
        url: str = CHAT_URL,
        timeout: float = 300.0,  # total wall-clock deadline per call (HttpxTransport)
        clock: Callable[[], float] | None = None,  # measures latency; None: ``time.monotonic``, read at call time
        prices: Mapping[str, ModelPrice] | None = None,  # a plan's own route and prices for some roster models
    ):
        self.ledger = ledger
        self.cache = cache
        self.spans = spans
        self._transport = transport
        self.url = url
        self.timeout = timeout
        self.clock = clock
        self.prices = dict(prices or {})
        for m, p in self.prices.items():
            if p.model != m:
                raise ValueError(f"price for {p.model!r} given under {m!r}")
            price_for(m)  # ModelNotAllowed: only a roster model may be re-priced

    def price_for(self, model: str) -> ModelPrice:
        """The route and prices this client reserves, sends and charges at: the roster's pin unless ``prices`` names
        the model."""
        pinned = price_for(model)  # ModelNotAllowed before anything else happens
        return self.prices.get(model, pinned)

    @property
    def transport(self) -> Transport:
        if self._transport is None:
            self._transport = live_transport()
        return self._transport

    def chat(
        self,
        *,
        experiment: str,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float | None = 0.0,
        sample_index: int = 0,
        reasoning: Reasoning | None = None,
        response_format: dict[str, Any] | None = None,
        read_cache: bool = True,
        tools: list[dict[str, Any]] | None = None,
    ) -> ChatResult:
        """One call (or its cached reply). ``tools``: function schemas the model may call; the reply's tool calls are
        in ``raw`` (``reply_message``), cached with the rest of the reply. The worst case reserved counts the whole
        message history and the schemas (``estimate_prompt_tokens``)."""
        price = self.price_for(model)  # ModelNotAllowed before anything else happens
        if price.reasoning_mandatory and disables_reasoning(reasoning):
            raise ReasoningRequired(f"{model}: reasoning is mandatory (OpenRouter listing); refusing reasoning={reasoning}")
        route = price.route()
        key_material, key = request_material(self.url, model, messages, max_tokens=max_tokens, temperature=temperature,
                                             sample_index=sample_index, reasoning=reasoning, response_format=response_format,
                                             tools=tools, route=route)
        body = key_material["body"]
        span = {"experiment": experiment, "model": model, "cache_key": key, "sample_index": sample_index, "route": route}

        hit = self.cache.get(key) if read_cache else None
        if hit is not None:
            usage = hit.get("usage", {})
            self.spans.write("llm_call", **span, cache_hit=True, charged_usd=0.0, served_by=hit.get("provider"),
                             prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"))
            return ChatResult(reply_content(hit), usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), 0.0, True,
                              key, hit, route=route)

        transport = self.transport  # raises PaidCallsDisabled before anything is reserved
        prompt_est = estimate_prompt_tokens(messages, tools)
        worst = price.worst_case_usd(prompt_est, max_tokens)
        try:
            rid = self.ledger.reserve(experiment, model, prompt_est, max_tokens, worst, route=json.dumps(route, sort_keys=True))
        except BudgetRefused as e:
            self.spans.write("llm_refused", **span, worst_case_usd=worst, reason=str(e))
            raise

        clock = time.monotonic if self.clock is None else self.clock
        t0 = clock()
        try:
            status, payload = transport.post_json(self.url, body, self.timeout)
        except Exception as e:  # network errors: the request may have reached the provider
            err = f"transport:{type(e).__name__}"
            self.ledger.mark_errored(rid, err)
            self.spans.write("llm_error", **span, reservation_id=rid, error=err, held_usd=worst)
            raise CallFailed(err) from None
        latency = clock() - t0

        payload = payload if isinstance(payload, dict) else {}
        usage = payload.get("usage")
        served_by = payload.get("provider")
        served = served_by if isinstance(served_by, str) else None  # what the ledger row records
        if status != 200 or not usage or "choices" not in payload:
            detail = error_detail(payload)
            err = scrub(f"http_{status}" + ("" if usage else ":no_usage") + (f": {detail}" if detail else ""))
            if usage:  # provider billed it: settle from usage even though the call failed
                self._settle(rid, usage, price, served)
            else:
                self.ledger.mark_errored(rid, err)
            self.spans.write("llm_error", **span, reservation_id=rid, error=err, latency_s=round(latency, 3), served_by=served_by)
            raise CallFailed(err)

        charged = self._settle(rid, usage, price, served)
        self.cache.put(key, key_material, payload)
        self.spans.write(
            "llm_call", **span, cache_hit=False, reservation_id=rid, reserved_usd=worst, charged_usd=charged,
            prompt_tokens_est=prompt_est, prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"), provider_cost=usage.get("cost"), served_by=served_by,
            latency_s=round(latency, 3),
        )
        return ChatResult(reply_content(payload), int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0),
                          charged, False, key, payload, reserved_usd=worst, prompt_tokens_est=prompt_est, route=route)

    def _settle(self, rid: str, usage: dict[str, Any], price: ModelPrice, served_by: str | None) -> float:
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        computed = price.usage_usd(pt, ct)
        provider = usage.get("cost")
        provider_cost = float(provider) if isinstance(provider, (int, float)) else None
        return self.ledger.commit(rid, prompt_tokens=pt, completion_tokens=ct, computed_cost_usd=computed,
                                  provider_cost_usd=provider_cost, served_provider=served_by)


def reply_message(payload: dict[str, Any]) -> dict[str, Any]:
    """The message of a reply's first choice (its ``content`` and any ``tool_calls``); empty when it has none."""
    try:
        msg = payload["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return {}
    return msg if isinstance(msg, dict) else {}


def reply_content(payload: dict[str, Any]) -> str:
    """The text of a reply's first choice (a cached reply is read the same way); empty when it has none."""
    try:
        return payload["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError, AttributeError):
        return ""


def reply_finish_reason(payload: dict[str, Any]) -> str | None:
    """Why a reply's first choice stopped (``"length"`` when it hit ``max_tokens``); None when it has no choice."""
    try:
        reason: str | None = payload["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        return None
    return reason


def default_client(spans_path: Path | None = None, prices: Mapping[str, ModelPrice] | None = None) -> OpenRouterClient:
    return OpenRouterClient(
        ledger=Ledger(paths.LEDGER_DB),
        cache=ResponseCache(paths.RESPONSE_CACHE_DB),
        spans=SpanWriter(spans_path or paths.SPANS_DIR / "llm.jsonl"),
        prices=prices,
    )
