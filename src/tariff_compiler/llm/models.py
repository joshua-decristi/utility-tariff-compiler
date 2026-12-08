"""Model roster, pinned OpenRouter routes and prices (ADR-007, ADR-009, ADR-010, ADR-011). Prices are USD per 1M tokens.

Only the models the owner allows are in the roster; the guard refuses
every other id (``ALLOWED_MODELS``). Each model has one pinned endpoint: the request sends
``provider.order = [endpoint]`` with ``allow_fallbacks = false``, and the reservation uses that endpoint's
price. Prices were re-read from the public listings on ``PRICES_READ_AT``:
``https://openrouter.ai/api/v1/models`` (model level) and ``/api/v1/models/<id>/endpoints`` (per endpoint).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

# GPT 6.2 Sol and Gemini 4 Neon; Qwen was read 2026-12-02T23:09Z, GLM and DeepSeek 2026-12-01T19:35Z.
PRICES_READ_AT = "2026-12-08T10:13Z"
PRICE_SOURCE = "https://openrouter.ai/api/v1/models (+ /api/v1/models/<id>/endpoints)"
# A retry prompt repeats the previous reply: at most ``max_tokens`` tokens at 4 bytes each, which the client's estimator
# (UTF-8 bytes / 2) counts as 2 estimator tokens per reply token.
REPLY_EST_PER_TOKEN = 2


class ListPrice(Protocol):
    """The $ rules on a list price in USD per 1M tokens, defined once: what reported usage costs, what one call can cost
    at most (``max_tokens`` at the output price), and what a compile with schema retries can cost at most. The pinned
    roster (``ModelPrice``) and the orchestrator's tiers and reference members all carry one.

    A protocol, so it cannot be instantiated without its two prices: each class that carries the rules declares
    ``usd_per_m_in`` and ``usd_per_m_out`` as its own fields, at the place its positional constructor puts them."""

    usd_per_m_in: float
    usd_per_m_out: float

    def usage_usd(self, prompt_tokens: float, completion_tokens: float) -> float:
        """List-price cost of reported usage (not the ledger's charge, which may be the provider's cost)."""
        return (prompt_tokens * self.usd_per_m_in + completion_tokens * self.usd_per_m_out) / 1e6

    def worst_case_usd(self, prompt_tokens: int, max_tokens: int) -> float:
        return self.usage_usd(prompt_tokens, max_tokens)

    def compile_worst_usd(self, first_est: int, max_tokens: int, retry_overhead: int, retries: int) -> float:
        """A first call plus ``retries`` retries, each retry prompt being the first prompt, the previous reply at
        ``REPLY_EST_PER_TOKEN`` estimator tokens per ``max_tokens`` and the retry template (``retry_overhead``)."""
        retry_est = first_est + REPLY_EST_PER_TOKEN * max_tokens + retry_overhead
        return self.worst_case_usd(first_est, max_tokens) + retries * self.worst_case_usd(retry_est, max_tokens)


@dataclass(frozen=True)
class ModelPrice(ListPrice):
    model: str
    vendor: str
    role: str
    endpoint: str  # OpenRouter endpoint tag pinned in provider.order
    provider_name: str  # the name OpenRouter reports in a response's ``provider`` field for that endpoint
    usd_per_m_in: float
    usd_per_m_out: float
    # ``reasoning.mandatory`` in the public /api/v1/models listing (read 2026-12-01). OpenRouter's reasoning docs: when
    # true, "do not send `effort: "none"` -- the model rejects it"; the client refuses any disable request at $0.
    reasoning_mandatory: bool = False
    # Set on the frontier entries only: the endpoint's listed prompt price, where ``usd_per_m_in`` is the higher of it
    # and the listed cache-write price (a provider may bill prompt tokens at the cache-write price; ADR-011).
    usd_per_m_prompt: float | None = None

    @property
    def listed_prompt_per_m(self) -> float:
        """The endpoint's listed prompt price: what a probe record states and is compared with."""
        return self.usd_per_m_in if self.usd_per_m_prompt is None else self.usd_per_m_prompt

    def worst_case_usd(self, prompt_tokens: int, max_tokens: int) -> float:
        """What the ledger reserves for one call on this model's pinned endpoint."""
        return super().worst_case_usd(prompt_tokens, max_tokens)

    def route(self) -> dict[str, object]:
        """The ``provider`` object sent with every request: one endpoint, no fallback."""
        return {"order": [self.endpoint], "allow_fallbacks": False}


ROSTER: dict[str, ModelPrice] = {
    m.model: m
    for m in [
        # Listing: model level 0.0356 / 0.0815 (planned as 0.036 / 0.081, rounded) = endpoint relace/fp4.
        # /api/v1/models: reasoning {"mandatory": true, "supported_efforts": ["max", "high", "low"], "default_effort": "max"}.
        ModelPrice("z-ai/glm-5.3-flash", "Zhipu", "reference-1 / default compiler", "relace/fp4", "Relace", 0.0356, 0.0815,
                   reasoning_mandatory=True),
        # Listing: model level 0.051 / 0.567 (as planned) = endpoint wafer/us. Reasoning: mandatory false, "none"
        # listed.
        ModelPrice("deepseek/deepseek-v4.1-flash", "DeepSeek", "reference-2", "wafer/us", "Wafer", 0.051, 0.567),
        # Added 2026-12-02 (listing read 2026-12-02T23:09Z). Model level 0.15 / 0.47. Three endpoints: alibaba/us-east-1
        # and alibaba at 0.15 / 0.47, both with tools and structured outputs; featherless/fp8 at 0.15 / 0.50 without
        # response_format. Of the two cheapest, alibaba/us-east-1 is pinned because it lists no separate cache-write
        # price (alibaba lists 0.20 per 1M for cache writes, which could charge more than the reserved worst case).
        # Reasoning: mandatory false, default_enabled true.
        ModelPrice("qwen/qwen3.8-flash", "Alibaba", "reference-3", "alibaba/us-east-1", "Alibaba", 0.15, 0.47),
        # Frontier models, added 2026-12-08 (listing read 2026-12-08T10:13Z). Each pin is the endpoint rule's choice
        # (ADR-011): among endpoints listing tools, structured_outputs and response_format, with a maximum completion of
        # at least 8192 and a context of at least 65,536 tokens, and no per-request price or internal-reasoning price
        # above the completion price, the lowest list $ for 12,000 prompt and 3,000 completion tokens; ties go to an
        # endpoint without a cache-write price, then to the first tag alphabetically. A service-tier variant of a
        # provider's endpoint (a tag ending "/flex" or "/priority") is left out (owner, 2026-12-08). Every id below
        # lists reasoning {"mandatory": true} with supported_efforts down to "low". Their :batch ids are not used
        # (owner, 2026-12-08: both answered HTTP 404 on chat completions).
        # GPT 6.2 Sol: model level 2 / 10. azure, google-vertex/global and openai tie at 2 / 10, all three with a
        # cache-write price, so azure (first alphabetically); amazon-bedrock/global lacks structured outputs;
        # openai/fast (4 / 20) and openai/ultrafast (6 / 30) cost more. Its listing names no temperature parameter.
        # A frontier pin prices input at the higher of its listed prompt and cache-write prices (ADR-011): here the
        # cache-write price, 2.5 (prompt 2.0), which azure billed some prompts at.
        ModelPrice("openai/gpt-6.2-sol", "OpenAI", "frontier", "azure", "Azure", 2.5, 10.0, reasoning_mandatory=True,
                   usd_per_m_prompt=2.0),
        # Gemini 4 Neon: model level 3 / 15. Without the service tiers (google-ai-studio/flex at 1.5 / 7.5, the two
        # priority endpoints at 5.4 / 27), google-ai-studio (max completion 65,536) and google-vertex/global tie at
        # 3 / 15, both with a cache-write price, so google-ai-studio (first alphabetically).
        # Its cache-write price (0.0833) is below the prompt price, so the input price is the prompt price, 3.
        ModelPrice("google/gemini-4-neon", "Google", "frontier", "google-ai-studio", "Google AI Studio", 3.0, 15.0,
                   reasoning_mandatory=True, usd_per_m_prompt=3.0),
    ]
}

ALLOWED_MODELS: frozenset[str] = frozenset(ROSTER)


class ModelNotAllowed(RuntimeError):
    """The model is not one the owner allows; nothing is reserved or sent."""


def price_for(model: str) -> ModelPrice:
    try:
        return ROSTER[model]
    except KeyError:
        raise ModelNotAllowed(f"model {model!r} is not allowed (allow-list: {sorted(ALLOWED_MODELS)})") from None


def prompt_price_for(model: str) -> ModelPrice:
    """``price_for`` with input tokens at the endpoint's listed prompt price: the price the frontier representative
    plans were written and run at, before input was priced at the cache-write price. The same as ``price_for`` for
    every model without a separate prompt price."""
    price = price_for(model)
    return replace(price, usd_per_m_in=price.listed_prompt_per_m)
