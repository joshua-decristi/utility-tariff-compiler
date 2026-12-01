"""Model roster, pinned OpenRouter routes and prices (ADR-007, ADR-009). Prices are USD per 1M tokens.

Only the two models the owner allows for this run (hillclimb v6 §2) are in the roster; the guard refuses
every other id (``ALLOWED_MODELS``). Each model has one pinned endpoint: the request sends
``provider.order = [endpoint]`` with ``allow_fallbacks = false``, and the reservation uses that endpoint's
price (spec §14.3). Prices were re-read from the public listings on ``PRICES_READ_AT``:
``https://openrouter.ai/api/v1/models`` (model level) and ``/api/v1/models/<id>/endpoints`` (per endpoint).
"""

from __future__ import annotations

from dataclasses import dataclass

PRICES_READ_AT = "2026-12-01T19:35Z"
PRICE_SOURCE = "https://openrouter.ai/api/v1/models (+ /api/v1/models/<id>/endpoints)"


@dataclass(frozen=True)
class ModelPrice:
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

    def worst_case_usd(self, prompt_tokens: int, max_tokens: int) -> float:
        return (prompt_tokens * self.usd_per_m_in + max_tokens * self.usd_per_m_out) / 1e6

    def route(self) -> dict[str, object]:
        """The ``provider`` object sent with every request: one endpoint, no fallback."""
        return {"order": [self.endpoint], "allow_fallbacks": False}


ROSTER: dict[str, ModelPrice] = {
    m.model: m
    for m in [
        # Listing: model level 0.0356 / 0.0815 (spec §14.2 rounded: 0.036 / 0.081) = endpoint relace/fp4.
        # /api/v1/models: reasoning {"mandatory": true, "supported_efforts": ["max", "high", "low"], "default_effort": "max"}.
        ModelPrice("z-ai/glm-5.3-flash", "Zhipu", "reference-1 / default compiler", "relace/fp4", "Relace", 0.0356, 0.0815,
                   reasoning_mandatory=True),
        # Listing: model level 0.051 / 0.567 (as in spec §14.2) = endpoint wafer/us. Reasoning: mandatory false, "none" listed.
        ModelPrice("deepseek/deepseek-v4.1-flash", "DeepSeek", "reference-2", "wafer/us", "Wafer", 0.051, 0.567),
    ]
}

ALLOWED_MODELS: frozenset[str] = frozenset(ROSTER)


class ModelNotAllowed(RuntimeError):
    """The model is not one of the two the owner allows; nothing is reserved or sent."""


def price_for(model: str) -> ModelPrice:
    try:
        return ROSTER[model]
    except KeyError:
        raise ModelNotAllowed(f"model {model!r} is not allowed (allow-list: {sorted(ALLOWED_MODELS)})") from None
