"""Model roster and prices (ADR-007). Prices are USD per 1M tokens.

Reservation prices are the *list* (pre-discount) prices from https://opencode.ai/docs/zen/
(read 2026-12-01). Temporary promotions only make the guard more conservative.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPrice:
    model: str
    vendor: str
    role: str
    usd_per_m_in: float
    usd_per_m_out: float
    max_context_tokens_at_price: int | None = None  # tiered models: price valid up to this prompt size

    def worst_case_usd(self, prompt_tokens: int, max_tokens: int) -> float:
        return (prompt_tokens * self.usd_per_m_in + max_tokens * self.usd_per_m_out) / 1e6


ROSTER: dict[str, ModelPrice] = {
    m.model: m
    for m in [
        ModelPrice("glm-5.3-flash", "Zhipu", "reference-1 / default compiler", 0.15, 0.50),
        ModelPrice("deepseek-v4.1-flash", "DeepSeek", "reference-2", 0.30, 1.20),
        ModelPrice("qwen3.8-flash", "Alibaba", "reference-3", 0.15, 0.47),
        ModelPrice("gpt-6.2-sol", "OpenAI", "mid (escalation + single-shot row)", 2.00, 10.00, 272_000),
        ModelPrice("claude-opus-5-5", "Anthropic", "frontier (B3 upper bound only)", 4.00, 20.00),
    ]
}


def price_for(model: str) -> ModelPrice:
    try:
        return ROSTER[model]
    except KeyError:
        raise KeyError(f"model {model!r} has no pinned price; add it to ADR-007 and ROSTER first") from None
