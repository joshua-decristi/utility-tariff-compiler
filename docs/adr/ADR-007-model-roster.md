# ADR-007: Model roster on OpenCode Zen

- Status: **provisional** (M1, 2026-12-01). It becomes final after the P0.5 route-test calls confirm structured-output
  behaviour and `usage` fields.
- Provider: OpenCode Zen (ADR-008). Spec §14.2 assumed OpenRouter.
- Price source: https://opencode.ai/docs/zen/ pricing table, read 2026-12-01 (USD per 1M tokens). Pinned in
  `src/tariff_compiler/llm/models.py`. **The guard reserves at list price.** Promotions only make the ledger more
  conservative.

## Mapping (spec §14.2 → OpenCode)

| Role | Spec (OpenRouter) | OpenCode model id | Vendor | List $/M in | List $/M out | Promo on 2026-12-01 | Why this one |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Reference family 1 / default compiler | `z-ai/glm-5.3-flash` | `glm-5.3-flash` | Zhipu | 0.15 | 0.50 | — | Same model. About 4× the OpenRouter price in, 6× out |
| Reference family 2 | `deepseek/deepseek-v4.1-flash` | `deepseek-v4.1-flash` | DeepSeek | 0.30 | 1.20 | 60% off → 0.12 / 0.48 | Same model |
| Reference family 3 | `qwen/qwen3.8-flash` | `qwen3.8-flash` | Alibaba | 0.15 | 0.47 | — | Same model, same price. Native endpoint is Anthropic Messages; called via Chat Completions (UNVERIFIED) |
| Mid (escalation + single-shot row) | `openai/gpt-6.1-terra` (1.00/5.00; batch 0.50/2.50) | `gpt-6.2-sol` | OpenAI | 2.00 | 10.00 | — | Same vendor and tier (the mid model below `gpt-6.2-astra`). `gpt-6.1-terra` is not offered. Price is ≤272K tokens; >272K is 4.00/15.00, and the client refuses prompts above 272K. No batch variant |
| Frontier (B3 upper bound only) | `anthropic/claude-opus-5.5:batch` (2/10; fallback 4/20) | `claude-opus-5-5` | Anthropic | 4.00 | 20.00 | — | Same model at the spec's non-batch fallback price. No batch → B3 subsample halves per §14.2 |
| Flagging (runway) | `gemini-3.1-flash-lite`, `mistral-small-2603` | `gemini-3.5-flash-lite` (0.30/2.50), `mistral-large-4` (1.36/4.18; 50% off) | Google, Mistral | — | — | — | Runway only. Not pinned in code. `mistral-small` is not offered |

The 3 reference families are from 3 distinct vendors (Zhipu, DeepSeek, Alibaba), as §10.3 requires. The mid and
frontier models are from vendors outside the reference set (OpenAI, Anthropic).

## Budget impact (estimate, recompute after P0.5 measures tokens)

Phase 0 (P0.5) worst case at OpenCode list prices, 20 instances at ≤20k in / 4k out:

| Item | Worst case |
| --- | --- |
| 20 × (GLM ×4 [ref + 2 extra + closed-book] + DeepSeek + Qwen) | 20 × (4×0.005 + 0.0108 + 0.00488) ≈ **$0.71** |
| Route test calls (5 models, ~2k in / 1k out) | ≈ $0.04 |
| Opus ×≤5 at ≤20k in / 4k out | 5 × (0.08 + 0.08) = **$0.80** |
| **Total** | **≈ $1.55** (soft cap $2.75; run ceiling $3.00) |

Sprint sub-budgets in spec §14.4 assume terra:batch and opus:batch. At sol and opus list prices, the mid row is about
4× and B3 about 2× those estimates. The owner should re-plan §14.4 before the sprint. Options: drop to
`gpt-5.4-mini` (0.75/4.50) or `kimi-k2.5` (0.60/3.00) as the mid tier, or apply the spec's descoping order.

## Alternatives considered

- `gpt-5.4-mini` as mid: closest to terra's price, but an older generation than the reference models' peers.
- `deepseek-v4-pro` as mid: same vendor as reference family 2, which would correlate escalation errors with V4.
- `claude-haiku-5-5` (0.10/0.50 ≤100K) as a cheap family: same vendor as the frontier B3 model.
