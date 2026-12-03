# ADR-008: Inference provider is OpenCode Zen, not OpenRouter

- Status: **superseded by ADR-009** (owner change of 2026-12-01: back to OpenRouter). Kept for history; no OpenCode call was ever made (ledger: 0 calls).
- Original status: accepted (owner change, 2026-12-01). Overrode the planned provider (OpenRouter) and its key-level spend control.
- Related: ADR-007 (roster), the budget guard (`llm/ledger.py`)

## Context

Spec v4.2 routes all application inference through OpenRouter, using pinned providers (`provider.order`,
`allow_fallbacks=false`), `:batch` half-price variants, a per-key credit limit and `/api/v1/models` price fields.
The owner replaced OpenRouter with the **OpenCode Zen API** and set a run-wide paid-spend ceiling of
**$3.00** (in-code soft cap **$2.75**).

## Decision

- Endpoint: `https://opencode.ai/inference/openai/v1/chat/completions` (OpenAI-compatible Chat Completions,
  pay-as-you-go base URL `https://opencode.ai/inference`; source: https://opencode.ai/docs/zen/ and
  https://opencode.ai/docs/console/harnesses, read 2026-12-01). Auth: `Authorization: Bearer $OPENCODE_API_KEY`
  (UNVERIFIED header format; the docs show a key but no header; to be confirmed by the first paid call of the spike).
- The key is read only from the environment, loaded from `.env` by python-dotenv inside `HttpxTransport`. It never
  enters the cache key, ledger, spans or error messages. Spans are scrubbed for the key value as defence in depth,
  and a unit test asserts that a sentinel key does not appear in any of those files.
- The **primary control is now the in-code guard** (`llm/ledger.py`), not a provider credit limit, because no
  per-key credit limit is documented for OpenCode Zen. The ledger is one SQLite file that all processes and agents
  share. Reservations are taken under `BEGIN IMMEDIATE`. The worst case is `prompt_est × in + max_tokens × out`
  at the list price. Errored calls hold their reservation until `utc ledger reconcile`. The soft cap is $2.75.
  Unknown experiments are refused.
- Reconciliation: the charge is `max(provider usage.cost, tokens × list price)`, so a discount, or a cost field in
  unexpected units, can never make the ledger under-count. Both values are stored.
- Prompt tokens are estimated before the call as UTF-8 bytes / 2 + 16 per message, deliberately higher than
  typical tokenizers (about 3–4 bytes per token).

## What is lost vs. the planned provider

| OpenRouter feature                         | Status on OpenCode Zen                                       | Consequence                                                                                                                                                 |
| ------------------------------------------ | ------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `provider.order` + `allow_fallbacks=false` | Not documented                                               | Routes cannot be pinned. The model id is recorded per call; provider identity is not                                                                        |
| `:batch` half-price variants               | Not available                                                | The mid offline row and B3 cost 2× their planned estimates. Under the plan's budget rule the B3 subsample halves (100 → 50) unless the budget is re-planned |
| `/api/v1/models` cost fields               | `/v1/models` exists. Prices come from the docs table         | Prices are pinned by hand in `llm/models.py` and ADR-007                                                                                                    |
| Per-key credit limit                       | Not documented                                               | The in-code guard is the only hard control. The owner should also watch the Console usage page                                                              |
| `usage.cost`                               | Documented ("reports usage.cost like any inference request") | Its units are UNVERIFIED until the first cheap call (it must be verified under the guard)                                                                   |

## Consequences

- The run-wide spend is $3.00 across all agents. Only implementers may make paid calls, only through
  `OpenCodeClient`, and only when their step allows it. No paid call was made under this provider (ledger committed = $0).
- Some models are natively served on other APIs (Qwen and Claude on Anthropic Messages). The docs say every text
  model also works through Chat Completions. This is UNVERIFIED and is checked by the spike's route test calls.
