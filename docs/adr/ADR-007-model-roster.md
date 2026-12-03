# ADR-007: Model roster (two models on OpenRouter)

- Status: **accepted for this run** (updated 2026-12-01, by the owner's model choice). Qwen joined the roster on
  2026-12-02 as reference family 3: see ADR-010, which supersedes the two-model limits below. Replaces the provisional
  OpenCode roster. Provider: OpenRouter (ADR-009).
- Prices: public listing `https://openrouter.ai/api/v1/models` and `/api/v1/models/<id>/endpoints`, read
  **2026-12-01T19:35Z**, saved in `prereg/openrouter_prices.json`, pinned in `src/tariff_compiler/llm/models.py`.

## Roster

| Role                                  | Model                          | Pinned endpoint | $/M in | $/M out | Planned price                             |
| ------------------------------------- | ------------------------------ | --------------- | ------ | ------- | ----------------------------------------- |
| Reference family 1 / default compiler | `z-ai/glm-5.3-flash`           | `relace/fp4`    | 0.0356 | 0.0815  | 0.036 / 0.081 (rounded; **listing used**) |
| Reference family 2                    | `deepseek/deepseek-v4.1-flash` | `wafer/us`      | 0.051  | 0.567   | same                                      |

No other model may be called (the guard's allow-list). Not on the roster for this run: Qwen (reference family 3),
the mid tier, the frontier B3 model and the runway flagging models. Their code paths are tested with the fake
transport only.

## What two models cannot give (report wherever the number appears)

- Reference set: two families, no Qwen.
- V4 disagreement: one cross-family comparator ("two-family V4"); a second GLM sample is a same-model proxy only.
- Majority among two reference outputs is always a tie: fewest V2 failures, then the cheaper model.
- Escalation to mid, the B3 frontier baseline, an Opus spike arm and route tests for other models: built, not run.
  B3 (`src/tariff_compiler/devrun/b3.py`): `anthropic/claude-opus-5.5:batch` (fallback without `:batch`), the
  pinned IR prompt, B2 semantics (one schema retry), at most 5 dev instances in sha256(label) order, its own
  sub-budget `b3` (not in the ledger). `run_b3` refuses `model_not_allowed` before anything is loaded; no B3 plan is
  committed. Unratified settings if the owner ever allows it: reasoning disabled, `max_tokens` 4096, temperature 0.

## Budget (the spike)

`prereg/p05-plan.json`: 20 dev instances × (GLM ×3 + DeepSeek ×1 + closed-book GLM) at `max_tokens` 4096, plus one
probe per model. Worst case at the pinned prices with the client's estimator: **$0.100** (GLM $0.046, DeepSeek
$0.055) against the spike sub-budget of $1.00.
