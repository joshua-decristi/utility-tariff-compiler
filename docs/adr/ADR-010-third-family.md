# ADR-010: Qwen joins the roster as the third reference family; run ceiling $7.00

- Status: accepted (owner change, 2026-12-02). Amends ADR-007 (roster) and the guard limits of ADR-009.
- Record: `prereg/AMENDMENTS.md` amendment 19; listing saved in `prereg/openrouter_prices.json`.

## Decision

| Role               | Model                | Pinned endpoint     | Reported provider | $/M in | $/M out |
| ------------------ | -------------------- | ------------------- | ----------------- | ------ | ------- |
| Reference family 3 | `qwen/qwen3.8-flash` | `alibaba/us-east-1` | Alibaba           | 0.15   | 0.47    |

- **Endpoint rule:** the cheapest endpoint that lists both `tools` and `structured_outputs` (with `response_format`).
  Listing read 2026-12-02T23:09Z: `alibaba/us-east-1` and `alibaba` tie at 0.15 / 0.47; `featherless/fp8`
  (0.15 / 0.50) lists no structured outputs. Of the tie, `alibaba/us-east-1` is pinned because it lists no separate
  cache-write price (`alibaba` lists 0.20 per 1M for cache writes, which could make a charge exceed the reserved
  worst case). The route is sent with `allow_fallbacks: false`, as for the other two models.
- **Settings** (in each plan file before the first call): DeepSeek's, `reasoning: {"enabled": false}`,
  `max_tokens` 4096, temperature 0. The listing marks reasoning as not mandatory (`default_enabled: true`).
  Pre-stated fallback, used only if the probe with those settings is refused: `reasoning: {"effort": "low"}` with
  `max_tokens` 16384 (the 4096-token output budget plus three times that for reasoning), as for GLM in amendment 1.
- **First call is the probe** (`utc probe --model qwen/qwen3.8-flash --plan <plan file> --experiment diagnosis`): served by the pinned
  provider, usage and cost present, cost within the reserved worst case, prompt tokens within the estimate.
- **Guard limits:** `RUN_CEILING_USD` 7.00 and `DEFAULT_SOFT_CAP_USD` 6.75 (were 5.00 and 4.75). The ledger file
  stores its own soft cap; the guard uses the lower of the two. `utc ledger set-soft-cap --usd X` (owner) raises the
  stored cap, refusing anything above 6.75 or below what the sub-budgets already hold.

## Consequences

- Three-family V4 becomes possible on dev: a reference-family item is compared with the other two families.
  Two-family rows stay in the reports beside the three-family ones.
- Qwen's input price is about four times GLM's and three times DeepSeek's, so long documents dominate its worst
  case; the long-document plan drops Qwen first if the worst case does not fit.
