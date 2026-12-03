# ADR-009: Inference provider is OpenRouter (supersedes ADR-008)

- Status: accepted (owner change, 2026-12-01). Supersedes ADR-008 (OpenCode Zen). Returns to the planned provider.
- Related: ADR-007 (roster), the budget guard (`llm/ledger.py`), `prereg/openrouter_prices.json`

## Decision

- **Endpoint:** `https://openrouter.ai/api/v1/chat/completions` (OpenAI-compatible). Auth: `Authorization: Bearer
$OPENROUTER_API_KEY`.
- **Key handling.** Only `llm.client.live_transport()` reads the key, and only when `UTC_ALLOW_PAID=1`: from the
  environment, else from `.env` via `dotenv_values` (which does not export it to `os.environ`). Importing the client
  or the CLI never reads `.env` (tested in a subprocess with a sentinel `.env`). If the switch is on and the key is
  missing, `KeyNotFound` stops paid work. The key goes only into the Authorization header and is on the redaction
  list (`obs.scrub`) applied to span lines, cached request/response text and client error messages.
- **Pinned routes.** Each request carries `provider = {"order": [<endpoint>], "allow_fallbacks": false}`. The route
  is part of the cache key and is recorded in the ledger row (`route`) and the span, together with the provider
  OpenRouter reports as having served the call (`served_provider` / `served_by`).

| Model                          | Pinned endpoint | Reported provider | $/M in | $/M out |
| ------------------------------ | --------------- | ----------------- | ------ | ------- |
| `z-ai/glm-5.3-flash`           | `relace/fp4`    | Relace            | 0.0356 | 0.0815  |
| `deepseek/deepseek-v4.1-flash` | `wafer/us`      | Wafer             | 0.051  | 0.567   |

Rule: pin the endpoint whose price equals the listing's model-level price. **The listing differs from the planned price
for GLM** (planned 0.036 / 0.081, listing 0.0356 / 0.0815: output is 0.6% higher); the listing is used. DeepSeek
matches the plan. A cheaper DeepSeek endpoint exists (`baidu/fp8`, 0.0507 / 0.2028); it is not pinned (left to the owner).

- **Guard** (`llm/ledger.py`; the owner's limits of 2026-12-01): run ceiling $5.00, in-code soft cap **$4.75** (a
  ledger can be built with a lower cap, never a higher one), sub-budgets **spike $1.00 / dev_runs $3.25 /
  unallocated $0.50** seeded into every new ledger and never summing above the cap, model allow-list of exactly the
  two models (checked by the client before the cache and by the ledger inside the reservation transaction).
  Reservations are taken under `BEGIN IMMEDIATE`; errored calls hold their reservation until reconciled; the charge
  is `max(usage.cost, tokens × pinned price)`. Every request sends `usage: {"include": true}`.
- **Bounded transport.** The client's `timeout` (300 s) is a total wall-clock deadline: the response is streamed and
  the call aborts with `DeadlineExceeded` once the deadline passes (keep-alive whitespace never trips httpx's
  per-read timeout), or with `ResponseTooLarge` once the body, or its declared length, passes 4 MiB. Each blocking
  phase waits at most min(deadline, 30 s), so a call ends within the deadline plus one 30 s wait. Both aborts are
  `CallFailed` with the reservation held.
- **Error diagnostics** (2026-12-01). A failed call keeps the provider's own explanation (`error.code`, `error.message`,
  `metadata.provider_name`, `metadata.raw`, or the start of a non-JSON body), scrubbed of the key and then capped at
  300 characters, in `CallFailed`, the `llm_error` span and the ledger row (column capped at 200). The first live probe
  had recorded only `http_400:no_usage`.
- **Mandatory reasoning** (2026-12-01). `/api/v1/models` lists `z-ai/glm-5.3-flash` with reasoning
  `{"mandatory": true, "supported_efforts": ["max", "high", "low"]}`; OpenRouter's reasoning docs say a mandatory model
  rejects a disable. The roster marks it (`reasoning_mandatory`), and the client refuses `{"enabled": false}` or
  `{"effort": "none"}` for it before reserving (`ReasoningRequired`, $0); the probe reports `reasoning_required` and
  stops paid work. The spike's setting `reasoning: {"enabled": false}` therefore cannot be sent to GLM: an owner decision.
- **Ledger file.** This run's ledger is `data/cache/ledger-openrouter.sqlite`, started at $0. The earlier OpenCode ledger
  (`data/cache/ledger.sqlite`: 0 calls, $0 charged, one test sub-budget) is kept unchanged and `utc ledger` reports it
  separately as `legacy_opencode`.
- **Probe** (`utc probe --model <id>`, the first call to each model). One small live call (bypasses the cache
  read) checks: served by the pinned provider; `usage.prompt_tokens`, `completion_tokens` and `cost` present; cost ≤
  the reserved worst case; real prompt tokens ≤ the client's estimate; completion tokens ≤ the probe's `max_tokens`
  (256; `max_tokens` must cover reasoning, and every worst case assumes it). Any failure, including a failed call, writes a
  stop into the ledger and every later reservation is refused (`PaidWorkStopped`) until `utc ledger clear-stop`.

## What this restores from the planned provider, and what it does not

| Planned item                              | Status                                                                                |
| ----------------------------------------- | ------------------------------------------------------------------------------------- |
| `provider.order`, `allow_fallbacks=false` | Restored, recorded per call                                                           |
| Per-key credit limit                      | The owner sets $5.00 on the key (primary control); the in-code guard holds on its own |
| `/api/v1/models` prices                   | Read 2026-12-01T19:35Z (`prereg/openrouter_prices.json`)                              |
| `:batch` variants, other roster models    | Not used: only the two allowed models may be called                                   |

## Consequences

ADR-008's OpenCode code paths are removed (`OpenCodeClient`, `OPENCODE_API_KEY`, the OpenCode roster). Paid calls
are made only by the orchestrator with `UTC_ALLOW_PAID=1`; tests use a fake transport, and the default suite clears
both the switch and `OPENROUTER_API_KEY`.
