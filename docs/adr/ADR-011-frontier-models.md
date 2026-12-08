# ADR-011: GPT 6.2 Sol and Gemini 4 Neon join the roster as frontier models

- Status: accepted (owner's choice of models, 2026-12-07). Amends ADR-007 and ADR-010's roster.
- Record: `prereg/AMENDMENTS.md` amendments 24 and 25 (the addendum below); listing read 2026-12-08T10:13Z and saved in
  `prereg/openrouter_prices.json`.

## Decision

| Model                        | Pinned endpoint         | Reported provider | $/M in | $/M out | Temperature                  | Reasoning                                  |
| ---------------------------- | ----------------------- | ----------------- | ------ | ------- | ---------------------------- | ------------------------------------------ |
| `openai/gpt-6.2-sol`         | `azure`                 | Azure             | 2.0    | 10.0    | provider default (none sent) | mandatory: effort `low`, `max_tokens` 8192 |
| `openai/gpt-6.2-sol:batch`   | `openai`                | OpenAI            | 1.0    | 5.0     | provider default (none sent) | mandatory: effort `low`, `max_tokens` 8192 |
| `google/gemini-4-neon`       | `google-ai-studio/flex` | Google AI Studio  | 1.5    | 7.5     | 0                            | mandatory: effort `low`, `max_tokens` 8192 |
| `google/gemini-4-neon:batch` | `google-vertex/global`  | Google            | 1.5    | 7.5     | 0                            | mandatory: effort `low`, `max_tokens` 8192 |

Every route is sent with `allow_fallbacks: false`; the guard refuses every id not in the table or the earlier roster.

- **Endpoint rule.** Among the model's endpoints that list both tools and structured outputs (`structured_outputs`
  and `response_format`), a maximum completion of at least 8192 tokens or none stated, and a context of at least
  65,536 tokens or none stated, leave out only those with a price these requests can incur beyond the reserved worst
  case: a non-zero per-request price, or an internal-reasoning price above the completion price. A price field that
  is absent, zero or "0" is not a price. Of the rest, the one with the lowest list $ for 12,000 prompt and 3,000
  completion tokens; a tie goes first to an endpoint with no cache-write price, then to the tag first in alphabetical
  order. Image, audio, web-search and cache-write prices do not exclude an endpoint: a text-only request with no tools
  in its body and no cache control cannot incur the first three, and a charge above the list price of usage is caught
  before the subset is sized. The completion and context filters extend ADR-010's "cheapest endpoint listing both":
  an endpoint that cannot return 8192 tokens cannot run the output-cap rule, and 65,536 tokens covers the longest
  planned prompt (17,101 estimated tokens) with the retry's overhead, the first reply and 8192 output tokens. The rule
  gives ADR-010's Qwen pin unchanged. `tests/test_prereg.py` applies it to the saved listing.
- **Applied.** GPT 6.2 Sol: `azure`, `google-vertex/global` and `openai` tie at 2 / 10, all three with a cache-write
  price, so `azure` (first alphabetically); `amazon-bedrock/global` lists no structured outputs; `openai/fast`
  (4 / 20) and `openai/ultrafast` (6 / 30) cost more. Gemini 4 Neon: `google-ai-studio/flex` at 1.5 / 7.5 is the
  cheapest, and its internal-reasoning price equals its completion price; `google-ai-studio` (max completion 65,536)
  and `google-vertex/global` are 3 / 15; the two priority endpoints are 5.4 / 27. Each `:batch` id lists one endpoint,
  which passes. Sol's endpoints list higher prices above 272,000 prompt tokens, which no planned prompt reaches.
- **Settings rule.** Primary settings: reasoning `{"enabled": false}`, `max_tokens` 4096. The forced settings,
  reasoning `{"effort": the lowest effort the listing names}` with `max_tokens` 8192, apply when the listing marks
  reasoning mandatory, when the primary probe reports reasoning tokens, or when it is refused with HTTP 400 or 422 or
  `reasoning_required` (the last two only after a forced probe passes). Both listings mark reasoning mandatory and
  name `low` as their lowest effort, so both models run the forced settings from their first probe.
- **Temperature rule.** Temperature 0 for a model whose listing names temperature among its supported parameters;
  otherwise the request carries no temperature and the rows say "provider default temperature". Sol's listing names
  none; Gemini's does.
- **Batch rule.** A `:batch` id (half price) is used only if it is on the roster and its probe, at the model's
  settings, passes and answers within 60 s (one fifth of the runner's 300 s per-call deadline). A transport error on a
  `:batch` id in the representative runs switches the subset to the standard id, re-priced at its list price.
- **Output-cap rule.** A model with any representative call stopped at `max_tokens` runs the subset at 8192; a model
  already at 8192, as both are here, keeps 8192.
- **Probe.** Each model's first call is `utc probe --plan prereg/frontier-probe-plan.json --experiment frontier_models
  --out <record>` at its run settings (1024 output tokens): served by the pinned provider, usage and cost present,
  cost within the reserved worst case, prompt tokens within the estimate. A model whose probe fails is not run, and
  its rows say why. An endpoint that rejects the unchanged schema in a representative call is a hard fail: that model
  is left out of the subset, the owner is asked, and the harness is not changed for it.

## Consequences

- Cost per instance is about 20–60 times the small models'; the subset is sized from the representative runs'
  measured cost, and the guard still reserves each call's worst case.
- Sol rows are not at temperature 0. Its replays stay deterministic, since every reply is read back from the cache.
- Both models run with reasoning on at effort `low`: rows and conclusions are about that setting, not the models'
  ceilings.
- Gemini's pinned endpoint is Google AI Studio's flex tier, chosen by price; a slow reply there meets the same 300 s
  deadline and 30 s silent-read limit as any other call, and a timed-out call counts as a compile failure.

## Addendum (2026-12-08, owner): Gemini's standard endpoint, no `:batch`

- **No service tiers.** The owner excluded a service-tier variant of a provider's endpoint (a tag ending `/flex` or
  `/priority`) from the endpoint rule. Gemini 4 Neon is re-pinned from `google-ai-studio/flex` (1.5 / 7.5) to
  `google-ai-studio` (Google AI Studio, 3 / 15, max completion 65,536): without the tiers it ties with
  `google-vertex/global` at 3 / 15, both listing a cache-write price, and is first alphabetically. GPT 6.2 Sol keeps
  `azure` (2 / 10); none of its endpoints is a service tier.
- **No `:batch`.** The owner dropped the `:batch` ids, which had answered HTTP 404 on chat completions: both leave the
  roster, the batch rule reads "not used", and the rows above for them and for `google-ai-studio/flex` no longer apply.
- **Probes.** A probe record counts only for the endpoint and prices it was made on (`probe_stale:<model>` otherwise).
  Gemini's flex probe is superseded and Gemini is probed again before its representative runs; no frontier compile
  call had been made when this changed. Gemini's cost per call doubles against the flex price.

## Addendum (2026-12-08, owner default): input priced at the cache-write price

- **Cause.** Sol's pinned endpoint, `azure`, billed the prompt tokens of some representative calls at its listed
  cache-write price ($2.5 per 1M) rather than its $2 prompt price: the long BM25 call (6352 prompt + 857 completion
  tokens) was billed $0.024449 = 6352 x 2.5e-6 + 857 x 1e-5, against $0.021274 at $2. The subset writer refused
  `charged_over_list_price`, and a worst case at the prompt price could under-reserve the input part by up to 25%.
- **Rule.** For the frontier pins, every reservation, list $ and the charged-over-list check price input tokens at the
  higher of the endpoint's listed prompt and cache-write prices: Sol 2.5 per 1M, Gemini 3 (its cache-write price,
  0.0833, is lower). The endpoints are unchanged; the small models keep their prompt prices.
- **Probes and representative runs.** A probe record is compared with the endpoint's listed prompt and completion
  prices, so Sol's probe on `azure` stands. The representative plans keep the prompt price they were written and run
  at; the subset is sized, capped and reserved at the input price. No subset call had been made when this changed.
