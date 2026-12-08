# Reasoning effort high on the cheap models (dev)

Dev tune instances only. Exploratory: the same tune instances informed earlier choices, and there is no multiplicity correction. Counts with Wilson 95% intervals on the instance count. The one-sided exact McNemar test (effort high better) is reported and decides nothing. List $ is the reported tokens at the pinned prices (what the ledger charges and the guard reserves against); billed $ is what the provider recorded in each reply (`usage.cost`), usually lower. Written by `uv run utc dev-reasoning-report` from the committed plans, probe records and runs at $0.

**Report rule.** Dev tune counts with Wilson 95% intervals. Each model's committed row and its effort-high row are on the same instances: those scored and sent in both, per length group and over both. Paired counts and the one-sided exact McNemar test (effort high better) are reported and decide nothing; no sentence says one setting is better. Each row gives reasoning and completion tokens per instance, calls stopped at max_tokens, calls ended by a transport error (the per-call deadline or a silent read), and $ per correct at list price and at the provider-billed cost (each call's billed cost as its reply recorded it). Qwen's long-document rows stand alone. Every row names its reasoning setting and max_tokens. No holdout run.

## Settings and probes

| Model | Endpoint | Provider | $/M in | $/M out | Listing efforts | Effort sent | max_tokens | Committed setting | Not run (listing) | Cells left out (context need) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM | `relace/fp4` | Relace | 0.0399 | 0.0815 | max, high, low | high (primary) | 32768 | reasoning effort low, max_tokens 16384, temperature 0 | — | — |
| DeepSeek | `wafer/us` | Wafer | 0.051 | 0.567 | max, high, low, none | high (primary) | 32768 | reasoning off, max_tokens 4096, temperature 0 | — | — |
| Qwen | `alibaba` | Alibaba | 0.177 | 0.47 | none named | not run | — | reasoning off, max_tokens 4096, temperature 0 | — | — |

Probes:

| Model | Variant | Effort | Status | Ok | Served by | Latency s | Reasoning tokens | Charged $ | Billed $ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM | primary | high | made | yes | Relace | 2.403 | 12 | $0.000002 | $0.000002 |
| DeepSeek | primary | high | made | no | Wafer | 0.603 | 40 | $0.000026 | $0.000022 |
| DeepSeek | fallback | low | not run | — | — | — | — | — | — |
| Qwen | primary | high | made | no | Alibaba | 1.272 | 26 | $0.000026 | $0.000019 |
| Qwen | fallback | medium | not run | — | — | — | — | — | — |

## Representative tariffs

| Plan | Model | Group | Condition | Status | Calls | Stop | Length | Reasoning tokens | Completion tokens | Transport errors | Charged $ | List $ | Billed $ | Final correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `reasoning-high-rep-glm-long` | GLM | long | whole_document | completed | 1 | 1 | 0 | 1290 | 2557 | 0 | $0.001490 | $0.001490 | $0.001482 | 0/1 |
| `reasoning-high-rep-deepseek-long` | DeepSeek | long | bm25_k5 | completed | 1 | 1 | 0 | 11250 | 12007 | 0 | $0.007135 | $0.007135 | $0.006084 | 0/1 |
| `reasoning-high-rep-qwen-short` | Qwen | short | whole_document | not run | — | — | — | — | — | — | — | — | — | — |
| `reasoning-high-rep-glm-short` | GLM | short | whole_document | completed | 1 | 1 | 0 | 643 | 995 | 0 | $0.000213 | $0.000213 | $0.000210 | 1/1 |
| `reasoning-high-rep-deepseek-short` | DeepSeek | short | whole_document | completed | 1 | 1 | 0 | 2688 | 2933 | 0 | $0.001835 | $0.001835 | $0.001525 | 1/1 |
| `reasoning-high-rep-qwen-long` | Qwen | long | bm25_k5 | not run | — | — | — | — | — | — | — | — | — | — |

Left out after the representative runs: none.

## Subset sizing

- Available: $0.689275 (probes $0.000053, representative $0.010672); margin 1.5.
- Jobs with a call refused by its own cap: 0.
- Anecdotal: no.

| Model | Group | Job $ | Chosen N |
| --- | --- | --- | --- |
| GLM | long | $0.001490 | 39 |
| GLM | short | $0.000213 | 39 |
| DeepSeek | long | $0.007135 | 39 |
| DeepSeek | short | $0.001835 | 39 |

| Set (cells) | N |
| --- | --- |
| GLM long; DeepSeek long; GLM short; DeepSeek short | 39 |

Sequence: `reasoning-high-glm-long` ($0.087138), `reasoning-high-deepseek-long` ($0.417393), `reasoning-high-glm-short` ($0.012461), `reasoning-high-deepseek-short` ($0.107332).

## Committed rows on the whole population

Populations: 59 up to 20k tokens, 39 over.

| Model | Group | Run | Setting | Final correct |
| --- | --- | --- | --- | --- |
| GLM | short | `runs/m3-dev` | reasoning effort low, max_tokens 16384, temperature 0 | 40/59 |
| GLM | long | `runs/long-dev` | reasoning effort low, max_tokens 16384, temperature 0 | 17/39 |
| DeepSeek | short | `runs/m3-dev` | reasoning off, max_tokens 4096, temperature 0 | 41/59 |
| DeepSeek | long | `runs/retrieval-default` | reasoning off, max_tokens 4096, temperature 0 | 14/39 |
| Qwen | short | `runs/qwen-dev` | reasoning off, max_tokens 4096, temperature 0 | 34/59 |

## GLM

Groups in All: none.

### GLM: Up to 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens | Calls ended by a transport error (deadline or read timeout) | Reasoning tokens / instance | Completion tokens / instance | Billed $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 | no effort-high run to pair with | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| GLM, B2 — reasoning effort high, max_tokens 32768, temperature 0 | not run | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

### GLM: Over 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens | Calls ended by a transport error (deadline or read timeout) | Reasoning tokens / instance | Completion tokens / instance | Billed $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 | no effort-high run to pair with | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| GLM, B2 — reasoning effort high, max_tokens 32768, temperature 0 | not run | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

### GLM: All (groups with both rows)

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens | Calls ended by a transport error (deadline or read timeout) | Reasoning tokens / instance | Completion tokens / instance | Billed $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 | not run | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| GLM, B2 — reasoning effort high, max_tokens 32768, temperature 0 | not run | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

## DeepSeek

Groups in All: none.

### DeepSeek: Up to 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens | Calls ended by a transport error (deadline or read timeout) | Reasoning tokens / instance | Completion tokens / instance | Billed $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 | no effort-high run to pair with | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| DeepSeek, B2 — reasoning effort high, max_tokens 32768, temperature 0 | not run | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

### DeepSeek: Over 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens | Calls ended by a transport error (deadline or read timeout) | Reasoning tokens / instance | Completion tokens / instance | Billed $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 | no effort-high run to pair with | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| DeepSeek, B2 — reasoning effort high, max_tokens 32768, temperature 0 | not run | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

### DeepSeek: All (groups with both rows)

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens | Calls ended by a transport error (deadline or read timeout) | Reasoning tokens / instance | Completion tokens / instance | Billed $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 | not run | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| DeepSeek, B2 — reasoning effort high, max_tokens 32768, temperature 0 | not run | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

## Qwen

Groups in All: none.

### Qwen: Up to 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens | Calls ended by a transport error (deadline or read timeout) | Reasoning tokens / instance | Completion tokens / instance | Billed $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen, B2 — reasoning off, max_tokens 4096, temperature 0 | no effort-high run to pair with | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| Qwen, B2 — reasoning effort high, max_tokens 32768, temperature 0 | not run | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

### Qwen: Over 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens | Calls ended by a transport error (deadline or read timeout) | Reasoning tokens / instance | Completion tokens / instance | Billed $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen, B2 — reasoning off, max_tokens 4096, temperature 0 | no committed row | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| Qwen, B2 — reasoning effort high, max_tokens 32768, temperature 0 | not run | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

### Qwen: All (groups with both rows)

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens | Calls ended by a transport error (deadline or read timeout) | Reasoning tokens / instance | Completion tokens / instance | Billed $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen, B2 — reasoning off, max_tokens 4096, temperature 0 | not run | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| Qwen, B2 — reasoning effort high, max_tokens 32768, temperature 0 | not run | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

## Paired

Not run: no model has both rows of a group.

## Spend

| Model | Step | Ledger charge $ | Provider billed $ |
| --- | --- | --- | --- |
| GLM | probe | $0.000002 | $0.000002 |
| GLM | representative | $0.001703 | $0.001692 |
| GLM | subset | $0.000000 | $0.000000 |
| DeepSeek | probe | $0.000026 | $0.000022 |
| DeepSeek | representative | $0.008970 | $0.007609 |
| DeepSeek | subset | $0.000000 | $0.000000 |
| Qwen | probe | $0.000026 | $0.000019 |
| Qwen | representative | $0.000000 | $0.000000 |
| Qwen | subset | $0.000000 | $0.000000 |

Live calls only (cached replays cost nothing). A failed call the provider billed is in the ledger only, not in the billed column.

## Runs

| Plan | Status | Scored | Cached jobs | Worst case $ | Sized $ | Charged $ | Billed $ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `prereg/reasoning-high-rep-glm-long-plan.json` | completed | yes | 0 | $0.012410 | — | $0.001490 | $0.001482 |
| `prereg/reasoning-high-rep-deepseek-long-plan.json` | completed | yes | 0 | $0.041679 | — | $0.007135 | $0.006084 |
| `prereg/reasoning-high-rep-qwen-short-plan.json` | not run (no plan) | — | — | — | — | — | — |
| `prereg/reasoning-high-rep-glm-short-plan.json` | completed | yes | 0 | $0.008495 | — | $0.000213 | $0.000210 |
| `prereg/reasoning-high-rep-deepseek-short-plan.json` | completed | yes | 0 | $0.041189 | — | $0.001835 | $0.001525 |
| `prereg/reasoning-high-rep-qwen-long-plan.json` | not run (no plan) | — | — | — | — | — | — |
| `prereg/reasoning-high-glm-long-plan.json` | not run | no | — | $0.607794 | $0.087138 | — | — |
| `prereg/reasoning-high-deepseek-long-plan.json` | not run | no | — | $1.618136 | $0.417393 | — | — |
| `prereg/reasoning-high-qwen-short-plan.json` | not run (no plan) | — | — | — | — | — | — |
| `prereg/reasoning-high-glm-short-plan.json` | not run | no | — | $0.333349 | $0.012461 | — | — |
| `prereg/reasoning-high-deepseek-short-plan.json` | not run | no | — | $1.609027 | $0.107332 | — | — |
| `prereg/reasoning-high-qwen-long-plan.json` | not run (no plan) | — | — | — | — | — | — |
