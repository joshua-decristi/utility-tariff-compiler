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

Groups in All: short, long.

### GLM: Up to 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens | Calls ended by a transport error (deadline or read timeout) | Reasoning tokens / instance | Completion tokens / instance | Billed $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 | 39 | 46.2% (18/39; 31.6–61.4%) | 71.8% (28/39; 56.2–83.5%) | 81.0% (17/21; 60.0–92.3%) | 0.0% (0/18; 0.0–17.6%) | 47.6% (10/21; 28.3–67.6%) · r→w 0 | — | 92.3% (36/39; 79.7–97.3%) | — | $0.000270 | $0.000377 | 0 | 0 | 83.87 | 977.59 | $0.000354 |
| GLM, B2 — reasoning effort high, max_tokens 32768, temperature 0 | 39 | 69.2% (27/39; 53.6–81.4%) | 92.3% (36/39; 79.7–97.3%) | 91.7% (11/12; 64.6–98.5%) | 0.0% (0/27; 0.0–12.5%) | 75.0% (9/12; 46.8–91.1%) · r→w 0 | — | 97.4% (38/39; 86.8–99.5%) | — | $0.000281 | $0.000304 | 0 | 0 | 449.38 | 1328.95 | $0.000296 |

Dashes and left-out instances:

- B2 does not abstain: every output is returned: GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); GLM, B2 — reasoning effort high, max_tokens 32768, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)

### GLM: Over 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens | Calls ended by a transport error (deadline or read timeout) | Reasoning tokens / instance | Completion tokens / instance | Billed $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 | 39 | 43.6% (17/39; 29.3–59.0%) | 43.6% (17/39; 29.3–59.0%) | 22.7% (5/22; 10.1–43.4%) | 0.0% (0/17; 0.0–18.4%) | 0.0% (0/22; 0.0–14.9%) · r→w 0 | — | 100.0% (39/39; 91.0–100.0%) | — | $0.001969 | $0.004516 | 0 | 0 | 133.95 | 886.77 | $0.004415 |
| GLM, B2 — reasoning effort high, max_tokens 32768, temperature 0 | 39 | 38.5% (15/39; 24.9–54.1%) | 43.6% (17/39; 29.3–59.0%) | 25.0% (6/24; 12.0–44.9%) | 0.0% (0/15; 0.0–20.4%) | 8.3% (2/24; 2.3–25.8%) · r→w 0 | — | 100.0% (39/39; 91.0–100.0%) | — | $0.001990 | $0.004565 | 0 | 0 | 848.95 | 1702.9 | $0.004920 |

Dashes and left-out instances:

- B2 does not abstain: every output is returned: GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); GLM, B2 — reasoning effort high, max_tokens 32768, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)

### GLM: All (groups with both rows)

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens | Calls ended by a transport error (deadline or read timeout) | Reasoning tokens / instance | Completion tokens / instance | Billed $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 | 78 | 44.9% (35/78; 34.3–55.9%) | 57.7% (45/78; 46.6–68.0%) | 51.2% (22/43; 36.8–65.4%) | 0.0% (0/35; 0.0–9.9%) | 23.3% (10/43; 13.2–37.7%) · r→w 0 | — | 96.2% (75/78; 89.3–98.7%) | — | $0.001120 | $0.001940 | 0 | 0 | 108.91 | 932.18 | $0.001888 |
| GLM, B2 — reasoning effort high, max_tokens 32768, temperature 0 | 78 | 53.8% (42/78; 42.9–64.5%) | 67.9% (53/78; 57.0–77.3%) | 47.2% (17/36; 32.0–63.0%) | 0.0% (0/42; 0.0–8.4%) | 30.6% (11/36; 18.0–46.9%) · r→w 0 | — | 98.7% (77/78; 93.1–99.8%) | — | $0.001135 | $0.001671 | 0 | 0 | 649.17 | 1515.92 | $0.001779 |

Dashes and left-out instances:

- B2 does not abstain: every output is returned: GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); GLM, B2 — reasoning effort high, max_tokens 32768, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)

## DeepSeek

Groups in All: short, long.

### DeepSeek: Up to 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens | Calls ended by a transport error (deadline or read timeout) | Reasoning tokens / instance | Completion tokens / instance | Billed $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 | 29 | 55.2% (16/29; 37.5–71.6%) | 69.0% (20/29; 50.8–82.7%) | 61.5% (8/13; 35.5–82.3%) | 0.0% (0/16; 0.0–19.4%) | 30.8% (4/13; 12.7–57.6%) · r→w 0 | — | 100.0% (29/29; 88.3–100.0%) | — | $0.000751 | $0.001089 | 0 | 0 | 0 | 854.24 | $0.000960 |
| DeepSeek, B2 — reasoning effort high, max_tokens 32768, temperature 0 | 29 | 75.9% (22/29; 57.9–87.8%) | 86.2% (25/29; 69.4–94.5%) | 71.4% (5/7; 35.9–91.8%) | 0.0% (0/22; 0.0–14.9%) | 42.9% (3/7; 15.8–75.0%) · r→w 0 | — | 93.1% (27/29; 78.0–98.1%) | — | $0.003491 | $0.004050 | 1 | 0 | 5077.59 | 5765.45 | $0.003390 |

Dashes and left-out instances:

- B2 does not abstain: every output is returned: DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); DeepSeek, B2 — reasoning effort high, max_tokens 32768, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)

### DeepSeek: Over 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens | Calls ended by a transport error (deadline or read timeout) | Reasoning tokens / instance | Completion tokens / instance | Billed $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 | 39 | 35.9% (14/39; 22.7–51.6%) | 35.9% (14/39; 22.7–51.6%) | 40.0% (10/25; 23.4–59.3%) | 0.0% (0/14; 0.0–21.5%) | 0.0% (0/25; 0.0–13.3%) · r→w 0 | — | 92.3% (36/39; 79.7–97.3%) | — | $0.000782 | $0.002178 | 0 | 0 | 0 | 794.95 | $0.001739 |
| DeepSeek, B2 — reasoning effort high, max_tokens 32768, temperature 0 | 39 | 35.9% (14/39; 22.7–51.6%) | 35.9% (14/39; 22.7–51.6%) | 56.0% (14/25; 37.1–73.3%) | 0.0% (0/14; 0.0–21.5%) | 0.0% (0/25; 0.0–13.3%) · r→w 0 | — | 82.1% (32/39; 67.3–91.0%) | — | $0.011683 | $0.032546 | 16 | 0 | 19539 | 19973.6 | $0.027425 |

Dashes and left-out instances:

- B2 does not abstain: every output is returned: DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); DeepSeek, B2 — reasoning effort high, max_tokens 32768, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)

### DeepSeek: All (groups with both rows)

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens | Calls ended by a transport error (deadline or read timeout) | Reasoning tokens / instance | Completion tokens / instance | Billed $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 | 68 | 44.1% (30/68; 32.9–55.9%) | 50.0% (34/68; 38.4–61.6%) | 47.4% (18/38; 32.5–62.7%) | 0.0% (0/30; 0.0–11.4%) | 10.5% (4/38; 4.2–24.1%) · r→w 0 | — | 95.6% (65/68; 87.8–98.5%) | — | $0.000769 | $0.001538 | 0 | 0 | 0 | 820.24 | $0.001281 |
| DeepSeek, B2 — reasoning effort high, max_tokens 32768, temperature 0 | 68 | 52.9% (36/68; 41.2–64.3%) | 57.4% (39/68; 45.5–68.4%) | 59.4% (19/32; 42.3–74.5%) | 0.0% (0/36; 0.0–9.6%) | 9.4% (3/32; 3.2–24.2%) · r→w 0 | — | 86.8% (59/68; 76.7–92.9%) | — | $0.008190 | $0.014279 | 17 | 0 | 13371.6 | 13914.3 | $0.012018 |

Dashes and left-out instances:

- B2 does not abstain: every output is returned: DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); DeepSeek, B2 — reasoning effort high, max_tokens 32768, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)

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

| Model | Group | n | High correct | Committed correct | High only | Committed only | Difference (points) | McNemar one-sided p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM | short | 39 | 36 | 28 | 9 | 1 | +20.5 | 0.0107 |
| GLM | long | 39 | 17 | 17 | 1 | 1 | +0.0 | 0.7500 |
| GLM | all | 78 | 53 | 45 | 10 | 2 | +10.3 | 0.0193 |
| DeepSeek | short | 29 | 25 | 20 | 6 | 1 | +17.2 | 0.0625 |
| DeepSeek | long | 39 | 14 | 14 | 0 | 0 | +0.0 | 1.0000 |
| DeepSeek | all | 68 | 39 | 34 | 6 | 1 | +7.4 | 0.0625 |

## Spend

| Model | Step | Ledger charge $ | Provider billed $ |
| --- | --- | --- | --- |
| GLM | probe | $0.000002 | $0.000002 |
| GLM | representative | $0.001703 | $0.001692 |
| GLM | subset | $0.096383 | $0.092595 |
| DeepSeek | probe | $0.000026 | $0.000022 |
| DeepSeek | representative | $0.008970 | $0.007609 |
| DeepSeek | subset | $0.547921 | $0.461086 |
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
| `prereg/reasoning-high-glm-long-plan.json` | completed | yes | 1 | $0.607794 | $0.087138 | $0.084829 | $0.082159 |
| `prereg/reasoning-high-deepseek-long-plan.json` | completed | yes | 1 | $1.618136 | $0.417393 | $0.448516 | $0.377863 |
| `prereg/reasoning-high-qwen-short-plan.json` | not run (no plan) | — | — | — | — | — | — |
| `prereg/reasoning-high-glm-short-plan.json` | completed | yes | 1 | $0.333349 | $0.012461 | $0.011554 | $0.010436 |
| `prereg/reasoning-high-deepseek-short-plan.json` | started (partial) | yes | 1 | $1.609027 | $0.107332 | $0.099405 | $0.083223 |
| `prereg/reasoning-high-qwen-long-plan.json` | not run (no plan) | — | — | — | — | — | — |
