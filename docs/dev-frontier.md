# Frontier models on the unchanged harness (dev)

Dev tune instances only. Exploratory: the same tune instances informed earlier choices, and there is no multiplicity correction. Counts with Wilson 95% intervals on the instance count; no test. Small models' settings: GLM reasoning effort low, max_tokens 16384, temperature 0; DeepSeek reasoning off, max_tokens 4096, temperature 0. Written by `uv run utc dev-frontier-report` from the committed plans, probe records and runs at $0.

**Report rule.** Dev tune counts with Wilson 95% intervals; no test. A sentence that one model is better than another is written only when their paired difference in final accuracy, on the instances both scored and sent, is at least 30 points: '<A> is better than <B> here: <a> against <b> correct of <n> paired dev instances, <d> points (exploratory, no test).' Otherwise: '<A> and <B>: <a> and <b> correct of <n>, <±d> points; under 30 points, no claim either way.' Sentences only for the all-instances group. Every row of a condition, frontier and small, is on the same instances: those every frontier model that ran in that condition scored and sent (a small model's row only where its committed runs cover them). A small model whose committed runs in a condition leave out a length group reads '—' for that group and for all instances, with the reason: the oracle diagnostic ran short documents with DeepSeek only, so GLM's value-pages rows for short and for all instances are '—'. A shared instance that a small model's run did not send, or that its run does not hold, is left out of that row and counted. A frontier model's other scored instances are counted and shown apart, never in the headline or a paired sentence. Every oracle row is labelled 'oracle (uses the answer key; not a system)'; every row names its reasoning setting and temperature. No holdout run.

## Settings

| Model | Id run | Endpoint | Provider | $/M in | $/M out | Reasoning | Temperature | Excluded |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol | `openai/gpt-6.2-sol` | `azure` | Azure | 2.5 | 10 | reasoning effort low, max_tokens 8192 | provider default temperature | — |
| Gemini 4 Neon | `google/gemini-4-neon` | `google-ai-studio` | Google AI Studio | 3 | 15 | reasoning effort low, max_tokens 8192 | temperature 0 | — |

Probes:

| Model id | Variant | Status | Ok | Served by | Latency s | Reasoning tokens | Charged $ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `openai/gpt-6.2-sol` | primary | made | yes | Azure | 1.934 | 0 | $0.000076 |
| `google/gemini-4-neon` | primary | made | no | Google AI Studio | 3.219 | 20 | $0.000453 |

## Representative tariffs

| Plan | Model | Condition | Group | Status | Calls | Stop | Length | Charged $ | List $ | Final correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `frontier-rep-bm25-gpt` | GPT 6.2 Sol | bm25_k5 | short | completed | 1 | 1 | 0 | $0.010446 | $0.012103 | 1/1 |
| `frontier-rep-bm25-gpt` | GPT 6.2 Sol | bm25_k5 | long | completed | 1 | 1 | 0 | $0.024449 | $0.024450 | 0/1 |
| `frontier-rep-bm25-gemini` | Gemini 4 Neon | bm25_k5 | short | completed | 1 | 1 | 0 | $0.028713 | $0.028713 | 1/1 |
| `frontier-rep-bm25-gemini` | Gemini 4 Neon | bm25_k5 | long | completed | 1 | 1 | 0 | $0.056406 | $0.056406 | 0/1 |
| `frontier-rep-oracle-gpt` | GPT 6.2 Sol | value_pages | short | completed | 1 | 1 | 0 | $0.008438 | $0.009593 | 1/1 |
| `frontier-rep-oracle-gpt` | GPT 6.2 Sol | value_pages | long | completed | 1 | 1 | 0 | $0.031229 | $0.034963 | 0/1 |
| `frontier-rep-oracle-gemini` | Gemini 4 Neon | value_pages | short | completed | 1 | 1 | 0 | $0.024975 | $0.024975 | 1/1 |
| `frontier-rep-oracle-gemini` | Gemini 4 Neon | value_pages | long | completed | 1 | 1 | 0 | $0.075876 | $0.075876 | 0/1 |

## Subset sizing

- Available: $2.732152 (probes $0.000771, representative $0.267078); margin 1.5.
- Output-cap rule: {"openai/gpt-6.2-sol": "not_fired", "google/gemini-4-neon": "not_fired"}.
- Left out after the representative runs: {}; jobs with a call refused by its own cap: 0.
- Anecdotal: no.

| Model | Condition | Short job $ | Long job $ | Chosen N |
| --- | --- | --- | --- | --- |
| GPT 6.2 Sol | bm25_k5 | $0.012103 | $0.024450 | 24 |
| GPT 6.2 Sol | value_pages | $0.009593 | $0.034963 | 24 |
| Gemini 4 Neon | bm25_k5 | $0.028713 | $0.056406 | 24 |
| Gemini 4 Neon | value_pages | $0.024975 | $0.075876 | — |

| Set (cells dropped) | N |
| --- | --- |
| every cell | 14 |
| Gemini 4 Neon value_pages | 24 |
| Gemini 4 Neon value_pages; GPT 6.2 Sol value_pages | 32 |

Sequence: `frontier-bm25-gpt` ($0.602381), `frontier-bm25-gemini` ($1.407523), `frontier-oracle-gpt` ($0.687825).

## Existing retrieval (BM25 k = 5)

Shared instances: 24.

### Up to 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature | 15 | 100.0% (15/15; 79.6–100.0%) | 100.0% (15/15; 79.6–100.0%) | — | 0.0% (0/15; 0.0–20.4%) | — | — | 100.0% (15/15; 79.6–100.0%) | — | $0.015605 | $0.015605 | 0 |
| Gemini 4 Neon, B2 — reasoning effort low, max_tokens 8192, temperature 0 | 15 | 100.0% (15/15; 79.6–100.0%) | 100.0% (15/15; 79.6–100.0%) | — | 0.0% (0/15; 0.0–20.4%) | — | — | 100.0% (15/15; 79.6–100.0%) | — | $0.036908 | $0.036908 | 0 |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 | 15 | 60.0% (9/15; 35.7–80.2%) | 73.3% (11/15; 48.0–89.1%) | 50.0% (3/6; 18.8–81.2%) | 0.0% (0/9; 0.0–29.9%) | 33.3% (2/6; 9.7–70.0%) · r→w 0 | — | 100.0% (15/15; 79.6–100.0%) | — | $0.000238 | $0.000324 | 0 |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 | 15 | 73.3% (11/15; 48.0–89.1%) | 80.0% (12/15; 54.8–93.0%) | 50.0% (2/4; 15.0–85.0%) | 0.0% (0/11; 0.0–25.9%) | 25.0% (1/4; 4.6–69.9%) · r→w 0 | — | 100.0% (15/15; 79.6–100.0%) | — | $0.000628 | $0.000785 | 0 |

Dashes and left-out instances:

- no wrong first output: GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature (Error detection, Correction); Gemini 4 Neon, B2 — reasoning effort low, max_tokens 8192, temperature 0 (Error detection, Correction)
- B2 does not abstain: every output is returned: GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); Gemini 4 Neon, B2 — reasoning effort low, max_tokens 8192, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)

### Over 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature | 9 | 22.2% (2/9; 6.3–54.7%) | 22.2% (2/9; 6.3–54.7%) | 57.1% (4/7; 25.0–84.2%) | 0.0% (0/2; 0.0–65.8%) | 0.0% (0/7; 0.0–35.4%) · r→w 0 | — | 55.6% (5/9; 26.7–81.1%) | — | $0.024737 | $0.111319 | 0 |
| Gemini 4 Neon, B2 — reasoning effort low, max_tokens 8192, temperature 0 | 9 | 22.2% (2/9; 6.3–54.7%) | 22.2% (2/9; 6.3–54.7%) | 57.1% (4/7; 25.0–84.2%) | 0.0% (0/2; 0.0–65.8%) | 0.0% (0/7; 0.0–35.4%) · r→w 0 | — | 55.6% (5/9; 26.7–81.1%) | — | $0.057323 | $0.257955 | 0 |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 | 9 | 33.3% (3/9; 12.1–64.6%) | 33.3% (3/9; 12.1–64.6%) | 66.7% (4/6; 30.0–90.3%) | 0.0% (0/3; 0.0–56.1%) | 0.0% (0/6; 0.0–39.0%) · r→w 0 | — | 77.8% (7/9; 45.3–93.7%) | — | $0.000365 | $0.001094 | 0 |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 | 9 | 22.2% (2/9; 6.3–54.7%) | 22.2% (2/9; 6.3–54.7%) | 71.4% (5/7; 35.9–91.8%) | 0.0% (0/2; 0.0–65.8%) | 0.0% (0/7; 0.0–35.4%) · r→w 0 | — | 88.9% (8/9; 56.5–98.0%) | — | $0.000932 | $0.004193 | 0 |

Dashes and left-out instances:

- B2 does not abstain: every output is returned: GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); Gemini 4 Neon, B2 — reasoning effort low, max_tokens 8192, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)

### All

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature | 24 | 70.8% (17/24; 50.8–85.1%) | 70.8% (17/24; 50.8–85.1%) | 57.1% (4/7; 25.0–84.2%) | 0.0% (0/17; 0.0–18.4%) | 0.0% (0/7; 0.0–35.4%) · r→w 0 | — | 83.3% (20/24; 64.1–93.3%) | — | $0.019030 | $0.026866 | 0 |
| Gemini 4 Neon, B2 — reasoning effort low, max_tokens 8192, temperature 0 | 24 | 70.8% (17/24; 50.8–85.1%) | 70.8% (17/24; 50.8–85.1%) | 57.1% (4/7; 25.0–84.2%) | 0.0% (0/17; 0.0–18.4%) | 0.0% (0/7; 0.0–35.4%) · r→w 0 | — | 83.3% (20/24; 64.1–93.3%) | — | $0.044564 | $0.062913 | 0 |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 | 24 | 50.0% (12/24; 31.4–68.6%) | 58.3% (14/24; 38.8–75.5%) | 58.3% (7/12; 32.0–80.7%) | 0.0% (0/12; 0.0–24.2%) | 16.7% (2/12; 4.7–44.8%) · r→w 0 | — | 91.7% (22/24; 74.2–97.7%) | — | $0.000286 | $0.000489 | 0 |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 | 24 | 54.2% (13/24; 35.1–72.1%) | 58.3% (14/24; 38.8–75.5%) | 63.6% (7/11; 35.4–84.8%) | 0.0% (0/13; 0.0–22.8%) | 9.1% (1/11; 1.6–37.7%) · r→w 0 | — | 95.8% (23/24; 79.8–99.3%) | — | $0.000742 | $0.001272 | 0 |

Dashes and left-out instances:

- B2 does not abstain: every output is returned: GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); Gemini 4 Neon, B2 — reasoning effort low, max_tokens 8192, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)

Outside the shared instances: GPT 6.2 Sol scored 0 more (0 correct).

Outside the shared instances: Gemini 4 Neon scored 0 more (0 correct).

## Oracle (value pages) — oracle (uses the answer key; not a system)

Shared instances: 24.

### Up to 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature — oracle (uses the answer key; not a system) | 15 | 100.0% (15/15; 79.6–100.0%) | 100.0% (15/15; 79.6–100.0%) | — | 0.0% (0/15; 0.0–20.4%) | — | — | 100.0% (15/15; 79.6–100.0%) | — | $0.012850 | $0.012850 | 0 |
| Gemini 4 Neon, B2 — oracle (uses the answer key; not a system) | not run | — | — | — | — | — | — | — | — | — | — | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system) | — | — | — | — | — | — | — | — | — | — | — | — |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system) | 15 | 73.3% (11/15; 48.0–89.1%) | 80.0% (12/15; 54.8–93.0%) | 50.0% (2/4; 15.0–85.0%) | 0.0% (0/11; 0.0–25.9%) | 25.0% (1/4; 4.6–69.9%) · r→w 0 | — | 100.0% (15/15; 79.6–100.0%) | — | $0.000541 | $0.000677 | 0 |

Dashes and left-out instances:

- no wrong first output: GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature — oracle (uses the answer key; not a system) (Error detection, Correction)
- B2 does not abstain: every output is returned: GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature — oracle (uses the answer key; not a system) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)

Rows with no number, and instances left out:

- GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system): the oracle diagnostic ran short documents with DeepSeek only

### Over 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature — oracle (uses the answer key; not a system) | 9 | 22.2% (2/9; 6.3–54.7%) | 22.2% (2/9; 6.3–54.7%) | 0.0% (0/7; 0.0–35.4%) | 0.0% (0/2; 0.0–65.8%) | 0.0% (0/7; 0.0–35.4%) · r→w 0 | — | 100.0% (9/9; 70.1–100.0%) | — | $0.019111 | $0.086000 | 0 |
| Gemini 4 Neon, B2 — oracle (uses the answer key; not a system) | not run | — | — | — | — | — | — | — | — | — | — | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system) | 9 | 33.3% (3/9; 12.1–64.6%) | 33.3% (3/9; 12.1–64.6%) | 16.7% (1/6; 3.0–56.4%) | 0.0% (0/3; 0.0–56.1%) | 0.0% (0/6; 0.0–39.0%) · r→w 0 | — | 100.0% (9/9; 70.1–100.0%) | — | $0.000262 | $0.000787 | 0 |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system) | 9 | 22.2% (2/9; 6.3–54.7%) | 22.2% (2/9; 6.3–54.7%) | 28.6% (2/7; 8.2–64.1%) | 0.0% (0/2; 0.0–65.8%) | 0.0% (0/7; 0.0–35.4%) · r→w 0 | — | 100.0% (9/9; 70.1–100.0%) | — | $0.000783 | $0.003524 | 0 |

Dashes and left-out instances:

- B2 does not abstain: every output is returned: GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature — oracle (uses the answer key; not a system) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)

### All

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature — oracle (uses the answer key; not a system) | 24 | 70.8% (17/24; 50.8–85.1%) | 70.8% (17/24; 50.8–85.1%) | 0.0% (0/7; 0.0–35.4%) | 0.0% (0/17; 0.0–18.4%) | 0.0% (0/7; 0.0–35.4%) · r→w 0 | — | 100.0% (24/24; 86.2–100.0%) | — | $0.015198 | $0.021456 | 0 |
| Gemini 4 Neon, B2 — oracle (uses the answer key; not a system) | not run | — | — | — | — | — | — | — | — | — | — | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system) | — | — | — | — | — | — | — | — | — | — | — | — |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system) | 24 | 54.2% (13/24; 35.1–72.1%) | 58.3% (14/24; 38.8–75.5%) | 36.4% (4/11; 15.2–64.6%) | 0.0% (0/13; 0.0–22.8%) | 9.1% (1/11; 1.6–37.7%) · r→w 0 | — | 100.0% (24/24; 86.2–100.0%) | — | $0.000632 | $0.001084 | 0 |

Dashes and left-out instances:

- B2 does not abstain: every output is returned: GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature — oracle (uses the answer key; not a system) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)

Rows with no number, and instances left out:

- GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system): the oracle diagnostic ran short documents with DeepSeek only

Outside the shared instances: GPT 6.2 Sol scored 0 more (0 correct).

## Headline (all instances)

**Existing retrieval (BM25 k = 5)**: 24 shared instances.

| Row | Final correct | $ / correct |
| --- | --- | --- |
| GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature | 70.8% (17/24; 50.8–85.1%) | $0.026866 |
| Gemini 4 Neon, B2 — reasoning effort low, max_tokens 8192, temperature 0 | 70.8% (17/24; 50.8–85.1%) | $0.062913 |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 | 58.3% (14/24; 38.8–75.5%) | $0.000489 |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 | 58.3% (14/24; 38.8–75.5%) | $0.001272 |

**Oracle (value pages) — oracle (uses the answer key; not a system)**: 24 shared instances.

| Row | Final correct | $ / correct |
| --- | --- | --- |
| GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature — oracle (uses the answer key; not a system) | 70.8% (17/24; 50.8–85.1%) | $0.021456 |
| Gemini 4 Neon, B2 — oracle (uses the answer key; not a system) | not run | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system) | — | — |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system) | 58.3% (14/24; 38.8–75.5%) | $0.001084 |

## Paired

**Existing retrieval (BM25 k = 5)**

| A | B | n | A correct | B correct | A only | B only | Difference (points) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol | GLM | 24 | 17 | 14 | 4 | 1 | +12.5 |
| GPT 6.2 Sol | DeepSeek | 24 | 17 | 14 | 3 | 0 | +12.5 |
| Gemini 4 Neon | GLM | 24 | 17 | 14 | 4 | 1 | +12.5 |
| Gemini 4 Neon | DeepSeek | 24 | 17 | 14 | 3 | 0 | +12.5 |
| GPT 6.2 Sol | Gemini 4 Neon | 24 | 17 | 17 | 0 | 0 | +0.0 |

- GPT 6.2 Sol and GLM: 17 and 14 correct of 24, +12.5 points; under 30 points, no claim either way.
- GPT 6.2 Sol and DeepSeek: 17 and 14 correct of 24, +12.5 points; under 30 points, no claim either way.
- Gemini 4 Neon and GLM: 17 and 14 correct of 24, +12.5 points; under 30 points, no claim either way.
- Gemini 4 Neon and DeepSeek: 17 and 14 correct of 24, +12.5 points; under 30 points, no claim either way.
- GPT 6.2 Sol and Gemini 4 Neon: 17 and 17 correct of 24, +0.0 points; under 30 points, no claim either way.

**Oracle (value pages) — oracle (uses the answer key; not a system)**

| A | B | n | A correct | B correct | A only | B only | Difference (points) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol | GLM | the oracle diagnostic ran short documents with DeepSeek only | — | — | — | — | — |
| GPT 6.2 Sol | DeepSeek | 24 | 17 | 14 | 3 | 0 | +12.5 |
| Gemini 4 Neon | GLM | the oracle diagnostic ran short documents with DeepSeek only | — | — | — | — | — |
| Gemini 4 Neon | DeepSeek | not run | — | — | — | — | — |
| GPT 6.2 Sol | Gemini 4 Neon | not run | — | — | — | — | — |

- GPT 6.2 Sol and DeepSeek: 17 and 14 correct of 24, +12.5 points; under 30 points, no claim either way.

## Runs

| Plan | Status | Scored | Cached jobs | Worst case $ | Sized $ | Charged $ |
| --- | --- | --- | --- | --- | --- | --- |
| `prereg/frontier-rep-bm25-gpt-plan.json` | completed | yes | 0 | $0.466384 | — | $0.034895 |
| `prereg/frontier-rep-bm25-gemini-plan.json` | completed | yes | 0 | $0.699576 | — | $0.085119 |
| `prereg/frontier-rep-oracle-gpt-plan.json` | completed | yes | 0 | $0.482016 | — | $0.039667 |
| `prereg/frontier-rep-oracle-gemini-plan.json` | completed | yes | 0 | $0.723024 | — | $0.100851 |
| `prereg/frontier-bm25-gpt-plan.json` | completed | yes | 2 | $5.997050 | $0.602381 | $0.420165 |
| `prereg/frontier-bm25-gemini-plan.json` | completed | yes | 2 | $8.376108 | $1.407523 | $0.984411 |
| `prereg/frontier-oracle-gpt-plan.json` | completed | yes | 4 | $5.785335 | $0.687825 | $0.279788 |
| `prereg/frontier-oracle-gemini-plan.json` | not run (no plan) | — | — | — | — | — |
