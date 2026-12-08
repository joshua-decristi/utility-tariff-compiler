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

Shared instances: 0.

### Up to 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature | not run | — | — | — | — | — | — | — | — | — | — | — |
| Gemini 4 Neon, B2 — reasoning effort low, max_tokens 8192, temperature 0 | not run | — | — | — | — | — | — | — | — | — | — | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 | no shared instance | — | — | — | — | — | — | — | — | — | — | — |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 | no shared instance | — | — | — | — | — | — | — | — | — | — | — |

### Over 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature | not run | — | — | — | — | — | — | — | — | — | — | — |
| Gemini 4 Neon, B2 — reasoning effort low, max_tokens 8192, temperature 0 | not run | — | — | — | — | — | — | — | — | — | — | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 | no shared instance | — | — | — | — | — | — | — | — | — | — | — |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 | no shared instance | — | — | — | — | — | — | — | — | — | — | — |

### All

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature | not run | — | — | — | — | — | — | — | — | — | — | — |
| Gemini 4 Neon, B2 — reasoning effort low, max_tokens 8192, temperature 0 | not run | — | — | — | — | — | — | — | — | — | — | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 | no shared instance | — | — | — | — | — | — | — | — | — | — | — |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 | no shared instance | — | — | — | — | — | — | — | — | — | — | — |

## Oracle (value pages) — oracle (uses the answer key; not a system)

Shared instances: 0.

### Up to 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature — oracle (uses the answer key; not a system) | not run | — | — | — | — | — | — | — | — | — | — | — |
| Gemini 4 Neon, B2 — oracle (uses the answer key; not a system) | not run | — | — | — | — | — | — | — | — | — | — | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system) | — | — | — | — | — | — | — | — | — | — | — | — |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system) | no shared instance | — | — | — | — | — | — | — | — | — | — | — |

Rows with no number, and instances left out:

- GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system): the oracle diagnostic ran short documents with DeepSeek only

### Over 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature — oracle (uses the answer key; not a system) | not run | — | — | — | — | — | — | — | — | — | — | — |
| Gemini 4 Neon, B2 — oracle (uses the answer key; not a system) | not run | — | — | — | — | — | — | — | — | — | — | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system) | no shared instance | — | — | — | — | — | — | — | — | — | — | — |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system) | no shared instance | — | — | — | — | — | — | — | — | — | — | — |

### All

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature — oracle (uses the answer key; not a system) | not run | — | — | — | — | — | — | — | — | — | — | — |
| Gemini 4 Neon, B2 — oracle (uses the answer key; not a system) | not run | — | — | — | — | — | — | — | — | — | — | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system) | — | — | — | — | — | — | — | — | — | — | — | — |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system) | no shared instance | — | — | — | — | — | — | — | — | — | — | — |

Rows with no number, and instances left out:

- GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system): the oracle diagnostic ran short documents with DeepSeek only

## Headline (all instances)

**Existing retrieval (BM25 k = 5)**: 0 shared instances.

| Row | Final correct | $ / correct |
| --- | --- | --- |
| GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature | not run | — |
| Gemini 4 Neon, B2 — reasoning effort low, max_tokens 8192, temperature 0 | not run | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 | no shared instance | — |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 | no shared instance | — |

**Oracle (value pages) — oracle (uses the answer key; not a system)**: 0 shared instances.

| Row | Final correct | $ / correct |
| --- | --- | --- |
| GPT 6.2 Sol, B2 — reasoning effort low, max_tokens 8192, provider default temperature — oracle (uses the answer key; not a system) | not run | — |
| Gemini 4 Neon, B2 — oracle (uses the answer key; not a system) | not run | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system) | — | — |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system) | no shared instance | — |

## Paired

**Existing retrieval (BM25 k = 5)**

| A | B | n | A correct | B correct | A only | B only | Difference (points) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol | GLM | not run | — | — | — | — | — |
| GPT 6.2 Sol | DeepSeek | not run | — | — | — | — | — |
| Gemini 4 Neon | GLM | not run | — | — | — | — | — |
| Gemini 4 Neon | DeepSeek | not run | — | — | — | — | — |
| GPT 6.2 Sol | Gemini 4 Neon | not run | — | — | — | — | — |

**Oracle (value pages) — oracle (uses the answer key; not a system)**

| A | B | n | A correct | B correct | A only | B only | Difference (points) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol | GLM | the oracle diagnostic ran short documents with DeepSeek only | — | — | — | — | — |
| GPT 6.2 Sol | DeepSeek | not run | — | — | — | — | — |
| Gemini 4 Neon | GLM | the oracle diagnostic ran short documents with DeepSeek only | — | — | — | — | — |
| Gemini 4 Neon | DeepSeek | not run | — | — | — | — | — |
| GPT 6.2 Sol | Gemini 4 Neon | not run | — | — | — | — | — |

## Runs

| Plan | Status | Scored | Cached jobs | Worst case $ | Sized $ | Charged $ |
| --- | --- | --- | --- | --- | --- | --- |
| `prereg/frontier-rep-bm25-gpt-plan.json` | completed | yes | 0 | $0.466384 | — | $0.034895 |
| `prereg/frontier-rep-bm25-gemini-plan.json` | completed | yes | 0 | $0.699576 | — | $0.085119 |
| `prereg/frontier-rep-oracle-gpt-plan.json` | completed | yes | 0 | $0.482016 | — | $0.039667 |
| `prereg/frontier-rep-oracle-gemini-plan.json` | completed | yes | 0 | $0.723024 | — | $0.100851 |
| `prereg/frontier-bm25-gpt-plan.json` | not run | no | — | $5.997050 | $0.602381 | — |
| `prereg/frontier-bm25-gemini-plan.json` | not run | no | — | $8.376108 | $1.407523 | — |
| `prereg/frontier-oracle-gpt-plan.json` | not run | no | — | $5.785335 | $0.687825 | — |
| `prereg/frontier-oracle-gemini-plan.json` | not run (no plan) | — | — | — | — | — |
