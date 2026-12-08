# Frontier models on the unchanged harness (dev)

Dev tune instances only. Exploratory: the same tune instances informed earlier choices, and there is no multiplicity correction. Counts with Wilson 95% intervals on the instance count; no test. Small models' settings: GLM reasoning effort low, max_tokens 16384, temperature 0; DeepSeek reasoning off, max_tokens 4096, temperature 0. Written by `uv run utc dev-frontier-report` from the committed plans, probe records and runs at $0.

**Report rule.** Dev tune counts with Wilson 95% intervals; no test. A sentence that one model is better than another is written only when their paired difference in final accuracy, on the instances both scored and sent, is at least 30 points: '<A> is better than <B> here: <a> against <b> correct of <n> paired dev instances, <d> points (exploratory, no test).' Otherwise: '<A> and <B>: <a> and <b> correct of <n>, <±d> points; under 30 points, no claim either way.' Sentences only for the all-instances group. Every row of a condition, frontier and small, is on the same instances: those every frontier model that ran in that condition scored and sent (a small model's row only where its committed runs cover them). A small model whose committed runs in a condition leave out a length group reads '—' for that group and for all instances, with the reason: the oracle diagnostic ran short documents with DeepSeek only, so GLM's value-pages rows for short and for all instances are '—'. A shared instance that a small model's run did not send, or that its run does not hold, is left out of that row and counted. A frontier model's other scored instances are counted and shown apart, never in the headline or a paired sentence. Every oracle row is labelled 'oracle (uses the answer key; not a system)'; every row names its reasoning setting and temperature. No holdout run.

## Settings

| Model | Id run | Endpoint | Provider | $/M in | $/M out | Reasoning | Temperature | Excluded |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol | `openai/gpt-6.2-sol` (standard) | `azure` | Azure | 2 | 10 | reasoning effort low, max_tokens 8192 | provider default temperature | — |
| Gemini 4 Neon | `google/gemini-4-neon` (standard) | `google-ai-studio/flex` | Google AI Studio | 1.5 | 7.5 | reasoning effort low, max_tokens 8192 | temperature 0 | — |

Probes:

| Model id | Variant | Status | Ok | Served by | Latency s | Reasoning tokens | Charged $ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `openai/gpt-6.2-sol` | primary | made | yes | Azure | 1.934 | 0 | $0.000076 |
| `openai/gpt-6.2-sol:batch` | primary | made | no | — | — | — | — |
| `google/gemini-4-neon` | primary | made | no | Google AI Studio | 1.332 | 22 | $0.000241 |
| `google/gemini-4-neon:batch` | primary | made | no | — | — | — | — |

## Representative tariffs

| Plan | Model | Condition | Group | Status | Calls | Stop | Length | Charged $ | List $ | Final correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `frontier-rep-bm25-gpt` | GPT 6.2 Sol | bm25_k5 | short | not run | 0 | 0 | 0 | $0.000000 | $0.000000 | — |
| `frontier-rep-bm25-gpt` | GPT 6.2 Sol | bm25_k5 | long | not run | 0 | 0 | 0 | $0.000000 | $0.000000 | — |
| `frontier-rep-bm25-gemini` | Gemini 4 Neon | bm25_k5 | short | not run | 0 | 0 | 0 | $0.000000 | $0.000000 | — |
| `frontier-rep-bm25-gemini` | Gemini 4 Neon | bm25_k5 | long | not run | 0 | 0 | 0 | $0.000000 | $0.000000 | — |
| `frontier-rep-oracle-gpt` | GPT 6.2 Sol | value_pages | short | not run | 0 | 0 | 0 | $0.000000 | $0.000000 | — |
| `frontier-rep-oracle-gpt` | GPT 6.2 Sol | value_pages | long | not run | 0 | 0 | 0 | $0.000000 | $0.000000 | — |
| `frontier-rep-oracle-gemini` | Gemini 4 Neon | value_pages | short | not run | 0 | 0 | 0 | $0.000000 | $0.000000 | — |
| `frontier-rep-oracle-gemini` | Gemini 4 Neon | value_pages | long | not run | 0 | 0 | 0 | $0.000000 | $0.000000 | — |

## Subset sizing

Not run: no subset plan is written.

## Existing retrieval (BM25 k = 5)

Shared instances: 0.

### Up to 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol, B2 | not run | — | — | — | — | — | — | — | — | — | — | — |
| Gemini 4 Neon, B2 | not run | — | — | — | — | — | — | — | — | — | — | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 | no shared instance | — | — | — | — | — | — | — | — | — | — | — |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 | no shared instance | — | — | — | — | — | — | — | — | — | — | — |

### Over 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol, B2 | not run | — | — | — | — | — | — | — | — | — | — | — |
| Gemini 4 Neon, B2 | not run | — | — | — | — | — | — | — | — | — | — | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 | no shared instance | — | — | — | — | — | — | — | — | — | — | — |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 | no shared instance | — | — | — | — | — | — | — | — | — | — | — |

### All

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol, B2 | not run | — | — | — | — | — | — | — | — | — | — | — |
| Gemini 4 Neon, B2 | not run | — | — | — | — | — | — | — | — | — | — | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 | no shared instance | — | — | — | — | — | — | — | — | — | — | — |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 | no shared instance | — | — | — | — | — | — | — | — | — | — | — |

## Oracle (value pages) — oracle (uses the answer key; not a system)

Shared instances: 0.

### Up to 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol, B2 — oracle (uses the answer key; not a system) | not run | — | — | — | — | — | — | — | — | — | — | — |
| Gemini 4 Neon, B2 — oracle (uses the answer key; not a system) | not run | — | — | — | — | — | — | — | — | — | — | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system) | — | — | — | — | — | — | — | — | — | — | — | — |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system) | no shared instance | — | — | — | — | — | — | — | — | — | — | — |

Rows with no number, and instances left out:

- GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system): the oracle diagnostic ran short documents with DeepSeek only

### Over 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol, B2 — oracle (uses the answer key; not a system) | not run | — | — | — | — | — | — | — | — | — | — | — |
| Gemini 4 Neon, B2 — oracle (uses the answer key; not a system) | not run | — | — | — | — | — | — | — | — | — | — | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system) | no shared instance | — | — | — | — | — | — | — | — | — | — | — |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system) | no shared instance | — | — | — | — | — | — | — | — | — | — | — |

### All

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Calls stopped at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT 6.2 Sol, B2 — oracle (uses the answer key; not a system) | not run | — | — | — | — | — | — | — | — | — | — | — |
| Gemini 4 Neon, B2 — oracle (uses the answer key; not a system) | not run | — | — | — | — | — | — | — | — | — | — | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system) | — | — | — | — | — | — | — | — | — | — | — | — |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system) | no shared instance | — | — | — | — | — | — | — | — | — | — | — |

Rows with no number, and instances left out:

- GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system): the oracle diagnostic ran short documents with DeepSeek only

## Headline (all instances)

**Existing retrieval (BM25 k = 5)**: 0 shared instances.

| Row | Final correct | $ / correct |
| --- | --- | --- |
| GPT 6.2 Sol, B2 | not run | — |
| Gemini 4 Neon, B2 | not run | — |
| GLM, B2 — reasoning effort low, max_tokens 16384, temperature 0 | no shared instance | — |
| DeepSeek, B2 — reasoning off, max_tokens 4096, temperature 0 | no shared instance | — |

**Oracle (value pages) — oracle (uses the answer key; not a system)**: 0 shared instances.

| Row | Final correct | $ / correct |
| --- | --- | --- |
| GPT 6.2 Sol, B2 — oracle (uses the answer key; not a system) | not run | — |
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
| `prereg/frontier-rep-bm25-gpt-plan.json` | not run | no | — | $0.466384 | — | — |
| `prereg/frontier-rep-bm25-gemini-plan.json` | not run | no | — | $0.349788 | — | — |
| `prereg/frontier-rep-oracle-gpt-plan.json` | not run | no | — | $0.482016 | — | — |
| `prereg/frontier-rep-oracle-gemini-plan.json` | not run | no | — | $0.361512 | — | — |
| `prereg/frontier-bm25-gpt-plan.json` | not run (no plan) | — | — | — | — | — |
| `prereg/frontier-bm25-gemini-plan.json` | not run (no plan) | — | — | — | — | — |
| `prereg/frontier-oracle-gpt-plan.json` | not run (no plan) | — | — | — | — | — |
| `prereg/frontier-oracle-gemini-plan.json` | not run (no plan) | — | — | — | — | — |
