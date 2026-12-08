# Why long documents fail (dev)

Dev tune instances only; exploratory: the same instances informed earlier choices, and there is no multiplicity correction. Rates carry Wilson 95% intervals on instance counts, or on output counts where errors are pooled (not clustered by instance). Oracle rows use the answer key and are not a system: oracle (uses the answer key; not a system). Reason codes and program components are re-derived from the cached replies with the scorer's own loop and checked against the committed statuses. A sibling match (the output equals another bench instance's program from the same document, within the diff's materiality, no bill run) is a lower bound. Written by `uv run utc dev-long-failures` from the committed runs at $0.

## Reading rules (stated before the report was run)

1. Never-solved: a long instance that no arm on this page solved. Errors: the wrong final outputs of the re-scored arms on never-solved instances, pooled, one per arm and instance. A reason code accounts for an error when it is the error's primary code; a component accounts for an error when it is the only component that differs; the sibling schedule accounts for an error when the output matches another instance's program from the same document.
2. (a) If at least 70% of never-solved instances have an ambiguous answer-key region (the GT-R filter's union fallback), the long answer key should be audited before the scoped workers target long documents.
3. (b) Otherwise, if one reason code, one component or the sibling schedule accounts for at least 50% of the errors, it is named as the scoped workers' first target on long documents.
4. (c) Otherwise the failures are spread, and the three that account for the most errors are named.
5. Ties go to the sibling schedule, then reason codes from most to least specific (the breakdown's primary order), then components in program order (energy, time-of-use demand, flat demand, fixed, minimum). If no instance is never-solved, no rule applies.

## Population

Source: `prereg/oracle-value-pages-long-glm-plan.json`. Instances 39 (22 ambiguous answer-key region, 17 clear), 7 documents, 5 utilities; holdout instances withheld: 0.

## Arms

| Arm | n | Correct | Ambiguous | Clear | Not sent | Disagreements |
| --- | --- | --- | --- | --- | --- | --- |
| GLM, whole document, B2 — reasoning effort low, max_tokens 16384, temperature 0 | 39 | 43.6% (17/39; 29.3–59.0%) | 45.5% (10/22; 26.9–65.3%) | 41.2% (7/17; 21.6–64.0%) | 0 | 0 |
| GLM, whole document, B2 — reasoning effort high, max_tokens 32768, temperature 0 | 39 | 43.6% (17/39; 29.3–59.0%) | 45.5% (10/22; 26.9–65.3%) | 41.2% (7/17; 21.6–64.0%) | 0 | 0 |
| GLM, BM25 k = 3, B2 — reasoning effort low, max_tokens 16384, temperature 0 | 39 | 33.3% (13/39; 20.6–49.0%) | 40.9% (9/22; 23.3–61.3%) | 23.5% (4/17; 9.6–47.3%) | 0 | 0 |
| GLM, BM25 k = 5, B2 — reasoning effort low, max_tokens 16384, temperature 0 | 39 | 35.9% (14/39; 22.7–51.6%) | 40.9% (9/22; 23.3–61.3%) | 29.4% (5/17; 13.3–53.1%) | 0 | 0 |
| GLM, BM25 k = 10, B2 — reasoning effort low, max_tokens 16384, temperature 0 | 39 | 35.9% (14/39; 22.7–51.6%) | 40.9% (9/22; 23.3–61.3%) | 29.4% (5/17; 13.3–53.1%) | 0 | 0 |
| DeepSeek, BM25 k = 5, B2 — reasoning off, max_tokens 4096, temperature 0 | 39 | 35.9% (14/39; 22.7–51.6%) | 36.4% (8/22; 19.7–57.0%) | 35.3% (6/17; 17.3–58.7%) | 0 | 0 |
| DeepSeek, BM25 k = 5, B2 — reasoning effort high, max_tokens 32768, temperature 0 | 39 | 35.9% (14/39; 22.7–51.6%) | 36.4% (8/22; 19.7–57.0%) | 35.3% (6/17; 17.3–58.7%) | 0 | 0 |
| GPT 6.2 Sol, BM25 k = 5, B2 — reasoning effort low, max_tokens 8192, provider default temperature | 9 | 22.2% (2/9; 6.3–54.7%) | 0.0% (0/4; 0.0–49.0%) | 40.0% (2/5; 11.8–76.9%) | 0 | 0 |
| Gemini 4 Neon, BM25 k = 5, B2 — reasoning effort low, max_tokens 8192, temperature 0 | 9 | 22.2% (2/9; 6.3–54.7%) | 0.0% (0/4; 0.0–49.0%) | 40.0% (2/5; 11.8–76.9%) | 0 | 0 |
| GLM, value pages, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system) | 39 | 41.0% (16/39; 27.1–56.6%) | 45.5% (10/22; 26.9–65.3%) | 35.3% (6/17; 17.3–58.7%) | 0 | 0 |
| DeepSeek, value pages, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system) | 39 | 41.0% (16/39; 27.1–56.6%) | 45.5% (10/22; 26.9–65.3%) | 35.3% (6/17; 17.3–58.7%) | 0 | 0 |
| GLM, region, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system) | 39 | 38.5% (15/39; 24.9–54.1%) | 40.9% (9/22; 23.3–61.3%) | 35.3% (6/17; 17.3–58.7%) | 0 | 0 |
| DeepSeek, region, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system) | 39 | 41.0% (16/39; 27.1–56.6%) | 45.5% (10/22; 26.9–65.3%) | 35.3% (6/17; 17.3–58.7%) | 0 | 0 |
| GPT 6.2 Sol, value pages, B2 — reasoning effort low, max_tokens 8192, provider default temperature — oracle (uses the answer key; not a system) | 9 | 22.2% (2/9; 6.3–54.7%) | 0.0% (0/4; 0.0–49.0%) | 40.0% (2/5; 11.8–76.9%) | 0 | 0 |
| Gemini 4 Neon, value pages, B2 — reasoning effort low, max_tokens 8192, temperature 0 — oracle (uses the answer key; not a system) | 1 | 0.0% (0/1; 0.0–79.3%) | 0.0% (0/1; 0.0–79.3%) | — | 0 | 0 |
| Agent DeepSeek, prompt v0 — reasoning off, max_tokens 4096, temperature 0 | 39 | 25.6% (10/39; 14.6–41.1%) | 36.4% (8/22; 19.7–57.0%) | 11.8% (2/17; 3.3–34.3%) | 0 | 0 |
| Agent DeepSeek, prompt v1 — reasoning off, max_tokens 4096, temperature 0 | 24 | 41.7% (10/24; 24.5–61.2%) | 47.1% (8/17; 26.2–69.0%) | 28.6% (2/7; 8.2–64.1%) | 0 | 0 |
| Workers DeepSeek — reasoning off, max_tokens 4096, temperature 0 | 39 | 35.9% (14/39; 22.7–51.6%) | 36.4% (8/22; 19.7–57.0%) | 35.3% (6/17; 17.3–58.7%) | 0 | 0 |
| Code Mode DeepSeek — reasoning off, max_tokens 4096, temperature 0 | 39 | 23.1% (9/39; 12.6–38.3%) | 36.4% (8/22; 19.7–57.0%) | 5.9% (1/17; 1.0–27.0%) | 0 | 0 |

Sources (priority order):

- GLM, whole document, B2 — reasoning effort low, max_tokens 16384, temperature 0: `runs/long-dev`
- GLM, whole document, B2 — reasoning effort high, max_tokens 32768, temperature 0: `runs/reasoning-high-glm-long`, `runs/reasoning-high-rep-glm-long`
- GLM, BM25 k = 3, B2 — reasoning effort low, max_tokens 16384, temperature 0: `runs/retrieval-k3`
- GLM, BM25 k = 5, B2 — reasoning effort low, max_tokens 16384, temperature 0: `runs/retrieval-default`, `runs/retrieval-k5`
- GLM, BM25 k = 10, B2 — reasoning effort low, max_tokens 16384, temperature 0: `runs/retrieval-k10`
- DeepSeek, BM25 k = 5, B2 — reasoning off, max_tokens 4096, temperature 0: `runs/retrieval-default`
- DeepSeek, BM25 k = 5, B2 — reasoning effort high, max_tokens 32768, temperature 0: `runs/reasoning-high-deepseek-long`, `runs/reasoning-high-rep-deepseek-long`
- GPT 6.2 Sol, BM25 k = 5, B2 — reasoning effort low, max_tokens 8192, provider default temperature: `runs/frontier-bm25-gpt`, `runs/frontier-rep-bm25-gpt`
- Gemini 4 Neon, BM25 k = 5, B2 — reasoning effort low, max_tokens 8192, temperature 0: `runs/frontier-bm25-gemini`, `runs/frontier-rep-bm25-gemini`
- GLM, value pages, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system): `runs/oracle-value-pages-long-glm`
- DeepSeek, value pages, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system): `runs/oracle-value-pages-long-deepseek`
- GLM, region, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system): `runs/oracle-region-long-glm`
- DeepSeek, region, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system): `runs/oracle-region-long-deepseek`
- GPT 6.2 Sol, value pages, B2 — reasoning effort low, max_tokens 8192, provider default temperature — oracle (uses the answer key; not a system): `runs/frontier-oracle-gpt`, `runs/frontier-rep-oracle-gpt`
- Gemini 4 Neon, value pages, B2 — reasoning effort low, max_tokens 8192, temperature 0 — oracle (uses the answer key; not a system): `runs/frontier-rep-oracle-gemini`
- Agent DeepSeek, prompt v0 — reasoning off, max_tokens 4096, temperature 0: `runs/agent-tune-v0`
- Agent DeepSeek, prompt v1 — reasoning off, max_tokens 4096, temperature 0: `runs/agent-tune-v1`
- Workers DeepSeek — reasoning off, max_tokens 4096, temperature 0: `runs/workers-tune`
- Code Mode DeepSeek — reasoning off, max_tokens 4096, temperature 0: `runs/code-mode-tune`

## Which instances any arm solves

Arms with a row per instance: 14 to 19; instances no arm scored: 0.

| Arms correct | Instances |
| --- | --- |
| 0 | 19 |
| 1 | 3 |
| 2 | 1 |
| 4 | 1 |
| 7 | 1 |
| 9 | 1 |
| 11 | 1 |
| 14 | 1 |
| 15 | 11 |

| Category | All | Ambiguous | Clear |
| --- | --- | --- | --- |
| none | 48.7% (19/39; 33.9–63.8%) | 45.5% (10/22; 26.9–65.3%) | 52.9% (9/17; 31.0–73.8%) |
| one | 7.7% (3/39; 2.7–20.3%) | 4.5% (1/22; 0.8–21.8%) | 11.8% (2/17; 3.3–34.3%) |
| several | 20.5% (8/39; 10.8–35.5%) | 13.6% (3/22; 4.7–33.3%) | 29.4% (5/17; 13.3–53.1%) |
| all | 23.1% (9/39; 12.6–38.3%) | 36.4% (8/22; 19.7–57.0%) | 5.9% (1/17; 1.0–27.0%) |

## Errors by arm

| Arm | Wrong | Primary code | Component | Sibling match | Compile-failed reasons |
| --- | --- | --- | --- | --- | --- |
| GLM, whole document, B2 — reasoning effort low, max_tokens 16384, temperature 0 | 22 | convention_mismatch 1; wrong_season 4; wrong_period 5; wrong_value 12 | energy 17; fixed_monthly 1; several 4 | 0/22 | — |
| GLM, whole document, B2 — reasoning effort high, max_tokens 32768, temperature 0 | 22 | convention_mismatch 1; wrong_season 3; wrong_period 5; wrong_value 13 | energy 19; several 3 | 0/22 | — |
| GLM, BM25 k = 3, B2 — reasoning effort low, max_tokens 16384, temperature 0 | 26 | compile_failed 3; missing_component 8; wrong_season 1; wrong_period 10; wrong_value 4 | energy 10; several 13; no_program 3 | 0/23 | parse:v0_invalid 3 |
| GLM, BM25 k = 5, B2 — reasoning effort low, max_tokens 16384, temperature 0 | 25 | compile_failed 4; missing_component 3; wrong_season 4; wrong_period 7; wrong_value 7 | energy 16; several 5; no_program 4 | 0/21 | parse:v0_invalid 3; unscorable:projection 1 |
| GLM, BM25 k = 10, B2 — reasoning effort low, max_tokens 16384, temperature 0 | 25 | missing_component 3; wrong_season 5; wrong_period 5; wrong_value 12 | energy 19; fixed_monthly 3; several 3 | 2/25 | — |
| DeepSeek, BM25 k = 5, B2 — reasoning off, max_tokens 4096, temperature 0 | 25 | compile_failed 3; wrong_season 4; wrong_period 8; wrong_tier 4; wrong_value 6 | energy 17; several 5; no_program 3 | 0/22 | parse:v0_invalid 2; unscorable:projection 1 |
| DeepSeek, BM25 k = 5, B2 — reasoning effort high, max_tokens 32768, temperature 0 | 25 | compile_failed 7; missing_component 1; convention_mismatch 1; wrong_season 3; wrong_period 9; wrong_value 4 | energy 16; several 2; no_program 7 | 0/18 | parse:truncated 7 |
| GPT 6.2 Sol, BM25 k = 5, B2 — reasoning effort low, max_tokens 8192, provider default temperature | 7 | compile_failed 4; convention_mismatch 1; wrong_value 2 | energy 3; no_program 4 | 0/3 | parse:v0_invalid 4 |
| Gemini 4 Neon, BM25 k = 5, B2 — reasoning effort low, max_tokens 8192, temperature 0 | 7 | compile_failed 4; convention_mismatch 1; wrong_value 2 | energy 3; no_program 4 | 0/3 | parse:v0_invalid 4 |
| GLM, value pages, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system) | 23 | wrong_season 4; wrong_period 7; wrong_value 12 | energy 19; several 4 | 0/23 | — |
| DeepSeek, value pages, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system) | 23 | compile_failed 1; wrong_season 5; wrong_period 7; wrong_value 10 | energy 19; several 3; no_program 1 | 0/22 | unscorable:projection 1 |
| GLM, region, B2 — reasoning effort low, max_tokens 16384, temperature 0 — oracle (uses the answer key; not a system) | 24 | wrong_season 4; wrong_period 4; wrong_value 16 | energy 20; several 4 | 0/24 | — |
| DeepSeek, region, B2 — reasoning off, max_tokens 4096, temperature 0 — oracle (uses the answer key; not a system) | 23 | compile_failed 1; wrong_season 6; wrong_period 3; wrong_value 13 | energy 18; several 4; no_program 1 | 0/22 | unscorable:projection 1 |
| GPT 6.2 Sol, value pages, B2 — reasoning effort low, max_tokens 8192, provider default temperature — oracle (uses the answer key; not a system) | 7 | missing_component 1; wrong_season 1; wrong_period 1; wrong_value 4 | energy 5; several 2 | 0/7 | — |
| Gemini 4 Neon, value pages, B2 — reasoning effort low, max_tokens 8192, temperature 0 — oracle (uses the answer key; not a system) | 1 | wrong_value 1 | energy 1 | 0/1 | — |
| Agent DeepSeek, prompt v0 — reasoning off, max_tokens 4096, temperature 0 | — | — | — | — | — |
| Agent DeepSeek, prompt v1 — reasoning off, max_tokens 4096, temperature 0 | — | — | — | — | — |
| Workers DeepSeek — reasoning off, max_tokens 4096, temperature 0 | — | — | — | — | — |
| Code Mode DeepSeek — reasoning off, max_tokens 4096, temperature 0 | — | — | — | — | — |

- Agent DeepSeek, prompt v0 — reasoning off, max_tokens 4096, temperature 0: — (its outputs come from the agent, workers or Code Mode scorers and are not re-scored here; it counts in the solve matrix only)
- Agent DeepSeek, prompt v1 — reasoning off, max_tokens 4096, temperature 0: — (its outputs come from the agent, workers or Code Mode scorers and are not re-scored here; it counts in the solve matrix only)
- Workers DeepSeek — reasoning off, max_tokens 4096, temperature 0: — (its outputs come from the agent, workers or Code Mode scorers and are not re-scored here; it counts in the solve matrix only)
- Code Mode DeepSeek — reasoning off, max_tokens 4096, temperature 0: — (its outputs come from the agent, workers or Code Mode scorers and are not re-scored here; it counts in the solve matrix only)

## Errors by answer-key region

| Region | Outputs | Primary code | Any code | Component | Sibling match |
| --- | --- | --- | --- | --- | --- |
| ambiguous | 153 | compile_failed 5.9% (9/153; 3.1–10.8%); missing_component 4.6% (7/153; 2.2–9.1%); convention_mismatch 3.3% (5/153; 1.4–7.4%); wrong_season 2.6% (4/153; 1.0–6.5%); wrong_period 41.8% (64/153; 34.3–49.8%); wrong_tier 2.6% (4/153; 1.0–6.5%); wrong_value 39.2% (60/153; 31.8–47.1%) | wrong_period 64; wrong_season 4; wrong_tier 9; wrong_value 122; convention_mismatch 5; missing_component 7; compile_failed 9 | energy 78.4% (120/153; 71.3–84.2%); fixed_monthly 1.3% (2/153; 0.4–4.6%); several 14.4% (22/153; 9.7–20.8%); no_program 5.9% (9/153; 3.1–10.8%) | 1.3% (2/153; 0.4–4.6%) |
| clear | 132 | compile_failed 13.6% (18/132; 8.8–20.5%); missing_component 6.8% (9/132; 3.6–12.5%); wrong_season 30.3% (40/132; 23.1–38.6%); wrong_period 5.3% (7/132; 2.6–10.5%); wrong_value 43.9% (58/132; 35.8–52.5%) | wrong_period 9; wrong_season 40; wrong_value 88; missing_component 9; compile_failed 18 | energy 62.1% (82/132; 53.6–69.9%); fixed_monthly 1.5% (2/132; 0.4–5.4%); several 22.7% (30/132; 16.4–30.6%); no_program 13.6% (18/132; 8.8–20.5%) | 0.0% (0/132; 0.0–2.8%) |

## Never-solved instances

- Never-solved instances: 19; with an ambiguous region: 52.6% (10/19; 31.7–72.7%) (base rate over the population: 56.4% (22/39; 41.0–70.7%)).
- Errors on them: 222.
- Primary code: compile_failed 8.6% (19/222; 5.5–13.0%); missing_component 5.0% (11/222; 2.8–8.7%); wrong_season 11.7% (26/222; 8.1–16.6%); wrong_period 27.0% (60/222; 21.6–33.2%); wrong_tier 0.5% (1/222; 0.1–2.5%); wrong_value 47.3% (105/222; 40.8–53.9%).
- Instances with each code (any, not only primary): wrong_period 12; wrong_season 5; wrong_tier 1; wrong_value 19; missing_component 5; compile_failed 9.
- Component: energy 73.0% (162/222; 66.8–78.4%); fixed_monthly 1.4% (3/222; 0.5–3.9%); several 17.1% (38/222; 12.7–22.6%); no_program 8.6% (19/222; 5.5–13.0%).
- Instances with each component category: energy 16; fixed_monthly 2; several 10; no_program 9.
- Sibling match: 0.5% (1/222; 0.1–2.5%).

## Reading

**Rule (b): component `energy` accounts for 73.0% (162/222; 66.8–78.4%) of the errors on never-solved instances; it is the scoped workers' first target on long documents.**

## Cheap models at reasoning effort high on short documents

Reported, decides nothing. Both at reasoning effort high, B2, short documents, on the instances both scored and sent.

| n | GLM correct | DeepSeek correct | GLM only | DeepSeek only | McNemar two-sided p | Holdout withheld | Not sent | Partial |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 29 | 27 | 25 | 2 | 0 | 0.5000 | 0 | 10 | yes |

## Runs

| Run | Model | Status | Rows used |
| --- | --- | --- | --- |
| `runs/long-dev` | GLM | completed | 39 |
| `runs/reasoning-high-glm-long` | GLM | completed | 39 |
| `runs/reasoning-high-rep-glm-long` | GLM | completed | 0 |
| `runs/retrieval-k3` | GLM | completed | 39 |
| `runs/retrieval-default` | GLM | completed | 39 |
| `runs/retrieval-k5` | GLM | completed | 0 |
| `runs/retrieval-k10` | GLM | completed | 39 |
| `runs/retrieval-default` | DeepSeek | completed | 39 |
| `runs/reasoning-high-deepseek-long` | DeepSeek | completed | 39 |
| `runs/reasoning-high-rep-deepseek-long` | DeepSeek | completed | 0 |
| `runs/frontier-bm25-gpt` | GPT 6.2 Sol | completed | 9 |
| `runs/frontier-rep-bm25-gpt` | GPT 6.2 Sol | completed | 0 |
| `runs/frontier-bm25-gemini` | Gemini 4 Neon | completed | 9 |
| `runs/frontier-rep-bm25-gemini` | Gemini 4 Neon | completed | 0 |
| `runs/oracle-value-pages-long-glm` | GLM | completed | 39 |
| `runs/oracle-value-pages-long-deepseek` | DeepSeek | completed | 39 |
| `runs/oracle-region-long-glm` | GLM | completed | 39 |
| `runs/oracle-region-long-deepseek` | DeepSeek | completed | 39 |
| `runs/frontier-oracle-gpt` | GPT 6.2 Sol | completed | 9 |
| `runs/frontier-rep-oracle-gpt` | GPT 6.2 Sol | completed | 0 |
| `runs/frontier-rep-oracle-gemini` | Gemini 4 Neon | completed | 1 |
| `runs/agent-tune-v0` | DeepSeek | completed | 39 |
| `runs/agent-tune-v1` | DeepSeek | completed | 24 |
| `runs/workers-tune` | DeepSeek | completed | 39 |
| `runs/code-mode-tune` | DeepSeek | completed | 39 |
| `runs/reasoning-high-glm-short` | GLM | completed | 39 |
| `runs/reasoning-high-rep-glm-short` | GLM | completed | 0 |
| `runs/reasoning-high-deepseek-short` | DeepSeek | started (partial) | 29 |
| `runs/reasoning-high-rep-deepseek-short` | DeepSeek | completed | 0 |

## Runs left out

- B1 rows of every run: B1 is B2's attempt 0
- runs/agent-driver: a selection run, not an arm
- runs/code-mode-smoke: a 5-instance smoke run of the Code Mode tune run's setting
- runs/agent-holdout, runs/workers-holdout, runs/code-mode-holdout: holdout runs: short documents only
- runs/m3-dev, runs/m4-dev, runs/qwen-dev, runs/oracle-value-pages-short-deepseek: short documents only
- runs/reasoning-high-*-short: short documents only; they feed the cheap-model pair alone
- runs/frontier-probes, runs/reasoning-high-probes: probes: no bench instance
- Whole document over 20k tokens, DeepSeek and Qwen: dropped by the long-document plan's shrink rule; never run
- Qwen at reasoning effort high on long documents: never run
- Gemini 4 Neon value-pages subset: dropped by the frontier shrink order; only its representative run exists
