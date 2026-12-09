# Scoped workers on GLM at reasoning effort high (dev)

Dev tune instances only. Exploratory: the same tune instances informed earlier choices, and there is no multiplicity correction. Counts with Wilson 95% intervals on the instance count; the dev holdout as counts only. The one-sided exact McNemar test is reported and decides nothing; no sentence here says one arm is better. List $ is the reported tokens at the plans' price table; billed $ is what the provider recorded in each reply. Written by `uv run utc dev-scoped-report` from the committed plans and runs at $0.

**Report rule.** Dev tune only, exploratory, no multiplicity correction. Per group, on the instances scored and sent in the comparator (GLM effort high B2 on the whole document) and in every scoped row that ran the group (a job holding a call cut by the run's stop is left out and counted): the scorecard with Wilson 95% intervals; paired counts and the one-sided exact McNemar test of each arm against the comparator and of each new arm against the control, deciding nothing; errors by component; the long-document diagnosis' never-solved instances; the decompositions the planner chose; money. The existing workers and the committed retry baselines are labelled rows (model or setting differs). No label on any page.

**Best-arm rule.** Only a run that completed informs a choice. Best new arm: among typed, fixed and model whose short subset run completed, the most correct on the paired instances of the groups in which every candidate's run completed; ties to the lower mean own list $ per instance, then typed, fixed, model; none or no paired instance: no best new arm and no holdout run. Best arm: among the best new arm, GLM effort high B2 and the existing workers, on the same instances, the most correct; ties to the lower mean $ per instance, then GLM effort high B2, then the existing workers; a row read from a run that did not complete is left out of the choice. The control is never a candidate.

Scoped arms: first output is every sub-task's attempt 0 that passed its schema, assembled, when each attempt 0 saw the context these parts give; final output is every sub-task's latest reply that passed its schema, assembled; flagged when the planner's attempt 0 failed its check or got no reply, or a sub-task's attempt 0 failed its format, schema or part checks or got no reply.

## Settings

- Model `z-ai/glm-5.3-flash` on `relace/fp4` (Relace), $0.0399 in and $0.0815 out per 1M tokens; reasoning effort high, max_tokens 32768, temperature 0.
- Scoped prompt `prereg/scoped-prompt-v0.md` sha256 `4d8cab2af35340116da5a1a8dd1b745570c0b61fb17f2ca93bee75ceed9985cb`; IR prompt `prereg/m3-ir-prompt.md` sha256 `eb69d5dd03b8b0c5a941df9703130bc74885c39759a50212b878cff19ce36655`.

| Group | whole_document | located | bm25_fallback |
| --- | --- | --- | --- |
| short | 13 | 25 | 1 |
| long | 0 | 5 | 34 |

Rules:

- **settings_rule.** Amendment 29 (owner, 2026-12-08). Every arm runs on z-ai/glm-5.3-flash with the effort-high comparison's request settings exactly: reasoning {"effort": "high"}, max_tokens 32768, temperature 0, sample index 0, on relace/fp4 without fallbacks, priced at that comparison's table (amendment 28: 0.0399 input, 0.0815 output per 1M tokens). A plan is refused when these settings differ from the comparator plans'. max_tokens is never raised: a reply stopped at max_tokens is parsed as it is (a truncated part fails its check and starts its one retry; a final truncated part is missing), counted per row. Every call is charged to the scoped_workers sub-budget ($1.50).
- **population_rule.** Short: the 39 instances of the effort-high comparison's GLM short plan (the first 39 of the 59 short dev tune instances in sha256(label) order). Long: the 39 instances of its GLM long plan (every long dev tune instance). Order within each group: sha256(label). Representatives: the comparator's own (its long plan's representative block). Holdout: every dev holdout instance passing the dev check, sha256(label) order, reported as counts only.
- **page_source_rule.** Each instance's pages are the pages the existing workers' compiler was given: the located pages of that instance's record in runs/workers-tune (runs/workers-holdout for the holdout), whatever the locator's reason. Reason located: the locator's submitted pages (page source located; whole_document when they are every page). Reason locate_skipped:short_document: every page (whole_document). Reason locate_failed: the page index's top 5 for the descriptor's query that the record holds (bm25_fallback). The same pages serve every arm; a plan whose pages differ from the records is refused (page_source_changed), and a missing record or page list refuses the writer (page_source_missing). Each entry also records the list $ of the existing workers' Locate step on it (locator_usd; 0 when skipped), reported as the cost a system would add to locate and never used to route. Nothing here reads the answer key.
- **scope_rule.** Kinds, in canonical order: identity (applicability, a sentence of at most 300 characters that is context only), calendar (seasons, periods), energy, demand_tou, demand_flat, fixed (fixed_charges), minimum (minimum_charges); any part may carry assumptions and unsupported. A sub-task is a set of kinds and the pages it is sent: one call and at most one retry whose reply is one JSON object holding only its kinds' fields. Sub-tasks run one after another in dependency order: by the lowest canonical index among their kinds other than identity (an identity-only sub-task first). Typed parts: one sub-task with all seven kinds and every given page. Fixed scopes: identity; calendar; energy; demand_tou, demand_flat, fixed and minimum together, each with every given page. Model-defined scopes: the planner's split, else the fixed scopes. Control: the retry baseline B2 on the pinned IR prompt with the given pages and one schema retry.
- **part_rule.** A part is read as JSON (the format codes as everywhere; a top-level meta key is dropped) and validated by its sub-task's part schema, built from the IR types with unknown fields refused (a field of a kind the sub-task does not hold is v0_invalid). Its checks: V1 on a program built from the earlier sub-tasks' final parts and this one, keeping only the findings on this sub-task's fields; and, for a sub-task holding calendar with periods, every (daytype, month, hour) cell covered by some period (else calendar_cell_uncovered). A part failing its format, schema or checks is retried once with the failed lines. The first part is attempt 0's when it passed its schema; the final part the latest attempt's that did. A call with no reply is never retried within the job; the next sub-tasks still run. A retry of a sub-task without calendar started by a coverage finding after the calendar ran is counted (coverage_retries_outside_calendar), not acted on.
- **context_rule.** A later sub-task is given, as one JSON object built by code from earlier sub-tasks' final parts (never from the answer key): the applicability; the seasons (name, months) and period rules (no provenance) when it holds energy or demand_tou; the seasons alone when it holds demand_flat; none of what it fills itself; the text none when empty. Every {{ and }} in it is broken up so model text is never read as a placeholder. The context and the pages sent are scanned for instruction-like passages, which are logged and ignored.
- **planner_rule.** Model-defined scopes: one planner call given the descriptor, the given pages and their numbers, returning at most 7 sub-tasks, each its kinds and pages. Checked in this order, every problem reported: format; schema (kinds from the closed list, 1 to 7 sub-tasks, 1 to 7 kinds and 1 to 50 pages each); kind_repeated; page_not_given; no_charge_kind; calendar_missing. One retry with the problem lines; then the fixed scopes (plan_failed). A planner call with no reply is not retried: the fixed scopes at once (plan_not_answered). The two are counted apart.
- **assembly_rule.** The program is assembled by code from the parts: each field a part gave, in RateProgram's field order; assumptions and unsupported concatenated in sub-task order and capped; applicability never in the program. The final output assembles the final parts. The first output assembles the first parts, and is known only when every sub-task's attempt 0 saw the context the first parts give; otherwise it is left out of the first-output measures with the reason context_from_retried_part. Both outputs are scored by the existing scorer, unchanged. Flagged: the planner's attempt 0 failed or got no reply, or a sub-task's attempt 0 failed its format, schema or checks or got no reply; the control: B2's retry condition. No arm abstains.
- **record_rule.** Each job's record (git-ignored) holds IDs, the arm, the pages and page source, the planner's attempts and fallback, each sub-task's kinds, pages, context size, attempts, problem codes and outcome, the control's attempts, whether the first output is known, cap refusals, completeness and every call in the order made (status, cache key, error): codes and numbers only, never a reply, a page, the applicability or a program. A job is complete when every call answered or was refused by its own job's cap.
- **cost_rule.** List $ of an ok attempt: its reported tokens at the table's prices, cached attempts counted. A row's own $ is its jobs' ok attempts' $; the scorecard's $ per compilation for a scoped arm or the control adds the existing workers' Locate $; the comparator's $ is its B2 attempts at the same table. Billed $: each ok attempt's cached reply's reported cost, missing ones counted.
- **worst_case_rule.** A call's worst case is its estimated prompt at the input price plus 32768 output tokens. cw(e) is one call and one retry at max_tokens on a first request of estimate e (the retry carrying that request, a reply at max_tokens and the scoped prompt's retry section). est_bound: the estimate of a sub-task request holding all seven kinds, every given page and an empty context, plus 16000 for a context. Job worst case: typed cw(est_bound); fixed 4 cw(est_bound); model cw(planner estimate) + 7 cw(est_bound); control B2's worst case on its first request with the IR prompt's retry overhead, and 0 when the job is free: its pages are the whole document and its label is in the comparator plan of its group (the request is then the comparator's, byte for byte, and replays from the cache). The per-instance cap is the largest job worst case rounded up to $0.0001, a free job counted at its B2 worst case (its calls are still held against the cap before the cache answers); a call over its job's cap is refused alone. The plan's worst case is the sum of its job worst cases. A representative plan's slice is that sum rounded up to the cent, at most $1.50.
- **sizing_rule.** Representative step: four plans, typed, fixed, model, control, each with the long then the short representative. Sizing refuses when a representative plan or run is missing or stopped short, or live charges pass 1.01 times their list $. A representative job's measured $ is its ok attempts' $ at the larger of charge and list price; a job with a failed attempt is measured at its job worst case; one with a call refused by its own cap at its ok attempts' $ plus its job worst case. cell(arm, group) = that $ times max(1, the group's mean B2 prompt estimate over the representative's). Holdout reserve = 1.5 x the holdout count x the largest short cell of the new arms. Available = $1.50 - the representative spend - the holdout reserve. The cost of a choice is the sum over kept cells of 1.5 x cell x paid jobs (the control's free jobs not paid). Start with all eight cells at N = 39 per group; while the cost passes the available $: drop model long; then fixed long; then typed long with the control long; then N short = the largest N from 10 to 39 that fits; none: subset_unaffordable. Each kept cell runs the first N of its group in sha256(label) order. Sizing reads no correctness.
- **sequence_rule.** Representative plans run typed, fixed, model, control; subset plans, those written, typed short, fixed short, model short, control short, typed long, control long, fixed long, model long. The holdout reserve is held out of the headroom at start and during the run. Each plan starts only if its worst case (representative) or the smaller of its sized $ and its unfinished jobs' worst case (subset, holdout) fits min(its slice, the scoped_workers headroom less the reserve); otherwise nothing is sent and it and every later plan are not run. A run stopped by the slice or the ledger is a fair prefix, reported as partial, not resumed, and ends the sequence. A run left partial only by its own job caps or by calls still failed after the failure rule's one resume lets the next plan run. A credit error or the ledger at its soft cap stops all paid work.
- **holdout_rule.** Once every subset run with a run marker is scored, the best new arm runs once on the dev holdout instances with its own pages from runs/workers-holdout; its sized $ is the holdout reserve, its slice its worst case rounded up to the cent (at most $1.50), and nothing is held back after it. Reported as counts only.
- **report_rule.** Dev tune only, exploratory, no multiplicity correction. Per group, on the instances scored and sent in the comparator (GLM effort high B2 on the whole document) and in every scoped row that ran the group (a job holding a call cut by the run's stop is left out and counted): the scorecard with Wilson 95% intervals; paired counts and the one-sided exact McNemar test of each arm against the comparator and of each new arm against the control, deciding nothing; errors by component; the long-document diagnosis' never-solved instances; the decompositions the planner chose; money. The existing workers and the committed retry baselines are labelled rows (model or setting differs). No label on any page.
- **best_arm_rule.** Only a run that completed informs a choice. Best new arm: among typed, fixed and model whose short subset run completed, the most correct on the paired instances of the groups in which every candidate's run completed; ties to the lower mean own list $ per instance, then typed, fixed, model; none or no paired instance: no best new arm and no holdout run. Best arm: among the best new arm, GLM effort high B2 and the existing workers, on the same instances, the most correct; ties to the lower mean $ per instance, then GLM effort high B2, then the existing workers; a row read from a run that did not complete is left out of the choice. The control is never a candidate.
- **failure_rule.** Never retried shorter. A reply cut off at max_tokens (finish_reason length) is scored as it parses (a hard fail if it does not, after B2's one schema retry). A call that fails for time (the client's deadline) or any error other than a provider outage leaves its output missing: compile_failed, a hard fail. A provider outage (an HTTP 5xx or no-endpoint error) is retried later, as for the existing arms: the run is resumed once with --resume (finished calls replay at $0) only if every failed call in its summary is an outage, since a resume re-sends every failed call. Whatever is still failed is scored with --allow-incomplete and counted in the summary.

## Scorecard

Populations: 39 up to 20k tokens, 39 over; paired instances: 39 and 39.

### Up to 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Own $ / instance | $ with locator / instance | Billed $ / correct | Calls stopped at max_tokens | Calls ended by a transport error | Reasoning tokens / instance | Jobs cut by the run's stop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM effort high B2, whole document (primary) | 39 | 69.2% (27/39; 53.6–81.4%) | 92.3% (36/39; 79.7–97.3%) | 91.7% (11/12; 64.6–98.5%) | 0.0% (0/27; 0.0–12.5%) | 75.0% (9/12; 46.8–91.1%) · r→w 0 | — | 97.4% (38/39; 86.8–99.5%) | — | $0.000302 | $0.000327 | $0.000302 | — | $0.000296 | 0 | 0 | 449.38 | — |
| Typed parts, one call | 39 | 61.5% (24/39; 45.9–75.1%) | 87.2% (34/39; 73.3–94.4%) | 80.0% (12/15; 54.8–93.0%) | 0.0% (0/24; 0.0–13.8%) | 66.7% (10/15; 41.7–84.8%) · r→w 0 | — | 92.3% (36/39; 79.7–97.3%) | — | $0.000759 | $0.000870 | $0.000325 | $0.000759 | $0.000349 | 0 | 0 | 560.36 | 0 |
| Fixed scopes | 39 | 69.2% (18/26; 50.0–83.5%) · 13 left out | 87.2% (34/39; 73.3–94.4%) | 75.0% (6/8; 40.9–92.9%) · 13 left out | 5.6% (1/18; 1.0–25.8%) · 13 left out | 50.0% (4/8; 21.5–78.5%) · r→w 0 · 13 left out | — | 100.0% (39/39; 91.0–100.0%) | — | $0.001141 | $0.001309 | $0.000707 | $0.001141 | $0.000751 | 0 | 0 | 1286.28 | 0 |
| Model-defined scopes | 39 | 71.0% (22/31; 53.4–83.9%) · 8 left out | 92.3% (36/39; 79.7–97.3%) | 100.0% (9/9; 70.1–100.0%) · 8 left out | 63.6% (14/22; 43.0–80.3%) · 8 left out | 88.9% (8/9; 56.5–98.0%) · r→w 0 · 8 left out | — | 97.4% (38/39; 86.8–99.5%) | — | $0.001006 | $0.001090 | $0.000572 | $0.001006 | $0.000562 | 0 | 0 | 898.54 | 0 |
| B2 on the same pages (control) | 39 | 59.0% (23/39; 43.4–72.9%) | 89.7% (35/39; 76.4–95.9%) | 81.2% (13/16; 57.0–93.4%) | 0.0% (0/23; 0.0–14.3%) | 75.0% (12/16; 50.5–89.8%) · r→w 0 | — | 97.4% (38/39; 86.8–99.5%) | — | $0.000718 | $0.000800 | $0.000284 | $0.000718 | $0.000285 | 0 | 0 | 445.1 | 0 |
| Existing workers, DeepSeek — model differs | 39 | 57.9% (22/38; 42.2–72.1%) · 1 left out | 76.9% (30/39; 61.7–87.4%) | 87.5% (14/16; 64.0–96.5%) · 1 left out | 31.8% (7/22; 16.4–52.7%) · 1 left out | 50.0% (8/16; 28.0–72.0%) · r→w 0 · 1 left out | 25.9% (7/27; 13.2–44.7%) · 7 of 39 | 100.0% (39/39; 91.0–100.0%) | 69.2% (27/39; 53.6–81.4%) | $0.002269 | $0.002949 | — | — | — | — | — | — | — |
| GLM B2, reasoning effort low, whole document — setting differs | 39 | 46.2% (18/39; 31.6–61.4%) | 71.8% (28/39; 56.2–83.5%) | 81.0% (17/21; 60.0–92.3%) | 0.0% (0/18; 0.0–17.6%) | 47.6% (10/21; 28.3–67.6%) · r→w 0 | — | 92.3% (36/39; 79.7–97.3%) | — | $0.000270 | $0.000377 | — | — | — | — | — | — | — |
| DeepSeek B2, reasoning off, whole document — model differs | 39 | 59.0% (23/39; 43.4–72.9%) | 74.4% (29/39; 58.9–85.4%) | 62.5% (10/16; 38.6–81.5%) | 0.0% (0/23; 0.0–14.3%) | 37.5% (6/16; 18.5–61.4%) · r→w 0 | — | 100.0% (39/39; 91.0–100.0%) | — | $0.000711 | $0.000956 | — | — | — | — | — | — | — |

Dashes and left-out instances:

- B2 does not abstain: every output is returned: GLM effort high B2, whole document (primary) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); B2 on the same pages (control) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); GLM B2, reasoning effort low, whole document — setting differs (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); DeepSeek B2, reasoning off, whole document — model differs (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)
- the scoped arms do not abstain: every assembled output is scored: Typed parts, one call (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); Fixed scopes (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); Model-defined scopes (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)
- a sub-task that feeds a later sub-task's context was retried and its part changed, so no sub-task's attempt 0 saw the first parts together: Fixed scopes (First-attempt accuracy, Error detection, False flags, Correction); Model-defined scopes (First-attempt accuracy, Error detection, False flags, Correction)
- the compile worker retried attempt 0 after a V1 finding; only the retried output was scored, or no stored record: Existing workers, DeepSeek — model differs (First-attempt accuracy, Error detection, False flags, Correction)

### Over 20k tokens

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Own $ / instance | $ with locator / instance | Billed $ / correct | Calls stopped at max_tokens | Calls ended by a transport error | Reasoning tokens / instance | Jobs cut by the run's stop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM effort high B2, whole document (primary) | 39 | 38.5% (15/39; 24.9–54.1%) | 43.6% (17/39; 29.3–59.0%) | 25.0% (6/24; 12.0–44.9%) | 0.0% (0/15; 0.0–20.4%) | 8.3% (2/24; 2.3–25.8%) · r→w 0 | — | 100.0% (39/39; 91.0–100.0%) | — | $0.002213 | $0.005078 | $0.002213 | — | $0.004920 | 0 | 0 | 848.95 | — |
| Typed parts, one call | 39 | 30.8% (12/39; 18.6–46.4%) | 30.8% (12/39; 18.6–46.4%) | 29.6% (8/27; 15.9–48.5%) | 0.0% (0/12; 0.0–24.2%) | 0.0% (0/27; 0.0–12.5%) · r→w 0 | — | 74.4% (29/39; 58.9–85.4%) | — | $0.001285 | $0.004178 | $0.000414 | $0.001285 | $0.001270 | 0 | 0 | 1101.41 | 0 |
| Fixed scopes | 39 | 33.3% (11/33; 19.8–50.4%) · 6 left out | 30.8% (12/39; 18.6–46.4%) | 9.1% (2/22; 2.5–27.8%) · 6 left out | 0.0% (0/11; 0.0–25.9%) · 6 left out | 0.0% (0/22; 0.0–14.9%) · r→w 0 · 6 left out | — | 84.6% (33/39; 70.3–92.8%) | — | $0.001915 | $0.006224 | $0.001044 | $0.001915 | $0.003232 | 0 | 0 | 2570.97 | 0 |
| Model-defined scopes | 39 | 32.4% (12/37; 19.6–48.5%) · 2 left out | 35.9% (14/39; 22.7–51.6%) | 24.0% (6/25; 11.5–43.4%) · 2 left out | 50.0% (6/12; 25.4–74.6%) · 2 left out | 0.0% (0/25; 0.0–13.3%) · r→w 0 · 2 left out | — | 89.7% (35/39; 76.4–95.9%) | — | $0.001532 | $0.004268 | $0.000661 | $0.001532 | $0.001716 | 0 | 0 | 2157.87 | 0 |
| B2 on the same pages (control) | 39 | 35.9% (14/39; 22.7–51.6%) | 35.9% (14/39; 22.7–51.6%) | 36.0% (9/25; 20.2–55.5%) | 0.0% (0/14; 0.0–21.5%) | 0.0% (0/25; 0.0–13.3%) · r→w 0 | — | 92.3% (36/39; 79.7–97.3%) | — | $0.001307 | $0.003641 | $0.000435 | $0.001307 | $0.001118 | 0 | 0 | 1589.13 | 0 |
| Existing workers, DeepSeek — model differs | 39 | 42.4% (14/33; 27.2–59.2%) · 6 left out | 35.9% (14/39; 22.7–51.6%) | 63.2% (12/19; 41.0–80.9%) · 6 left out | 28.6% (4/14; 11.7–54.6%) · 6 left out | 0.0% (0/19; 0.0–16.8%) · r→w 0 · 6 left out | 56.5% (13/23; 36.8–74.4%) · 13 of 39 | 92.3% (36/39; 79.7–97.3%) | 59.0% (23/39; 43.4–72.9%) | $0.002748 | $0.007656 | — | — | — | — | — | — | — |
| GLM B2, reasoning effort low, whole document — setting differs | 39 | 43.6% (17/39; 29.3–59.0%) | 43.6% (17/39; 29.3–59.0%) | 22.7% (5/22; 10.1–43.4%) | 0.0% (0/17; 0.0–18.4%) | 0.0% (0/22; 0.0–14.9%) · r→w 0 | — | 100.0% (39/39; 91.0–100.0%) | — | $0.001969 | $0.004516 | — | — | — | — | — | — | — |
| DeepSeek B2, reasoning off, BM25 k = 5 — model differs | 39 | 35.9% (14/39; 22.7–51.6%) | 35.9% (14/39; 22.7–51.6%) | 40.0% (10/25; 23.4–59.3%) | 0.0% (0/14; 0.0–21.5%) | 0.0% (0/25; 0.0–13.3%) · r→w 0 | — | 92.3% (36/39; 79.7–97.3%) | — | $0.000782 | $0.002178 | — | — | — | — | — | — | — |

Dashes and left-out instances:

- B2 does not abstain: every output is returned: GLM effort high B2, whole document (primary) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); B2 on the same pages (control) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); GLM B2, reasoning effort low, whole document — setting differs (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); DeepSeek B2, reasoning off, BM25 k = 5 — model differs (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)
- the scoped arms do not abstain: every assembled output is scored: Typed parts, one call (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); Fixed scopes (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); Model-defined scopes (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)
- a sub-task that feeds a later sub-task's context was retried and its part changed, so no sub-task's attempt 0 saw the first parts together: Fixed scopes (First-attempt accuracy, Error detection, False flags, Correction); Model-defined scopes (First-attempt accuracy, Error detection, False flags, Correction)
- the compile worker retried attempt 0 after a V1 finding; only the retried output was scored, or no stored record: Existing workers, DeepSeek — model differs (First-attempt accuracy, Error detection, False flags, Correction)

### All (rows that ran both groups)

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Own $ / instance | $ with locator / instance | Billed $ / correct | Calls stopped at max_tokens | Calls ended by a transport error | Reasoning tokens / instance | Jobs cut by the run's stop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM effort high B2, whole document (primary) | 78 | 53.8% (42/78; 42.9–64.5%) | 67.9% (53/78; 57.0–77.3%) | 47.2% (17/36; 32.0–63.0%) | 0.0% (0/42; 0.0–8.4%) | 30.6% (11/36; 18.0–46.9%) · r→w 0 | — | 98.7% (77/78; 93.1–99.8%) | — | $0.001257 | $0.001851 | $0.001258 | — | $0.001779 | 0 | 0 | 649.17 | — |
| Typed parts, one call | 78 | 46.2% (36/78; 35.5–57.1%) | 59.0% (46/78; 47.9–69.2%) | 47.6% (20/42; 33.4–62.3%) | 0.0% (0/36; 0.0–9.6%) | 23.8% (10/42; 13.5–38.5%) · r→w 0 | — | 83.3% (65/78; 73.5–90.0%) | — | $0.001022 | $0.001733 | $0.000369 | $0.001022 | $0.000590 | 0 | 0 | 830.88 | 0 |
| Fixed scopes | 78 | 49.2% (29/59; 36.8–61.6%) · 19 left out | 59.0% (46/78; 47.9–69.2%) | 26.7% (8/30; 14.2–44.4%) · 19 left out | 3.4% (1/29; 0.6–17.2%) · 19 left out | 13.3% (4/30; 5.3–29.7%) · r→w 0 · 19 left out | — | 92.3% (72/78; 84.2–96.4%) | — | $0.001528 | $0.002591 | $0.000875 | $0.001528 | $0.001398 | 0 | 0 | 1928.63 | 0 |
| Model-defined scopes | 78 | 50.0% (34/68; 38.4–61.6%) · 10 left out | 64.1% (50/78; 53.0–73.9%) | 44.1% (15/34; 28.9–60.5%) · 10 left out | 58.8% (20/34; 42.2–73.6%) · 10 left out | 23.5% (8/34; 12.4–40.0%) · r→w 0 · 10 left out | — | 93.6% (73/78; 85.9–97.2%) | — | $0.001269 | $0.001980 | $0.000616 | $0.001269 | $0.000886 | 0 | 0 | 1528.21 | 0 |
| B2 on the same pages (control) | 78 | 47.4% (37/78; 36.7–58.4%) | 62.8% (49/78; 51.7–72.7%) | 53.7% (22/41; 38.7–67.9%) | 0.0% (0/37; 0.0–9.4%) | 29.3% (12/41; 17.6–44.5%) · r→w 0 | — | 94.9% (74/78; 87.5–98.0%) | — | $0.001013 | $0.001612 | $0.000360 | $0.001013 | $0.000523 | 0 | 0 | 1017.12 | 0 |
| Existing workers, DeepSeek — model differs | 78 | 50.7% (36/71; 39.3–62.0%) · 7 left out | 56.4% (44/78; 45.4–66.9%) | 74.3% (26/35; 57.9–85.8%) · 7 left out | 30.6% (11/36; 18.0–46.9%) · 7 left out | 22.9% (8/35; 12.1–39.0%) · r→w 0 · 7 left out | 40.0% (20/50; 27.6–53.8%) · 20 of 78 | 96.2% (75/78; 89.3–98.7%) | 64.1% (50/78; 53.0–73.9%) | $0.002508 | $0.004447 | — | — | — | — | — | — | — |
| GLM B2, reasoning effort low, whole document — setting differs | 78 | 44.9% (35/78; 34.3–55.9%) | 57.7% (45/78; 46.6–68.0%) | 51.2% (22/43; 36.8–65.4%) | 0.0% (0/35; 0.0–9.9%) | 23.3% (10/43; 13.2–37.7%) · r→w 0 | — | 96.2% (75/78; 89.3–98.7%) | — | $0.001120 | $0.001940 | — | — | — | — | — | — | — |

Dashes and left-out instances:

- B2 does not abstain: every output is returned: GLM effort high B2, whole document (primary) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); B2 on the same pages (control) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); GLM B2, reasoning effort low, whole document — setting differs (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)
- the scoped arms do not abstain: every assembled output is scored: Typed parts, one call (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); Fixed scopes (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); Model-defined scopes (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)
- a sub-task that feeds a later sub-task's context was retried and its part changed, so no sub-task's attempt 0 saw the first parts together: Fixed scopes (First-attempt accuracy, Error detection, False flags, Correction); Model-defined scopes (First-attempt accuracy, Error detection, False flags, Correction)
- the compile worker retried attempt 0 after a V1 finding; only the retried output was scored, or no stored record: Existing workers, DeepSeek — model differs (First-attempt accuracy, Error detection, False flags, Correction)

## Paired

| A | B | Group | n | Both correct | A only | B only | Difference (points) | McNemar one-sided p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Typed parts, one call | GLM effort high B2, whole document (primary) | short | 39 | 32 | 2 | 4 | -5.1 | 0.8906 |
| Fixed scopes | GLM effort high B2, whole document (primary) | short | 39 | 32 | 2 | 4 | -5.1 | 0.8906 |
| Model-defined scopes | GLM effort high B2, whole document (primary) | short | 39 | 34 | 2 | 2 | +0.0 | 0.6875 |
| B2 on the same pages (control) | GLM effort high B2, whole document (primary) | short | 39 | 34 | 1 | 2 | -2.6 | 0.8750 |
| Typed parts, one call | B2 on the same pages (control) | short | 39 | 31 | 3 | 4 | -2.6 | 0.7734 |
| Fixed scopes | B2 on the same pages (control) | short | 39 | 31 | 3 | 4 | -2.6 | 0.7734 |
| Model-defined scopes | B2 on the same pages (control) | short | 39 | 33 | 3 | 2 | +2.6 | 0.5000 |
| Typed parts, one call | GLM effort high B2, whole document (primary) | long | 39 | 12 | 0 | 5 | -12.8 | 1.0000 |
| Fixed scopes | GLM effort high B2, whole document (primary) | long | 39 | 12 | 0 | 5 | -12.8 | 1.0000 |
| Model-defined scopes | GLM effort high B2, whole document (primary) | long | 39 | 13 | 1 | 4 | -7.7 | 0.9688 |
| B2 on the same pages (control) | GLM effort high B2, whole document (primary) | long | 39 | 13 | 1 | 4 | -7.7 | 0.9688 |
| Typed parts, one call | B2 on the same pages (control) | long | 39 | 12 | 0 | 2 | -5.1 | 1.0000 |
| Fixed scopes | B2 on the same pages (control) | long | 39 | 12 | 0 | 2 | -5.1 | 1.0000 |
| Model-defined scopes | B2 on the same pages (control) | long | 39 | 13 | 1 | 1 | +0.0 | 0.7500 |

## Errors by component

### Up to 20k tokens

| Row | Wrong | Primary codes | Components | Energy: primary codes | Sibling match |
| --- | --- | --- | --- | --- | --- |
| GLM effort high B2, whole document (primary) | 3 | compile_failed 1, missing_component 2 | several 66.7% (2/3; 20.8–93.9%), no_program 33.3% (1/3; 6.1–79.2%) | — | 0/2 |
| Typed parts, one call | 5 | compile_failed 3, missing_component 1, convention_mismatch 1 | fixed_monthly 20.0% (1/5; 3.6–62.4%), several 20.0% (1/5; 3.6–62.4%), no_program 60.0% (3/5; 23.1–88.2%) | — | 0/2 |
| Fixed scopes | 5 | missing_component 2, wrong_period 2, wrong_tier 1 | energy 40.0% (2/5; 11.8–76.9%), several 60.0% (3/5; 23.1–88.2%) | missing_component 1, wrong_period 1 | 0/5 |
| Model-defined scopes | 3 | compile_failed 1, missing_component 1, convention_mismatch 1 | fixed_monthly 33.3% (1/3; 6.1–79.2%), several 33.3% (1/3; 6.1–79.2%), no_program 33.3% (1/3; 6.1–79.2%) | — | 0/2 |
| B2 on the same pages (control) | 4 | compile_failed 1, missing_component 1, wrong_season 2 | energy 50.0% (2/4; 15.0–85.0%), several 25.0% (1/4; 4.6–69.9%), no_program 25.0% (1/4; 4.6–69.9%) | wrong_season 2 | 0/3 |

### Over 20k tokens

| Row | Wrong | Primary codes | Components | Energy: primary codes | Sibling match |
| --- | --- | --- | --- | --- | --- |
| GLM effort high B2, whole document (primary) | 22 | convention_mismatch 1, wrong_season 3, wrong_period 5, wrong_value 13 | energy 86.4% (19/22; 66.7–95.3%), several 13.6% (3/22; 4.7–33.3%) | convention_mismatch 1, wrong_season 3, wrong_period 5, wrong_value 10 | 0/22 |
| Typed parts, one call | 27 | compile_failed 10, wrong_season 4, wrong_period 5, wrong_value 8 | energy 51.9% (14/27; 34.0–69.3%), several 11.1% (3/27; 3.9–28.1%), no_program 37.0% (10/27; 21.5–55.8%) | wrong_season 3, wrong_period 5, wrong_value 6 | 0/17 |
| Fixed scopes | 27 | compile_failed 6, missing_component 3, convention_mismatch 1, wrong_season 4, wrong_period 8, wrong_value 5 | energy 63.0% (17/27; 44.2–78.5%), several 14.8% (4/27; 5.9–32.5%), no_program 22.2% (6/27; 10.6–40.8%) | missing_component 2, convention_mismatch 1, wrong_season 3, wrong_period 8, wrong_value 3 | 0/21 |
| Model-defined scopes | 25 | compile_failed 4, missing_component 1, wrong_season 3, wrong_period 11, wrong_value 6 | energy 72.0% (18/25; 52.4–85.7%), several 12.0% (3/25; 4.2–30.0%), no_program 16.0% (4/25; 6.4–34.7%) | wrong_season 3, wrong_period 9, wrong_value 6 | 0/21 |
| B2 on the same pages (control) | 25 | compile_failed 3, missing_component 4, wrong_season 3, wrong_period 6, wrong_value 9 | energy 60.0% (15/25; 40.7–76.6%), several 28.0% (7/25; 14.3–47.6%), no_program 12.0% (3/25; 4.2–30.0%) | missing_component 1, wrong_season 2, wrong_period 5, wrong_value 7 | 0/22 |

## Never-solved long instances

Never solved by any arm of the long-document diagnosis: 19; of them paired here: 19.

| Row | Correct | Wrong outputs by component |
| --- | --- | --- |
| GLM effort high B2, whole document (primary) | 0/19 | energy 16, several 3 |
| Typed parts, one call | 0/19 | energy 13, no_program 6 |
| Fixed scopes | 0/19 | energy 13, several 1, no_program 5 |
| Model-defined scopes | 0/19 | energy 13, several 2, no_program 4 |
| B2 on the same pages (control) | 0/19 | energy 13, several 4, no_program 2 |

## Scopes and retries

Model-defined scopes: 78 instances; sub-tasks per instance 2.192307692; pages given per instance 3.448717949, per sub-task 1.128654971; planner fallbacks: plan_failed 0, plan_not_answered 0.

| Decomposition (kind groups) | Instances |
| --- | --- |
| `calendar+energy+fixed | identity` | 14 |
| `calendar+energy | fixed | identity` | 10 |
| `calendar+energy+demand_flat+fixed | identity` | 7 |
| `identity+calendar+energy+fixed` | 7 |
| `identity+calendar+energy+demand_flat+fixed` | 6 |
| `calendar+energy | identity+fixed` | 4 |
| `calendar | energy+demand_flat+fixed | identity` | 3 |
| `calendar+energy | fixed+minimum | identity` | 3 |
| `calendar+energy+fixed+minimum | identity` | 3 |
| `fixed+minimum | identity+calendar+energy` | 3 |
| `calendar+energy+demand_flat | fixed | identity` | 2 |
| `energy+demand_flat+fixed | identity+calendar` | 2 |
| `energy+fixed | identity+calendar` | 2 |
| `calendar | energy+demand_tou+fixed | identity` | 1 |
| `calendar+demand_flat | energy+fixed | identity` | 1 |
| `calendar+energy | demand_tou | fixed | identity | minimum` | 1 |
| `calendar+energy | fixed | identity | minimum` | 1 |
| `calendar+energy | identity+fixed+minimum` | 1 |
| `calendar+energy+demand_flat+fixed` | 1 |
| `calendar+energy+demand_tou | fixed | identity` | 1 |
| `calendar+energy+fixed | identity | minimum` | 1 |
| `demand_tou | energy | fixed | identity+calendar` | 1 |
| `demand_tou+fixed | identity+calendar+minimum` | 1 |
| `fixed | identity+calendar+energy` | 1 |
| `identity+calendar+energy+fixed | minimum` | 1 |

| Arm | n | Retries by kind | Parts missing | Cap refusals | Calendar hour-check retries | Coverage retries outside the calendar | First output unknown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Typed parts, one call | 78 | calendar 20, demand_flat 20, demand_tou 20, energy 20, fixed 20, identity 20, minimum 20 | calendar 3, demand_flat 3, demand_tou 3, energy 3, fixed 3, identity 3, minimum 3 | 0 | 0 | 0 | 0 |
| Fixed scopes | 78 | calendar 6, demand_flat 3, demand_tou 3, energy 6, fixed 3, identity 18, minimum 3 | energy 1, identity 3 | 0 | 3 | 1 | 19 |
| Model-defined scopes | 78 | calendar 14, demand_flat 3, demand_tou 2, energy 14, fixed 10, identity 23, minimum 1 | calendar 1, energy 1, fixed 1, identity 10, minimum 1 | 0 | 0 | 1 | 10 |

## Best new arm and best arm

- Best new arm: Model-defined scopes; groups where every candidate's run completed: short, long; |Q| = 78.
- Scoped runs left out of the choice as not completed: none.
  - Typed parts, one call: 46/78 correct, mean own $0.000369
  - Fixed scopes: 46/78 correct, mean own $0.000875
  - Model-defined scopes: 50/78 correct, mean own $0.000616
- Best arm: GLM effort high B2, whole document (primary).
  - GLM effort high B2, whole document (primary): 53/78 correct, mean $0.001258
  - Existing workers, DeepSeek — model differs: 44/78 correct, mean $0.002509
  - Model-defined scopes: 50/78 correct, mean $0.001269

## Money

- Representative spend $0.005243; holdout reserve $0.013256 (15 instances); available $1.481501; shrink steps none; N short 39, long 39; sized cost $0.302557.

| Run | List $ | Ledger charge $ | Provider billed $ |
| --- | --- | --- | --- |
| `scoped-rep-typed` | $0.001050 | $0.001050 | $0.000972 |
| `scoped-rep-fixed` | $0.001768 | $0.001768 | $0.001718 |
| `scoped-rep-model` | $0.001410 | $0.001410 | $0.001314 |
| `scoped-rep-control` | $0.000802 | $0.000802 | $0.000730 |
| `scoped-typed-short` | $0.012419 | $0.012419 | $0.011644 |
| `scoped-fixed-short` | $0.026983 | $0.026983 | $0.024980 |
| `scoped-model-short` | $0.020368 | $0.020368 | $0.018452 |
| `scoped-control-short` | $0.007116 | $0.007116 | $0.006430 |
| `scoped-typed-long` | $0.015334 | $0.015334 | $0.014509 |
| `scoped-control-long` | $0.016180 | $0.016180 | $0.014923 |
| `scoped-fixed-long` | $0.039515 | $0.039515 | $0.037620 |
| `scoped-model-long` | $0.024945 | $0.024945 | $0.023248 |
| `scoped-holdout` | $0.010244 | $0.010244 | $0.009458 |

Holdout (counts only): n 15, correct 9, hard fail 0, own list $ 0.010244.

## Runs

| Plan | Status | Rows used | Replay mismatches | Cache misses | Cut by the run's stop |
| --- | --- | --- | --- | --- | --- |
| `prereg/scoped-rep-typed-plan.json` | completed | — | 0 | 0 | 0 |
| `prereg/scoped-rep-fixed-plan.json` | completed | — | 0 | 0 | 0 |
| `prereg/scoped-rep-model-plan.json` | completed | — | 0 | 0 | 0 |
| `prereg/scoped-rep-control-plan.json` | completed | — | 0 | 0 | 0 |
| `prereg/scoped-typed-short-plan.json` | completed | 39 | 0 | 0 | 0 |
| `prereg/scoped-fixed-short-plan.json` | completed | 39 | 0 | 0 | 0 |
| `prereg/scoped-model-short-plan.json` | completed | 39 | 0 | 0 | 0 |
| `prereg/scoped-control-short-plan.json` | completed | 39 | 0 | 0 | 0 |
| `prereg/scoped-typed-long-plan.json` | completed | 39 | 0 | 0 | 0 |
| `prereg/scoped-control-long-plan.json` | completed | 39 | 0 | 0 | 0 |
| `prereg/scoped-fixed-long-plan.json` | completed | 39 | 0 | 0 | 0 |
| `prereg/scoped-model-long-plan.json` | completed | 39 | 0 | 0 | 0 |
| `prereg/scoped-holdout-plan.json` | completed | — | 0 | 0 | 0 |
