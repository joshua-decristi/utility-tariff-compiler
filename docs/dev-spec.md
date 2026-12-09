# Energy-charge specification on GLM at reasoning effort high (dev)

Dev tune instances only (long documents). Exploratory: the same tune instances informed earlier choices, stage 1 is selected on outcome, and there is no multiplicity correction. Counts with Wilson 95% intervals; the one-sided exact McNemar test is reported and decides nothing. List $ is the reported tokens at the plans' price table; billed $ is what the provider recorded in each reply. Written by `uv run utc dev-spec-report` from the committed plans and runs at $0.

## 1. Settings and rules

C differs from A in four ways at once: an extra call, an energy-only task, evidence and translation checks fed into the retry, and the specification format with code translation. C against A therefore tests the arm, not the representation; first against final spec separates only the retry. The nearest energy-only control with typed output (the scoped energy part) read retrieved pages, not the whole document, so it does not separate the format either; the control that would is an energy-only typed-part call on the whole document (queued when expansion clause (a) fires).

- Model `z-ai/glm-5.3-flash` on `relace/fp4` (Relace), $0.0399 in and $0.0815 out per 1M tokens; reasoning effort high, max_tokens 32768, temperature 0.
- Spec prompt `prereg/energy-spec-prompt-v0.md` sha256 `9cb95392b5ed211ef07d75e4578cfe2c61b8029cbebf7be9be53f5af28bfa23b`.

Rules:

- **settings_rule.** Amendment 30. Every call runs on z-ai/glm-5.3-flash with the effort-high comparison's request settings exactly: reasoning {"effort": "high"}, max_tokens 32768, temperature 0, sample index 0, on relace/fp4 without fallbacks, priced at that comparison's table (amendment 28: 0.0399 input, 0.0815 output per 1M tokens). A plan is refused when these settings differ from the comparator plan's (prereg/reasoning-high-glm-long-plan.json). No new probe is run. max_tokens is never raised: a reply stopped at max_tokens is parsed as it is (a truncated spec fails its format and starts the retry; a final truncated spec is missing), counted. Every call is charged to the spec_refinement sub-budget ($1.50, formerly routing).
- **spec_rule.** One JSON object per instance stating the document's own structure, by reference and with evidence; it does not mirror RateProgram. A top-level meta key is dropped; unknown fields are refused; numbers are finite JSON numbers; ids are 1 to 32 characters of letters, digits, underscore, dot and hyphen. Evidence is {page >= 1, quote of at most 400 characters}. schedule: {name <= 120, first_page, last_page, evidence}. seasons (at most 12): {id, months 1..12} or {id, dates {start {month, day}, end {month, day}}}, exactly one, with evidence. periods (at most 48): {id, seasons (empty = all), daytypes from weekday, weekend, holiday (at least one), hours: 1 to 6 half-open 24-hour intervals [start, end] with 0 <= start <= 23, 1 <= end <= 24, start != end, start > end wrapping past midnight, or rest_of_day true (exactly one of the two), evidence}. tiers (at most 20): {id, order >= 1, to_kwh or size_kwh (at most one; neither = the last, unbounded tier), seasons (empty = all), basis month, day, per_kw or other, evidence}. rates (at most 100): {id, value >= 0, unit $/kWh or ¢/kWh, charge_class base, rider, adjustment, supply or unknown, seasons (empty = all), period id or null (all hours), tier id or null (every tier), label <= 80, evidence}. exceptions (at most 20): {id, text <= 300, rates, evidence}, not translated. cross_references (at most 20): {id, target <= 120, page or null, rates, evidence}, not translated. ambiguities (at most 20): {id, question <= 300, 2 to 4 readings <= 200 each, rates, evidence or null}; rates are translated as written and the ambiguity is counted.
- **check_rule.** Checks on a parsed spec and the document's pages, none reading the answer key. References: duplicate_id (an id used twice in one list); ref_unresolved (a season, period, tier or rate id that does not exist, or a rate naming seasons when none are defined); xref_page_out_of_range; schedule_pages_invalid (first_page after last_page, or outside the document). Evidence: a rate is checked as an energy_price constant and a tier's to_kwh or size_kwh as an energy_max constant by the provenance check (ok, zero_exempt, keyword_class_missing, value_not_in_quote, quote_not_on_page, no_quote, bad_page); every other item's quote, an unbounded tier's included, is located on its cited page (bad_page, else no_quote, else quote_not_on_page, else ok). hours_not_in_quote: an interval end point (24 read as 0) not named in its quote; months_not_in_quote: the first or last month of a maximal cyclic run of a season's months (or a dated season's start or end month) not named in its quote. rate_outside_schedule_pages: a base rate cited outside the schedule's pages. A spec passes every check when it has no reference code, every evidence code ok or zero_exempt, no hours, months or schedule-page code, and its translation is not refused. Checks are reported as rates (attempt 0 and final) and as signals; the model sees them only as retry lines.
- **translation_rule.** Code resolves a spec to energy cells (daytype weekday or weekend, month, hour), deterministically, and never stops at a refusal: an item with a dangling reference is skipped and every refusal is counted, in this order: ref_unresolved, season_months_overlap, season_months_missing, rest_of_day_conflict, period_overlap, tier_order_repeated, tier_bounds_inconsistent, tier_basis_unsupported, tier_season_mismatch, no_base_rate, cells_uncovered. Seasons: none defined is one season of all months; a dated season holds each month whose 15th day lies in its cyclic range (counted mid_month_rule when it starts or ends mid-month); seasons must partition the year. Periods: their seasons' months x daytypes x hours; holidays are dropped (counted); rest_of_day is the hours no explicit period of that season and daytype covers. Tiers: per season by order, upper bounds accumulating (to_kwh, else the previous bound plus size_kwh, else unbounded); a basis other than month is refused and listed as untranslatable. Prices: the sum of the base rates applying to each cell and tier position, cents read as dollars; equal duplicate base rates are both summed and counted, never refused. Every fully priced cell is kept, also when refused. Untranslatable items: a base rate named by an ambiguity, a non-month tier basis in a used tier list, a holiday-only period priced by a base rate. Non-base rates, exceptions, cross-references and ambiguities never change a price.
- **composition_rule.** The program the arm outputs is GLM effort high B2's final output with its energy component replaced. Translated: one energy period per distinct per-cell tuple of (upper bound, price, rate ids) over the cell's tier positions, each price a constant per summed base rate citing that rate's evidence (cents written in dollars when a tier mixes units); a tier summing more than 5 base rates gets one summed constant citing the first 5 rates (counted prices_summed); more than 48 distinct tuples refuses the composition (too_many_periods). Seasons are rebuilt from the month signature (B2's season of the month, the energy weekday and weekend rows) so B2's demand charges keep their months; B2's time-of-use demand rules are copied into the new seasons; fixed, minimum and demand charges, assumptions, unsupported and meta are kept. Not translated (refused, or too_many_periods): the strict arm has no energy component; the fallback row (descriptive only) keeps B2's program. B2 output not valid: the energy-only program when translated, else no program (compile_failed, no_output). Scored by the existing scorer, unchanged.
- **retry_rule.** The request is the spec prompt's system and open_book sections with the whole document behind [page N] markers; pages are scanned for instruction-like passages, logged and ignored. An attempt's problem lines, in order: format; schema; reference codes; evidence codes of base rates (value_not_in_quote, quote_not_on_page, no_quote, bad_page); translator refusals, a dangling id reported once as its reference line. Hour, month and schedule-page codes, keyword_class_missing, non-base items' evidence codes, the translator's counts and the composition's codes are reported only. Attempt 0 with any problem gets one retry shown the lines; a call with no reply is never retried within the job. The first spec is attempt 0's when it passed the schema; the final spec the latest attempt's that passed it.
- **record_rule.** Each job's record (runs/<run>/calls/<label>/energy_spec.json, git-ignored) holds ids, the stage, each attempt's status, cache key, cached flag, tokens, finish reason, charged and reserved $, route, error, parse reason and problem codes with counts, the calls in order, whether the first and final specs exist, cap refusals and completeness (every call ok or refused by the job's own cap): codes and numbers only, never a reply, a quote, page text or a value.
- **population_rule.** Population: the 39 instances of the effort-high comparison's GLM long plan (every long dev tune instance), in sha256(label) order. Never-solved: the long-document diagnosis' never-solved instances recomputed from the committed runs, refused unless their count is its summary's (19). Always-solved: the instances some arm scored and every arm that scored solved, refused unless their count is the summary's (9). The never-solved and always-solved sets include the oracle arms' rows, as the long-document diagnosis does: this is instance selection, not a system decision. Energy-only never-solved (the arm's ceiling): the never-solved instances where GLM effort high B2's output, re-scored from the response cache (refused when a status differs from the committed one), is incorrect in the energy component alone (expected 16). Categories are recomputed by code wherever used; plan files hold labels, order, stage, document numbers and only the category counts. No key of a committed plan file names a category, but the categories are readable from it in effect: stage-1 membership plus the document number gives each of its 12 labels' category exactly. So the committed stage-1 plan says, for 12 dev tune labels, whether every earlier arm was right on them. Accepted: dev tune only (never holdout), label ids and counts only (no document text, quote or answer-key value), and the same facts are already recomputable at $0 from the committed runs. The runner's validator never re-scores; the scorer and the report refuse a plan whose recorded category counts differ from the recomputed ones. Documents are numbered 1 to 7 by their first population label. Stage 1 (12): 8 never-solved, drawn from the energy-only set first, then 4 always-solved; within each set, documents in order of their first label of the set, one label per document per round, each document's labels in sha256(label) order. Representative: the comparator's long representative. Stage 2 (at most 27): the population labels not in stage 1, sha256(label) order, written only when the expansion rule says expand.
- **sequence_rule.** Representative run, then the stage-1 plan, the stage-1 run, its score and report, then the stage-2 plan (only on expand) and its run. Each plan starts only if its worst case (representative) or the smaller of its sized $ and its unfinished jobs' worst case (stage plans) fits min(its slice, the spec_refinement headroom); otherwise nothing is sent, no marker is written, and it and every later plan are not run. A run stopped by the slice or the ledger is a fair prefix (sha256(label) order), reported as partial, never resumed, and ends the sequence. If the representative's final spec is missing, paid work stops for the owner; no prompt revision is made from a paid reply.
- **facts_rule.** Analysis time only. A fact is (rate, tier upper bound) with the set of (daytype, month, hour) cells where it applies, from the answer key's canonical energy (equal consecutive tiers merged) or from the spec's resolved cells (partial when refused). A key fact matches a candidate fact when the rates agree within the contract's 4%, the bounds are equal (both unbounded, or within 1e-6 relative) and the cell sets are equal. Recall = matched key facts / key facts; precision = matched candidate facts / candidate facts; pooled, Wilson intervals. A nonzero key rate is present in a spec when it agrees with some spec rate value of any class (cents read as dollars) or with some summed price of the spec's resolved cells; value recall of the arm and of B2 uses their canonical energy rates. The round trip (answer key to spec by code, translated back) is reported on every population instance.
- **localisation_rule.** Analysis time only. Each wrong final output of the arm gets the first class that holds: no_spec; composition_execution (other_components: energy right, the bill differs elsewhere; refused: too_many_periods); translation (the spec's facts equal the key's, yet the composed energy differs or nothing runs); extraction (a nonzero key value not present in the spec); missing_provision (every value present, and the key varies between months, within a month or across tiers where the spec's covered cells are constant, with a witness pair among the covered cells); association (otherwise; sub-kind charge_class, season, period, tier or other from the first unmatched key fact). Limit of translation: facts come from the resolved spec, so a translator fault on a construct the round trip does not exercise (dated seasons, rest_of_day, size_kwh, cents, holidays) shows as extraction, missing_provision or association; each located output whose spec uses one is flagged outside round trip, and each whose translation was refused is flagged translator refused; classes are reported with and without each flag. Possible label issue (a flag): the final spec passes every check and prices a key cell at another value; sub-flag when the key value is printed on no schedule page. Counts only.
- **cost_rule.** List $ of an ok attempt: its reported tokens at the table's prices, cached attempts counted. The arm's own $ is its job's ok attempts; its $ per compilation adds GLM effort high B2's attempts on the instance at the same table (the arm needs B2's output); the fallback row has the arm's cost. Billed $: each cached reply's reported cost.
- **worst_case_rule.** A job's worst case is one call and one retry at max_tokens 32768 on the spec request's estimated prompt, the retry carrying the request, a reply at max_tokens and the spec prompt's retry section, at the table's prices. The per-instance cap is the largest job worst case rounded up to $0.0001; the plan's worst case is their sum. The representative plan's slice is its worst case rounded up to the cent, at most $1.50.
- **sizing_rule.** A job's measured $ is its ok attempts' $ at the larger of charge and list price; a job with a failed attempt is measured at its worst case, one with a call refused by its own cap at its ok $ plus its worst case. Sizing refuses when the representative plan or run is missing or stopped short, or live charges pass 1.01 times their list $. Stage 1: projected = 1.5 x the representative's measured $ x the stage-1 request estimates summed / the representative's estimate; available = $1.50 - the representative spend; refused stage1_unaffordable when projected passes available; its sized $ is projected, its slice available. Stage 2: projected(N) = 1.5 x the mean measured $ of the sent stage-1 jobs x the first N stage-2 estimates summed / their mean estimate; available = $1.50 - the representative and stage-1 spend; N = 27 if it fits, else the largest N >= 10 that fits, else refused stage2_unaffordable. Shrink order: stage-2 N down to 10, then no stage 2; stage 1 is never shrunk. Sizing reads no correctness.
- **resolver_rule.** A resolver (one isolated call per ambiguity, its own row) is built only in a later step, and only if at least 3 of the 12 stage-1 instances have a final spec holding an untranslatable item (a base rate named by an ambiguity, a tier basis the program cannot hold, a holiday-only period priced by a base rate). Translator refusals and too_many_periods are not in the trigger; their count (final specs refused) is reported beside it.
- **report_rule.** Dev tune only, exploratory, no multiplicity correction, Wilson 95% on every rate. P: the arm's stage instances scored and sent in the arm (cut jobs counted), in GLM effort high B2 and in model-defined scopes; the representative enters money and runs only. The arm differs from B2 in four ways at once (an extra call, an energy-only task, checks fed into the retry, and the specification format with code translation), so the arm against B2 tests the arm, not the representation; first against final spec separates only the retry; no sentence credits the format with a gain. Before a stage plan is scored, P is empty and nothing replaces it: the planned stage-1 counts are shown, labelled planned, the arm not run. Contents: settings and rules; feasibility (round trip, facts, the arm's ceiling); stages by document number; the scorecard; accuracy, energy correct, regressions and gains, one-sided exact McNemar against B2 deciding nothing; spec fact precision and recall and the fact recall of B2 and the arm; failure location with and without each flag; checks as rates and signals; translation counts and the resolver trigger; the expansion rule and money. No label, document hash or quote on any page.
- **expansion_rule.** Evaluated on stage 1 only, and only when the stage-1 run's marker is completed (otherwise no expansion: stage 1 did not complete). Expand to the remaining 27 long tune instances when (a) the arm is correct on at least 2 of the 8 never-solved instances, in at least 2 different documents, and wrong on none of the 4 always-solved; or (b) the final spec's pooled fact recall over the 12 instances is at least 80%. Why: every stage-1 never-solved instance is inside the arm's ceiling; solves are not independent within a document, so (a) needs two documents (at most about 3.5% by luck at a 5% per-instance rate); an always-solved regression is a real warning. (b) is the localisation clause: at 80% recall the remaining failures sit in translation or composition. For scale, GLM effort high B2's own fact recall on the planned stage 1 is 7/26 (3/22 on its never-solved instances, 4/4 on its always-solved), so 80% means 21 of those 26 key facts. A no closes the work on stage 1. When (a) fires, an energy-only typed-part call on the whole document (the scoped prompt's calendar and energy kinds, its energy composed as the arm's) is queued for the owner before any sentence credits the representation; on attempt 0 only the format and the code translation then differ.
- **failure_rule.** Never retried shorter. A reply cut off at max_tokens (finish_reason length) is scored as it parses (a hard fail if it does not, after B2's one schema retry). A call that fails for time (the client's deadline) or any error other than a provider outage leaves its output missing: compile_failed, a hard fail. A provider outage (an HTTP 5xx or no-endpoint error) is retried later, as for the existing arms: the run is resumed once with --resume (finished calls replay at $0) only if every failed call in its summary is an outage, since a resume re-sends every failed call. Whatever is still failed is scored with --allow-incomplete and counted in the summary.

## 2. Feasibility

- The answer key's energy projects to facts on 39/39 population instances; 79 facts; facts per instance: 1 16, 2 14, 3 5, 5 4.
- Energy by hour: flat 28, time-of-use 11; weekend differs from weekday 10; distinct monthly patterns: 1 20, 2 19; multi-price tiers 4. Other components: fixed 39, flat demand 12, time-of-use demand 1.
- Key energy values printed in their document (as printed, or ¢↔$): 100.0% (79/79; 95.4–100.0%).
- Round trip (answer key to spec by code, translated and composed back): 100.0% (39/39; 91.0–100.0%).
- A's value recall: never-solved 40.4% (21/52; 28.2–53.9%); the rest 77.8% (21/27; 59.2–89.4%). A's fact recall on the planned stage 1 (the scale of the expansion rule's recall clause): 7/26 (never-solved 3/22, always-solved 4/4).
- C's ceiling (A's output wrong in energy alone): never-solved 84.2% (16/19; 62.4–94.5%), by document 1 9, 5 7; every population instance (A correct, or wrong in energy alone) 92.3% (36/39; 79.7–97.3%).

## 3. Stages

P (paired instances): 12; jobs cut by the run's stop: 0.

| Stage | Source | Document | Never-solved, energy only | Never-solved, other | Always-solved | Other | Paired |
| --- | --- | --- | --- | --- | --- | --- | --- |
| stage1 | completed | 1 | 4 | 0 | 0 | 0 | — |
| stage1 | completed | 5 | 4 | 0 | 0 | 0 | — |
| stage1 | completed | 6 | 0 | 0 | 2 | 0 | — |
| stage1 | completed | 7 | 0 | 0 | 2 | 0 | — |
| stage1 | completed | all | 8 | 0 | 4 | 0 | 12 |

## 4. Scorecard

C: first output is the retry baseline's final output with its energy from the spec's attempt 0; final output is the retry baseline's final output with its energy from the latest spec that passed its schema; flagged when the spec's attempt 0 failed its format, schema, reference, evidence or translation checks, or got no reply. C's $ includes A's calls on the instance (C needs A's output).

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Own $ / instance | Billed $ / correct | Calls stopped at max_tokens | Reasoning tokens / instance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A: GLM effort high B2, whole document (primary) | 12 | 33.3% (4/12; 13.8–60.9%) | 33.3% (4/12; 13.8–60.9%) | 25.0% (2/8; 7.1–59.1%) | 0.0% (0/4; 0.0–49.0%) | 0.0% (0/8; 0.0–32.4%) · r→w 0 | — | 100.0% (12/12; 75.8–100.0%) | — | $0.001573 | $0.004720 | $0.001573 | $0.004507 | 0 | 903.166666667 |
| B: Model-defined scopes (segmented; the existing workers' pages) | 12 | 27.3% (3/11; 9.7–56.6%) · 1 left out | 33.3% (4/12; 13.8–60.9%) | 12.5% (1/8; 2.2–47.1%) · 1 left out | 100.0% (3/3; 43.9–100.0%) · 1 left out | 0.0% (0/8; 0.0–32.4%) · r→w 0 · 1 left out | — | 91.7% (11/12; 64.6–98.5%) | — | $0.001532 | $0.004597 | $0.000635 | $0.001782 | 0 | 1906.333333333 |
| C: Energy spec, whole document | 12 | 33.3% (4/12; 13.8–60.9%) | 33.3% (4/12; 13.8–60.9%) | 100.0% (8/8; 67.6–100.0%) | 0.0% (0/4; 0.0–49.0%) | 0.0% (0/8; 0.0–32.4%) · r→w 0 | — | 100.0% (12/12; 75.8–100.0%) | — | $0.004332 | $0.012995 | $0.002758 | $0.012012 | 0 | 2648.75 |

Dashes and left-out instances:

- B2 does not abstain: every output is returned: A: GLM effort high B2, whole document (primary) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)
- a sub-task that feeds a later sub-task's context was retried and its part changed, so no sub-task's attempt 0 saw the first parts together: B: Model-defined scopes (segmented; the existing workers' pages) (First-attempt accuracy, Error detection, False flags, Correction)
- the scoped arms do not abstain: every assembled output is scored: B: Model-defined scopes (segmented; the existing workers' pages) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)
- the energy-spec arm does not abstain: every composed output is scored: C: Energy spec, whole document (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)

## 5. Accuracy

### All

| Row | n | Correct | Energy correct | Regressions | Gains | McNemar one-sided p | Output tokens / instance | $ / compilation | $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A: GLM effort high B2, whole document (primary) | 12 | 33.3% (4/12; 13.8–60.9%) | 33.3% (4/12; 13.8–60.9%) | — | — | — | 1814.75 | $0.001573 | $0.004720 |
| B: Model-defined scopes (segmented; the existing workers' pages) | 12 | 33.3% (4/12; 13.8–60.9%) | 33.3% (4/12; 13.8–60.9%) | 0 | 0 | 1.0000 | 2793.5 | $0.001532 | $0.004597 |
| C: Energy spec, whole document | 12 | 33.3% (4/12; 13.8–60.9%) | 33.3% (4/12; 13.8–60.9%) | 0 | 0 | 1.0000 | 6817.166666667 | $0.004332 | $0.012995 |
| C/fb: Energy spec, B2 energy kept when untranslated | 12 | 33.3% (4/12; 13.8–60.9%) | 33.3% (4/12; 13.8–60.9%) | 0 | 0 | 1.0000 | 6817.166666667 | $0.004332 | $0.012995 |

### Never solved

| Row | n | Correct | Energy correct | Regressions | Gains | McNemar one-sided p | Output tokens / instance | $ / compilation | $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A: GLM effort high B2, whole document (primary) | 8 | 0.0% (0/8; 0.0–32.4%) | 0.0% (0/8; 0.0–32.4%) | — | — | — | 2295.125 | $0.001864 | — |
| B: Model-defined scopes (segmented; the existing workers' pages) | 8 | 0.0% (0/8; 0.0–32.4%) | 0.0% (0/8; 0.0–32.4%) | 0 | 0 | 1.0000 | 3662.0 | $0.001742 | — |
| C: Energy spec, whole document | 8 | 0.0% (0/8; 0.0–32.4%) | 0.0% (0/8; 0.0–32.4%) | 0 | 0 | 1.0000 | 9690.125 | $0.005488 | — |
| C/fb: Energy spec, B2 energy kept when untranslated | 8 | 0.0% (0/8; 0.0–32.4%) | 0.0% (0/8; 0.0–32.4%) | 0 | 0 | 1.0000 | 9690.125 | $0.005488 | — |

### Always solved

| Row | n | Correct | Energy correct | Regressions | Gains | McNemar one-sided p | Output tokens / instance | $ / compilation | $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A: GLM effort high B2, whole document (primary) | 4 | 100.0% (4/4; 51.0–100.0%) | 100.0% (4/4; 51.0–100.0%) | — | — | — | 854.0 | $0.000991 | $0.000991 |
| B: Model-defined scopes (segmented; the existing workers' pages) | 4 | 100.0% (4/4; 51.0–100.0%) | 100.0% (4/4; 51.0–100.0%) | 0 | 0 | 1.0000 | 1056.5 | $0.001113 | $0.001113 |
| C: Energy spec, whole document | 4 | 100.0% (4/4; 51.0–100.0%) | 100.0% (4/4; 51.0–100.0%) | 0 | 0 | 1.0000 | 1071.25 | $0.002020 | $0.002020 |
| C/fb: Energy spec, B2 energy kept when untranslated | 4 | 100.0% (4/4; 51.0–100.0%) | 100.0% (4/4; 51.0–100.0%) | 0 | 0 | 1.0000 | 1071.25 | $0.002020 | $0.002020 |

### Other

| Row | n | Correct | Energy correct | Regressions | Gains | McNemar one-sided p | Output tokens / instance | $ / compilation | $ / correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A: GLM effort high B2, whole document (primary) | 0 | 0/0 | 0/0 | — | — | — | — | — | — |
| B: Model-defined scopes (segmented; the existing workers' pages) | 0 | 0/0 | 0/0 | 0 | 0 | 1.0000 | — | — | — |
| C: Energy spec, whole document | 0 | 0/0 | 0/0 | 0 | 0 | 1.0000 | — | — | — |
| C/fb: Energy spec, B2 energy kept when untranslated | 0 | 0/0 | 0/0 | 0 | 0 | 1.0000 | — | — | — |

## 6. Spec facts

| Document | n | First spec recall | First spec precision | Final spec recall | Final spec precision | A fact recall | C fact recall | Spec value recall | A value recall | C value recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 12 | 15.4% (4/26; 6.2–33.5%) | 100.0% (4/4; 51.0–100.0%) | 26.9% (7/26; 13.7–46.1%) | 53.8% (7/13; 29.1–76.8%) | 26.9% (7/26; 13.7–46.1%) | 26.9% (7/26; 13.7–46.1%) | 30.8% (8/26; 16.5–50.0%) | 50.0% (13/26; 32.1–67.9%) | 30.8% (8/26; 16.5–50.0%) |
| 1 | 4 | 0.0% (0/10; 0.0–27.8%) | 0/0 | 30.0% (3/10; 10.8–60.3%) | 42.9% (3/7; 15.8–75.0%) | 30.0% (3/10; 10.8–60.3%) | 30.0% (3/10; 10.8–60.3%) | 30.0% (3/10; 10.8–60.3%) | 40.0% (4/10; 16.8–68.7%) | 30.0% (3/10; 10.8–60.3%) |
| 5 | 4 | 0.0% (0/12; 0.0–24.2%) | 0/0 | 0.0% (0/12; 0.0–24.2%) | 0.0% (0/2; 0.0–65.8%) | 0.0% (0/12; 0.0–24.2%) | 0.0% (0/12; 0.0–24.2%) | 8.3% (1/12; 1.5–35.4%) | 41.7% (5/12; 19.3–68.0%) | 8.3% (1/12; 1.5–35.4%) |
| 6 | 2 | 100.0% (2/2; 34.2–100.0%) | 100.0% (2/2; 34.2–100.0%) | 100.0% (2/2; 34.2–100.0%) | 100.0% (2/2; 34.2–100.0%) | 100.0% (2/2; 34.2–100.0%) | 100.0% (2/2; 34.2–100.0%) | 100.0% (2/2; 34.2–100.0%) | 100.0% (2/2; 34.2–100.0%) | 100.0% (2/2; 34.2–100.0%) |
| 7 | 2 | 100.0% (2/2; 34.2–100.0%) | 100.0% (2/2; 34.2–100.0%) | 100.0% (2/2; 34.2–100.0%) | 100.0% (2/2; 34.2–100.0%) | 100.0% (2/2; 34.2–100.0%) | 100.0% (2/2; 34.2–100.0%) | 100.0% (2/2; 34.2–100.0%) | 100.0% (2/2; 34.2–100.0%) | 100.0% (2/2; 34.2–100.0%) |

## 7. Failure location

Wrong C final outputs: 8. Facts come from the resolved spec, so a translator fault on a construct the round trip does not exercise (dated seasons, rest_of_day, size_kwh, cents, holidays) shows as extraction, missing provision or association, not translation; the outside-round-trip flag marks those outputs.

| Class | n | Outside round trip (with / without) | Translator refused (with / without) |
| --- | --- | --- | --- |
| no_spec | 4 | 0 / 4 | 0 / 4 |
| composition_execution | 0 | 0 / 0 | 0 / 0 |
| translation | 0 | 0 / 0 | 0 / 0 |
| extraction | 4 | 2 / 2 | 0 / 4 |
| missing_provision | 0 | 0 / 0 | 0 / 0 |
| association | 0 | 0 / 0 | 0 / 0 |

- Composition sub-kinds: —.
- Association sub-kinds: —.
- Possible label issue: 2; of them, key value off the schedule pages: 0.

## 8. Checks

Attempt 0: 4 specs; passes every check 25.0% (3/12; 8.9–53.2%).
- schedule (4 items): ok 100.0% (4/4; 51.0–100.0%)
- rates (4 items): ok 100.0% (4/4; 51.0–100.0%)
- exceptions (9 items): ok 88.9% (8/9; 56.5–98.0%), quote_not_on_page 11.1% (1/9; 2.0–43.5%)
- ambiguities (2 items): ok 100.0% (2/2; 34.2–100.0%)

Final: 8 specs; passes every check 41.7% (5/12; 19.3–68.0%).
- schedule (8 items): ok 87.5% (7/8; 52.9–97.8%), quote_not_on_page 12.5% (1/8; 2.2–47.1%)
- seasons (6 items): ok 100.0% (6/6; 61.0–100.0%)
- periods (6 items): quote_not_on_page 100.0% (6/6; 61.0–100.0%)
- tiers (2 items): ok 100.0% (2/2; 34.2–100.0%)
- rates (70 items): keyword_class_missing 1.4% (1/70; 0.3–7.7%), ok 71.4% (50/70; 59.9–80.7%), quote_not_on_page 15.7% (11/70; 9.0–26.0%), value_not_in_quote 1.4% (1/70; 0.3–7.7%), zero_exempt 10.0% (7/70; 4.9–19.2%)
- exceptions (16 items): ok 93.8% (15/16; 71.7–98.9%), quote_not_on_page 6.2% (1/16; 1.1–28.3%)
- cross_references (1 items): ok 100.0% (1/1; 20.7–100.0%)
- ambiguities (6 items): ok 100.0% (6/6; 61.0–100.0%)

As signals: of wrong C outputs, flagged on attempt 0 100.0% (8/8; 67.6–100.0%), final spec failing a check or missing 75.0% (6/8; 40.9–92.9%); of correct ones, 0.0% (0/4; 0.0–49.0%) and 25.0% (1/4; 4.6–69.9%).

| Code (final spec) | Among wrong | Among correct |
| --- | --- | --- |
| keyword_class_missing | 12.5% (1/8; 2.2–47.1%) | 0.0% (0/4; 0.0–49.0%) |
| quote_not_on_page | 25.0% (2/8; 7.1–59.1%) | 25.0% (1/4; 4.6–69.9%) |
| value_not_in_quote | 12.5% (1/8; 2.2–47.1%) | 0.0% (0/4; 0.0–49.0%) |

## 9. Translation

- Final specs 8; translator refusals: —.
- Counts: mid_month_rule 0, holiday_dropped 2, duplicate_rate 0; prices summed 0; too many periods 0; untranslatable items 9 in 6 final specs.
- Resolver trigger (stage 1): 6 of 12 final specs hold an untranslatable item (fires at 3): fired; final specs refused by the translator or the composition, not in the trigger: 0.

## 10. Expansion, money and runs

- Expansion: no (rule not met). Never-solved correct 0 in 0 documents (by document: —); always-solved wrong 0; final spec pooled fact recall 7/26.

Sub-budget $1.50.
- stage1 sizing: rep_usd $0.003348, representative_spend_usd $0.003348, available_usd $1.496652, sized_usd $0.060637

| Run | List $ | Ledger charge $ | Provider billed $ |
| --- | --- | --- | --- |
| `energy-spec-rep` | $0.003348 | $0.003348 | $0.003003 |
| `energy-spec-stage1` | $0.029752 | $0.029752 | $0.027015 |

| Plan | Status | Rows | Replay mismatches | Cache misses | Cut by the run's stop |
| --- | --- | --- | --- | --- | --- |
| `prereg/energy-spec-rep-plan.json` | completed | 1 | 0 | 0 | 0 |
| `prereg/energy-spec-stage1-plan.json` | completed | 12 | 0 | 0 | 0 |
| `prereg/energy-spec-stage2-plan.json` | not written | — | — | — | — |
