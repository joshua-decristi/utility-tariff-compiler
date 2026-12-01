# Choices the code makes that the spec does not (for owner ratification)

Status of every item: **applied by default, ratification delegated** (hillclimb v6: "do not stop to ask"). Sources:
`progress.md` ("Decisions and interpretations", "Deviations from spec"), `DECISIONS.md` (Q2–Q5), ADR-004, ADR-007,
ADR-009, and the choices made in M1.5. Changing any of them after `prereg-v0` is the owner's (R3).

## GT-R filter (`FILTER_VERSION = gtr-role-1`)

| # | Choice | Where |
| --- | --- | --- |
| F1 | Descriptor `schedule_code` = whitespace/case-normalized full URDB `name`; variant keys `phasewiring`, `voltagecategory` (a shorter token makes PNM 1A collide with its WHEV sibling) | `bench/build.py` |
| F2 | Collisions: same doc + same descriptor compared by canonical program hash; identical → one instance (`duplicate`), different → all excluded (`collision`); an unscorable record counts as distinct. Duplicate keeper: best status (gtr > gtr_unknown > excluded), then lowest label | `bench/build.py` |
| F3 | Tier maxima match on the cumulative value or the block size next to the small-quantity lexicon | `bench/gtr.py` |
| F4 | Roles: a unit right after the number decides; otherwise every lexicon class in a 60-before / 25-after window on the same line. Zero prices not matched. Cents only with `¢`/"cents" right after the number (FPL-style ¢ tables fail alignment; not widened after seeing yield) | `bench/lexicon.py` |
| F5 | Presence: a season boundary is present if the month on either side is printed; an hour boundary if the start (h:00) or end ((h−1):59) is printed; no month/clock pattern in the region → `unknown` | `bench/gtr.py` |
| F6 | The hour regex accepts a bare 4-digit number for hours ≥ 10 ("Over 1000 kWh" reads as 10:00), biasing presence toward `present` (DECISIONS Q2). Not changed | `bench/lexicon.py:121` |
| F7 | Presence rates over one population: records that passed alignment, before collision/duplicate/not_runnable (DECISIONS Q4) | `bench/build.py::yields` |
| F8 | Annual minimum charges, blank-unit fixed charges and reactive-power charges are lossy | `engine/canon.py` |
| F9 | `multiple_sources` (two URLs in `source`) excluded before fetching | `data/corpus.py` |
| F10 | Token cap 150k with tokens ≈ UTF-8 bytes / 4 | `data/extract.py` |
| F11 | Fetch User-Agent `Mozilla/5.0 (compatible; utility-tariff-compiler/0.1; research benchmark)`, one `--retry-failed` pass (Duke Energy 403s) | `data/fetch.py` |

## Scoring (`SCORING_VERSION = urdbjson-contract-1`, `ENGINE_VERSION = pysam-7.1.1/rates-1/timed`)

| # | Choice | Where |
| --- | --- | --- |
| S1 | Base convention: `adj` and `sell` dropped on both sides; PySAM inputs built directly (PySAM's converter adds `adj`) | `engine/canon.py` |
| S2 | Padding adopts the breakpoints of multi-price periods for single-price periods (bill-neutral); different breakpoints in one month → `non_padable` | `engine/canon.py` |
| S3 | Panel ε from the larger of the two bills (symmetric) | `engine/contract.py` |
| S4 | |Δp|_min also includes 4% × the smallest nonzero price (flat programs) | `engine/contract.py` |
| S5 | `contract.score` = bill comparison + §13.0 materiality; a bill-identical re-encoding is plain correct, not an immaterial error (DECISIONS Q5) | `engine/contract.py` |
| S6 | Demand probes: one spike per (daytype, demand period); **no demand-tier probes; top rung not capped at the applicability range** (ADR-004 open deviations; DECISIONS Q3) | `engine/contract.py` |
| S7 | Probe base = the sector's first panel profile; profiles scaled into applicability ranges (0.9 × max, 1.1 × min) | `engine/contract.py` |
| S8 | EV panel variants use a synthetic evening L2 overlay (ResStock has no EV end use) | `engine/panels.py` |
| S9 | Sensitivity summary: unlabeled rows fail their side of the gate; examples about non-dev items keep ID + reason code only | `engine/sensitivity.py`, `pipeline.py` |
| S10 | Compute gate: cold timing pooled over distinct (program, job) rows in the bill cache; 8 h budget; test count = test GT-R instances + 100 | `engine/sensitivity.py` |

## Split and benchmark

| # | Choice | Where |
| --- | --- | --- |
| B1 | Split strata = (GT-R instance-count bucket, dominant complexity); unknown-only utilities form their own stratum; systematic sampling with a seeded offset (`utc-split-v1`) | `bench/split.py` |
| B2 | Overlay (M1.5): every utility in `preinspected.json` that split-v0 put in test moves to dev (803, 9094, 15500, 18429). "Opened individually" = document text or record values appeared in a tool result; names or hashes in listings do not count (7 test utilities listed only, not moved) | `bench/split.py`, `bench-v0/preinspected.json` |
| B3 | `utc inspect` refuses a document if *any* utility citing it is not dev, and anything it cannot place (unknown label, utility outside the split) | `viewer.py` |
| B4 | Sensitivity artifact (`bench-v0/sensitivity.json`) was computed on split-v0 dev (66 records) and is not re-run on the overlaid dev | — |
| B5 | Book = ≥20 pages or ≥10 distinct schedules citing the doc; GT-L candidate = all distinctive numbers in one unique 5-page window | `bench/books.py` |
| B6 | The engine is not a pool shared across processes (each process spawns up to cpu−1 workers) | `engine/engine.py` |

## Paid calls (M1.5)

| # | Choice | Where |
| --- | --- | --- |
| P1 | Pinned endpoint per model = the endpoint whose price equals the listing's model-level price: GLM `relace/fp4` (0.0356 / 0.0815), DeepSeek `wafer/us` (0.051 / 0.567). DeepSeek has a cheaper endpoint (`baidu/fp8`, 0.0507 / 0.2028) that is not pinned | `llm/models.py`, ADR-009 |
| P2 | Ledger is a new file (`data/cache/ledger-openrouter.sqlite`) starting at $0; M1's OpenCode ledger (0 calls, $0) is kept and reported separately by `utc ledger` | `paths.py`, `cli.py` |
| P3 | Sub-budget names `spike`, `dev_runs`, `unallocated`; any other experiment is refused | `llm/ledger.py` |
| P4 | Prompt-token estimate = UTF-8 bytes / 2 + 16 per message (over-reserves); the probe stops paid work if real prompt tokens exceed it | `llm/client.py`, `llm/probe.py` |
| P5 | Probes are charged to `spike`, use temperature 0, bypass the cache read, and (amendment 1) send their model's spike reasoning setting from the plan with `max_tokens` GLM 1024 / DeepSeek 256 | `llm/probe.py`, `prereg/p05-plan.json` |
| P6 | P0.5 plan: GLM sample 0 and DeepSeek at temperature 0.0, GLM samples 1–2 at 0.7, closed-book GLM at 0.0; `max_tokens` and reasoning per model (amendment 1: GLM effort "low" with 16384, DeepSeek disabled with 4096); selection seed `utc-p05-v1`, ≤3 instances per utility, ≤2 per document; prompt overhead estimate 3,000 tokens | `bench/plan.py`, `prereg/p05-plan.json` |
| P7 | `usage: {"include": true}` is sent on every request so the provider cost is reported | `llm/client.py` |

## Added in M2 (P0.5-P0.7 tooling; spec silent or under-specified)

| # | Choice | Where |
| --- | --- | --- |
| M1 | Spike prompt: whole document with `[page N]` markers; target given as utility, EIA ID, sector and URDB `name`; "base" defined as charges printed on the schedule itself, excluding lines labeled rider, adjustment, fuel, purchased power, supply, surcharge, tax or fee (spec §7.2 wording plus "purchased power, surcharge, tax, fee") | `prereg/p05-prompt.md` |
| M2 | Spike output: URDB v8 fields only (fixed, minimum, energy, TOU demand, flat demand), dollars, one citation `{path (JSON Pointer), page, quote, op?}` per rate, tier max, fixed and minimum charge; closed-book replies give `citations: []` | `prereg/p05-prompt.md`, `spike/parse.py` |
| M3 | Runner: refuses a non-dev instance or a document cited by any non-dev utility before loading anything; refuses with uncommitted changes under src/, prereg/, pyproject.toml, uv.lock; a `started` marker may be resumed (same commit and plan) after an outage, finished calls replaying from the cache at $0; a `completed` marker always refuses | `spike/run.py` |
| M4 | Scoring: a reply with no verdict (no output, parse failure, unscorable, PySAM error) is `compile_failed` = incorrect at full coverage | `spike/score.py` |
| M5 | V2 citation check: quote verbatim on the cited page after collapsing whitespace; value equal to a number in the quote as printed or as cents→dollars; with `"op": "sum"`, 2-3 numbers in the quote may sum to it. The keyword-neighbourhood clause is not checked in P0.6 | `spike/score.py` |
| M6 | V4 quantization: 0 if the tolerance ratio ≤ 1, else floor(ratio); no runnable comparator = worst | `spike/score.py` |
| M7 | Closed-book recall: nonzero GT constants (rates, tier maxima, fixed, minimum) matched within 1e-9 relative at the same component and tier index at some hour (month for flat demand) where GT uses that period | `spike/score.py` |
| M8 | convention_mismatch: incorrect runnable reply with GT's tier maxima at every hour, every differing price higher than GT's by one printed number or a sum of two (to 5e-7 $) | `spike/score.py` |
| M9 | Go/no-go: headroom row uses the higher sample-0 rate of the two models; the verifier row cannot reach Stop while V5 is unbuilt; yield rows for all documents and for live-fetched only (a doc fetched live from any URL counts as live) | `spike/gonogo.py` |
| M10 | H1 MDE: Connor (1987) McNemar formula, alpha 0.05 two-sided, power 0.8, n = GT-R test instances, psi = GLM sample 0 vs 1 discordance on dev (same-model proxy) plus 0.1/0.2/0.3; H4 floor projected from dev error rates of B2-GLM, B2-DeepSeek and loop-GLM (= B2-GLM) | `spike/score.py` |

## Added in M3 (IR v0, importer, B1/B2, V0-V2, V5; spec silent or under-specified)

| # | Choice | Where |
| --- | --- | --- |
| I1 | IR v0 shape (ADR-001): energy and TOU demand each own a list of period names covering every cell once; flat demand keyed by seasons (a season without an entry has no flat charge); `hours` half-open with wrap; tier `prices` summed over base constants of one unit | `ir/model.py`, `ir/project.py` |
| I2 | V0 strictness: unknown fields refused, numbers must be JSON numbers, `charge_class` defaults to `base`, `provenance` defaults to empty (a missing citation is a V2 failure, not a V0 failure), a program without any component fails V0, caps 48 periods / 1,152 rules / 20 tiers / 5 spans | `ir/model.py` |
| I3 | V1 non-negative applies to base constants only (DECISIONS Q23); V1 does not flag a component period without rules | `verify/v1.py` |
| I4 | V2: quote located by its whitespace-separated tokens in order; value forms as printed or in the constant's currency (¢/$); `sum` = 1-3 occurrences, same page, same cents mark, exact; `unit_conversion` = printed × {365/12, 1/12, 0.01, 100, 0.01×365/12, 0.01/12} to half a unit in the value's last decimal (at least 2 decimals); keyword class = the lexicon's role window (`classify`) for prices and charges, small-quantity adjacency for tier maxima; zero values exempt and counted (DECISIONS Q24). **`sum` changed by AMENDMENTS.md amendment 3**: the summands are the ≤3 cited spans, one number each, a span holding ≤8 numbers (Q28) | `verify/v2.py` |
| I5 | V5 load: the sector's first panel profile (the probe base) with applicability scaling; EIA-861 2025 bundled revenue/sales summed over states and parts (Q26); abstain without a price | `verify/v5.py`, `data/eia861.py` |
| I6 | B2 = attempt 0 (= B1) plus at most **one** V0/V1 retry carrying the previous reply and the failed checks (codes and locations, no input values); B2's output = its latest attempt with a reply (DECISIONS Q25) | `compiler/baselines.py` |
| I7 | IR prompt `prereg/m3-ir-prompt.md`: the P0.5 base definition verbatim, provenance contract per number, one invented example (checked V0/V1-clean by a test), a retry section | `prereg/m3-ir-prompt.md` |
| I8 | Dev-run plan `prereg/m3-dev-plan.json`: dev GT-R with documents ≤ 20k tokens (the P0.5 limit), label order, 74 instances / 42 docs / 15 utilities (39 over the limit); both models sample 0 at temperature 0.0 with amendment-1 settings; experiment `dev_runs`, run slice $1.00, worst case $0.757093 | `devrun/plan.py` |
| I9 | Scoring GT through importer -> IR -> P (spec §7.3 diagram), with the raw-leg equality recorded per row; hard fail = no runnable program, V0 or V1 failure; S without V4 = (hard_fail, V2 failures, V5 flag) | `devrun/score.py` |
