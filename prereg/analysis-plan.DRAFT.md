# Analysis plan: DRAFT for the owner (not the committed analysis plan)

Drafted 2026-12-03. This file is **not** `prereg/analysis-plan.md`. `utc target-run` refuses to run on the test split
until the owner writes and commits that file and sets `UTC_ALLOW_TEST=1` in the shell that runs it. Nothing in this
draft touched the test split: every number it names is dev, and the method was rehearsed on dev tune instances only
(`utc dev-rehearsal`, `docs/dev-rehearsal.md`, marked "DEV REHEARSAL, not a result").

## 0. Open owner choices (decide before committing the plan)

Each has a default; the default is what this draft assumes. They come from the owner queue in force on 2026-12-03.

| # | Choice | Default assumed here |
| - | ------ | -------------------- |
| 1 | **Code Mode.** The owner approved the sandbox (`docs/adr/ADR-003-sandbox.md`: a fresh Docker container per instance on OrbStack, image pinned by digest) and Code Mode ran on dev: 46.9% correct on the 98 tune instances, 3 of 15 on the holdout (`runs/code-mode-tune/score.json`, `runs/code-mode-holdout/score.json`, `docs/dev-code-mode.md`). Run it on test, or leave it out? | Run once, at the settings of `prereg/code-mode-holdout-plan.json`, as a descriptive arm. |
| 2 | **The critic signal.** The workers' critic is a new, separately reported signal: on dev tune, AUROC 0.768 for the critic alone against 0.548 for the pinned S without V4 (`docs/dev-workers.md`). Confirmatory, secondary, or descriptive on test? | Descriptive only; H4 stays on the pinned S and S'. |
| 3 | **Embedding search.** Keyword page recall at k = 10 is under the 90% floor on dev (`runs/dev-retrieval/recall.json`). Build embedding retrieval before the test run? | Not built; the retrieval arm uses BM25 at k = 5. |
| 4 | **Agent and locator limits.** Agent: 20 tool calls, $0.01 list price and 600 s per job, one list-price cap for every model. Workers: locator 8 steps and $0.002, critic 3 steps and $0.003, $0.013 per instance. | As committed in `prereg/agent-holdout-plan.json` and `prereg/workers-holdout-plan.json`. |
| 5 | **Q19: Wayback-recovered documents.** 20 of the 123 answer-key documents come from Wayback. | Both rows reported: all documents, and live-fetched only. |
| 6 | **Q2: the filter's hour pattern** reads "1000 kWh" as 10:00, biasing the presence check toward "present". A fix is a new filter version and a re-run. | Unchanged (frozen filter). |
| 7 | **Q9: 7 test utilities seen by name only.** Move them to dev (26 test utilities left)? | Not moved. |
| 8 | **Long documents for DeepSeek and Qwen** (dropped on dev by the shrink rule). | Whole-document arm on long documents runs GLM only. |
| 9 | **The dev holdout lock.** | Stays on; it does not affect the test run. |
| 10 | **Squash history before publishing?** | Keep. |
| 11 | **Test budget.** The owner holds the $13.00 not spendable in the dev run ($20.00 total). Set the test sub-budget. | The shrink order of section 5. |
| 12 | **AUROC confidence for H4 on dev reports.** Add the utility-clustered bootstrap interval to the dev verifier tables? | Only the rehearsal page has it. |
| 13 | **Test plan files.** `utc target-run` runs a plan marked `"split": "test"` through the runner of its kind (single call, retrieval, agent, workers, or the loop plan's two runs, `--loop-part loop` then `b2n`) under that runner's own checks. No test plan is written, and the existing plan validators pin dev sub-budgets (and the loop plan's instances to `prereg/m3-dev-plan.json`), so each arm's test plan needs a writer and a validator that accept the test instances and the test sub-budget. | Written with the committed plan, before any test call. |

## 1. Population

- Test split as pinned in `bench-v0/split.json` (hash in `prereg/hashes.json`): GT-R test instances. n is reported as
  instances / documents / utilities.
- Documents above the pinned token cap are excluded and counted. Long documents (over 20k tokens) are a reported
  stratum, as on dev.
- Two rows for Q19: all documents, and live-fetched documents only.

## 2. Arms, in run order

Each arm runs once on every test instance at the settings frozen in its dev plan file and goes through the same
scorer. A run stopped by its ceiling is a fair prefix (instances in `sha256(label)` order), reported as partial and
never resumed.

| Order | Arm | Model(s) | Settings frozen in | Role |
| ----- | --- | -------- | ------------------ | ---- |
| 1 | B2 single call, whole document (sample 0: the V4 reference set) | GLM, DeepSeek, Qwen | `prereg/m3-dev-plan.json`, `prereg/qwen-dev-plan.json`, `prereg/long-dev-plan.json` | H4 stratum (a); H1 baseline sample 0 |
| 2 | B1 single call (attempt 0 of row 1; no extra call) | same | same | reference |
| 3 | Repair loop (V0-V2 feedback, V5 off) | GLM | `prereg/m4-dev-plan.json`; R_max = 2 (`runs/m4-dev/derivation.json`) | H1 treatment; H4 stratum (a) |
| 4 | B2-n, behavioural-majority selection, fewest-V2 tie-break | GLM | n = 3 (`runs/m4-dev/derivation.json`) | H1 baseline (at least equal spend) |
| 5 | Retrieve-then-compile: BM25 top 5 pages, then B2 | GLM, DeepSeek | `prereg/retrieval-default-plan.json` | descriptive |
| 6 | Tool-calling agent, prompt v1 | DeepSeek | `prereg/agent-holdout-plan.json` | descriptive |
| 7 | Workers: locator, B2 compiler on the located pages, critic, routed by the state machine | DeepSeek | `prereg/workers-holdout-plan.json` | descriptive; critic signal (choice 2) |
| 8 | Full system (two families, no escalation) | GLM, DeepSeek | `prereg/m4-dev-plan.json` | headline risk-coverage curve |
| 9 | Code Mode: the agent's tools as a Python API, one `run_python` tool, one sandbox container per instance | DeepSeek | `prereg/code-mode-holdout-plan.json` | descriptive (choice 1) |

Mid-tier and frontier baselines (B3, H3) stay parked and are not in this plan.

## 3. Outcomes

- **Correct at full coverage** (the scoring contract, `prereg/owner-ratification.md`): an abstention is scored on its
  best guess; no candidate is incorrect. The hard-fail rate is reported beside it.
- **Cost:** list-price $ per instance from reported usage, cached calls counted; the realized $ ratio of B2-n to the
  loop.
- **Risk-coverage:** accuracy on accepted outputs as a threshold on the score admits more of them (equal scores enter
  together); selective accuracy at 60, 80 and 90% coverage. Headline curve: the full system on GT-R test.
- **Impact (descriptive):** annual panel-bill absolute % error, median and p90.

## 4. Tests

| Hypothesis | Test | Data | Sided |
| ---------- | ---- | ---- | ----- |
| **H4** (headline): the pinned verifier score separates wrong from right outputs | AUROC of S above 0.65; utility-clustered bootstrap p-value: p = (1 + #{AUROC* <= 0.65}) / (1 + B), B = 10,000 resamples of utilities, seed 0. S' (V2-ablated) reported alongside | Confirmatory error corpus: runnable final outputs of B2-GLM, B2-DeepSeek, B2-Qwen and the loop on GT-R test, deduplicated by (instance, behavioural class, correctness), each item scored by its first member in that order | one |
| **H1**: verifier-guided repair beats compute-matched self-consistency | McNemar's exact test on correct at full coverage, loop against B2-n, on the instances both scored; the utility-clustered paired permutation test (signs flipped per utility; exact up to 10,000 sign patterns, else 10,000 seeded draws) reported alongside | GT-R test | one |
| Family-wise | Holm across {H4, H1}, alpha 0.05 | | |
| Everything else | Paired differences on shared instances: McNemar, the clustered permutation test and a utility-clustered bootstrap 95% percentile interval; reported, not adjusted, not confirmatory | | two |

- H4 is confirmatory only if the corpus holds at least 60 distinct errors on at least 30 instances in at least 15
  utilities; otherwise it is descriptive. On dev tune the floor was not met (51 errors on 23 instances in 7 utilities,
  before deduplication; `runs/dev-rehearsal/summary.json`).
- H1 is pre-declared likely underpowered (MDE about 12 to 15 points).
- Every rate carries a Wilson 95% interval on the instance count; the headline numbers also carry a utility-clustered
  bootstrap interval.
- The statistics are the ones in `src/tariff_compiler/analysis/stats.py`, each checked against hand-worked cases and
  against a planted null and a planted effect. The dev rehearsal used 2,000 resamples; this plan uses 10,000.

## 5. Money and shrink order

Each arm's worst case is computed from its frozen settings before the run, against the test sub-budget (choice 11).
If the total does not fit, arms are dropped whole, in this order: 9 (Code Mode), 7 (workers), 6 (agent), 5 (retrieval: DeepSeek, then
GLM), 8 (full system). Arms 1 to 4 (the confirmatory set) are never dropped; if they do not fit, the run does not start.

## 6. Reporting rules

- Base-tariff bill only; never real-bill accuracy.
- Mutation and perturbed-document results are reported apart from natural errors.
- Saturation (the cheap arm at or above 95% correct on GT-R test) moves the headline to GT-P and cost.
- The README headline and "what didn't work" are written by the owner.
