# analysis

The dev rehearsal of the analysis: every arm's accuracy, cost and risk-coverage curve, the paired tests and the
utility-clustered bootstrap, one cost-quality chart. A rehearsal of the method on dev tune instances, never a result:
every page and chart it writes says "DEV REHEARSAL, not a result".

## What it does

- `stats.py`: McNemar's exact test, the utility-clustered paired permutation test (exact up to `n_perm` sign
  patterns, seeded draws above), the utility-clustered bootstrap with its percentile interval and one-sided p-value,
  Holm, AUROC by ranks, risk-coverage and selective accuracy. Plain Python, seeded.
- `arms.py`: each arm's per-instance outcomes (status, verifier score without V4, list-price $) read from the scored
  rows its runs wrote (`runs/*/items.jsonl`) and, for single-call runs, their call records; the arms with no result
  and why.
- `rehearsal.py`: the summary: per arm on tune instances, the fixed list of pairs on their shared tune instances,
  the verifier score's AUROC against the 0.65 floor, Holm across the two confirmatory p-values; holdout as counts.
- `chart.py`, `report.py`, `commands.py`: `docs/dev-rehearsal-cost-quality.svg`, `docs/dev-rehearsal.md` and
  `runs/dev-rehearsal/summary.json`, written by `utc dev-rehearsal` (`--out DIR` writes them under DIR instead).
- `scorecard.py`, `scorecard_page.py`: per arm and length group, first-attempt and final accuracy, error detection,
  false flags, correction, incorrect outputs accepted, coverage and $, from fields the scorers already stored; a
  measure an arm has no notion of is a dash with its reason, an unknown fact is left out and counted. Written by
  `utc dev-scorecard` to `runs/dev-scorecard/summary.json` and `docs/dev-scorecard.md` (`--out DIR` as above).
- `oracle_report.py`, `frontier_report.py`, `reasoning_report.py`, `scoped_report.py`: the oracle diagnostic (answer
  key's pages; not a system) with its rule and BM25's recall; the frontier models beside GLM and DeepSeek; the cheap
  models at reasoning effort high; the scoped arms against GLM effort high B2 with errors by component and the best
  arm. `utc dev-<oracle|frontier|reasoning|scoped>-report` writes `runs/dev-<name>/summary.json` and the page in
  `docs/` (`--out DIR` as above); `long_failures.py` / `utc dev-long-failures`: what long instances every arm misses.
- `spec_report.py` / `utc dev-spec-report`: the energy-spec arm against GLM effort high B2 and model-defined scopes on
  the same long instances (feasibility from the answer key, stages, accuracy, spec facts, failure location, checks,
  the expansion rule); `runs/dev-spec/summary.json` and `docs/dev-spec.md`.

## Public interface

`stats.*`; `arms.ARMS`, `arms.Outcome`; `rehearsal.summarize`, `.load_all`, `.PAIRS`, `.MARK`; `chart.render`;
`report.render`; `scorecard.load`, `.summarize`, `.cell`, `.card`; `scorecard_page.render`, `.tune_value`, `.reasons`;
`oracle_report`/`frontier_report`/`reasoning_report`/`scoped_report`/`spec_report` `.summarize`, `.render` (and `.decide`, `.pair`,
`.sentence`, `.best_new`, `.best_arm`, `.expansion`); `long_failures.load`, `.summarize`, `.render`, `.read`; `commands.dev_*`.

## What it does not do

- It sends nothing; it re-scores only in `dev-long-failures`, `dev-scoped-report` and `dev-spec-report`, from the cache, refusing any
  committed status change. No holdout instance enters a rate, a test or an interval; no label reaches its outputs.
- It decides nothing beyond rules fixed in code before any number exists (pairs, seeds, resample counts, best arm).
