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
- `oracle_report.py`, `frontier_report.py`, `reasoning_report.py`: the oracle diagnostic (answer key's pages; not a
  system) with its decision rule and BM25's recall; the frontier models beside GLM and DeepSeek; the cheap models at
  reasoning effort high against their committed settings. `utc dev-<oracle|frontier|reasoning>-report` writes
  `runs/dev-<name>/summary.json` and `docs/dev-<name>.md` (`--out DIR` as above); none reads a page list. Likewise
  `long_failures.py` / `utc dev-long-failures`: which long instances every arm misses, by region, code, component.

## Public interface

`stats.*`; `arms.ARMS`, `arms.Outcome`; `rehearsal.summarize`, `.load_all`, `.PAIRS`, `.MARK`; `chart.render`;
`report.render`; `scorecard.load`, `.summarize`, `.cell`, `.card`; `scorecard_page.render`, `.tune_value`, `.reasons`;
`oracle_report.summarize`, `.render`, `.decide`, `.pair`; `frontier_report.summarize`, `.render`, `.sentence`;
`reasoning_report.summarize`, `.render`; `long_failures.load`, `.summarize`, `.render`, `.read`; `commands.dev_*`.

## What it does not do

- It sends nothing; it re-scores only in `dev-long-failures`, from the cache, refusing any committed status change.
- No holdout instance enters a rate, a test or an interval; no instance label is written to its outputs.
- It does not decide anything: the pairs, seeds and resample counts are fixed in code before any number exists.
