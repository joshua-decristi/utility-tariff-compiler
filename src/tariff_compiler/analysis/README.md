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

## Public interface

`stats.*`; `arms.ARMS`, `arms.Outcome`; `rehearsal.summarize`, `rehearsal.load_all`, `rehearsal.PAIRS`,
`rehearsal.MARK`; `chart.render`; `report.render`; `commands.dev_rehearsal`.

## What it does not do

- It re-scores nothing and sends nothing: a number here comes from a scored row already on disk.
- No holdout instance enters a rate, a test or an interval; no instance label is written to its outputs.
- It does not decide anything: the pairs, seeds and resample counts are fixed in code before any number exists.
