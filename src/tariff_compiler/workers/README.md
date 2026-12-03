# workers

Three model workers with separate contexts, routed by the existing deterministic compile machine
(`orchestrator.machine` with `workers`): a locator finds the schedule's pages, the single-call retry baseline (B2)
compiles from those pages only, and a critic reviews the candidate. No model chooses a state.

## What it does

- `locator.py`: the agent loop with `search`, `read_page` and `submit_pages` (at most 5 pages, in page order).
- `rate_sheet.py`: a candidate program printed as a plain rate sheet (seasons, periods by hours, prices with units,
  tiers, fixed and minimum charges; no JSON), deterministic.
- `critic.py`: the agent loop with `bill(load_id)` and `submit_review(findings, score)`; `filter_findings` keeps a
  finding only when its quote is on a located page (V2's whitespace folding) and counts the rest by reason.
- `instance.py`: one instance through Locate, Compile (B2), the checks, Critic, then Repair with the kept findings or
  the existing guards; `ClientTransports` for a run, `CacheTransports` for a $0 replay of the same path.
- `plans.py`: the tune and holdout plans with their pre-stated `RULES`, worst case per instance, validator.
- `run.py`: a plan's run through the existing lifecycle (`utc dev-run --plan`), with the shrink order (the critic
  repair, then long documents) and resume; it recomputes the tune plan's holdout reserve from the bench first.
- `score.py`: the $0 replay scored by the existing scorer; the pinned score S, the critic alone C and S with C added:
  wrong and right outputs flagged, AUROC, accuracy at 80% coverage; tokens and $ per worker; the critic-fix trace.
- `report.py`, `commands.py`: `docs/dev-workers.md` and `utc plan-workers-tune`, `utc plan-workers-holdout`,
  `utc dev-workers-report`.

## Public interface

`instance.run_instance`, `instance.Settings`, `instance.Material`, `instance.ClientTransports`,
`instance.CacheTransports`; `rate_sheet.render`; `critic.filter_findings`; `plans.build_tune_plan`,
`plans.build_holdout_plan`, `plans.validate_workers_plan`; `run.run_workers_plan`; `score.rows`, `score.summarize`;
`report.render`; `commands.*`.

## What it does not do

- The critic's overall score never routes anything; its findings start at most the plan's critic repairs.
- No worker sees a label, an answer-key field or another document; the pinned verifiers and scores are unchanged.
- It sends nothing itself: every call goes through the client's guard, or comes from the cache in a replay.
