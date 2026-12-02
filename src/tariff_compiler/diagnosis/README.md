# diagnosis

Why dev outputs are wrong, worked out by code from results that already exist ($0, no model call).

## What it does

- `reasons.py`: the scoring contract's reason codes for one wrong output. `failing_families` re-runs the
  contract's own panel bills and probes and names every check that fails (`panel`, `hour`, `tier`, `demand`);
  `program_codes` compares the two canonical programs component by component; `assign` keeps a program code only
  when a failing check can see it, else maps the failing families to codes; `for_unrunnable` codes an output with
  no runnable program. `PRIMARY_ORDER` picks one code per output for cross-tabs.
- `breakdown.py`: every wrong final output of the existing dev runs (B1/B2 of both models; repair loop, B2-n
  and the full-system proxy) with its codes, the verifier layers that fired, model and config; `summarize` gives
  the committed result (`utc error-breakdown` -> `runs/dev-diagnosis/error-breakdown.json`): cross-tabs with Wilson
  intervals, tune items by ID, holdout counted, and the queue of tune outputs awaiting a model-read cause.
- `misses.py`: every wrong output the citation check (V2) or two-family agreement (V4) let through, sorted by
  fixed rules into departs from its pinned text (a bug), malformed model citation (a prompt matter), or behaves as
  pinned (a finding); written by the same command to `runs/dev-diagnosis/verifier-misses.json`.
- `outputs.py`: the git-ignored saved-output index (`runs/dev-diagnosis/items.jsonl`): per (run, label, config)
  the reply's cache key, verifier findings and codes. `utc inspect output <run> <label> --config C` reads one row
  through `load`, after the viewer's dev, document and holdout checks, and logs the request.

## Public interface

`reasons.assign`, `reasons.for_unrunnable`, `reasons.failing_families`, `reasons.program_codes`, `reasons.CODES`;
`breakdown.diagnose`, `breakdown.summarize`;
`misses.v2_miss`, `misses.v4_miss`, `misses.summarize`; `outputs.write`, `outputs.load`.

## What it does not do

- It never changes how an output is scored: a code explains a verdict the contract already gave.
- It reads no document text except through the existing convention rule, and writes none.
- It never calls a model. A one-line cause written by a model is kept apart and labelled model-read.
