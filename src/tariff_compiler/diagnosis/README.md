# diagnosis

Why dev outputs are wrong, how each model does by document length, and why the verifiers miss: worked out by code
from runs that already exist ($0, no model call).

## What it does

- `reasons.py`: the scoring contract's reason codes for one wrong output. `failing_families` re-runs the
  contract's panel bills and probes and names each check that fails; `program_codes` compares the two canonical
  programs; `assign` keeps a program code only when a failing check can see it, else maps the families to codes.
  `differing_components` names the program components that differ; `sibling_match` says whether a wrong output
  equals another instance's program from the same document.
- `breakdown.py`: every wrong final output of the existing dev runs with its codes, the verifier layers that
  fired, model and config (`utc error-breakdown` -> `runs/dev-diagnosis/error-breakdown.json`), and the queue of
  tune outputs awaiting a one-line, model-read cause.
- `misses.py`: each wrong output V2 or V4 let through, sorted into departs from its pinned text, malformed model
  citation, or behaves as pinned (same command -> `runs/dev-diagnosis/verifier-misses.json`).
- `outputs.py`: the git-ignored saved-output index that `utc inspect output <run> <label> --config C` reads,
  after the viewer's dev, document and holdout checks.
- `baselines.py`: each model's retry baseline by document length with two- and three-family V4 and the scores
  S and S' built on each, from the baselines scorer's own scoring loop (`utc dev-baselines` ->
  `runs/dev-baselines/summary.json`).
- `report.py`: `docs/dev-error-breakdown.md` and `docs/dev-baselines.md` from those files (`utc dev-reports`),
  merging model-read causes that pass its checks; cells with no run say "not run yet".

## Public interface

`reasons.assign`, `reasons.for_unrunnable`, `reasons.failing_families`, `reasons.differing_components`,
`reasons.sibling_match`; `breakdown.assignment`, `breakdown.diagnose`,
`breakdown.summarize`; `misses.v2_miss`, `misses.v4_miss`, `misses.summarize`; `outputs.write`, `outputs.load`;
`baselines.agreement`, `baselines.collect`, `baselines.rows`, `baselines.summarize`,
`baselines.differs_from_committed`; `report.merge_causes`, `report.render_*`.

## What it does not do

- It never changes how an output is scored: a code explains a verdict the contract already gave.
- It never calls a model, and a model-read cause never sets a code, a count or a label.
- Committed files hold IDs, codes and counts; holdout items are counted, never listed.
