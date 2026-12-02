# diagnosis

Why dev outputs are wrong, worked out by code from results that already exist ($0, no model call).

## What it does

- `reasons.py`: the scoring contract's reason codes for one wrong output. `failing_families` re-runs the
  contract's own panel bills and probes and names every check that fails (`panel`, `hour`, `tier`, `demand`);
  `program_codes` compares the two canonical programs component by component; `assign` keeps a program code only
  when a failing check can see it, else maps the failing families to codes; `for_unrunnable` codes an output with
  no runnable program. `PRIMARY_ORDER` picks one code per output for cross-tabs.

## Public interface

`reasons.assign`, `reasons.for_unrunnable`, `reasons.failing_families`, `reasons.program_codes`, `reasons.CODES`.

## What it does not do

- It never changes how an output is scored: a code explains a verdict the contract already gave.
- It reads no document text except through the existing convention rule, and writes none.
- It never calls a model. A one-line cause written by a model is kept apart and labelled model-read.
