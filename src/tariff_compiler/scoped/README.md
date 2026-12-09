# scoped

A rate schedule compiled in scoped sub-tasks instead of one call: each sub-task fills some kinds of a `RateProgram`
(identity, calendar, energy, TOU demand, flat demand, fixed, minimum) as a typed part, and a deterministic assembler
builds the program from the parts. The assembled program is scored by the existing scorer like any candidate.

## What it does

- `parts.py`: the kinds and their fields; the prompt loader (`prereg/scoped-prompt-v0.md`); a part's schema (IR types,
  unknown fields refused) and checks (format, V0, V1 on its own fields over the earlier parts, the calendar hour check:
  its periods cover every cell); the context a later sub-task gets (earlier parts as JSON, placeholders broken up); a
  sub-task's request (only its pages, instruction-like passages logged); `assemble`, `program_text`.
- `decompose.py`: sub-tasks in dependency order; the `typed` and `fixed` splits; the planner's request and the check of
  its split (`read_plan`: schema, `kind_repeated`, `page_not_given`, `no_charge_kind`, `calendar_missing`).
- `job.py`: one instance through one arm (`typed`, `fixed`, `model` with the planner and its fallback to `fixed`, or
  `control`, B2 on the same pages): each sub-task one call and one retry on a failed check, in dependency order with its
  context; first and final outputs assembled; the record (codes and numbers only).
- `plans.py`: the pre-stated rules, each instance's pages (as the existing workers' compiler was given them), job worst
  cases and per-instance cap, the representative plans and the plan validator; `commands.py`: the plan writer `utc
  plan-scoped-representative` (refused if the prompt holds document text).
- `run.py`: a plan's run (`utc dev-run --plan`), each call held on its job's cap and on a run guard that keeps the
  holdout reserve out of reach. `score.py`: the $0 score (`utc dev-score --plan`), each job replayed as its record
  says (the cache answers its ok calls) and scored by the existing scorer, with a wrong output's reason codes.

## Public interface

`parts.KINDS`, `parts.FIELDS`, `parts.SECTIONS`, `parts.CONTEXT_EST`, `parts.load`, `parts.part_model`,
`parts.parse_part`, `parts.part_problems`, `parts.context_for`, `parts.subtask_messages`, `parts.log_instruction_hits`,
`parts.assemble`, `parts.program_text`; `decompose.Subtask`, `decompose.typed`, `decompose.fixed`, `decompose.ordered`,
`decompose.planner_messages`, `decompose.read_plan`, `decompose.PlanReading`, `decompose.MAX_SUBTASKS`; `job.Material`,
`job.Templates`, `job.JobRun`, `job.run_job`; `plans.page_source`, `plans.entries`, `plans.job_worst`,
`plans.build_representative_plans`, `plans.estimates`, `plans.validate_scoped_plan`; `run.run_scoped_plan`,
`run.summarize_run`, `run.saved_attempts`; `score.RecordSender`, `score.replay_matches`, `score.rows`,
`score.summarize`; `commands.run`, `commands.score`, `commands.plan_representative`.

## What it does not do

- No part, context or request holds a label, an answer-key field or another document.
- It never changes how a candidate is scored: the existing verifiers and scorer are used unchanged.
- An instruction found in the pages or in model text placed in a context is logged, never obeyed.
