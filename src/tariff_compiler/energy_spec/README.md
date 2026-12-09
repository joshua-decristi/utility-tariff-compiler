# energy_spec

A schedule's energy charges written by a model as an intermediate specification (`prereg/energy-spec-prompt-v0.md`):
the document's own structure, by reference and with evidence, instead of the program's per-period clock-hour rules.
Code checks the specification against the document and translates it into the program's energy component.

## What it does

- `spec.py`: the schema (schedule section, seasons by months or dates, periods with explicit hours or "rest of the
  day", tiers as printed, one rate per printed price linked to its conditions by id, exceptions, cross-references,
  ambiguities; every list and string capped) and `parse_spec` (a format code, `v0_invalid` with locations, or `ok`).
- `translate.py`: `resolve` turns a spec into priced energy cells by fixed rules (15th-day season months, "rest of the
  day" as the complement, cumulative tier bounds, base rates summed, ¢ read as dollars, holidays dropped); it never
  stops at a refusal (each counted, every fully priced cell kept).
- `checks.py`: `check` gives each item its codes against the document; `problems` gives the retry lines.
- `compose.py`: `compose` replaces the retry baseline's energy with the translation, keeping its other charges; an
  untranslated spec drops energy (strict arm) or keeps the baseline's program (fallback arm).
- `job.py`: `run_job` sends the whole document, then one retry shown the problem lines if any; it keeps the first
  and the final spec that parsed. Records hold ids, codes and numbers.
- `facts.py`, `score.py` (analysis only; they read the answer key): energy facts, fact and value recall, each wrong
  output's class and flags, the round trip; `utc dev-score --plan` replays each job and scores its composed outputs.
- `run.py`: `run_spec_plan` runs a plan through the run lifecycle (`utc dev-run --plan`); resume keeps complete jobs.
- `plans.py`, `commands.py`: the pre-stated rules, the stage selection (categories recomputed from the committed
  runs; plan files hold counts only), worst cases, sizing from measured runs, the label-free validator, and
  `utc plan-spec-representative` / `plan-spec-stage1` / `plan-spec-stage2` (stage 2 only on expand).

## Public interface

`spec.EnergySpec` and item models, `spec.SpecReading`, `spec.parse_spec`, `spec.base_rates`; `translate.resolve`,
`translate.Resolution`, `translate.REFUSALS`, `translate.untranslatable`; `checks.check`, `checks.Checked`,
`checks.problems`; `compose.compose`, `compose.Composed`, `compose.program_text`; `job.Material`, `job.SpecJob`,
`job.run_job`; `plans.RULES`, `build_representative_plan`, `build_stage1_plan`, `build_stage2_plan`,
`validate_spec_plan`; `run.run_spec_plan`, `summarize_run`; `facts`: `price_cells`, `spec_cells`, `facts`, `match`,
`value_recall`, `printed`, `localise`, `spec_of_canonical`, `round_trip`; `score.rows`, `summarize`; `commands.score`.

## What it does not do

- No model input, check or translation reads the answer key or another document (only `facts.py` and `score.py` do).
- It never changes how a candidate is scored: the composed program goes to the existing scorer unchanged.
- An instruction found in the document is logged, never obeyed.
