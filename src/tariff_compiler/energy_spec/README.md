# energy_spec

A schedule's energy charges written by a model as an intermediate specification (`prereg/energy-spec-prompt-v0.md`):
the document's own structure, by reference and with evidence, instead of the program's per-period clock-hour rules.
Code checks the specification against the document and translates it into the program's energy component.

## What it does

- `spec.py`: the schema (schedule section, seasons by months or dates, periods with explicit hours or "rest of the
  day", tiers as printed, one rate per printed price linked to its conditions by id, exceptions, cross-references,
  ambiguities; every list and string capped) and `parse_spec` (a format code, `v0_invalid` with locations, or `ok`).
- `translate.py`: `resolve` turns a spec into priced energy cells (`(daytype, month, hour)` → per tier position
  `(upper kWh, $/kWh, rate ids summed)`) by fixed rules: seasons by months or by the month holding each 15th day,
  "rest of the day" as the complement of the explicit windows, cumulative tier bounds, base rates summed (¢ read as
  dollars). It never stops at a refusal (each counted, every fully priced cell kept); holidays are dropped.
- `checks.py`: `check` gives each item its codes against the document (references, evidence, hours and months in
  their quotes, base rates inside the schedule's pages); `problems` gives the retry lines.
- `compose.py`: `compose` replaces the retry baseline's energy with the translation (one period per distinct per-cell
  tier tuple, each price citing its rate's evidence, seasons rebuilt so the baseline's demand charges keep their
  months); an untranslated spec drops energy (strict arm) or keeps the baseline's program (fallback arm).
- `job.py`: `run_job` sends the whole document, then one retry shown the problem lines if any; it keeps the first
  spec (attempt 0's, when it parsed) and the final (the latest that parsed). Records hold ids, codes and numbers.
- `run.py`: `run_spec_plan` runs a plan through the run lifecycle (`utc dev-run --plan`); resume keeps complete jobs.
- `plans.py`, `commands.py`: the pre-stated rules, the stage-1 selection (categories recomputed from the committed
  runs; plan files hold counts only), worst cases, sizing from the representative run, the label-free validator,
  and `utc plan-spec-representative` / `utc plan-spec-stage1`.

## Public interface

`spec.EnergySpec` and its item models, `spec.SpecReading`, `spec.parse_spec`, `spec.base_rates`;
`translate.resolve`, `translate.Resolution`, `translate.REFUSALS`, `translate.untranslatable`; `checks.check`,
`checks.Checked`, `checks.problems`; `compose.compose`, `compose.Composed`, `compose.program_text`; `job.Material`,
`job.SpecJob`, `job.run_job`; `plans.RULES`, `plans.build_representative_plan`, `plans.build_stage1_plan`,
`plans.validate_spec_plan`; `run.run_spec_plan`, `run.summarize_run`.

## What it does not do

- No model input, check or translation reads the answer key or another document.
- It never changes how a candidate is scored: the composed program goes to the existing scorer unchanged.
- An instruction found in the document is logged, never obeyed.
