# energy_spec

A schedule's energy charges written by a model as an intermediate specification (`prereg/energy-spec-prompt-v0.md`):
the document's own structure, by reference and with evidence, instead of the program's per-period clock-hour rules.
Code checks the specification against the document and translates it into the program's energy component.

## What it does

- `spec.py`: the specification's schema (schedule section, seasons by months or printed dates, time-of-use periods
  with explicit hours or "rest of the day", tiers as printed with their basis, one rate per printed price linked to
  its conditions by id, exceptions, cross-references, ambiguities; caps on every list and string; unknown fields
  refused) and the reply parser (`parse_spec`: a format code, `v0_invalid` with locations only, or `ok`; a `meta` key
  is dropped).

## Public interface

`spec.EnergySpec` and its item models, `spec.SpecReading`, `spec.parse_spec`, `spec.base_rates`.

## What it does not do

- No model input, check or translation reads the answer key or another document.
- It never changes how a candidate is scored: the composed program goes to the existing scorer unchanged.
- An instruction found in the document is logged, never obeyed.
