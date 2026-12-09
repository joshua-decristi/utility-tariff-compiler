# scoped

A rate schedule compiled in scoped sub-tasks instead of one call: each sub-task fills some kinds of a `RateProgram`
(identity, calendar, energy, TOU demand, flat demand, fixed, minimum) as a typed part, and a deterministic assembler
builds the program from the parts. The assembled program is scored by the existing scorer like any candidate.

## What it does

- `parts.py`: the kinds and the fields each owns; the prompt loader (`prereg/scoped-prompt-v0.md`); the part schema
  of a sub-task (IR types, unknown fields refused); a part's checks (format, V0, V1 restricted to its own fields on a
  probe program of the earlier parts, and the calendar hour check: the calendar's periods cover every cell); the
  context a later sub-task is given (earlier parts as JSON, placeholders broken up); a sub-task's request (only its
  pages, instruction-like passages logged); `assemble` and `program_text`.

## Public interface

`parts.KINDS`, `parts.FIELDS`, `parts.SECTIONS`, `parts.CONTEXT_EST`, `parts.load`, `parts.part_model`,
`parts.parse_part`, `parts.part_problems`, `parts.context_for`, `parts.subtask_messages`,
`parts.log_instruction_hits`, `parts.assemble`, `parts.program_text`.

## What it does not do

- No part, context or request holds a label, an answer-key field or another document.
- It never changes how a candidate is scored: the existing verifiers and scorer are used unchanged.
- An instruction found in the pages or in model text placed in a context is logged, never obeyed.
