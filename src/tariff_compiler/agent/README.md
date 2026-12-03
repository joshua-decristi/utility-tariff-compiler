# agent

A tool-calling agent that replaces the Compile step: the model finds the schedule's pages, writes a program, tests it
and submits it. Its submitted program is scored like any other candidate.

## What it does

- `tools.py`: five host-side tools over one instance's own material (`Workspace`: its document's pages, its IR meta,
  its sector's panel loads, the bill engine): `search(query)` (BM25 over this document's pages; page numbers and
  scores), `read_page(page)` (one page's text, capped; instruction-like passages reported for logging), `check(program)`
  (V0, V1, runnable, V2; V5 is left out because its load is scaled by the answer key), `bill(program, load_id)`
  (twelve monthly bills on one unscaled panel load) and `submit(program)`. Every result is capped at `RESULT_CHARS`.
- `prompt.py`: the versioned instructions, `prereg/agent-prompt-v<N>.md` (v0, then at most two revisions), and a
  count of prompt lines found word for word in a document (a revision that copies document text is refused).

## Public interface

`tools.Workspace` (`.of`), `tools.call`, `tools.ToolResult`, `tools.ToolError`, `tools.TOOL_SCHEMAS`,
`tools.TOOL_NAMES`, `tools.program_id`; `prompt.path_of`, `prompt.load`, `prompt.first_messages`,
`prompt.document_text_lines`, `prompt.MAX_REVISION`.

## What it does not do

- No tool returns a label, an answer-key record, another utility's document, or anything from the network or the
  file system: a workspace holds none of them.
- It never changes how a program is scored: the scorer and the verifiers are the existing ones.
