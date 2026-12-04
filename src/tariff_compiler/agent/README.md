# agent

A tool-calling agent that replaces the Compile step: the model finds the schedule's pages, writes a program, tests it
and submits it. The submitted program is scored by the existing scorer, like any other candidate.

## What it does

- `tools.py`: five host-side tools over one instance's own `Workspace` (its document's pages, IR meta, sector panel
  loads, bill engine): `search`, `read_page` (capped; instruction-like passages reported), `check` (V0, V1, runnable,
  V2; not V5, whose load the answer key scales), `bill` (twelve monthly bills, unscaled load) and `submit`.
- `prompt.py`: versioned instructions `prereg/agent-prompt-v<N>.md` (v0, at most two revisions); counts prompt lines
  copied from a document.
- `loop.py`: model call, tool calls, results appended, until `submit` or a limit (tool calls, list-price $, wall
  clock); every other end is a hard fail. Spans and traces hold ids, codes and numbers. `ClientChat` (guard, cache,
  slice) or `CacheChat` ($0 replay); `agent_send` makes the agent a compile of the existing machine.
- `plans.py`: driver choice, tune (v0 and revisions), holdout and equal-spend plans with their pre-stated `RULES`,
  `choose_driver`, `choose_prompt`, `equal_spend_decision`, validators.
- `run.py`: an agent plan's run through the existing lifecycle (`utc dev-run --plan`), shrink by long documents.
- `score.py`: rows through `devrun.score.score_one`, by length, against the single call and self-consistency on the
  same instances; holdout as counts; the self-correction trace.
- `code_tool.py`, `code_plans.py`: Code Mode, the five tools as Python functions behind one `run_python` tool, run
  in one sandbox container per job (`sandbox/`); its smoke, tune and holdout plans. The scorer reads its submissions
  from the sandbox cache and pairs it with the agent's tune runs.
- `report.py`, `commands.py`: `docs/dev-agent.md`, `docs/dev-code-mode.md` and the `utc plan-agent-*`,
  `utc plan-code-mode-*`, `utc dev-agent-report` and `utc dev-code-mode-report` commands.

## Public interface

`tools.Workspace`, `tools.call`, `tools.TOOL_SCHEMAS`; `prompt.load`, `prompt.first_messages`; `loop.run_agent`,
`loop.Task`, `loop.Limits`, `loop.ClientChat`, `loop.CacheChat`, `loop.agent_send`; `plans.build_*_plan`,
`plans.validate_agent_plan`, `plans.validate_equal_spend_plan`; `run.run_agent_plan`; `score.agent_rows`,
`score.summarize`; `code_tool.CodeSession`, `code_plans.validate_code_plan`; `report.render`,
`report.render_code_mode`; `commands.*`.

## What it does not do

- No tool returns a label, an answer-key record, another utility's document, or anything from the network or the
  file system: a workspace holds none of them.
- It changes neither the scorer nor the verifiers, and it sends nothing itself: calls go through the client's guard.
