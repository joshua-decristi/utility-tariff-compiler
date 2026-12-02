# utility-tariff-compiler

## Headline

_Left empty on purpose: the owner writes this section._

## What this is

Utility tariffs are legal documents. To compute a bill from one, its prices, hours, seasons and tiers must be
compiled into a program a bill engine can run. This project compiles tariff documents with small LLMs and measures,
on a frozen benchmark, how often the compiled program bills correctly and whether the system can tell when it is
wrong. Every claim is about the base-tariff bill computed by PySAM, never about a real customer's bill.

## What exists today

- **A frozen benchmark** (`bench-v0/`, pinned in `prereg/`): URDB records matched to the documents they cite, a
  utility-level dev/test split, a scoring contract that compares PySAM bills on load panels and probes, and a label
  sensitivity test. Changes to it are logged as amendments in `prereg/AMENDMENTS.md`.
- **A typed program** (`RateProgram` IR, `docs/adr/ADR-001-ir-v0.md`), a URDB importer and verifiers: schema (V0),
  invariants (V1), citations (V2), cross-model disagreement (V4) and bill plausibility (V5).
- **Arms run on dev**: single calls (B1), one schema retry (B2), a repair loop (H1), self-consistency (B2-n)
  and a deterministic orchestrator. Paid calls go through a budget guard and a response cache, so re-scoring costs $0.
- **Safeguards**: a dev holdout lock, a logged single-item viewer (`utc inspect`), and a replay check that re-runs
  every $0 command and compares its output with the committed results.

## Results so far (dev)

Dev only, descriptive; each cell is copied from `docs/m4-dev-results.md` (written by `uv run utc m4-dev-score`),
where the method notes and the remaining columns are. Intervals are Wilson intervals on item counts.

<!-- results: columns of docs/m4-dev-results.md, checked by tests/test_readme.py -->
| Config | n | Correct @ full coverage | Hard-fail | $ / instance |
| --- | --- | --- | --- | --- |
| B1 GLM | 74 | 36.5% (27/74; 26.4–47.9%) | 52.7% (39/74; 41.5–63.7%) | 0.000195 |
| B1 DeepSeek | 74 | 46.0% (34/74; 35.1–57.2%) | 33.8% (25/74; 24.1–45.1%) | 0.000576 |
| B2 GLM | 74 | 63.5% (47/74; 52.1–73.6%) | 9.5% (7/74; 4.7–18.3%) | 0.000319 |
| B2 DeepSeek | 74 | 62.2% (46/74; 50.8–72.4%) | 0.0% (0/74; 0.0–4.9%) | 0.000807 |
| Repair loop (GLM, H1) | 74 | 67.6% (50/74; 56.3–77.1%) | 1.4% (1/74; 0.2–7.3%) | 0.000471 |
| B2-n (GLM) | 74 | 71.6% (53/74; 60.5–80.6%) | 1.4% (1/74; 0.2–7.3%) | 0.000926 |
| Full system, dev proxy (two families, no escalation, V5 repairs not run) | 74 | 67.6% (50/74; 56.3–77.1%) | 1.4% (1/74; 0.2–7.3%) | 0.001000 |
<!-- end results -->

## What is being built

| Step | What it adds | The number it must produce (dev) |
| --- | --- | --- |
| Close out and clean | Earlier refactoring closed; internal references removed; this README | None |
| Diagnosis and baselines | Why outputs are wrong; a third model family; a long-document baseline | Error breakdown; three-family verifier scores; long-document row |
| Retrieval | A page index and a retrieve-then-compile arm | Page recall; accuracy and tokens against whole-document |
| Tool-calling agent | An agent loop that searches, reads, bills its own program and submits | Accuracy against single call and self-consistency at matched cost |
| Workers | Locator, compiler and critic, routed by the existing state machine | Whether the critic improves the verifier signal |
| Code Mode (waits on the owner) | The same tools as a Python API, one sandboxed `run_python` tool | Tokens and accuracy against tool calls |
| Rehearsal, tidy-up, README | Analysis on dev, draft analysis plan, final clean-up and README | One table and one cost-quality chart covering every arm |

## Commands

```bash
uv sync
uv run pytest                          # offline, free, deterministic
uv run python tools/replay_check.py    # every $0 command re-run on a scratch copy; must report 0 mismatches
uv run utc --help                      # every subcommand below
uv run utc ledger                      # spend ledger: caps, sub-budgets, per-model totals
uv run utc inspect record <label>      # one dev URDB record (logged; refuses non-dev and holdout items)
uv run utc spike-score && uv run utc go-no-go         # spike scores -> docs/phase0-go-no-go.md ($0)
uv run utc roundtrip                   # importer round trip -> runs/m3/roundtrip.json
uv run utc dev-score                   # single-call baselines -> docs/m3-dev-results.md ($0)
uv run utc m4-derive-n && uv run utc m4-dev-score     # loop parameters and scores -> docs/m4-dev-results.md ($0)
uv run utc gtp-e5-dry-run              # perturbed-document set, totals only ($0)
```

Rebuilding the benchmark downloads public data (`utc snapshot`, `fetch-docs`, `build-bench`, `count-books`,
`sensitivity`). Paid commands (`probe`, `spike-run`, `dev-run`, `m4-loop-run`, `m4-b2n-run`) need
`UTC_ALLOW_PAID=1`; the run commands execute their plan once and refuse non-dev instances. Documents are not redistributed:
`bench-v0/docs_manifest.jsonl` lists each one's URL, sha256 and Wayback capture. Decisions are in `docs/adr/`.

## License

Apache-2.0 (code). URDB is CC0. ResStock/ComStock profiles are CC-BY-4.0 (NREL); the ComStock licence is not yet
confirmed (`docs/p07-research.md`).
