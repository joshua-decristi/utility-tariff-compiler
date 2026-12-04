# utility-tariff-compiler

## Headline

On dev, one cheap call with a schema retry is as good as anything more elaborate built here. B2 with DeepSeek or
GLM is the strongest arm in the table below. The repair loop, retrieval, the tool-calling agent, the workers and Code
Mode each cost more, and none beats the single call on a paired test. The one new idea worth keeping is the workers'
critic: it tells wrong outputs from right ones far better than the pinned verifier score, most of all on long
documents (`docs/dev-workers.md`). Dev is small and clustered in few utilities, and the test split has not been run.

## The problem

A utility tariff is a legal document that says how a bill is computed: prices, hours, seasons, tiers, fixed and
minimum charges. To bill from it, a person or a program has to turn the document into rules a bill engine can run,
and the documents are long, inconsistent and full of near-identical schedules. This project asks small, cheap LLMs to
compile one schedule of one document into a typed program, scores the program by the bills it produces, and measures
whether the system can tell when its own output is wrong.

## Thesis

Cheap models, checked by deterministic verifiers and allowed to abstain, can compile tariffs well enough to be useful,
and the verifiers' score says which outputs to trust. Every claim is about the base-tariff bill PySAM computes, never
about a real customer's bill.

## Arms compared on dev

Each architecture below ran on the same frozen benchmark and the same scoring contract. The table and the chart come
from `runs/dev-rehearsal/summary.json` (written by `uv run utc dev-rehearsal`; the page with the paired tests, the
clustered bootstrap and the risk-coverage curves is `docs/dev-rehearsal.md`). DEV REHEARSAL, not a result: they are a
rehearsal on the dev tune instances; intervals are Wilson 95 percent intervals on the instance count. An arm whose run
scored fewer tune instances than its committed plan named is marked partial in the n column, and its rates are on what
it reached. Code Mode ran in the sandbox the owner approved (`docs/adr/ADR-003-sandbox.md`); its own page, with the
sandbox's counts, is `docs/dev-code-mode.md`. The agent's second prompt revision was dropped by its plan's shrink rule.

<!-- arms: from runs/dev-rehearsal/summary.json, checked by tests/test_readme.py -->
| Arm | Architecture | Documents | n | Correct @ full coverage (dev) | $ / instance (dev) |
| --- | --- | --- | --- | --- | --- |
| B1 GLM | single call, whole document | up to 20k tokens | 59 | 44.1% (26/59; 32.2–56.7%) | $0.000187 |
| B1 DeepSeek | single call, whole document | up to 20k tokens | 59 | 55.9% (33/59; 43.3–67.8%) | $0.000550 |
| B1 Qwen | single call, whole document | up to 20k tokens | 59 | 37.3% (22/59; 26.1–50.0%) | $0.000961 |
| B2 GLM | single call, whole document | up to 20k tokens | 59 | 67.8% (40/59; 55.1–78.3%) | $0.000281 |
| B2 DeepSeek | single call, whole document | up to 20k tokens | 59 | 69.5% (41/59; 56.9–79.7%) | $0.000725 |
| B2 Qwen | single call, whole document | up to 20k tokens | 59 | 57.6% (34/59; 44.9–69.4%) | $0.001589 |
| Repair loop GLM | loop and selection | up to 20k tokens | 59 | 69.5% (41/59; 56.9–79.7%) | $0.000416 |
| B2-n GLM (3 samples) | loop and selection | up to 20k tokens | 59 | 76.3% (45/59; 64.0–85.3%) | $0.000831 |
| Full system, dev proxy | loop and selection | up to 20k tokens | 59 | 69.5% (41/59; 56.9–79.7%) | $0.000933 |
| B1 GLM | single call, whole document | over 20k tokens | 39 | 43.6% (17/39; 29.3–59.0%) | $0.001726 |
| B2 GLM | single call, whole document | over 20k tokens | 39 | 43.6% (17/39; 29.3–59.0%) | $0.001969 |
| Retrieval k=3, B2 GLM | single call, retrieved pages | over 20k tokens | 39 | 33.3% (13/39; 20.6–49.0%) | $0.000273 |
| Retrieval k=5, B2 GLM | single call, retrieved pages | over 20k tokens | 39 | 35.9% (14/39; 22.7–51.6%) | $0.000312 |
| Retrieval k=10, B2 GLM | single call, retrieved pages | over 20k tokens | 39 | 35.9% (14/39; 22.7–51.6%) | $0.000491 |
| B2 GLM, whole document | single call, whole document | every dev instance | 98 | 58.2% (57/98; 48.3–67.4%) | $0.000952 |
| Retrieval k=5, B2 GLM | single call, retrieved pages | every dev instance | 98 | 56.1% (55/98; 46.3–65.5%) | $0.000285 |
| Retrieval k=5, B2 DeepSeek | single call, retrieved pages | every dev instance | 98 | 56.1% (55/98; 46.3–65.5%) | $0.000746 |
| Agent DeepSeek, prompt v0 | tool-calling agent | every dev instance | 98 | 48.0% (47/98; 38.3–57.7%) | $0.004278 |
| Agent DeepSeek, prompt v1 | tool-calling agent | every dev instance | 83 of 98 planned, partial | 61.4% (51/83; 50.7–71.2%) | $0.003922 |
| Workers DeepSeek | workers | every dev instance | 98 | 57.1% (56/98; 47.3–66.5%) | $0.002444 |
| Code Mode DeepSeek | Code Mode | every dev instance | 98 | 46.9% (46/98; 37.4–56.7%) | $0.003536 |
<!-- end arms -->

![DEV REHEARSAL, not a result: cost against correct at full coverage](docs/dev-rehearsal-cost-quality.svg)

## How it works

- **Compile target:** a typed `RateProgram` (Pydantic; `docs/adr/ADR-001-ir-v0.md`) with a citation on every number.
  It is expanded, canonicalized and billed by PySAM, the only bill engine.
- **Verifiers, no answer key needed:** schema (V0), invariants (V1), citations checked against the page they quote
  (V2), disagreement with the other model families (V4) and bill plausibility against EIA-861 prices (V5). Their
  pinned score ranks outputs; abstaining on the worst-ranked ones trades coverage for accuracy.
- **Arms:** a single call with one schema retry (B2); a repair loop that feeds verifier findings back; self-consistency
  with behavioural-majority selection; retrieval of the best-ranked pages (BM25) before the call; a tool-calling agent
  that searches, reads, bills its own program and submits; workers (a locator, the single call on the located
  pages, and a critic) routed by a deterministic state machine; and Code Mode, where the agent's tools are a Python
  API and the model's one tool runs its program in a fresh, network-less container per instance. No model decides
  the control flow or what is scored.
- **Money and replay:** every paid call goes through a budget guard and a response cache keyed by the full request,
  so every score is re-computed at $0 and `tools/replay_check.py` re-runs every $0 command against the committed files.

## How the answer key is built

URDB rate records are matched to the documents they cite by a frozen, role-based rule: every value of the record must
be printed in the document, near the words its role implies. Records that do not match, or whose schedule cannot be
told apart from a sibling, are excluded and counted, never judged. Correct means every monthly bill on a sector's load
panel and every sized probe bill (hour boundaries, tiers, demand) agrees within a pinned tolerance. Utilities, not
documents, are split into dev and test; part of dev is held out and seen as totals only. The rule, the split and the
tolerances are pinned in `prereg/` and changed only by a logged amendment (`prereg/AMENDMENTS.md`).

## Limits

- Dev only so far. The test split has not been touched; `utc target-run` runs only with the committed
  `prereg/analysis-plan.md` unchanged and `UTC_ALLOW_TEST=1` set.
- Dev is small and clustered in few utilities, so most differences between arms are inside their intervals.
- The answer key covers schedules URDB already holds and that the filter could match: a filtered, easier slice.
- Three small model families only; no mid-tier or frontier baseline was run.
- Base-tariff bills only: riders, taxes and real-customer bills are out of scope.

## What didn't work

- **Long documents.** Every arm falls off above 20k tokens. Keyword retrieval misses schedule pages, and the agent,
  the locator and Code Mode run out of steps or money; the best long-document result is still the whole document in
  one GLM call (`docs/dev-baselines.md`, `docs/dev-retrieval.md`, `docs/dev-code-mode.md`).
- **Giving the model control.** The agent, the workers and Code Mode let the model choose what to read and when to
  check its work. None scored clearly above the single call, and each cost several times as much
  (`docs/dev-rehearsal.md`).
- **The pinned verifier score.** On dev it ranks wrong outputs below right ones barely better than chance, and the
  error corpus fell short of the floor that would make that test confirmatory (`docs/dev-rehearsal.md`, H4).
- **Repair from verifier findings.** The loop fixed few outputs that the single call got wrong; most errors are about
  structure (summer prices all year, programs that do not compile, wrong values) rather than slips a finding points
  at (`docs/dev-error-breakdown.md`).

## Commands

```bash
uv sync
uv run pytest                          # offline, free, deterministic
uv run python tools/gate.py static     # mypy and ruff, held to docs/static-baseline.json
uv run python tools/replay_check.py    # every $0 command re-run on a scratch copy; must report 0 mismatches
uv run utc --help                      # every subcommand
uv run utc dev-rehearsal               # the dev analysis: docs/dev-rehearsal.md and its chart ($0)
uv run utc dev-reports                 # error breakdown and baselines by document length ($0)
uv run utc dev-retrieval-report        # docs/dev-retrieval.md ($0)
uv run utc dev-agent-report            # docs/dev-agent.md ($0)
uv run utc dev-workers-report          # docs/dev-workers.md ($0)
uv run utc ledger                      # spend ledger: caps, sub-budgets, per-model totals
uv run utc inspect record <label>      # one dev record (logged; refuses test and holdout items)
uv run utc target-run --plan <plan>    # the test run: refuses without UTC_ALLOW_TEST=1 and a committed analysis
                                       # plan, then runs a test plan once through its runner's own checks
```

Rebuilding the benchmark downloads public data (`snapshot`, `fetch-docs`, `build-bench`). Paid commands (`probe`,
`dev-run`) need `UTC_ALLOW_PAID=1`; a run executes its committed plan once and refuses non-dev instances; `target-run` is the same runners for a plan on the test split. Documents
are not redistributed: `bench-v0/docs_manifest.jsonl` lists each one's URL, sha256 and Wayback capture. Decisions are
in `docs/adr/`.

## License

Apache-2.0 (code). URDB is CC0. ResStock/ComStock profiles are CC-BY-4.0 (NREL); the ComStock licence is not yet
confirmed (`docs/p07-research.md`).
