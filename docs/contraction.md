# Contraction: the safety net (C0) and what the refactor may not touch

Hillclimb v10 §12. C0 adds checks, tools and baselines and refactors nothing. This page lists what the code loop (C1),
the sealed-file step (C2) and the test loop (C3) are held to. Readers of §12.5 get this page; the scorecard itself lives
outside `docs/` until C4.

## The 15 sealed files

Pinned by `prereg/hashes.json` (`sources`) and checked by `tests/test_prereg.py`. In C1 nothing in them may change and
nothing in them is graded; in C2 only annotations may change (§12.7, proved by `tools/annotations_only.py`).

| File | sha256 (pinned) |
| --- | --- |
| `src/tariff_compiler/bench/build.py` | `976e8459eda1…` |
| `src/tariff_compiler/bench/gtr.py` | `f25b5d8d956c…` |
| `src/tariff_compiler/bench/lexicon.py` | `04542768c76f…` |
| `src/tariff_compiler/bench/plan.py` | `bb8a9ec0549f…` |
| `src/tariff_compiler/bench/split.py` | `2fdcadbf2697…` |
| `src/tariff_compiler/data/corpus.py` | `646dd0b09c7d…` |
| `src/tariff_compiler/data/extract.py` | `1e8d5344b671…` |
| `src/tariff_compiler/data/urdb.py` | `bbbe93bc012a…` |
| `src/tariff_compiler/engine/canon.py` | `a89e117ced31…` |
| `src/tariff_compiler/engine/contract.py` | `bf4322bd04ec…` |
| `src/tariff_compiler/engine/engine.py` | `7060fffffdcb…` |
| `src/tariff_compiler/engine/mutate.py` | `014ff5a650ca…` |
| `src/tariff_compiler/engine/panels.py` | `55f680c35d26…` |
| `src/tariff_compiler/engine/pysam_worker.py` | `0d3ce07e087e…` |
| `src/tariff_compiler/engine/sensitivity.py` | `7b68276b89fe…` |

## Frozen names (§12.1 J)

Machine-readable in `tools/frozen_names.json`; `tools/gate.py` (gate `frozen_names`) checks every entry.

**Unsealed names a sealed file imports** (must keep importing from the same module):

| Name | Imported by |
| --- | --- |
| `tariff_compiler.data.fetch.FetchError`, `RateLimiter`, `Resolver`, `USER_AGENT`, `system_resolver` | `data/corpus.py` |
| `tariff_compiler.data.fetch.fetch` | `data/corpus.py`, `data/urdb.py`, `engine/panels.py` |
| `tariff_compiler.llm.client.estimate_prompt_tokens` | `bench/plan.py` |
| `tariff_compiler.llm.models.price_for` | `bench/plan.py` |
| `tariff_compiler.llm.probe.PROBE_MAX_TOKENS`, `PROBE_MESSAGES` | `bench/plan.py` |
| `tariff_compiler.paths` (module; its root is `parents[2]` of the file, so it may not move) | `bench/build.py`, `bench/split.py`, `data/corpus.py`, `data/extract.py`, `data/urdb.py`, `engine/panels.py` |
| `tariff_compiler.data.blobs` (module) | `data/corpus.py`, `data/extract.py`, `data/urdb.py`, `engine/panels.py` |

**Files that stay byte-identical:** `src/tariff_compiler/__init__.py` and `src/tariff_compiler/engine/__init__.py` (the
PySAM worker runs as `python -m tariff_compiler.engine.pysam_worker` and executes whatever they import), and
`src/tariff_compiler/paths.py` (its location defines the project root).

**CLI command names** (`utc …`): `snapshot`, `fetch-docs`, `build-bench`, `split-overlay`, `plan-spike`, `spike-run`,
`spike-score`, `go-no-go`, `count-books`, `sensitivity`, `ledger`, `inspect`, `inspect-audit`, `probe`, `ir-schema`,
`roundtrip`, `eia861`, `plan-dev-run`, `dev-run`, `dev-score`, `plan-m4`, `m4-loop-run`, `m4-b2n-run`, `m4-derive-n`,
`m4-dev-score`, `m4-traces`, `gtp-e5-dry-run`, `replay-keys` (added in C0 for the replay check).

**Output paths and file formats:** every committed result and run directory listed in `tools/frozen_names.json`
(`output_paths`): `bench-v0/*`, the three plans in `prereg/`, `docs/ir/rate-program-v0.schema.json`, the three results
pages in `docs/`, `runs/p05/`, `runs/p06/`, `runs/m3/`, `runs/m3-dev/`, `runs/m4-dev/` (loop, b2n, derivation, score,
items, traces), `runs/gtp-e5/dry-run.json`, and the git-ignored `data/work/gtp/`, `data/cache/*.sqlite`, `data/spans/`.
Formats are held by the replay check (canonical JSON of every committed result) and by the golden files
(`tests/golden/`, exact bytes of plans, run rows, score rows, spans, traces and report tables).

## Protected paths (§12.2)

Identical to `contraction-base` in every loop (gate `protected_paths`): `tools/`; the gate settings in `pyproject.toml`
(`[tool.mypy]`, `[tool.ruff]`, `[tool.mutmut]`, `[tool.pytest]`); the baselines (`docs/test-baseline.json`,
`docs/coverage-baseline.json`, `docs/static-baseline.json`, `docs/mutation-baseline.json`); the golden files
(`tests/golden/`); the volatile-field list (`tools/volatile_fields.json`); `tests/test_prereg.py`. The C0 tests
(`tests/test_c0_*.py`, `tests/c0_world.py`) change only by the rename map, with no adapters.

Append-only, in `contraction/`: `rename_map.json` and `equivalent-mutants.json` (an entry may be added, never changed or
removed).

## The C0 checks

| Item | Where | What it holds |
| --- | --- | --- |
| A backup | `backup/c0-paid-replies.tar` (git-ignored) | `data/cache/responses.sqlite` + `runs/{p05,m3-dev,m4-dev/loop,m4-dev/b2n}/calls/`: 717 tar entries (470 call files), sha256 `f468640be9b7ef992e84a4eada8d53778999bb0cfa1921bf4bf73761c0cd8741`; cache **605 keys** (cache file sha256 `44d87afa199b…`) |
| B replay check | `tools/replay_check.py`, `tools/volatile_fields.json`, `tools/replay_expected.json`, `utc replay-keys` | 15 frozen $0 commands re-run under a scratch `UTC_ROOT` outside the repo; 18 committed outputs compared as canonical JSON (text for the pages) minus the volatile fields; 715 saved cache keys re-derived from plan + document; cache key count; counts only |
| C cache keys | `tests/test_c0_cache_keys.py` | 11 tests: every P0.5 call, M3 B1/B2 + retry, B2-n, the H1 loop's V2 repair, both models; one key derived by hand from spec §13.1 |
| D golden files | `tests/test_c0_golden.py`, `tests/golden/plans/`, `tests/golden/scores/` | plans (P0.5, M3, M4, B3), M3 score rows/summary/report, M4 summary/report/items; int-in-float, insertion order, `None`, infinity (`"worst"`), non-ASCII |
| E fake-transport runs | `tests/test_c0_e2e.py`, `tests/golden/e2e_*` | spike, M3 + B3, M4 loop + B2-n, orchestrator with escalation: refusal ladder, guard refusals, outage, resume, markers, hard limit ($ per instance), escalation refused by the guard |
| F properties | `tests/test_c0_properties.py` | importer round trip; one period per cell; canonicalization a fixed point; self-score and symmetric scoring; ledger and slice caps; cache key; order-free selection (8 tests, derandomized) |
| G mutation | `tools/mutation.py`, `[tool.mutmut]`, `docs/mutation-baseline.json` | mutmut 3.9 over 33 load-bearing modules on a tree copy (no `.env`, no cache, `UTC_ROOT` = the copy), `tests/test_prereg.py` excluded; per mutant: qualified name, ordinal, function hash, killed |
| H coverage | `docs/coverage-baseline.json` | uncovered lines and branches per module (coverage.py, default suite) |
| I static checks | `pyproject.toml` `[tool.mypy]`, `[tool.ruff]`; `.github/workflows/ci.yml` | `mypy --strict` on src/; ruff (E, W, F, B, UP, SIM, I, C90, PLR0911-0915) on src/ and tests/, sealed files ignored; CI = suite + "does not rise" checks; committed, never pushed |
| K loop scripts | `tools/check_test_diff.py`, `tools/annotations_only.py`, `tools/scorecard.py`, `tools/gate.py` | tested in `tests/test_c0_tools.py` on synthetic inputs |

The volatile-field list ignores commit ids, the CPU projection (seconds per simulation, timed jobs, workers, projected
hours) and the hash of `runs/p06/score.json` quoted in the go/no-go page (that file holds a commit id). It does **not**
ignore charged and cached counters: in these results they are read from the saved call records, so they do not vary
between replays, and comparing them is stricter than §12.1 B asks.

## The scorecard's reviewer JSON (§12.5)

`tools/scorecard.py` reads one file per reviewer per cycle; the reviewer brief asks for exactly this:

```json
{
  "reviewer": "r1",
  "grades": {"devrun/3": 3, "top-level/1": 5, "whole-repo/2": 4},
  "open_findings": {"F7": "fixed", "F9": "open"},
  "new_findings": [{"cell": "devrun/3", "kind": "structural", "file": "src/tariff_compiler/devrun/run.py",
                    "line": 120, "what": "what is wrong", "fix": "the change that would fix it"}]
}
```

A cell is `<package>/<category 1-5>` (top-level modules are the package `top-level`; `whole-repo/2` is category 2 only);
in C3 a cell is `<tests/file.py>/t`. `kind` is `structural` or `small`. The ledger keeps every finding open until both
reviewers of a later cycle report it `fixed` or a ruling settles it; grades are computed from open findings by the
§12.4 table; locks, best grades, progress, the plateau rule and "nothing left to try" are as §12.5-§12.6 state (details
in the module docstring). Commands: `ingest`, `revert`, `rule`, `status`.

## The gate (§12.2)

`uv run python tools/gate.py code` runs, in order: the default suite once with test ids and line/branch coverage, then
the gates `clean_tree`, `suite_green`, `tests_pass_and_skip`, `replay`, `test_diff`, `mutation` (modules changed since
`--since`), `protected_tests`, `prereg`, `mypy`, `ruff`, `protected_paths`, `frozen_names`, `coverage`.
`tools/gate.py tests` swaps the test-id, replay and test-diff gates for `src_frozen` and `mutants_still_killed`.
`--sealed-zero` adds C2's "no type errors in the sealed files". Runtime: recorded by the orchestrator's two runs at the
tag (progress log); on the untouched tree the suite with coverage takes about 50 s and the replay check about 60 s.

## Baselines and metrics (§12.10), measured at C0

| Metric | At `e607b25` (runbook) | At C0 (`contraction-base`) |
| --- | --- | --- |
| Strict type errors in `src/` (`uv run mypy`, config in pyproject) | 112 | **123** in 35 files (77 checked); 0 coded ignores added |
| `dict[str, Any]` in `src/` | 436 | **473** |
| Function names defined in several modules, outside sealed files (module-level `def`) | 11 | **23** (e.g. `summarize` ×5, `validate_plan` ×4, `build_plan` ×3, `render` ×3) |
| Imports of another module's private names (`from tariff_compiler.x import _name`) | 10 | **21** (4 of them in `replay_keys.py`, added in C0) |
| Source lines in `src/` | 10,312 | **11,942** in 77 files |
| Lint findings (ruff, src/ + tests/) | 60 complexity | **474** total; complexity (C901, PLR0911-0915) **82** |
| `monkeypatch.` uses in tests | 101 | **127** (121 outside the C0 tests) |
| Tests | — | 544 passed, 0 skipped, 1 deselected (`docs/test-baseline.json`) |
| Uncovered lines / branches | — | 871 / 381 over 77 modules (`docs/coverage-baseline.json`) |
| Mutation | — | see `docs/mutation-baseline.json` and the summary below |

The runbook's e607b25 counts used narrower definitions in places (mypy without the project config; complexity only);
the C0 column is the baseline the gates use.

### Mutation baseline summary

mutmut 3.9.0, 33 modules, every mutant (no sampling), `tests/test_prereg.py` excluded, 692 s on this machine.
**14,699 mutants, 12,132 killed (82.5%), 2,567 not killed**: 2,415 survived, 144 "no tests" (no test reaches the
function), 8 suspicious; 9 timeouts count as killed. Before the C0 tests the same run killed 11,436 (77.8%).
**No survivor is resolved yet** (none has a new test or an equivalence ruling); see the progress log and the owner
queue. Run-twice agreement on `llm/ledger.py` (315 mutants): 2 of 3 paired runs agreed exactly (233 / 233 killed);
one pair differed on one mutant, `Ledger.by_model#2` (`sqlite3.connect(None)`, which every caller would notice), killed
in one run and not in the other: a nondeterminism in mutmut's per-mutant test selection, not in the tests.

| Module | Mutants | Killed | Not killed | Share | Killed before C0 tests |
| --- | --- | --- | --- | --- | --- |
| `bench/gtr.py` | 338 | 226 | 112 | 66.9% | 226 |
| `bench/lexicon.py` | 202 | 153 | 49 | 75.7% | 153 |
| `bench/plan.py` | 302 | 284 | 18 | 94.0% | 284 |
| `bench/split.py` | 342 | 250 | 92 | 73.1% | 249 |
| `compiler/baselines.py` | 303 | 254 | 49 | 83.8% | 226 |
| `compiler/prompt.py` | 132 | 104 | 28 | 78.8% | 98 |
| `devrun/b3.py` | 165 | 145 | 20 | 87.9% | 133 |
| `devrun/m4plan.py` | 447 | 384 | 63 | 85.9% | 384 |
| `devrun/m4run.py` | 932 | 855 | 77 | 91.7% | 708 |
| `devrun/plan.py` | 478 | 431 | 47 | 90.2% | 433 |
| `devrun/run.py` | 700 | 647 | 53 | 92.4% | 528 |
| `engine/canon.py` | 654 | 521 | 133 | 79.7% | 521 |
| `engine/contract.py` | 753 | 570 | 183 | 75.7% | 565 |
| `gtp/e5.py` | 376 | 193 | 183 | 51.3% | 194 |
| `gtp/ops.py` | 1983 | 1566 | 417 | 79.0% | 1566 |
| `holdout.py` | 148 | 129 | 19 | 87.2% | 129 |
| `ir/expand.py` | 82 | 79 | 3 | 96.3% | 79 |
| `ir/importer.py` | 661 | 490 | 171 | 74.1% | 490 |
| `ir/model.py` | 47 | 45 | 2 | 95.7% | 45 |
| `ir/mutate.py` | 777 | 701 | 76 | 90.2% | 701 |
| `ir/project.py` | 213 | 157 | 56 | 73.7% | 157 |
| `llm/cache.py` | 69 | 47 | 22 | 68.1% | 38 |
| `llm/client.py` | 607 | 480 | 127 | 79.1% | 392 |
| `llm/ledger.py` | 315 | 233 | 82 | 74.0% | 229 |
| `llm/models.py` | 12 | 11 | 1 | 91.7% | 11 |
| `obs.py` | 57 | 44 | 13 | 77.2% | 39 |
| `orchestrator/machine.py` | 1074 | 934 | 140 | 87.0% | 845 |
| `orchestrator/select.py` | 196 | 178 | 18 | 90.8% | 178 |
| `spike/run.py` | 1169 | 992 | 177 | 84.9% | 821 |
| `verify/v1.py` | 230 | 218 | 12 | 94.8% | 218 |
| `verify/v2.py` | 266 | 248 | 18 | 93.2% | 247 |
| `verify/v5.py` | 100 | 84 | 16 | 84.0% | 70 |
| `viewer.py` | 569 | 479 | 90 | 84.2% | 479 |
