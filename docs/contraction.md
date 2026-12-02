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
| `tariff_compiler.data.blobs.put`, `get`, `blob_path` (reached through the module) | `data/corpus.py`, `data/urdb.py`, `engine/panels.py` (`put`); `data/urdb.py` (`get`); `data/extract.py` (`blob_path`) |
| `tariff_compiler.paths.BENCH`, `WORK` (reached through the module) | `bench/build.py`, `bench/split.py`, `data/corpus.py`, `data/urdb.py`, `engine/panels.py` (`BENCH`); `data/extract.py`, `engine/panels.py` (`WORK`) |

**`src/tariff_compiler/replay_keys.py` and every name it imports** are frozen too (§12.1 B: a refactor of `src/` cannot
change the checker): the file stays byte-identical, and `paths.ROOT`, `llm.cache.ResponseCache`, `llm.client.CHAT_URL`
and `request_material`, `spike.prompt` (`load_template`, `build_messages`), `spike.run` (`check_dev`, `model_settings`,
`bench_unpinned`, `load_bench`), `spike.wiring._pages_loader`, `compiler.prompt` (`load_template`, `build_messages`),
`compiler.baselines.CacheSender` and `compile_b2`, `devrun.wiring._descriptor` and `_meta`, and `devrun.m4score.Inst`,
`Sources` and `replay_loop` keep importing from where they are. `tests/test_c0_tools.py` derives from the AST of the 15
sealed files and `replay_keys.py` every unsealed name they import at run time and every attribute they reach through an
unsealed module binding, and requires each to be listed in `tools/frozen_names.json` (imports under `if TYPE_CHECKING:`
and names inside annotations are not run-time uses, so C2 may add them).

**Files that stay byte-identical:** `src/tariff_compiler/__init__.py` and `src/tariff_compiler/engine/__init__.py` (the
PySAM worker runs as `python -m tariff_compiler.engine.pysam_worker` and executes whatever they import),
`src/tariff_compiler/paths.py` (its location defines the project root), and `src/tariff_compiler/replay_keys.py`.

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
(`[tool.mypy]`, `[tool.ruff]`, `[tool.mutmut]`, `[tool.pytest]`, `[tool.coverage]`) and `[dependency-groups]`, with
`uv.lock` (the gate tools' versions change the counts they compare); `.github/workflows/ci.yml`; the baselines
(`docs/test-baseline.json`, `docs/coverage-baseline.json`, `docs/static-baseline.json`, `docs/mutation-baseline.json`);
the golden files (`tests/golden/`); the volatile-field list (`tools/volatile_fields.json`); `tests/test_prereg.py`. The C0 tests
(`tests/test_c0_*.py`, `tests/c0_world.py`) and `tests/conftest.py` change only by the rename map in C1 and C2, with no
adapters (`test_diff`); in C3 (`gate.py tests`) they, the golden files and `tests/test_prereg.py` must be identical to
`contraction-code-done`. In every loop no `conftest.py` may be added or changed outside `tests/` (pytest would load it
for every frozen test).

**Adapters (§12.3).** `tools/check_test_diff.py` accepts only `wrap: <module>.<Class>.from_json` (with an integer
`arg`) or `result: <module>.<Class>.to_json`, one per entry, and only if the entry's `roundtrip_test` is a module-level
Hypothesis `@given` test that references both `<Class>.from_json` and `<Class>.to_json` and passed in the gate's suite
run (the gate hands it the passed junit ids). Anything else is an `adapter_problems` entry with a reason code.

**Renames (§12.3).** `tools/check_test_diff.py` accepts a rename only if it moves `tariff_compiler` code: `old` is a
`tariff_compiler.` module or top-level name that existed at the base and no longer resolves in the tree (no shim left
behind), and `new` is a `tariff_compiler.` module or top-level name that resolves now. Anything else (a test helper such
as `c0_world.check_golden`, a name that never existed, one that still resolves, a target that does not exist) is a
`rename_problems` entry and the check fails, even when the generated tests equal the tree.

**Pairing for the mutation and coverage gates.** A module rename pairs the two modules; an attribute rename pairs the
attribute's new module with its old one; and `rename_map.json` may hold `"pairs": [{"new": "src/.../budget.py", "from":
["src/.../ledger.py"]}]` for a module that received code by a move no rename describes. A baseline module gone from the
tree with nothing mapping it, a new `src/` module with code that nothing pairs, and a `pairs` entry whose `from` did not
exist at the base or whose `new` does not exist fail both gates. **An entry pairs only when code moved** (review
C0-round2-code F1): a `pairs` entry, and a module rename into a module that existed at the base, need a name that a
source module defined at the base (def, class or assignment; an import is not code), no longer defines, and that `new`
defines now and did not define at the base (`no_code_moved` otherwise); an attribute rename between two modules needs a
new name that its module did not bind at the base, or a module that is new (`new_bound_at_base` otherwise; to merge two
existing names, rename both to a new one). A rename within one module pairs nothing and is never refused. A refused
entry pairs nothing and fails both gates. **Functions do not leave the measured set** (review C0-round2-code F2): the
mutation gate fails with `lost_functions` on a qualname that holds a baseline-killed mutant and that no current module
of its group holds any more (moved into a module outside the mutation baseline, deleted, or renamed), unless an
accepted rename names it (`old` = that module's name, or the class that holds the method) and code of that size
arrived at the rename's new name: its mutant count in its module grew since the base by at least the base mutant count
of every name the map renames into it (review C0-round3-tests F1). Its base size is the name's base mutants summed
over every baseline module of the destination module's connected group, not looked up under its current path (review
C0-round3-code F1), so a destination whose module was renamed in the same map, or that moved under its own name through
a `pairs` entry, does not count its whole current size as growth. This fails closed when the destination name also
existed in another baseline module of its group (e.g. two `main` functions): rename into a name no group module had at
the base. Inlining a helper into its caller is declared as a
rename within the module (`pkg.mod._helper` -> `pkg.mod.caller`); the caller grew by the helper's mutants, so it is
excused, while the same entry does not excuse a helper that went to another module (its call site adds a mutant or
two, not the helper's count). Killed shares are compared
as exact fractions, not rounded. Pairings join modules into connected groups, and each
group is compared whole (review C0-round2-tests F1): the pooled baseline of every group module in the baseline (a
receiving module that existed at the base keeps its own baseline) against the pooled current numbers of every group
module that exists now (a source that still exists counts once, not as each new module's allowance). Mutation compares
the pooled killed share (every current module of a touched group is run); coverage compares the summed uncovered lines
and summed uncovered branches, and fails on a group module with code that the coverage run did not measure. Results are
labelled by the group's current modules joined with `+`.

Append-only, in `contraction/`: `rename_map.json` and `equivalent-mutants.json` (an entry may be added, never changed or
removed). **Only ruled entries of `equivalent-mutants.json` count** (§12.2): an entry is `"<qualname>#<n>": {"ruling":
"M<k>", "reason": "..."}`, and it leaves the killed share only if the scorecard ledger holds ruling `M<k>` for that
module and mutant with the outcome `equivalent` (`tools/scorecard.py rule-mutant`, run by the orchestrator after the
third reviewer rules). Any other entry is reported as `unruled_equivalents`, stays in the share, and fails the
`mutation` gate.

## The C0 checks

| Item | Where | What it holds |
| --- | --- | --- |
| A backup | `backup/c0-paid-replies.tar` (git-ignored) | `data/cache/responses.sqlite` + `runs/{p05,m3-dev,m4-dev/loop,m4-dev/b2n}/calls/`: 717 tar entries (470 call files), sha256 `f468640be9b7ef992e84a4eada8d53778999bb0cfa1921bf4bf73761c0cd8741`; cache **605 keys** (cache file sha256 `44d87afa199b…`) |
| B replay check | `tools/replay_check.py`, `tools/volatile_fields.json`, `tools/replay_expected.json`, `utc replay-keys` | 15 frozen $0 commands re-run under a scratch `UTC_ROOT` outside the repo; 18 committed outputs compared as canonical JSON (text for the pages) minus the volatile fields, and each JSON output also byte for byte as written with only the volatile values masked (indent, key order, escaping, number spelling); the 3 git-ignored `items.jsonl` files the scoring commands rewrite compared byte for byte with the working tree's (count of differing lines only); `utc replay-keys` only emits the saved and re-derived key of every saved call (715), and the checker in `tools/` counts them (a missing derivation is never equal), re-hashes each cache row's stored request with its own copy of the spec §13.1 key function, and checks the key counts; counts only |
| C cache keys | `tests/test_c0_cache_keys.py` | 11 tests: every P0.5 call, M3 B1/B2 + retry, B2-n, the H1 loop's V2 repair, both models; one key derived by hand from spec §13.1 |
| D golden files | `tests/test_c0_golden.py`, `tests/golden/plans/`, `tests/golden/scores/` | plans (P0.5, M3, M4, B3), M3 score rows/summary/report, M4 summary/report/items; int-in-float, insertion order, `None`, infinity (`"worst"`), non-ASCII |
| E fake-transport runs | `tests/test_c0_e2e.py`, `tests/golden/e2e_*` | spike, M3 + B3, M4 loop + B2-n, orchestrator with escalation: refusal ladder, guard refusals, outage, resume, markers, hard limit ($ per instance), escalation refused by the guard |
| F properties | `tests/test_c0_properties.py` | importer round trip; one period per cell; canonicalization a fixed point; self-score and symmetric scoring; ledger and slice caps; cache key; order-free selection (8 tests, derandomized) |
| G mutation | `tools/mutation.py`, `[tool.mutmut]`, `docs/mutation-baseline.json`, `tools/mutation_equivalent.json`, `tests/test_c0_survivors_*.py` | mutmut 3.9 over 33 load-bearing modules on a tree copy (no `.env`, no cache, `UTC_ROOT` = the copy), `tests/test_prereg.py` excluded; per mutant: qualified name, ordinal, function hash, killed; a mutant whose worker failed outside the tests (exit 35) is re-run before it is recorded; survivors that no test should kill are listed with a class and reason (see below) |
| H coverage | `docs/coverage-baseline.json` | uncovered lines and branches per module (coverage.py, default suite) |
| I static checks | `pyproject.toml` `[tool.mypy]`, `[tool.ruff]`; `.github/workflows/ci.yml` | `mypy --strict` on src/; ruff (E, W, F, B, UP, SIM, I, C90, PLR0911-0915) on src/ and tests/, sealed files ignored; CI = suite + `tools/gate.py static` (the gate's own mypy and ruff checks); committed, never pushed |
| K loop scripts | `tools/check_test_diff.py`, `tools/annotations_only.py`, `tools/scorecard.py`, `tools/gate.py` | tested in `tests/test_c0_tools.py` on synthetic inputs; every gate of `gate.py` has a passing and a failing case on a throwaway git repository (protected file, gate setting, append-only entry, conftest, edited C0 test in C3, frozen import / `__init__` / CLI name, coverage with and without a rename pairing, mutation share, mypy and `--sealed-zero`, ruff, `src/` after code-done, a lost kill in C3, a red suite at `record`, a skipped gate, ignored data written by the suite) |

## Mutation baseline: survivors (§12.1 G)

`docs/mutation-baseline.json` (C0 fix run 5, 2026-12-02): 14,699 mutants, 13,112 killed (89.2%), 217 listed in
`tools/mutation_equivalent.json`, **1,370 survivors not yet resolved** (neither killed nor listed): **§12.1 G "each
survivor gets a test or is listed" is NOT met; the remainder is an owner-queue deferral (DECISIONS Q51), not a pass.**
The list's classes: equivalent (no observable difference, argued per entry), equivalent in practice / in effect (a
difference no run or caller can reach, each with its argument), unreachable guard, `message` (only an exception's
human-readable text changes: the reason code is unchanged and no caller or frozen format reads the text; this covers
`ProjectionError` and `ImportFailed` details, never `NotScorable`, whose text `bench/build.py` persists), and
`unreachable under R2` (`live_transport` past the paid switch). Listed entries do not count in the killed share.
17 modules have no unresolved survivor (the 12 of the previous run plus the sealed `bench/gtr.py`, `bench/lexicon.py`,
`bench/split.py`, `engine/canon.py` and `gtp/e5.py`, resolved by `tests/test_c0_survivors_{gtr,lexicon,split,canon,
gtp_e5}.py`); `engine/contract.py` keeps 64, all in the PySAM probe/compare path (its pure parts are covered by
`tests/test_c0_survivors_contract.py`). Run-twice agreement: `tools/mutation.py agree`.

| Module | Mutants | Killed | Listed | Unresolved | Killed share (listed not counted) |
| --- | --- | --- | --- | --- | --- |
| `gtp/ops.py` | 1983 | 1571 | 0 | 412 | 0.7922 |
| `spike/run.py` | 1169 | 993 | 0 | 176 | 0.8494 |
| `ir/importer.py` | 661 | 494 | 16 | 151 | 0.7659 |
| `orchestrator/machine.py` | 1074 | 986 | 0 | 88 | 0.9181 |
| `devrun/m4run.py` | 932 | 855 | 0 | 77 | 0.9174 |
| `ir/mutate.py` | 777 | 701 | 0 | 76 | 0.9022 |
| `engine/contract.py` | 753 | 683 | 6 | 64 | 0.9143 |
| `devrun/m4plan.py` | 447 | 384 | 0 | 63 | 0.8591 |
| `devrun/run.py` | 700 | 647 | 0 | 53 | 0.9243 |
| `compiler/baselines.py` | 303 | 256 | 0 | 47 | 0.8449 |
| `devrun/plan.py` | 478 | 433 | 0 | 45 | 0.9059 |
| `ir/project.py` | 213 | 157 | 22 | 34 | 0.8220 |
| `compiler/prompt.py` | 132 | 104 | 0 | 28 | 0.7879 |
| `devrun/b3.py` | 165 | 145 | 0 | 20 | 0.8788 |
| `bench/plan.py` | 302 | 284 | 0 | 18 | 0.9404 |
| `verify/v2.py` | 266 | 248 | 0 | 18 | 0.9323 |
| `bench/gtr.py` | 338 | 323 | 15 | 0 | 1.0000 |
| `bench/lexicon.py` | 202 | 194 | 8 | 0 | 1.0000 |
| `bench/split.py` | 342 | 332 | 10 | 0 | 1.0000 |
| `engine/canon.py` | 654 | 638 | 16 | 0 | 1.0000 |
| `gtp/e5.py` | 376 | 371 | 5 | 0 | 1.0000 |
| `holdout.py` | 148 | 141 | 7 | 0 | 1.0000 |
| `ir/expand.py` | 82 | 82 | 0 | 0 | 1.0000 |
| `ir/model.py` | 47 | 45 | 2 | 0 | 1.0000 |
| `llm/cache.py` | 69 | 58 | 11 | 0 | 1.0000 |
| `llm/client.py` | 607 | 583 | 24 | 0 | 1.0000 |
| `llm/ledger.py` | 315 | 261 | 54 | 0 | 1.0000 |
| `llm/models.py` | 12 | 11 | 1 | 0 | 1.0000 |
| `obs.py` | 57 | 55 | 2 | 0 | 1.0000 |
| `orchestrator/select.py` | 196 | 196 | 0 | 0 | 1.0000 |
| `verify/v1.py` | 230 | 227 | 3 | 0 | 1.0000 |
| `verify/v5.py` | 100 | 100 | 0 | 0 | 1.0000 |
| `viewer.py` | 569 | 554 | 15 | 0 | 1.0000 |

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
in the module docstring). A package's grading count includes the cycle being ingested, so a new finding raised in the
package's third grading is already held to the lock. Commands: `ingest`, `revert`, `rule`, `rule-mutant` (the third
reviewer's ruling on a proposed equivalent mutant: `--module`, `--mutant`, `--outcome equivalent|not_equivalent`; it
prints the ruling id `M<k>` the `equivalent-mutants.json` entry must cite), `status`. The state file is
`.agent/project/contraction-ledger.json`; besides cycles, findings, cells and the settled entries it holds `packages`
(cycles in which each package was graded) and `mutant_rulings`.

## The gate (§12.2)

`uv run python tools/gate.py code` runs, in order: the default suite once with test ids and line/branch coverage, then
the gates `clean_tree`, `suite_green`, `tests_pass_and_skip`, `replay`, `test_diff`, `mutation` (modules changed since
`--since`), `protected_tests`, `prereg`, `mypy`, `ruff`, `protected_paths`, `frozen_names`, `coverage`.
`tools/gate.py tests` swaps the test-id, replay and test-diff gates for `src_frozen` and `mutants_still_killed`, and its
`protected_paths` also holds the C0 tests to `contraction-code-done`. `--sealed-zero` adds C2's "no type errors in the
sealed files". `mypy` fails when mypy exits other than 0/1 or prints "prevented further checking" (a blocking error
hides every other error), and when the count of type-check suppressions in `src/` outside the sealed files (`# type:
ignore`, `# mypy: ignore-errors` / `disable-error-code`, `@no_type_check`) rises above `type_ignores` in
`docs/static-baseline.json`; a `type: ignore` in a sealed file must be coded (`[code]`, §12.7). `ruff` fails when ruff
exits other than 0/1 or its JSON does not parse, and when the count of `# noqa` comments in `src/` and `tests/` rises.
`mutation` and `mutants_still_killed` both call `tools/mutation.py`'s one `compare` (a mutant missing from the current
run counts as lost). `tools/gate.py static` runs the mypy and ruff gates alone (CI). `clean_tree` compares `git status`
(each line with the content hash of its file, so a dirty file rewritten by the suite is seen) before and after the
suite and also fingerprints the git-ignored data
no test may write (`data/cache`, `data/spans`, `data/work`, `runs/`, `backup/` by sha256 and size, `data/raw` by size
and mtime); it reports counts per data root only. `--skip GATE` is a diagnostic: a skipped gate is reported as not
passed and the exit code is 1. The gate's suite runs with `UTC_WRITE_GOLDEN=0`. Runtime: recorded by the orchestrator's two runs at the
tag (progress log); on the untouched tree the suite with coverage takes about 50 s and the replay check about 60 s.

## Baselines and metrics (§12.10), measured at C0

| Metric | At `e607b25` (runbook) | At C0 (`contraction-base`) |
| --- | --- | --- |
| Strict type errors in `src/` (`uv run mypy`, config in pyproject) | 112 | **123** in 35 files (77 checked); 9 type-check suppressions outside the sealed files (`type_ignores`, gated) and 1 coded ignore in a sealed file; 12 `# noqa` in src/ + tests/ (gated) |
| `dict[str, Any]` in `src/` | 436 | **473** |
| Function names defined in several modules, outside sealed files (module-level `def`) | 11 | **23** (e.g. `summarize` ×5, `validate_plan` ×4, `build_plan` ×3, `render` ×3) |
| Imports of another module's private names (`from tariff_compiler.x import _name`) | 10 | **21** (4 of them in `replay_keys.py`, added in C0) |
| Source lines in `src/` | 10,312 | **11,942** in 77 files |
| Lint findings (ruff, src/ + tests/) | 60 complexity | **474** total; complexity (C901, PLR0911-0915) **82** |
| `monkeypatch.` uses in tests | 101 | **144** (121 outside the C0 tests) |
| Tests | — | 770 passed, 0 skipped, 1 deselected (`docs/test-baseline.json`; 627 before C0 fix run 5, 602 before fix run 4, 544 before the first fix run) |
| Uncovered lines / branches | — | 728 / 323 over 77 modules (`docs/coverage-baseline.json`, C0 fix run 5; 779 / 354 before it, 871 / 381 before the first fix run) |
| Mutation | — | see `docs/mutation-baseline.json` and the summary below |

The runbook's e607b25 counts used narrower definitions in places (mypy without the project config; complexity only);
the C0 column is the baseline the gates use.

### Mutation baseline summary

mutmut 3.9.0, 33 modules, every mutant (no sampling), `tests/test_prereg.py` excluded, 590 s on this machine (C0 fix
run 5; 12 worker-error mutants re-run, 0 left). **14,699 mutants, 13,112 killed (89.2%), 217 listed, 1,370
unresolved**; per module in "Mutation baseline: survivors" above. Earlier: 12,475 killed / 119 listed / 2,105
unresolved (C0 fix run 1); 12,132 killed, none resolved (first C0 run, 4f6b0c7); 11,436 (77.8%) before the C0 tests.

**Run-twice agreement.** A second full run of the first baseline's tree disagreed with it on 10 of 14,699 mutants: 9
were mutmut worker errors (exit 35, "suspicious": the worker failed outside the tests, under load), and one,
`devrun/m4run.py` `run_b2n#239` (`ThreadPoolExecutor(max(2, workers))`), was killed or not depending on thread
scheduling. The harness now re-runs worker-error mutants by name before recording them (9 re-run in the fix run's full
run, 0 left), and `tests/test_c0_survivors_runs.py` kills `run_b2n#239` deterministically (a one-worker B2-n run never
has two calls in flight; 5 of 5 runs failed under the mutant). After both: `tools/mutation.py agree` on
`llm/ledger.py` (315 mutants, 261 / 261 killed) and on `devrun/m4run.py` (932 mutants, 855 / 855 killed): no
disagreement.
