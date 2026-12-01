# The real order of events before prereg-v0

Written by the M1.5 implementer on 2026-12-01 from `progress.md` and from a script over the agent transcripts. The
script printed only timestamps, agent ids, command verbs and the source file names that were edited, never
results or content (times are UTC). "Visible" means the result was printed to an agent before the code changed.

## Timeline

| Time (UTC) | What happened | Result visible? | Code changed afterwards |
| --- | --- | --- | --- |
| before 17:25 | Filter rule (lexicon, windows, region, presence) written. No yield existed | no | — |
| 17:25 | `utc fetch-docs`, first full fetch (old User-Agent containing "fetcher") | fetch counts | — |
| 17:47 | **First `utc build-bench`** (dry run, no split) | **yield (partial)** | yes, see next rows |
| 17:49 | **Sensitivity dry run in a Python script over every GT-R instance available then, before the split existed (dev and future test)** | **338/339 material mutants detected; one missed example printed by label (a utility now moved to dev)** | yes |
| 17:50–17:59 | Edits to `data/urdb.py` (CSV→JSON bug: `flatDemandMonth_*` ignored), `engine/canon.py`, `engine/contract.py`, `engine/panels.py`; `multiple_sources` exclusion added; fetch User-Agent changed after Duke Energy returned 403 | — | these are the changes |
| 17:53 | `utc fetch-docs --retry-failed` with the new User-Agent (232 URLs recovered) | fetch counts | — |
| 18:01 | **`utc build-bench --freeze-split`: split frozen** (250 GT-R / 123 docs / 53 utilities) | **yield** | yes (next row) |
| 18:03 | `utc sensitivity --split dev` twice | **sensitivity (dev)** | yes |
| 18:0x | Edits to `engine/canon.py`, `engine/engine.py`, `engine/mutate.py`, `engine/sensitivity.py` (cleanups) | — | — |
| 18:04, 18:07 | Two rebuilds (`build-bench --freeze-split`) reproduced `instances.jsonl` and `split.json` byte-for-byte; sensitivity re-run each time | yield, sensitivity | — |
| 18:10–18:11 | Manual verifier rebuild + `count-books` + sensitivity | yield, sensitivity | — |
| 18:13–18:24 | Fix runs 1–2: compute gate projected 0.0 CPU-h on a cache replay → `engine/engine.py`, `engine/sensitivity.py`, `pipeline.py` changed (cold timing, `runtime.cold`) | **sensitivity** | yes |
| 18:2x–18:3x | Round-1 test review: `engine/contract.py`, `engine/canon.py` (tests B1–B4) | sensitivity | yes |
| 18:3x–18:4x | Fix run 3: `sensitivity.write_artifact`, `pipeline.py` | sensitivity | yes |
| 18:5x–19:0x | Fix run 6 (code review F1–F9): `contract.score` materiality, duplicate collapse (`bench/build.py`), presence denominators, fetch deadline (`data/fetch.py`), subprocess parsing (`data/extract.py`), demand probes, `canon.hour_boundaries` (`bench/gtr.py` refactor). `yield.json` presence keys refreshed from the committed rows (filter not re-run); sensitivity re-run twice | **yield, sensitivity** | yes |
| 19:1x | Fix run 8: sensitivity rows-file write condition (`pipeline.py`); review round 2 edits to `engine/canon.py`, `engine/contract.py` | sensitivity | yes |
| 19:2x–19:3x | Fix run 9: `engine/sensitivity.py::summarize` (errored mutants) | sensitivity (re-summarized, not re-run) | yes |
| 19:35 (M1.5) | OpenRouter listing read; `preinspected.json`; split overlay; P0.5 plan; this pin. No filter, fetch or scoring code changed in M1.5 except `SCORING_VERSION` (a constant) and a redaction of non-dev examples in the sensitivity summary (dev output unchanged) | — | — |

## Each time a yield or sensitivity result was visible before filter, fetch or scoring code changed

1. **17:47 yield → 17:50–17:59 filter/fetch/conversion changes.** After the first partial build: the CSV→JSON
   `flatDemandMonth` bug fix, the `multiple_sources` exclusion, and the User-Agent change with one retry. The
   GT-R rule (lexicon, windows, region, presence) was not changed. The implementer also printed a sample of
   alignment failures with document text (FPL cents-in-table and others) and chose not to widen cents recognition
   (`preinspected.json` lists those utilities).
2. **17:49 sensitivity (all GT-R, pre-split) → 17:5x scoring changes** in `canon.py`, `contract.py`, `panels.py`.
3. **18:03 sensitivity (dev) → 18:0x scoring cleanups** in `canon.py`, `engine.py`, `mutate.py`, `sensitivity.py`; the
   rebuilds then reproduced the instance table and split byte-for-byte.
4. **18:16 sensitivity (dev, 0.0 CPU-h on a replay) → compute-gate fix** (fix runs 1–2).
5. **18:2x–18:4x sensitivity (dev) → test-review fixes** in `contract.py`, `canon.py`, `sensitivity.py`, `pipeline.py`.
6. **Committed yield + sensitivity → fix run 6 (F1–F9)**, including `bench/build.py` (duplicate collapse),
   `bench/gtr.py` (refactor), `data/fetch.py`, `data/extract.py` and the presence-rate denominators in `yield.json`.
   Every change came from a review finding; GT-R membership, `instances.jsonl` and the split did not change.
7. **Committed sensitivity → fix runs 8–9** (`pipeline.py`, `sensitivity.py` summarize; `canon.py`/`contract.py` in
   review round 2). Labels unchanged: 232/232 material mutants incorrect, 223/223 identities correct.

## How many times the sensitivity test ran

- **25 invocations of `uv run utc sensitivity`** (18:03 to 19:12): 13 wrote the committed path (`--out` did not exist
  before about 18:20), 12 used `--out` to a scratch or work file (2 of those with `--budget-hours 0.001` to force a
  failing gate). Most after 18:16 were cache replays (0 simulations).
- **4 Python commands calling the sensitivity runner directly**: the 17:49 dry run over every GT-R instance
  (before the split, so it included instances now in test) and 3 commands at 18:13–18:16 during fix run 1.
- Total: **29 commands**, an upper bound on runs (a command may have failed). Only the 17:49 run touched instances
  outside dev; every later run used `--split dev` (the default).

## Yield

`utc build-bench` ran **5 times** (17:47 dry run; 18:01 freeze; 18:04 and 18:07 rebuilds; 18:10 verifier rebuild).
Fix run 6 also recomputed `yields()` from the committed rows, without re-running the filter.
The filter rule was never changed after a yield was visible; the pre-freeze changes were the conversion bug, an
exclusion and fetch retries, which changed the input set.
