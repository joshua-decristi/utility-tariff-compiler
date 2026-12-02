# prereg-v0: the pin before the first paid call

**ratified: delegated** (hillclimb v6 §3 step 4; the owner ratifies later, the run proceeds on these defaults).

Pinned on 2026-12-01 by the M1.5 implementer, before any paid call (the OpenRouter ledger is at $0; the M1
OpenCode ledger has 0 calls). The tag `prereg-v0` is created by the orchestrator after both reviews pass.

| File | What it pins |
| --- | --- |
| `hashes.json` | sha256 of the benchmark artifacts (URDB snapshot manifest, docs manifest, bench manifest, instance table, yield, sensitivity, books, panels, `split-v0.json`, `split.json`, `preinspected.json`), of this directory's plan and price files, of `spec.md` and `plan.md` (git-ignored; `plan.md` was `hillclimb.md` until amendment 16), and of the filter / extractor / split / scoring source files; the filter, extractor, scoring and engine versions; the scoring parameters; the paid-run limits and prices. `tests/test_prereg.py` recomputes all of it |
| `owner-ratification.md` | Every choice the code makes that the spec does not |
| `order-of-events.md` | When yield and sensitivity results were visible before filter, fetch or scoring code changed; how often each ran |
| `p05-plan.json` | The P0.5 spike plan (hillclimb §2.2): 20 stratified dev instances, calls per instance, temperatures, `max_tokens`, sub-budget, worst case |
| `openrouter_prices.json` | The public OpenRouter listing for the two allowed models, read 2026-12-01T19:35Z |
| `p05-prompt.md` | The P0.5 prompt (system, open-book and closed-book sections); its sha256 is in `p05-plan.json` (amendment 2) |
| `AMENDMENTS.md` | Changes after the tag: 1 (GLM reasoning "low", 16384 tokens), 2 (prompt pointer) |
| `tools/scan_transcripts.py` | The identifier-only transcript scan behind `bench-v0/preinspected.json`. Its `split_v0` column comes from `split-v0.json`; detail goes to `--out` (default `data/work/scan_out.json`, git-ignored; a path in `prereg/` is refused) |

## The split move (hillclimb §3 step 2)

| | split-v0 (`278116d2…98d0e108`) | split (`f2552637…2e85a35c`) |
| --- | --- | --- |
| dev GT-R | 66 instances / 34 docs / 16 utilities | **113 / 49 / 20** |
| test GT-R | 184 instances / 89 docs / 37 utilities | **137 / 74 / 33** |
| dev / test GT-R-unknown | 16 / 2 / 1 and 10 / 6 / 3 | unchanged |

Moved test → dev: 803, 9094, 15500, 18429. Already dev: 15473, 17718. Listed but outside the split: 6452, 6455,
16609, 13216, 22500, 24211, 1015, 15472. Test stays above the floors (40 GT-R docs, 15 utilities): no flag.

## Versions

`FILTER_VERSION = gtr-role-1`, `EXTRACTOR_VERSION = pypdf-1`, `SCORING_VERSION = urdbjson-contract-1`,
`ENGINE_VERSION = pysam-7.1.1/rates-1/timed`, importer: none yet.

## Known gaps in the pin

- `bench-v0/sensitivity.json` describes split-v0 dev (66 records); it was not re-run on the overlaid dev.
- The P0.5 prompt was added in M2 (amendment 2). The label sensitivity test on the overlaid dev split runs once
  inside `utc spike-score` and is written to `runs/p06/sensitivity-dev.json`, beside the pinned split-v0 one.
- `preinspected.json` states how complete it is: identification needs a name, label or hash in the same tool call.
