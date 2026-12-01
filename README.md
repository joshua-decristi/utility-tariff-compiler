# utility-tariff-compiler

> README stub (Phase 0). The headline, results and "what didn't work" sections are written by the owner after the sprint (spec §22).

**Problem.** Utility tariffs are legal documents. To compute a bill from one, its prices, hours, seasons and tiers must be turned into a program that a bill engine can run.

**Thesis.** Can an LLM document compiler tell when its own output is wrong, without labels at inference time, when the only public label source (URDB) is noisy? The headline result will be a risk–coverage curve on held-out real tariffs. All claims are about the *base-tariff bill*, never a real bill.

Status: **Phase 0** (feasibility spike). P0.0–P0.4 are implemented and cost $0. See `bench-v0/` for the frozen artifacts and `docs/adr/` for the decisions.

## Quick start

```bash
uv sync
uv run pytest                    # offline, free, deterministic (network/paid/slow tests are deselected)
uv run utc ledger                # spend ledger: soft cap, sub-budgets, per model, held reservations, stop flag
```

Rebuilding the benchmark from scratch downloads public data. No inference is called and the cost is $0:

```bash
uv run utc snapshot              # freeze the URDB dump (refuses if bench-v0/urdb_snapshot.json exists)
uv run utc fetch-docs            # fetch cited documents (content-addressed under data/raw/, resumable)
uv run python -c "from tariff_compiler.engine.panels import build_panels; build_panels()"   # NREL load panels
uv run utc build-bench           # P0.2: GT-R filter, exclusions, yield, split (add --freeze-split once)
uv run utc count-books           # P0.3: books + GT-L candidates
uv run utc sensitivity           # P0.4: label sensitivity test + compute gate (exit code 1 on failure)
```

`utc sensitivity` writes `bench-v0/sensitivity.json` by default, together with `bench-v0/manifest.json` and the
git-ignored per-row file `data/work/sensitivity_rows.jsonl`. Pass `--out <path>` (outside the repo, or under the
git-ignored `data/work/`) to keep all three unchanged: such a run writes only the summary at `<path>` (plus, on a
cold run, the git-ignored bill and page caches). Pass `--budget-hours H` to change the compute-gate budget (default 8 h, one night).
`runtime.cold` gives the cold computation recorded in the bill cache, so it is the same for a cold run and a cache
replay. `runtime.this_run` (wall clock, simulations, cache hits) gives what the invocation itself did. It is printed
on stdout but not written to the file, so a cache replay leaves the committed artifact byte-identical.

Documents are not redistributed. `bench-v0/docs_manifest.jsonl` lists each document's URL, sha256 and Wayback capture.

## Layout

See ADR-002. Model calls go through `tariff_compiler.llm.client.OpenRouterClient`, which applies allow-list → cache →
reservation → call → reconcile against the shared SQLite ledger, with a pinned route per model (ADR-009, ADR-007).
Live calls need `UTC_ALLOW_PAID=1`; only then does the client read `OPENROUTER_API_KEY` (environment, else `.env`).
The key is never logged. `uv run utc probe --model <id>` makes the first, checking call to a model.

## The pin and single-item viewing

`prereg/` holds the pre-registration pin (`prereg-v0`): hashes, versions, the P0.5 plan, the order of events and the
choices awaiting the owner. `tests/test_prereg.py` recomputes it. `bench-v0/split.json` is the split in force
(`split-v0.json` is the stratified split before inspected utilities moved to dev).

```bash
uv run utc inspect record <urdb-label>        # one URDB record, dev utilities only (logged)
uv run utc inspect doc <sha256> [--page N]    # one document or page, dev utilities only (logged)
uv run utc inspect-audit                      # every non-dev item through the refusal path; counts only, exit 1 on a leak
```

`utc inspect` is the only way to look at a single item. It refuses anything not tied to dev utilities only (exit 2)
and appends every request to `bench-v0/inspect_log.jsonl` (identifiers and reason codes only).

## Phase 0 spike (P0.5–P0.7)

```bash
UTC_ALLOW_PAID=1 uv run utc probe --model <id>   # first call to a model, with the plan's reasoning setting
UTC_ALLOW_PAID=1 uv run utc spike-run           # P0.5: prereg/p05-plan.json once, dev only (exit 2 = refused)
uv run utc spike-score                          # P0.6: $0 replay from the cache; runs/p06/score.json
uv run utc go-no-go                             # docs/phase0-go-no-go.md from the committed artifacts
```

The spike's output contract is URDB-shaped JSON with a citation `{page, quote}` per scored number, a different
contract from the MVP's `RateProgram` IR. The runner refuses a second run (`runs/p05/run_marker.json` holds the
commit), any non-dev instance before a document is loaded, and uncommitted changes. Per-call replies are written to
the git-ignored `runs/p05/calls/`; aggregates to `runs/p05/summary.json` and `runs/p06/score.json`. P0.7 notes
(ComStock licence, EIA-861 fields for V5): `docs/p07-research.md`.

## Roadmap

Code Mode navigation of tariff books (January, runway #1), then open-world selective prediction (spec §19.4).

## License

Apache-2.0 (code). URDB is CC0. ResStock/ComStock profiles are CC-BY-4.0 (NREL).
