# utility-tariff-compiler

> README stub (Phase 0). The headline, results and "what didn't work" sections are written by the owner after the sprint (spec §22).

**Problem.** Utility tariffs are legal documents. To compute a bill from one, its prices, hours, seasons and tiers must be turned into a program that a bill engine can run.

**Thesis.** Can an LLM document compiler tell when its own output is wrong, without labels at inference time, when the only public label source (URDB) is noisy? The headline result will be a risk–coverage curve on held-out real tariffs. All claims are about the *base-tariff bill*, never a real bill.

Status: **Phase 0** (feasibility spike). P0.0–P0.4 are implemented and cost $0. See `bench-v0/` for the frozen artifacts and `docs/adr/` for the decisions.

## Quick start

```bash
uv sync
uv run pytest                    # offline, free, deterministic (network/paid/slow tests are deselected)
uv run utc ledger                # spend ledger: soft cap, committed, held reservations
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

See ADR-002. Model calls go through `tariff_compiler.llm.client.OpenCodeClient`, which applies cache → reservation → call → reconcile against the shared SQLite ledger (ADR-008). The API key is read from `.env` (`OPENCODE_API_KEY`) and never logged.

## Roadmap

Code Mode navigation of tariff books (January, runway #1), then open-world selective prediction (spec §19.4).

## License

Apache-2.0 (code). URDB is CC0. ResStock/ComStock profiles are CC-BY-4.0 (NREL).
