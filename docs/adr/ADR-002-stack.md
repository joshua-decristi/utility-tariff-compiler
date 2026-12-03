# ADR-002: Implementation stack

- Status: accepted (at project start, 2026-12-01)

## Decision

| Concern                            | Choice                                                                                                           | Notes                                                                                                 |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| Language                           | Python 3.13                                                                                                      | PySAM wheels stop at cp313                                                                            |
| Env / lockfile                     | uv (`uv.lock`, pinned + hashed)                                                                                  | `uv sync`, `uv run`; no runtime installs (supply-chain safety)                                        |
| Bill engine                        | `nrel-pysam` 7.1 (`Utilityrate5`)                                                                                | The only bill engine. Runs in a subprocess with a wall-clock timeout and an RSS watchdog              |
| Typed IR                           | Pydantic v2                                                                                                      | Enters with IR v0 (ADR-001). The spike scores in URDB-JSON space and has no IR                        |
| Results / rollups                  | DuckDB over JSONL spans and Parquet                                                                              | JSONL spans are written from the start. DuckDB queries start with spike scoring                       |
| Ledger, response cache, bill cache | SQLite                                                                                                           | Ledger: transactional reservations under `BEGIN IMMEDIATE` (global across processes)                  |
| HTTP                               | httpx                                                                                                            | Hardened fetcher pins the validated IP; TLS SNI and Host carry the name                               |
| PDF/HTML text                      | pypdf (PDF) and a stdlib HTML parser, both in a subprocess (`python -I -B`) with time, page and output-size caps | pdfplumber is installed for later layout work; extraction version `pypdf-1`                           |
| Tests                              | pytest                                                                                                           | Default run is offline, free and fast. `network`, `paid` and `slow` markers are deselected by default |

## Layout

```
src/tariff_compiler/
  llm/      OpenRouter client, ledger (budget guard), response cache, roster/prices, probe
  data/     URDB snapshot, hardened fetcher, corpus fetch, text extraction, blob store
  bench/    GT-R filter (role-based, presence, collisions), split, books/GT-L counts
  engine/   canonicalization + padding, PySAM worker/engine, panels, probes + contract, mutants, sensitivity
  obs.py    JSONL spans with secret scrubbing
  pipeline.py, cli.py   (`uv run utc ...`)
bench-v0/   committed manifests: hashes, instances, yield, split, books, sensitivity (no documents)
data/       git-ignored: raw blobs (content-addressed), caches, derived work
```

## Consequences

- One engine on both sides of every comparison, so semantics are PySAM's (ADR-004).
- The SQLite ledger is the single spend record that all agents and processes share.
