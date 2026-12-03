"""Filesystem layout. Everything is relative to the project root unless overridden.

- data/raw/      git-ignored, content-addressed raw bytes (URDB dumps, tariff docs, load profiles)
- data/cache/    git-ignored SQLite response cache, ledger, PySAM bill cache
- data/work/     git-ignored derived tables (extracted pages, filter results)
- bench-v0/      committed manifests (hashes, split, yields); never the documents themselves
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("UTC_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
RAW = DATA / "raw"
BLOBS = RAW / "blobs"
CACHE = DATA / "cache"
WORK = DATA / "work"
BENCH = ROOT / "bench-v0"
LEDGER_DB = CACHE / "ledger-openrouter.sqlite"  # the OpenRouter ledger, started at $0
LEGACY_OPENCODE_LEDGER_DB = CACHE / "ledger.sqlite"  # the earlier OpenCode ledger: kept, reported separately
RESPONSE_CACHE_DB = CACHE / "responses.sqlite"
BILL_CACHE_DB = CACHE / "bills.sqlite"
SPANS_DIR = DATA / "spans"
SANDBOX_CACHE_DB = CACHE / "sandbox.sqlite"  # run_python results, keyed by the history of programs in one instance
