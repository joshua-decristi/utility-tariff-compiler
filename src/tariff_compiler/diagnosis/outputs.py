"""The saved-output index: where each scored dev output's reply sits in the response cache, with its verifier
findings and reason codes, one row per (run, label, config).

The error breakdown writes it (git-ignored, ``runs/dev-diagnosis/items.jsonl``: it names holdout items too, so it is
never committed or read by an agent); ``utc inspect output`` reads one row through ``load`` and shows it only after
the viewer's dev and holdout checks. A row holds IDs, codes, counts and the reply's cache key, never reply text: the
text is read from the response cache when an allowed row is shown.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from tariff_compiler import paths
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.llm.client import reply_content
from tariff_compiler.viewer import SavedOutput

DIR = paths.ROOT / "runs" / "dev-diagnosis"
INDEX = DIR / "items.jsonl"
HEAD_KEYS = ("run", "label", "config", "model", "status", "reason", "codes", "primary")
FINDING_KEYS = ("v0_ok", "hard_fail", "v1", "v2", "v4", "v5", "S", "S_prime", "layers", "families")


def write(rows: Iterable[Mapping[str, Any]], path: Path | None = None) -> None:
    path = INDEX if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def load(run: str, label: str, config: str, *, index: Path | None = None,
         cache: ResponseCache | None = None) -> SavedOutput | None:
    """The saved output of (run, label, config), its reply read from the cache by key; None if the index has no such
    row (or no index exists yet: the error breakdown writes it)."""
    index = INDEX if index is None else index
    if not index.exists():
        return None
    row = next((r for r in map(json.loads, index.read_text().splitlines())
                if (r["run"], r["label"], r["config"]) == (run, label, config)), None)
    if row is None:
        return None
    cache = cache or ResponseCache(paths.RESPONSE_CACHE_DB)
    hit = cache.get(row["cache_key"]) if row.get("cache_key") else None
    text = reply_content(hit) if hit is not None else "(no reply: the call failed or was never answered)"
    return SavedOutput({k: row.get(k) for k in HEAD_KEYS}, {k: row[k] for k in FINDING_KEYS if k in row}, text)
