"""The sandbox's result cache: one row per program run, keyed by the history that produced it.

Rows are written once and never replaced (``INSERT OR IGNORE``): a committed trace points at a row by its key, so a
row must stay what it was when the trace was written. Rows hold program and printed text, so the database lives in
git-ignored ``data/cache/``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any


class SandboxCache:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = self._con()
        with con:
            con.execute("CREATE TABLE IF NOT EXISTS runs (key TEXT PRIMARY KEY, value TEXT NOT NULL, "
                        "created_at TEXT NOT NULL)")
        con.close()

    def _con(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=60)

    @staticmethod
    def key(material: Mapping[str, Any]) -> str:
        """sha256 of the canonical JSON of ``material``, as the response cache keys a request."""
        canon = json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(canon.encode()).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        con = self._con()
        try:
            row = con.execute("SELECT value FROM runs WHERE key=?", (key,)).fetchone()
        finally:
            con.close()
        if row is None:
            return None
        value: dict[str, Any] = json.loads(row[0])
        return value

    def put(self, key: str, value: Mapping[str, Any]) -> None:
        con = self._con()
        with con:
            con.execute("INSERT OR IGNORE INTO runs VALUES (?, ?, ?)",
                        (key, json.dumps(value, sort_keys=True, ensure_ascii=False),
                         dt.datetime.now(dt.UTC).isoformat()))
        con.close()
