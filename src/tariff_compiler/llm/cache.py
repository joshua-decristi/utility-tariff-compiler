"""Response cache keyed by the full request, so a replay finds exactly the calls a run made.

The key is the sha256 of the canonical JSON of everything that can change the response:
endpoint, model, messages, temperature, max_tokens, reasoning settings, response format and
sample index. Replays cost $0 and never touch the ledger. Stored text is scrubbed of the API key.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from tariff_compiler.obs import scrub


def request_key(request: dict[str, Any]) -> str:
    canon = json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canon.encode()).hexdigest()


class ResponseCache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = self._con()
        with con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, request TEXT NOT NULL, "
                "response TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
        con.close()

    def _con(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=60)

    def get(self, key: str) -> dict[str, Any] | None:
        con = self._con()
        try:
            row = con.execute("SELECT response FROM responses WHERE key=?", (key,)).fetchone()
        finally:
            con.close()
        return json.loads(row[0]) if row else None

    def put(self, key: str, request: dict[str, Any], response: dict[str, Any]) -> None:
        con = self._con()
        with con:
            con.execute(
                "INSERT OR IGNORE INTO responses VALUES (?, ?, ?, ?)",
                (key, scrub(json.dumps(request, sort_keys=True)), scrub(json.dumps(response, sort_keys=True)),
                 dt.datetime.now(dt.UTC).isoformat()),
            )
        con.close()
