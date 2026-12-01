"""JSONL spans (spec §16): one JSON object per line; DuckDB reads them with read_json_auto.

Secrets never enter span fields by construction (no headers, no env values are passed in).
As defence in depth, every span line, every cached response and every client error message is
scrubbed of the API key's value (``scrub``). The redaction list is the key's env var
(``OPENROUTER_API_KEY``) plus any value registered by the client when it loads the key itself.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import threading
from pathlib import Path
from typing import Any

SECRET_ENV_VARS = ("OPENROUTER_API_KEY",)
_REGISTERED: set[str] = set()


def register_secret(value: str) -> None:
    """Add a secret loaded without touching ``os.environ`` (e.g. read from ``.env``) to the redaction list."""
    if value and len(value) >= 8:
        _REGISTERED.add(value)


def scrub(text: str) -> str:
    secrets = {os.environ.get(v) or "" for v in SECRET_ENV_VARS} | _REGISTERED
    for secret in secrets:
        if secret and len(secret) >= 8 and secret in text:
            text = text.replace(secret, "[REDACTED]")
    return text


class SpanWriter:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, kind: str, **fields: Any) -> None:
        rec = {"ts": dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds"), "kind": kind, **fields}
        line = scrub(json.dumps(rec, sort_keys=True, default=str))
        with self._lock, open(self.path, "a") as f:
            f.write(line + "\n")
