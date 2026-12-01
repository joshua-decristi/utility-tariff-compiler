"""JSONL spans (spec §16): one JSON object per line; DuckDB reads them with read_json_auto.

Secrets never enter span fields by construction (no headers, no env values are passed in).
As defence in depth, every line is scrubbed of the API key's value before it is written.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import threading
from pathlib import Path
from typing import Any

SECRET_ENV_VARS = ("OPENCODE_API_KEY",)


def scrub(text: str) -> str:
    for var in SECRET_ENV_VARS:
        secret = os.environ.get(var)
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
