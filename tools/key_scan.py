#!/usr/bin/env python3
"""Key scan: count key-shaped strings in every store the project writes, reporting totals only.

A key that leaked into the response cache, a ledger, the span log, a run's call records or a backup would never be
seen by a person: those stores hold per-item text and nobody opens them. This script reads them in bulk and prints,
per area, only counts: files, bytes, SQLite rows and tar members read, and three match counts:

* ``issued``: ``sk-or-v1-`` and 64 lower-case hex digits, the shape OpenRouter issues keys in. Must be 0 everywhere;
* ``loose``: ``sk-or-`` and at least 8 key characters (the suite's invented sentinels match this; reported only);
* ``redacted``: ``[REDACTED]``, what the scrubber writes in place of a key (reported only).

It never prints a path below the area, a match or any text. Areas: ``tracked`` (files git tracks), and for every
other file its top folder (``data/<sub>`` under ``data``). A SQLite file is read twice: its raw bytes, and every
text or blob value of every table from a private copy (with its ``-wal``), because SQLite splits a long value across
overflow pages and a raw scan could miss a key cut in two. A ``.tar`` is read member by member the same way. Other
archives (gzip, zip) are counted as ``archives_not_opened`` and not decompressed.

Never read: ``.env`` and any ``.env.*`` file (by name, anywhere), ``.git``, ``.venv``, ``.agent`` (local notes) and
tool caches; symbolic links are not followed. Read-only: nothing under the root is written.

    uv run python tools/key_scan.py [--root DIR]

Exit 0 when ``issued`` is 0 in every area, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

ISSUED = re.compile(rb"sk-or-v1-[0-9a-f]{64}")
LOOSE = re.compile(rb"sk-or-[A-Za-z0-9_-]{8,}")
REDACTED = re.compile(rb"\[REDACTED\]")
SQLITE_HEADER = b"SQLite format 3\x00"
SKIP_DIRS = {".git", ".venv", ".agent", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
ARCHIVE_SUFFIXES = (".gz", ".zip", ".tgz", ".bz2", ".xz")
COUNTS = ("files", "bytes", "sqlite_rows", "tar_members", "archives_not_opened", "issued", "loose", "redacted")


def is_env_file(name: str) -> bool:
    return name == ".env" or name.startswith(".env.")


def _new() -> dict[str, int]:
    return dict.fromkeys(COUNTS, 0)


def _match(c: dict[str, int], data: bytes) -> None:
    c["issued"] += len(ISSUED.findall(data))
    c["loose"] += len(LOOSE.findall(data))
    c["redacted"] += len(REDACTED.findall(data))


def _sql(c: dict[str, int], db: bytes, wal: bytes | None) -> None:
    """Every text and blob value of every table, read from a private copy so the original is never opened."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "copy.sqlite"
        path.write_bytes(db)
        if wal is not None:
            Path(str(path) + "-wal").write_bytes(wal)
        con = sqlite3.connect(path)
        try:
            tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            for t in tables:
                for row in con.execute(f'SELECT * FROM "{t}"'):
                    c["sqlite_rows"] += 1
                    for v in row:
                        if isinstance(v, str):
                            _match(c, v.encode("utf-8", "replace"))
                        elif isinstance(v, bytes):
                            _match(c, v)
        except sqlite3.DatabaseError:
            pass  # a damaged or partial copy: its raw bytes were still scanned
        finally:
            con.close()


def _content(c: dict[str, int], name: str, data: bytes, sibling: Any) -> None:
    """Raw bytes, then the SQL read of a SQLite file (``sibling(suffix)`` returns a neighbour's bytes or None)."""
    c["bytes"] += len(data)
    _match(c, data)
    if data.startswith(SQLITE_HEADER):
        _sql(c, data, sibling("-wal"))
    elif name.endswith(ARCHIVE_SUFFIXES):
        c["archives_not_opened"] += 1


def _tar(c: dict[str, int], path: Path) -> None:
    with tarfile.open(path, "r:") as tf:
        members = {m.name: m for m in tf.getmembers() if m.isfile()}

        def read(name: str) -> bytes | None:
            m = members.get(name)
            f = tf.extractfile(m) if m is not None else None
            return f.read() if f is not None else None

        for name in members:
            if is_env_file(Path(name).name):
                continue
            c["tar_members"] += 1
            _content(c, name, read(name) or b"", lambda suffix, n=name: read(n + suffix))


def tracked(root: Path) -> set[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True)
    return {p for p in out.stdout.decode().split("\0") if p} if out.returncode == 0 else set()


def area_of(rel: str, tracked_paths: set[str]) -> str:
    if rel in tracked_paths:
        return "tracked"
    parts = rel.split("/")
    if len(parts) == 1:
        return "(root)"
    return f"data/{parts[1]}" if parts[0] == "data" and len(parts) > 2 else parts[0]


def scan(root: Path) -> dict[str, Any]:
    root = Path(root)
    tracked_paths = tracked(root)
    areas: dict[str, dict[str, int]] = {}
    env_files_skipped = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fn in sorted(filenames):
            path = Path(dirpath) / fn
            if is_env_file(fn):
                env_files_skipped += 1
                continue
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            c = areas.setdefault(area_of(rel, tracked_paths), _new())
            c["files"] += 1
            if fn.endswith(".tar"):
                c["bytes"] += path.stat().st_size
                _tar(c, path)
                continue

            def sibling(suffix: str, p: Path = path) -> bytes | None:
                q = Path(str(p) + suffix)
                return q.read_bytes() if q.is_file() and not q.is_symlink() else None

            _content(c, fn, path.read_bytes(), sibling)
    total = _new()
    for c in areas.values():
        for k in COUNTS:
            total[k] += c[k]
    return {"areas": dict(sorted(areas.items())), "total": total, "env_files_skipped": env_files_skipped}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args(argv)
    result = scan(args.root)
    print(json.dumps(result, indent=1))
    return 0 if result["total"]["issued"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
