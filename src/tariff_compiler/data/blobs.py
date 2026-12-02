"""Content-addressed blob store: bytes are stored under their sha256."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

from tariff_compiler import paths


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_or_none(path: Path) -> str | None:
    """The file's sha256, None if it does not exist."""
    return sha256_file(path) if path.exists() else None


def blob_path(sha: str, root: Path | None = None) -> Path:
    root = root or paths.BLOBS
    return root / sha[:2] / sha


def put(data: bytes, root: Path | None = None) -> str:
    """Store bytes; returns the sha256. Idempotent; writes atomically."""
    sha = sha256_bytes(data)
    dest = blob_path(sha, root)
    if dest.exists():
        return sha
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, dest)
    return sha


def get(sha: str, root: Path | None = None) -> bytes:
    data = blob_path(sha, root).read_bytes()
    if sha256_bytes(data) != sha:
        raise ValueError(f"blob {sha} failed its hash check")
    return data
