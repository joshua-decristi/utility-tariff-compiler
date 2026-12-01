"""Working corpus selection and source-document fetching (P0.1).

Docs are fetched once, stored content-addressed, and recorded in an append-only JSONL
manifest (url, final url, fetch time, sha256, size, content type, Wayback ID, source).
The live URL is tried first; if it fails, the closest Wayback capture (raw ``id_`` form) is
used and the row says ``source = "wayback"``.
"""

from __future__ import annotations

import json
import threading
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from tariff_compiler import paths
from tariff_compiler.data import blobs
from tariff_compiler.data.fetch import USER_AGENT, FetchError, RateLimiter, Resolver, fetch, system_resolver

DOCS_MANIFEST = paths.BENCH / "docs_manifest.jsonl"
MIN_START = "2024-01-01"
SCORED_SECTORS = ("Residential", "Commercial")


def select_working(rows: Iterable[dict[str, str]]) -> tuple[list[dict[str, str]], Counter]:
    """Effective 2024+, residential/commercial, with a source URL. Returns (kept, exclusion counts)."""
    kept: list[dict[str, str]] = []
    excluded: Counter = Counter()
    for r in rows:
        if (r.get("startdate") or "")[:10] < MIN_START:
            continue
        sector = r.get("sector") or ""
        if sector == "Industrial":
            excluded["industrial"] += 1
        elif sector not in SCORED_SECTORS:
            excluded[f"sector_{sector or 'blank'}"] += 1
        elif not (r.get("source") or "").startswith(("http://", "https://")):
            excluded["no_source_url"] += 1
        elif len((r.get("source") or "").split()) > 1:
            excluded["multiple_sources"] += 1
        else:
            kept.append(r)
    return kept, excluded


def classify_content(content_type: str, body: bytes) -> str:
    if body[:5] == b"%PDF-" or content_type == "application/pdf":
        return "pdf"
    head = body[:2048].lower()
    if "html" in content_type or b"<html" in head or b"<!doctype html" in head:
        return "html"
    return "other"


_lock = threading.Lock()


def load_manifest(path: Path = DOCS_MANIFEST) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["url"]] = row
    return out


def _append(path: Path, row: dict[str, Any]) -> None:
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")


WAYBACK_API_MAX_BYTES = 64 * 1024  # the availability reply is a few hundred bytes


def wayback_closest(url: str, timestamp: str, client: httpx.Client, resolver: Resolver = system_resolver) -> dict[str, str] | None:
    """Closest Wayback capture via the availability API, read through the hardened fetcher (size cap,
    per-operation timeout and total deadline)."""
    api = f"https://archive.org/wayback/available?url={quote(url, safe='')}&timestamp={timestamp}"
    try:
        got = fetch(api, client=client, resolver=resolver, max_bytes=WAYBACK_API_MAX_BYTES, timeout=30, deadline_s=60)
        snap = json.loads(got.body).get("archived_snapshots", {}).get("closest") if got.status == 200 else None
    except (FetchError, ValueError, AttributeError):
        return None
    if snap and snap.get("available") and str(snap.get("status", "200")).startswith("2"):
        return {"wayback_ts": snap["timestamp"], "wayback_url": snap["url"]}
    return None


def fetch_one(url: str, limiter: RateLimiter, wb_limiter: RateLimiter, wb_client: httpx.Client, today: str) -> dict[str, Any]:
    row: dict[str, Any] = {"url": url}
    host = urlsplit(url).hostname or ""
    limiter.wait(host)
    try:
        got = fetch(url)
        row.update(final_url=got.final_url, status=got.status, fetched_at=got.fetched_at)
        if got.status == 200 and got.body:
            kind = classify_content(got.content_type, got.body)
            row.update(content_type=got.content_type, kind=kind, sha256=blobs.put(got.body), bytes=len(got.body), source="live")
        else:
            row["error"] = f"http_{got.status}"
    except FetchError as e:
        row["error"] = e.reason
    wb_limiter.wait("archive.org")
    wb = wayback_closest(url, today, wb_client)
    if wb:
        row.update(wb)
    if "sha256" not in row and wb:
        raw = f"https://web.archive.org/web/{wb['wayback_ts']}id_/{url}"
        wb_limiter.wait("archive.org")
        try:
            got = fetch(raw, timeout=60)
            if got.status == 200 and got.body:
                row.update(
                    content_type=got.content_type, kind=classify_content(got.content_type, got.body),
                    sha256=blobs.put(got.body), bytes=len(got.body), source="wayback", fetched_at=got.fetched_at,
                )
        except FetchError as e:
            row["wayback_error"] = e.reason
    return row


def fetch_corpus(urls: Iterable[str], manifest: Path = DOCS_MANIFEST, workers: int = 6, today: str = "20261201",
                 retry_failed: bool = False) -> int:
    """Fetch every URL not yet in the manifest (or, with ``retry_failed``, any without a blob).

    The manifest is append-only; the last row for a URL wins.
    """
    done = load_manifest(manifest)
    todo = sorted({u for u in urls if u not in done or (retry_failed and not done[u].get("sha256"))})
    limiter = RateLimiter(1.0)
    wb_limiter = RateLimiter(1.5)
    with httpx.Client(headers={"User-Agent": USER_AGENT}) as wb_client:
        def work(u: str) -> None:
            _append(manifest, fetch_one(u, limiter, wb_limiter, wb_client, today))

        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(work, todo))
    return len(todo)
