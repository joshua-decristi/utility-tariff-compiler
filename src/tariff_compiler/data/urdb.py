"""Frozen URDB snapshot (P0.1): download once, hash, write a manifest, load from the blob.

The dump is a gzipped CSV whose nested fields are flattened as e.g.
``energyratestructure/period0/tier0rate``. ``row_to_urdb_json`` rebuilds the URDB API v8
JSON shape that PySAM's ``URDBv8_to_ElectricityRates`` expects.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from tariff_compiler import paths
from tariff_compiler.data import blobs
from tariff_compiler.data.fetch import fetch

URDB_DUMP_URL = "https://openei.org/apps/USURDB/download/usurdb.csv.gz"
SNAPSHOT_MANIFEST = paths.BENCH / "urdb_snapshot.json"


def download_snapshot(manifest_path: Path = SNAPSHOT_MANIFEST) -> dict[str, Any]:
    """Download the dump into the blob store and write the snapshot manifest.

    Refuses to overwrite an existing manifest: the snapshot is frozen once taken.
    """
    if manifest_path.exists():
        raise FileExistsError(f"snapshot already frozen: {manifest_path}")
    got = fetch(URDB_DUMP_URL, max_bytes=200 * 1024 * 1024, timeout=120, deadline_s=3600)
    if got.status != 200:
        raise RuntimeError(f"URDB download failed: HTTP {got.status}")
    sha = blobs.put(got.body)
    rows = sum(1 for _ in iter_rows_from_bytes(got.body))
    manifest = {
        "source_url": URDB_DUMP_URL,
        "final_url": got.final_url,
        "fetched_at": got.fetched_at,
        "sha256": sha,
        "bytes": len(got.body),
        "rows": rows,
        "license": "CC0 (OpenEI URDB)",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_manifest(manifest_path: Path = SNAPSHOT_MANIFEST) -> dict[str, Any]:
    return json.loads(manifest_path.read_text())


def iter_rows_from_bytes(data: bytes) -> Iterator[dict[str, str]]:
    csv.field_size_limit(1 << 30)
    text = io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(data)), encoding="utf-8", newline="")
    yield from csv.DictReader(text)


def iter_snapshot_rows(manifest_path: Path = SNAPSHOT_MANIFEST) -> Iterator[dict[str, str]]:
    m = load_manifest(manifest_path)
    yield from iter_rows_from_bytes(blobs.get(m["sha256"]))


# --- CSV row -> URDB v8 JSON ---------------------------------------------------------------

_STRUCT_RE = re.compile(r"^(energyratestructure|demandratestructure|flatdemandstructure|coincidentratestructure)/period(\d+)/tier(\d+)(\w+)$")
_MONTH_ABBR = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_SCHED = ("energyweekdayschedule", "energyweekendschedule", "demandweekdayschedule", "demandweekendschedule", "coincidentrateschedule")
_NUMERIC_SCALARS = {
    "fixedchargefirstmeter", "fixedchargeeaaddl", "mincharge", "peakkwcapacitymin", "peakkwcapacitymax",
    "peakkwhusagemin", "peakkwhusagemax", "voltageminimum", "voltagemaximum", "lookbackpercent", "lookbackrange",
    "eiaid", "demandwindow", "demandreactivepowercharge", "energyattrs", "demandratchetpercentage",
}


def _num(s: str) -> float | int | None:
    if s is None or s == "":
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return int(v) if v.is_integer() and "." not in s and "e" not in s.lower() else v


def _parse_matrix(s: str) -> list[list[int]] | None:
    if not s:
        return None
    try:
        m = json.loads(s)
    except json.JSONDecodeError:
        return None
    return m if isinstance(m, list) else None


def row_to_urdb_json(row: dict[str, str]) -> dict[str, Any]:
    """Rebuild a URDB v8-style dict from a flattened CSV row. Empty fields are omitted."""
    out: dict[str, Any] = {}
    structs: dict[str, dict[int, dict[int, dict[str, Any]]]] = {}
    for k, v in row.items():
        if v is None or v == "":
            continue
        m = _STRUCT_RE.match(k)
        if m:
            name, p, t, field = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
            val: Any = v if field == "unit" else _num(v)
            if val is None:
                continue
            structs.setdefault(name, {}).setdefault(p, {}).setdefault(t, {})[field] = val
        elif k in _SCHED:
            mat = _parse_matrix(v)
            if mat is not None:
                out[k] = mat
        elif k.startswith("flatDemandMonth_"):
            continue
        elif k in _NUMERIC_SCALARS:
            n = _num(v)
            if n is not None:
                out[k] = n
        else:
            out[k] = v
    months = [_num(row.get(f"flatDemandMonth_{m}") or "") for m in _MONTH_ABBR]
    if any(m is not None for m in months):
        out["flatdemandmonths"] = [int(m or 0) for m in months]
    for name, periods in structs.items():
        n_periods = max(periods) + 1
        built: list[list[dict[str, Any]]] = []
        for p in range(n_periods):
            tiers = periods.get(p, {})
            built.append([tiers[t] for t in sorted(tiers)])
        out[name] = built
    return out
