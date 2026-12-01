"""Stratified utility-level dev/test split (spec §12): dev 30 / test 70, frozen before any paid call.

Units are utilities (EIA id). Strata = (instance-count bucket, dominant complexity) over GT-R
instances; utilities with only GT-R-unknown instances form their own stratum so that those
instances follow the split too. Inside a stratum, utilities are ordered by a seeded hash and
assigned by systematic sampling with a seeded offset, so every stratum is ~30% dev.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tariff_compiler import paths

SPLIT_PATH = paths.BENCH / "split.json"
SEED = "utc-split-v1"
DEV_FRACTION = 0.30
COMPLEXITY_ORDER = ("demand", "TOU+tiers", "TOU", "tiered", "flat")


def _u(*parts: Any) -> float:
    h = hashlib.sha256("|".join(map(str, (SEED, *parts))).encode()).hexdigest()
    return int(h[:15], 16) / 16**15


def _bucket(n: int) -> str:
    return "1" if n == 1 else "2-3" if n <= 3 else "4-9" if n <= 9 else "10+"


def make_split(instances: list[dict[str, Any]]) -> dict[str, Any]:
    """``instances``: rows with label, eiaid, status in {gtr, gtr_unknown}, complexity."""
    by_util: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in instances:
        by_util[str(r["eiaid"])].append(r)
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for util, rows in by_util.items():
        gt = [r for r in rows if r["status"] == "gtr"]
        if not gt:
            strata[("0", "unknown_only")].append(util)
            continue
        c = Counter(r["complexity"] for r in gt)
        dominant = min(c, key=lambda k: (-c[k], COMPLEXITY_ORDER.index(k) if k in COMPLEXITY_ORDER else 99))
        strata[(_bucket(len(gt)), dominant)].append(util)
    assign: dict[str, str] = {}
    for key in sorted(strata):
        utils = sorted(strata[key], key=lambda u: _u("order", u))
        off = _u("offset", *key)
        for i, u in enumerate(utils):
            assign[u] = "dev" if math.floor(DEV_FRACTION * (i + 1) + off) > math.floor(DEV_FRACTION * i + off) else "test"
    inst = {r["label"]: assign[str(r["eiaid"])] for r in instances}

    def count(split: str, status: str) -> dict[str, int]:
        rows = [r for r in instances if inst[r["label"]] == split and r["status"] == status]
        return {"instances": len(rows), "utilities": len({str(r["eiaid"]) for r in rows}),
                "docs": len({r.get("doc_sha256") for r in rows})}

    body = {
        "seed": SEED, "dev_fraction": DEV_FRACTION, "unit": "utility (eiaid)",
        "strata": {f"{k[0]}|{k[1]}": len(v) for k, v in sorted(strata.items())},
        "counts": {s: {st: count(s, st) for st in ("gtr", "gtr_unknown")} for s in ("dev", "test")},
        "utilities": dict(sorted(assign.items())),
        "instances": dict(sorted(inst.items())),
    }
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def freeze(split: dict[str, Any], path: Path = SPLIT_PATH) -> str:
    """Write once. Re-freezing is allowed only if the content is byte-identical."""
    text = json.dumps(split, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text() != text:
            raise FileExistsError(f"split already frozen with different content: {path}")
        return split["sha256"]
    path.write_text(text)
    return split["sha256"]
