"""Stratified utility-level dev/test split: dev 30 / test 70, frozen before any paid call.

Units are utilities (EIA id). Strata = (instance-count bucket, dominant complexity) over GT-R
instances; utilities with only GT-R-unknown instances form their own stratum so that those
instances follow the split too. Inside a stratum, utilities are ordered by a seeded hash and
assigned by systematic sampling with a seeded offset, so every stratum is ~30% dev.

Overlay: utilities an agent has inspected individually move from test to dev, since what was seen can no longer be a
blind test item; never the other way. ``apply_overlay`` takes the frozen stratified split and a {eiaid: reason} map
(from ``bench-v0/preinspected.json``) and returns a new split that records its base split's hash and every move. The
base is kept as ``split-v0.json``; ``split.json`` is the overlaid split that everything else reads.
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
SPLIT_V0_PATH = paths.BENCH / "split-v0.json"
PREINSPECTED_PATH = paths.BENCH / "preinspected.json"
MIN_TEST_GTR_DOCS = 40  # floor on the test split's size, so a test estimate stays usable
MIN_TEST_UTILITIES = 15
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
    body = {
        "seed": SEED, "dev_fraction": DEV_FRACTION, "unit": "utility (eiaid)",
        "strata": {f"{k[0]}|{k[1]}": len(v) for k, v in sorted(strata.items())},
    }
    return _finish(body, instances, assign)


def _finish(body: dict[str, Any], instances: list[dict[str, Any]], assign: dict[str, str]) -> dict[str, Any]:
    inst = {r["label"]: assign[str(r["eiaid"])] for r in instances}

    def count(split: str, status: str) -> dict[str, int]:
        rows = [r for r in instances if inst[r["label"]] == split and r["status"] == status]
        return {"instances": len(rows), "utilities": len({str(r["eiaid"]) for r in rows}),
                "docs": len({r.get("doc_sha256") for r in rows})}

    body = body | {
        "counts": {s: {st: count(s, st) for st in ("gtr", "gtr_unknown")} for s in ("dev", "test")},
        "utilities": dict(sorted(assign.items())),
        "instances": dict(sorted(inst.items())),
    }
    body.pop("sha256", None)
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def apply_overlay(base: dict[str, Any], instances: list[dict[str, Any]], moves: dict[str, str]) -> dict[str, Any]:
    """Move every utility in ``moves`` that ``base`` placed in test to dev. Dev stays dev; utilities outside the
    split are recorded and ignored. Deterministic: the result depends only on ``base``, ``instances`` and
    the set of moves (reasons are recorded, not used)."""
    assign = dict(base["utilities"])
    moved = {u: moves[u] for u in sorted(moves) if assign.get(u) == "test"}
    for u in moved:
        assign[u] = "dev"
    if any(base["utilities"][u] == "dev" and assign[u] != "dev" for u in base["utilities"]):
        raise AssertionError("an overlay never moves a utility from dev to test")
    body = {k: base[k] for k in ("seed", "dev_fraction", "unit", "strata")}
    body["base_sha256"] = base["sha256"]
    body["overlay"] = {
        "rule": "utilities inspected individually by an agent move test -> dev (hillclimb v6 §3 step 2); never dev -> test",
        "moved_to_dev": moved,
        "already_dev": sorted(u for u in moves if assign.get(u) == "dev" and u not in moved),
        "not_in_split": sorted(u for u in moves if u not in assign),
    }
    out = _finish(body, instances, assign)
    test = out["counts"]["test"]["gtr"]
    out["overlay"]["flags"] = [f for f, bad in (
        (f"test GT-R docs {test['docs']} < {MIN_TEST_GTR_DOCS}", test["docs"] < MIN_TEST_GTR_DOCS),
        (f"test utilities {test['utilities']} < {MIN_TEST_UTILITIES}", test["utilities"] < MIN_TEST_UTILITIES),
    ) if bad]
    out["sha256"] = hashlib.sha256(json.dumps({k: v for k, v in out.items() if k != "sha256"}, sort_keys=True).encode()).hexdigest()
    return out


def load_moves(path: Path = PREINSPECTED_PATH) -> dict[str, str]:
    """{eiaid: reason} for every utility listed in ``preinspected.json``."""
    doc = json.loads(path.read_text())
    return {str(u["eiaid"]): u["reason"] for u in doc["utilities"]}


def _text(split: dict[str, Any]) -> str:
    return json.dumps(split, indent=2, sort_keys=True) + "\n"


def freeze_overlay(base: dict[str, Any], final: dict[str, Any], v0_path: Path = SPLIT_V0_PATH,
                   path: Path = SPLIT_PATH) -> str:
    """Freeze the stratified split as ``split-v0.json`` and the overlaid one as ``split.json``. The only
    overwrite ever allowed is the one-time migration of a ``split.json`` that still holds the base split."""
    freeze(base, v0_path)
    if path.exists() and path.read_text() == _text(base) and final["sha256"] != base["sha256"]:
        path.write_text(_text(final))
        return final["sha256"]
    return freeze(final, path)


def freeze(split: dict[str, Any], path: Path = SPLIT_PATH) -> str:
    """Write once. Re-freezing is allowed only if the content is byte-identical."""
    text = _text(split)
    if path.exists():
        if path.read_text() != text:
            raise FileExistsError(f"split already frozen with different content: {path}")
        return split["sha256"]
    path.write_text(text)
    return split["sha256"]
