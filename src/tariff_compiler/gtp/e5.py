"""The GT-P perturbed-document set and its $0 dry run (``utc gtp-e5-dry-run``).

Set rule (pinned here, before any paid call on the set): the documents of the baselines plan's instances (``prereg/m3-dev-plan.json``,
74 dev GT-R instances). Instances are taken in ``sha256(label)`` order; the i-th gets one value-op variant
(``value_price``) and one format-op variant, format ops 1-4 in rotation (``FORMAT_OPS[i % 4]``). At most
``MAX_ITEMS`` items, in that order. Every random choice is seeded by ``ops.SEED`` and the label. An item that fails
its op's validator is skipped and counted; nothing is retried with another op.

Refusals: ``non_dev_instance`` (an instance whose label, utility or any utility citing its document is not dev) before
any document is loaded; ``gt_unavailable`` items are counted. Holdout utilities are built like tune ones (a paid
run on the set would come after the lock ends), but while the dev-holdout lock is on nothing per-item about them is printed: the
summary holds totals by op and validator outcome, split into tune and holdout totals.

Outputs (git-ignored, never committed): perturbed documents and GT programs as content-addressed blobs under
``data/work/gtp/blobs/`` (sha256 of the JSON bytes), and the per-item manifest ``data/work/gtp/e5-items.jsonl``
(IDs, ops, reason codes, check results, blob hashes). The committed summary ``runs/gtp-e5/dry-run.json`` holds totals
only, plus ``items_sha256``, the sha256 of the manifest's bytes (it names every built blob by content hash).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tariff_compiler import holdout, paths, viewer
from tariff_compiler.data import blobs
from tariff_compiler.gtp import ops
from tariff_compiler.ir.model import RateProgram
from tariff_compiler.runs.preflight import RunRefused, check_dev

MAX_ITEMS = 150
VALUE_OP = "value_price"
GTP_DIR = paths.WORK / "gtp"
BLOBS = GTP_DIR / "blobs"
ITEMS = GTP_DIR / "e5-items.jsonl"
SUMMARY = paths.ROOT / "runs" / "gtp-e5" / "dry-run.json"


class GTPRefused(RunRefused):
    """A refusal with a reason code (IDs only)."""


def label_order(instances: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(instances, key=lambda i: hashlib.sha256(i["label"].encode()).hexdigest())


def assignments(instances: list[dict[str, Any]]) -> list[tuple[dict[str, Any], str]]:
    """(instance, op) in build order: per instance in sha256(label) order, its value op then its rotated format op."""
    out = []
    for i, inst in enumerate(label_order(instances)):
        out += [(inst, VALUE_OP), (inst, ops.FORMAT_OPS[i % len(ops.FORMAT_OPS)])]
    return out


def _put_json(obj: Any, root: Path) -> str:
    return blobs.put(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode(), root)


def build_set(plan: dict[str, Any], split: dict[str, Any], index: viewer.Index,
              gt_for: Callable[[str], RateProgram | None], pages_for: Callable[[str], list[str]],
              lock: holdout.Lock, blob_root: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The set's items (manifest rows, no text or values) and the totals-only summary."""
    if bad := check_dev(plan, split, index):
        raise GTPRefused("non_dev_instance", bad)
    blob_root = blob_root or BLOBS
    rows: list[dict[str, Any]] = []
    over_cap = 0
    docs: dict[str, list[str]] = {}
    for inst, op in assignments(plan["instances"]):
        if len(rows) >= MAX_ITEMS:
            over_cap += 1
            continue
        side = "holdout" if str(inst["eiaid"]) in lock.holdout else "tune"
        row: dict[str, Any] = {"label": inst["label"], "eiaid": inst["eiaid"], "doc_sha256": inst["doc_sha256"], "op": op,
                               "side": side, "seed": ops.SEED}
        gt = gt_for(inst["label"])
        if gt is None:
            rows.append(row | {"status": "skipped", "reason": "gt_unavailable"})
            continue
        if inst["doc_sha256"] not in docs:
            docs[inst["doc_sha256"]] = pages_for(inst["doc_sha256"])
        item = ops.build(op, gt, docs[inst["doc_sha256"]], inst["label"])
        row |= {"status": item.status, "reason": item.reason, "detail": item.detail, "checks": item.checks}
        if item.status == "ok":
            assert item.pages is not None and item.gt is not None
            row |= {"doc_blob": _put_json(item.pages, blob_root), "gt_blob": _put_json(item.gt.model_dump(mode="json"), blob_root)}
        rows.append(row)
    return rows, summarize(rows, over_cap, len(plan["instances"]))


def summarize(rows: list[dict[str, Any]], over_cap: int, instances: int) -> dict[str, Any]:
    """Totals only: by op and outcome, by side, by validator check, and the candidate-level skip reasons."""
    def counts(rs: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
        out: dict[str, Counter] = {}
        for r in rs:
            out.setdefault(r["op"], Counter())[r["reason"]] += 1
        return {op: dict(sorted(c.items())) for op, c in sorted(out.items())}

    checks: dict[str, Counter] = {}
    candidate: dict[str, Counter] = {}
    for r in rows:
        for k, ok in (r.get("checks") or {}).items():
            checks.setdefault(r["op"], Counter())[f"{k}:{'pass' if ok else 'fail'}"] += 1
        for k, n in ((r.get("detail") or {}).get("candidate_reasons") or {}).items():
            candidate.setdefault(r["op"], Counter())[k] += n
    return {
        "gtp_version": ops.GTP_VERSION, "seed": ops.SEED, "max_items": MAX_ITEMS, "instances": instances,
        "items": len(rows), "over_cap": over_cap, "ok": sum(r["status"] == "ok" for r in rows),
        "skipped": sum(r["status"] == "skipped" for r in rows),
        "by_op": counts(rows),
        "by_side": {side: {"items": sum(r["side"] == side for r in rows),
                           "ok": sum(r["side"] == side and r["status"] == "ok" for r in rows)}
                    for side in ("tune", "holdout")},
        "validator_checks": {op: dict(sorted(c.items())) for op, c in sorted(checks.items())},
        "candidate_skip_reasons": {op: dict(sorted(c.items())) for op, c in sorted(candidate.items())},
    }


def dry_run() -> dict[str, Any]:
    """``utc gtp-e5-dry-run`` ($0): build the set over the baselines plan's dev documents; write blobs and the per-item
    manifest (git-ignored) and the totals-only summary."""
    from tariff_compiler.data import urdb
    from tariff_compiler.devrun.plan import PLAN_PATH
    from tariff_compiler.devrun.wiring import pinned_bench
    from tariff_compiler.ir.importer import ImportFailed, import_record
    from tariff_compiler.spike import wiring as spike_wiring

    plan = json.loads(PLAN_PATH.read_text())
    bench = pinned_bench()
    if bad := check_dev(plan, bench.split, bench.index):  # before the URDB rows or any document are read
        raise GTPRefused("non_dev_instance", bad)
    wanted = {i["label"]: i for i in plan["instances"]}
    gts: dict[str, RateProgram | None] = {}
    for r in urdb.iter_snapshot_rows():
        if r.get("label") in wanted:
            try:
                gts[r["label"]] = import_record(urdb.row_to_urdb_json(r), wanted[r["label"]]["doc_sha256"]).program
            except ImportFailed:
                gts[r["label"]] = None
    rows, summary = build_set(plan, bench.split, bench.index, gts.get, spike_wiring.pages_loader(), holdout.load())
    ITEMS.parent.mkdir(parents=True, exist_ok=True)
    manifest = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    ITEMS.write_text(manifest)
    # items_sha256: the manifest names each built item's document and GT blob by content hash, so this one
    # hash covers the built items' content, not only their count
    summary |= {"plan": "prereg/m3-dev-plan.json", "plan_sha256": hashlib.sha256(PLAN_PATH.read_bytes()).hexdigest(),
                "items_sha256": hashlib.sha256(manifest.encode()).hexdigest()}
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary
