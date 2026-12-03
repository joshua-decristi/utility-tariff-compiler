"""The retrieval commands, wired to the pinned bench, the extracted pages and the committed plans:
``utc retrieval-recall`` (the free measure).

Dev instances only: every command re-checks the split (``preflight.check_dev``) before any document is loaded, and
writes IDs, counts and numbers only. Holdout instances appear in totals, never by ID.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tariff_compiler import holdout, paths
from tariff_compiler.data import urdb
from tariff_compiler.devrun import wiring
from tariff_compiler.retrieval import query, recall
from tariff_compiler.runs import preflight
from tariff_compiler.spike import wiring as spike_wiring

RESULTS_DIR = paths.ROOT / "runs" / "dev-retrieval"
RECALL = RESULTS_DIR / "recall.json"


def dev_rows(bench: preflight.Bench) -> tuple[list[dict[str, Any]], int]:
    """The dev GT-R instance rows that pass the dev check (in table order), and how many the check refused."""
    dev = preflight.gtr_on(bench.rows, bench.split, "dev")
    probe = {"instances": [{"label": r["label"], "eiaid": r["eiaid"], "doc_sha256": r["doc_sha256"]} for r in dev]}
    refused = {b["label"] for b in preflight.check_dev(probe, bench.split, bench.index)}
    return [r for r in dev if r["label"] not in refused], len(refused)


def retrieval_recall(out: Path | None = None) -> dict[str, Any]:
    """$0: recall of the answer key's schedule pages in the top k pages (``recall.py``) on every dev GT-R instance,
    as totals by length group, with the holdout's own totals. Writes ``out`` (default ``RECALL``)."""
    bench = wiring.pinned_bench()
    rows, refused = dev_rows(bench)
    docs = preflight.load_documents({"instances": rows}, spike_wiring.pages_loader())
    wanted = {r["label"] for r in rows}
    records = {r["label"]: urdb.row_to_urdb_json(r) for r in urdb.iter_snapshot_rows() if r.get("label") in wanted}
    lock = holdout.load()
    found = recall.measure(rows, descriptor_of=wiring.row_descriptor, record_of=records.__getitem__,
                           pages_of=docs.__getitem__, holdout_utilities=lock.holdout)
    summary = recall.summarize(found) | {
        "population": {"rule": "dev GT-R instances passing the dev check; test split never loaded",
                       "instances": len(rows), "refused_by_dev_check": refused, "docs": len(docs),
                       "holdout_instances": sum(f.holdout for f in found)},
        "answer_key_pages": "pages of the pinned GT-R filter's region (gtr.match) that print one of the record's "
                            "distinctive values (gtr.distinctive_values); the answer key grades the pages picked "
                            "and never chooses them",
        "settings": query.settings(), "split_sha256": bench.split["sha256"]}
    out = RECALL if out is None else out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary
