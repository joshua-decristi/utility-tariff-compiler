"""Benchmark steps wired to the real data (build, split overlay, book count, label sensitivity, bench
manifest) and the bench files as every command reads them: the instance table, the document kinds of the docs
manifest, the sector panels and the write-once plan writer. Also ``utc inspect`` over the bench (viewer.py does the
refusing), the IR round-trip check over the working records and the EIA-861 price table V5 reads. All $0: no model
calls."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

from tariff_compiler import holdout, paths, viewer
from tariff_compiler.bench import books, build, split
from tariff_compiler.bench import lexicon as lx
from tariff_compiler.data import corpus, eia861, extract, urdb
from tariff_compiler.data.blobs import sha256_or_none
from tariff_compiler.engine.canon import NotScorable, canonicalize
from tariff_compiler.engine.contract import ProbeContext, Profile, panel_from_dir
from tariff_compiler.engine.engine import BillEngine, EngineError
from tariff_compiler.engine.panels import PANEL_DIR, PANEL_MANIFEST
from tariff_compiler.ir.importer import IMPORTER_VERSION, import_record
from tariff_compiler.ir.model import IR_VERSION
from tariff_compiler.ir.roundtrip import EXPLAINED, OK, drop_agreement, panel_jobs, roundtrip
from tariff_compiler.runs import preflight
from tariff_compiler.verify.v1 import codes, v1

SENSITIVITY = paths.BENCH / "sensitivity.json"
ROUNDTRIP = paths.ROOT / "runs" / "m3" / "roundtrip.json"
BOOKS = paths.BENCH / "books.json"
MANIFEST = paths.BENCH / "manifest.json"


SECTORS = ("Residential", "Commercial")


def instance_rows() -> list[dict[str, Any]]:
    """The committed instance table (``bench-v0/instances.jsonl``), one dict per row."""
    return [json.loads(line) for line in build.INSTANCES.read_text().splitlines()]


def doc_kinds(manifest: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """Document sha256 -> kind, from the docs manifest's rows (``corpus.load_manifest()``); a fetched row without a
    kind is ``other``."""
    return {f["sha256"]: f.get("kind", "other") for f in manifest.values() if f.get("sha256")}


def sector_panels(load: Callable[[str, Path], list[Profile]]) -> dict[str, list[Profile]]:
    """Each sector's load-profile panel, read by ``load`` (``engine.contract.panel_from_dir``, as the caller binds it)
    from the pinned panel directory."""
    return {s: load(s, PANEL_DIR) for s in SECTORS}


def write_plan_once(out: Path, plan: Mapping[str, Any], amend: bool = False) -> tuple[str | None, str]:
    """Write ``plan`` to ``out`` once; (the text it replaced or None, the text written). A different plan already there
    is refused unless ``amend`` (an amendment logged in prereg/AMENDMENTS.md), and an amendment may change
    settings, never the selected instances."""
    text = json.dumps(plan, indent=2) + "\n"
    old = out.read_text() if out.exists() else None
    if old is not None and old != text:
        if not amend:
            raise FileExistsError(
                f"{out} is already written with different content; a plan changes only by a logged amendment")
        if json.loads(old)["instances"] != plan["instances"]:
            raise ValueError("an amendment may change plan settings, never the selected instances")
    out.write_text(text)
    return old, text


def working_records() -> tuple[list[dict[str, Any]], Counter]:
    kept, excluded = corpus.select_working(urdb.iter_snapshot_rows())
    return [urdb.row_to_urdb_json(r) for r in kept], excluded


def _load_doc(sha: str, kind: str) -> extract.Doc:
    return extract.extract(sha, kind)


def build_bench(freeze_split: bool = False) -> dict[str, Any]:
    records, pre_excluded = working_records()
    fetch_rows = corpus.load_manifest()
    panels = sector_panels(panel_from_dir)
    engine = BillEngine(cache_path=paths.BILL_CACHE_DB)

    def runnable(r: dict[str, Any]) -> str | None:
        try:
            ctx = ProbeContext.build(panels[r["sector"]], r)
            engine.bills(canonicalize(r), panel_jobs(ctx))
        except (NotScorable, EngineError) as e:
            return str(e)[:200]
        return None

    try:
        rows, summary = build.build(records, fetch_rows, _load_doc, runnable=runnable)
    finally:
        engine.close()
    summary["pre_filter_exclusions"] = dict(pre_excluded)
    summary["working_records"] = len(records)
    summary["docs"] = {
        "urls": len({r["source"] for r in records}),
        "fetched": sum(1 for r in {r["source"] for r in records} if fetch_rows.get(r, {}).get("sha256")),
        "via_wayback": sum(1 for r in {r["source"] for r in records} if fetch_rows.get(r, {}).get("source") == "wayback"),
    }
    build.write(rows, summary)
    inst = [{"label": r.label, "eiaid": r.eiaid, "status": r.status, "complexity": r.complexity, "doc_sha256": r.doc_sha256}
            for r in rows if r.status in ("gtr", "gtr_unknown")]
    base, sp = _splits(inst)
    out = {"yield": summary, "split_counts": sp["counts"], "split_sha256": sp["sha256"], "split_v0_sha256": base["sha256"]}
    if freeze_split:
        if sp is base:
            split.freeze(sp)
        else:
            split.freeze_overlay(base, sp)
        out["split_frozen"] = str(split.SPLIT_PATH)
    write_manifest()
    return out


def _splits(inst: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(stratified base split, split in force): the base with the preinspected overlay when that file exists."""
    base = split.make_split(inst)
    if not split.PREINSPECTED_PATH.exists():
        return base, base
    return base, split.apply_overlay(base, inst, split.load_moves())


def overlay_split() -> dict[str, Any]:
    """Recompute the stratified split from the committed instance table, check it reproduces the frozen base
    byte-for-byte, then freeze ``split-v0.json`` and the overlaid ``split.json``."""
    keys = ("label", "eiaid", "status", "complexity", "doc_sha256")
    inst = [{k: r[k] for k in keys} for r in instance_rows() if r["status"] in ("gtr", "gtr_unknown")]
    base, final = _splits(inst)
    frozen_base = split.SPLIT_V0_PATH if split.SPLIT_V0_PATH.exists() else split.SPLIT_PATH
    if json.loads(frozen_base.read_text())["sha256"] != base["sha256"]:
        raise RuntimeError(f"the stratified split recomputed from instances.jsonl does not match {frozen_base.name}")
    split.freeze_overlay(base, final)
    write_manifest()
    return {"split_v0_sha256": base["sha256"], "split_sha256": final["sha256"], "overlay": final.get("overlay"),
            "counts_v0": base["counts"], "counts": final["counts"]}


def count_books() -> dict[str, Any]:
    records, _ = working_records()
    fetch_rows = corpus.load_manifest()
    doc_of = {r["label"]: fetch_rows[r["source"]]["sha256"] for r in records if fetch_rows.get(r["source"], {}).get("sha256")}
    kinds = doc_kinds(fetch_rows)
    docs = {}
    for sha in set(doc_of.values()):
        d = extract.extract(sha, kinds[sha])
        if not d.error:
            docs[sha] = d.pages
    out = books.count(records, docs, doc_of)
    BOOKS.write_text(json.dumps(out, indent=2) + "\n")
    return out


def sensitivity(split_name: str = "dev", limit: int = 0, budget_hours: float = 8.0,
                out: Path | None = None) -> dict[str, Any]:
    """Run the label sensitivity test and compute gate; write the summary to ``out`` (default ``SENSITIVITY``,
    read when called). Only a run
    written to the committed ``bench-v0/sensitivity.json`` refreshes the bench manifest and the git-ignored
    per-row file ``data/work/sensitivity_rows.jsonl``."""
    from tariff_compiler.engine import sensitivity as sens

    sp = json.loads(split.SPLIT_PATH.read_text())
    inst = instance_rows()
    chosen = preflight.gtr_on(inst, sp, split_name)
    if limit:
        chosen = chosen[:limit]
    records, _ = working_records()
    by_label = {r["label"]: r for r in records}
    fetch_kind = doc_kinds(corpus.load_manifest())
    panels = sector_panels(panel_from_dir)

    def on_page(label: str) -> list[Decimal]:
        row = next(r for r in chosen if r["label"] == label)
        d = extract.extract(row["doc_sha256"], fetch_kind[row["doc_sha256"]])
        return [o.value for o in lx.occurrences(d.pages)]

    engine = BillEngine(cache_path=paths.BILL_CACHE_DB)
    try:
        rows, summary = sens.run([by_label[r["label"]] for r in chosen], lambda s: panels[s], on_page, engine)
    finally:
        engine.close()
    test_n = sp["counts"]["test"]["gtr"]["instances"]
    summary["split"] = split_name
    dev = {lab for lab, side in sp["instances"].items() if side == "dev"}
    # Per-item examples: a non-dev item keeps its ID + reason code only (no agent sees a test item); while the
    # dev-holdout lock is on, an example about a holdout utility (or an unknown one) is withheld and counted.
    lock = holdout.load()
    eiaid = {r["label"]: r.get("eiaid") for r in inst}
    for k in ("missed_material_examples", "identity_failures"):
        if k in summary:
            redacted = viewer.redact_non_dev(summary[k], dev.__contains__)
            summary[k], summary[f"{k}_holdout_withheld"] = lock.tune_only(redacted, lambda e: eiaid.get(e.get("label", "")))
    summary["compute_gate"] = sens.compute_gate(summary, test_instances=test_n + 100, budget_hours=budget_hours)
    out = Path(SENSITIVITY if out is None else out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sens.write_artifact(out, summary)  # this_run is printed by the CLI, not committed
    if out.resolve() == SENSITIVITY.resolve():
        # The per-row work file belongs to the committed run: a replay elsewhere (--out, --limit) leaves it alone.
        paths.WORK.mkdir(parents=True, exist_ok=True)
        with open(paths.WORK / "sensitivity_rows.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        write_manifest()
    return summary


def _viewer_index() -> viewer.Index:
    """The viewer's index with the dev-holdout lock in force."""
    return viewer.Index.build(json.loads(split.SPLIT_PATH.read_text()), instance_rows(), lock=holdout.load())


def inspect_audit() -> dict[str, Any]:
    """``utc inspect-audit``: every non-dev record and document through the refusal path, counts only."""
    return viewer.audit_non_dev(_viewer_index())


def inspect(kind: str, item: str, page: int | None = None) -> str:
    """``utc inspect``: one dev document or record (viewer.py); refuses anything not tied to dev only."""
    index = _viewer_index()
    if kind == "record":
        def load_record(label: str) -> dict[str, Any]:
            row = next(r for r in urdb.iter_snapshot_rows() if r.get("label") == label)
            return urdb.row_to_urdb_json(row)

        return viewer.view_record(item, index, load_record)
    kinds = doc_kinds(corpus.load_manifest())
    return viewer.view_doc(item, index, lambda sha: extract.extract(sha, kinds[sha]), page=page)


def inspect_output(run: str, label: str, config: str) -> str:
    """``utc inspect output``: one saved dev model output with its verifier findings (viewer.py); refuses anything
    not tied to dev only, and holdout items while the lock is on."""
    from tariff_compiler.diagnosis import outputs

    return viewer.view_output(run, label, config, _viewer_index(), lambda r, lab, c: outputs.load(r, lab, c))


def write_manifest() -> dict[str, Any]:
    snap = urdb.load_manifest()
    m = {
        "bench": "bench-v0",
        "urdb_snapshot": {k: snap[k] for k in ("sha256", "fetched_at", "rows", "source_url")},
        "docs_manifest_sha256": sha256_or_none(corpus.DOCS_MANIFEST),
        "extractor_version": extract.EXTRACTOR_VERSION,
        "filter_version": lx.FILTER_VERSION,
        "importer_version": None,
        "token_cap": extract.TOKEN_CAP,
        "instances_sha256": sha256_or_none(build.INSTANCES),
        "split_sha256": json.loads(split.SPLIT_PATH.read_text())["sha256"] if split.SPLIT_PATH.exists() else None,
        "split_v0_sha256": json.loads(split.SPLIT_V0_PATH.read_text())["sha256"] if split.SPLIT_V0_PATH.exists() else None,
        "preinspected_sha256": sha256_or_none(split.PREINSPECTED_PATH),
        "panels_manifest_sha256": sha256_or_none(PANEL_MANIFEST),
        "files": ["urdb_snapshot.json", "docs_manifest.jsonl", "instances.jsonl", "yield.json", "split.json",
                  "split-v0.json", "preinspected.json", "books.json", "sensitivity.json", "panels_manifest.json"],
        "redistribution": "documents are not redistributed; rebuild with `uv run utc fetch-docs` and verify sha256",
    }
    MANIFEST.write_text(json.dumps(m, indent=2) + "\n")
    return m


def roundtrip_check(out: Path | None = None) -> dict[str, Any]:
    """Round trip over every dev GT-R record (bills on both legs, no shared bill cache) and, canonical only, over every
    working record; drop-report agreement over every working record. Counts, plus label + code per failure; written to
    ``out`` (default ``ROUNDTRIP``, read when called)."""
    bench = preflight.pinned_bench()
    dev = {r["label"] for r in preflight.gtr_on(bench.rows, bench.split, "dev")}
    records, _ = working_records()
    panels = sector_panels(panel_from_dir)
    dev_codes: Counter = Counter()
    dev_fail: list[dict[str, str]] = []
    dev_v1: Counter = Counter()
    seen = 0
    with BillEngine(cache_path=None) as engine:  # each leg simulated on its own
        for r in records:
            if r["label"] not in dev:
                continue
            seen += 1
            code = roundtrip(r, engine, ProbeContext.build(panels[r["sector"]], r))
            dev_codes[code] += 1
            if code not in OK:  # a dev GT-R record is never lossy: GT-R excludes lossy records
                dev_fail.append({"label": r["label"], "code": code})
            imp = import_record(r)
            if imp.program is not None:
                dev_v1.update(codes(v1(imp.program)) or {"clean": 1})
    all_codes: Counter = Counter()
    all_fail: list[dict[str, str]] = []
    agree = 0
    disagree: list[dict[str, Any]] = []
    for r in records:
        code = roundtrip(r)
        all_codes[code] += 1
        if code not in EXPLAINED and not code.startswith("raw_unscorable:"):
            all_fail.append({"label": r["label"], "code": code})
        ok, dropped, detector = drop_agreement(r)
        agree += ok
        if not ok:
            disagree.append({"label": r["label"], "importer": dropped, "detector": detector})
    result = {
        "importer_version": IMPORTER_VERSION, "ir_version": IR_VERSION,
        "dev_gtr": {"expected": len(dev), "records": seen, "by_outcome": dict(sorted(dev_codes.items())),
                    "unexplained": dev_fail, "imported_program_v1": dict(sorted(dev_v1.items())),
                    "comparison": "bills on every panel profile and probe, each leg simulated separately (tolerance 1e-6 $)"},
        "working_records": {"records": len(records), "by_outcome": dict(sorted(all_codes.items())), "unexplained": all_fail,
                            "comparison": "canonical programs (equal canonical programs give equal bills)"},
        "drop_report": {"records": len(records), "agree": agree, "disagree": disagree},
    }
    out = ROUNDTRIP if out is None else out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def eia861_table(download: bool = False) -> dict[str, Any]:
    """Once the dev-run plan pins the zip's sha256, other bytes are neither written nor parsed, since a
    network-sourced file is untrusted."""
    from tariff_compiler.devrun import plan as dev_plan

    pinned = None
    if dev_plan.PLAN_PATH.exists():
        pinned = (json.loads(dev_plan.PLAN_PATH.read_text()).get("v5_source") or {}).get("eia861_zip_sha256")
    if download or not eia861.ZIP_PATH.exists():
        eia861.download(eia861.ZIP_PATH, expected_sha256=pinned)
    return eia861.build_table(eia861.ZIP_PATH, eia861.TABLE, expected_sha256=pinned)
