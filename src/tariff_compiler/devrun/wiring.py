"""Real-data wiring for the M3 commands: ``utc roundtrip``, ``utc eia861``, ``utc plan-dev-run``, ``utc dev-run`` and
``utc dev-score``. Tests drive the modules behind them with synthetic inputs; this file loads the committed
artifacts and the git-ignored data.

R1: batch code may process every record; outputs are counts, and a failure names an item by label and reason code
only. Documents are loaded only for plan instances that passed the dev check.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from tariff_compiler import paths
from tariff_compiler.data import eia861, urdb
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun import run as run_mod
from tariff_compiler.devrun import score as score_mod
from tariff_compiler.engine.contract import ProbeContext, panel_from_dir
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.engine.panels import PANEL_DIR
from tariff_compiler.ir.importer import IMPORTER_VERSION, import_record
from tariff_compiler.ir.model import IR_VERSION, Meta
from tariff_compiler.ir.roundtrip import EXPLAINED, OK, drop_agreement, roundtrip
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.spike import run as spike_run
from tariff_compiler.spike import wiring as spike_wiring
from tariff_compiler.verify.v1 import codes, v1

M3_DIR = paths.ROOT / "runs" / "m3"
ROUNDTRIP = M3_DIR / "roundtrip.json"
SCORE = run_mod.DEV_DIR / "score.json"
ITEMS = run_mod.DEV_DIR / "items.jsonl"  # git-ignored: one row per (instance, model, baseline); IDs and codes
RESULTS = paths.ROOT / "docs" / "m3-dev-results.md"


def _bench() -> spike_run.Bench:
    bench = spike_run.load_bench(paths.ROOT)
    if stale := spike_run.bench_unpinned(paths.ROOT, bench.sha256):
        raise spike_run.SpikeRefused("bench_unpinned", stale)
    return bench


def _dev_gtr(bench: spike_run.Bench) -> set[str]:
    return {r["label"] for r in bench.rows if r["status"] == "gtr" and bench.split["instances"].get(r["label"]) == "dev"}


def roundtrip_check(out: Path = ROUNDTRIP) -> dict[str, Any]:
    """Round trip over every dev GT-R record (bills on both legs, no shared bill cache) and, canonical only, over every
    working record; drop-report agreement over every working record. Counts, plus label + code per failure."""
    from tariff_compiler.pipeline import working_records

    bench = _bench()
    dev = _dev_gtr(bench)
    records, _ = working_records()
    panels = {s: panel_from_dir(s, PANEL_DIR) for s in ("Residential", "Commercial")}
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
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def eia861_table(download: bool = False) -> dict[str, Any]:
    """Once the dev-run plan pins the zip's sha256, other bytes are neither written nor parsed (review F2)."""
    pinned = None
    if plan_mod.PLAN_PATH.exists():
        pinned = (json.loads(plan_mod.PLAN_PATH.read_text()).get("v5_source") or {}).get("eia861_zip_sha256")
    if download or not eia861.ZIP_PATH.exists():
        eia861.download(eia861.ZIP_PATH, expected_sha256=pinned)
    return eia861.build_table(eia861.ZIP_PATH, eia861.TABLE, expected_sha256=pinned)


def _descriptor(row: dict[str, Any]) -> dict[str, Any]:
    return {"utility": row["utility"], "eiaid": row["eiaid"], "sector": row["sector"], "schedule": row["name"]}


def _meta(row: dict[str, Any]) -> Meta:
    from tariff_compiler.bench.build import schedule_code

    return Meta(utility_eia_id=int(row["eiaid"]), schedule_code=schedule_code(row["name"]), sector=row["sector"],
                doc_sha256=row["doc_sha256"])


def plan_dev_run(out: Path = plan_mod.PLAN_PATH) -> dict[str, Any]:
    """Write the plan once; refuse to overwrite a different one (a plan changes only by a logged amendment)."""
    bench = _bench()
    zip_sha = eia861.load_table().zip_sha256 if eia861.TABLE.exists() else None
    p = plan_mod.build_plan(bench.rows, bench.split, bench.index, descriptor_of=_descriptor, eia861_zip_sha256=zip_sha)
    text = json.dumps(p, indent=2) + "\n"
    if out.exists() and out.read_text() != text:
        raise FileExistsError(f"{out} is already written with different content; a plan changes only by a logged amendment")
    out.write_text(text)
    return {k: p[k] for k in ("selection", "worst_case_usd", "slice_usd", "models", "max_schema_retries")}


def dev_deps(client: Any = None) -> run_mod.DevDeps:
    from tariff_compiler.llm.client import default_client

    plan = json.loads(plan_mod.PLAN_PATH.read_text())
    bench = spike_run.load_bench(paths.ROOT)
    wanted = {i["label"] for i in plan["instances"]}
    rows = {r["label"]: r for r in bench.rows if r["label"] in wanted}
    return run_mod.DevDeps(plan=plan, split=bench.split, index=bench.index,
                           descriptor_of=lambda lab: _descriptor(rows[lab]), meta_of=lambda lab: _meta(rows[lab]),
                           load_pages=spike_wiring._pages_loader(),
                           client=client or default_client(paths.SPANS_DIR / "m3-dev.jsonl"), bench_sha256=bench.sha256)


def dev_run(resume: bool = False, workers: int = 4) -> dict[str, Any]:
    return run_mod.run_dev(dev_deps(), resume=resume, workers=workers)


def load_records(out_dir: Path, cache: ResponseCache) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Saved job records, every attempt's reply text replayed from the response cache by its key ($0)."""
    from tariff_compiler.llm.client import reply_content

    recs, replay = [], {"from_cache": 0, "missing_in_cache": 0, "differs_from_saved": 0}
    for p in sorted((out_dir / run_mod.CALLS_DIR).glob("*/*.json")):
        rec = json.loads(p.read_text())
        for a in rec["attempts"]:
            if a.get("status") == "ok":
                hit = cache.get(a["cache_key"])
                if hit is None:
                    replay["missing_in_cache"] += 1
                else:
                    replay["from_cache"] += 1
                    replay["differs_from_saved"] += int(reply_content(hit) != a.get("content"))
                    a["content"] = reply_content(hit)
        recs.append(rec)
    return recs, replay


def dev_score(allow_incomplete: bool = False) -> dict[str, Any]:
    marker_path = run_mod.DEV_DIR / run_mod.MARKER
    if not marker_path.exists():
        raise run_mod.RunRefused("no_dev_run")
    marker = json.loads(marker_path.read_text())
    if marker["status"] != "completed" and not allow_incomplete:
        raise run_mod.RunRefused("dev_run_incomplete", {"status": marker["status"]})
    plan = json.loads(plan_mod.PLAN_PATH.read_text())
    bench = _bench()
    if bad := spike_run.check_dev(plan, bench.split, bench.index):
        raise run_mod.RunRefused("non_dev_instance", bad)
    table = eia861.load_table()
    if table.zip_sha256 != plan["v5_source"]["eia861_zip_sha256"]:
        raise run_mod.RunRefused("eia861_table_differs_from_plan")
    docs = spike_run.load_documents(plan, spike_wiring._pages_loader())
    records, replay = load_records(run_mod.DEV_DIR, ResponseCache(paths.RESPONSE_CACHE_DB))
    wanted = {i["label"] for i in plan["instances"]}
    gt = {r["label"]: urdb.row_to_urdb_json(r) for r in urdb.iter_snapshot_rows() if r.get("label") in wanted}
    rows = {r["label"]: r for r in bench.rows if r["label"] in wanted}
    panels = {s: panel_from_dir(s, PANEL_DIR) for s in ("Residential", "Commercial")}
    with BillEngine(cache_path=paths.BILL_CACHE_DB) as engine:
        items = score_mod.score_dev(plan, records, gt_for=gt.__getitem__, pages_for=docs.__getitem__,
                                    panel_for=panels.__getitem__, engine=engine, meta_for=lambda lab: _meta(rows[lab]),
                                    eia_price_for=table.price)
    summary = score_mod.summarize(items, records)
    run = {"commit": marker.get("commit"), "status": marker["status"], "plan_sha256": marker.get("plan_sha256"),
           "cache_replay": replay}
    summary["run"] = run
    SCORE.parent.mkdir(parents=True, exist_ok=True)
    SCORE.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    with open(ITEMS, "w") as f:
        for r in items:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    RESULTS.write_text(score_mod.render(summary, run))
    return summary
