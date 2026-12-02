"""Real-data wiring for ``utc spike-run``, ``utc spike-score`` and ``utc go-no-go``. Tests drive the modules behind
these (``run``, ``score``, ``gonogo``) with synthetic inputs; this file only loads the committed artifacts.

R1: documents are loaded only for plan instances that passed ``run.check_dev``; outputs printed by the CLI are
aggregates and identifiers.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from tariff_compiler import paths
from tariff_compiler.bench import build
from tariff_compiler.data import corpus, extract, urdb
from tariff_compiler.engine.contract import panel_from_dir
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.engine.panels import PANEL_DIR
from tariff_compiler.engine.sensitivity import compute_gate
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.spike import gonogo
from tariff_compiler.spike import run as run_mod
from tariff_compiler.spike import score as score_mod

SPIKE_PLAN = paths.ROOT / "prereg" / "p05-plan.json"
P06_DIR = paths.ROOT / "runs" / "p06"
SCORE = P06_DIR / "score.json"
ITEMS = P06_DIR / "items.jsonl"  # git-ignored: one row per reply (IDs, statuses, signals; no text)
SENS_DEV = P06_DIR / "sensitivity-dev.json"
GONOGO = paths.ROOT / "docs" / "phase0-go-no-go.md"


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _context() -> tuple[dict[str, Any], run_mod.Bench]:
    """The plan and the bench (split + instance table) with the sha256 of the bytes they were parsed from; callers
    check those against prereg/hashes.json (``run_mod.bench_unpinned``) before using them."""
    return json.loads(SPIKE_PLAN.read_text()), run_mod.load_bench(paths.ROOT)


def _pages_loader() -> Any:
    """doc sha256 -> page texts; ``run_mod.DocumentUnavailable`` (cause code only) on an extraction error or no text."""
    kinds = {f["sha256"]: f.get("kind", "other") for f in corpus.load_manifest().values() if f.get("sha256")}

    def load(sha: str) -> list[str]:
        if sha not in kinds:
            raise run_mod.DocumentUnavailable("not_in_manifest")
        doc = extract.extract(sha, kinds[sha])
        if doc.error:
            raise run_mod.DocumentUnavailable("extract_error")
        if not any(p.strip() for p in doc.pages):
            raise run_mod.DocumentUnavailable("no_text")
        return doc.pages

    return load


def spike_deps(client: Any = None) -> run_mod.SpikeDeps:
    from tariff_compiler.llm.client import default_client

    plan, bench = _context()
    wanted = {i["label"] for i in plan["instances"]}
    by_label = {r["label"]: r for r in bench.rows if r["label"] in wanted}

    def descriptor_of(label: str) -> dict[str, Any]:
        r = by_label[label]
        return {"utility": r["utility"], "eiaid": r["eiaid"], "sector": r["sector"], "schedule": r["name"]}

    return run_mod.SpikeDeps(plan=plan, split=bench.split, index=bench.index, descriptor_of=descriptor_of,
                             load_pages=_pages_loader(), client=client or default_client(paths.SPANS_DIR / "spike.jsonl"),
                             bench_sha256=bench.sha256)


def spike_run(resume: bool = False, workers: int = 4) -> dict[str, Any]:
    return run_mod.run_spike(spike_deps(), resume=resume, workers=workers)


def _json_safe(x: Any) -> Any:
    if isinstance(x, float) and x == float("inf"):
        return "worst"
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_json_safe(v) for v in x]
    return x


def load_call_records(out_dir: Path, cache: ResponseCache) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Saved call records, with each reply text replayed from the response cache by its key ($0)."""
    from tariff_compiler.llm.client import reply_content

    recs, replay = [], {"from_cache": 0, "missing_in_cache": 0, "differs_from_saved": 0}
    for p in sorted((out_dir / run_mod.CALLS_DIR).glob("*/*.json")):
        r = json.loads(p.read_text())
        if r.get("status") == "ok":
            hit = cache.get(r["cache_key"])
            if hit is None:
                replay["missing_in_cache"] += 1
            else:
                replay["from_cache"] += 1
                replay["differs_from_saved"] += int(reply_content(hit) != r.get("content"))
                r["content"] = reply_content(hit)
        recs.append(r)
    return recs, replay


def spike_score(allow_incomplete: bool = False) -> dict[str, Any]:
    marker_path = run_mod.P05_DIR / run_mod.MARKER
    if not marker_path.exists():
        raise run_mod.SpikeRefused("no_spike_run")
    marker = json.loads(marker_path.read_text())
    if marker["status"] != "completed" and not allow_incomplete:
        raise run_mod.SpikeRefused("spike_run_incomplete", {"status": marker["status"]})
    plan, bench = _context()
    if stale := run_mod.bench_unpinned(paths.ROOT, bench.sha256):
        raise run_mod.SpikeRefused("bench_unpinned", stale)
    sp = bench.split
    if bad := run_mod.check_dev(plan, sp, bench.index):
        raise run_mod.SpikeRefused("non_dev_instance", bad)
    docs = run_mod.load_documents(plan, _pages_loader())  # an extraction failure is refused, never scored as V2 misses

    P06_DIR.mkdir(parents=True, exist_ok=True)
    if not SENS_DEV.exists():  # one measurement on the overlaid dev split, beside the pinned split-v0 one
        from tariff_compiler.pipeline import sensitivity

        sensitivity("dev", out=SENS_DEV)

    records, replay = load_call_records(run_mod.P05_DIR, ResponseCache(paths.RESPONSE_CACHE_DB))
    wanted = {i["label"] for i in plan["instances"]}
    gt = {r["label"]: urdb.row_to_urdb_json(r) for r in urdb.iter_snapshot_rows() if r.get("label") in wanted}
    panels = {s: panel_from_dir(s, PANEL_DIR) for s in ("Residential", "Commercial")}
    engine = BillEngine(cache_path=paths.BILL_CACHE_DB)
    try:
        items = score_mod.score_outputs(plan, records, gt_for=gt.__getitem__, pages_for=docs.__getitem__,
                                        panel_for=panels.__getitem__, engine=engine)
        timed, timed_s = engine.cold_timing()
        jobs, workers = engine.stats["jobs"], engine.workers
    finally:
        engine.close()
    counts = sp["counts"]["test"]["gtr"]
    summary = score_mod.summarize(items, test_instances=counts["instances"], test_utilities=counts["utilities"])
    comparisons = sum(1 for r in items if r["status"] in ("correct", "incorrect")) + sum(
        1 for r in items for k in ("v4_two_family", "v4_same_model_proxy") if r.get(k, float("inf")) != float("inf"))
    runtime = {"workers": workers, "cold": {"simulations": timed, "seconds_per_simulation": round(timed_s / timed, 6) if timed else None,
                                             "jobs_per_comparison": round(jobs / max(1, comparisons), 1)}}
    summary["cpu_projection"] = compute_gate({"runtime": runtime}, test_instances=counts["instances"] + 100)
    summary["run"] = {"commit": marker.get("commit"), "status": marker["status"], "plan_sha256": marker.get("plan_sha256"),
                      "cache_replay": replay}
    SCORE.write_text(json.dumps(_json_safe(summary), indent=2, sort_keys=True) + "\n")
    with open(ITEMS, "w") as f:
        for r in items:
            f.write(json.dumps(_json_safe(r), sort_keys=True) + "\n")
    return summary


def go_no_go(out: Path = GONOGO) -> dict[str, Any]:
    yield_json = json.loads(build.YIELD.read_text())
    counts = gonogo.bench_counts(_jsonl(build.INSTANCES), corpus.load_manifest().values())
    sens_v0_path = paths.BENCH / "sensitivity.json"
    sens_v0 = json.loads(sens_v0_path.read_text()) if sens_v0_path.exists() else None
    sens_dev = json.loads(SENS_DEV.read_text()) if SENS_DEV.exists() else None
    score = json.loads(SCORE.read_text()) if SCORE.exists() else None
    table = gonogo.rows(yield_json=yield_json, counts=counts, sens_v0=sens_v0, sens_dev=sens_dev, score=score)
    sources = {str(p.relative_to(paths.ROOT)): _sha(p) for p in
               (build.YIELD, build.INSTANCES, corpus.DOCS_MANIFEST, sens_v0_path, SENS_DEV, SCORE)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(gonogo.render(table, sources=sources, score=score))
    return {"path": str(out.relative_to(paths.ROOT)) if out.is_relative_to(paths.ROOT) else str(out),
            "rows": [{k: r[k] for k in ("signal", "column", "status")} for r in table]}
