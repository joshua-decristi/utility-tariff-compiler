"""Label sensitivity test + compute gate (P0.4, spec §10.4). Must pass before P0.5:
>= 95% of material provenance-preserving mutants labeled incorrect, and 100% of identity
re-encodings labeled correct. Immaterial mutants (< 4% relative price change and < $0.50/month
fixed/min change) are excluded from the denominator and counted.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from typing import Any

from tariff_compiler.engine.canon import NotScorable, canonicalize
from tariff_compiler.engine.contract import ProbeContext, Profile, compare, is_material
from tariff_compiler.engine.engine import BillEngine, EngineError
from tariff_compiler.engine.mutate import identity_encodings, material_mutants

MUTANT_THRESHOLD = 0.95


def evaluate_record(engine: BillEngine, record: dict[str, Any], panel: list[Profile], on_page: list[Decimal]) -> list[dict[str, Any]]:
    gt = canonicalize(record)
    ctx = ProbeContext.build(panel, record)
    out = []
    cases = [("mutant", n, m) for n, m in material_mutants(record, on_page)] + [("identity", n, m) for n, m in identity_encodings(record)]
    for kind, name, mut in cases:
        row: dict[str, Any] = {"label": record["label"], "kind": kind, "op": name.split(":")[0] if kind == "mutant" else name}
        try:
            cand = canonicalize(mut)
        except NotScorable as e:
            row["outcome"] = f"unscorable:{e.reason}"
            out.append(row)
            continue
        material, rel = is_material(gt, cand)
        row["material"], row["max_rel_change"] = material, round(rel, 4)
        try:
            v = compare(engine, gt, cand, ctx)
        except EngineError as e:
            row["outcome"] = f"engine_error:{e.reason}"
            out.append(row)
            continue
        row.update(correct=v.correct, disagreement=round(v.disagreement, 3), n_probes=v.n_probes, worst=v.worst,
                   capped=v.log["capped"])
        out.append(row)
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    muts = [r for r in rows if r["kind"] == "mutant" and "correct" in r]
    material = [r for r in muts if r["material"]]
    ids = [r for r in rows if r["kind"] == "identity" and "correct" in r]
    by_op: dict[str, Counter] = defaultdict(Counter)
    for r in muts:
        by_op[r["op"]]["material" if r["material"] else "immaterial"] += 1
        if r["material"] and not r["correct"]:
            by_op[r["op"]]["material_flagged_incorrect"] += 1
    id_by: dict[str, Counter] = defaultdict(Counter)
    for r in ids:
        id_by[r["op"]]["correct" if r["correct"] else "INCORRECT"] += 1
    mut_rate = sum(not r["correct"] for r in material) / len(material) if material else None
    id_rate = sum(r["correct"] for r in ids) / len(ids) if ids else None
    return {
        "records": len({r["label"] for r in rows}),
        "material_mutants": len(material),
        "material_labeled_incorrect": sum(not r["correct"] for r in material),
        "material_incorrect_rate": round(mut_rate, 4) if mut_rate is not None else None,
        "immaterial_excluded": len(muts) - len(material),
        "immaterial_labeled_incorrect": sum(not r["correct"] for r in muts if not r["material"]),
        "identity_encodings": len(ids),
        "identity_correct_rate": round(id_rate, 4) if id_rate is not None else None,
        "unscorable_or_error": dict(Counter(r["outcome"] for r in rows if "outcome" in r)),
        "probe_rung_capped": sum(1 for r in muts + ids if r.get("capped")),
        "by_operator": {k: dict(v) for k, v in sorted(by_op.items())},
        "identity_by_encoding": {k: dict(v) for k, v in sorted(id_by.items())},
        "missed_material_examples": [
            {k: r[k] for k in ("label", "op", "max_rel_change", "disagreement", "worst")} for r in material if r["correct"]][:20],
        "identity_failures": [{k: r[k] for k in ("label", "op", "disagreement", "worst")} for r in ids if not r["correct"]][:20],
        "passed": bool(material and ids and mut_rate >= MUTANT_THRESHOLD and id_rate == 1.0),
    }


def run(records: list[dict[str, Any]], panel_for: Callable[[str], list[Profile]], on_page_for: Callable[[str], list[Decimal]],
        engine: BillEngine, threads: int = 4) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.monotonic()
    with ThreadPoolExecutor(threads) as ex:
        chunks = list(ex.map(lambda r: evaluate_record(engine, r, panel_for(r["sector"]), on_page_for(r["label"])), records))
    rows = [x for c in chunks for x in c]
    s = summarize(rows)
    wall = time.monotonic() - t0
    comparisons = sum(1 for r in rows if "correct" in r)
    st = engine.stats
    sec_per_sim, timed_jobs = engine.seconds_per_simulation()
    s["runtime"] = {
        "wall_seconds": round(wall, 1),
        "comparisons": comparisons,
        "simulations": int(engine.stats["simulations"]),
        "cache_hits": int(engine.stats["cache_hits"]),
        "worker_sim_seconds": round(engine.stats["sim_seconds"], 1),
        # Pooled over simulations run now and the recorded cold-run timing of cache hits, so a run
        # replayed from cache still reports the cold cost. None when nothing was ever timed.
        "timed_jobs": timed_jobs,
        "seconds_per_simulation": round(sec_per_sim, 6) if sec_per_sim is not None else None,
        "seconds_per_simulation_this_run": round(st["sim_seconds"] / st["simulations"], 6) if st["simulations"] else None,
        "simulations_per_comparison": round(engine.stats["simulations"] / max(1, comparisons), 1),
        "jobs_per_comparison_cold": round(st["jobs"] / max(1, comparisons), 1),
        "workers": engine.workers,
    }
    return rows, s


def compute_gate(summary: dict[str, Any], *, test_instances: int, candidates_per_instance: int = 15,
                 comparisons_per_candidate: int = 4, budget_hours: float = 8.0) -> dict[str, Any]:
    """Project Target-run scoring CPU from the measured per-simulation cost (spec §10.4 compute gate).

    Uses ``jobs_per_comparison_cold`` (every job requested, i.e. both sides with no cache at
    all), so the projection is an upper bound: in the Target run GT and reference bills are cached.
    """
    rt = summary["runtime"]
    sims = test_instances * candidates_per_instance * comparisons_per_candidate * rt["jobs_per_comparison_cold"]
    out: dict[str, Any] = {
        "assumptions": {"test_instances": test_instances, "candidates_per_instance": candidates_per_instance,
                        "comparisons_per_candidate": comparisons_per_candidate, "workers": rt["workers"],
                        "seconds_per_simulation": rt["seconds_per_simulation"], "timed_jobs": rt["timed_jobs"]},
        "projected_simulations": int(sims),
    }
    if not rt["seconds_per_simulation"]:
        # No timing measured now or recorded in the cache: the gate cannot pass on an absent measurement.
        return out | {"projected_cpu_hours": None, "projected_wall_hours": None, "budget_hours": budget_hours,
                      "fits_one_night": False, "error": "no per-simulation timing measured or recorded"}
    cpu_h = sims * rt["seconds_per_simulation"] / 3600
    wall_h = cpu_h / max(1, rt["workers"])
    return out | {
        "projected_cpu_hours": round(cpu_h, 2),
        "projected_wall_hours": round(wall_h, 2),
        "budget_hours": budget_hours,
        "fits_one_night": wall_h <= budget_hours,
    }
