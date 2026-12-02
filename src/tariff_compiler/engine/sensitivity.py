"""Label sensitivity test + compute gate. It had to pass before the first paid run (the spike):
>= 95% of material provenance-preserving mutants labeled incorrect, and 100% of identity
re-encodings labeled correct. Immaterial mutants (< 4% relative price change and < $0.50/month
fixed/min change) are excluded from the denominator and counted.
"""

from __future__ import annotations

import copy
import json
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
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
    """Gate rates. A row with an ``outcome`` (unscorable or engine error) has no label, so it fails its
    side of the gate: an identity re-encoding is not labeled correct, and a material mutant (materiality
    is known once the mutant canonicalized) is not labeled incorrect."""
    muts = [r for r in rows if r["kind"] == "mutant" and "correct" in r]
    material = [r for r in rows if r["kind"] == "mutant" and r.get("material")]
    ids = [r for r in rows if r["kind"] == "identity"]
    immaterial = [r for r in rows if r["kind"] == "mutant" and r.get("material") is False]
    by_op: dict[str, Counter] = defaultdict(Counter)
    for r in material + immaterial:  # every mutant whose materiality is known, labeled or not
        by_op[r["op"]]["material" if r["material"] else "immaterial"] += 1
        if "correct" not in r:
            by_op[r["op"]]["material_unlabeled" if r["material"] else "immaterial_unlabeled"] += 1
        elif r["material"] and not r["correct"]:
            by_op[r["op"]]["material_flagged_incorrect"] += 1
    id_by: dict[str, Counter] = defaultdict(Counter)
    for r in ids:
        id_by[r["op"]][r.get("outcome") or ("correct" if r["correct"] else "INCORRECT")] += 1
    flagged = [r for r in material if r.get("correct") is False]
    mut_rate = len(flagged) / len(material) if material else None
    id_rate = sum(r.get("correct") is True for r in ids) / len(ids) if ids else None
    return {
        "records": len({r["label"] for r in rows}),
        "material_mutants": len(material),
        "material_labeled_incorrect": len(flagged),
        "material_incorrect_rate": round(mut_rate, 4) if mut_rate is not None else None,
        "immaterial_excluded": len(immaterial),
        "immaterial_labeled_incorrect": sum(not r["correct"] for r in muts if not r["material"]),
        "identity_encodings": len(ids),
        "identity_correct_rate": round(id_rate, 4) if id_rate is not None else None,
        "unscorable_or_error": dict(Counter(r["outcome"] for r in rows if "outcome" in r)),
        "probe_rung_capped": sum(1 for r in muts + ids if r.get("capped")),
        "by_operator": {k: dict(v) for k, v in sorted(by_op.items())},
        "identity_by_encoding": {k: dict(v) for k, v in sorted(id_by.items())},
        "missed_material_examples": [
            {k: r[k] for k in ("label", "op", "max_rel_change", "disagreement", "worst", "outcome") if k in r} for r in material
            if r.get("correct") is not False][:20],
        "identity_failures": [{k: r[k] for k in ("label", "op", "disagreement", "worst", "outcome") if k in r} for r in ids
                              if r.get("correct") is not True][:20],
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
    timed, timed_seconds = engine.cold_timing()
    s["runtime"] = {
        "comparisons": comparisons,
        "workers": engine.workers,
        # The cold computation behind every result, from the timing recorded on each bill-cache row.
        # Identical for a cold run and for any replay of it, so a replay that rewrites the artifact
        # keeps the cold figures. The compute gate reads only this block.
        "cold": {
            "simulations": timed,
            "worker_sim_seconds": round(timed_seconds, 3),
            "seconds_per_simulation": round(timed_seconds / timed, 6) if timed else None,
            "jobs_per_comparison": round(st["jobs"] / max(1, comparisons), 1),
        },
        # What this invocation itself did: 0 simulations on a full cache replay.
        "this_run": {
            "wall_seconds": round(wall, 1),
            "simulations": int(st["simulations"]),
            "cache_hits": int(st["cache_hits"]),
            "worker_sim_seconds": round(st["sim_seconds"], 3),
            "seconds_per_simulation": round(st["sim_seconds"] / st["simulations"], 6) if st["simulations"] else None,
        },
    }
    return rows, s


def write_artifact(path: Path, summary: dict[str, Any]) -> None:
    """Write ``summary`` without ``runtime.this_run``. That block (wall clock, cache hits) describes one
    invocation, so a replay would rewrite the committed artifact for nothing; everything else, the
    ``runtime.cold`` block included, is reproduced exactly by any replay of the same cache."""
    out = copy.deepcopy(summary)
    out.get("runtime", {}).pop("this_run", None)
    path.write_text(json.dumps(out, indent=2) + "\n")


def compute_gate(summary: dict[str, Any], *, test_instances: int, candidates_per_instance: int = 15,
                 comparisons_per_candidate: int = 4, budget_hours: float = 8.0) -> dict[str, Any]:
    """Project Target-run scoring CPU from the measured per-simulation cost (the compute gate).

    Uses ``runtime.cold.jobs_per_comparison`` (every distinct job requested, i.e. both sides with no cache at
    all), so the projection is an upper bound: in the Target run GT and reference bills are cached.
    """
    rt = summary["runtime"]
    cold = rt["cold"]
    sims = test_instances * candidates_per_instance * comparisons_per_candidate * cold["jobs_per_comparison"]
    out: dict[str, Any] = {
        "assumptions": {"test_instances": test_instances, "candidates_per_instance": candidates_per_instance,
                        "comparisons_per_candidate": comparisons_per_candidate, "workers": rt["workers"],
                        "seconds_per_simulation": cold["seconds_per_simulation"], "timed_jobs": cold["simulations"]},
        "projected_simulations": int(sims),
    }
    if not cold["seconds_per_simulation"]:
        # No timing measured now or recorded in the cache: the gate cannot pass on an absent measurement.
        return out | {"projected_cpu_hours": None, "projected_wall_hours": None, "budget_hours": budget_hours,
                      "fits_one_night": False, "error": "no per-simulation timing measured or recorded"}
    cpu_h = sims * cold["seconds_per_simulation"] / 3600
    wall_h = cpu_h / max(1, rt["workers"])
    return out | {
        "projected_cpu_hours": round(cpu_h, 2),
        "projected_wall_hours": round(wall_h, 2),
        "budget_hours": budget_hours,
        "fits_one_night": wall_h <= budget_hours,
    }
