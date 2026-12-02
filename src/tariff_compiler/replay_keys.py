"""``utc replay-keys`` ($0, added in C0 for ``tools/replay_check.py``): re-derive the cache key of every saved call.

Most scorers look a reply up by the key saved in the call record, so a change to how keys are derived (the request
material, the pinned route, a prompt builder, the repair-problem strings) would go unseen. This command rebuilds every
saved call's request from its plan and document, by the code that made the run, and counts how many of the derived keys
equal the saved ones:

* ``p05`` (``runs/p05/calls/``): the spike prompt for the call's arm, the plan's per-model settings;
* ``m3-dev`` and ``m4-b2n``: B2 (``compile_b2``) replayed through ``CacheSender``, so a retry prompt is rebuilt from the
  replayed reply and its V0/V1 problems;
* ``m4-loop``: the H1 orchestrator replayed through ``CacheSender`` at the run's R_max (repair prompts with V2 lines).

It also counts the response cache's rows and re-hashes each row's stored request material (it must give the row's key).
Dev instances only (the dev check runs before any document is loaded); output is counts, never IDs or text (R1, the
dev-holdout lock).
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

from tariff_compiler import paths
from tariff_compiler.llm.cache import ResponseCache, request_key

RUNS = {"p05": "runs/p05", "m3-dev": "runs/m3-dev", "m4-loop": "runs/m4-dev/loop", "m4-b2n": "runs/m4-dev/b2n"}


def _records(root: Path, run: str) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted((root / RUNS[run] / "calls").glob("*/*.json"))]


def _compare(saved: list[str | None], derived: list[str | None], c: Counter[str]) -> None:
    for i, key in enumerate(saved):
        if key is None:
            continue
        c["saved_keys"] += 1
        if i >= len(derived) or derived[i] is None:
            c["not_rederived"] += 1
        elif derived[i] == key:
            c["equal"] += 1
        else:
            c["differ"] += 1


def _spike(root: Path, bench: Any, load_pages: Any) -> Counter[str]:
    from tariff_compiler.llm.client import CHAT_URL, request_material
    from tariff_compiler.spike import prompt as spike_prompt
    from tariff_compiler.spike import run as spike_run

    c: Counter[str] = Counter()
    plan = json.loads((root / "prereg" / "p05-plan.json").read_text())
    if spike_run.check_dev(plan, bench.split, bench.index):
        c["refused_non_dev"] += 1
        return c
    rows = {r["label"]: r for r in bench.rows}
    template = spike_prompt.load_template(root / plan["prompt"]["path"])
    pages: dict[str, list[str]] = {}
    for rec in _records(root, "p05"):
        c["records"] += 1
        if rec.get("status") != "ok":
            continue
        row = rows[rec["label"]]
        desc = {"utility": row["utility"], "eiaid": row["eiaid"], "sector": row["sector"], "schedule": row["name"]}
        call = next((k for k in plan["calls_per_instance"] if (k["model"], k["arm"], k["sample_index"])
                     == (rec["model"], rec["arm"], rec["sample_index"])), None)
        if call is None:
            _compare([rec.get("cache_key")], [], c)
            continue
        if call["arm"] == "open_book":
            sha = rec["doc_sha256"]
            pages[sha] = pages[sha] if sha in pages else load_pages(sha)
            msgs = spike_prompt.build_messages(template, "open_book", desc, pages[sha])
        else:
            msgs = spike_prompt.build_messages(template, "closed_book", desc)
        s = spike_run.model_settings(plan, call["model"])
        _, key = request_material(CHAT_URL, call["model"], msgs, max_tokens=s["max_tokens"], temperature=call["temperature"],
                                  sample_index=call["sample_index"], reasoning=s["reasoning"])
        _compare([rec.get("cache_key")], [key], c)
    return c


def _b2(root: Path, run: str, plan: dict[str, Any], bench: Any, load_pages: Any, cache: ResponseCache) -> Counter[str]:
    from tariff_compiler.compiler import prompt as prompt_mod
    from tariff_compiler.compiler.baselines import CacheSender, compile_b2
    from tariff_compiler.devrun.wiring import _descriptor, _meta
    from tariff_compiler.spike import run as spike_run

    c: Counter[str] = Counter()
    if spike_run.check_dev(plan, bench.split, bench.index):
        c["refused_non_dev"] += 1
        return c
    rows = {r["label"]: r for r in bench.rows}
    template = prompt_mod.load_template(root / plan["prompt"]["path"])
    pages: dict[str, list[str]] = {}
    for rec in _records(root, run):
        c["records"] += 1
        row = rows[rec["label"]]
        sha = rec["doc_sha256"]
        pages[sha] = pages[sha] if sha in pages else load_pages(sha)
        first = prompt_mod.build_messages(template, _descriptor(row), pages[sha])
        temperature: Any  # passed through as the plan holds it: 0 and 0.0 give different cache keys
        if run == "m3-dev":
            call = next((k for k in plan["calls_per_instance"]
                         if (k["model"], k["sample_index"]) == (rec["model"], rec["sample_index"])), None)
            settings = plan["models"].get(rec["model"])
            temperature, retries = (call or {}).get("temperature"), plan["max_schema_retries"]
        else:
            call, settings = rec, plan["settings"]
            temperature, retries = plan["b2n"]["temperature_samples_1_plus"], plan["b2n"]["max_schema_retries"]
        saved = [a.get("cache_key") if a.get("status") == "ok" else None for a in rec["attempts"]]
        if call is None or settings is None:
            _compare(saved, [], c)
            continue
        send = CacheSender(cache, rec["model"], settings, temperature, rec["sample_index"])
        derived = [a.cache_key for a in compile_b2(send, template, first, _meta(row), retries)]
        _compare(saved, derived, c)
    return c


def _loop(root: Path, plan: dict[str, Any], bench: Any, load_pages: Any, cache: ResponseCache) -> Counter[str]:
    from tariff_compiler.compiler import prompt as prompt_mod
    from tariff_compiler.devrun.m4score import Inst, Sources, replay_loop
    from tariff_compiler.devrun.wiring import _descriptor, _meta
    from tariff_compiler.spike import run as spike_run

    c: Counter[str] = Counter()
    if spike_run.check_dev(plan, bench.split, bench.index):
        c["refused_non_dev"] += 1
        return c
    rows = {r["label"]: r for r in bench.rows}
    entries = {i["label"]: i for i in plan["instances"]}
    template = prompt_mod.load_template(root / plan["prompt"]["path"])
    src = Sources(cache, {}, {})
    pages: dict[str, list[str]] = {}
    for rec in _records(root, "m4-loop"):
        c["records"] += 1
        saved = [a.get("cache_key") if a.get("status") == "ok" else None for a in rec["outcome"]["attempts"]]
        entry = entries.get(rec["label"])
        if entry is None:
            _compare(saved, [], c)
            continue
        row = rows[rec["label"]]
        sha = rec["doc_sha256"]
        pages[sha] = pages[sha] if sha in pages else load_pages(sha)
        first = prompt_mod.build_messages(template, _descriptor(row), pages[sha])
        inst = Inst(entry, None, "", None, pages[sha], _meta(row), None, first)  # type: ignore[arg-type]
        derived = [a.get("cache_key") for a in replay_loop(inst, src, plan, template, rec["r_max_run"]).attempts]
        _compare(saved, derived, c)
    return c


def cache_stats(path: Path) -> dict[str, int]:
    """Rows in the response cache, and rows whose stored request material does not re-hash to the row's key."""
    if not path.exists():
        return {"keys": 0, "stored_material_rehash_differs": 0}
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT key, request FROM responses").fetchall()
    finally:
        con.close()
    return {"keys": len(rows), "stored_material_rehash_differs": sum(request_key(json.loads(r)) != k for k, r in rows)}


def rederive(root: Path = paths.ROOT) -> dict[str, Any]:
    from tariff_compiler.spike import wiring as spike_wiring
    from tariff_compiler.spike.run import bench_unpinned, load_bench

    bench = load_bench(root)
    if bench_unpinned(root, bench.sha256):
        return {"refused": "bench_unpinned"}
    load_pages = spike_wiring._pages_loader()
    db = root / "data" / "cache" / "responses.sqlite"
    cache = ResponseCache(db) if db.exists() else None
    runs: dict[str, Counter[str]] = {}
    if (root / RUNS["p05"] / "calls").is_dir():
        runs["p05"] = _spike(root, bench, load_pages)
    m3plan = root / "prereg" / "m3-dev-plan.json"
    if cache is not None and (root / RUNS["m3-dev"] / "calls").is_dir():
        runs["m3-dev"] = _b2(root, "m3-dev", json.loads(m3plan.read_text()), bench, load_pages, cache)
    m4plan = root / "prereg" / "m4-dev-plan.json"
    if cache is not None and (root / RUNS["m4-b2n"] / "calls").is_dir():
        runs["m4-b2n"] = _b2(root, "m4-b2n", json.loads(m4plan.read_text()), bench, load_pages, cache)
    if cache is not None and (root / RUNS["m4-loop"] / "calls").is_dir():
        runs["m4-loop"] = _loop(root, json.loads(m4plan.read_text()), bench, load_pages, cache)
    keys = ("records", "saved_keys", "equal", "differ", "not_rederived", "refused_non_dev")
    out: dict[str, Any] = {"runs": {r: {k: c.get(k, 0) for k in keys} for r, c in runs.items()}}
    out["totals"] = {k: sum(v[k] for v in out["runs"].values()) for k in keys}
    out["cache"] = cache_stats(db)
    out["passed"] = (out["totals"]["differ"] == 0 and out["totals"]["not_rederived"] == 0
                     and out["totals"]["refused_non_dev"] == 0 and out["cache"]["stored_material_rehash_differs"] == 0)
    return out
