"""``utc replay-keys`` ($0, for ``tools/replay_check.py``): re-derive the cache key of every saved call.

Most scorers look a reply up by the key saved in the call record, so a change to how keys are derived (the request
material, the pinned route, a prompt builder, the repair-problem strings) would go unseen. This command rebuilds every
saved call's request from its plan and document, by the code that made the run, and counts how many of the derived keys
equal the saved ones:

* ``p05`` (``runs/p05/calls/``): the spike prompt for the call's arm, the plan's per-model settings;
* ``m3-dev`` and ``m4-b2n``: B2 (``compile_b2``) replayed through ``CacheSender``, so a retry prompt is rebuilt from the
  replayed reply and its V0/V1 problems;
* ``m4-loop``: the repair-loop orchestrator replayed through ``CacheSender`` at the run's R_max (repair prompts with V2
  lines).

It only derives: per run, the number of call records, whether the dev check refused the run, and per record the list of
saved keys (one per attempt; ``None`` where an attempt saved none) beside the list of derived keys (``None`` where no
derivation was possible, e.g. the record's call is not in the plan). Counting, the verdict and the response cache's
row check live in ``tools/replay_check.py``, so a refactor of ``src/`` cannot change the checker. Dev instances
only (the dev check runs before any document is loaded); the output holds keys (hashes) and counts, never IDs or text
(no single item is shown, and the dev-holdout lock holds).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tariff_compiler import paths
from tariff_compiler.llm.cache import ResponseCache

RUNS = {"p05": "runs/p05", "m3-dev": "runs/m3-dev", "m4-loop": "runs/m4-dev/loop", "m4-b2n": "runs/m4-dev/b2n"}


def _records(root: Path, run: str) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted((root / RUNS[run] / "calls").glob("*/*.json"))]


class _Run:
    """One run's output: record count, the dev-check refusal, and (saved, derived) key lists per record."""

    def __init__(self) -> None:
        self.records = 0
        self.refused_non_dev = False
        self.pairs: list[dict[str, list[str | None]]] = []

    def add(self, saved: list[str | None], derived: list[str | None]) -> None:
        self.pairs.append({"saved": saved, "derived": derived})

    def as_dict(self) -> dict[str, Any]:
        return {"records": self.records, "refused_non_dev": self.refused_non_dev, "pairs": self.pairs}


def _spike(root: Path, bench: Any, load_pages: Any) -> _Run:
    from tariff_compiler.llm.client import CHAT_URL, request_material
    from tariff_compiler.spike import prompt as spike_prompt
    from tariff_compiler.spike import run as spike_run

    c = _Run()
    plan = json.loads((root / "prereg" / "p05-plan.json").read_text())
    if spike_run.check_dev(plan, bench.split, bench.index):
        c.refused_non_dev = True
        return c
    rows = {r["label"]: r for r in bench.rows}
    template = spike_prompt.load_template(root / plan["prompt"]["path"])
    pages: dict[str, list[str]] = {}
    for rec in _records(root, "p05"):
        c.records += 1
        if rec.get("status") != "ok":
            continue
        row = rows[rec["label"]]
        desc = {"utility": row["utility"], "eiaid": row["eiaid"], "sector": row["sector"], "schedule": row["name"]}
        call = next((k for k in plan["calls_per_instance"] if (k["model"], k["arm"], k["sample_index"])
                     == (rec["model"], rec["arm"], rec["sample_index"])), None)
        if call is None:
            c.add([rec.get("cache_key")], [None])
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
        c.add([rec.get("cache_key")], [key])
    return c


def _b2(root: Path, run: str, plan: dict[str, Any], bench: Any, load_pages: Any, cache: ResponseCache) -> _Run:
    from tariff_compiler.compiler import prompt as prompt_mod
    from tariff_compiler.compiler.baselines import CacheSender, compile_b2
    from tariff_compiler.devrun.wiring import _descriptor, _meta
    from tariff_compiler.spike import run as spike_run

    c = _Run()
    if spike_run.check_dev(plan, bench.split, bench.index):
        c.refused_non_dev = True
        return c
    rows = {r["label"]: r for r in bench.rows}
    template = prompt_mod.load_template(root / plan["prompt"]["path"])
    pages: dict[str, list[str]] = {}
    for rec in _records(root, run):
        c.records += 1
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
            c.add(saved, [])
            continue
        send = CacheSender(cache, rec["model"], settings, temperature, rec["sample_index"])
        derived = [a.cache_key for a in compile_b2(send, template, first, _meta(row), retries)]
        c.add(saved, derived)
    return c


def _loop(root: Path, plan: dict[str, Any], bench: Any, load_pages: Any, cache: ResponseCache) -> _Run:
    from tariff_compiler.compiler import prompt as prompt_mod
    from tariff_compiler.devrun.m4score import Inst, Sources, replay_loop
    from tariff_compiler.devrun.wiring import _descriptor, _meta
    from tariff_compiler.spike import run as spike_run

    c = _Run()
    if spike_run.check_dev(plan, bench.split, bench.index):
        c.refused_non_dev = True
        return c
    rows = {r["label"]: r for r in bench.rows}
    entries = {i["label"]: i for i in plan["instances"]}
    template = prompt_mod.load_template(root / plan["prompt"]["path"])
    src = Sources(cache, {}, {})
    pages: dict[str, list[str]] = {}
    for rec in _records(root, "m4-loop"):
        c.records += 1
        saved = [a.get("cache_key") if a.get("status") == "ok" else None for a in rec["outcome"]["attempts"]]
        entry = entries.get(rec["label"])
        if entry is None:
            c.add(saved, [])
            continue
        row = rows[rec["label"]]
        sha = rec["doc_sha256"]
        pages[sha] = pages[sha] if sha in pages else load_pages(sha)
        first = prompt_mod.build_messages(template, _descriptor(row), pages[sha])
        inst = Inst(entry, None, "", None, pages[sha], _meta(row), None, first)  # type: ignore[arg-type]
        derived = [a.get("cache_key") for a in replay_loop(inst, src, plan, template, rec["r_max_run"]).attempts]
        c.add(saved, derived)
    return c


def rederive(root: Path | None = None, load_pages: Any = None) -> dict[str, Any]:
    """``{"runs": {run: {"records", "refused_non_dev", "pairs": [{"saved": [...], "derived": [...]}]}}}`` for every
    run whose call records exist under ``root`` (default: the project root), or ``{"refused": "bench_unpinned"}``.
    ``load_pages`` (doc sha256 -> page texts) defaults to the extracted-pages loader."""
    from tariff_compiler.spike import wiring as spike_wiring
    from tariff_compiler.spike.run import bench_unpinned, load_bench

    root = paths.ROOT if root is None else root
    bench = load_bench(root)
    if bench_unpinned(root, bench.sha256):
        return {"refused": "bench_unpinned"}
    load_pages = spike_wiring._pages_loader() if load_pages is None else load_pages
    db = root / "data" / "cache" / "responses.sqlite"
    cache = ResponseCache(db) if db.exists() else None
    runs: dict[str, _Run] = {}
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
    return {"runs": {r: c.as_dict() for r, c in runs.items()}}
