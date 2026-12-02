"""Real-data wiring for the M4 commands: ``utc plan-m4``, ``utc m4-loop-run``, ``utc m4-derive-n``,
``utc m4-b2n-run``, ``utc m4-dev-score`` and ``utc m4-traces``. Tests drive the modules behind them with synthetic
inputs; this file loads the committed plans and the git-ignored data.

R1: dev instances only (every command re-checks the split before any document is loaded); outputs are counts, IDs
and reason codes; per-item rows go to the git-ignored ``runs/m4-dev/items.jsonl``.
Dev-holdout lock (hillclimb v7.1 §11.3, ``holdout.py``): every per-item ID or trace this file prints or writes is for a
tune utility; holdout items are counted (``holdout_withheld``), never named.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tariff_compiler import holdout, paths
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.compiler.baselines import Attempt
from tariff_compiler.data import eia861, urdb
from tariff_compiler.devrun import m4plan, m4run, m4score
from tariff_compiler.devrun import plan as m3plan_mod
from tariff_compiler.devrun import run as m3run
from tariff_compiler.devrun.wiring import _bench, _descriptor, _meta, load_records
from tariff_compiler.engine.contract import panel_from_dir
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.engine.panels import PANEL_DIR
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.orchestrator.machine import (
    REPLAY_CACHE_MISS,
    Config,
    Limits,
    Member,
    Orchestrator,
    ReferenceSet,
    Tier,
)
from tariff_compiler.orchestrator.select import Comparator
from tariff_compiler.orchestrator.trace import jsonable, load_spans, render_trace
from tariff_compiler.runs import lifecycle, preflight
from tariff_compiler.runs.preflight import RunRefused
from tariff_compiler.runs.records import CALLS_DIR
from tariff_compiler.spike import wiring as spike_wiring
from tariff_compiler.verify.checks import Verification

SPANS = paths.SPANS_DIR / "m4-dev.jsonl"
SCORE = m4run.M4_DIR / "score.json"
ITEMS = m4run.M4_DIR / "items.jsonl"  # git-ignored
SPANS_DB = m4run.M4_DIR / "spans.duckdb"  # git-ignored (*.duckdb)
TRACES = m4run.M4_DIR / "traces"
RESULTS = paths.ROOT / "docs" / "m4-dev-results.md"


def plan_m4(out: Path = m4plan.PLAN_PATH) -> dict[str, Any]:
    """Write the plan once; refuse to overwrite a different one (a plan changes only by a logged amendment)."""
    m3 = json.loads((paths.ROOT / m4plan.M3_PLAN).read_text())
    p = m4plan.build_plan(m3)
    text = json.dumps(p, indent=2) + "\n"
    if out.exists() and out.read_text() != text:
        raise FileExistsError(f"{out} is already written with different content; a plan changes only by a logged amendment")
    out.write_text(text)
    return {k: p[k] for k in ("loop", "b2n", "combined_worst_case_usd", "combined_limit_usd")} | {"instances": len(p["instances"])}


def m4_deps(client: Any = None) -> m4run.M4Deps:
    from tariff_compiler.llm.client import default_client

    plan = json.loads(m4plan.PLAN_PATH.read_text())
    bench = preflight.load_bench(paths.ROOT)
    wanted = {i["label"] for i in plan["instances"]}
    rows = {r["label"]: r for r in bench.rows if r["label"] in wanted}
    return m4run.M4Deps(plan=plan, split=bench.split, index=bench.index, descriptor_of=lambda lab: _descriptor(rows[lab]),
                        meta_of=lambda lab: _meta(rows[lab]), load_pages=spike_wiring._pages_loader(),
                        client=client or default_client(SPANS), bench_sha256=bench.sha256)


def loop_run(resume: bool = False, workers: int = 4) -> dict[str, Any]:
    return m4run.run_loop(m4_deps(), resume=resume, workers=workers)


def b2n_run(resume: bool = False, workers: int = 4) -> dict[str, Any]:
    return m4run.run_b2n(m4_deps(), resume=resume, workers=workers)


def _marker(run: str) -> dict[str, Any] | None:
    p = m4run.M4_DIR / run / lifecycle.MARKER
    return json.loads(p.read_text()) if p.exists() else None


def _sources(plan: dict[str, Any], cache: ResponseCache, with_b2n: bool) -> tuple[m4score.Sources, dict[str, Any]]:
    m3_recs, m3_replay = load_records(m3run.DEV_DIR, cache)
    m3 = {(r["label"], r["model"]): r for r in m3_recs if r["sample_index"] == 0}
    loop = {}
    for p in sorted((m4run.M4_DIR / m4run.LOOP / CALLS_DIR).glob("*/loop.json")):
        rec = json.loads(p.read_text())
        loop[rec["label"]] = rec
    b2n: dict[tuple[str, int], dict[str, Any]] = {}
    b2n_replay = None
    if with_b2n:
        recs, b2n_replay = load_records(m4run.M4_DIR / m4run.B2N, cache)
        b2n = {(r["label"], r["sample_index"]): r for r in recs}
    return m4score.Sources(cache, m3, loop, b2n), {"m3": m3_replay, "b2n": b2n_replay, "loop_records": len(loop)}


def _context() -> tuple[dict[str, Any], dict[str, Any], dict[str, str], list[m4score.Inst]]:
    """Plan checks, the dev re-check (before any document load), the EIA table pin, then the instances."""
    plan = json.loads(m4plan.PLAN_PATH.read_text())
    m3plan = json.loads((paths.ROOT / m4plan.M3_PLAN).read_text())
    bench = _bench()
    if problems := m4plan.validate_plan(plan, paths.ROOT, bench.split["sha256"]):
        raise RunRefused("plan_invalid", problems)
    if bad := preflight.check_dev(plan, bench.split, bench.index):
        raise RunRefused("non_dev_instance", bad)
    table = eia861.load_table()
    if table.zip_sha256 != m3plan["v5_source"]["eia861_zip_sha256"]:
        raise RunRefused("eia861_table_differs_from_plan")
    docs = preflight.load_documents(plan, spike_wiring._pages_loader())
    wanted = {i["label"] for i in plan["instances"]}
    gt = {r["label"]: urdb.row_to_urdb_json(r) for r in urdb.iter_snapshot_rows() if r.get("label") in wanted}
    rows = {r["label"]: r for r in bench.rows if r["label"] in wanted}
    panels = {s: panel_from_dir(s, PANEL_DIR) for s in ("Residential", "Commercial")}
    template = prompt_mod.load_template(paths.ROOT / plan["prompt"]["path"])
    insts = m4score.build_insts(plan, template, gt_for=gt.__getitem__, pages_for=docs.__getitem__,
                                panel_for=panels.__getitem__, meta_for=lambda lab: _meta(rows[lab]),
                                eia_price_for=table.price, descriptor_for=lambda lab: _descriptor(rows[lab]))
    return plan, m3plan, template, insts


def _need_loop() -> dict[str, Any]:
    m = _marker(m4run.LOOP)
    if m is None or m.get("status") != "completed":
        raise RunRefused("loop_not_completed", {"status": None if m is None else m.get("status")})
    return m


def derive_n() -> dict[str, Any]:
    """$0: R_max and n by the plan's rules; writes runs/m4-dev/derivation.json (read by ``utc m4-b2n-run``)."""
    loop_marker = _need_loop()
    plan, _, template, insts = _context()
    src, replay = _sources(plan, ResponseCache(paths.RESPONSE_CACHE_DB), with_b2n=False)
    with BillEngine(cache_path=paths.BILL_CACHE_DB) as engine:
        der = m4score.derive(plan, insts, src, template, engine)
    der |= {"loop_commit": loop_marker.get("commit"), "record_replay": replay}
    _withhold_ids(der, insts, holdout.load())
    out = m4run.M4_DIR / m4run.DERIVATION
    out.write_text(json.dumps(jsonable(der), indent=2, sort_keys=True) + "\n")
    return der


def m4_score() -> dict[str, Any]:
    loop_marker = _need_loop()
    b2n_marker = _marker(m4run.B2N)
    with_b2n = b2n_marker is not None and b2n_marker.get("status") == "completed"
    plan, m3plan, template, insts = _context()
    cache = ResponseCache(paths.RESPONSE_CACHE_DB)
    src, replay = _sources(plan, cache, with_b2n)
    saved_path = m4run.M4_DIR / m4run.DERIVATION
    saved = json.loads(saved_path.read_text()) if saved_path.exists() else None
    with BillEngine(cache_path=paths.BILL_CACHE_DB) as engine:
        der = m4score.derive(plan, insts, src, template, engine)
        _withhold_ids(der, insts, holdout.load())
        tau = m4score.choose_tau(plan, m3plan, insts, src, template, engine, der["r_max"])
        n = der["n"] if with_b2n and b2n_marker.get("n") == der["n"] else None
        items = [m4score.score_instance(i, src, plan, m3plan, template, engine, r_max=der["r_max"], n=n,
                                        tau=tau["tau_v4"]) for i in insts]
    summary = m4score.summarize(items)
    spans = load_spans([SPANS], SPANS_DB) if SPANS.exists() else {}
    runs = {"loop": {k: loop_marker.get(k) for k in ("commit", "status", "resumes")},
            "b2n": None if b2n_marker is None else {k: b2n_marker.get(k) for k in ("commit", "status", "n", "resumes")}}
    meta = {"runs": runs, "cache_misses": dict(src.misses), "record_replay": replay,
            "derivation_matches_saved": None if saved is None else (saved.get("r_max"), saved.get("n")) == (der["r_max"], der["n"]),
            "spans_by_kind": spans}
    out = jsonable(summary | {"derivation": der, "tau": tau, "meta": meta})
    SCORE.parent.mkdir(parents=True, exist_ok=True)
    SCORE.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    with open(ITEMS, "w") as f:
        for it in items:
            f.write(json.dumps(jsonable(it), sort_keys=True) + "\n")
    RESULTS.write_text(m4score.render(out, out["derivation"], out["tau"], meta))
    return out


def _withhold_ids(der: dict[str, Any], insts: list[m4score.Inst], lock: holdout.Lock) -> None:
    """The derivation's per-item ID list names tune instances only while the lock is on; holdout ones are counted."""
    eiaid = {i.label: i.plan.get("eiaid") for i in insts}
    ids = lock.report_ids(der["replay_differs_from_run"], eiaid.get)
    der["replay_differs_from_run"] = ids["tune"]
    der["replay_differs_from_run_holdout_withheld"] = ids["holdout_withheld"]


# --- traces -------------------------------------------------------------------------------------------------------------

def item_eiaid(it: dict[str, Any]) -> Any:
    """The utility of a scored item (its rows carry it); None if it cannot be told (then it is withheld)."""
    rows = it.get("rows") or []
    return rows[0].get("eiaid") if rows else None


def pick_traces(items: list[dict[str, Any]], lock: holdout.Lock) -> dict[str, dict[str, Any] | None]:
    """The first tune instance (label order) meeting each rule; while the dev-holdout lock is on, holdout items are
    filtered out before any rule is tried. A repair that fixed a real error: B1 GLM (the loop's attempt 0) is not
    correct, the loop's best guess is correct, and the loop repaired. A correct abstain: the full system abstained
    and its best guess is not correct. A replay that ended ``replay_cache_miss`` (a call the run never made) shows
    no decision of the system and is never picked."""
    def row(it: dict[str, Any], c: str) -> dict[str, Any]:
        return next(r for r in it["rows"] if r["config"] == c)
    repair = abstain = None
    tune, _ = lock.tune_only(items, item_eiaid)
    for it in sorted(tune, key=lambda x: x["label"]):
        if "loop_outcome" not in it:
            continue
        loop_miss = it["loop_outcome"]["reason"] == REPLAY_CACHE_MISS
        full_miss = it["full_outcome"]["reason"] == REPLAY_CACHE_MISS
        if repair is None and not loop_miss and row(it, f"B1|{m4plan.GLM}")["status"] != "correct" \
                and row(it, "loop")["status"] == "correct" and any(t["to"] == "Repair" for t in it["loop_outcome"]["transitions"]):
            repair = it
        if abstain is None and not full_miss and it["full_outcome"]["decision"] == "abstain" \
                and row(it, "full_system")["status"] != "correct":
            abstain = it
    return {"repair_fixed": repair, "correct_abstain": abstain}


class _Script:
    def __init__(self, replies: list[str]) -> None:
        self.replies, self.n = replies, 0

    def __call__(self, messages: list[dict[str, str]], k: int) -> Attempt:
        r = self.replies[min(self.n, len(self.replies) - 1)]
        self.n += 1
        return Attempt(k, "ok", content=r, finish_reason="stop", prompt_tokens=8000, completion_tokens=2000)


def fake_escalation() -> dict[str, Any]:
    """An escalation path on fake senders and a fake comparator (no client, no transport, no money): the mid model is
    never called in this run (hillclimb §2.1); this shows the machine's path only."""
    def verify(a: Attempt, v5_on: bool) -> Verification:
        v = Verification("ok", canon={"id": a.content})
        if a.content.startswith("v2"):
            v.v2_failures, v.problems = 1, ["provenance (V2): value_not_in_quote at /energy/0/tiers/0/prices/0"]
        return v

    def verdict(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, float]:
        r = {frozenset(("cheap", "ds")): 3.7, frozenset(("mid", "ds")): 0.4}.get(frozenset((a["id"], b["id"])), 9.0)
        return r <= 1.0, r

    first = [{"role": "system", "content": "(fake)"}, {"role": "user", "content": "(fake document)"}]
    members = [Member("z-ai", m4plan.GLM, _Script(["glm"]), 0.0356, 0.0815, 16384),
               Member("deepseek", m4plan.DEEPSEEK, _Script(["ds"]), 0.051, 0.567, 4096)]
    refs = ReferenceSet(members, {}, first, None, verify, retry_overhead=0, b2=lambda send: [send(first, 0)])
    tiers = [Tier("cheap", m4plan.GLM, "z-ai", _Script(["v2", "cheap"]), 0.0356, 0.0815, 16384),
             Tier("mid", "openai/gpt-6.1-terra", "openai", _Script(["mid"]), 1.00, 5.00, 4096)]
    template = prompt_mod.load_template(paths.ROOT / m3plan_mod.PROMPT_PATH)
    cfg = Config("full_system_fake", 1, v4=True, v5=False, tau_v4=0.0, limits=Limits(20, 10.0, 60.0))
    return Orchestrator(cfg, tiers, template, first, verify, references=refs, comparator=Comparator(verdict),
                        label="synthetic").run().as_dict()


def m4_traces(lock: holdout.Lock | None = None) -> dict[str, Any]:
    """Static HTML traces for tune instances only while the dev-holdout lock is on (holdout items are counted)."""
    lock = lock or holdout.load()
    items_path, traces_dir = ITEMS, TRACES
    if not items_path.exists():
        raise RunRefused("no_m4_score")
    items = [json.loads(line) for line in items_path.read_text().splitlines() if line.strip()]
    traces_dir.mkdir(parents=True, exist_ok=True)
    picked = pick_traces(items, lock)
    out: dict[str, Any] = {"holdout_withheld": lock.tune_only(items, item_eiaid)[1], "lock_on": lock.locked}
    for name, it in picked.items():
        if it is None:
            out[name] = None
            continue
        key, cfg = ("loop_outcome", "loop") if name == "repair_fixed" else ("full_outcome", "full_system")
        row = next(r for r in it["rows"] if r["config"] == cfg)
        verdict = {k: row.get(k) for k in ("status", "reason", "disagreement_vs_gt", "v4", "S", "S_prime")}
        title = {"repair_fixed": "Repair that fixed a real error", "correct_abstain": "Correct abstain"}[name]
        why = {"repair_fixed": "B1 GLM (attempt 0) was not correct; the loop's output is correct",
               "correct_abstain": "the full system abstained; its best guess is not correct"}[name]
        (traces_dir / f"{name}.html").write_text(render_trace(it[key], title=title, label=it["label"], why=why, verdict=verdict))
        out[name] = it["label"]
    (traces_dir / "escalation_fake.html").write_text(render_trace(
        fake_escalation(), title="Escalation (fake transport)", label="synthetic",
        why="cheap V4 over tau, escalation to mid, mid output agrees with a reference",
        banner="FAKE TRANSPORT: synthetic replies and a fake comparator. Escalation to mid is never run in this "
               "project's paid runs (hillclimb §2.1, §2.3); the guard refuses the mid model."))
    out["escalation_fake"] = "synthetic"
    return out
