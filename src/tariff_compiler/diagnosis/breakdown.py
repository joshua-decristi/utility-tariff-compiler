"""The error breakdown of the existing dev runs: every wrong final output (``incorrect`` or ``compile_failed``; at full
coverage both count as wrong) gets its reason codes by code (``reasons.py``), the verifier layers that fired on it,
and its model and configuration; the result is cross-tabulated.

Inputs are the loop scorer's per-instance outputs (``devrun.m4score.score_instance_outputs``), which cover both runs:
the single-call baselines (B1 and B2 for GLM and DeepSeek, run ``m3-dev``) and the loop plan's runs (repair loop,
B2-n, full-system proxy, run ``m4-dev``), at the parameters the committed loop score was computed with.

Verifier layers on an output (from its scored row): ``v0`` schema failure; ``v1`` an invariant finding; ``v2`` at
least one citation-check failure; ``v4`` two-family cross-model disagreement above 0 tolerance units; ``v5`` the
plausibility flag.

What is written: ``summarize`` gives counts, Wilson intervals and tune items by ID only (holdout items are counted,
never listed), plus the queue of tune outputs that still need a one-line, model-read cause (one entry per distinct
reply). ``rows`` (every scored output, holdout included, with its reply's cache key) go to the git-ignored saved-output
index that ``utc inspect output`` reads.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from tariff_compiler import holdout
from tariff_compiler.bench.plan import DEEPSEEK, GLM
from tariff_compiler.devrun import m4score
from tariff_compiler.diagnosis import misses, reasons
from tariff_compiler.engine.contract import ProbeContext
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.runs import stats
from tariff_compiler.spike.score import convention_mismatch

WRONG = ("incorrect", "compile_failed")
LAYERS = ("v0", "v1", "v2", "v4", "v5")
RUN_OF_CONFIG = {f"B1|{GLM}": "m3-dev", f"B1|{DEEPSEEK}": "m3-dev", f"B2|{GLM}": "m3-dev",
                 f"B2|{DEEPSEEK}": "m3-dev", "loop": "m4-dev", "B2-n": "m4-dev", "full_system": "m4-dev"}
ITEM_KEYS = ("run", "label", "config", "model", "status", "primary", "codes", "layers", "families", "basis")

Row = dict[str, Any]


def layers(row: Mapping[str, Any]) -> list[str]:
    """The verifier layers that fired on a scored row."""
    fired = {"v0": not row.get("v0_ok"), "v1": bool(row.get("v1")), "v2": (row.get("v2") or {}).get("failures", 0) > 0,
             "v4": float(row.get("v4", 0.0)) > 0, "v5": (row.get("v5") or {}).get("status") == "flag"}
    return [x for x in LAYERS if fired[x]]


def assignment(status: str, reason: str, gt: dict[str, Any] | None, canon: dict[str, Any] | None, ctx: ProbeContext,
               pages: list[str], engine: BillEngine) -> reasons.Assignment:
    """The reason codes of one wrong output: a reply with no runnable program by its refusal reason; an incorrect
    one by the contract checks that fail and how its program differs from GT."""
    if status == "compile_failed":
        return reasons.for_unrunnable(reason)
    if status != "incorrect":
        raise ValueError(f"not a wrong status: {status}")
    assert gt is not None and canon is not None  # an incorrect verdict needs both programs
    fams = reasons.failing_families(engine, gt, canon, ctx)
    return reasons.assign(gt, canon, fams, convention_explained=convention_mismatch(gt, canon, pages))


def diagnose(inst: m4score.Inst, io: m4score.InstanceOutputs, engine: BillEngine) -> list[Row]:
    """One row per scored configuration of the instance: its IDs, verifier findings and layers, the reply's cache
    key, (when wrong) its reason codes, and (when a V2 or V4 miss) its class (``misses.py``)."""
    out: list[Row] = []
    for r in io.item["rows"]:
        if r["status"] not in ("correct", *WRONG):
            continue
        config = r["config"]
        attempt = io.outputs.get(config)
        row: Row = {"run": RUN_OF_CONFIG[config], "label": r["label"], "eiaid": r["eiaid"], "config": config,
                    "model": r.get("model"), "status": r["status"], "reason": r["reason"],
                    "cache_key": None if attempt is None else attempt.cache_key or None,
                    **{k: r[k] for k in ("v0_ok", "hard_fail", "v1", "v2", "v4", "v5", "S", "S_prime") if k in r},
                    "layers": layers(r), "codes": [], "primary": None, "families": [], "basis": None}
        if r["status"] in WRONG:
            row |= assignment(r["status"], r["reason"], inst.gt, io.scores[config].canon, inst.ctx, inst.pages,
                              engine).to_json()
        out.append(row)
    b2 = {m: (io.scores[f"B2|{m}"].canon, st) for m in (GLM, DEEPSEEK)
          if (st := next((x["status"] for x in out if x["config"] == f"B2|{m}"), None)) is not None}
    for row in out:
        config = row["config"]
        row["v2_miss"] = misses.v2_miss(row, io.outputs.get(config), inst.meta, inst.pages)
        row["v4_miss"] = misses.v4_miss(row, io.scores[config].canon, misses.comparators_for(row["model"], b2),
                                        inst.ctx, engine)
    return out


def _sig(r: Row) -> str:
    return "+".join(r["layers"]) or "none"


def _nested(rows: Iterable[Row], outer: Callable[[Row], str], inner: Callable[[Row], str]) -> dict[str, dict[str, int]]:
    t: dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        t[outer(r)][inner(r)] += 1
    return {k: dict(sorted(v.items())) for k, v in sorted(t.items())}


def model_read_queue(wrong_tune: list[Row]) -> list[dict[str, Any]]:
    """Tune wrong outputs that have a reply to read, one entry per distinct reply (an output shared by several
    configurations, e.g. B1 and B2 without a retry, is read once)."""
    by: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for r in wrong_tune:
        if r["cache_key"]:
            by[(r["label"], r["cache_key"])].append(r)
    queue = []
    for group in by.values():
        first = min(group, key=lambda r: (list(RUN_OF_CONFIG).index(r["config"])))
        queue.append({"run": first["run"], "label": first["label"], "config": first["config"],
                      "same_output_as": sorted(r["config"] for r in group if r is not first)})
    return sorted(queue, key=lambda q: (q["label"], list(RUN_OF_CONFIG).index(q["config"])))


def summarize(rows: list[Row], lock: holdout.Lock, sources: Mapping[str, Any]) -> dict[str, Any]:
    """The committed result: counts and rates over every wrong output (holdout included in totals), tune wrong
    outputs by ID only, the holdout count withheld, and the model-read queue."""
    wrong = [r for r in rows if r["status"] in WRONG]
    n = len(wrong)
    tune, withheld = lock.tune_only(wrong, lambda r: r["eiaid"])
    by_config = {}
    for c in RUN_OF_CONFIG:
        scored = [r for r in rows if r["config"] == c]
        w = [r for r in scored if r["status"] in WRONG]
        by_config[c] = {"scored": len(scored), "wrong": stats.rate(len(w), len(scored)),
                        "by_primary": dict(sorted(Counter(r["primary"] for r in w).items()))}
    primary = Counter(r["primary"] for r in wrong)
    codes_any = Counter(c for r in wrong for c in r["codes"])
    fired = Counter(x for r in wrong for x in r["layers"])
    return {
        "about": "Dev error breakdown of the existing dev runs, from `utc error-breakdown` ($0). Every wrong final "
                 "output (incorrect or compile_failed) with its reason codes, assigned by code from the scoring "
                 "contract's checks and the canonical programs. IDs, codes and counts only; tune items listed, "
                 "holdout items counted. Rates are dev, Wilson 95% on output counts, not clustered by utility.",
        "label": "dev",
        "sources": dict(sources),
        "outputs_scored": len(rows),
        "wrong": stats.rate(n, len(rows)),
        "by_config": by_config,
        "by_primary": {c: stats.rate(primary[c], n) for c in reasons.CODES if primary[c]},
        "codes_any": {c: stats.rate(codes_any[c], n) for c in reasons.CODES if codes_any[c]},
        "by_primary_model": _nested(wrong, lambda r: r["primary"], lambda r: r["model"] or "none"),
        "by_primary_config": _nested(wrong, lambda r: r["primary"], lambda r: r["config"]),
        "by_primary_layers": _nested(wrong, lambda r: r["primary"], _sig),
        "layers_fired": {x: stats.rate(fired[x], n) for x in LAYERS},
        "no_layer_fired": stats.rate(sum(not r["layers"] for r in wrong), n),
        "families": dict(sorted(Counter(f for r in wrong for f in r["families"]).items())),
        "basis": dict(sorted(Counter(r["basis"] for r in wrong).items())),
        "items": [{k: r[k] for k in ITEM_KEYS} for r in sorted(tune, key=lambda r: (r["label"], r["config"]))],
        "holdout_withheld": withheld,
        "model_read_queue": model_read_queue(tune),
    }
