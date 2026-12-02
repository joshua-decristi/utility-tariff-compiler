"""$0 scorer of the M3 dev run: replies come from the response cache, bills from PySAM.

Per (instance, model, baseline) the output is the baseline's final attempt (``compiler.baselines.final_attempt``):
``verify.checks.check`` (parse -> V0 (schema), V1 (invariants), P + canonicalize, V2 (provenance, against the
document's pages)) -> ``contract.score`` against the GT program (§13.0) -> V5 (plausibility).

* GT side: the record through the importer -> IR -> P -> canonicalize (spec §7.3), the same path the candidate
  takes. ``gt_legs_identical`` records whether it equals the raw URDB leg (the round-trip test says it must).
* ``status``: ``correct`` / ``incorrect`` (a runnable candidate with a §13.0 verdict) or ``compile_failed`` (no reply,
  a format or V0 failure, a program P or canonicalization refuses, or an engine error). Full coverage: everything
  but ``correct`` counts as wrong (spec §13.0).
* ``hard_fail`` (spec §10.3 "hard-fail rate"): not runnable, or a V0 or V1 failure (spec §8.1 "clean").
* The verifier score of spec §10.2 without V4 (M4): ``S = (hard_fail, V2 failures, V5 flag)``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from typing import Any

from tariff_compiler.compiler.baselines import Attempt, final_attempt
from tariff_compiler.devrun.plan import BASELINES
from tariff_compiler.engine.canon import NotScorable, canonicalize
from tariff_compiler.engine.contract import ProbeContext, Profile, score
from tariff_compiler.engine.engine import BillEngine, EngineError
from tariff_compiler.ir.importer import ImportFailed
from tariff_compiler.ir.project import ProjectionError
from tariff_compiler.ir.roundtrip import ir_leg
from tariff_compiler.spike import stats
from tariff_compiler.verify.checks import check
from tariff_compiler.verify.v1 import codes
from tariff_compiler.verify.v5 import v5


def _attempt(d: dict[str, Any]) -> Attempt:
    return Attempt(**{k: d[k] for k in Attempt.__dataclass_fields__ if k in d})


def score_one(attempt: Attempt | None, *, gt: dict[str, Any], ctx: ProbeContext, pages: list[str], meta: Any,
              engine: BillEngine, eia_price: float | None) -> dict[str, Any]:
    row: dict[str, Any] = {"status": "compile_failed", "hard_fail": True, "v0_ok": False}
    if attempt is None:
        row["reason"] = "no_output"
        return row
    checked = check(attempt.content, attempt.finish_reason, meta, pages)
    parsed, res = checked.parsed, checked.v2
    if res is None:  # V0 failed (V2 runs on every program that parses)
        row["reason"] = f"parse:{parsed.reason}"
        return row
    row |= {"v0_ok": True, "v1": codes(parsed.v1), "v2": res.as_dict()}
    cand, unrunnable = checked.canon, checked.unrunnable
    if isinstance(unrunnable, ProjectionError):
        row["reason"] = f"unscorable:projection:{unrunnable.reason}"
    elif unrunnable is not None:
        row["reason"] = f"unscorable:{unrunnable.reason}"
    else:
        assert cand is not None  # runnable: check sets exactly one of canon and unrunnable
        try:
            v = score(engine, gt, cand, ctx)
        except EngineError as e:
            row["reason"] = f"engine_error:{e.reason}"
            cand = None
        else:
            row |= {"status": "correct" if v.correct else "incorrect", "reason": "ok", "bill_immaterial": v.bill_immaterial,
                    "disagreement_vs_gt": round(v.disagreement, 3)}
    row["v5"] = v5(engine, cand, ctx, eia_price).as_dict()
    row["hard_fail"] = row["status"] == "compile_failed" or bool(parsed.v1)
    row["S"] = [int(row["hard_fail"]), row["v2"]["failures"], int(row["v5"]["status"] == "flag")]
    return row


def score_dev(plan: dict[str, Any], records: list[dict[str, Any]], *, gt_for: Callable[[str], dict[str, Any]],
              pages_for: Callable[[str], list[str]], panel_for: Callable[[str], list[Profile]], engine: BillEngine,
              meta_for: Callable[[str], Any], eia_price_for: Callable[[Any, str], float | None]) -> list[dict[str, Any]]:
    """One row per (instance, model, baseline). Rows carry IDs, codes and numbers, never document or reply text."""
    recs = {(r["label"], r["model"], r["sample_index"]): r for r in records}
    rows: list[dict[str, Any]] = []
    for inst in plan["instances"]:
        record = gt_for(inst["label"])
        base = {"label": inst["label"], "eiaid": inst["eiaid"], "complexity": inst["complexity"]}
        try:
            gt = ir_leg(record)
        except (ImportFailed, ProjectionError, NotScorable) as e:
            for call in plan["calls_per_instance"]:
                for b in BASELINES:
                    rows.append(base | {"model": call["model"], "baseline": b, "status": "gt_unavailable",
                                        "reason": f"gt:{getattr(e, 'reason', type(e).__name__)}"})
            continue
        gt_identical = gt == canonicalize(record)
        ctx = ProbeContext.build(panel_for(record["sector"]), record)
        pages = pages_for(inst["doc_sha256"])
        eia = eia_price_for(inst["eiaid"], record["sector"])
        for call in plan["calls_per_instance"]:
            rec = recs.get((inst["label"], call["model"], call["sample_index"]))
            attempts = [_attempt(a) for a in rec["attempts"]] if rec else []
            for b in BASELINES:
                a = final_attempt(attempts, b)
                row = base | {"model": call["model"], "baseline": b, "gt_legs_identical": gt_identical,
                              "attempts": 1 if b == "B1" else len(attempts),
                              "attempt_status": [x.status for x in (attempts[:1] if b == "B1" else attempts)]}
                row |= score_one(a, gt=gt, ctx=ctx, pages=pages, meta=meta_for(inst["label"]), engine=engine, eia_price=eia)
                rows.append(row)
    return rows


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def summarize(rows: list[dict[str, Any]], records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[f"{r['baseline']}|{r['model']}"].append(r)
    table = {}
    for g, rs in sorted(groups.items()):
        scored = [r for r in rs if r["status"] != "gt_unavailable"]
        v0 = [r for r in scored if r.get("v0_ok")]
        v5_rows = [r for r in v0 if r.get("v5", {}).get("status") in ("ok", "flag")]
        table[g] = {
            "n": len(scored),
            "correct_at_full_coverage": stats.rate(sum(r["status"] == "correct" for r in scored), len(scored)),
            "hard_fail": stats.rate(sum(bool(r["hard_fail"]) for r in scored), len(scored)),
            "v0_fail": stats.rate(sum(not r.get("v0_ok") for r in scored), len(scored)),
            "v1_fail_of_v0_ok": stats.rate(sum(bool(r.get("v1")) for r in v0), len(v0)),
            "v2_any_failure_of_v0_ok": stats.rate(sum(r["v2"]["failures"] > 0 for r in v0), len(v0)),
            "v2_failures_per_output": _mean([r["v2"]["failures"] for r in v0]),
            "v2_failure_share_of_numbers": stats.rate(sum(r["v2"]["failures"] for r in v0), sum(r["v2"]["numbers"] for r in v0)),
            "v5_flag_of_measured": stats.rate(sum(r["v5"]["status"] == "flag" for r in v5_rows), len(v5_rows)),
            "v5_abstain": sum(1 for r in v0 if r.get("v5", {}).get("status") == "abstain"),
            "bill_immaterial_correct": sum(bool(r.get("bill_immaterial")) for r in scored),
            "reasons": dict(sorted(Counter(r["reason"] for r in scored).items())),
            "v1_codes": dict(sorted(sum((Counter(r.get("v1", {})) for r in v0), Counter()).items())),
            "v2_codes": dict(sorted(sum((Counter(r["v2"]["codes"]) for r in v0), Counter()).items())),
            "attempts": dict(sorted(Counter(r["attempts"] for r in scored).items())),
            "gt_unavailable": len(rs) - len(scored),
        }
    out: dict[str, Any] = {
        "instances": len({r["label"] for r in rows}), "utilities": len({r["eiaid"] for r in rows}),
        "rows": len(rows), "gt_legs_identical": sum(bool(r.get("gt_legs_identical")) for r in rows),
        "table": table,
        "note": "Wilson 95% on the item count, not clustered by utility (dev, descriptive). V4 is M4; S here is "
                "(hard_fail, V2 failures, V5 flag). Two models only (hillclimb §2.3).",
    }
    if records is not None:
        cost: Counter = Counter()
        for rec in records:
            for a in rec["attempts"]:
                cost[rec["model"]] += a.get("charged_usd") or 0.0
        out["charged_usd"] = {m: round(v, 6) for m, v in sorted(cost.items())} | {"total": round(sum(cost.values()), 6)}
    return out


def _pct(rate: dict[str, Any]) -> str:
    if not rate or rate.get("n") in (0, None):
        return "—"
    lo, hi = rate["wilson95"]
    return f"{100 * rate['rate']:.1f}% ({rate['k']}/{rate['n']}; {100 * lo:.1f}–{100 * hi:.1f}%)"


def render(summary: dict[str, Any], run: dict[str, Any]) -> str:
    lines = [
        "# M3 dev run: B1 and B2 on dev GT-R (generated by `utc dev-score`, $0)",
        "",
        f"Run: commit `{run.get('commit')}`, marker status `{run.get('status')}`, plan sha256 `{run.get('plan_sha256')}`. "
        f"Instances {summary['instances']} in {summary['utilities']} utilities. GT through importer -> IR -> P "
        f"(identical to the raw leg for {summary['gt_legs_identical']} of {summary['rows']} rows).",
        "",
        "Correct at full coverage: everything but a correct verdict counts as wrong (spec §13.0). Rates are Wilson 95% "
        "on the item count, dev only, not clustered by utility. Two models only (hillclimb §2.3).",
        "",
        "| Baseline | Model | n | Correct @ full coverage | Hard-fail | V0 fail | V1 fail (V0-ok) | V2 ≥1 failure (V0-ok) "
        "| V2 failures / number | V5 flag (measured) | V5 abstain |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for g, t in summary["table"].items():
        b, m = g.split("|")
        lines.append(f"| {b} | {m} | {t['n']} | {_pct(t['correct_at_full_coverage'])} | {_pct(t['hard_fail'])} | "
                     f"{_pct(t['v0_fail'])} | {_pct(t['v1_fail_of_v0_ok'])} | {_pct(t['v2_any_failure_of_v0_ok'])} | "
                     f"{_pct(t['v2_failure_share_of_numbers'])} | {_pct(t['v5_flag_of_measured'])} | {t['v5_abstain']} |")
    lines += ["", "Reason codes per group:", ""]
    for g, t in summary["table"].items():
        lines.append(f"- `{g}`: {t['reasons']}; V1 {t['v1_codes']}; V2 {t['v2_codes']}; attempts {t['attempts']}")
    if "charged_usd" in summary:
        lines += ["", f"Charged (from the run records): {summary['charged_usd']}"]
    return "\n".join(lines) + "\n"
