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
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, NotRequired, TypedDict

from tariff_compiler.compiler.baselines import Attempt, final_attempt
from tariff_compiler.devrun.plan import BASELINES
from tariff_compiler.devrun.run import SavedB2Job
from tariff_compiler.engine.canon import NotScorable, canonicalize
from tariff_compiler.engine.contract import ProbeContext, Profile, Verdict, score
from tariff_compiler.engine.engine import BillEngine, EngineError
from tariff_compiler.ir.importer import ImportFailed
from tariff_compiler.ir.model import Meta
from tariff_compiler.ir.project import ProjectionError
from tariff_compiler.ir.roundtrip import ir_leg
from tariff_compiler.runs import stats
from tariff_compiler.runs.preflight import Instance
from tariff_compiler.runs.stats import pct
from tariff_compiler.verify.checks import check
from tariff_compiler.verify.v1 import codes
from tariff_compiler.verify.v2 import V2Result
from tariff_compiler.verify.v5 import V5Result, v5

ScoreStatus = Literal["correct", "incorrect", "compile_failed"]


class ScoreFields(TypedDict):
    """The scoring fields of a row (``Score.to_json``): the checks' fields only when the reply passed V0, the
    verdict's only when the candidate ran in the engine."""

    status: ScoreStatus
    hard_fail: bool
    v0_ok: bool
    reason: str
    v1: NotRequired[dict[str, int]]  # V1 finding codes and counts
    v2: NotRequired[dict[str, Any]]  # ``V2Result.as_dict``
    v5: NotRequired[dict[str, Any]]  # ``V5Result.as_dict``
    S: NotRequired[list[float]]  # the verifier score of spec §10.2 (here without V4; the M4 rows add it)
    bill_immaterial: NotRequired[bool]
    disagreement_vs_gt: NotRequired[float]


class RowIds(TypedDict):
    """The instance IDs every score row starts with."""

    label: str
    eiaid: int
    complexity: str


class _BaselineKeys(RowIds):
    model: str
    baseline: str


class GtUnavailableRow(_BaselineKeys):
    """A baselines-run row whose GT program could not be built: nothing was scored."""

    status: Literal["gt_unavailable"]
    reason: str


class ScoredRow(_BaselineKeys, ScoreFields):
    """A baselines-run row with a score: the baseline's final attempt against the GT program."""

    gt_legs_identical: bool
    attempts: int  # B1: 1; B2: the attempts its job made
    attempt_status: list[str]


ScoreRow = ScoredRow | GtUnavailableRow  # a row of ``score_dev`` as ``items.jsonl`` holds it


# contraction/rename_map.json is append-only and maps this module's old ``_attempt`` here; the gate requires the name
# to stay bound. The reader itself is ``Attempt.from_json``, beside the writer ``Attempt.as_dict``.
parse_attempt = Attempt.from_json


@dataclass(frozen=True)
class Checks:
    """What the checks found on a reply that passed V0."""

    v1: dict[str, int]  # V1 finding codes and counts
    v2: V2Result
    v5: V5Result
    verdict: Verdict | None  # §13.0 against the GT program; None unless the candidate ran in the engine
    canon: dict[str, Any] | None  # the runnable canonical program (before the engine ran it), else None


@dataclass(frozen=True)
class Score:
    """One reply scored against the GT program (``score_one``). ``checks`` is None when there was no reply or V0
    failed. ``to_json`` gives the scoring fields of a score row."""

    status: ScoreStatus
    reason: str
    checks: Checks | None = None

    @property
    def hard_fail(self) -> bool:
        """Not runnable (``compile_failed``), or a V0 or V1 failure (spec §8.1 "clean", §10.3 hard-fail rate)."""
        return self.status == "compile_failed" or (self.checks is not None and bool(self.checks.v1))

    @property
    def v2_failures(self) -> int:
        return 0 if self.checks is None else self.checks.v2.failures

    @property
    def v5_flag(self) -> bool:
        return self.checks is not None and self.checks.v5.flag

    @property
    def canon(self) -> dict[str, Any] | None:
        """The reply's runnable canonical program (what V4 compares), or None. Not part of the row."""
        return None if self.checks is None else self.checks.canon

    def to_json(self) -> ScoreFields:
        row: ScoreFields = {"status": self.status, "hard_fail": self.hard_fail, "v0_ok": self.checks is not None,
                            "reason": self.reason}
        c = self.checks
        if c is None:
            return row
        row |= {"v1": c.v1, "v2": c.v2.as_dict(), "v5": c.v5.as_dict(),
                "S": [int(self.hard_fail), self.v2_failures, int(self.v5_flag)]}  # spec §10.2 without V4
        if c.verdict is not None:
            row |= {"bill_immaterial": c.verdict.bill_immaterial, "disagreement_vs_gt": round(c.verdict.disagreement, 3)}
        return row


def score_one(attempt: Attempt | None, *, gt: dict[str, Any], ctx: ProbeContext, pages: list[str], meta: Meta | None,
              engine: BillEngine, eia_price: float | None) -> Score:
    if attempt is None:
        return Score("compile_failed", "no_output")
    checked = check(attempt.content, attempt.finish_reason, meta, pages)
    parsed, res = checked.parsed, checked.v2
    if res is None:  # V0 failed (V2 runs on every program that parses)
        return Score("compile_failed", f"parse:{parsed.reason}")
    cand, unrunnable = checked.canon, checked.unrunnable
    status: ScoreStatus = "compile_failed"
    verdict = None
    if isinstance(unrunnable, ProjectionError):
        reason = f"unscorable:projection:{unrunnable.reason}"
    elif unrunnable is not None:
        reason = f"unscorable:{unrunnable.reason}"
    else:
        assert cand is not None  # runnable: check sets exactly one of canon and unrunnable
        try:
            verdict = score(engine, gt, cand, ctx)
        except EngineError as e:
            reason, cand = f"engine_error:{e.reason}", None
        else:
            status, reason = "correct" if verdict.correct else "incorrect", "ok"
    return Score(status, reason, Checks(codes(parsed.v1), res, v5(engine, cand, ctx, eia_price), verdict,
                                        checked.canon))


def score_dev(plan: Mapping[str, Any], records: list[dict[str, Any]], *, gt_for: Callable[[str], dict[str, Any]],
              pages_for: Callable[[str], list[str]], panel_for: Callable[[str], list[Profile]], engine: BillEngine,
              meta_for: Callable[[str], Meta | None], eia_price_for: Callable[[Any, str], float | None]) -> list[ScoreRow]:
    """One row per (instance, model, baseline). The plan's instances and calls and the records are parsed once, here.
    The calls are read as (model, sample) pairs: a scorer needs no more of them."""
    replies = {(j.label, j.model, j.sample_index): j.attempts for j in map(SavedB2Job.from_json, records)}
    calls = [(c["model"], c["sample_index"]) for c in plan["calls_per_instance"]]
    rows: list[ScoreRow] = []
    for inst in map(Instance.from_json, plan["instances"]):
        record = gt_for(inst.label)
        ids: RowIds = {"label": inst.label, "eiaid": inst.eiaid, "complexity": inst.complexity}
        try:
            gt = ir_leg(record)
        except (ImportFailed, ProjectionError, NotScorable) as e:
            for model, _ in calls:
                for b in BASELINES:
                    rows.append(GtUnavailableRow(**ids, model=model, baseline=b, status="gt_unavailable",
                                                 reason=f"gt:{getattr(e, 'reason', type(e).__name__)}"))
            continue
        gt_identical = gt == canonicalize(record)
        ctx = ProbeContext.build(panel_for(record["sector"]), record)
        pages = pages_for(inst.doc_sha256)
        eia = eia_price_for(inst.eiaid, record["sector"])
        for model, sample in calls:
            attempts = replies.get((inst.label, model, sample), [])
            for b in BASELINES:
                made = attempts[:1] if b == "B1" else attempts
                scored = score_one(final_attempt(attempts, b), gt=gt, ctx=ctx, pages=pages, meta=meta_for(inst.label),
                                   engine=engine, eia_price=eia)
                rows.append(ScoredRow(**ids, model=model, baseline=b, gt_legs_identical=gt_identical,
                                      attempts=1 if b == "B1" else len(attempts),
                                      attempt_status=[x.status for x in made], **scored.to_json()))
    return rows


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def summarize(rows: list[ScoreRow], records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    groups: dict[str, list[ScoreRow]] = defaultdict(list)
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
        cost: dict[str, float] = {}
        for job in map(SavedB2Job.from_json, records):
            for a in job.attempts:
                cost[job.model] = cost.get(job.model, 0) + (a.charged_usd or 0.0)
        out["charged_usd"] = {m: round(v, 6) for m, v in sorted(cost.items())} | {"total": round(sum(cost.values()), 6)}
    return out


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
        lines.append(f"| {b} | {m} | {t['n']} | {pct(t['correct_at_full_coverage'])} | {pct(t['hard_fail'])} | "
                     f"{pct(t['v0_fail'])} | {pct(t['v1_fail_of_v0_ok'])} | {pct(t['v2_any_failure_of_v0_ok'])} | "
                     f"{pct(t['v2_failure_share_of_numbers'])} | {pct(t['v5_flag_of_measured'])} | {t['v5_abstain']} |")
    lines += ["", "Reason codes per group:", ""]
    for g, t in summary["table"].items():
        lines.append(f"- `{g}`: {t['reasons']}; V1 {t['v1_codes']}; V2 {t['v2_codes']}; attempts {t['attempts']}")
    if "charged_usd" in summary:
        lines += ["", f"Charged (from the run records): {summary['charged_usd']}"]
    return "\n".join(lines) + "\n"
