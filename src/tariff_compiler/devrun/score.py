"""$0 scorer of the single-call baselines dev run: replies come from the response cache, bills from PySAM.

Per (instance, model, baseline) the output is the baseline's final attempt (``compiler.baselines.final_attempt``):
``verify.checks.check`` (parse -> V0 (schema), V1 (invariants), P + canonicalize, V2 (provenance, against the
document's pages)) -> ``contract.score`` against the GT program (the scoring contract) -> V5 (plausibility).

* GT side: the record through the importer -> IR -> P -> canonicalize, the same path the candidate
  takes. ``gt_legs_identical`` records whether it equals the raw URDB leg (the round-trip test says it must).
* ``status``: ``correct`` / ``incorrect`` (a runnable candidate with a scoring-contract verdict) or ``compile_failed``
  (no reply, a format or V0 failure, a program P or canonicalization refuses, or an engine error). Full coverage:
  everything but ``correct`` counts as wrong.
* ``hard_fail`` (the hard-fail rate): not runnable, or a V0 or V1 failure (so not clean).
* The verifier score without V4 (the loop runs add it): ``S = (hard_fail, V2 failures, V5 flag)``.
* ``by_length`` (what ``utc dev-score --plan`` adds to every further plan's score): per length group
  (``runs.preflight.GROUPS``) and model, B2's correct at full coverage and hard fails (Wilson 95% on the instance
  count), and per instance the prompt and completion tokens the provider reported over all attempts and their cost at
  list price (cached calls counted, so a call an earlier run already paid for costs what it cost then).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NotRequired, TypedDict

from tariff_compiler.compiler.baselines import BASELINES, Attempt, final_attempt
from tariff_compiler.devrun.run import SavedB2Job
from tariff_compiler.engine.canon import NotScorable, canonicalize
from tariff_compiler.engine.contract import ProbeContext, Profile, Verdict, score
from tariff_compiler.engine.engine import BillEngine, EngineError
from tariff_compiler.ir.importer import ImportFailed
from tariff_compiler.ir.model import Meta
from tariff_compiler.ir.project import ProjectionError
from tariff_compiler.ir.roundtrip import ir_leg
from tariff_compiler.llm.models import price_for
from tariff_compiler.runs import stats
from tariff_compiler.runs.preflight import GROUPS, Instance, group_of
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
    S: NotRequired[list[float]]  # the verifier score (here without V4; the loop rows add it)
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
    verdict: Verdict | None  # the scoring contract against the GT program; None unless the candidate ran in the engine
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
        """Not runnable (``compile_failed``), or a V0 or V1 failure (so not clean; counted in the hard-fail rate)."""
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
                "S": [int(self.hard_fail), self.v2_failures, int(self.v5_flag)]}  # the verifier score without V4
        if c.verdict is not None:
            row |= {"bill_immaterial": c.verdict.bill_immaterial, "disagreement_vs_gt": round(c.verdict.disagreement, 3)}
        return row


def score_one(attempt: Attempt | None, *, gt: dict[str, Any], ctx: ProbeContext, pages: list[str], meta: Meta | None,
              engine: BillEngine, eia_price: float | None) -> Score:
    if attempt is None:
        return Score("compile_failed", "no_output")
    checked = check(attempt.content, attempt.finish_reason, meta, pages)
    parsed, res, runnable = checked.parsed, checked.v2, checked.runnable
    if runnable is None:  # V0 failed: nothing after it ran
        return Score("compile_failed", f"parse:{parsed.reason}")
    assert res is not None  # pages were given
    cand = checked.canon
    status: ScoreStatus = "compile_failed"
    verdict = None
    match runnable:
        case ProjectionError() as refused:
            reason = f"unscorable:projection:{refused.reason}"
        case NotScorable() as refused:
            reason = f"unscorable:{refused.reason}"
        case _:  # the canonical program
            try:
                verdict = score(engine, gt, runnable, ctx)
            except EngineError as e:
                reason, cand = f"engine_error:{e.reason}", None
            else:
                status, reason = "correct" if verdict.correct else "incorrect", "ok"
    return Score(status, reason, Checks(codes(parsed.v1), res, v5(engine, cand, ctx, eia_price), verdict,
                                        checked.canon))


@dataclass(frozen=True)
class Scored:
    """One baseline's final attempt on one (instance, model, sample), scored against the GT program."""

    inst: Instance
    model: str
    baseline: str
    attempts: list[Attempt]  # every attempt of the job; B1 is scored on the first
    score: Score
    gt_identical: bool  # the GT program equals the raw URDB leg
    probes: ProbeContext  # the instance's panel and probes, which cross-model agreement compares on


@dataclass(frozen=True)
class GtUnavailable:
    """An (instance, model, baseline) left unscored because the instance's GT program could not be built."""

    inst: Instance
    model: str
    baseline: str
    reason: str


def scores(plan: Mapping[str, Any], records: list[dict[str, Any]], *, gt_for: Callable[[str], dict[str, Any]],
           pages_for: Callable[[str], list[str]], panel_for: Callable[[str], list[Profile]], engine: BillEngine,
           meta_for: Callable[[str], Meta | None], eia_price_for: Callable[[Any, str], float | None],
           baselines: Sequence[str] = BASELINES) -> Iterator[Scored | GtUnavailable]:
    """Each (instance, call, baseline) of the plan scored, in plan order: the one scoring loop every baselines
    summary reads, so they all score an output the same way. The plan's instances and calls and the records are
    parsed once, here; the calls are read as (model, sample) pairs."""
    replies = {(j.label, j.model, j.sample_index): j.attempts for j in map(SavedB2Job.from_json, records)}
    calls = [(c["model"], c["sample_index"]) for c in plan["calls_per_instance"]]
    for inst in map(Instance.from_json, plan["instances"]):
        record = gt_for(inst.label)
        try:
            gt = ir_leg(record)
        except (ImportFailed, ProjectionError, NotScorable) as e:
            reason = f"gt:{getattr(e, 'reason', type(e).__name__)}"
            for model, _ in calls:
                for b in baselines:
                    yield GtUnavailable(inst, model, b, reason)
            continue
        gt_identical = gt == canonicalize(record)
        ctx = ProbeContext.build(panel_for(record["sector"]), record)
        pages = pages_for(inst.doc_sha256)
        eia = eia_price_for(inst.eiaid, record["sector"])
        for model, sample in calls:
            attempts = replies.get((inst.label, model, sample), [])
            for b in baselines:
                scored = score_one(final_attempt(attempts, b), gt=gt, ctx=ctx, pages=pages, meta=meta_for(inst.label),
                                   engine=engine, eia_price=eia)
                yield Scored(inst, model, b, attempts, scored, gt_identical, ctx)


def score_dev(plan: Mapping[str, Any], records: list[dict[str, Any]], *, gt_for: Callable[[str], dict[str, Any]],
              pages_for: Callable[[str], list[str]], panel_for: Callable[[str], list[Profile]], engine: BillEngine,
              meta_for: Callable[[str], Meta | None], eia_price_for: Callable[[Any, str], float | None]) -> list[ScoreRow]:
    """One row per (instance, model, baseline), from ``scores``."""
    rows: list[ScoreRow] = []
    for s in scores(plan, records, gt_for=gt_for, pages_for=pages_for, panel_for=panel_for, engine=engine,
                    meta_for=meta_for, eia_price_for=eia_price_for):
        ids: RowIds = {"label": s.inst.label, "eiaid": s.inst.eiaid, "complexity": s.inst.complexity}
        if isinstance(s, GtUnavailable):
            rows.append(GtUnavailableRow(**ids, model=s.model, baseline=s.baseline, status="gt_unavailable",
                                         reason=s.reason))
            continue
        b1 = s.baseline == "B1"
        rows.append(ScoredRow(**ids, model=s.model, baseline=s.baseline, gt_legs_identical=s.gt_identical,
                              attempts=1 if b1 else len(s.attempts),
                              attempt_status=[x.status for x in (s.attempts[:1] if b1 else s.attempts)],
                              **s.score.to_json()))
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
        "note": "Wilson 95% on the item count, not clustered by utility (dev, descriptive). V4 comes with the loop "
                "runs; S here is (hard_fail, V2 failures, V5 flag). Two models only.",
    }
    if records is not None:
        cost: dict[str, float] = {}
        for job in map(SavedB2Job.from_json, records):
            for a in job.attempts:
                cost[job.model] = cost.get(job.model, 0) + (a.charged_usd or 0.0)
        out["charged_usd"] = {m: round(v, 6) for m, v in sorted(cost.items())} | {"total": round(sum(cost.values()), 6)}
    return out


def length_row(model: str, n: int, correct: int, hard: int, tokens: tuple[int, int]) -> dict[str, Any]:
    """One arm's row from its counts and its (prompt, completion) token totals."""
    prompt, completion = tokens
    return {"n": n, "correct_at_full_coverage": stats.rate(correct, n), "hard_fail": stats.rate(hard, n),
            "prompt_tokens_per_instance": round(prompt / n, 1),
            "completion_tokens_per_instance": round(completion / n, 1),
            "usd_per_instance": round(price_for(model).usage_usd(prompt, completion) / n, 6)}


def by_length(plan: Mapping[str, Any], rows: Iterable[Mapping[str, Any]], records: Iterable[Mapping[str, Any]]
              ) -> dict[str, dict[str, Any]]:
    """Per length group and model (only those the run's ``plan`` calls), from its B2 score rows and its call records;
    an instance whose answer key gives no program (``gt_unavailable``) is left out of every count."""
    group = {i["label"]: group_of(i) for i in plan["instances"]}
    models = [c["model"] for c in plan["calls_per_instance"]]
    scored = {(r["label"], r["model"]): r for r in rows if r["baseline"] == "B2" and r["status"] != "gt_unavailable"}
    tokens: dict[tuple[str, str], tuple[int, int]] = {}
    for job in map(SavedB2Job.from_json, records):
        ok = [a for a in job.attempts if a.status == "ok"]
        tokens[job.label, job.model] = (sum(a.prompt_tokens for a in ok), sum(a.completion_tokens for a in ok))
    out: dict[str, dict[str, Any]] = defaultdict(dict)
    for g in GROUPS:
        for m in models:
            keys = [(lab, m) for lab, gg in group.items() if g in ("all", gg) and (lab, m) in scored]
            if not keys:
                continue
            used = (sum(tokens.get(k, (0, 0))[0] for k in keys), sum(tokens.get(k, (0, 0))[1] for k in keys))
            out[g][m] = length_row(m, len(keys), sum(scored[k]["status"] == "correct" for k in keys),
                                   sum(bool(scored[k]["hard_fail"]) for k in keys), used)
    return dict(out)


COUNT_WORDS = {1: "One", 2: "Two", 3: "Three"}


def models_only(table: Mapping[str, Any]) -> str:
    """How many models the page's table holds, counted from its ``baseline|model`` keys (a plan's shrink rule can
    leave fewer than it named)."""
    n = len({key.split("|")[1] for key in table})
    return f"{COUNT_WORDS.get(n, str(n))} model{'s' if n != 1 else ''} only."


def render(summary: dict[str, Any], run: dict[str, Any]) -> str:
    lines = [
        "# Single-call baselines dev run: B1 and B2 on dev GT-R (generated by `utc dev-score`, $0)",
        "",
        f"Run: commit `{run.get('commit')}`, marker status `{run.get('status')}`, plan sha256 `{run.get('plan_sha256')}`. "
        f"Instances {summary['instances']} in {summary['utilities']} utilities. GT through importer -> IR -> P "
        f"(identical to the raw leg for {summary['gt_legs_identical']} of {summary['rows']} rows).",
        "",
        "Correct at full coverage: everything but a correct verdict counts as wrong. Rates are Wilson 95% "
        f"on the item count, dev only, not clustered by utility. {models_only(summary['table'])}",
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
