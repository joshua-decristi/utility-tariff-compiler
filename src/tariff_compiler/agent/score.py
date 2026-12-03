"""$0 scoring of the agent's runs and of the baselines they are compared with: replies from the response cache, bills
from PySAM, every output scored by the existing scorer (``devrun.score.score_one``: V0, V1, runnable, V2, the scoring
contract against the answer key, V5), so an agent's program is scored like any other candidate.

* **agent** rows (``agent_rows``): per (instance, model) job, its submitted program (read back from the cache: the
  ``submit`` call of the run's last reply), or no output (compile_failed) when the run ended any other way; with the
  run's end code, steps, turns, reported tokens and list-price $ (cached replies counted).
* **single call**: the driver's retry baseline (B2, sample 0) from the existing runs' records, on the same instances.
* **self-consistency** (``sc_output``): 3 samples of B2, the output chosen by the existing behavioural-majority
  selection (``orchestrator.select``); $ and tokens summed over the samples.
* ``cost_basis``: the agent's and the single call's mean $ per instance on the instances both have, for the
  equal-spend rule.
* ``by_length``: per length group (``runs.preflight.GROUPS``) and model, correct at full coverage and hard fails
  (Wilson 95% on the instance count, dev), valid submissions, steps, tokens and $ per instance. ``holdout_totals``:
  the same as counts only, no rate.
* ``self_correction``: the first tune job, in plan order, where ``check`` found a problem (or ``bill`` returned an
  error), a later ``check`` on another program was clean, and the run submitted a valid program: its trace (ids,
  codes and numbers only).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from tariff_compiler import holdout
from tariff_compiler.agent import tools
from tariff_compiler.agent.plans import SAMPLES
from tariff_compiler.compiler.baselines import Attempt, final_attempt, list_usd
from tariff_compiler.devrun.score import Score, score_one
from tariff_compiler.engine.canon import NotScorable
from tariff_compiler.engine.contract import ProbeContext, Profile
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.ir.importer import ImportFailed
from tariff_compiler.ir.model import Meta
from tariff_compiler.ir.project import ProjectionError
from tariff_compiler.ir.roundtrip import ir_leg
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.llm.client import reply_message
from tariff_compiler.llm.models import price_for
from tariff_compiler.orchestrator.select import Candidate, Comparator, contract_verdict, select
from tariff_compiler.runs import stats
from tariff_compiler.runs.preflight import GROUPS, group_of
from tariff_compiler.verify.checks import check

Existing = Mapping[tuple[str, str, int], list[Attempt]]  # (label, model, sample) -> a saved B2 job's attempts


@dataclass(frozen=True)
class Context:
    """What scoring reads per instance: the answer key, the pages, the sector panel, the IR meta, the EIA price."""

    gt_for: Callable[[str], dict[str, Any]]
    pages_for: Callable[[str], list[str]]
    panel_for: Callable[[str], Sequence[Profile]]
    meta_for: Callable[[str], Meta | None]
    eia_price_for: Callable[[Any, str], float | None]
    engine: BillEngine
    existing: Existing = field(default_factory=dict)  # the existing single-call runs' B2 jobs, for the comparisons


@dataclass(frozen=True)
class Graded:
    """One instance's answer-key side, built once: the GT program and the probe context, or why there is none."""

    inst: Mapping[str, Any]
    gt: dict[str, Any] | None
    ctx: ProbeContext | None
    reason: str = ""

    def score(self, c: Context, attempt: Attempt | None) -> Score:
        assert self.gt is not None and self.ctx is not None
        record = c.gt_for(self.inst["label"])
        return score_one(attempt, gt=self.gt, ctx=self.ctx, pages=c.pages_for(self.inst["doc_sha256"]),
                         meta=c.meta_for(self.inst["label"]), engine=c.engine,
                         eia_price=c.eia_price_for(self.inst["eiaid"], record["sector"]))


def grade(c: Context, inst: Mapping[str, Any]) -> Graded:
    record = c.gt_for(inst["label"])
    try:
        gt = ir_leg(record)
    except (ImportFailed, ProjectionError, NotScorable) as e:
        return Graded(inst, None, None, f"gt:{getattr(e, 'reason', type(e).__name__)}")
    return Graded(inst, gt, ProbeContext.build(list(c.panel_for(record["sector"])), record))


def submitted_program(record: Mapping[str, Any], cache: ResponseCache) -> tuple[str | None, bool]:
    """(the submitted program's text, whether the cache held the reply): None unless the run ended ``submitted``."""
    o = record["outcome"]
    if o["end"] != "submitted":
        return None, True
    key = [e for e in o["trace"] if "step" not in e][-1]["cache_key"]
    hit = cache.get(key)
    if hit is None:
        return None, False
    call = next(c for c in reply_message(hit).get("tool_calls") or [] if c["function"]["name"] == "submit")
    raw = call["function"]["arguments"]  # the JSON object's text, or the object, as the loop accepted it
    return tools.program_text((json.loads(raw) if isinstance(raw, str) else raw)["program"]), True


def _ids(inst: Mapping[str, Any]) -> dict[str, Any]:
    return {"label": inst["label"], "eiaid": inst["eiaid"], "complexity": inst["complexity"], "group": group_of(inst)}


def agent_rows(plan: Mapping[str, Any], records: Iterable[Mapping[str, Any]], c: Context, cache: ResponseCache
               ) -> tuple[list[dict[str, Any]], int]:
    """One row per (instance, model) job of the plan, in plan order, and how many submitted replies the cache lacked."""
    recs = {(r["label"], r["model"]): r for r in records}
    rows, missing = [], 0
    for inst in plan["instances"]:
        g = grade(c, inst)
        for call in plan["calls_per_instance"]:
            model = call["model"]
            rec = recs.get((inst["label"], model))
            row: dict[str, Any] = _ids(inst) | {"model": model}
            if g.gt is None:
                rows.append(row | {"status": "gt_unavailable", "reason": g.reason})
                continue
            if rec is None:
                rows.append(row | {"status": "not_run"})
                continue
            program, found = submitted_program(rec, cache)
            missing += int(not found)
            o = rec["outcome"]
            attempt = None if program is None else Attempt(0, "ok", content=program, finish_reason="stop")
            rows.append(row | {k: o[k] for k in ("end", "valid", "turns", "steps", "prompt_tokens",
                                                  "completion_tokens", "usd", "charged_usd")}
                        | g.score(c, attempt).to_json())
    return rows, missing


def sc_output(samples: Sequence[list[Attempt]], model: str, meta: Meta | None, pages: list[str], cmp: Comparator
              ) -> tuple[Attempt | None, dict[str, Any]]:
    """The output of self-consistency over the samples' B2 outputs, and how it was chosen."""
    cands = []
    for s, atts in enumerate(samples):
        a = final_attempt(atts, "B2")
        checked = None if a is None else check(a.content, a.finish_reason, meta, pages)
        v2f = 0 if checked is None or checked.v2 is None else checked.v2.failures
        cands.append(Candidate(f"s{s}", model, model.split("/")[0], None if checked is None else checked.canon, v2f,
                               order=s, payload=a))
    sel = select(cands, cmp)
    chosen = sel.selected or cands[0]
    return chosen.payload, {"selected": chosen.id, "selection": sel.reason}


def usage(model: str, atts: Iterable[Attempt]) -> dict[str, Any]:
    ok = [a for a in atts if a.status == "ok"]
    return {"prompt_tokens": sum(a.prompt_tokens for a in ok),
            "completion_tokens": sum(a.completion_tokens for a in ok),
            "usd": round(sum(list_usd(price_for(model), a) for a in ok), 9)}


def baseline_rows(instances: Sequence[Mapping[str, Any]], model: str, c: Context, samples: int) -> list[dict[str, Any]]:
    """The retry baseline's rows on ``instances`` that have every sample 0..samples-1 in ``c.existing``: B2 sample 0
    (``samples`` 1) or self-consistency over the samples (3)."""
    rows = []
    for inst in instances:
        jobs = [c.existing.get((inst["label"], model, s)) for s in range(samples)]
        if any(j is None for j in jobs):
            continue
        atts = [j for j in jobs if j is not None]
        g = grade(c, inst)
        if g.gt is None or g.ctx is None:
            continue
        info: dict[str, Any] = {}
        if samples == 1:
            out = final_attempt(atts[0], "B2")
        else:
            cmp = Comparator(contract_verdict(c.engine, g.ctx))
            out, info = sc_output(atts, model, c.meta_for(inst["label"]), c.pages_for(inst["doc_sha256"]), cmp)
        rows.append(_ids(inst) | {"model": model, **info, **usage(model, (a for j in atts for a in j))}
                    | g.score(c, out).to_json())
    return rows


def _scored(rows: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [r for r in rows if r["status"] in ("correct", "incorrect", "compile_failed")]


def _per(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    return round(float(sum(r.get(key, 0) for r in rows)) / len(rows), 9 if key == "usd" else 1)


def _row(rs: Sequence[Mapping[str, Any]], counts_only: bool) -> dict[str, Any]:
    n = len(rs)
    correct, hard = sum(r["status"] == "correct" for r in rs), sum(bool(r["hard_fail"]) for r in rs)
    out: dict[str, Any] = {"n": n}
    if counts_only:
        out |= {"correct": correct, "hard_fail": hard}
    else:
        out |= {"correct_at_full_coverage": stats.rate(correct, n), "hard_fail": stats.rate(hard, n)}
    out |= {"prompt_tokens_per_instance": _per(rs, "prompt_tokens"),
            "completion_tokens_per_instance": _per(rs, "completion_tokens"), "usd_per_instance": _per(rs, "usd")}
    if "steps" in rs[0]:
        out |= {"valid_submissions": sum(bool(r.get("valid")) and r.get("end") == "submitted" for r in rs),
                "steps_per_instance": _per(rs, "steps"), "turns_per_instance": _per(rs, "turns"),
                "ends": dict(sorted(Counter(r.get("end", "") for r in rs).items()))}
    return out


def by_length(rows: Iterable[Mapping[str, Any]], *, counts_only: bool = False) -> dict[str, dict[str, Any]]:
    """Per length group and model, over the scored rows (``counts_only``: no rate or interval, for the holdout)."""
    scored = _scored(rows)
    out: dict[str, dict[str, Any]] = defaultdict(dict)
    for g in GROUPS:
        for m in dict.fromkeys(r["model"] for r in scored):
            rs = [r for r in scored if r["model"] == m and g in ("all", r["group"])]
            if rs:
                out[g][m] = _row(rs, counts_only)
    return dict(out)


def by_model(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """What the driver rule reads, per model: valid submissions, the charge, the jobs scored."""
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        if "end" not in r:
            continue
        m = out.setdefault(r["model"], {"jobs": 0, "valid": 0, "charged_usd": 0.0})
        m["jobs"] += 1
        m["valid"] += int(r["end"] == "submitted" and bool(r["valid"]))
        m["charged_usd"] = round(m["charged_usd"] + r["charged_usd"], 9)
    return dict(sorted(out.items()))


def cost_basis(agent: Iterable[Mapping[str, Any]], single: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The agent's and the single call's mean list-price $ per instance on the same instances: the scored agent rows
    whose label also has a scored single-call row (with no long single call, the short ones only), with their count by
    length group. What the equal-spend rule compares."""
    a = {r["label"]: r for r in _scored(agent)}
    s = {r["label"]: r for r in _scored(single)}
    common = sorted(a.keys() & s.keys())
    out: dict[str, Any] = {"n": len(common), **{g: sum(a[lab]["group"] == g for lab in common) for g in GROUPS
                                                if g != "all"}}
    for key, rows in (("agent_usd_per_instance", a), ("single_usd_per_instance", s)):
        out[key] = round(sum(float(rows[lab]["usd"]) for lab in common) / len(common), 9) if common else None
    return out


def self_correction(records: Iterable[Mapping[str, Any]], order: Sequence[str], lock: holdout.Lock
                    ) -> dict[str, Any] | None:
    """The first job, in ``order`` (labels), of a tune utility where check or bill made the agent correct itself."""
    rank = {lab: i for i, lab in enumerate(order)}
    tune, _ = lock.tune_only(list(records), lambda r: r.get("eiaid"))
    for r in sorted(tune, key=lambda r: (rank.get(r["label"], len(rank)), r["model"])):
        o = r["outcome"]
        if o["end"] != "submitted" or not o["valid"]:
            continue
        steps = [e for e in o["trace"] if "step" in e]
        flagged = next((i for i, e in enumerate(steps) if (e["tool"] == "check" and not e.get("clean"))
                        or (e["tool"] == "bill" and e.get("error"))), None)
        if flagged is not None and any(e["tool"] == "check" and e.get("clean")
                                       and e.get("program") != steps[flagged].get("program")
                                       for e in steps[flagged + 1:]):
            return {"label": r["label"], "model": r["model"], "end": o["end"], "trace": o["trace"]}
    return None



def summarize(plan: Mapping[str, Any], rows: list[dict[str, Any]], records: list[dict[str, Any]], c: Context,
              lock: holdout.Lock) -> dict[str, Any]:
    """An agent run's score: the holdout as totals only; a driver-choice or tune run by length, with (tune) the
    driver's single-call and self-consistency rows on the same instances, and the self-correction trace."""
    if plan["kind"] == "holdout":
        return {"holdout_totals": by_length(rows, counts_only=True), "by_model": by_model(rows)}
    scored = _scored(rows)
    out: dict[str, Any] = {"by_length": by_length(rows), "by_model": by_model(rows),
                           "scored_labels": sorted({r["label"] for r in scored}),
                           "correct_labels": sorted({r["label"] for r in scored if r["status"] == "correct"}),
                           "self_correction": self_correction(records, [i["label"] for i in plan["instances"]], lock)}
    if plan["kind"] == "tune":
        model = plan["calls_per_instance"][0]["model"]
        single = baseline_rows(plan["instances"], model, c, 1)
        out["single_call"] = by_length(single)
        out["cost_basis"] = cost_basis(rows, single)
        out["self_consistency_existing"] = by_length(baseline_rows(plan["instances"], model, c, SAMPLES))
    return out
