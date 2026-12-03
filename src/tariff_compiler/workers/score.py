"""$0 scoring of a workers run: each instance replayed from the response cache by the code that ran it
(``instance.run_instance`` with ``CacheTransports``: nothing sent, a request the run never made is a counted miss),
its output scored by the existing scorer (``devrun.score.score_one``), bills from PySAM.

Per instance (``rows``): the outcome (decision, reason, Locate's reason and pages, the reviews), whether the replay
took the run's path (decision, reason and transitions equal to the saved record's), the output's status and its
pinned score fields, and the three signals of ``plans.RULES['signals']``: ``S`` (hard fail, V2 failures, V5 flag),
``C`` (the critic alone: kept findings, then 10 minus the overall score, on the final output; [1, 10] when the critic
did not review it, skipped or ended without a review) and ``SC`` (S then C). Also each worker's tokens and
list-price $ (cached calls counted) and, when the critic's findings started a repair, the status of the output before
it.

``summarize``: correct at full coverage and hard fails (Wilson 95% on the instance count, dev), per signal the wrong
and right outputs it flags and its AUROC (runnable outputs: correct or incorrect) and its accuracy at 80% coverage,
tokens and $ per instance per worker, how the routes went; ``critic_fix``: the first tune instance, in plan order,
where the critic's findings started a repair and the output went from not correct to correct (its transitions and
calls: ids, codes and numbers only). The holdout gets counts only (``holdout_totals``).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from tariff_compiler import holdout
from tariff_compiler.agent.score import Context, grade
from tariff_compiler.devrun.m4score import selective
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.runs import stats
from tariff_compiler.runs.preflight import GROUPS, group_of
from tariff_compiler.workers.instance import CacheTransports, InstanceRun, Material, Settings, run_instance

SIGNALS = ("S", "C", "SC")
WORKERS = ("locate", "compile", "critic")
NOT_REVIEWED = [1, 10]
TARGET_COVERAGE = 0.80


def reviewed(review: Mapping[str, Any] | None) -> bool:
    """Whether the critic reviewed the output: a review record exists and the critic ended with a review (a run that
    stopped on a limit or without its end tool, ``critic_failed:<end>``, reviewed nothing, as a skipped one)."""
    return review is not None and not str(review["reason"]).startswith("critic_failed")


def critic_signal(review: Mapping[str, Any] | None) -> list[int]:
    """C on one output: [kept findings, 10 - score] (an absent score counts 10); [1, 10] when not reviewed."""
    if review is None or not reviewed(review):
        return list(NOT_REVIEWED)
    score = review.get("score")
    return [int(review["kept"]), 10 if score is None else 10 - int(score)]


def flagged(signal: str, value: Sequence[float]) -> bool:
    """S flags any nonzero part; C a kept finding (or no review); SC either."""
    if signal == "S":
        return any(float(x) > 0 for x in value)
    if signal == "C":
        return float(value[0]) > 0
    return any(float(x) > 0 for x in value[:3]) or float(value[3]) > 0


def _replay_matches(saved: Mapping[str, Any], o: Mapping[str, Any]) -> bool:
    return all(saved.get(k) == o.get(k) for k in ("decision", "reason", "transitions"))


def _usage(outcome: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    out = {w: {"prompt_tokens": 0, "completion_tokens": 0, "usd": 0.0} for w in WORKERS}
    for a in outcome["attempts"]:
        u = out[a["kind"]]
        u["prompt_tokens"] += a["prompt_tokens"]
        u["completion_tokens"] += a["completion_tokens"]
        u["usd"] = round(u["usd"] + a["usd"], 9)
    return out


@dataclass(frozen=True)
class Replay:
    """How to replay one instance: its settings and material, the bill engine's ``bills``."""

    settings_for: Callable[[Mapping[str, Any]], Settings]  # plan instance entry -> its settings
    material_for: Callable[[Mapping[str, Any]], Material]
    bills: Any


def _ids(inst: Mapping[str, Any]) -> dict[str, Any]:
    return {"label": inst["label"], "eiaid": inst["eiaid"], "complexity": inst["complexity"], "group": group_of(inst)}


def row(inst: Mapping[str, Any], saved: Mapping[str, Any], c: Context, rp: Replay, cache: ResponseCache
        ) -> dict[str, Any]:
    """One instance replayed and scored (``status`` ``gt_unavailable`` when its answer key gives no program)."""
    g = grade(c, inst)
    base = _ids(inst) | {"model": saved["model"]}
    if g.gt is None:
        return base | {"status": "gt_unavailable", "reason": g.reason}
    t = CacheTransports(cache, saved["model"])
    r: InstanceRun = run_instance(rp.settings_for(inst), rp.material_for(inst), t, rp.bills)
    o = r.outcome.as_dict()
    score = g.score(c, r.outcome.best_attempt).to_json()
    s = [float(x) for x in score.get("S", [1, 0, 0])]
    review = r.critique_of(r.outcome.best_attempt)
    cv = critic_signal(review)
    repaired = any(tr["reason"] == "critic_feedback" for tr in o["transitions"])
    before = g.score(c, r.compiler.compiles[0]).to_json()["status"] \
        if repaired and r.compiler.compiles and r.compiler.compiles[0].status == "ok" else None
    return base | score | {
        "decision": o["decision"], "decision_reason": o["reason"], "located": o.get("located"),
        "critiques": o.get("critiques", []), "reviewed": reviewed(review), "repaired": repaired,
        "status_before_repair": before, "S": s, "C": cv, "SC": [*s, *cv], "by_worker": _usage(o),
        "replay_matches": _replay_matches(saved["outcome"], o), "cache_misses": t.misses}


def rows(plan: Mapping[str, Any], records: Iterable[Mapping[str, Any]], c: Context, rp: Replay, cache: ResponseCache
         ) -> list[dict[str, Any]]:
    """One row per plan instance, in plan order (``not_run`` for an instance the run has no record of)."""
    recs = {r["label"]: r for r in records}
    out = []
    for inst in plan["instances"]:
        saved = recs.get(inst["label"])
        out.append(_ids(inst) | {"model": plan["calls_per_instance"][0]["model"], "status": "not_run"}
                   if saved is None else row(inst, saved, c, rp, cache))
    return out


# --- summaries ------------------------------------------------------------------------------------------------------

SCORED = ("correct", "incorrect", "compile_failed")  # an output's status once scored (not run: not scored)


def _scored(rs: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [r for r in rs if r["status"] in SCORED]


def separation(rs: Sequence[Mapping[str, Any]], signal: str) -> dict[str, Any]:
    """Wrong and right runnable outputs the signal flags (Wilson 95%), its AUROC with the counts, and its accuracy at
    80% coverage over every scored output."""
    run = [r for r in rs if r["status"] in ("correct", "incorrect")]
    wrong = [r for r in run if r["status"] == "incorrect"]
    right = [r for r in run if r["status"] == "correct"]
    keys: list[Any] = [tuple(r[signal]) for r in run]  # lexicographic, as the loop runs' scores
    a = stats.auroc(keys, [r["status"] == "incorrect" for r in run])
    every: list[Any] = list(rs)
    field: Any = signal  # the loop runs' selective rule, on this signal's field
    return {"wrong_flagged": stats.rate(sum(flagged(signal, r[signal]) for r in wrong), len(wrong)),
            "right_flagged": stats.rate(sum(flagged(signal, r[signal]) for r in right), len(right)),
            "auroc": None if a is None else round(a, 4), "auroc_items": len(run), "auroc_errors": len(wrong),
            "selective_at_80": selective(every, field, TARGET_COVERAGE)}


def _per(rs: Sequence[Mapping[str, Any]], worker: str, key: str) -> float:
    return round(sum(float(r["by_worker"][worker][key]) for r in rs) / len(rs), 9 if key == "usd" else 1)


def by_length(rs: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    scored = _scored(rs)
    out: dict[str, dict[str, Any]] = {}
    for g in GROUPS:
        sub = [r for r in scored if g in ("all", r["group"])]
        if not sub:
            continue
        n = len(sub)
        out[g] = {"n": n, "correct_at_full_coverage": stats.rate(sum(r["status"] == "correct" for r in sub), n),
                  "hard_fail": stats.rate(sum(bool(r["hard_fail"]) for r in sub), n),
                  "accepted": stats.rate(sum(r["decision"] == "accept" for r in sub), n),
                  "correct_of_accepted": stats.rate(sum(r["decision"] == "accept" and r["status"] == "correct"
                                                        for r in sub), sum(r["decision"] == "accept" for r in sub)),
                  "signals": {s: separation(sub, s) for s in SIGNALS},
                  "per_worker": {w: {k: _per(sub, w, k) for k in ("prompt_tokens", "completion_tokens", "usd")}
                                 for w in WORKERS},
                  "usd_per_instance": round(sum(_per(sub, w, "usd") for w in WORKERS), 9)}
    return out


def routes(rs: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    scored = _scored(rs)
    return {"decisions": dict(sorted(Counter(f"{r['decision']}:{r['decision_reason']}" for r in scored).items())),
            "located": dict(sorted(Counter((r.get("located") or {}).get("reason", "none") for r in scored).items())),
            "critic_reasons": dict(sorted(Counter(c["reason"] for r in scored for c in r["critiques"]).items())),
            "findings_kept": sum(c["kept"] for r in scored for c in r["critiques"]),
            "findings_dropped": sum(c["dropped"] for r in scored for c in r["critiques"]),
            "findings_dropped_by": dict(sorted(sum((Counter(c["dropped_by"]) for r in scored for c in r["critiques"]),
                                                   Counter()).items())),
            "repaired": sum(bool(r["repaired"]) for r in scored),
            "repair_before_after": dict(sorted(Counter(f"{r['status_before_repair']}->{r['status']}"
                                                       for r in scored if r["repaired"]).items())),
            "replay_mismatches": sum(not r["replay_matches"] for r in scored),
            "cache_misses": sum(int(r["cache_misses"]) for r in scored)}


def critic_fix(rs: Iterable[Mapping[str, Any]], records: Iterable[Mapping[str, Any]], lock: holdout.Lock
               ) -> dict[str, Any] | None:
    """The first tune instance, in plan order, where the critic's findings started a repair and the output went from
    not correct to correct: its transitions and calls (ids, codes and numbers only)."""
    recs = {r["label"]: r for r in records}
    tune, _ = lock.tune_only([r for r in rs if r.get("repaired")], lambda r: r["eiaid"])
    for r in tune:
        if r["status"] == "correct" and r["status_before_repair"] != "correct":
            o = recs[r["label"]]["outcome"]
            return {"label": r["label"], "model": r["model"], "before": r["status_before_repair"],
                    "after": r["status"], "transitions": o["transitions"], "critiques": o.get("critiques", []),
                    "calls": [{k: a[k] for k in ("kind", "status", "cached", "prompt_tokens", "completion_tokens",
                                                 "usd")} for a in o["attempts"]]}
    return None


def holdout_totals(rs: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts only: no rate, no interval, no label."""
    scored = _scored(rs)
    return {"n": len(scored), "correct": sum(r["status"] == "correct" for r in scored),
            "hard_fail": sum(bool(r["hard_fail"]) for r in scored),
            "accepted": sum(r["decision"] == "accept" for r in scored),
            "correct_of_accepted": sum(r["decision"] == "accept" and r["status"] == "correct" for r in scored),
            "repaired": sum(bool(r["repaired"]) for r in scored),
            "usd": round(sum(float(r["by_worker"][w]["usd"]) for r in scored for w in WORKERS), 6)}


def summarize(plan: Mapping[str, Any], rs: list[dict[str, Any]], records: list[dict[str, Any]], lock: holdout.Lock
              ) -> dict[str, Any]:
    if plan["kind"] == "holdout":
        return {"holdout_totals": holdout_totals(rs), "replay_mismatches": routes(rs)["replay_mismatches"]}
    scored = _scored(rs)
    return {"by_length": by_length(rs), "routes": routes(rs), "critic_fix": critic_fix(rs, records, lock),
            "scored_labels": sorted(r["label"] for r in scored),
            "correct_labels": sorted(r["label"] for r in scored if r["status"] == "correct"),
            "not_run": sum(r["status"] == "not_run" for r in rs),
            "gt_unavailable": sum(r["status"] == "gt_unavailable" for r in rs)}
