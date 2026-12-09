"""$0 scoring of a scoped run: each job replayed by the code that ran it (``job.run_job``) through a sender that
follows the job's saved record, its outputs scored by the existing scorer (``agent.score.Graded.score`` ->
``devrun.score.score_one``), so a scoped program is scored exactly as any candidate.

* ``RecordSender``: call i of the replay takes the record's call i. A call the record saved without a reply
  (refused, failed, not sent) comes back with that status and error, with no cache lookup; one it saved ``ok`` is
  answered from the response cache (a request the cache does not hold is a counted miss); a call past the end of the
  record comes back ``not_sent``. So a partial run replays as it ran.
* ``rows``: per plan instance, the final output's score fields, the first output's status (None when it is unknown,
  with the reason), the job's flag, list $ (cached replies counted) and the locator's $, usage, refusals, parts
  missing, retries, the planner's split, whether the job was sent or cut by the run's stop, whether the replay made
  the saved calls in order, and, for a wrong final output, its reason codes, the components that differ from the
  answer key and whether it matches a sibling's program (siblings from the group's population plan, not the run's).
* ``summarize``: by length group, correct and hard fails (Wilson 95%, dev) over the sent jobs; replay mismatches and
  cache misses; a holdout plan gets counts only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from tariff_compiler import holdout
from tariff_compiler.agent.score import Context, Graded, grade
from tariff_compiler.compiler.baselines import Attempt, CacheSender, list_usd
from tariff_compiler.devrun import reasoning_plans
from tariff_compiler.diagnosis import breakdown, reasons
from tariff_compiler.engine.canon import NotScorable
from tariff_compiler.ir.importer import ImportFailed
from tariff_compiler.ir.project import ProjectionError
from tariff_compiler.ir.roundtrip import ir_leg
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.runs import stats
from tariff_compiler.runs.preflight import GROUPS
from tariff_compiler.scoped import job, plans
from tariff_compiler.scoped.run import saved_attempts

SCORED = ("correct", "incorrect", "compile_failed")
WRONG = ("incorrect", "compile_failed")
BEYOND_RECORD = "beyond_record"
FIRST_UNKNOWN = "context_from_retried_part"


@dataclass
class RecordSender:
    """A ``compiler.baselines.Send`` that follows a saved job record's ``calls`` in order."""

    saved_calls: Sequence[Mapping[str, Any]]
    cache_sender: CacheSender
    i: int = field(default=0)

    def __call__(self, messages: list[dict[str, str]], k: int) -> Attempt:
        i, self.i = self.i, self.i + 1
        if i >= len(self.saved_calls):
            return Attempt(k, "not_sent", error=BEYOND_RECORD)
        saved = self.saved_calls[i]
        if saved["status"] != "ok":
            return Attempt(k, saved["status"], error=saved["error"])
        return self.cache_sender(messages, k)

    @property
    def misses(self) -> int:
        return self.cache_sender.misses


def call_list(calls: Iterable[Any]) -> list[tuple[str, str | None]]:
    """``(status, cache_key)`` per call, the key only for an ok call (a call with no reply has none saved)."""
    out = []
    for c in calls:
        status, key = (c["status"], c["cache_key"]) if isinstance(c, Mapping) else (c.status, c.cache_key)
        out.append((status, key if status == "ok" else None))
    return out


def replay_matches(replayed: Iterable[Attempt], saved: Iterable[Mapping[str, Any]]) -> bool:
    """The replay made the saved calls: same statuses and keys, same length, same order."""
    return call_list(replayed) == call_list(saved)


def sent_state(calls: Iterable[Mapping[str, Any]]) -> tuple[bool, bool]:
    """(sent, cut by the run's stop) of a saved job: sent when a call was answered or failed and none was cut by the
    stop (not sent, or refused by anything but the job's own cap); cut when it has both."""
    calls = list(calls)
    answered = any(c["status"] in ("ok", "failed") for c in calls)
    cut = any(c["status"] == "not_sent" or (c["status"] == "refused" and not c["error"].startswith(job.CAP_REFUSAL))
              for c in calls)
    return answered and not cut, answered and cut


def cache_sender(cache: ResponseCache) -> CacheSender:
    """The cache-only sender of a scoped run's requests: the plans' model, settings and pinned route."""
    return CacheSender(cache, plans.MODEL, plans.SETTINGS, plans.TEMPERATURE, 0,
                       route=reasoning_plans.price_of(plans.MODEL).route())


def _usage(jr: job.JobRun) -> dict[str, Any]:
    price = reasoning_plans.price_of(plans.MODEL)
    ok = [a for a in jr.calls if a.status == "ok"]
    return {"own_usd": round(sum(list_usd(price, a) for a in ok), 9), "calls": len(jr.calls),
            "prompt_tokens": sum(a.prompt_tokens for a in ok),
            "completion_tokens": sum(a.completion_tokens for a in ok),
            "reasoning_tokens": sum(a.reasoning_tokens or 0 for a in ok),
            "stopped_at_max_tokens": sum(a.finish_reason == "length" for a in ok),
            "transport_failures": sum(a.status == "failed" for a in jr.calls)}


def _scopes(jr: job.JobRun) -> dict[str, Any]:
    retries: Counter[str] = Counter(k for s in jr.subtasks if len(s.attempts) > 1 for k in s.subtask.kinds)
    return {"cap_refused": jr.cap_refused,
            "parts_missing": sorted(k for s in jr.subtasks if s.final is None for k in s.subtask.kinds),
            "retries_by_kind": dict(sorted(retries.items())),
            "calendar_hour_retries": sum(bool(s.codes) and "calendar_cell_uncovered" in s.codes[0]
                                         for s in jr.subtasks),
            "coverage_retries_outside_calendar": jr.coverage_retries_outside_calendar,
            "decomposition": {"fallback": jr.fallback,
                              "subtasks": [{"kinds": list(s.subtask.kinds), "pages": len(s.subtask.pages)}
                                           for s in jr.subtasks]}}


class Siblings:
    """The answer-key programs of each group's population plan, loaded once; an instance's siblings are the other
    population instances of its document whose answer key gives a program."""

    def __init__(self, c: Context, populations: Mapping[str, Mapping[str, Any]]) -> None:
        self.c = c
        self.doc_of = {g: {i["label"]: i["doc_sha256"] for i in p["instances"]} for g, p in populations.items()}
        self._gts: dict[str, dict[str, Any] | None] = {}

    def _gt(self, label: str) -> dict[str, Any] | None:
        if label not in self._gts:
            try:
                self._gts[label] = ir_leg(self.c.gt_for(label))
            except (ImportFailed, ProjectionError, NotScorable):
                self._gts[label] = None  # the scorer skips it too
        return self._gts[label]

    def of(self, group: str, label: str, doc: str) -> list[dict[str, Any]]:
        docs = self.doc_of.get(group, {})
        return [gt for y, d in docs.items() if d == doc and y != label and (gt := self._gt(y)) is not None]


def _wrong(g: Graded, c: Context, score: Any, inst: Mapping[str, Any], sib: Siblings) -> dict[str, Any]:
    """A wrong final output's reason codes, differing components and sibling match (as the diagnosis builds them)."""
    assert g.gt is not None and g.ctx is not None
    canon = score.canon
    out = breakdown.assignment(score.status, score.reason, g.gt, canon, g.ctx, c.pages_for(inst["doc_sha256"]),
                               c.engine).to_json()
    if score.status != "incorrect":
        return out | {"components": [], "sibling_match": None}
    assert canon is not None  # an incorrect verdict needs a runnable program
    siblings = sib.of(inst["group"], inst["label"], inst["doc_sha256"])
    return out | {"components": list(reasons.differing_components(g.gt, canon)),
                  "sibling_match": reasons.sibling_match(g.gt, siblings, canon)}


def _ids(inst: Mapping[str, Any], arm: str) -> dict[str, Any]:
    return {"label": inst["label"], "eiaid": inst["eiaid"], "complexity": inst["complexity"], "group": inst["group"],
            "arm": arm, "page_source": inst["page_source"]}


def rows(plan: Mapping[str, Any], records: Iterable[Mapping[str, Any]], c: Context,  # noqa: PLR0913
         material_for: Callable[[Mapping[str, Any]], job.Material], cache: ResponseCache,
         populations: Mapping[str, Mapping[str, Any]], templates: job.Templates) -> list[dict[str, Any]]:
    """One row per plan instance, in plan order (``not_run`` with no record, ``gt_unavailable`` when the answer key
    gives no program). ``populations``: group -> the plan whose instances are the siblings' population."""
    arm = plan["scoped"]["arm"]
    recs = {r["label"]: r for r in records}
    sib = Siblings(c, populations)
    out = []
    for inst in plan["instances"]:
        base = _ids(inst, arm)
        saved = recs.get(inst["label"])
        if saved is None:
            out.append(base | {"status": "not_run"})
            continue
        g = grade(c, inst)
        if g.gt is None:
            out.append(base | {"status": "gt_unavailable", "reason": g.reason})
            continue
        send = RecordSender(saved["calls"], cache_sender(cache))
        jr = job.run_job(arm, material_for(inst), inst["pages"], send, templates)
        final_out, first_out = jr.final_output(), jr.first_output()
        final = g.score(c, final_out)
        unknown = arm != "control" and not jr.first_known
        same = first_out is not None and final_out is not None and first_out.content == final_out.content
        first_status = None if unknown else (final if same else g.score(c, first_out)).status
        sent, cut = sent_state(saved["calls"])
        row = base | final.to_json() | {
            "first_status": first_status, "first_left_out": FIRST_UNKNOWN if unknown else None,
            "flagged": jr.flagged, **_usage(jr), "locator_usd": inst["locator_usd"],
            "charged_usd": round(sum(a["charged_usd"] for a in saved_attempts(saved)), 9), **_scopes(jr),
            "sent": sent, "cut_by_stop": cut, "replay_matches": replay_matches(jr.calls, saved["calls"]),
            "cache_misses": send.misses}
        if final.status in WRONG:
            row |= _wrong(g, c, final, inst, sib)
        out.append(row)
    return out


# --- summaries ------------------------------------------------------------------------------------------------------

def _replay(rs: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    scored = [r for r in rs if r["status"] in SCORED]
    return {"replay_mismatches": sum(not r["replay_matches"] for r in scored),
            "cache_misses": sum(int(r["cache_misses"]) for r in scored)}


def _per_group(rs: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for g in GROUPS:
        sub = [r for r in rs if g in ("all", r["group"])]
        if not sub:
            continue
        n = len(sub)
        out[g] = {"n": n, "correct": stats.rate(sum(r["status"] == "correct" for r in sub), n),
                  "hard_fail": stats.rate(sum(bool(r["hard_fail"]) for r in sub), n),
                  "flagged": sum(bool(r["flagged"]) for r in sub),
                  "first_left_out": sum(r["first_left_out"] is not None for r in sub),
                  "own_usd_per_instance": round(sum(r["own_usd"] for r in sub) / n, 9),
                  "locator_usd_per_instance": round(sum(r["locator_usd"] for r in sub) / n, 9)}
    return out


def summarize(plan: Mapping[str, Any], rs: Sequence[Mapping[str, Any]], lock: holdout.Lock) -> dict[str, Any]:
    """Totals only, no label. A holdout plan: counts. A tune plan: by group over the sent jobs; a row of a holdout
    utility (none in a valid tune plan) is withheld and counted."""
    scored = [r for r in rs if r["status"] in SCORED]
    sent = [r for r in scored if r["sent"]]
    counts = {"not_run": sum(r["status"] == "not_run" for r in rs),
              "gt_unavailable": sum(r["status"] == "gt_unavailable" for r in rs),
              "unsent": sum(not r["sent"] and not r["cut_by_stop"] for r in scored),
              "cut_by_stop": sum(bool(r["cut_by_stop"]) for r in scored)}
    if plan["kind"] == "holdout":
        return {"holdout_totals": {"n": len(sent), "correct": sum(r["status"] == "correct" for r in sent),
                                   "hard_fail": sum(bool(r["hard_fail"]) for r in sent),
                                   "own_usd": round(sum(r["own_usd"] for r in sent), 6)},
                **counts, **_replay(rs)}
    tune, withheld = lock.tune_only(sent, lambda r: r["eiaid"])
    return {"arm": plan["scoped"]["arm"], "by_group": _per_group(tune), **counts, "holdout_withheld": withheld,
            **_replay(rs)}


def render(plan: Mapping[str, Any], summary: Mapping[str, Any]) -> str:
    """The run's results page: totals only."""
    run = summary.get("run", {})
    lines = [f"# {plan['name']}", "", f"Dev, exploratory. Run status: {run.get('status')}. Replay mismatches: "
             f"{summary['replay_mismatches']}; cache misses: {summary['cache_misses']}.", ""]
    if "holdout_totals" in summary:
        h = summary["holdout_totals"]
        lines += [f"Holdout (counts only): n {h['n']}, correct {h['correct']}, hard fail {h['hard_fail']}, "
                  f"own list $ {h['own_usd']:.6f}.", ""]
    else:
        lines += ["| group | n | correct | Wilson 95% | hard fail | flagged | own $ / instance |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for g, s in summary["by_group"].items():
            ci = s["correct"]["wilson95"]
            lines.append(f"| {g} | {s['n']} | {s['correct']['k']} | {ci[0]:.3f}–{ci[1]:.3f} | {s['hard_fail']['k']} | "
                         f"{s['flagged']} | {s['own_usd_per_instance']:.6f} |")
        lines.append("")
    lines.append(f"Not run {summary['not_run']}, answer key unavailable {summary['gt_unavailable']}, unsent "
                 f"{summary['unsent']}, cut by the run's stop {summary['cut_by_stop']}.")
    return "\n".join(lines) + "\n"
