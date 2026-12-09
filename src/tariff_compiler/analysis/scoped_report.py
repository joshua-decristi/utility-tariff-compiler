"""The scoped arms' report ($0, from the committed plans and runs): typed parts, fixed scopes, model-defined scopes and
the control (B2 on the same pages) on GLM at reasoning effort high, against the comparator, GLM effort high B2 on the
whole document, on the same dev tune instances.

P(g), the paired instances of a length group: the comparator plan's labels scored and sent in the comparator (its
subset run, then its representative run, ``long_failures.merge``) and in every scoped row that ran g (a run with a
marker and a score). A scoped job is sent when a call was answered or failed and no call was cut by the run's stop;
a job with a call cut by the stop is left out and counted. "All" is P(short) and P(long) together, for rows that ran
both. Only a run that completed informs a choice (``best_new``, ``best_arm``); a partial run is scored and shown.

Wrong outputs carry their reason codes, the components that differ from the answer key and whether they match a
sibling's program: a scoped row's from its scored rows, the comparator's re-derived from the cache (``rescore``) and
checked against its committed statuses. The never-solved long instances are the long-document diagnosis' own,
recomputed and checked against its summary. Every file read here may be absent ("not run"). No instance label
reaches the summary or the page.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from tariff_compiler.analysis import arms, long_failures, scorecard
from tariff_compiler.analysis.long_failures import COMPONENT_CATEGORIES, Merged, Output, category
from tariff_compiler.analysis.oracle_report import Row, pair
from tariff_compiler.analysis.reasoning_report import Facts, Reader, facts
from tariff_compiler.analysis.scorecard_page import TUNE_COLUMNS, reasons, tune_value
from tariff_compiler.analysis.stats import mcnemar_exact
from tariff_compiler.bench.plan import GLM
from tariff_compiler.data.blobs import sha256_file
from tariff_compiler.devrun import reasoning_plans as rp
from tariff_compiler.diagnosis.reasons import PRIMARY_ORDER
from tariff_compiler.runs import lifecycle, records
from tariff_compiler.runs.preflight import RunRefused
from tariff_compiler.runs.stats import exact_pct, rate
from tariff_compiler.scoped import job, plans
from tariff_compiler.scoped.score import sent_state

GROUPS = plans.GROUPS
TABLES = ("short", "long", "all")
TABLE_TITLES = {"short": "Up to 20k tokens", "long": "Over 20k tokens", "all": "All (rows that ran both groups)"}
SCORED = arms.SCORED
WRONG = long_failures.WRONG
COMPLETED, PARTIAL = "completed", "started (partial)"
NOT_WRITTEN, NOT_RUN = "not written", "not run"
SHRINK, SEQUENCE_ENDED, NOT_SCORED = "not run (shrink)", "not run (sequence ended)", "run, not scored"
ONE_GROUP = "ran one group only"
NO_SHARED = "no paired instance"
LONG_FAILURES_SUMMARY = "runs/dev-long-failures/summary.json"
COMPARATOR = "comparator"
COMPARATOR_NAME = "GLM effort high B2, whole document (primary)"
COMPARATOR_RUNS = {g: (rp.run_dir(rp.subset_name(GLM, g)), rp.run_dir(rp.rep_name(GLM, g))) for g in GROUPS}
ARM_NAMES = {"typed": "Typed parts, one call", "fixed": "Fixed scopes", "model": "Model-defined scopes",
             "control": "B2 on the same pages (control)"}
WORKERS = "workers-all"
WORKERS_NAME = "Existing workers, DeepSeek — model differs"
# (scorecard arm, row name, the tables it appears in)
LABELLED: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (WORKERS, WORKERS_NAME, TABLES),
    ("b2-glm-all", "GLM B2, reasoning effort low, whole document — setting differs", TABLES),
    ("b2-deepseek-short", "DeepSeek B2, reasoning off, whole document — model differs", ("short",)),
    ("retrieval-deepseek-all", "DeepSeek B2, reasoning off, BM25 k = 5 — model differs", ("long",)),
)
NO_BEST_NEW = "no_best_new"
NOT_COMPLETED = "a run it is read from did not complete"
EXTRA_COLUMNS = ("Own $ / instance", "$ with locator / instance", "Billed $ / correct", "Calls stopped at max_tokens",
                 "Calls ended by a transport error", "Reasoning tokens / instance", "Jobs cut by the run's stop")

SCOPED = scorecard.Kind(
    "Scoped", "every sub-task's attempt 0 that passed its schema, assembled, when each attempt 0 saw the context these "
    "parts give", "every sub-task's latest reply that passed its schema, assembled",
    "the planner's attempt 0 failed its check or got no reply, or a sub-task's attempt 0 failed its format, schema or "
    "part checks or got no reply", None, False,
    no_abstain="the scoped arms do not abstain: every assembled output is scored",
    left_out={"first_output": "a sub-task that feeds a later sub-task's context was retried and its part changed, so "
                              "no sub-task's attempt 0 saw the first parts together"})


# --- reading ----------------------------------------------------------------------------------------------------------

def _json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.is_file() else None


def _scored(root: Path, run: str) -> bool:
    return (root / run / "score.json").is_file()


def _marker_status(root: Path, run: str) -> str:
    marker = lifecycle.read_marker(root / run)
    if marker is None:
        return NOT_RUN
    return COMPLETED if lifecycle.completed(marker) else PARTIAL


def _plan_status(root: Path, plan: Mapping[str, Any] | None, absent: str) -> str:
    """``absent`` when the plan is not written; else not run (no marker), not scored, completed or partial."""
    if plan is None:
        return absent
    status = _marker_status(root, plan["run_dir"])
    if status == NOT_RUN:
        return SEQUENCE_ENDED if plan.get("kind") == "subset" else NOT_RUN
    return status if _scored(root, plan["run_dir"]) else NOT_SCORED


@dataclass
class ScopedRun:
    """One scoped arm's subset run of one group: its status and scored rows (``sent`` and ``cut_by_stop`` derived
    from each job's saved calls), by label."""

    arm: str
    group: str
    status: str
    plan: dict[str, Any] | None
    rows: dict[str, dict[str, Any]] = field(default_factory=dict)
    recs: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def ran(self) -> bool:
        return self.status in (COMPLETED, PARTIAL)

    @property
    def completed(self) -> bool:
        return self.status == COMPLETED

    @property
    def sent(self) -> set[str]:
        return {x for x, r in self.rows.items() if r["sent"]}

    @property
    def cut_by_stop(self) -> int:
        return sum(bool(r["cut_by_stop"]) for r in self.rows.values())


def scoped_run(root: Path, arm: str, group: str) -> ScopedRun:
    plan = _json(root / plans.plan_file(plans.subset_name(arm, group)))
    status = _plan_status(root, plan, SHRINK)
    if plan is None or status not in (COMPLETED, PARTIAL):
        return ScopedRun(arm, group, status, plan)
    recs = {r["label"]: r for r in records.load(root / plan["run_dir"])}
    rows = {}
    for r in arms.items(root, plan["run_dir"]):
        if r["status"] in SCORED:
            rec = recs.get(r["label"])
            sent, cut = sent_state(rec["calls"]) if rec is not None else (False, False)
            rows[r["label"]] = r | {"sent": sent, "cut_by_stop": cut}
    return ScopedRun(arm, group, status, plan, rows, recs)


@dataclass
class Comparator:
    """GLM effort high B2 on the whole document, one group: its scored source runs (priority order) and their
    statuses, the merged rows and, per label, the card and call record of the run that supplies it."""

    group: str
    plan: dict[str, Any] | None
    runs: list[str]
    statuses: dict[str, str]
    merged: Merged | None
    cards: dict[str, scorecard.Card] = field(default_factory=dict)
    recs: dict[str, Mapping[str, Any]] = field(default_factory=dict)

    @property
    def ran(self) -> bool:
        return self.merged is not None

    @property
    def completed(self) -> bool:
        return self.ran and all(s == COMPLETED for s in self.statuses.values())

    @property
    def sent(self) -> set[str]:
        return set(self.merged.rows) if self.merged is not None else set()

    def correct(self, label: str) -> bool:
        assert self.merged is not None
        return self.merged.rows[label].status == "correct"


def comparator(root: Path, rd: Reader, group: str) -> Comparator:
    plan = _json(root / plans.COMPARATOR[group])
    runs = [run for run in COMPARATOR_RUNS[group] if _scored(root, run)]
    statuses = {run: _marker_status(root, run) for run in runs}
    if plan is None or not runs:
        return Comparator(group, plan, runs, statuses, None)
    population = {i["label"] for i in plan["instances"]}
    merged = long_failures.merge(population, [(run, long_failures.stored(root, run, GLM, population)) for run in runs])
    price = rp.price_of(GLM)
    cards: dict[str, scorecard.Card] = {}
    recs: dict[str, Mapping[str, Any]] = {}
    for run in runs:
        take = merged.supplied[run]
        if not take:
            continue
        extras = scorecard.single_call_extra(run, GLM)(root)
        by_label = rd.records(run, GLM)
        for r in arms.items(root, run):
            x = r["label"]
            if r.get("baseline") != "B2" or r.get("model") != GLM or x not in take:
                continue
            if x not in by_label:  # never priced at $0 in silence
                raise RunRefused("comparator_record_missing", run)
            usd = round(sum(price.usage_usd(a.get("prompt_tokens") or 0, a.get("completion_tokens") or 0)
                            for a in by_label[x]["attempts"] if a.get("status") == "ok"), 9)
            e = extras.get(x) or scorecard.Extra(None, None, None)
            cards[x] = scorecard.Card(x, r.get("eiaid"), group, r["status"] == "correct",
                                      r["status"] in ("correct", "incorrect"), usd, e.first_correct, e.flagged, None)
            recs[x] = by_label[x]
    return Comparator(group, plan, runs, statuses, merged, cards, recs)


def scoped_card(r: Mapping[str, Any]) -> scorecard.Card:
    """A scored scoped row as a scorecard card: $ is the job's own list $ plus the existing workers' Locate $."""
    first = r.get("first_status")
    return scorecard.Card(r["label"], r.get("eiaid"), r["group"], r["status"] == "correct",
                          r["status"] in ("correct", "incorrect"), round(r["own_usd"] + r["locator_usd"], 9),
                          None if first is None else first == "correct", bool(r["flagged"]), None)


def _labelled_cards(root: Path, key: str) -> dict[str, scorecard.Card] | None:
    """A committed arm's cards by label (None when its runs are not there)."""
    kind, reader = scorecard.ARM_KINDS[key]
    try:
        outcomes, extras = arms.BY_KEY[key].load(root), reader(root)
    except FileNotFoundError:
        return None
    return {o.label: scorecard.card(o, kind, extras.get(o.label)) for o in outcomes}


Runs = Mapping[tuple[str, str], ScopedRun]


def paired(comp: Comparator, runs: Iterable[ScopedRun]) -> list[str]:
    """P(g): the comparator's scored and sent labels that every scoped run of the group that ran scored and sent."""
    ran = [r for r in runs if r.ran]
    return sorted(x for x in comp.sent if all(x in r.sent for r in ran))


def check_control(comps: Mapping[str, Comparator], runs: Runs) -> None:
    """A free control job sends the comparator's request byte for byte, so it must score as the comparator did;
    refuses ``control_differs_on_identical_request`` (a count) otherwise."""
    differ = 0
    for g in GROUPS:
        run, comp = runs["control", g], comps[g]
        if not run.ran or not comp.ran:
            continue
        free = {i["label"] for i in (run.plan or {}).get("instances", []) if i.get("free")}
        differ += sum(run.rows[x]["status"] != comp.merged.rows[x].status  # type: ignore[union-attr]
                      for x in sorted(free & run.sent & comp.sent))
    if differ:
        raise RunRefused("control_differs_on_identical_request", differ)


# --- choices ----------------------------------------------------------------------------------------------------------

def _mean(xs: Sequence[float]) -> float:
    return round(sum(xs) / len(xs), 9) if xs else 0.0


def best_new(comps: Mapping[str, Comparator], runs: Runs) -> dict[str, Any]:
    """The best new arm: among typed, fixed and model whose short run completed, the most correct on Q (the paired
    instances of the groups in which every candidate's run completed); ties to the lower mean own $, then the arm
    order. No candidate or an empty Q: ``no_best_new``."""
    left_out = [{"name": plans.subset_name(a, g), "status": runs[a, g].status}
                for a in plans.NEW_ARMS for g in GROUPS if runs[a, g].ran and not runs[a, g].completed]
    cands = [a for a in plans.NEW_ARMS if runs[a, "short"].completed]
    out: dict[str, Any] = {"arm": None, "candidates": [], "groups": [], "q_n": 0, "left_out": left_out, "q": []}
    if not cands:
        return out | {"reason": NO_BEST_NEW}
    groups = [g for g in GROUPS if all(runs[a, g].completed for a in cands)]
    q = [(g, x) for g in groups for x in sorted(comps[g].sent) if all(x in runs[a, g].sent for a in cands)]
    out |= {"groups": groups, "q_n": len(q), "q": q}
    if not q:
        return out | {"reason": NO_BEST_NEW}
    scored = []
    for a in cands:
        rows = [runs[a, g].rows[x] for g, x in q]
        scored.append({"arm": a, "name": ARM_NAMES[a], "correct": sum(r["status"] == "correct" for r in rows),
                       "mean_usd": _mean([r["own_usd"] for r in rows])})
    best = min(scored, key=lambda c: (-c["correct"], c["mean_usd"], plans.NEW_ARMS.index(c["arm"])))
    return out | {"arm": best["arm"], "reason": None, "candidates": scored}


def holdout_choice(root: Path) -> dict[str, Any]:
    """The best new arm as the holdout plan takes it, from every scoped subset run under ``root``. A written plan
    with no run marker is not run and left out. Refuses ``subset_not_scored`` (the plan names) for a subset run with a
    marker and no score, and ``no_best_new`` when there is no candidate or no paired instance."""
    runs = {(a, g): scoped_run(root, a, g) for a in plans.ARMS for g in GROUPS}
    if unscored := [plans.subset_name(a, g) for (a, g), r in runs.items() if r.status == NOT_SCORED]:
        raise RunRefused("subset_not_scored", unscored)
    rd = Reader(root, {})
    new = best_new({g: comparator(root, rd, g) for g in GROUPS}, runs)
    if new["arm"] is None:
        raise RunRefused(NO_BEST_NEW, {k: new[k] for k in ("groups", "q_n", "left_out")})
    return new


def best_arm(new: Mapping[str, Any], comps: Mapping[str, Comparator], runs: Runs,
             workers: Mapping[str, scorecard.Card] | None, workers_status: str) -> dict[str, Any]:
    """The best arm on the best new arm's Q: the best new arm, the comparator and the existing workers; most correct,
    ties to the lower mean $ (scoped: own and locator), then the comparator, then the existing workers. A row read
    from a run that did not complete is left out with its reason."""
    if new["arm"] is None:
        return {"arm": None, "reason": NO_BEST_NEW, "candidates": [], "left_out": []}
    q: list[tuple[str, str]] = new["q"]
    cands: list[dict[str, Any]] = []
    left: list[dict[str, Any]] = []
    comp_runs = {run: s for g in new["groups"] for run, s in comps[g].statuses.items()}
    if all(s == COMPLETED for s in comp_runs.values()):
        cands.append({"arm": COMPARATOR, "name": COMPARATOR_NAME,
                      "correct": sum(comps[g].correct(x) for g, x in q),
                      "mean_usd": _mean([comps[g].cards[x].usd for g, x in q])})
    else:
        left.append({"arm": COMPARATOR, "reason": NOT_COMPLETED,
                     "runs": [{"run": run, "status": s} for run, s in comp_runs.items()]})
    if workers is not None and workers_status == COMPLETED:
        held = [workers[x] for _, x in q if x in workers]
        cands.append({"arm": WORKERS, "name": WORKERS_NAME, "correct": sum(c.correct for c in held),
                      "mean_usd": _mean([c.usd for c in held])})
    else:
        left.append({"arm": WORKERS, "reason": NOT_COMPLETED,
                     "runs": [{"run": arms.BY_KEY[WORKERS].source, "status": workers_status}]})
    a = new["arm"]
    rows = [runs[a, g].rows[x] for g, x in q]
    cands.append({"arm": a, "name": ARM_NAMES[a], "correct": sum(r["status"] == "correct" for r in rows),
                  "mean_usd": _mean([r["own_usd"] + r["locator_usd"] for r in rows])})
    order = [COMPARATOR, WORKERS, a]
    best = min(cands, key=lambda c: (-c["correct"], c["mean_usd"], order.index(c["arm"])))
    return {"arm": best["arm"], "reason": None, "candidates": cands, "left_out": left}


# --- rows -------------------------------------------------------------------------------------------------------------

def _billed_per_correct(f: Facts, correct: int) -> float | None:
    return round(f.billed / correct, 7) if correct and not f.billed_missing else None


def _extras(f: Facts, n: int, correct: int, usd: tuple[float, float | None], cut: int | None) -> dict[str, Any]:
    """``usd``: own $ per instance, and with the locator's $ (None: the row has no locator)."""
    return {"own_usd_per_instance": usd[0], "with_locator_usd_per_instance": usd[1],
            "billed_usd_per_correct": _billed_per_correct(f, correct), "billed_missing": f.billed_missing,
            "stopped_at_max_tokens": f.length, "transport_errors": f.transport,
            "reasoning_tokens_per_instance": round(f.reasoning / n, 2) if n else None, "cut_by_stop": cut}


def _comparator_row(rd: Reader, comps: Sequence[Comparator], labels: Sequence[str]) -> dict[str, Any]:
    if not all(c.ran for c in comps):
        return {"name": COMPARATOR_NAME, "status": NOT_RUN}
    if not labels:
        return {"name": COMPARATOR_NAME, "status": NO_SHARED}
    by = {x: c for c in comps for x in c.sent}
    cards = [by[x].cards[x] for x in labels]
    f = facts(rd, rp.price_of(GLM), [by[x].recs[x] for x in labels])
    correct = sum(c.correct for c in cards)
    return {"name": COMPARATOR_NAME, "status": "scored", "cell": scorecard.cell(cards, scorecard.B2, False),
            **_extras(f, len(cards), correct, (_mean([c.usd for c in cards]), None), None)}


def _scoped_row(rd: Reader, arm: str, rs: Sequence[ScopedRun], labels: Sequence[str]) -> dict[str, Any]:
    name = ARM_NAMES[arm]
    if not all(r.ran for r in rs):
        statuses = {r.status for r in rs}
        status = ONE_GROUP if any(r.ran for r in rs) else statuses.pop() if len(statuses) == 1 else NOT_RUN
        return {"name": name, "status": status}
    if not labels:
        return {"name": name, "status": NO_SHARED}
    by = {x: r for r in rs for x in r.sent}
    rows = [by[x].rows[x] for x in labels]
    f = facts(rd, rp.price_of(GLM), [{"attempts": job.saved_attempts(by[x].recs[x])} for x in labels])
    correct = sum(r["status"] == "correct" for r in rows)
    kind = scorecard.B2 if arm == "control" else SCOPED
    return {"name": name, "status": "scored", "cell": scorecard.cell([scoped_card(r) for r in rows], kind, False),
            **_extras(f, len(rows), correct,
                      (_mean([r["own_usd"] for r in rows]), _mean([r["own_usd"] + r["locator_usd"] for r in rows])),
                      sum(r.cut_by_stop for r in rs))}


def _labelled_row(key: str, name: str, cards: Mapping[str, scorecard.Card] | None, labels: Sequence[str]
                  ) -> dict[str, Any]:
    if cards is None:
        return {"name": name, "status": NOT_RUN, "labelled": True}
    kept = [cards[x] for x in labels if x in cards]
    if not kept:
        return {"name": name, "status": NO_SHARED, "labelled": True}
    return {"name": name, "status": "scored", "labelled": True,
            "cell": scorecard.cell(kept, scorecard.ARM_KINDS[key][0], False)}


def _tables(rd: Reader, comps: Mapping[str, Comparator], runs: Runs, P: Mapping[str, list[str]],
            labelled: Mapping[str, Mapping[str, scorecard.Card] | None]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for t in TABLES:
        groups = GROUPS if t == "all" else (t,)
        labels = sorted(x for g in groups for x in P[g])
        rows = [_comparator_row(rd, [comps[g] for g in groups], labels)]
        rows += [_scoped_row(rd, a, [runs[a, g] for g in groups], labels) for a in plans.ARMS]
        rows += [_labelled_row(key, name, labelled[key], labels) for key, name, tables in LABELLED if t in tables]
        out[t] = rows
    return out


def _pairs(comps: Mapping[str, Comparator], runs: Runs, P: Mapping[str, list[str]]) -> list[dict[str, Any]]:
    """Each arm against the comparator, and each new arm against the control, per group on P(g)."""
    out = []
    for g in GROUPS:
        if not comps[g].ran or not P[g]:
            continue
        comp_rows = {x: Row(comps[g].correct(x), True) for x in P[g]}

        def rows_of(r: ScopedRun) -> dict[str, Row]:
            return {x: Row(r.rows[x]["status"] == "correct", True) for x in P[g]}  # noqa: B023

        vs = [(a, COMPARATOR) for a in plans.ARMS] + [(a, "control") for a in plans.NEW_ARMS]
        for a, b in vs:
            if not runs[a, g].ran or (b == "control" and not runs[b, g].ran):
                continue
            rb = comp_rows if b == COMPARATOR else rows_of(runs[b, g])
            p = pair(rows_of(runs[a, g]), rb, P[g])
            out.append({"a": ARM_NAMES[a], "b": COMPARATOR_NAME if b == COMPARATOR else ARM_NAMES[b], "group": g,
                        "n": p.n, "both_correct": p.a - p.a_only, "a_only": p.a_only, "b_only": p.b_only,
                        "difference_points": round(float(Fraction(100 * (p.a - p.b), p.n)), 4),
                        "mcnemar_one_sided_p": mcnemar_exact(p.a_only, p.b_only, "greater")})
    return out


# --- errors -----------------------------------------------------------------------------------------------------------

Rescore = Callable[[Mapping[str, Any], Sequence[tuple[str, str, Collection[str]]]],
                   Mapping[tuple[str, str, str], Mapping[str, Any]]]


def _output(r: Mapping[str, Any]) -> Output:
    return Output(r["status"], r.get("reason"), r["primary"], tuple(r["codes"]), tuple(r["components"]),
                  r["sibling_match"])


def comparator_outputs(comp: Comparator, labels: Collection[str], rescore: Rescore) -> dict[str, Output]:
    """The comparator's wrong outputs on ``labels``, re-derived from the cache with the group's comparator plan as
    the population plan; refuses ``differs_from_committed_score`` when a re-derived status is not the committed one."""
    if comp.merged is None:
        return {}
    rows = comp.merged.rows
    wrong = {x for x in labels if rows[x].status in WRONG}
    sources = [(run, GLM, sorted(wrong & comp.merged.supplied[run])) for run in comp.runs]
    sources = [s for s in sources if s[2]]
    if not sources:
        return {}
    assert comp.plan is not None
    got = rescore(comp.plan, sources)
    out, bad = {}, set()
    for run, model, labs in sources:
        for x in labs:
            r = got.get((run, model, x))
            if r is None or r["status"] != rows[x].status:
                bad.add(run)
            else:
                out[x] = _output(r)
    if bad:
        raise RunRefused("differs_from_committed_score", sorted(bad))
    return out


def error_block(outs: Sequence[Output]) -> dict[str, Any]:
    """Wrong outputs by primary code, component category (Wilson shares), the energy category's primary codes, and
    sibling matches among the runnable ones."""
    n = len(outs)
    cats = [category(o) for o in outs]
    runnable = [o for o in outs if o.status != "compile_failed"]
    energy = [o for o, c in zip(outs, cats, strict=True) if c == "energy"]
    return {"wrong": n, "primary": _counts((o.primary for o in outs), PRIMARY_ORDER),
            "components": {c: rate(k, n) for c, k in _counts(cats, COMPONENT_CATEGORIES).items()},
            "energy_primary": _counts((o.primary for o in energy), PRIMARY_ORDER),
            "sibling_match": {"k": sum(o.sibling_match is True for o in runnable), "n": len(runnable)}}


def _counts(keys: Iterable[str], order: Sequence[str]) -> dict[str, int]:
    seen = Counter(keys)
    return {k: seen[k] for k in order if seen[k]}


def _row_outputs(comps: Mapping[str, Comparator], runs: Runs, P: Mapping[str, list[str]], rescore: Rescore
                 ) -> dict[str, dict[str, dict[str, Output]]]:
    """Per group, per row key (comparator or arm), the wrong outputs on P(g) by label (absent: the row did not run)."""
    out: dict[str, dict[str, dict[str, Output]]] = {}
    for g in GROUPS:
        by: dict[str, dict[str, Output]] = {}
        if comps[g].ran:
            by[COMPARATOR] = comparator_outputs(comps[g], P[g], rescore)
        for a in plans.ARMS:
            if runs[a, g].ran:
                rows = runs[a, g].rows
                by[a] = {x: _output(rows[x]) for x in P[g] if rows[x]["status"] in WRONG}
        out[g] = by
    return out


ROW_KEYS = (COMPARATOR, *plans.ARMS)


def _row_name(key: str) -> str:
    return COMPARATOR_NAME if key == COMPARATOR else ARM_NAMES[key]


def _errors(outputs: Mapping[str, Mapping[str, Mapping[str, Output]]]) -> dict[str, list[dict[str, Any]]]:
    return {g: [{"name": _row_name(k)} | ({"status": "scored", **error_block([by[k][x] for x in sorted(by[k])])}
                                         if k in by else {"status": NOT_RUN})
                for k in ROW_KEYS] for g, by in outputs.items()}


def never_solved(root: Path, recompute: Callable[[Path], set[str]]) -> set[str]:
    """The long-document diagnosis' never-solved instances, recomputed; refuses ``never_solved_differs`` unless their
    count is the one its committed summary states."""
    ns = recompute(root)
    s = _json(root / LONG_FAILURES_SUMMARY)
    stated = None if s is None else s["never_solved"]["n"]
    if len(ns) != stated:
        raise RunRefused("never_solved_differs", {"recomputed": len(ns), "summary": stated})
    return ns


def _never(ns: set[str], comps: Mapping[str, Comparator], runs: Runs, P: Mapping[str, list[str]],
           outputs: Mapping[str, Mapping[str, Output]]) -> dict[str, Any]:
    labels = sorted(ns & set(P["long"]))
    rows = []
    for k in ROW_KEYS:
        if k not in outputs:
            rows.append({"name": _row_name(k), "status": NOT_RUN})
            continue
        correct = sum(comps["long"].correct(x) for x in labels) if k == COMPARATOR else \
            sum(runs[k, "long"].rows[x]["status"] == "correct" for x in labels)
        wrong = [outputs[k][x] for x in labels if x in outputs[k]]
        rows.append({"name": _row_name(k), "status": "scored", "correct": correct,
                     "components": _counts((category(o) for o in wrong), COMPONENT_CATEGORIES)})
    return {"n": len(ns), "paired_n": len(labels), "rows": rows}


# --- the scopes, money and runs ---------------------------------------------------------------------------------------

def _scopes(runs: Runs, P: Mapping[str, list[str]]) -> dict[str, Any]:
    by_arm: dict[str, Any] = {}
    for a in plans.NEW_ARMS:
        ran = [g for g in GROUPS if runs[a, g].ran]
        rows = [runs[a, g].rows[x] for g in ran for x in P[g]]
        retries: Counter[str] = Counter()
        for r in rows:
            retries.update(r["retries_by_kind"])
        by_arm[a] = {"name": ARM_NAMES[a], "n": len(rows),
                     "retries_by_kind": dict(sorted(retries.items())),
                     "parts_missing": dict(sorted(Counter(k for r in rows for k in r["parts_missing"]).items())),
                     "cap_refused": sum(r["cap_refused"] for r in rows),
                     "calendar_hour_retries": sum(r["calendar_hour_retries"] for r in rows),
                     "coverage_retries_outside_calendar": sum(r["coverage_retries_outside_calendar"] for r in rows),
                     "first_unknown": sum(r.get("first_left_out") is not None for r in rows)}
    model = [(runs["model", g], x) for g in GROUPS if runs["model", g].ran for x in P[g]]
    decomp = [run.rows[x]["decomposition"] for run, x in model]
    given = [len(i["pages"]) for run, x in model for i in (run.plan or {}).get("instances", []) if i["label"] == x]
    subtasks = [s for d in decomp for s in d["subtasks"]]
    shapes = Counter(" | ".join(sorted("+".join(s["kinds"]) for s in d["subtasks"])) for d in decomp)
    return {"arms": by_arm, "model": {
        "n": len(decomp), "shapes": dict(sorted(shapes.items(), key=lambda kv: (-kv[1], kv[0]))),
        "subtasks_per_instance": _mean([len(d["subtasks"]) for d in decomp]) if decomp else None,
        "pages_given_per_instance": _mean([float(n) for n in given]) if given else None,
        "pages_per_subtask": _mean([float(s["pages"]) for s in subtasks]) if subtasks else None,
        "fallbacks": {f: sum(d["fallback"] == f for d in decomp) for f in ("plan_failed", "plan_not_answered")}}}


def _plan_names() -> list[tuple[str, str]]:
    """(plan name, kind) of every scoped plan, in run order."""
    return [*((plans.rep_name(a), "representative") for a in plans.ARMS),
            *((plans.subset_name(a, g), "subset") for a, g in plans.SEQUENCE), (plans.HOLDOUT_NAME, "holdout")]


def _live(rd: Reader, root: Path, plan: Mapping[str, Any]) -> Facts:
    recs = records.load(root / plan["run_dir"])
    return facts(rd, rp.price_of(GLM), [{"attempts": job.saved_attempts(r)} for r in recs], live_only=True)


def _money(rd: Reader, root: Path, best: str | None) -> dict[str, Any]:
    blocks = [p.get("sizing") for p in (_json(root / plans.plan_file(plans.subset_name(a, g)))
                                        for a, g in plans.SEQUENCE) if p]
    keep = ("representative_spend_usd", "holdout_reserve_usd", "n_holdout", "available_usd", "margin", "cells",
            "shrink_steps", "n", "cost_usd", "measured_at_worst", "sequence")
    sizing = next(({k: b[k] for k in keep if k in b} for b in blocks if b), None)
    spend = []
    for name, _ in _plan_names():
        plan = _json(root / plans.plan_file(name))
        if plan is None or lifecycle.read_marker(root / plan["run_dir"]) is None:
            continue
        f = _live(rd, root, plan)
        spend.append({"name": name, "list_usd": f.list_usd, "charged_usd": f.charged,
                      "billed_usd": None if f.billed_missing else f.billed, "billed_missing": f.billed_missing})
    holdout = _json(root / plans.plan_file(plans.HOLDOUT_NAME))
    score = None if holdout is None else _json(root / holdout["run_dir"] / "score.json")
    return {"sizing": sizing, "spend": spend, "best_new": best,
            "holdout": None if score is None else score.get("holdout_totals")}


def _runs(root: Path, runs: Runs, P: Mapping[str, list[str]]) -> list[dict[str, Any]]:
    out = []
    for name, kind in _plan_names():
        plan = _json(root / plans.plan_file(name))
        entry: dict[str, Any] = {"name": name, "plan": plans.plan_file(name), "kind": kind,
                                 "status": _plan_status(root, plan, NOT_WRITTEN)}
        if plan is not None and kind == "subset":
            r = runs[plan["scoped"]["arm"], plan["scoped"]["group"]]
            entry["rows_used"] = len(r.sent & set(P[r.group])) if r.ran else None
        score = None if plan is None else _json(root / plan["run_dir"] / "score.json")
        if score is not None:
            entry |= {"replay_mismatches": score.get("replay_mismatches"), "cache_misses": score.get("cache_misses"),
                      "cut_by_stop": score.get("cut_by_stop")}
        out.append(entry)
    return out


def _page_sources(root: Path, comps: Mapping[str, Comparator]) -> dict[str, dict[str, int] | None]:
    """Per group, the comparator population's page sources from the existing workers' records (None: unreadable)."""
    out: dict[str, dict[str, int] | None] = {}
    for g in GROUPS:
        plan = comps[g].plan
        try:
            kinds = [plans.page_source(plans.read_record(root, plans.WORKERS_RUN["tune"], i["label"]),
                                       int(i["n_pages"]))[1] for i in (plan or {})["instances"]]
            out[g] = _counts(kinds, plans.PAGE_SOURCES)
        except (RunRefused, KeyError, TypeError, ValueError, OSError):
            out[g] = None
    return out


def _settings(root: Path, comps: Mapping[str, Comparator]) -> dict[str, Any]:
    price = rp.price_of(GLM)
    prompt = root / plans.PROMPT
    ir = (comps["long"].plan or comps["short"].plan or {}).get("prompt") or {}
    return {"model": GLM, "endpoint": price.endpoint, "provider": price.provider_name,
            "usd_per_m_in": price.usd_per_m_in, "usd_per_m_out": price.usd_per_m_out,
            "effort": plans.SETTINGS["reasoning"]["effort"], "max_tokens": plans.SETTINGS["max_tokens"],
            "temperature": plans.TEMPERATURE,
            "scoped_prompt": {"path": plans.PROMPT, "sha256": sha256_file(prompt) if prompt.is_file() else None},
            "ir_prompt": {"path": ir.get("path"), "sha256": ir.get("sha256")},
            "page_sources": _page_sources(root, comps), "rules": dict(plans.RULES)}


# --- the summary ------------------------------------------------------------------------------------------------------

def summarize(root: Path, rescore: Rescore | None = None,
              recompute_never: Callable[[Path], set[str]] = long_failures.never_solved) -> dict[str, Any]:
    """``rescore`` re-derives the comparator's wrong outputs from the cache (default: the diagnosis' own,
    ``devrun.commands.long_failure_outputs``); ``recompute_never`` the never-solved long instances."""
    if rescore is None:
        from tariff_compiler.devrun.commands import long_failure_outputs
        rescore = long_failure_outputs
    rd = Reader(root, {})
    comps = {g: comparator(root, rd, g) for g in GROUPS}
    runs = {(a, g): scoped_run(root, a, g) for a in plans.ARMS for g in GROUPS}
    check_control(comps, runs)
    P = {g: paired(comps[g], [runs[a, g] for a in plans.ARMS]) for g in GROUPS}
    labelled = {key: _labelled_cards(root, key) for key, _, _ in LABELLED}
    ns = never_solved(root, recompute_never)
    outputs = _row_outputs(comps, runs, P, rescore)
    new = best_new(comps, runs)
    workers_status = _marker_status(root, arms.BY_KEY[WORKERS].source)
    arm = best_arm(new, comps, runs, labelled[WORKERS], workers_status)
    return {
        "label": "dev", "report_rule": plans.REPORT_RULE, "best_arm_rule": plans.BEST_ARM_RULE,
        "measures": [{"key": k, "name": nm, "definition": d} for k, nm, d in scorecard.MEASURES],
        "scoped_definitions": {"first_output": SCOPED.first_output, "final_output": SCOPED.final_output,
                               "flagged": SCOPED.flagged},
        "settings": _settings(root, comps),
        "population_n": {g: len(comps[g].plan["instances"]) if comps[g].plan else 0 for g in GROUPS},
        "paired_n": {g: len(P[g]) for g in GROUPS},
        "tables": _tables(rd, comps, runs, P, labelled),
        "pairs": _pairs(comps, runs, P),
        "errors": _errors(outputs),
        "never_solved": _never(ns, comps, runs, P, outputs["long"]),
        "scopes": _scopes(runs, P),
        "best_new": {k: v for k, v in new.items() if k != "q"},
        "best_arm": arm,
        "money": _money(rd, root, new["arm"]),
        "runs": _runs(root, runs, P),
    }


# --- the page ---------------------------------------------------------------------------------------------------------

INTRO = ("Dev tune instances only. Exploratory: the same tune instances informed earlier choices, and there is no "
         "multiplicity correction. Counts with Wilson 95% intervals on the instance count; the dev holdout as counts "
         "only. The one-sided exact McNemar test is reported and decides nothing; no sentence here says one arm is "
         "better. List $ is the reported tokens at the plans' price table; billed $ is what the provider recorded in "
         "each reply. Written by `uv run utc dev-scoped-report` from the committed plans and runs at $0.")


def _line(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(cols: Sequence[str]) -> list[str]:
    return [_line(cols), _line(["---"] * len(cols))]


def _usd(x: Any) -> str:
    return "—" if x is None else f"${x:.6f}"


def _val(x: Any) -> str:
    return "—" if x is None else str(x)


def _kv(d: Mapping[str, Any] | None) -> str:
    return "—" if not d else ", ".join(f"{k} {v}" for k, v in d.items())


def _settings_page(s: Mapping[str, Any]) -> list[str]:
    lines = [f"- Model `{s['model']}` on `{s['endpoint']}` ({s['provider']}), ${s['usd_per_m_in']:g} in and "
             f"${s['usd_per_m_out']:g} out per 1M tokens; reasoning effort {s['effort']}, max_tokens "
             f"{s['max_tokens']}, temperature {s['temperature']:g}.",
             f"- Scoped prompt `{s['scoped_prompt']['path']}` sha256 `{_val(s['scoped_prompt']['sha256'])}`; IR prompt "
             f"`{_val(s['ir_prompt']['path'])}` sha256 `{_val(s['ir_prompt']['sha256'])}`.", "",
             *_table(["Group", *plans.PAGE_SOURCES])]
    for g, counts in s["page_sources"].items():
        lines.append(_line([g, *(("—" if counts is None else str(counts.get(k, 0))) for k in plans.PAGE_SOURCES)]))
    lines += ["", "Rules:", ""] + [f"- **{k}.** {v}" for k, v in s["rules"].items()]
    return lines


def _extra(r: Mapping[str, Any]) -> list[str]:
    if "own_usd_per_instance" not in r:
        return ["—"] * len(EXTRA_COLUMNS)
    per_correct = f"— ({r['billed_missing']} without a billed cost)" if r["billed_missing"] else \
        _usd(r["billed_usd_per_correct"])
    return [_usd(r["own_usd_per_instance"]), _usd(r["with_locator_usd_per_instance"]), per_correct,
            str(r["stopped_at_max_tokens"]), str(r["transport_errors"]), _val(r["reasoning_tokens_per_instance"]),
            _val(r["cut_by_stop"])]


def _rows_table(rows: Sequence[Mapping[str, Any]], names: Mapping[str, str], keys: list[str]) -> list[str]:
    lines = _table(["Row", "n", *(col for col, _ in TUNE_COLUMNS), *EXTRA_COLUMNS])
    width = 1 + len(TUNE_COLUMNS) + len(EXTRA_COLUMNS)
    for r in rows:
        if "cell" not in r:
            lines.append(_line([r["name"], r["status"], *["—"] * (width - 1)]))
            continue
        c = r["cell"]
        lines.append(_line([r["name"], str(c["n"]), *(tune_value(c, key) for _, key in TUNE_COLUMNS), *_extra(r)]))
    return lines + reasons([(r["name"], r["cell"]) for r in rows if "cell" in r], keys, names)


def _pairs_page(pairs: Sequence[Mapping[str, Any]]) -> list[str]:
    if not pairs:
        return [f"{NOT_RUN.capitalize()}: no scoped row has paired instances."]
    lines = _table(["A", "B", "Group", "n", "Both correct", "A only", "B only", "Difference (points)",
                    "McNemar one-sided p"])
    for p in pairs:
        lines.append(_line([p["a"], p["b"], p["group"], str(p["n"]), str(p["both_correct"]), str(p["a_only"]),
                            str(p["b_only"]), f"{p['difference_points']:+.1f}", f"{p['mcnemar_one_sided_p']:.4f}"]))
    return lines


def _errors_page(errors: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[str]:
    lines: list[str] = []
    for g, rows in errors.items():
        lines += ["", f"### {TABLE_TITLES[g]}", "",
                  *_table(["Row", "Wrong", "Primary codes", "Components", "Energy: primary codes", "Sibling match"])]
        for r in rows:
            if r["status"] != "scored":
                lines.append(_line([r["name"], r["status"], "—", "—", "—", "—"]))
                continue
            comps = ", ".join(f"{k} {exact_pct(v)}" for k, v in r["components"].items()) or "—"
            sib = r["sibling_match"]
            lines.append(_line([r["name"], str(r["wrong"]), _kv(r["primary"]), comps, _kv(r["energy_primary"]),
                                f"{sib['k']}/{sib['n']}"]))
    return lines


def _never_page(v: Mapping[str, Any]) -> list[str]:
    lines = [f"Never solved by any arm of the long-document diagnosis: {v['n']}; of them paired here: "
             f"{v['paired_n']}.", "", *_table(["Row", "Correct", "Wrong outputs by component"])]
    for r in v["rows"]:
        if r["status"] != "scored":
            lines.append(_line([r["name"], r["status"], "—"]))
        else:
            lines.append(_line([r["name"], f"{r['correct']}/{v['paired_n']}", _kv(r["components"])]))
    return lines


def _scopes_page(s: Mapping[str, Any]) -> list[str]:
    m = s["model"]
    lines = [f"Model-defined scopes: {m['n']} instances; sub-tasks per instance {_val(m['subtasks_per_instance'])}; "
             f"pages given per instance {_val(m['pages_given_per_instance'])}, per sub-task "
             f"{_val(m['pages_per_subtask'])}; planner fallbacks: {_kv(m['fallbacks'])}.", ""]
    if m["shapes"]:
        lines += [*_table(["Decomposition (kind groups)", "Instances"]),
                  *(_line([f"`{shape}`", str(n)]) for shape, n in m["shapes"].items()), ""]
    lines += _table(["Arm", "n", "Retries by kind", "Parts missing", "Cap refusals", "Calendar hour-check retries",
                     "Coverage retries outside the calendar", "First output unknown"])
    for a in s["arms"].values():
        lines.append(_line([a["name"], str(a["n"]), _kv(a["retries_by_kind"]), _kv(a["parts_missing"]),
                            str(a["cap_refused"]), str(a["calendar_hour_retries"]),
                            str(a["coverage_retries_outside_calendar"]), str(a["first_unknown"])]))
    return lines


def _choice_page(new: Mapping[str, Any], arm: Mapping[str, Any]) -> list[str]:
    left = "; ".join(f"`{x['name']}` ({x['status']})" for x in new["left_out"]) or "none"
    lines = [f"- Best new arm: {ARM_NAMES.get(new['arm'], new['arm']) if new['arm'] else new['reason']}; groups "
             f"where every candidate's run completed: {', '.join(new['groups']) or 'none'}; |Q| = {new['q_n']}.",
             f"- Scoped runs left out of the choice as not completed: {left}."]
    lines += [f"  - {c['name']}: {c['correct']}/{new['q_n']} correct, mean own ${c['mean_usd']:.6f}"
              for c in new["candidates"]]
    best = arm["arm"]
    names = {c["arm"]: c["name"] for c in arm["candidates"]}
    lines.append(f"- Best arm: {names.get(best, best) if best else arm['reason']}.")
    lines += [f"  - {c['name']}: {c['correct']}/{new['q_n']} correct, mean ${c['mean_usd']:.6f}"
              for c in arm["candidates"]]
    lines += [f"  - Left out: {x['arm']} ({x['reason']}: "
              + ", ".join(f"`{r['run']}` {r['status']}" for r in x["runs"]) + ")" for x in arm["left_out"]]
    return lines


def _money_page(m: Mapping[str, Any]) -> list[str]:
    s = m["sizing"]
    lines = [f"{NOT_RUN.capitalize()}: no subset plan is written."] if s is None else [
        f"- Representative spend {_usd(s.get('representative_spend_usd'))}; holdout reserve "
        f"{_usd(s.get('holdout_reserve_usd'))} ({_val(s.get('n_holdout'))} instances); available "
        f"{_usd(s.get('available_usd'))}; shrink steps {', '.join(s.get('shrink_steps') or []) or 'none'}; N "
        f"{_kv(s.get('n'))}; sized cost {_usd(s.get('cost_usd'))}."]
    lines += ["", *_table(["Run", "List $", "Ledger charge $", "Provider billed $"])]
    lines += [_line([f"`{x['name']}`", _usd(x["list_usd"]), _usd(x["charged_usd"]),
                     f"— ({x['billed_missing']} without a billed cost)" if x["billed_missing"]
                     else _usd(x["billed_usd"])]) for x in m["spend"]]
    if not m["spend"]:
        lines.append(_line(["none run", "—", "—", "—"]))
    h = m["holdout"]
    lines += ["", f"Holdout (counts only): {NOT_RUN}." if h is None else
              f"Holdout (counts only): n {h['n']}, correct {h['correct']}, hard fail {h['hard_fail']}, own list $ "
              f"{h['own_usd']:.6f}."]
    return lines


def _runs_page(runs: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = _table(["Plan", "Status", "Rows used", "Replay mismatches", "Cache misses", "Cut by the run's stop"])
    for r in runs:
        lines.append(_line([f"`{r['plan']}`", r["status"], _val(r.get("rows_used")),
                            _val(r.get("replay_mismatches")), _val(r.get("cache_misses")), _val(r.get("cut_by_stop"))]))
    return lines


def render(s: Mapping[str, Any]) -> str:
    names = {m["key"]: m["name"] for m in s["measures"]}
    keys = [m["key"] for m in s["measures"]]
    d = s["scoped_definitions"]
    lines = ["# Scoped workers on GLM at reasoning effort high (dev)", "", INTRO, "",
             f"**Report rule.** {s['report_rule']}", "", f"**Best-arm rule.** {s['best_arm_rule']}", "",
             f"Scoped arms: first output is {d['first_output']}; final output is {d['final_output']}; flagged when "
             f"{d['flagged']}.", "", "## Settings", "", *_settings_page(s["settings"]), "", "## Scorecard", "",
             f"Populations: {s['population_n']['short']} up to 20k tokens, {s['population_n']['long']} over; paired "
             f"instances: {s['paired_n']['short']} and {s['paired_n']['long']}."]
    for t in TABLES:
        lines += ["", f"### {TABLE_TITLES[t]}", "", *_rows_table(s["tables"][t], names, keys)]
    lines += ["", "## Paired", "", *_pairs_page(s["pairs"]),
              "", "## Errors by component", *_errors_page(s["errors"]),
              "", "## Never-solved long instances", "", *_never_page(s["never_solved"]),
              "", "## Scopes and retries", "", *_scopes_page(s["scopes"]),
              "", "## Best new arm and best arm", "", *_choice_page(s["best_new"], s["best_arm"]),
              "", "## Money", "", *_money_page(s["money"]),
              "", "## Runs", "", *_runs_page(s["runs"])]
    return "\n".join(lines) + "\n"


__all__ = ["SCOPED", "Comparator", "ScopedRun", "best_arm", "best_new", "check_control", "comparator",
           "comparator_outputs", "error_block", "never_solved", "paired", "render", "scoped_card", "scoped_run",
           "summarize"]
