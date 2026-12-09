"""$0 scoring of an energy-spec run: each job replayed by the code that ran it (``job.run_job``) through a sender that
follows the job's saved record (``scoped.score.RecordSender``: a call saved without a reply comes back as saved, an
ok one from the response cache, a request the cache lacks is a counted miss), its outputs composed with GLM effort
high B2's final output (``compose.compose``) and scored by the existing scorer (``agent.score.Graded.score`` ->
``devrun.score.score_one``), as any candidate.

Per instance three outputs of the arm are scored: the first (B2's final output with its energy from attempt 0's
spec), the final (from the latest spec that passed its schema) and the fallback arm's (the final, except that B2's
energy is kept when the spec has no translation); B2's own output is scored too, for the energy-correct and fact
columns. Facts, value recall and the failure location (``facts``) are computed here, at analysis time only.

Categories are recomputed by code (``plans.categories``) and a stage plan whose recorded counts differ from them is
refused ``category_counts_differ`` before anything is scored. ``summarize`` gives totals only, never a label.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import holdout
from tariff_compiler.agent.score import Context, Graded, grade
from tariff_compiler.compiler.baselines import Attempt, CacheSender, final_attempt, list_usd
from tariff_compiler.compiler.parse import parse_ir
from tariff_compiler.devrun import reasoning_plans, wiring
from tariff_compiler.devrun.run import saved_attempts
from tariff_compiler.devrun.score import Score
from tariff_compiler.diagnosis import breakdown, reasons
from tariff_compiler.energy_spec import facts as fx
from tariff_compiler.energy_spec import job, plans
from tariff_compiler.energy_spec.checks import check
from tariff_compiler.energy_spec.compose import Composed, compose, program_text
from tariff_compiler.energy_spec.spec import EnergySpec
from tariff_compiler.energy_spec.translate import Resolution, resolve
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.runs import stats
from tariff_compiler.runs.preflight import RunRefused
from tariff_compiler.scoped.score import RecordSender, replay_matches, sent_state

SCORED = ("correct", "incorrect", "compile_failed")
WRONG = ("incorrect", "compile_failed")
B2_RUNS = ("runs/reasoning-high-glm-long", "runs/reasoning-high-rep-glm-long")  # priority order
LISTS = ("seasons", "periods", "tiers", "rates", "exceptions", "cross_references", "ambiguities")


# --- categories -----------------------------------------------------------------------------------------------------

def check_categories(plan: Mapping[str, Any], cats: Mapping[str, str]) -> None:
    """Refuses ``category_counts_differ`` (both counts, no label) when a stage plan's recorded category counts are
    not those of the recomputed categories."""
    recorded = plan.get("category_counts")
    if recorded is None:
        return
    now = {"population": plans.category_counts(cats, list(cats)),
           "stage": plans.category_counts(cats, [i["label"] for i in plan["instances"]])}
    if dict(recorded) != now:
        raise RunRefused("category_counts_differ", {"plan": recorded, "recomputed": now})


# --- GLM effort high B2 ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Baseline:
    """GLM effort high B2 on one instance: its final output (None when no attempt got a reply) and its list $."""

    final: Attempt | None
    usd: float


def b2_final(root: Path, cache: ResponseCache) -> dict[str, Baseline]:
    """Per label, B2's final output from the effort-high comparison's runs, the first run in ``B2_RUNS`` order whose
    sample-0 GLM job sent its first attempt; reply texts replayed from the response cache."""
    price = reasoning_plans.price_of(plans.MODEL)
    out: dict[str, Baseline] = {}
    for d in B2_RUNS:
        if not (root / d / "calls").exists():
            continue
        recs, _ = wiring.load_records(root / d, cache)
        for r in recs:
            if r["label"] in out or r.get("model") != plans.MODEL or r.get("sample_index", 0) != 0:
                continue
            attempts = saved_attempts(r)
            if attempts and attempts[0].status in ("ok", "failed"):
                out[r["label"]] = Baseline(final_attempt(attempts, "B2"),
                                           round(sum(list_usd(price, a) for a in attempts), 9))
    return out


# --- one instance ---------------------------------------------------------------------------------------------------

def cache_sender(cache: ResponseCache) -> CacheSender:
    """The cache-only sender of the arm's requests: its model, settings and pinned route."""
    return CacheSender(cache, plans.MODEL, plans.SETTINGS, plans.TEMPERATURE, 0,
                       route=reasoning_plans.price_of(plans.MODEL).route())


def _spec_counts(spec: EnergySpec | None, pages: list[str]) -> dict[str, Any] | None:
    """A spec's items by list, check codes by item kind, whether it passes every check, translator refusals and
    counts, and its untranslatable items (a count)."""
    if spec is None:
        return None
    res = resolve(spec)
    checked = check(spec, pages, res)
    by_kind: dict[str, Counter[str]] = {}
    for it in checked.items:
        by_kind.setdefault(it.kind, Counter()).update(it.codes)
    return {"items": {k: len(getattr(spec, k)) for k in LISTS},
            "codes": {k: dict(sorted(v.items())) for k, v in by_kind.items()}, "passes": checked.passes,
            "refusals": dict(res.refusals), "counts": dict(res.counts), "untranslatable": len(res.untranslatable)}


def _cells(score: Score) -> fx.Cells:
    canon = score.canon
    return fx.price_cells(canon.get("energy")) if canon is not None else {}


def energy_correct(gt: dict[str, Any], score: Score) -> bool:
    """Correct, or incorrect with energy not among the components that differ from the key (compile failed: no)."""
    if score.status == "correct":
        return True
    return score.status == "incorrect" and score.canon is not None and \
        "energy" not in reasons.differing_components(gt, score.canon)


def _as_attempt(c: Composed) -> Attempt | None:
    return None if c.program is None else Attempt(0, "ok", content=program_text(c.program), finish_reason="stop")


def _facts(gt: dict[str, Any], specs: Mapping[str, tuple[EnergySpec, Resolution] | None],
           outputs: Mapping[str, Score]) -> dict[str, Any]:
    """Fact precision/recall counts of the first and final spec and of B2's and the arm's outputs; value recall of
    the final spec and of both outputs."""
    key_cells = fx.price_cells(gt.get("energy"))
    key = fx.facts(key_cells)
    out: dict[str, Any] = {}
    for name, sr in specs.items():
        out[f"facts_{name}_spec"] = None if sr is None else asdict(fx.match(key, fx.facts(fx.spec_cells(sr[1]))))
    for name, s in outputs.items():
        out[f"facts_{name}"] = asdict(fx.match(key, fx.facts(_cells(s))))
        out[f"value_recall_{name}"] = list(fx.value_recall(key_cells, fx.cell_values(_cells(s))))
    final = specs["final"]
    out["value_recall_spec"] = None if final is None else list(fx.value_recall(key_cells, fx.spec_values(*final)))
    return out


def _usage(sj: job.SpecJob, saved: Mapping[str, Any]) -> dict[str, Any]:
    price = reasoning_plans.price_of(plans.MODEL)
    ok = [a for a in sj.attempts if a.status == "ok"]
    return {"own_usd": round(sum(list_usd(price, a) for a in ok), 9), "calls": len(sj.attempts),
            "prompt_tokens": sum(a.prompt_tokens for a in ok),
            "completion_tokens": sum(a.completion_tokens for a in ok),
            "reasoning_tokens": sum(a.reasoning_tokens or 0 for a in ok),
            "stopped_at_max_tokens": sum(a.finish_reason == "length" for a in ok),
            "transport_failures": sum(a.status == "failed" for a in sj.attempts),
            "cap_refused": sj.cap_refused,
            "charged_usd": round(sum(float(a.get("charged_usd") or 0.0) for a in saved["attempts"]), 9)}


def _ids(inst: Mapping[str, Any], cats: Mapping[str, str]) -> dict[str, Any]:
    return {"label": inst["label"], "eiaid": inst["eiaid"], "complexity": inst["complexity"], "group": inst["group"],
            "stage": inst["stage"], "document": inst["document"], "category": cats.get(inst["label"])}


def _one(g: Graded, c: Context, inst: Mapping[str, Any], sj: job.SpecJob, b2: Baseline | None) -> dict[str, Any]:
    assert g.gt is not None
    gt, pages = g.gt, c.pages_for(inst["doc_sha256"])
    a_final = None if b2 is None else b2.final
    parsed = None if a_final is None else parse_ir(a_final.content, a_final.finish_reason, c.meta_for(inst["label"]))
    program = None if parsed is None else parsed.program
    specs = {name: None if s is None else (s, resolve(s)) for name, s in (("first", sj.first), ("final", sj.final))}

    def composed(name: str, *, fallback: bool) -> Composed:
        sr = specs[name]
        return compose(program, *(sr if sr is not None else (None, None)), fallback=fallback)

    final_c, fb_c = composed("final", fallback=False), composed("final", fallback=True)
    final = g.score(c, _as_attempt(final_c))
    first = final if sj.first is sj.final else g.score(c, _as_attempt(composed("first", fallback=False)))
    fb = g.score(c, _as_attempt(fb_c))
    a = g.score(c, a_final)
    row: dict[str, Any] = final.to_json() | {
        "first_status": first.status, "fb_status": fb.status, "b2_status": a.status, "b2_found": b2 is not None,
        "flagged": sj.flagged,
        "energy_correct": {"spec": energy_correct(gt, final), "fb": energy_correct(gt, fb),
                           "b2": energy_correct(gt, a)},
        "spec_first": _spec_counts(sj.first, pages), "spec_final": _spec_counts(sj.final, pages),
        "untranslatable": 0 if specs["final"] is None else len(specs["final"][1].untranslatable),
        "compose_refused": final_c.refused, "prices_summed": final_c.counts["prices_summed"],
        "b2_usd": 0.0 if b2 is None else b2.usd,
        **_facts(gt, specs, {"b2": a, "arm": final})}
    if final.status in WRONG:
        assert g.ctx is not None
        row |= breakdown.assignment(final.status, final.reason, gt, final.canon, g.ctx, pages, c.engine).to_json()
        row["components"] = [] if final.canon is None else list(reasons.differing_components(gt, final.canon))
        loc = fx.localise(gt, final.canon if final.status == "incorrect" else None, sj.final, pages,
                          compose_refused=final_c.refused)
        row["location"] = {"class": loc.cls, "sub_kind": loc.sub_kind, "flags": list(loc.flags)}
    return row


@dataclass(frozen=True)
class Inputs:
    """What scoring a run reads besides its plan and records: the scoring context, each instance's material, the
    response cache, the spec prompt, B2's outputs by label and the recomputed categories."""

    c: Context
    material_for: Callable[[Mapping[str, Any]], job.Material]
    cache: ResponseCache
    template: dict[str, str]
    b2: Mapping[str, Baseline]
    cats: Mapping[str, str]


def rows(plan: Mapping[str, Any], records: Iterable[Mapping[str, Any]], x: Inputs) -> list[dict[str, Any]]:
    """One row per plan instance, in plan order (``not_run`` with no record, ``gt_unavailable`` when the answer key
    gives no program): the job replayed from its record and the cache, its outputs composed with B2's and scored."""
    recs = {r["label"]: r for r in records}
    out = []
    for inst in plan["instances"]:
        base = _ids(inst, x.cats)
        saved = recs.get(inst["label"])
        if saved is None:
            out.append(base | {"status": "not_run"})
            continue
        g = grade(x.c, inst)
        if g.gt is None:
            out.append(base | {"status": "gt_unavailable", "reason": g.reason})
            continue
        send = RecordSender(saved["calls"], cache_sender(x.cache))
        sj = job.run_job(x.material_for(inst), send, x.template)
        sent, cut = sent_state(saved["calls"])
        out.append(base | _one(g, x.c, inst, sj, x.b2.get(inst["label"])) | _usage(sj, saved) | {
            "sent": sent, "cut_by_stop": cut, "replay_matches": replay_matches(sj.attempts, saved["calls"]),
            "cache_misses": send.misses})
    return out


# --- summaries ------------------------------------------------------------------------------------------------------

def _replay(rs: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    scored = [r for r in rs if r["status"] in SCORED]
    return {"replay_mismatches": sum(not r["replay_matches"] for r in scored),
            "cache_misses": sum(int(r["cache_misses"]) for r in scored)}


def pooled(rs: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    """Pooled fact recall and precision of ``key`` (``facts_<x>``), the one definition the score and the report use:
    every row's key facts (``facts_b2``, scored on every row) count, a row without that spec matching none of them;
    precision over the candidate facts of the rows that hold it."""
    held = [r[key] for r in rs if r.get(key) is not None]
    return {"recall": stats.rate(sum(f["matched_key"] for f in held), sum(int(r["facts_b2"]["key_facts"]) for r in rs)),
            "precision": stats.rate(sum(f["matched_cand"] for f in held), sum(f["cand_facts"] for f in held))}


def _block(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(sub)
    return {"n": n, "correct": stats.rate(sum(r["status"] == "correct" for r in sub), n),
            "first_correct": sum(r["first_status"] == "correct" for r in sub),
            "fb_correct": sum(r["fb_status"] == "correct" for r in sub),
            "b2_correct": sum(r["b2_status"] == "correct" for r in sub),
            "energy_correct": {k: sum(bool(r["energy_correct"][k]) for r in sub) for k in ("spec", "fb", "b2")},
            "flagged": sum(bool(r["flagged"]) for r in sub),
            "facts_final_spec": pooled(sub, "facts_final_spec"), "facts_arm": pooled(sub, "facts_arm"),
            "facts_b2": pooled(sub, "facts_b2"),
            "own_usd": round(sum(r["own_usd"] for r in sub), 9), "b2_usd": round(sum(r["b2_usd"] for r in sub), 9)}


def summarize(plan: Mapping[str, Any], rs: Sequence[Mapping[str, Any]], lock: holdout.Lock) -> dict[str, Any]:
    """Totals only, no label: by category over the sent jobs of tune utilities (a holdout utility's row, none in a
    valid plan, is withheld and counted), failure classes of wrong final outputs, replay mismatches and cache
    misses."""
    scored = [r for r in rs if r["status"] in SCORED]
    sent = [r for r in scored if r["sent"]]
    tune, withheld = lock.tune_only(sent, lambda r: r["eiaid"])
    by_category = {c: _block(sub) for c in ("all", *plans.CATEGORIES)
                   if (sub := [r for r in tune if c in ("all", r["category"])])}
    located = [r["location"] for r in tune if "location" in r]
    return {"kind": plan["kind"], "by_category": by_category,
            "location": dict(sorted(Counter(x["class"] for x in located).items())),
            "not_run": sum(r["status"] == "not_run" for r in rs),
            "gt_unavailable": sum(r["status"] == "gt_unavailable" for r in rs),
            "unsent": sum(not r["sent"] and not r["cut_by_stop"] for r in scored),
            "cut_by_stop": sum(bool(r["cut_by_stop"]) for r in scored), "holdout_withheld": withheld,
            **_replay(rs)}


def render(plan: Mapping[str, Any], summary: Mapping[str, Any]) -> str:
    """The run's results page: totals only."""
    run = summary.get("run", {})
    lines = [f"# {plan['name']}", "", f"Dev, exploratory. Run status: {run.get('status')}. Replay mismatches: "
             f"{summary['replay_mismatches']}; cache misses: {summary['cache_misses']}.", "",
             "| category | n | correct | Wilson 95% | first correct | fallback correct | B2 correct | energy correct "
             "(spec / fallback / B2) | flagged | own $ |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c, s in summary["by_category"].items():
        ci, e = s["correct"]["wilson95"], s["energy_correct"]
        lines.append(f"| {c} | {s['n']} | {s['correct']['k']} | {ci[0]:.3f}–{ci[1]:.3f} | {s['first_correct']} | "
                     f"{s['fb_correct']} | {s['b2_correct']} | {e['spec']} / {e['fb']} / {e['b2']} | {s['flagged']} | "
                     f"{s['own_usd']:.6f} |")
    loc = ", ".join(f"{k} {v}" for k, v in summary["location"].items()) or "none"
    lines += ["", f"Wrong final outputs by failure class: {loc}.",
              f"Not run {summary['not_run']}, answer key unavailable {summary['gt_unavailable']}, unsent "
              f"{summary['unsent']}, cut by the run's stop {summary['cut_by_stop']}."]
    return "\n".join(lines) + "\n"
