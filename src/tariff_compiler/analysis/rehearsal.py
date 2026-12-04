"""The dev rehearsal of the analysis: every arm's accuracy, cost and risk-coverage curve, the paired tests and the
utility-clustered bootstrap, run on dev tune instances. A rehearsal of the method, never a result.

* Holdout instances are left out of every rate, test and interval; each arm's holdout appears as counts only.
* **Per arm:** correct at full coverage and hard fails (Wilson 95% on the instance count), mean list-price $ per
  instance, the risk-coverage curve of the verifier score without V4, selective accuracy at 60, 80 and 90% coverage;
  the tune instances its committed plan named (``planned``), and ``partial`` when it scored fewer.
* **Per pair** (``PAIRS``, fixed before any number was computed), on the instances both arms scored: McNemar's exact
  test, the utility-clustered paired permutation test, and a utility-clustered bootstrap 95% interval of the
  difference in accuracy. The repair-loop pair is the one confirmatory comparison of the design (one-sided: the
  loop beats compute-matched self-consistency); the others are two-sided and descriptive.
* **Verifier score:** AUROC of S and S' (both with two-family V4) on the runnable outputs of the configurations that
  carry a reference set (B2 GLM, B2 DeepSeek, the repair loop), its bootstrap interval and the one-sided bootstrap
  p-value of AUROC > 0.65; the corpus floor is checked and the outputs are not deduplicated by behavioural class
  (the rows do not store the classes).
* **Holm** across the two confirmatory p-values (the verifier score's, the repair loop's McNemar); a p-value that
  could not be computed counts as 1, so the family keeps both members.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import holdout
from tariff_compiler.analysis import stats
from tariff_compiler.analysis.arms import ARMS, BY_KEY, HOLDOUT_RUNS, NOT_RUN, Arm, Outcome, planned
from tariff_compiler.runs.stats import rate

MARK = "DEV REHEARSAL, not a result"
SEED = 0
N_BOOT = 2000
N_PERM = 9999
LEVEL = 0.95
COVERAGES = (0.6, 0.8, 0.9)
AUROC_FLOOR = 0.65
CORPUS_FLOOR = {"errors": 60, "instances": 30, "utilities": 15}
VERIFIER_CONFIGS = ("b2-glm-short", "b2-deepseek-short", "loop-glm-short")
H1 = ("loop-glm-short", "b2n-glm-short")


@dataclass(frozen=True)
class Pair:
    a: str
    b: str
    alternative: stats.Alternative
    question: str


PAIRS: tuple[Pair, ...] = (
    Pair(*H1, "greater", "Repair loop against compute-matched self-consistency (GLM)"),
    Pair("b2n-glm-short", "b2-glm-short", "two-sided", "Self-consistency against one sample (GLM)"),
    Pair("b2-qwen-short", "b2-glm-short", "two-sided", "Third family against GLM (single call)"),
    Pair("retrieval-glm-all", "b2-glm-all", "two-sided", "Retrieved pages against the whole document (GLM)"),
    Pair("retrieval-deepseek-all", "b2-deepseek-short", "two-sided",
         "Retrieved pages against the whole document (DeepSeek)"),
    Pair("agent-v1-all", "b2-deepseek-short", "two-sided", "Agent against the single call, whole document (DeepSeek)"),
    Pair("agent-v1-all", "retrieval-deepseek-all", "two-sided", "Agent against the single call, retrieved pages"),
    Pair("workers-all", "b2-deepseek-short", "two-sided", "Workers against the single call, whole document"),
    Pair("workers-all", "retrieval-deepseek-all", "two-sided", "Workers against the single call, retrieved pages"),
    Pair("workers-all", "agent-v1-all", "two-sided", "Workers against the agent"),
    Pair("code-mode-all", "agent-v1-all", "two-sided", "Code Mode against the tool-calling agent"),
    Pair("code-mode-all", "b2-deepseek-short", "two-sided",
         "Code Mode against the single call, whole document (DeepSeek)"),
)


def _r(x: float | None, digits: int = 4) -> float | None:
    return None if x is None else round(x, digits)


def _interval(values: Sequence[float]) -> list[float] | None:
    ci = stats.percentile(values, LEVEL)
    return None if ci is None else [round(ci[0], 4), round(ci[1], 4)]


def split_holdout(outcomes: list[Outcome], lock: holdout.Lock) -> tuple[list[Outcome], list[Outcome]]:
    """(tune outcomes, holdout outcomes); an outcome whose utility is unknown is held out."""
    tune, _ = lock.tune_only(outcomes, lambda o: o.eiaid)
    kept = {id(o) for o in tune}
    return tune, [o for o in outcomes if id(o) not in kept]


def arm_summary(arm: Arm, tune: list[Outcome], held: list[Outcome], planned_tune: int) -> dict[str, Any]:
    """``planned_tune``: the tune instances the arm's committed plans named; fewer scored makes the arm partial."""
    n = len(tune)
    items = [(o.score, o.correct) for o in tune]
    sel = {}
    for c in COVERAGES:
        p = stats.selective_at(items, c)
        sel[str(c)] = None if p is None else {"coverage": round(p["coverage"], 4), "threshold": p["threshold"],
                                              "accuracy": rate(p["k"], p["n"])}
    return {"name": arm.name, "architecture": arm.architecture, "model": arm.model, "population": arm.population,
            "source": arm.source, "n": n, "planned": planned_tune, "partial": n < planned_tune,
            "utilities": len({o.eiaid for o in tune}),
            "correct_at_full_coverage": rate(sum(o.correct for o in tune), n),
            "hard_fail": rate(sum(o.hard_fail for o in tune), n),
            "usd_per_instance": _r(sum(o.usd for o in tune) / n, 7) if n else None,
            "selective": sel,
            "risk_coverage": [{"threshold": p["threshold"], "coverage": round(p["coverage"], 4), "k": p["k"],
                               "n": p["n"]} for p in stats.risk_coverage(items)],
            "holdout": {"n": len(held), "correct": sum(o.correct for o in held)}}


def pair_summary(pair: Pair, a: list[Outcome], b: list[Outcome]) -> dict[str, Any]:
    """The pair on the tune instances both arms scored."""
    by_b = {o.label: o for o in b}
    both = [(x, by_b[x.label]) for x in a if x.label in by_b]
    n = len(both)
    only_a = sum(x.correct and not y.correct for x, y in both)
    only_b = sum(y.correct and not x.correct for x, y in both)
    diffs = [(x.eiaid, float(x.correct) - float(y.correct)) for x, y in both]
    boot = stats.cluster_bootstrap(diffs, lambda d: d[0], lambda s: sum(d for _, d in s) / len(s), N_BOOT, SEED)
    return {"a": pair.a, "b": pair.b, "question": pair.question, "alternative": pair.alternative, "n": n,
            "utilities": len({u for u, _ in diffs}), "a_correct": sum(x.correct for x, _ in both),
            "b_correct": sum(y.correct for _, y in both), "only_a": only_a, "only_b": only_b,
            "difference": _r((only_a - only_b) / n) if n else None,
            "mcnemar_p": _r(stats.mcnemar_exact(only_a, only_b, pair.alternative)),
            "cluster_permutation_p": _r(stats.cluster_permutation(diffs, pair.alternative, N_PERM, SEED)),
            "cluster_bootstrap_ci": _interval(boot)}


def _auroc_of(field: Callable[[Outcome], Any]) -> Callable[[list[Outcome]], float | None]:
    return lambda rows: stats.auroc([field(o) for o in rows], [o.status == "incorrect" for o in rows])


def verifier_summary(corpus: list[Outcome]) -> dict[str, Any]:
    """AUROC of S and S' (errors = incorrect, runnable outputs only), each with its utility-clustered bootstrap
    interval and the one-sided bootstrap p-value of AUROC > 0.65."""
    run = [o for o in corpus if o.status in ("correct", "incorrect")]
    errors = [o for o in run if o.status == "incorrect"]
    out: dict[str, Any] = {
        "configs": list(VERIFIER_CONFIGS), "items": len(run), "errors": len(errors),
        "error_instances": len({o.label for o in errors}), "error_utilities": len({o.eiaid for o in errors}),
        "floor": CORPUS_FLOOR, "deduplicated": False}
    out["meets_floor"] = all(out[k] >= CORPUS_FLOOR[f] for k, f in (("errors", "errors"),
                                                                    ("error_instances", "instances"),
                                                                    ("error_utilities", "utilities")))
    for name, field in (("S", lambda o: o.s_v4), ("S_prime", lambda o: o.s_prime)):
        stat = _auroc_of(field)
        boot = stats.cluster_bootstrap(run, lambda o: o.eiaid, stat, N_BOOT, SEED)
        out[name] = {"auroc": _r(stat(run)), "cluster_bootstrap_ci": _interval(boot),
                     "p_above_floor": _r(stats.share_at_most(boot, AUROC_FLOOR)), "resamples": len(boot)}
    return out


def summarize(outcomes: Mapping[str, list[Outcome]], holdout_runs: Mapping[str, list[Outcome]], lock: holdout.Lock,
              plans: Mapping[str, Sequence[Any]]) -> dict[str, Any]:
    """The rehearsal from each arm's outcomes (``outcomes`` keyed like ``ARMS``), the holdout-only runs and the utility
    of every instance each arm's committed plans named (``plans``, keyed like ``ARMS``)."""
    tune: dict[str, list[Outcome]] = {}
    arms: dict[str, Any] = {}
    for arm in ARMS:
        t, held = split_holdout(outcomes[arm.key], lock)
        tune[arm.key] = t
        arms[arm.key] = arm_summary(arm, t, held, len(lock.tune_only(plans[arm.key], lambda u: u)[0]))
    for key, run, _ in HOLDOUT_RUNS:
        _, held = split_holdout(holdout_runs[run], lock)
        arms[key]["holdout"] = {"n": len(held), "correct": sum(o.correct for o in held), "run": run}
    pairs = [pair_summary(p, tune[p.a], tune[p.b]) for p in PAIRS]
    verifier = verifier_summary([o for k in VERIFIER_CONFIGS for o in tune[k]])
    h1 = next(p for p in pairs if (p["a"], p["b"]) == H1)
    confirm = {"H4": verifier["S"]["p_above_floor"], "H1": h1["mcnemar_p"]}
    return {"mark": MARK, "population": "dev tune instances (holdout as counts only)",
            "settings": {"seed": SEED, "bootstrap_resamples": N_BOOT, "permutations": N_PERM, "level": LEVEL,
                         "auroc_floor": AUROC_FLOOR, "coverages": list(COVERAGES)},
            "arms": arms, "pairs": pairs, "verifier": verifier,
            "holm": {"p": confirm, "adjusted": {k: _r(v) for k, v in stats.holm(
                {k: 1.0 if v is None else v for k, v in confirm.items()}).items()}},
            "not_run": [{"arm": a, "why": w} for a, w in NOT_RUN]}


def load_all(root: Path) -> tuple[dict[str, list[Outcome]], dict[str, list[Outcome]], dict[str, list[int | None]]]:
    """Each arm's outcomes, each holdout-only run's, and the utilities each arm's committed plans named."""
    return ({a.key: a.load(root) for a in ARMS}, {run: load(root) for _, run, load in HOLDOUT_RUNS},
            {a.key: planned(root, a) for a in ARMS})


__all__ = ["BY_KEY", "MARK", "PAIRS", "Pair", "load_all", "summarize"]
