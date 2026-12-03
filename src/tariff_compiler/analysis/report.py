"""``docs/dev-rehearsal.md`` from the rehearsal summary alone: every number on the page is read from it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tariff_compiler.analysis.rehearsal import COVERAGES, MARK
from tariff_compiler.runs.stats import exact_pct

CHART = "dev-rehearsal-cost-quality.svg"
POP = {"short": "up to 20k tokens", "long": "over 20k tokens", "all": "every dev instance"}


def _line(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _p(x: float | None) -> str:
    return "—" if x is None else f"{x:.4f}"


def _ci(ci: list[float] | None, pct: bool = True) -> str:
    if ci is None:
        return "—"
    return f"{100 * ci[0]:+.1f} to {100 * ci[1]:+.1f} pts" if pct else f"{ci[0]:.3f}–{ci[1]:.3f}"


def _sel(s: Mapping[str, Any] | None) -> str:
    return "—" if s is None else f"{exact_pct(s['accuracy'])} at {100 * s['coverage']:.0f}%"


def n_cell(a: Mapping[str, Any]) -> str:
    """An arm's scored count, and its planned count when its run did not reach every planned instance."""
    return f"{a['n']} of {a['planned']} planned, partial" if a["partial"] else str(a["n"])


def _arms(s: Mapping[str, Any]) -> list[str]:
    cols = ["Arm", "Instances", "n", "Correct @ full coverage (dev)", "Hard fails (dev)", "$ / instance",
            *[f"Accuracy at {100 * c:.0f}% coverage (dev)" for c in COVERAGES], "Holdout (counts)"]
    lines = ["## Arms", "", "Each arm on the dev tune instances it ran on. $ is list price from the reported usage, "
             "cached calls counted. Coverage ranks outputs by the verifier score without V4 (hard fail, V2 failures, "
             "V5 flag), lower first; equal scores enter together, so the coverage reached is printed. n is the tune "
             "instances scored; an arm whose run scored fewer than its committed plan named is marked partial, and its "
             "rates are on what it reached, not on the arm's whole population. Holdout: correct of scored, counts "
             "only.", "", _line(cols), _line(["---"] * len(cols))]
    for a in s["arms"].values():
        h = a["holdout"]
        lines.append(_line([f"{a['name']} ({a['architecture']})", POP[a["population"]], n_cell(a),
                            exact_pct(a["correct_at_full_coverage"]), exact_pct(a["hard_fail"]),
                            "—" if a["usd_per_instance"] is None else f"${a['usd_per_instance']:.6f}",
                            *[_sel(a["selective"][str(c)]) for c in COVERAGES],
                            f"{h['correct']} of {h['n']}" + (f" (`{h['run']}`)" if "run" in h else "")
                            if h["n"] else "—"]))
    lines += ["", "Not run, so no row: " + "; ".join(f"{x['arm']}: {x['why']}" for x in s["not_run"]) + ".", ""]
    return lines


def _pairs(s: Mapping[str, Any]) -> list[str]:
    arms = s["arms"]
    cols = ["Question", "A", "B", "n (utilities)", "A correct", "B correct", "Only A / only B", "Difference",
            "McNemar p", "Clustered permutation p", "Clustered bootstrap 95%", "Sided"]
    lines = ["## Paired comparisons", "",
             "On the dev tune instances both arms scored. McNemar is the exact test on the discordant pairs; the "
             "permutation test flips the sign of every instance of a utility together; the bootstrap resamples "
             f"utilities with replacement ({s['settings']['bootstrap_resamples']} resamples, seed "
             f"{s['settings']['seed']}; {s['settings']['permutations']} permutations). Only the first row is a "
             "confirmatory comparison of the design (one-sided); the others are descriptive and not adjusted.", "",
             _line(cols), _line(["---"] * len(cols))]
    for p in s["pairs"]:
        a, b = arms[p["a"]], arms[p["b"]]
        lines.append(_line([p["question"], a["name"], b["name"], f"{p['n']} ({p['utilities']})",
                            f"{p['a_correct']}/{p['n']}", f"{p['b_correct']}/{p['n']}",
                            f"{p['only_a']} / {p['only_b']}", f"{100 * p['difference']:+.1f} pts",
                            _p(p["mcnemar_p"]), _p(p["cluster_permutation_p"]), _ci(p["cluster_bootstrap_ci"]),
                            "one" if p["alternative"] == "greater" else "two"]))
    return [*lines, ""]


def _verifier(s: Mapping[str, Any]) -> list[str]:
    v, f = s["verifier"], s["verifier"]["floor"]
    names = ", ".join(s["arms"][k]["name"] for k in v["configs"])
    lines = ["## Verifier score", "",
             f"Runnable outputs of {names} on the dev tune instances: {v['items']} outputs, {v['errors']} errors on "
             f"{v['error_instances']} instances in {v['error_utilities']} utilities (the floor for a confirmatory "
             f"test is {f['errors']} errors on {f['instances']} instances in {f['utilities']} utilities: "
             f"{'met' if v['meets_floor'] else 'not met, so descriptive'}). Not deduplicated by behavioural class: "
             "the scored rows do not store the classes, so an instance's outputs from several configurations each "
             f"count. p is the one-sided bootstrap p-value of AUROC > {s['settings']['auroc_floor']}.", "",
             _line(["Score", "AUROC (dev)", "Clustered bootstrap 95%", "p", "Resamples"]), _line(["---"] * 5)]
    for name, label in (("S", "S (two-family V4)"), ("S_prime", "S' (two-family V4)")):
        r = v[name]
        lines.append(_line([label, _p(r["auroc"]), _ci(r["cluster_bootstrap_ci"], pct=False),
                            _p(r["p_above_floor"]), str(r["resamples"])]))
    h = s["holm"]
    lines += ["", "Holm across the two confirmatory p-values: " +
              "; ".join(f"{k} {_p(h['p'][k])} -> {_p(h['adjusted'].get(k))}" for k in h["p"]) + ".", ""]
    return lines


def _curves(s: Mapping[str, Any]) -> list[str]:
    lines = ["## Risk-coverage curves", "",
             "Each point: the outputs whose score is at most the threshold, and how many of them are correct (dev "
             "tune). The full curves are in `runs/dev-rehearsal/summary.json`.", ""]
    for a in s["arms"].values():
        pts = "; ".join(f"{100 * p['coverage']:.0f}%: {p['k']}/{p['n']}" for p in a["risk_coverage"])
        lines.append(f"- {a['name']} ({POP[a['population']]}): {pts}")
    return [*lines, ""]


def render(s: Mapping[str, Any]) -> str:
    head = [f"# {MARK}", "", f"**{MARK}.** A rehearsal of the analysis on dev, written by `utc dev-rehearsal` ($0) "
            "from the committed runs' scored rows; every number below is in `runs/dev-rehearsal/summary.json`. "
            "Rates are dev, on the tune instances only, with Wilson 95% intervals on the instance count; the holdout "
            "appears as counts only. Code Mode was not built: it waits on the owner's choice of sandbox.", "",
            f"![{MARK}: cost against correct at full coverage]({CHART})", ""]
    return "\n".join([*head, *_arms(s), *_pairs(s), *_verifier(s), *_curves(s), f"_{MARK}._", ""])
