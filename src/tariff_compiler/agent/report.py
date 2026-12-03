"""``docs/dev-agent.md`` and each agent run's ``results.md``, from committed files only (plans, scores, the
equal-spend decision): nothing is re-scored here. A run not made yet reads 'not run yet', and a prompt revision the
shrink order dropped says so; an equal-spend baseline the rule declined reads 'no equal-spend baseline'; a scored
run that holds no row for a length group (long documents shrunk away, or no existing single call on them) reads 'no
data'. Every rate is dev, with its Wilson 95% interval on the instance count; holdout appears as counts only.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler.agent import plans
from tariff_compiler.agent import prompt as prompt_mod
from tariff_compiler.diagnosis.report import DROPPED
from tariff_compiler.runs.preflight import GROUPS
from tariff_compiler.runs.stats import exact_pct

NOT_RUN = "not run yet"
NO_BASELINE = "no equal-spend baseline"
NO_DATA = "no data"
COLUMNS = ("Correct @ full coverage", "Hard fails", "Steps / instance", "Input tokens / instance",
           "Output tokens / instance", "$ / instance")
TRACE_SKIP = ("cache_key", "result_sha", "status", "cached")


def _read(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


@dataclass(frozen=True)
class Inputs:
    """The committed files the page is made from (None where a file does not exist yet)."""

    driver_plan: Mapping[str, Any] | None
    driver_score: Mapping[str, Any] | None
    tune: Mapping[int, tuple[Mapping[str, Any] | None, Mapping[str, Any] | None]]  # version -> (plan, score)
    holdout_plan: Mapping[str, Any] | None
    holdout_score: Mapping[str, Any] | None
    decision: Mapping[str, Any] | None
    equal_spend_score: Mapping[str, Any] | None

    @classmethod
    def read(cls, root: Path) -> Inputs:
        tune = {v: (_read(root / plans.tune_plan(v)[0]), _read(root / plans.tune_plan(v)[1] / "score.json"))
                for v in range(prompt_mod.MAX_REVISION + 1)}
        return cls(_read(root / plans.DRIVER_PLAN[0]), _read(root / plans.DRIVER_PLAN[1] / "score.json"), tune,
                   _read(root / plans.HOLDOUT_PLAN[0]), _read(root / plans.HOLDOUT_PLAN[1] / "score.json"),
                   _read(root / plans.DECISION), _read(root / plans.EQUAL_SPEND_PLAN[1] / "score.json"))


def _cells(row: Mapping[str, Any] | None, scored: bool = False, dropped: bool = False) -> list[str]:
    if row is None:
        return [NO_DATA if scored else DROPPED if dropped else NOT_RUN] + ["—"] * (len(COLUMNS) - 1)
    steps = row.get("steps_per_instance")
    return [exact_pct(row["correct_at_full_coverage"]), exact_pct(row["hard_fail"]),
            "—" if steps is None else f"{steps:g}", f"{row['prompt_tokens_per_instance']:,.0f}",
            f"{row['completion_tokens_per_instance']:,.0f}", f"${row['usd_per_instance']:.6f}"]


def _line(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _row(score: Mapping[str, Any] | None, key: str, group: str, model: str | None) -> Mapping[str, Any] | None:
    if score is None or model is None:
        return None
    rows: Mapping[str, Any] = (score.get(key) or {}).get(group) or {}
    return rows.get(model)


def _driver(inp: Inputs) -> str | None:
    plan = inp.tune[0][0]
    return None if plan is None else str(plan["calls_per_instance"][0]["model"])


def _driver_section(inp: Inputs) -> list[str]:
    lines = ["## Driver choice", ""]
    if inp.driver_plan is None:
        return [*lines, NOT_RUN, ""]
    lines += [f"Plan `{plans.DRIVER_PLAN[0]}`: {inp.driver_plan['selection']['n']} tune instances, prompt v0, each "
              "model. Rule (committed before the run): " + plans.RULES["driver"], "",
              "| Model | Jobs | Valid submissions (dev) | Charged $ |", "| --- | --- | --- | --- |"]
    by = (inp.driver_score or {}).get("by_model") or {}
    for m in (c["model"] for c in inp.driver_plan["calls_per_instance"]):
        r = by.get(m)
        lines.append(_line([m, NOT_RUN, "—", "—"] if r is None else
                           [m, str(r["jobs"]), f"{r['valid']}/{r['jobs']}", f"${r['charged_usd']:.6f}"]))
    driver = _driver(inp)
    return [*lines, "", f"Driver: {driver if driver else NOT_RUN}.", ""]


def _dropped(inp: Inputs, version: int) -> bool:
    """A revision committed with its plan but never scored once the holdout plan exists: the shrink order runs the
    revisions before the holdout and refuses a revision after it, so that revision was dropped, not pending."""
    plan, score = inp.tune[version]
    return version > 0 and plan is not None and score is None and inp.holdout_plan is not None


def _sc(inp: Inputs, group: str, driver: str | None) -> list[str]:
    if inp.decision is not None and inp.decision.get("decision") != "run":
        return [NO_BASELINE] + ["—"] * (len(COLUMNS) - 1)
    return _cells(_row(inp.equal_spend_score, "self_consistency", group, driver), inp.equal_spend_score is not None)


def _comparison(inp: Inputs) -> list[str]:
    driver = _driver(inp)
    lines = ["## Agent against the single call and self-consistency (tune, dev)", "",
             "The agent rows are the driver on every tune instance with each prompt version; the single call is the "
             "driver's retry baseline (B2, sample 0) from the existing runs on the same instances; self-consistency is "
             "3 samples of B2 with behavioural-majority selection, from the existing runs (GLM on the short "
             "instances only, so n says how many) and from the equal-spend baseline run. $ is list price from the "
             "reported usage, cached calls counted. The equal-spend run's long row covers only the long instances its "
             "shrink kept, so n says how many. 'no data' marks a scored run with no row for that length group "
             "(long documents dropped by the shrink rule, or no existing single call on them).", "",
             _line(["Length", "Arm", "n", *COLUMNS]), _line(["---"] * (len(COLUMNS) + 3))]
    for g in GROUPS:
        for v, (plan, score) in inp.tune.items():
            if plan is None and v > 0:
                continue
            row = _row(score, "by_length", g, driver)
            lines.append(_line([g, f"Agent, prompt v{v}", str(row["n"]) if row else "—",
                                *_cells(row, score is not None, _dropped(inp, v))]))
        single = _row(inp.tune[0][1], "single_call", g, driver)
        lines.append(_line([g, "Single call (B2)", str(single["n"]) if single else "—",
                            *_cells(single, inp.tune[0][1] is not None)]))
        existing = _row(inp.tune[0][1], "self_consistency_existing", g, driver)
        lines.append(_line([g, "Self-consistency (3 samples, existing runs)", str(existing["n"]) if existing else "—",
                            *_cells(existing, inp.tune[0][1] is not None)]))
        sc = _row(inp.equal_spend_score, "self_consistency", g, driver)
        lines.append(_line([g, "Self-consistency (3 samples, equal-spend run)", str(sc["n"]) if sc else "—",
                            *_sc(inp, g, driver)]))
    return [*lines, ""]


def _holdout(inp: Inputs) -> list[str]:
    lines = ["## Holdout, once (totals only)", ""]
    if inp.holdout_score is None:
        return [*lines, NOT_RUN, ""]
    for m, r in ((inp.holdout_score.get("holdout_totals") or {}).get("all") or {}).items():
        lines.append(f"- {m}, prompt v{inp.holdout_plan['agent']['prompt']['version'] if inp.holdout_plan else '?'}: "
                     f"{r['correct']} of {r['n']} correct at full coverage, {r['hard_fail']} hard fails, "
                     f"${r['usd_per_instance']:.6f} per instance.")
    return [*lines, ""]


def _decision(inp: Inputs) -> list[str]:
    lines = ["## Equal-spend decision", "", plans.RULES["equal_spend"], ""]
    d = inp.decision
    if d is None:
        return [*lines, NOT_RUN, ""]
    return [*lines, f"Decision: {d['decision']}" + (f" ({d['reason']})" if d.get("reason") else "") +
            f". Agent ${d['agent_mean_usd']:.6f} per instance against 3 single calls "
            f"{'—' if d['three_single_calls_usd'] is None else '$' + format(d['three_single_calls_usd'], '.6f')}; "
            f"baseline worst case ${d['baseline_worst_usd']:.6f} "
            f"(${d['baseline_short_worst_usd']:.6f} without its long documents) "
            f"against ${d['room_usd']:.6f} of room"
            + ("" if d.get("paid_instances") is None else
               f"; {d['paid_instances_fitting']} of the {d['paid_instances']} instances it pays for fit") + ".", ""]


def _trace(inp: Inputs) -> list[str]:
    lines = ["## A run where check or bill made the agent correct itself", "",
             "Chosen by code: the first tune job in sha256(label) order, in the latest scored tune run, where check "
             "found a problem (or bill returned an error), a later check on another program was clean, and the run "
             "submitted a valid program. IDs, codes and numbers only.", ""]
    found = None
    for _, (_, score) in sorted(inp.tune.items(), key=lambda kv: -kv[0]):
        if score is not None and score.get("self_correction"):
            found = score["self_correction"]
            break
    if found is None:
        return [*lines, NOT_RUN if all(s is None for _, s in inp.tune.values()) else "No such run.", ""]
    lines += [f"Instance `{found['label']}`, {found['model']}, ended `{found['end']}`.", "",
              "| Turn | Step | Tool | Codes and numbers |", "| --- | --- | --- | --- |"]
    for e in found["trace"]:
        codes = ", ".join(f"{k}={v}" for k, v in e.items() if k not in ("turn", "step", "tool", *TRACE_SKIP))
        lines.append(_line([str(e["turn"]), str(e.get("step", "")), e.get("tool", "(model)"), codes]))
    return [*lines, ""]


def render(inp: Inputs) -> tuple[str, dict[str, Any]]:
    """The page and what it found (for the command's output)."""
    lines = ["# Tool-calling agent on dev (generated by `utc dev-agent-report`, $0)", "",
             "Dev only: every rate is correct at full coverage (or hard fails) with its Wilson 95% interval on the "
             "instance count, not clustered by utility. Holdout instances appear as counts only.", "",
             *_driver_section(inp), *_comparison(inp), *_holdout(inp), *_decision(inp), *_trace(inp)]
    facts = {"driver": _driver(inp), "tune_scored": sorted(v for v, (_, s) in inp.tune.items() if s is not None),
             "holdout_scored": inp.holdout_score is not None,
             "equal_spend": None if inp.decision is None else inp.decision.get("decision")}
    return "\n".join(lines).rstrip("\n") + "\n", facts


def results_page(plan: Mapping[str, Any], summary: Mapping[str, Any]) -> str:
    """One run's ``results.md``: its rows by length (or holdout totals), as the score holds them."""
    lines = [f"# {plan['plan']} (generated by `utc dev-score --plan`, $0)", "",
             f"Run status `{summary['run']['status']}`; dev only, Wilson 95% on the instance count.", ""]
    if "holdout_totals" in summary:
        for m, r in ((summary["holdout_totals"].get("all")) or {}).items():
            lines.append(f"- {m}: {r['correct']} of {r['n']} correct, {r['hard_fail']} hard fails (totals only).")
        return "\n".join(lines) + "\n"
    key = "by_length" if "by_length" in summary else "self_consistency"
    lines += [_line(["Length", "Model", "n", *COLUMNS]), _line(["---"] * (len(COLUMNS) + 3))]
    for g, by in (summary.get(key) or {}).items():
        for m, r in by.items():
            lines.append(_line([g, m, str(r["n"]), *_cells(r)]))
    return "\n".join(lines) + "\n"
