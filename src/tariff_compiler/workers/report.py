"""``docs/dev-workers.md`` and each workers run's ``results.md``, from committed files only (the plans and the runs'
scores): nothing is re-scored here. A run not made yet reads 'not run yet'. Every rate is dev, with its Wilson 95%
interval on its item count; AUROC is given with its item and error counts (no interval); holdout appears as counts
only.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler.runs.preflight import GROUPS
from tariff_compiler.runs.stats import exact_pct
from tariff_compiler.workers import plans

NOT_RUN = "not run yet"
NO_DATA = "no data"
SIGNAL_NAMES = {"S": "Pinned score S (hard fail, V2 failures, V5 flag)",
                "C": "Critic alone C (kept findings, then 10 - score)",
                "SC": "Pinned score with the critic added (S, then C)"}
ARMS = {"single_whole": "Single call, whole document (B2)", "single_retrieval": "Single call, retrieval k = 5 (B2)",
        "agent_v1": "Tool-calling agent, prompt v1"}
PAIRED = "Workers, same instances"
TRACE_KEYS = ("step", "from", "to", "reason")


def _read(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


@dataclass(frozen=True)
class Inputs:
    """The committed files the page is made from (None where a file does not exist yet)."""

    tune_plan: Mapping[str, Any] | None
    tune_score: Mapping[str, Any] | None
    holdout_plan: Mapping[str, Any] | None
    holdout_score: Mapping[str, Any] | None

    @classmethod
    def read(cls, root: Path) -> Inputs:
        return cls(_read(root / plans.TUNE_PLAN[0]), _read(root / plans.TUNE_PLAN[1] / "score.json"),
                   _read(root / plans.HOLDOUT_PLAN[0]), _read(root / plans.HOLDOUT_PLAN[1] / "score.json"))


def _line(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _head(cols: list[str]) -> list[str]:
    return [_line(cols), _line(["---"] * len(cols))]


def _rate(r: Mapping[str, Any] | None) -> str:
    return exact_pct(r) if r else "—"


def _sel(s: Mapping[str, Any] | None) -> str:
    return "—" if not s else f"{exact_pct(s['accuracy'])} at {100 * s['coverage']:.0f}% coverage"


def _plan_section(inp: Inputs) -> list[str]:
    lines = ["## Plans", ""]
    for name, plan in (("Tune", inp.tune_plan), ("Holdout", inp.holdout_plan)):
        if plan is None:
            lines.append(f"- {name}: {NOT_RUN}.")
            continue
        wc = plan["worst_case_usd"]
        lines.append(f"- {name} (`{plans.TUNE_PLAN[0] if name == 'Tune' else plans.HOLDOUT_PLAN[0]}`): "
                     f"{plan['selection']['n']} instances ({plan['selection']['long']} long), critic repairs "
                     f"{plan['workers']['machine']['critic_repairs']}, worst case ${wc['total']:.6f} "
                     f"(${wc['without_critic_repair']:.6f} without the critic repair), ceiling ${plan['slice_usd']:.2f}"
                     f", holdout reserve ${plan['holdout_reserve_usd']['with_critic_repair']:.6f}, shrink order "
                     f"{', '.join(plan['shrink_order'])}.")
    return [*lines, "", "Rules (stated in each plan before its run): " + plans.RULES["routing"], "",
            plans.RULES["signals"], ""]


def _by(score: Mapping[str, Any] | None, group: str) -> Mapping[str, Any] | None:
    return None if score is None else (score.get("by_length") or {}).get(group)


def _accuracy(inp: Inputs) -> list[str]:
    lines = ["## Correct at full coverage and on accepted outputs (tune, dev)", "",
             *_head(["Length", "n", "Correct @ full coverage", "Hard fails", "Accepted", "Correct of accepted"])]
    for g in GROUPS:
        r = _by(inp.tune_score, g)
        if r is None:
            lines.append(_line([g, "—", NOT_RUN if inp.tune_score is None else NO_DATA, "—", "—", "—"]))
            continue
        lines.append(_line([g, str(r["n"]), _rate(r["correct_at_full_coverage"]), _rate(r["hard_fail"]),
                            _rate(r["accepted"]), _rate(r["correct_of_accepted"])]))
    return [*lines, ""]


def _signals(inp: Inputs) -> list[str]:
    lines = ["## How each score separates wrong from right outputs (tune, dev)", "",
             "Flags and AUROC on the runnable outputs (correct or incorrect); accuracy at 80% coverage on every scored "
             "output, accepting the strictest threshold that reaches it. The critic is a new signal, reported on its "
             "own and added to the pinned score; the pinned score is unchanged.", "",
             *_head(["Length", "Signal", "Wrong flagged", "Right flagged", "AUROC (items, errors)",
                     "Accuracy at 80% coverage"])]
    for g in GROUPS:
        r = _by(inp.tune_score, g)
        for key, name in SIGNAL_NAMES.items():
            if r is None:
                lines.append(_line([g, name, NOT_RUN if inp.tune_score is None else NO_DATA, "—", "—", "—"]))
                continue
            s = r["signals"][key]
            au = "—" if s["auroc"] is None else f"{s['auroc']:.3f}"
            lines.append(_line([g, name, _rate(s["wrong_flagged"]), _rate(s["right_flagged"]),
                                f"{au} ({s['auroc_items']}, {s['auroc_errors']})", _sel(s["selective_at_80"])]))
    return [*lines, ""]


def _workers(inp: Inputs) -> list[str]:
    lines = ["## Tokens and $ per instance, per worker (tune, dev)", "",
             "List price from the reported usage, cached calls counted.", "",
             *_head(["Length", "Worker", "Input tokens", "Output tokens", "$"])]
    for g in GROUPS:
        r = _by(inp.tune_score, g)
        for w in ("locate", "compile", "critic"):
            if r is None:
                lines.append(_line([g, w, NOT_RUN if inp.tune_score is None else NO_DATA, "—", "—"]))
                continue
            u = r["per_worker"][w]
            lines.append(_line([g, w, f"{u['prompt_tokens']:,.0f}", f"{u['completion_tokens']:,.0f}",
                                f"${u['usd']:.6f}"]))
    return [*lines, ""]


def _arm_cells(row: Mapping[str, Any] | None, scored: bool) -> list[str]:
    if row is None:
        return ["—", NO_DATA if scored else NOT_RUN, "—", "—", "—", "—"]
    return [str(row["n"]), exact_pct(row["correct_at_full_coverage"]), exact_pct(row["hard_fail"]),
            f"{row['prompt_tokens_per_instance']:,.0f}", f"{row['completion_tokens_per_instance']:,.0f}",
            f"${row['usd_per_instance']:.6f}"]


def _workers_row(w: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """The workers' row in an arm's shape: tokens and $ summed over the three workers."""
    if w is None:
        return None
    per = w["per_worker"].values()
    return {"n": w["n"], "correct_at_full_coverage": w["correct_at_full_coverage"], "hard_fail": w["hard_fail"],
            "prompt_tokens_per_instance": sum(u["prompt_tokens"] for u in per),
            "completion_tokens_per_instance": sum(u["completion_tokens"] for u in per),
            "usd_per_instance": w["usd_per_instance"]}


def _comparison(inp: Inputs) -> list[str]:
    lines = ["## Against the single call and the agent on the same instances (tune, dev)", "",
             "Each arm's row is on the instances the workers run scored that the arm also has (n says how many), "
             "from the existing runs' records replayed at $0: DeepSeek's retry baseline on the whole document "
             "(short documents only) and on the retrieval arm's top 5 pages, and the tool-calling agent with prompt "
             "v1. The row under it is the workers on exactly those instances; the workers on every instance they "
             "scored are in the first table.", "",
             *_head(["Length", "Arm", "n", "Correct @ full coverage", "Hard fails", "Input tokens", "Output tokens",
                     "$ / instance"])]
    s = inp.tune_score
    for g in GROUPS:
        for key, name in ARMS.items():
            pair = ((s or {}).get("comparisons") or {}).get(key) or {}
            row = next(iter(((pair.get("arm") or {}).get(g) or {}).values()), None)
            lines.append(_line([g, name, *_arm_cells(row, s is not None)]))
            lines.append(_line([g, PAIRED, *_arm_cells(_workers_row((pair.get("workers") or {}).get(g)),
                                                       s is not None)]))
    return [*lines, ""]


def _routes(inp: Inputs) -> list[str]:
    lines = ["## Routes (tune, counts)", ""]
    if inp.tune_score is None:
        return [*lines, NOT_RUN, ""]
    r = inp.tune_score["routes"]
    return [*lines, f"- Decisions: {r['decisions']}.", f"- Locate: {r['located']}.",
            f"- Critic: {r['critic_reasons']}; findings kept {r['findings_kept']}, dropped {r['findings_dropped']} "
            f"{r['findings_dropped_by']}.",
            f"- Repairs with the critic's findings: {r['repaired']} ({r['repair_before_after']}, before -> after).",
            f"- Replay from the cache: {r['replay_mismatches']} route mismatches, {r['cache_misses']} cache misses.",
            ""]


def _holdout(inp: Inputs) -> list[str]:
    lines = ["## Holdout, once (totals only)", ""]
    if inp.holdout_score is None:
        return [*lines, NOT_RUN, ""]
    t = inp.holdout_score["holdout_totals"]
    return [*lines, f"{t['correct']} of {t['n']} correct at full coverage, {t['hard_fail']} hard fails, "
                    f"{t['accepted']} accepted ({t['correct_of_accepted']} of them correct), {t['repaired']} repaired "
                    f"with the critic's findings, ${t['usd']:.6f} in all.", ""]


def _trace(inp: Inputs) -> list[str]:
    lines = ["## A critic finding that led to a fix", "",
             "Chosen by code: the first tune instance in sha256(label) order where the critic's kept findings started "
             "a repair and the output went from not correct to correct. IDs, codes and numbers only.", ""]
    if inp.tune_score is None:
        return [*lines, NOT_RUN, ""]
    f = inp.tune_score.get("critic_fix")
    if f is None:
        return [*lines, "No such instance.", ""]
    lines += [f"Instance `{f['label']}`, {f['model']}: {f['before']} -> {f['after']}.", "",
              *_head(["Step", "From", "To", "Reason", "Numbers"])]
    for t in f["transitions"]:
        nums = ", ".join(f"{k}={v}" for k, v in t.items() if k not in (*TRACE_KEYS, "tier"))
        lines.append(_line([str(t["step"]), t["from"], t["to"], t["reason"], nums]))
    lines += ["", *_head(["Review", "Reason", "Kept", "Dropped", "Score"])]
    for i, c in enumerate(f["critiques"], 1):
        lines.append(_line([str(i), c["reason"], str(c["kept"]), str(c["dropped"]), str(c["score"])]))
    lines += ["", *_head(["Run", "Worker", "Status", "All cached", "Input tokens", "Output tokens", "$"])]
    for i, a in enumerate(f["calls"], 1):
        lines.append(_line([str(i), a["kind"], a["status"], str(a["cached"]), str(a["prompt_tokens"]),
                            str(a["completion_tokens"]), f"${a['usd']:.6f}"]))
    return [*lines, ""]


def render(inp: Inputs) -> tuple[str, dict[str, Any]]:
    """The page and what it found (for the command's output)."""
    lines = ["# Workers on dev: locator, compiler, critic (generated by `utc dev-workers-report`, $0)", "",
             "Dev only: every rate carries its Wilson 95% interval on its item count, not clustered by utility. "
             "Holdout instances appear as counts only.", "",
             *_plan_section(inp), *_accuracy(inp), *_signals(inp), *_workers(inp), *_comparison(inp), *_routes(inp),
             *_holdout(inp), *_trace(inp)]
    facts = {"tune_planned": inp.tune_plan is not None, "tune_scored": inp.tune_score is not None,
             "holdout_planned": inp.holdout_plan is not None, "holdout_scored": inp.holdout_score is not None}
    return "\n".join(lines).rstrip("\n") + "\n", facts


def results_page(plan: Mapping[str, Any], summary: Mapping[str, Any]) -> str:
    """One run's ``results.md``: correct and hard fails by length (or the holdout's totals)."""
    lines = [f"# {plan['plan']} (generated by `utc dev-score --plan`, $0)", "",
             f"Run status `{summary['run']['status']}`; dev only, Wilson 95% on the instance count.", ""]
    if "holdout_totals" in summary:
        t = summary["holdout_totals"]
        return "\n".join([*lines, f"{t['correct']} of {t['n']} correct, {t['hard_fail']} hard fails (totals "
                                  "only)."]) + "\n"
    lines += _head(["Length", "n", "Correct @ full coverage", "Hard fails", "$ / instance"])
    for g, r in (summary.get("by_length") or {}).items():
        lines.append(_line([g, str(r["n"]), exact_pct(r["correct_at_full_coverage"]), exact_pct(r["hard_fail"]),
                            f"${r['usd_per_instance']:.6f}"]))
    return "\n".join(lines) + "\n"
