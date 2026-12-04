"""``docs/dev-agent.md`` and each agent run's ``results.md``, from committed files only (plans, scores, the
equal-spend decision): nothing is re-scored here. A run not made yet reads 'not run yet', and a prompt revision the
shrink order dropped says so; an equal-spend baseline the rule declined reads 'no equal-spend baseline'; a scored
run that holds no row for a length group (long documents shrunk away, or no existing single call on them) reads 'no
data'. Every rate is dev, with its Wilson 95% interval on the instance count; holdout appears as counts only.

``render_code_mode`` writes ``docs/dev-code-mode.md`` the same way, from the Code Mode plans, run summaries and
scores, the tool-calling agent's tune scores and the sandbox check.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler.agent import code_plans, plans
from tariff_compiler.agent import prompt as prompt_mod
from tariff_compiler.diagnosis.report import DROPPED
from tariff_compiler.runs import lifecycle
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


# --- Code Mode -------------------------------------------------------------------------------------------------------

CHECK = "runs/code-mode-sandbox/check.json"
CODE_KINDS = ("smoke", "tune", "holdout")
CODE_COLUMNS = ("Correct @ full coverage", "Hard fails", "Turns / instance", "Tool calls / instance",
                "run_python calls / instance", "Input tokens / instance", "Output tokens / instance", "$ / instance")
# Every code a run_python call can end with, or one of its API calls can be refused or fail with: always listed, so a
# code that never fired reads 0.
STATUSES = ("ok", "error", "submitted", "limit_steps", "timeout", "cpu_limit", "memory_limit", "exited",
            "protocol_error", "code_too_long", "start_failed", "host_failed", "cache_miss", "state_mismatch")
REFUSALS = ("unknown_tool", "malformed_tool_call", "result_cut")
TOOL_ERRORS = ("no_such_page", "unknown_load", "not_runnable", "engine_error")
CONTAINER_ROWS = (("containers", "containers started"), ("resets", "sandbox resets"), ("rebuilds", "rebuilds"))
PERSISTENCE = ("Each instance runs in one container whose variables persist between its run_python calls (as a page "
               "read once stays in the tool-calling agent's context), except after a call stopped by a limit or a "
               "crash, which resets them; resets are counted in the sandbox table.")
AGENT_VERSIONS = (1, 0)


@dataclass(frozen=True)
class CodeModeInputs:
    """The committed files the Code Mode page is made from (None where a file does not exist yet)."""

    runs: Mapping[str, tuple[Mapping[str, Any] | None, Mapping[str, Any] | None, Mapping[str, Any] | None]]
    """kind -> (plan, run summary, score)"""
    agent: Mapping[int, Mapping[str, Any] | None]  # the tool-calling agent's tune score, by prompt version
    driver: str | None  # the driver, as the tool-calling agent's v0 tune plan names it
    check: Mapping[str, Any] | None

    @classmethod
    def read(cls, root: Path) -> CodeModeInputs:
        plan_files = {"smoke": code_plans.SMOKE_PLAN, "tune": code_plans.TUNE_PLAN, "holdout": code_plans.HOLDOUT_PLAN}
        runs = {k: (_read(root / f), _read(root / d / lifecycle.SUMMARY), _read(root / d / "score.json"))
                for k, (f, d) in plan_files.items()}
        agent = {v: _read(root / plans.tune_plan(v)[1] / "score.json") for v in AGENT_VERSIONS}
        driver_plan = _read(root / code_plans.DRIVER_PLAN)
        return cls(runs, agent, None if driver_plan is None else str(driver_plan["calls_per_instance"][0]["model"]),
                   _read(root / CHECK))


def _code_cells(row: Mapping[str, Any] | None, *, code_mode: bool, scored: bool) -> list[str]:
    if row is None:
        return [NO_DATA if scored else NOT_RUN] + ["—"] * (len(CODE_COLUMNS) - 1)
    c = _cells(row)  # correct, hard fails, steps, input tokens, output tokens, $

    def num(key: str) -> str:
        v = row.get(key)
        return "—" if v is None else f"{v:g}"

    tool_calls = num("api_calls_per_instance") if code_mode else num("steps_per_instance")
    run_python = num("steps_per_instance") if code_mode else "—"
    return [c[0], c[1], num("turns_per_instance"), tool_calls, run_python, c[3], c[4], c[5]]


def _sandbox_block(inp: CodeModeInputs) -> Mapping[str, Any] | None:
    for k in CODE_KINDS:
        plan = inp.runs[k][0]
        if plan is not None:
            return dict(plan["sandbox"])
    return inp.check


def _counts(summary: Mapping[str, Any] | None) -> dict[str, int] | None:
    """A run summary's sandbox counts summed over its models, one number per row of the refusal table."""
    if summary is None:
        return None
    out: dict[str, int] = {}
    for m in (summary.get("by_model") or {}).values():
        sb = m.get("sandbox") or {}
        for group in ("status", "refusals", "tool_errors"):
            for code, n in (sb.get(group) or {}).items():
                key = "engine_error" if group == "tool_errors" and str(code).startswith("engine_error") else code
                out[f"{group}:{key}"] = out.get(f"{group}:{key}", 0) + int(n)
        for key, _ in CONTAINER_ROWS:
            out[key] = out.get(key, 0) + int(sb.get(key, 0))
    return out


def _code_sandbox(inp: CodeModeInputs) -> list[str]:
    lines = ["## Sandbox", ""]
    block = _sandbox_block(inp)
    if block is None:
        lines.append(f"Image: {NOT_RUN}.")
    else:
        lim = block["limits"]
        lines += [f"- Image `{block['image']}` (`{block['image_id']}`), pulled once and pinned; Docker on OrbStack "
                  "with no network, a read-only root, no mounts and no host environment.",
                  "- One fresh container per instance, never reused across instances, always removed.",
                  f"- Limits per container: {lim['cpus']} CPU, {lim['memory_mib']} MiB with no swap, {lim['pids']} "
                  f"processes, {lim['cpu_hard_s']} s of CPU. Per run_python call: {lim['cpu_s']} s of CPU, "
                  f"{lim['wall_s']} s of wall clock, {lim['output_chars']:,} printed characters returned, "
                  f"{lim['code_chars']:,} characters of code, frames of {lim['frame_bytes']:,} bytes."]
    chk = inp.check
    lines.append(f"- Isolation check (`{CHECK}`): " + (NOT_RUN if chk is None else
                 f"{chk['passed']} of {chk['total']} probes passed; median container start {chk['median_start_ms']} "
                 "ms."))
    lines += ["", "| Run | Containers started | Sandbox resets | Rebuilds |", "| --- | --- | --- | --- |"]
    for k in CODE_KINDS:
        c = _counts(inp.runs[k][1])
        lines.append(_line([k, NOT_RUN, "—", "—"] if c is None else [k, *(str(c[key]) for key, _ in CONTAINER_ROWS)]))
    return [*lines, ""]


def _by(score: Mapping[str, Any] | None, path: tuple[str, ...], group: str, model: str | None
        ) -> Mapping[str, Any] | None:
    """The row for ``group`` and ``model`` under ``path`` in a score, or None."""
    node: Any = score
    for key in path:
        node = (node or {}).get(key)
    if node is None or model is None:
        return None
    row: Mapping[str, Any] | None = (node.get(group) or {}).get(model)
    return row


def _code_comparison(inp: CodeModeInputs) -> list[str]:
    tune = inp.runs["tune"][2]
    driver = inp.driver
    lines = ["## Code Mode against tool calls (tune, dev)", "",
             "Code Mode and the tool-calling agent run the same driver with the same limits on the tune instances; "
             "the single call is the driver's retry baseline (B2, sample 0) from the existing runs on the same "
             "instances. Tool calls count every call to search, read_page, check, bill or submit, refused and failed "
             "ones included (for Code Mode, those its programs made). $ is list price from the reported usage, cached "
             "calls counted. " + PERSISTENCE, "",
             _line(["Length", "Arm", "n", *CODE_COLUMNS]), _line(["---"] * (len(CODE_COLUMNS) + 3))]
    for g in GROUPS:
        arms: list[tuple[str, Mapping[str, Any] | None, bool, bool]] = [
            ("Code Mode, every tune instance", _by(tune, ("by_length",), g, driver), True, tune is not None),
            ("Code Mode on the agent v1 instances", _by(tune, ("vs_agent", "agent-tune-v1", "code_mode"), g, driver),
             True, tune is not None)]
        arms += [(f"Agent, prompt v{v}", _by(inp.agent[v], ("by_length",), g, driver), False, inp.agent[v] is not None)
                 for v in AGENT_VERSIONS]
        arms.append(("Single call (B2)", _by(tune, ("single_call",), g, driver), False, tune is not None))
        for name, row, code_mode, scored in arms:
            lines.append(_line([g, name, str(row["n"]) if row else "—",
                                *_code_cells(row, code_mode=code_mode, scored=scored)]))
    return [*lines, ""]


def _paired(inp: CodeModeInputs) -> list[str]:
    tune = inp.runs["tune"][2]
    lines = ["## Paired, on the same instances (tune, dev)", "",
             "Correct at full coverage on the instances both runs scored. The exact McNemar p (two-sided) is "
             "descriptive.", "",
             "| Against | n | Both | Code Mode only | Agent only | Neither | McNemar p |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for v in AGENT_VERSIONS:
        name = Path(plans.tune_plan(v)[1]).name
        pair = None if tune is None else (tune.get("vs_agent") or {}).get(name)
        if pair is None:
            lines.append(_line([f"Agent, prompt v{v}", NO_DATA if tune is not None else NOT_RUN, *["—"] * 5]))
            continue
        p = pair["paired"]
        lines.append(_line([f"Agent, prompt v{v}", str(pair["common_n"]), str(p["both"]), str(p["code_only"]),
                            str(p["agent_only"]), str(p["neither"]), f"{p['mcnemar_p']:.4f}"]))
    return [*lines, ""]


def _code_holdout(inp: CodeModeInputs) -> list[str]:
    lines = ["## Holdout, once (totals only)", ""]
    score = inp.runs["holdout"][2]
    if score is None:
        return [*lines, NOT_RUN, ""]
    for m, r in ((score.get("holdout_totals") or {}).get("all") or {}).items():
        lines.append(f"- {m}: {r['correct']} of {r['n']} correct at full coverage, {r['hard_fail']} hard fails, "
                     f"${r['usd_per_instance']:.6f} per instance.")
    return [*lines, ""]


def _refusals(inp: CodeModeInputs) -> list[str]:
    counts = {k: _counts(inp.runs[k][1]) for k in CODE_KINDS}
    kinds = {"status": "status", "refusals": "refusal", "tool_errors": "tool error"}
    rows = [(f"{group}:{c}", c, kinds[group]) for group, codes in
            (("status", STATUSES), ("refusals", REFUSALS), ("tool_errors", TOOL_ERRORS)) for c in codes]
    known = {key for key, _, _ in rows} | {key for key, _ in CONTAINER_ROWS}
    # a code outside the closed list still gets its own row, so no count is dropped
    extra = sorted({key for c in counts.values() if c for key in c} - known)
    rows += [(key, key.split(":", 1)[1], kinds[key.split(":", 1)[0]]) for key in extra]
    rows += [(key, name, "count") for key, name in CONTAINER_ROWS]
    lines = ["## Sandbox refusals and failures", "",
             "Per run_python call: its status. Per API call inside a program: a refusal (the call was not run) or a "
             "tool error (the tool ran and reported one). Counted from the run summaries' codes.", "",
             _line(["Code", "Kind", *CODE_KINDS]), _line(["---"] * (len(CODE_KINDS) + 2))]
    for key, name, kind in rows:
        lines.append(_line([f"`{name}`" if kind != "count" else name, kind,
                            *(NOT_RUN if counts[k] is None else str(counts[k].get(key, 0)) for k in CODE_KINDS)]))
    return [*lines, ""]


def render_code_mode(inp: CodeModeInputs) -> tuple[str, dict[str, Any]]:
    """``docs/dev-code-mode.md`` and what it found (for the command's output)."""
    lines = ["# Code Mode on dev (generated by `utc dev-code-mode-report`, $0)", "",
             "Dev only: every rate is correct at full coverage (or hard fails) with its Wilson 95% interval on the "
             "instance count, not clustered by utility. Holdout instances appear as counts only. The model gets one "
             "tool, run_python, whose programs call the tool-calling agent's five tools as Python functions inside a "
             "sandbox; only what a program prints comes back.", "",
             *_code_sandbox(inp), *_code_comparison(inp), *_paired(inp), *_code_holdout(inp), *_refusals(inp)]
    facts = {"runs": {k: inp.runs[k][2] is not None for k in CODE_KINDS},
             "agent_scored": sorted(v for v, s in inp.agent.items() if s is not None),
             "check": None if inp.check is None else f"{inp.check['passed']}/{inp.check['total']}"}
    return "\n".join(lines).rstrip("\n") + "\n", facts
