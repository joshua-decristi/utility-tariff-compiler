"""Code Mode's paid plans: the tool-calling agent's driver, limits and instances, with the five tools offered as one
``run_python`` tool whose programs run in a fresh container per instance. Each plan is written once before its run,
run by the existing runner (``utc dev-run --plan``; scored by ``utc dev-score --plan``), charged to the ``code_mode``
sub-budget, instances in sha256(label) order. The rules are stated in every plan before its run (``RULES``):

1. **smoke** (``build_smoke_plan``): the first ``SMOKE_N`` tune instances.
2. **tune** (``build_tune_plan``, once the smoke run is clean: ``smoke_clean``): every tune instance, long documents
   included.
3. **holdout** (``build_holdout_plan``, once the tune run is scored): the dev holdout instances, once, totals only.

The driver and its settings are the tool-calling agent's (its committed v0 tune plan), so the two arms differ in how
the tools are offered, not in the model. Worst case: $0.01 per job, as the agent's; every plan before the holdout
keeps the holdout's worst case out of the headroom it runs on.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tariff_compiler.agent import code_tool, plans, tools
from tariff_compiler.data.blobs import sha256_file
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.retrieval import index
from tariff_compiler.runs import lifecycle, preflight
from tariff_compiler.sandbox import container

EXPERIMENT = "code_mode"
SUB_BUDGET_USD = 1.50
PROMPT = "prereg/code-mode-prompt-v0.md"
PROMPT_VERSION = 0
SMOKE_N = 5
SMOKE_PLAN = ("prereg/code-mode-smoke-plan.json", "runs/code-mode-smoke")
TUNE_PLAN = ("prereg/code-mode-tune-plan.json", "runs/code-mode-tune")
HOLDOUT_PLAN = ("prereg/code-mode-holdout-plan.json", "runs/code-mode-holdout")
DRIVER_PLAN = plans.tune_plan(0)[0]  # the tool-calling agent's tune plan, whose model is the driver
RUN_DIRS = {"smoke": SMOKE_PLAN[1], "tune": TUNE_PLAN[1], "holdout": HOLDOUT_PLAN[1]}
SHRINK = {"smoke": [], "tune": [plans.LONG], "holdout": []}
_WHAT = {"smoke": f"Code Mode smoke run: the driver and run_python on the first {SMOKE_N} tune dev instances",
         "tune": "Code Mode tune run: the driver and run_python on every tune dev instance",
         "holdout": "Code Mode holdout run, once: the driver and run_python on the dev holdout"}

RULES: dict[str, Any] = {
    "order": "Smoke, then tune, then holdout, each run once. The tune plan is written only after a clean smoke run "
             "(completed, no job ended sandbox:*, no run_python call ended protocol_error, at least one job ended "
             "submitted); the holdout plan only after the tune run is scored. One prompt version, with no revision: "
             "a second tune run ($0.98) does not fit the sub-budget beside the first. The tune and holdout writers "
             "refuse prompt_changed when the prompt's sha256 is not the committed smoke plan's, and every plan's "
             "validator checks the file against its pinned sha256.",
    "worst_case": "Each job stops before any model call that would take its list-price spend past $0.01 (the loop's "
                  "check). The plan's worst case is $0.01 times its jobs. The runner holds it against min(slice_usd, "
                  "the code_mode sub-budget's headroom less reserve_usd). Sandbox time costs $0.",
    "shrink": "The smoke and the holdout are refused if they do not fit. Under --shrink, the tune run leaves out "
              "long-document instances still owing $, largest worst case first, until it fits. With the live "
              "code_mode cap of $1.50 untouched, all three fit whole.",
    "failure": "A run that ends without submit is a hard fail with no output (compile_failed), never retried "
               "shorter: limit:*, malformed_tool_call, unknown_tool, no_tool_call, truncated and call_*. A job that "
               "ends sandbox:start_failed, sandbox:host_failed or on a failed call leaves the run started, and one "
               "--resume on the same commit re-runs only those jobs. A job that ends sandbox:state_mismatch (a "
               "resumed job whose earlier programs, run again to restore their variables, printed differently) is a "
               "hard fail, counted on its own, and is not re-run. A smoke run in which no job ended submitted blocks "
               "the tune plan, and no prompt revision is allowed: Code Mode stops with no tune or holdout run, and "
               "the report gives the smoke run's end codes and counts. A smoke run that ends any job sandbox:*, or in "
               "which any run_python call ended protocol_error, blocks the tune plan: an honest program never forges "
               "sandbox frames, so a protocol error there points at a sandbox bug. A fix then needs a new plan "
               "naming the fix commit, charged to the rerun_reserve sub-budget. A fix that changes what a "
               "run_python call returns bumps HOST_V (or changes the guest, the docker arguments or the image), so "
               "the new smoke run's sandbox keys differ from the stale rows and its programs run again.",
    "holdout": "Run once, at the tune setting, reported as totals only.",
    "comparisons": [
        ["code-mode-all", "agent-v1-all", "two-sided", "Code Mode against the tool-calling agent"],
        ["code-mode-all", "b2-deepseek-short", "two-sided",
         "Code Mode against the single call, whole document (DeepSeek)"]],
}


def sandbox_settings() -> dict[str, Any]:
    """The sandbox every code-mode plan pins: the image, the guest, the docker arguments, the host code version and
    the limits, one container per instance."""
    return {"runtime": "docker", "context": "orbstack", "image": container.IMAGE_REF, "image_id": container.IMAGE_ID,
            "guest_sha256": container.GUEST_SHA256, "args_sha256": container.ARGS_SHA256,
            "host_v": code_tool.HOST_V, "per": "instance", "limits": container.Limits().as_json()}


def _agent_settings() -> dict[str, Any]:
    return {"limits": {"max_steps": plans.MAX_STEPS, "max_usd_per_instance": plans.MAX_USD,
                       "wall_clock_s": plans.WALL_CLOCK_S},
            "temperature": 0.0, "tools": [code_tool.NAME], "api": list(tools.TOOL_NAMES), "caps": plans.caps(),
            "index": index.VERSION}


def _plan(src: plans.Sources, kind: str, driver: str, rows: Sequence[Mapping[str, Any]], sel: dict[str, Any]
          ) -> dict[str, Any]:
    wc = plans.worst_case(len(rows), [driver])
    run_dir = RUN_DIRS[kind]
    reserve_usd = 0.0 if kind == "holdout" else plans.holdout_reserve(src)
    return {"plan": _WHAT[kind], "name": Path(run_dir).name, "run_dir": run_dir, "kind": kind, "experiment": EXPERIMENT,
            "split_sha256": src.bench.split["sha256"], "order": "sha256(label)",
            "instances": plans.instance_rows(rows), "selection": sel, "calls_per_instance": [{"model": driver}],
            "models": {driver: dict(plans.SETTINGS[driver])},
            "agent": {"prompt": {"path": PROMPT, "sha256": sha256_file(src.root / PROMPT), "version": PROMPT_VERSION},
                      **_agent_settings()},
            "sandbox": sandbox_settings(), "versions": dict(src.baselines_plan["versions"]),
            "v5_source": dict(src.baselines_plan["v5_source"]), "endpoint_check": plans.ENDPOINT_CHECK,
            "sub_budget_usd": SUB_BUDGET_USD, "worst_case_usd": wc, "slice_usd": plan_mod.ceil_cents(wc["total"]),
            "reserve_usd": reserve_usd, "shrink_order": list(SHRINK[kind]), "rules": dict(RULES), "run_once": True}


def build_smoke_plan(src: plans.Sources, driver: str) -> dict[str, Any]:
    rows, refused = src.checked()
    smoke = src.split(rows)[0][:SMOKE_N]
    sel = plans.selection(f"the first {SMOKE_N} tune instances (dev GT-R passing the dev check, holdout utilities "
                          "left out) in sha256(label) order", smoke, refused, 0)
    return _plan(src, "smoke", driver, smoke, sel)


def build_tune_plan(src: plans.Sources, driver: str) -> dict[str, Any]:
    rows, refused = src.checked()
    tune = src.split(rows)[0]
    sel = plans.selection("every tune instance (dev GT-R passing the dev check, holdout utilities left out), long "
                          "documents included; sha256(label) order", tune, refused, 0)
    return _plan(src, "tune", driver, tune, sel)


def build_holdout_plan(src: plans.Sources, driver: str) -> dict[str, Any]:
    rows, refused = src.checked()
    hold = src.split(rows)[1]
    sel = plans.selection("every dev holdout instance passing the dev check; sha256(label) order; reported as totals "
                          "only", hold, refused, len(hold))
    return _plan(src, "holdout", driver, hold, sel)


def validate_code_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    """Problems that make a code-mode plan unrunnable (codes only)."""
    problems = plans.common_problems(plan, root, split_sha256, experiment=EXPERIMENT, rules=RULES)
    agent = plan.get("agent") or {}
    pr = agent.get("prompt") or {}
    if pr.get("path") != PROMPT or pr.get("version") != PROMPT_VERSION:
        problems.append("prompt_not_code_mode")
    elif bad := preflight.prompt_problem(pr, root):
        problems.append(bad)
    if {k: v for k, v in agent.items() if k != "prompt"} != _agent_settings():
        problems.append("agent_settings_changed")
    if plan.get("sandbox") != sandbox_settings():
        problems.append("sandbox_settings_changed")
    if plan.get("endpoint_check") != plans.ENDPOINT_CHECK:
        problems.append("endpoints_changed")
    kind = plan.get("kind")
    if kind not in RUN_DIRS or plan.get("run_dir") != RUN_DIRS[str(kind)]:
        problems.append("run_dir_invalid")
    models = [str(c.get("model")) for c in plan.get("calls_per_instance", [])]
    if plan.get("worst_case_usd") != plans.worst_case(len(plan.get("instances", [])), models):
        problems.append("worst_case_mismatch")
    if kind in SHRINK and plan.get("shrink_order") != SHRINK[str(kind)]:
        problems.append("shrink_order_invalid")
    return problems


def driver(root: Path) -> str:
    """The tool-calling agent's driver, as its committed v0 tune plan names it."""
    plan = plans.read_json(root / DRIVER_PLAN)
    if plan is None:
        raise preflight.RunRefused("driver_plan_missing", DRIVER_PLAN)
    return str(plan["calls_per_instance"][0]["model"])


def smoke_clean(root: Path) -> bool:
    """The smoke run completed, ended no job ``sandbox:*``, had no ``run_python`` call end ``protocol_error``, and
    ended at least one job ``submitted``."""
    run_dir = root / SMOKE_PLAN[1]
    summary = plans.read_json(run_dir / lifecycle.SUMMARY)
    if not lifecycle.completed(lifecycle.read_marker(run_dir)) or summary is None:
        return False
    by = list(summary.get("by_model", {}).values())
    sandbox_end = any(n for m in by for end, n in m.get("ends", {}).items() if end.startswith("sandbox:"))
    protocol = any(m.get("sandbox", {}).get("status", {}).get("protocol_error", 0) for m in by)
    submitted = any(m.get("ends", {}).get("submitted", 0) >= 1 for m in by)
    return submitted and not sandbox_end and not protocol


def check_prompt_unchanged(root: Path, plan_files: Sequence[str]) -> None:
    """Refuses ``prompt_changed`` unless the prompt file is the one each committed plan of ``plan_files`` pinned."""
    now = sha256_file(root / PROMPT) if (root / PROMPT).is_file() else None
    for f in plan_files:
        if now != plans.read_json(root / f)["agent"]["prompt"]["sha256"]:
            raise preflight.RunRefused("prompt_changed", f)
