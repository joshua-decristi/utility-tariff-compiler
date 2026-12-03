"""The agent's paid plans, each written once before its run and run by the existing runner (``utc dev-run --plan``;
scored by ``utc dev-score --plan``), every call charged to the ``agent`` sub-budget, instances in sha256(label) order
(a run its ceiling stops is a fair prefix). Each plan states its rules before its run (``RULES``):

1. **driver choice** (``build_driver_plan``): the first ``DRIVER_N`` tune instances (dev, passing the dev check,
   holdout utilities left out) on each model of ``MODELS``, prompt v0.
2. **tune** (``build_tune_plan``, after the driver-choice run is scored; ``choose_driver``): the driver on every tune
   instance, long documents included, prompt v0; then at most ``prompt.MAX_REVISION`` revisions, each one new prompt
   file and one plan built the same way (``build_tune_plan`` with its version).
3. **holdout** (``build_holdout_plan``; ``choose_prompt``): the driver and the final prompt on the holdout instances,
   once.
4. **equal-spend baseline**, last, once the holdout run has completed (``build_equal_spend_plan``;
   ``equal_spend_decision``): 3 samples of the driver's retry baseline on every tune instance, or 'no equal-spend
   baseline'.

Worst case: a job (an instance and a model) stops before any call that would take its list-price spend past
``MAX_USD``, so the plan's worst case is ``MAX_USD`` times its jobs (the equal-spend plan: B2's, as every single-call
plan). Every plan before the holdout keeps ``reserve_usd`` (the holdout's worst case) out of the headroom it runs on.
The runs go in this order so that money runs short for the steps the shrink order gives up first (``RULES['shrink']``).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import paths
from tariff_compiler.agent import prompt as prompt_mod
from tariff_compiler.agent import tools
from tariff_compiler.bench.plan import DEEPSEEK, GLM, MODEL_SETTINGS
from tariff_compiler.compiler import prompt as ir_prompt
from tariff_compiler.compiler.baselines import BASELINES
from tariff_compiler.data.blobs import sha256_file
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.llm.models import price_for
from tariff_compiler.retrieval import index
from tariff_compiler.runs import preflight

EXPERIMENT = "agent"
SUB_BUDGET_USD = 1.50
MODELS = (GLM, DEEPSEEK, plan_mod.QWEN)
SETTINGS: dict[str, dict[str, Any]] = {GLM: MODEL_SETTINGS[GLM], DEEPSEEK: MODEL_SETTINGS[DEEPSEEK],
                                       plan_mod.QWEN: plan_mod.QWEN_SETTINGS}
DRIVER_N = 10
MAX_STEPS = 20
MAX_USD = 0.01  # list-price $ per (instance, model) job
WALL_CLOCK_S = 600.0
SAMPLES = 3  # the equal-spend baseline: the existing self-consistency's cap
SAMPLE_TEMPERATURE = 0.7  # samples 1 and up, as the existing self-consistency samples were drawn
# Every pinned endpoint was checked on the public endpoints listing (no key) for tool calls; none had to change.
ENDPOINT_CHECK = {"read_at": "2026-12-03T05:54Z", "source": "https://openrouter.ai/api/v1/models/<id>/endpoints",
                  "tools": {m: {"endpoint": price_for(m).endpoint, "tools": True, "tool_choice": True} for m in MODELS}}

DRIVER_PLAN = ("prereg/agent-driver-plan.json", "runs/agent-driver")
HOLDOUT_PLAN = ("prereg/agent-holdout-plan.json", "runs/agent-holdout")
EQUAL_SPEND_PLAN = ("prereg/agent-equal-spend-plan.json", "runs/agent-equal-spend")
DECISION = "runs/agent-equal-spend/decision.json"


def tune_plan(version: int) -> tuple[str, str]:
    """The tune plan and run directory of prompt ``version``."""
    return f"prereg/agent-tune-v{version}-plan.json", f"runs/agent-tune-v{version}"


RUN_DIRS = frozenset({DRIVER_PLAN[1], HOLDOUT_PLAN[1], *(tune_plan(v)[1] for v in range(prompt_mod.MAX_REVISION + 1))})
LONG, WHOLE_RUN = "long_documents", "whole_run"

RULES = {
    "driver": "The driver is the model with the most valid submissions on the driver-choice instances (a run that ends "
              "with submit and whose program passes V0 schema and V1 invariants); a tie goes to the model whose run "
              "was charged less (the ledger's charge, as the run records hold it); a tie in $ goes to the earlier "
              "model in the plan's model order. `utc plan-agent-tune` applies this rule to the committed "
              "driver-choice score and writes the tune plan.",
    "prompt": "The first tune run uses prereg/agent-prompt-v0.md. At most two revisions (v1, v2), each a new prompt "
              "file committed before its run and holding no text from any bench document (no prompt line of 40 or "
              "more characters found word for word on a document page: `utc plan-agent-revision` counts and "
              "refuses), each run on the same tune instances and judged on tune only. The final prompt is the "
              "version whose completed tune run has the most instances correct at full coverage on the instances "
              "every compared run scored; a tie goes to the earlier version.",
    "holdout": "Once the final prompt is fixed, `utc plan-agent-holdout` writes the holdout plan: the driver and the "
               "final prompt on the dev holdout instances, run once; nothing is revised afterwards. Holdout results "
               "are reported as totals only.",
    "equal_spend": "Once the holdout run has completed, `utc plan-agent-baseline` decides at $0: if the agent's mean "
                   "list-price $ per instance is more than 3 times the driver's single-call retry baseline (B2, "
                   "sample 0 of the existing runs) mean $ per instance, both means taken on the same instances (the "
                   "tune instances the v0 run scored that also have a scored single call of the driver; for DeepSeek "
                   "or Qwen, which have no long single call, the short ones only; cached calls counted), or the "
                   "baseline's worst case without its long-document instances (a job the response cache replays "
                   "whole counts $0) does not fit the agent sub-budget's headroom, or the baseline would pay for some "
                   "instance but none is left once its shrink has left out the long-document instances that do not "
                   "fit (the run would only replay samples that already exist), the report says 'no equal-spend "
                   "baseline'. Otherwise it writes the equal-spend plan: 3 samples of the driver's retry "
                   "baseline (sample 0 at temperature 0, samples 1 and 2 at 0.7, as the existing self-consistency "
                   "samples) on every tune instance; samples the existing runs already made replay from the cache at "
                   "$0, so only the instances that lack self-consistency are paid for (for GLM: the long tune "
                   "instances). The output is the existing behavioural-majority selection among the 3.",
    "worst_case": "Each (instance, model) job stops before any model call that would take its list-price spend past "
                  "max_usd_per_instance, so a job costs at most that; worst_case_usd is that cap times the jobs. The "
                  "runner holds it against min(slice_usd, the agent sub-budget's headroom less reserve_usd), "
                  "reserve_usd being the holdout run's worst case for every run before the holdout and 0 after it. "
                  "A resume counts the jobs it keeps as they were at $0.",
    "failure": "A run that ends without submit (a step, $ or wall-clock limit, a malformed tool call, an unknown tool, "
               "a reply with no tool call or cut at max_tokens, a failed call) has no output: compile_failed, a hard "
               "fail, never retried shorter. A submitted program that fails V0 or V1 is scored as it is (a hard "
               "fail). A provider outage (HTTP 5xx or no endpoint) is retried once by --resume, as for the existing "
               "arms; finished jobs replay from the cache at $0.",
    "shrink": "Shrink order across the agent work: the equal-spend baseline on long documents first; then the second "
              "prompt revision; then long documents on the driver's most expensive runs. It holds by the order of "
              "the runs: driver choice, the v0 tune run, at most two revisions, the holdout, then the equal-spend "
              "baseline (`utc plan-agent-revision` refuses once the holdout plan is written; `utc "
              "plan-agent-baseline` refuses until the holdout run has completed). A later step runs only on what "
              "the earlier ones left, so money runs short for it first. Under --shrink, a plan whose shrink_order is "
              "['long_documents'] leaves out its long-document instances still owing $, largest worst case first, "
              "until its worst case fits (the equal-spend baseline; a tune run only when it does not fit even with "
              "every later step given up); the second revision's shrink_order is ['whole_run']: it is refused "
              "instead (reported as not run); a plan with no shrink_order is refused when it does not fit.",
}


@dataclass(frozen=True)
class Sources:
    """What the plans are built from: the pinned bench, the dev-holdout utilities and the baselines plan (whose
    versions and V5 source every agent plan records, and whose prompt the equal-spend baseline sends)."""

    bench: preflight.Bench
    holdout_utilities: frozenset[str]
    baselines_plan: Mapping[str, Any]
    root: Path = paths.ROOT

    def checked(self) -> tuple[list[dict[str, Any]], int]:
        """``preflight.dev_checked`` in sha256(label) order."""
        kept, refused = preflight.dev_checked(self.bench)
        return sorted(kept, key=lambda r: plan_mod.sha_order(r["label"])), refused

    def split(self, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """(tune rows, holdout rows), each in the order given."""
        hold = [r for r in rows if str(r["eiaid"]) in self.holdout_utilities]
        return [r for r in rows if str(r["eiaid"]) not in self.holdout_utilities], hold


_INSTANCE_KEYS = ("label", "eiaid", "doc_sha256", "complexity", "approx_tokens", "n_pages")


def instance_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{k: r[k] for k in _INSTANCE_KEYS} for r in rows]


def selection(rule: str, rows: Sequence[Mapping[str, Any]], refused: int, holdout: int) -> dict[str, Any]:
    return {"rule": rule, "n": len(rows), "refused_by_dev_check": refused,
            "long": sum(preflight.group_of(r) == "long" for r in rows), "docs": len({r["doc_sha256"] for r in rows}),
            "utilities": len({str(r["eiaid"]) for r in rows}), "holdout_instances": holdout}


def worst_case(n_instances: int, models: Sequence[str]) -> dict[str, float]:
    by = {m: round(n_instances * MAX_USD, 6) for m in sorted(models)}
    return by | {"total": round(sum(by.values()), 6)}


@dataclass(frozen=True)
class _Spec:
    """What sets one agent plan apart from another."""

    kind: str  # driver | tune | holdout
    version: int  # the prompt's
    models: Sequence[str]
    rows: list[dict[str, Any]]
    selection: dict[str, Any]
    reserve_usd: float
    shrink: Sequence[str]


def _plan(src: Sources, spec: _Spec) -> dict[str, Any]:
    path = prompt_mod.path_of(spec.version)
    wc = worst_case(len(spec.rows), spec.models)
    return {"kind": spec.kind, "experiment": EXPERIMENT, "split_sha256": src.bench.split["sha256"],
            "order": "sha256(label)", "instances": instance_rows(spec.rows), "selection": spec.selection,
            "calls_per_instance": [{"model": m} for m in spec.models],
            "models": {m: dict(SETTINGS[m]) for m in spec.models},
            "agent": {"prompt": {"path": path, "sha256": sha256_file(src.root / path), "version": spec.version},
                      "limits": {"max_steps": MAX_STEPS, "max_usd_per_instance": MAX_USD,
                                 "wall_clock_s": WALL_CLOCK_S},
                      "temperature": 0.0, "tools": list(tools.TOOL_NAMES), "caps": caps(), "index": index.VERSION},
            "versions": dict(src.baselines_plan["versions"]), "v5_source": dict(src.baselines_plan["v5_source"]),
            "endpoint_check": ENDPOINT_CHECK, "sub_budget_usd": SUB_BUDGET_USD, "worst_case_usd": wc,
            "slice_usd": plan_mod.ceil_cents(wc["total"]), "reserve_usd": spec.reserve_usd,
            "shrink_order": list(spec.shrink), "rules": dict(RULES), "run_once": True}


def caps() -> dict[str, int]:
    return {"search_k": tools.SEARCH_K, "query_chars": tools.QUERY_CHARS, "page_chars": tools.PAGE_CHARS,
            "result_chars": tools.RESULT_CHARS, "max_problems": tools.MAX_PROBLEMS}


def holdout_reserve(src: Sources) -> float:
    """The holdout run's worst case: what every plan before it keeps out of the headroom it runs on."""
    rows, _ = src.checked()
    return round(len(src.split(rows)[1]) * MAX_USD, 6)


def build_driver_plan(src: Sources) -> dict[str, Any]:
    rows, refused = src.checked()
    tune = src.split(rows)[0][:DRIVER_N]
    sel = selection(f"the first {DRIVER_N} tune instances (dev GT-R passing the dev check, holdout utilities left "
                     "out) in sha256(label) order", tune, refused, 0)
    return {"plan": f"Agent driver choice: prompt v0 on {DRIVER_N} tune dev instances with each of GLM, DeepSeek and "
                    "Qwen", "name": "agent-driver", "run_dir": DRIVER_PLAN[1],
            **_plan(src, _Spec("driver", 0, MODELS, tune, sel, holdout_reserve(src), []))}


def choose_driver(by_model: Mapping[str, Mapping[str, Any]], order: Sequence[str] = MODELS) -> str:
    """The driver by ``RULES['driver']``: most valid submissions, then the smaller charge, then the model order."""
    return min(by_model, key=lambda m: (-int(by_model[m]["valid"]), float(by_model[m]["charged_usd"]), order.index(m)))


def build_tune_plan(src: Sources, driver: str, version: int, driver_choice: Mapping[str, Any]) -> dict[str, Any]:
    """The driver on every tune instance with prompt ``version``; the second revision is shrunk as a whole run."""
    rows, refused = src.checked()
    tune = src.split(rows)[0]
    sel = selection("every tune instance (dev GT-R passing the dev check, holdout utilities left out), long "
                     "documents included; sha256(label) order", tune, refused, 0)
    shrink = [WHOLE_RUN] if version == prompt_mod.MAX_REVISION else [LONG]
    return {"plan": f"Agent tune run: the driver on every tune dev instance, prompt v{version}",
            "name": f"agent-tune-v{version}", "run_dir": tune_plan(version)[1],
            **_plan(src, _Spec("tune", version, [driver], tune, sel, holdout_reserve(src), shrink)),
            "driver_choice": dict(driver_choice)}


def choose_prompt(correct_by_version: Mapping[int, int]) -> int:
    """The final prompt by ``RULES['prompt']``: the most correct on the common instances; a tie to the earlier."""
    return min(correct_by_version, key=lambda v: (-correct_by_version[v], v))


def build_holdout_plan(src: Sources, driver: str, version: int, prompt_choice: Mapping[str, Any]) -> dict[str, Any]:
    rows, refused = src.checked()
    hold = src.split(rows)[1]
    sel = selection("every dev holdout instance passing the dev check; sha256(label) order; reported as totals only",
                     hold, refused, len(hold))
    return {"plan": f"Agent holdout run, once: the driver and the final prompt v{version} on the dev holdout",
            "name": "agent-holdout", "run_dir": HOLDOUT_PLAN[1],
            **_plan(src, _Spec("holdout", version, [driver], hold, sel, 0.0, [])),
            "prompt_choice": dict(prompt_choice)}


# --- the equal-spend baseline ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class BaselineFit:
    """The equal-spend plan's worst case against the room: whole, without its long-document instances (the shrink
    order drops those first), and how many instances it would pay for (a job the cache does not replay whole), in
    all and among those its shrink keeps."""

    worst_usd: float
    short_worst_usd: float
    paid: int
    paid_kept: int


def equal_spend_decision(agent_mean_usd: float, single_mean_usd: float | None, fit: BaselineFit,
                         room_usd: float) -> dict[str, Any]:
    """``RULES['equal_spend']`` on its numbers: 'run' or 'no_equal_spend_baseline' with the reason. The baseline's
    long documents go first under its shrink order, so its worst case without them must fit; and when it would pay
    for some instance, at least one such instance must stay after the shrink, or the run would only replay the
    samples that already exist."""
    three = None if single_mean_usd is None else round(SAMPLES * single_mean_usd, 9)
    reason = ""
    if three is None:
        reason = "no_single_call_cost"
    elif agent_mean_usd > three + 1e-12:
        reason = "agent_costs_more_than_3_single_calls"
    elif fit.short_worst_usd > room_usd or (fit.paid > 0 and fit.paid_kept == 0):
        reason = "baseline_does_not_fit_the_sub_budget"
    return {"decision": "no_equal_spend_baseline" if reason else "run", "reason": reason,
            "agent_mean_usd": round(agent_mean_usd, 9), "three_single_calls_usd": three,
            "baseline_worst_usd": round(fit.worst_usd, 6), "baseline_short_worst_usd": round(fit.short_worst_usd, 6),
            "paid_instances": fit.paid, "paid_instances_fitting": fit.paid_kept, "room_usd": round(room_usd, 6),
            "rule": RULES["equal_spend"]}


def build_equal_spend_plan(src: Sources, driver: str, prompt_est: Callable[[dict[str, Any]], int]) -> dict[str, Any]:
    """The driver's retry baseline, samples 0..2, on every tune instance; built from the baselines plan's prompt,
    versions and V5 source. ``prompt_est``: an instance row's first-prompt estimate (whole document). It runs after
    the holdout, so it keeps nothing back."""
    baselines_plan = src.baselines_plan
    rows, refused = src.checked()
    tune = src.split(rows)[0]
    insts = [i | {"prompt_tokens_est": prompt_est(r)} for i, r in zip(instance_rows(tune), tune, strict=True)]
    settings = {driver: dict(SETTINGS[driver])}
    calls = [{"model": driver, "sample_index": s, "temperature": 0.0 if s == 0 else SAMPLE_TEMPERATURE}
             for s in range(SAMPLES)]
    one = plan_mod.worst_by_model(insts, [driver], settings, baselines_plan["prompt"]["retry_overhead_tokens_est"])
    wc = {driver: round(SAMPLES * one[driver], 6), "total": round(SAMPLES * one[driver], 6)}
    sel = selection("every tune instance (dev GT-R passing the dev check, holdout utilities left out); sha256(label) "
                     "order", tune, refused, 0)
    return {"plan": f"Equal-spend baseline: {SAMPLES} samples of the driver's retry baseline (B1 and B2) on every tune "
                    "dev instance", "name": "agent-equal-spend", "run_dir": EQUAL_SPEND_PLAN[1],
            "experiment": EXPERIMENT, "split_sha256": src.bench.split["sha256"], "baselines": list(BASELINES),
            "max_schema_retries": plan_mod.MAX_SCHEMA_RETRIES, "samples": SAMPLES, "order": "sha256(label)",
            "prompt": dict(baselines_plan["prompt"]), "versions": dict(baselines_plan["versions"]),
            "v5_source": dict(baselines_plan["v5_source"]), "selection": sel, "instances": insts,
            "calls_per_instance": calls, "models": settings, "sub_budget_usd": SUB_BUDGET_USD, "worst_case_usd": wc,
            "slice_usd": min(plan_mod.ceil_cents(wc["total"]), SUB_BUDGET_USD),
            "cached_jobs_free": True, "shrink_order": [LONG], "rules": dict(RULES), "run_once": True}


# --- validation -----------------------------------------------------------------------------------------------------

def _settings_problems(model: str, settings: dict[str, Any]) -> list[str]:
    return [] if settings == SETTINGS.get(model) else [f"model_settings_not_pinned:{model}"]


def common_problems(plan: Mapping[str, Any], root: Path, split_sha256: str, *, experiment: str = EXPERIMENT,
                    rules: Mapping[str, Any] = RULES) -> list[str]:
    """The rules every agent plan shares: ``experiment`` and split, pinned models and settings, sha256(label) order,
    the stated ``rules``, the sub-budget, a slice that fits it, and no instance on the wrong side of the holdout."""
    from tariff_compiler import holdout

    problems = preflight.identity_problems(dict(plan), experiment, split_sha256)
    models = [c.get("model") for c in plan.get("calls_per_instance", [])]
    settings = plan.get("models") or {}
    problems += preflight.model_problems([str(m) for m in dict.fromkeys(models)], lambda m: settings.get(m) or {},
                                         _settings_problems)
    labels = [i["label"] for i in plan.get("instances", [])]
    if labels != sorted(labels, key=plan_mod.sha_order) or len(set(labels)) != len(labels):
        problems.append("instances_not_in_sha256_order")
    if plan.get("rules") != rules or plan.get("sub_budget_usd") != SUB_BUDGET_USD:
        problems.append("rules_changed")
    if not 0 < plan.get("slice_usd", 0) <= SUB_BUDGET_USD:
        problems.append("slice_over_limit")
    lock = holdout.load(root)
    held = [str(i["eiaid"]) in lock.holdout for i in plan.get("instances", [])]
    if any(held) != (plan.get("kind") == "holdout") or (plan.get("kind") == "holdout" and not all(held)):
        problems.append("holdout_side_wrong")
    return problems


def validate_agent_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    """Problems that make an agent plan unrunnable (codes only)."""
    problems = common_problems(plan, root, split_sha256)
    agent = plan.get("agent") or {}
    pr = agent.get("prompt") or {}
    if pr.get("path") != prompt_mod.path_of(pr.get("version", -1)) or not 0 <= pr.get("version", -1) <= \
            prompt_mod.MAX_REVISION:
        problems.append("prompt_not_a_version")
    elif bad := preflight.prompt_problem(pr, root):
        problems.append(bad)
    want = {"max_steps": MAX_STEPS, "max_usd_per_instance": MAX_USD, "wall_clock_s": WALL_CLOCK_S}
    if agent.get("limits") != want or agent.get("caps") != caps() or agent.get("tools") != list(tools.TOOL_NAMES) \
            or agent.get("temperature") != 0.0 or agent.get("index") != index.VERSION:
        problems.append("agent_settings_changed")
    if plan.get("endpoint_check") != ENDPOINT_CHECK:
        problems.append("endpoints_changed")
    if plan.get("kind") not in ("driver", "tune", "holdout") or plan.get("run_dir") not in RUN_DIRS:
        problems.append("run_dir_invalid")
    models = [c.get("model") for c in plan.get("calls_per_instance", [])]
    if not any(p.startswith("model_not_allowed") for p in problems) and \
            plan.get("worst_case_usd") != worst_case(len(plan.get("instances", [])), [str(m) for m in models]):
        problems.append("worst_case_mismatch")
    if plan.get("shrink_order") not in ([], [LONG], [WHOLE_RUN]):
        problems.append("shrink_order_invalid")
    return problems


def validate_equal_spend_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    """Problems that make the equal-spend plan unrunnable (codes only)."""
    problems = common_problems(plan, root, split_sha256)
    calls = plan.get("calls_per_instance", [])
    driver = calls[0].get("model") if calls else None
    want = [{"model": driver, "sample_index": s, "temperature": 0.0 if s == 0 else SAMPLE_TEMPERATURE}
            for s in range(SAMPLES)]
    if calls != want or plan.get("samples") != SAMPLES:
        problems.append("samples_changed")
    if plan.get("max_schema_retries") != plan_mod.MAX_SCHEMA_RETRIES or plan.get("baselines") != list(BASELINES):
        problems.append("baselines_or_retries_changed")
    pr = plan.get("prompt") or {}
    if bad := preflight.prompt_problem(pr, root):
        problems.append(bad)
    elif ir_prompt.retry_overhead_tokens(ir_prompt.load_template(root / pr["path"])) != \
            pr.get("retry_overhead_tokens_est"):
        problems.append("retry_overhead_mismatch")
    if plan.get("run_dir") != EQUAL_SPEND_PLAN[1] or plan.get("cached_jobs_free") is not True \
            or plan.get("shrink_order") != [LONG]:
        problems.append("run_dir_invalid")
    if driver in SETTINGS and "max_tokens" in (plan.get("models") or {}).get(driver, {}):
        one = plan_mod.worst_by_model(plan.get("instances", []), [driver], plan["models"],
                                      pr.get("retry_overhead_tokens_est", 0))
        if plan.get("worst_case_usd") != {driver: round(SAMPLES * one[driver], 6),
                                          "total": round(SAMPLES * one[driver], 6)}:
            problems.append("worst_case_mismatch")
    return problems


def read_json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None
