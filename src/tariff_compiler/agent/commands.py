"""The agent's commands, wired to the pinned bench, the extracted pages, the committed plans and the response cache.
Plans ($0, each written once to ``prereg/``): ``utc plan-agent-driver``, ``utc plan-agent-tune`` (after the
driver-choice run is scored), ``utc plan-agent-revision --version N``, ``utc plan-agent-holdout`` and ``utc
plan-agent-baseline`` (the equal-spend decision, and its plan when the rule says run); Code Mode's ``utc
plan-code-mode-smoke``, ``utc plan-code-mode-tune`` (after a clean smoke run) and ``utc plan-code-mode-holdout``
(after the tune run is scored). Runs and scores are the existing runner's (``utc dev-run --plan``, ``utc dev-score
--plan``), which hand agent plans to ``run`` and ``score`` here. ``utc dev-agent-report`` writes
``docs/dev-agent.md`` and ``utc dev-code-mode-report`` ``docs/dev-code-mode.md``.

Dev instances only: every plan and score re-checks the split before a document is loaded. Outputs are IDs, counts and
numbers; holdout instances appear in totals only.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tariff_compiler import holdout, paths, pipeline
from tariff_compiler.agent import code_plans, plans, report
from tariff_compiler.agent import prompt as prompt_mod
from tariff_compiler.agent import run as run_mod
from tariff_compiler.agent import score as score_mod
from tariff_compiler.compiler import prompt as ir_prompt
from tariff_compiler.compiler.baselines import Attempt
from tariff_compiler.devrun import plan as dev_plan
from tariff_compiler.devrun import run as dev_run
from tariff_compiler.devrun import wiring
from tariff_compiler.engine.contract import panel_from_dir
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.llm.client import OpenRouterClient
from tariff_compiler.runs import lifecycle, preflight
from tariff_compiler.runs.preflight import RunRefused
from tariff_compiler.sandbox.cache import SandboxCache
from tariff_compiler.spike import wiring as spike_wiring

if TYPE_CHECKING:
    from tariff_compiler.devrun.commands import ScoreOutputs, _Scoring

REPORT = Path("docs/dev-agent.md")
CODE_MODE_REPORT = Path("docs/dev-code-mode.md")
# The tool-calling agent's tune runs a Code Mode tune run is paired with, by the same instances.
AGENT_TUNE_VERSIONS = (0, 1)
# The existing single-call runs whose B2 records the comparisons replay (sample 0 of GLM and DeepSeek, of GLM on the
# long documents, of Qwen; GLM's self-consistency samples 1 and 2).
EXISTING_RUNS = ("runs/m3-dev", "runs/long-dev", "runs/qwen-dev", "runs/m4-dev/b2n")


def _sources() -> plans.Sources:
    bench = wiring.pinned_bench()
    baselines_plan = json.loads((paths.ROOT / dev_plan.PLAN_FILE).read_text())
    return plans.Sources(bench, holdout.load().holdout, baselines_plan)


def _write(plan_file: str, plan: dict[str, Any], root: Path | None = None) -> dict[str, Any]:
    pipeline.write_plan_once((paths.ROOT if root is None else root) / plan_file, plan)
    return {"path": plan_file, "n": len(plan["instances"]), "models": [c["model"] for c in plan["calls_per_instance"]],
            "holdout_instances": plan["selection"]["holdout_instances"], "worst_case_usd": plan["worst_case_usd"],
            "ceiling_usd": plan["slice_usd"], "reserve_usd": plan.get("reserve_usd", 0.0),
            "shrink_order": plan["shrink_order"]}


def prompt_document_lines(path: str, src: plans.Sources) -> int:
    """Lines of the prompt file ``path`` found word for word on a page of any document the bench's instance table
    names, test documents included (a count only: no text, no document id, is returned or logged); a document that
    cannot be loaded is skipped."""
    load = spike_wiring.pages_loader()
    docs = []
    for sha in sorted({r["doc_sha256"] for r in src.bench.rows if r.get("doc_sha256")}):
        try:
            docs.append(load(sha))
        except preflight.DocumentUnavailable:
            continue
    return prompt_mod.document_text_lines((src.root / path).read_text(), docs)


def _clean_prompt(path: str, src: plans.Sources) -> None:
    if not (src.root / path).exists():
        raise RunRefused("prompt_missing", path)
    if found := prompt_document_lines(path, src):
        raise RunRefused("prompt_has_document_text", {"lines": found})


def plan_agent_driver() -> dict[str, Any]:
    src = _sources()
    _clean_prompt(prompt_mod.path_of(0), src)
    return _write(plans.DRIVER_PLAN[0], plans.build_driver_plan(src))


def completed_score(plan_file: str, run_dir: str, root: Path | None = None) -> dict[str, Any]:
    """A run's committed score, refused unless the run completed and the score is of the committed plan."""
    root = paths.ROOT if root is None else root
    s = plans.read_json(root / run_dir / "score.json")
    if s is None:
        raise RunRefused("run_not_scored", run_dir)
    if s["run"].get("status") != "completed":
        raise RunRefused("run_not_completed", run_dir)
    if s["run"].get("plan_sha256") != lifecycle.sha256_json(json.loads((root / plan_file).read_text())):
        raise RunRefused("score_not_of_its_plan", run_dir)
    return dict(s)


def driver_choice(root: Path | None = None) -> dict[str, Any]:
    """The driver by the committed rule, from the committed driver-choice score."""
    s = completed_score(*plans.DRIVER_PLAN, root=root)
    by = s["by_model"]
    return {"driver": plans.choose_driver(by), "by_model": by, "rule": plans.RULES["driver"],
            "score": f"{plans.DRIVER_PLAN[1]}/score.json"}


def plan_agent_tune() -> dict[str, Any]:
    choice = driver_choice()
    return _write(plans.tune_plan(0)[0], plans.build_tune_plan(_sources(), choice["driver"], 0, choice))


def plan_agent_revision(version: int) -> dict[str, Any]:
    """A revision's plan: the previous version's tune run must be scored, and the new prompt clean."""
    if not 1 <= version <= prompt_mod.MAX_REVISION:
        raise RunRefused("revision_out_of_range", version)
    if (paths.ROOT / plans.HOLDOUT_PLAN[0]).exists():  # the prompt is final once the holdout is planned
        raise RunRefused("holdout_planned", plans.HOLDOUT_PLAN[0])
    completed_score(*plans.tune_plan(version - 1))
    src = _sources()
    _clean_prompt(prompt_mod.path_of(version), src)
    v0 = json.loads((paths.ROOT / plans.tune_plan(0)[0]).read_text())
    return _write(plans.tune_plan(version)[0],
                  plans.build_tune_plan(src, v0["calls_per_instance"][0]["model"], version, v0["driver_choice"]))


def prompt_choice(root: Path | None = None) -> dict[str, Any]:
    """The final prompt by the committed rule: the most correct on the tune instances every compared run scored."""
    root = paths.ROOT if root is None else root
    scores = {}
    for v in range(prompt_mod.MAX_REVISION + 1):
        if (root / plans.tune_plan(v)[1] / "score.json").exists():
            scores[v] = completed_score(*plans.tune_plan(v), root=root)
    if 0 not in scores:
        raise RunRefused("run_not_scored", plans.tune_plan(0)[1])
    common = set.intersection(*(set(s["scored_labels"]) for s in scores.values()))
    correct = {v: len(common & set(s["correct_labels"])) for v, s in scores.items()}
    return {"version": plans.choose_prompt(correct), "correct_on_common": correct, "common_instances": len(common),
            "rule": plans.RULES["prompt"]}


def plan_agent_holdout() -> dict[str, Any]:
    choice = prompt_choice()
    v0 = json.loads((paths.ROOT / plans.tune_plan(0)[0]).read_text())
    return _write(plans.HOLDOUT_PLAN[0], plans.build_holdout_plan(_sources(), v0["calls_per_instance"][0]["model"],
                                                                  choice["version"], choice))


# --- Code Mode -------------------------------------------------------------------------------------------------------

def plan_code_mode_smoke(src: plans.Sources | None = None) -> dict[str, Any]:
    """The smoke plan, from a prompt with no document text."""
    src = src or _sources()
    _clean_prompt(code_plans.PROMPT, src)
    return _write(code_plans.SMOKE_PLAN[0], code_plans.build_smoke_plan(src, code_plans.driver(src.root)), src.root)


def plan_code_mode_tune(src: plans.Sources | None = None) -> dict[str, Any]:
    """The tune plan, once the smoke run is clean and with the prompt the smoke plan pinned."""
    src = src or _sources()
    if not code_plans.smoke_clean(src.root):
        raise RunRefused("smoke_not_clean", code_plans.SMOKE_PLAN[1])
    code_plans.check_prompt_unchanged(src.root, [code_plans.SMOKE_PLAN[0]])
    return _write(code_plans.TUNE_PLAN[0], code_plans.build_tune_plan(src, code_plans.driver(src.root)), src.root)


def plan_code_mode_holdout(src: plans.Sources | None = None) -> dict[str, Any]:
    """The holdout plan, once the tune run is scored and with the prompt the smoke and tune plans pinned."""
    src = src or _sources()
    completed_score(*code_plans.TUNE_PLAN, root=src.root)
    code_plans.check_prompt_unchanged(src.root, [code_plans.SMOKE_PLAN[0], code_plans.TUNE_PLAN[0]])
    return _write(code_plans.HOLDOUT_PLAN[0], code_plans.build_holdout_plan(src, code_plans.driver(src.root)),
                  src.root)


# --- the existing single-call records -------------------------------------------------------------------------------

def existing_b2(root: Path, cache: ResponseCache, dirs: tuple[str, ...] = EXISTING_RUNS) -> score_mod.Existing:
    """(label, model, sample) -> attempts of every saved B2 job of ``dirs`` (reply texts replayed from the cache)."""
    out: dict[tuple[str, str, int], list[Attempt]] = {}
    for d in dirs:
        if (root / d / "calls").exists():
            recs, _ = wiring.load_records(root / d, cache)
            for j in map(dev_run.SavedB2Job.from_json, recs):
                out.setdefault((j.label, j.model, j.sample_index), j.attempts)
    return out


def plan_agent_baseline(client: OpenRouterClient | None = None) -> dict[str, Any]:
    """$0, once the holdout run has completed: the equal-spend decision and, when it is 'run', the equal-spend plan
    (``equal_spend``, on the pinned bench, the live ledger and the response cache)."""
    from tariff_compiler.llm.client import default_client

    client = client or default_client(paths.SPANS_DIR / "agent-equal-spend.jsonl")
    return equal_spend(paths.ROOT, _sources(), client, spike_wiring.pages_loader())


def equal_spend(root: Path, src: plans.Sources, client: OpenRouterClient, load_pages: Callable[[str], list[str]]
                ) -> dict[str, Any]:
    """``RULES['equal_spend']`` under ``root``, refused ``holdout_not_completed`` before the holdout run has completed
    (the baseline is the last paid step, so it is the first the shrink order gives up): the agent's mean list-price $
    per instance against 3 times the driver's single-call mean (B2 sample 0 of the existing runs, list price), both on
    the same tune instances (the committed v0 tune score's ``cost_basis``), and the plan's worst case without its
    long-document instances (jobs the cache replays whole count $0) against the ``agent`` headroom, with at least one
    instance it pays for left after the runner's own long-document shrink. Writes the
    decision to ``plans.DECISION`` and, when it is 'run', the plan."""
    if not lifecycle.completed(lifecycle.read_marker(root / plans.HOLDOUT_PLAN[1])):
        raise RunRefused("holdout_not_completed", plans.HOLDOUT_PLAN[1])
    tune = completed_score(*plans.tune_plan(0), root=root)
    tune_plan = json.loads((root / plans.tune_plan(0)[0]).read_text())
    driver = tune_plan["calls_per_instance"][0]["model"]
    basis = tune["cost_basis"]
    template = ir_prompt.load_template(root / dev_plan.PROMPT_PATH)
    rows = {r["label"]: r for r in src.bench.rows}
    plan = plans.build_equal_spend_plan(
        src, driver, lambda r: dev_plan.first_prompt_est(template, r, wiring.row_descriptor(r)))
    worst = _cached_free_worst(plan, template, client, rows, load_pages)
    room = lifecycle.room_usd(client, plans.EXPERIMENT, None)
    dropped = set(dev_plan.fit_long_documents(plan["instances"], worst, room, shrink=True))
    paid = [lab for lab, w in worst.items() if w > 0]
    fit = plans.BaselineFit(sum(worst.values()),
                            sum(w for lab, w in worst.items() if preflight.group_of(rows[lab]) == "short"),
                            len(paid), sum(lab not in dropped for lab in paid))
    decision = plans.equal_spend_decision(basis["agent_usd_per_instance"], basis["single_usd_per_instance"], fit, room)
    decision |= {"driver": driver, "cost_basis": basis, "tune_score": f"{plans.tune_plan(0)[1]}/score.json"}
    out = root / plans.DECISION
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n")
    return decision | ({"plan": _write(plans.EQUAL_SPEND_PLAN[0], plan, root)} if decision["decision"] == "run"
                       else {})


def _cached_free_worst(plan: dict[str, Any], template: dict[str, str], client: OpenRouterClient,
                       rows: Mapping[str, dict[str, Any]], load_pages: Callable[[str], list[str]]) -> dict[str, float]:
    """Per instance, the equal-spend plan's worst case with every job the cache replays whole at $0 (the runner's own
    rule)."""
    dp = dev_plan.DevPlan.from_json(plan)
    docs = preflight.load_documents(plan, load_pages)
    out: dict[str, float] = {}
    for inst in dp.instances:
        first = ir_prompt.build_messages(template, wiring.row_descriptor(rows[inst.label]), docs[inst.doc_sha256])
        out[inst.label] = sum(dev_run.job_worst(client, lambda lab: wiring.row_meta(rows[lab]), dp, template,
                                                (inst, call, first, 0)) for call in dp.calls)
    return out


# --- runs and scores (``utc dev-run --plan`` and ``utc dev-score --plan`` hand agent plans here) --------------------

def run(deps: dev_run.RunDeps, *, resume: bool, workers: int, shrink: bool) -> dict[str, Any]:
    with BillEngine(cache_path=paths.BILL_CACHE_DB) as engine:
        tooling = run_mod.ToolDeps(pipeline.sector_panels(panel_from_dir), engine.bills)
        return run_mod.run_agent_plan(deps, tooling, resume=resume, workers=workers, shrink=shrink)


def score(plan: dict[str, Any], marker: Mapping[str, Any], ctx: _Scoring, outputs: ScoreOutputs) -> dict[str, Any]:
    """An agent plan's score, or the equal-spend baseline's, written to ``outputs``."""
    from tariff_compiler.runs import records as call_records

    cache = ResponseCache(paths.RESPONSE_CACHE_DB)
    run_dir = paths.ROOT / plan["run_dir"]
    agent = "agent" in plan
    existing = existing_b2(paths.ROOT, cache, EXISTING_RUNS if agent else (plan["run_dir"],))
    with BillEngine(cache_path=paths.BILL_CACHE_DB) as engine:
        c = score_mod.Context(ctx.gt.__getitem__, ctx.docs.__getitem__, ctx.panels.__getitem__, ctx.rows.meta,
                              ctx.table.price, engine, existing)
        if agent:
            recs = call_records.load(run_dir)
            sandboxes = SandboxCache(paths.SANDBOX_CACHE_DB) if "sandbox" in plan else None
            rows, missing = score_mod.agent_rows(plan, recs, c, cache, sandboxes)
            summary = score_mod.summarize(plan, rows, recs, c, holdout.load(),
                                          agent_tune_scores(paths.ROOT) if sandboxes else None) \
                | {"submitted_missing_in_cache": missing}
        else:
            model = plan["calls_per_instance"][0]["model"]
            rows = score_mod.baseline_rows(plan["instances"], model, c, plans.SAMPLES)
            summary = {"self_consistency": score_mod.by_length(rows), "instances_with_every_sample": len(rows)}
    summary["run"] = {"commit": marker.get("commit"), "status": marker["status"],
                      "plan_sha256": marker.get("plan_sha256"),
                      **{k: marker[k] for k in ("dropped_instances", "cached_jobs") if k in marker}}
    outputs.score.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    with open(outputs.items, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    outputs.results.write_text(report.results_page(plan, summary))
    return summary


def agent_tune_scores(root: Path) -> dict[str, dict[str, Any]]:
    """The committed scores of the tool-calling agent's tune runs, by run name (a run not scored yet is left out)."""
    out = {}
    for v in AGENT_TUNE_VERSIONS:
        run_dir = plans.tune_plan(v)[1]
        if (s := plans.read_json(root / run_dir / "score.json")) is not None:
            out[Path(run_dir).name] = dict(s)
    return out


def code_mode_report(out: Path | None = None, root: Path | None = None) -> dict[str, Any]:
    """$0: ``docs/dev-code-mode.md`` (default ``out``) from the committed Code Mode plans, run summaries and scores,
    the tool-calling agent's tune scores and the sandbox check; a run not made yet is 'not run yet'."""
    root = paths.ROOT if root is None else root
    page, facts = report.render_code_mode(report.CodeModeInputs.read(root))
    target = root / CODE_MODE_REPORT if out is None else out
    target.write_text(page)
    return facts


def agent_report(out: Path | None = None, root: Path | None = None) -> dict[str, Any]:
    """$0: ``docs/dev-agent.md`` (default ``out``) from the committed plans, scores and decision; a run not made yet
    is 'not run yet'."""
    root = paths.ROOT if root is None else root
    page, facts = report.render(report.Inputs.read(root))
    target = root / REPORT if out is None else out
    target.write_text(page)
    return facts

