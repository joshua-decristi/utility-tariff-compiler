"""The retrieval arm's paid plans, each written once before its run and run by the existing single-call runner
(``utc dev-run --plan``, ``devrun.run.run_dev``; scored by ``utc dev-score --plan``): the retry baseline (B2, with
B1 as its first attempt) with the top k pages of the page index in place of the whole document.

* **k plans** (``build_k_plans``): one per k in ``K_GRID``, GLM only, on the long *tune* instances: dev GT-R whose
  document is over the 20k-token limit, passing the dev check, holdout utilities left out.
* **default-k plan** (``build_default_plans``, written after the k runs are scored): the default k (``choose_k``:
  most correct, ties to the smaller k) on every dev GT-R instance passing the dev check, holdout included, with GLM
  and DeepSeek. Shrink: DeepSeek first (``--shrink``); then, if the default k is 10 and GLM alone still does not
  fit, the fallback plan at the next smaller k, GLM only, written beside it.

Every plan charges the ``retrieval`` sub-budget, runs its instances in sha256(label) order (a run its ceiling stops is
a fair prefix), sends at most k pages per instance in page order behind their numbers in the whole document (so a
citation's page and V2's check of it refer to the same page), and states the rules above before any paid run.
Worst cases are the baselines plan's (``devrun.plan.call_worst_usd``) on each instance's real retrieved prompt.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import paths
from tariff_compiler.bench.plan import DEEPSEEK, DOC_TOKEN_LIMIT, GLM, MODEL_SETTINGS
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.compiler.baselines import BASELINES
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.llm.client import estimate_prompt_tokens
from tariff_compiler.llm.template import Descriptor
from tariff_compiler.retrieval import query
from tariff_compiler.retrieval.recall import K_GRID
from tariff_compiler.runs import lifecycle, preflight

EXPERIMENT = "retrieval"
SUB_BUDGET_USD = 0.60  # the owner's sub-budget for this work
K_PLANS = {k: (f"prereg/retrieval-k{k}-plan.json", f"runs/retrieval-k{k}") for k in K_GRID}
DEFAULT_PLAN = ("prereg/retrieval-default-plan.json", "runs/retrieval-default")
FALLBACK_PLAN = ("prereg/retrieval-default-fallback-plan.json", "runs/retrieval-default-fallback")
DEFAULT_MODELS = (GLM, DEEPSEEK)
DEFAULT_SHRINK_ORDER = (DEEPSEEK,)

PAGES_RULE = ("Each instance's prompt is the baselines prompt with the top k pages of the BM25 page index in place of "
              "the whole document: the query is the descriptor's utility, sector and schedule name plus the fixed "
              "generic terms (never the answer key); the pages are sent in page order, each behind its [page N] "
              "marker with its number in the whole document, so a citation names the page it was copied from and V2 "
              "checks it against that page of the whole document. A document of at most k pages is sent whole. Only "
              "the pages sent are scanned for instruction-like passages, logged by page number and pattern name.")
DEFAULT_K_RULE = ("After the k = 3, 5 and 10 runs on the long tune instances are scored (utc dev-score --plan), the "
                  "default k is the k whose GLM retry baseline (B2) has the most instances correct at full coverage in "
                  "its committed score; a tie goes to the smaller k. `utc plan-retrieval-default` applies this rule "
                  "and writes the default-k plan: every dev instance, holdout included (reported as totals only), "
                  "GLM and DeepSeek.")
SHRINK_RULE = ("If the default-k plan's worst case does not fit min(its ceiling, the retrieval sub-budget's headroom), "
               "the orchestrator runs it with --shrink, which drops DeepSeek. If GLM alone still does not fit (the "
               "runner refuses, nothing sent) and the default k is 10, the orchestrator runs the fallback plan "
               "instead: GLM alone at the next smaller k (5), written beside the default plan by the same command. "
               "Otherwise the default-k run is reported as not run.")
FAILURE_RULE = plan_mod.FAILURE_RULE
WORST_CASE_RULE = ("Each job (an instance and a model) is B2 at max_tokens on both calls, as in the baselines plan, on "
                   "its real retrieved prompt; worst_case_usd counts every job. When the run starts, a job that the "
                   "response cache replays whole ($0, nothing sent: the same requests were made by an earlier run, "
                   "e.g. a short document sent whole, or a long one at the same k) counts $0 toward the run's worst "
                   "case and its --shrink decision (cached_jobs_free); the run marker records how many.")


@dataclass(frozen=True)
class Sources:
    """What a retrieval plan is built from: the pinned bench, the baselines plan (its prompt, versions and V5
    source are reused), each row's descriptor, the dev-holdout utilities and the page texts of a document (read only
    for instances that passed the dev check)."""

    bench: preflight.Bench
    baselines_plan: Mapping[str, Any]
    descriptor_of: Callable[[dict[str, Any]], Descriptor]
    holdout_utilities: frozenset[str]
    pages_of: Callable[[str], list[str]]
    root: Path = paths.ROOT

    def dev_checked(self) -> tuple[list[dict[str, Any]], int]:
        """Dev GT-R rows passing the dev check, in sha256(label) order, and how many the check refused."""
        b = self.bench
        dev = preflight.gtr_on(b.rows, b.split, "dev")
        probe = {"instances": [{"label": r["label"], "eiaid": r["eiaid"], "doc_sha256": r["doc_sha256"]} for r in dev]}
        refused = {x["label"] for x in preflight.check_dev(probe, b.split, b.index)}
        kept = sorted((r for r in dev if r["label"] not in refused), key=lambda r: plan_mod.sha_order(r["label"]))
        return kept, len(refused)

    def instances(self, rows: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        """Each row's plan entry, with the pages retrieval sends and the estimator size of its real first prompt."""
        template = prompt_mod.load_template(self.root / self.baselines_plan["prompt"]["path"])
        out = []
        for r in rows:
            desc, pages = self.descriptor_of(r), self.pages_of(r["doc_sha256"])
            numbers = query.select_pages(desc, pages, k)
            est = estimate_prompt_tokens(prompt_mod.build_messages(template, desc, pages, numbers))
            out.append({"label": r["label"], "eiaid": r["eiaid"], "doc_sha256": r["doc_sha256"],
                        "complexity": r["complexity"], "approx_tokens": r["approx_tokens"], "n_pages": r["n_pages"],
                        "pages_sent": numbers, "prompt_tokens_est": est})
        return out

    def common(self) -> dict[str, Any]:
        """The fields every retrieval plan shares."""
        base = self.baselines_plan
        return {"experiment": EXPERIMENT, "split_sha256": self.bench.split["sha256"], "baselines": list(BASELINES),
                "max_schema_retries": plan_mod.MAX_SCHEMA_RETRIES, "samples": 1, "order": "sha256(label)",
                "prompt": dict(base["prompt"]), "versions": dict(base["versions"]),
                "v5_source": dict(base["v5_source"]),
                "sub_budget_usd": SUB_BUDGET_USD, "failure_rule": FAILURE_RULE, "default_k_rule": DEFAULT_K_RULE,
                "shrink_rule": SHRINK_RULE, "worst_case_rule": WORST_CASE_RULE, "cached_jobs_free": True,
                "run_once": True}


def _arm(common: dict[str, Any], k: int, instances: list[dict[str, Any]], models: list[str]) -> dict[str, Any]:
    """A plan's retrieval, instances, calls, settings and worst case (B2 per model, ``devrun.plan.worst_by_model``)."""
    settings = {m: dict(MODEL_SETTINGS[m]) for m in models}
    ro = common["prompt"]["retry_overhead_tokens_est"]
    return {**common, "retrieval": {"k": k, **query.settings(), "pages_rule": PAGES_RULE}, "instances": instances,
            "calls_per_instance": [{"model": m, "sample_index": 0, "temperature": 0.0} for m in models],
            "models": settings, "worst_case_usd": plan_mod.worst_by_model(instances, models, settings, ro)}


def build_k_plans(src: Sources) -> dict[int, dict[str, Any]]:
    """One plan per k: GLM's retry baseline on the long tune instances. Each plan's ceiling is its worst case rounded
    up to the cent."""
    checked, refused = src.dev_checked()
    over = [r for r in checked if (r.get("approx_tokens") or 0) > DOC_TOKEN_LIMIT]
    chosen = [r for r in over if str(r["eiaid"]) not in src.holdout_utilities]
    selection = {"rule": "dev GT-R (status gtr) passing the dev check whose document is over doc_token_limit tokens, "
                         "holdout utilities left out; sha256(label) order",
                 "doc_token_limit": DOC_TOKEN_LIMIT, "refused_by_dev_check": refused, "over_doc_token_limit": len(over),
                 "holdout_left_out": len(over) - len(chosen), "n": len(chosen),
                 "docs": len({r["doc_sha256"] for r in chosen}), "utilities": len({str(r["eiaid"]) for r in chosen}),
                 "holdout_instances": 0}
    out = {}
    for k in K_GRID:
        arm = _arm(src.common(), k, src.instances(chosen, k), [GLM])
        out[k] = {"plan": f"Retrieval arm at k = {k}: GLM retry baseline (B1 and B2) on the top {k} pages, long tune "
                          "dev instances", "name": f"retrieval-k{k}", "run_dir": K_PLANS[k][1], **arm,
                  "selection": selection, "slice_usd": plan_mod.ceil_cents(arm["worst_case_usd"]["total"]),
                  "shrink_order": []}
    return out


def choose_k(correct_by_k: Mapping[int, int]) -> int:
    """The default k: the most instances correct at full coverage; a tie goes to the smaller k."""
    return min(correct_by_k, key=lambda k: (-correct_by_k[k], k))


def fallback_k(k: int) -> int | None:
    """The next smaller k of ``K_GRID`` when the default k is the largest (10), else None (no fallback)."""
    return K_GRID[-2] if k == K_GRID[-1] else None


def build_default_plans(src: Sources, k_scores: Mapping[int, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The default-k plan (and, when the default k is the largest, the fallback plan), by name. ``k_scores``: per k,
    the k run's committed score facts (``read_k_scores``, which refuses partial runs and unequal populations); the
    rule reads ``correct`` only."""
    k = choose_k({kk: int(f["correct"]) for kk, f in k_scores.items()})
    chosen, refused = src.dev_checked()
    selection = {"rule": "every dev GT-R instance (status gtr) passing the dev check, holdout included; "
                         "sha256(label) order", "refused_by_dev_check": refused, "n": len(chosen),
                 "over_doc_token_limit": sum((r.get("approx_tokens") or 0) > DOC_TOKEN_LIMIT for r in chosen),
                 "docs": len({r["doc_sha256"] for r in chosen}), "utilities": len({str(r["eiaid"]) for r in chosen}),
                 "holdout_instances": sum(str(r["eiaid"]) in src.holdout_utilities for r in chosen)}
    default_k = {"k": k, "k_runs": {str(kk): dict(f) for kk, f in sorted(k_scores.items())}}
    out = {"default": {"plan": f"Retrieval arm at the default k = {k}: GLM and DeepSeek retry baseline (B1 and B2) on "
                               "every dev instance", "name": "retrieval-default", "run_dir": DEFAULT_PLAN[1],
                       **_arm(src.common(), k, src.instances(chosen, k), list(DEFAULT_MODELS)),
                       "selection": selection, "default_k": default_k, "slice_usd": SUB_BUDGET_USD,
                       "shrink_order": list(DEFAULT_SHRINK_ORDER)}}
    if (fk := fallback_k(k)) is not None:
        out["fallback"] = {"plan": f"Retrieval arm fallback at k = {fk}, run only if the default k = {k} does not fit "
                                   "with GLM alone: GLM retry baseline on every dev instance",
                           "name": "retrieval-default-fallback", "run_dir": FALLBACK_PLAN[1],
                           **_arm(src.common(), fk, src.instances(chosen, fk), [GLM]), "selection": selection,
                           "default_k": default_k | {"fallback_k": fk}, "slice_usd": SUB_BUDGET_USD,
                           "shrink_order": []}
    return out


def validate_retrieval_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    """Problems that make a retrieval plan unrunnable (codes only)."""
    def amendment_1(m: str, s: dict[str, Any]) -> list[str]:
        return [] if s == MODEL_SETTINGS.get(m) else [f"model_settings_not_amendment_1:{m}"]

    problems = preflight.identity_problems(plan, EXPERIMENT, split_sha256)
    models = [c["model"] for c in plan.get("calls_per_instance", [])]
    problems += preflight.model_problems(models, lambda m: (plan.get("models") or {}).get(m) or {}, amendment_1)
    if plan.get("max_schema_retries") != plan_mod.MAX_SCHEMA_RETRIES or plan.get("baselines") != list(BASELINES):
        problems.append("baselines_or_retries_changed")
    if any(c.get("sample_index") != 0 or c.get("temperature") != 0.0 for c in plan.get("calls_per_instance", [])):
        problems.append("calls_not_sample_0_at_temperature_0")
    labels = [i["label"] for i in plan.get("instances", [])]
    if labels != sorted(labels, key=plan_mod.sha_order) or len(set(labels)) != len(labels):
        problems.append("instances_not_in_sha256_order")
    r = plan.get("retrieval") or {}
    if r.get("k") not in K_GRID or {k: v for k, v in r.items() if k not in ("k", "pages_rule")} != query.settings() \
            or r.get("pages_rule") != PAGES_RULE:
        problems.append("retrieval_settings_changed")
    if (plan.get("default_k_rule"), plan.get("shrink_rule"), plan.get("worst_case_rule"), plan.get("cached_jobs_free")
            ) != (DEFAULT_K_RULE, SHRINK_RULE, WORST_CASE_RULE, True):
        problems.append("rules_changed")
    if any(len(i.get("pages_sent", [])) > r.get("k", 0) for i in plan.get("instances", [])):
        problems.append("pages_over_k")
    problems += _money_problems(plan, root, models)
    run_dir = str(plan.get("run_dir", ""))
    if run_dir not in {d for _, d in (*K_PLANS.values(), DEFAULT_PLAN, FALLBACK_PLAN)}:
        problems.append("run_dir_invalid")
    return problems


def _money_problems(plan: dict[str, Any], root: Path, models: list[str]) -> list[str]:
    problems: list[str] = []
    pr = plan.get("prompt") or {}
    if bad_prompt := preflight.prompt_problem(pr, root):
        return [bad_prompt]
    template = prompt_mod.load_template(root / pr["path"])
    if prompt_mod.retry_overhead_tokens(template) != pr.get("retry_overhead_tokens_est"):
        problems.append("retry_overhead_mismatch")
    settings = plan.get("models") or {}
    if any(m not in settings for m in models):
        return problems
    ro = pr.get("retry_overhead_tokens_est", 0)
    recomputed = plan_mod.worst_by_model(plan.get("instances", []), models, settings, ro)
    if recomputed != plan.get("worst_case_usd"):
        problems.append("worst_case_mismatch")
    order = list(plan.get("shrink_order") or [])
    if not set(order) <= set(models) or len(order) >= len(models):
        problems.append("shrink_order_invalid")
    elif sum(recomputed[m] for m in models if m not in order) > plan.get("slice_usd", 0):
        problems.append("worst_case_over_slice_after_shrink")
    if plan.get("slice_usd", 1e9) > min(SUB_BUDGET_USD, plan.get("sub_budget_usd", 0)):
        problems.append("slice_over_limit")
    return problems


def read_k_scores(root: Path = paths.ROOT) -> dict[int, dict[str, Any]]:
    """Per k, the facts the default-k rule reads from the k run's committed score (``<run dir>/score.json``):
    GLM B2 correct at full coverage, n, the run's status and plan sha256. Refuses ``k_run_not_scored`` (with the
    k values missing) unless every k run has a score of its own plan, ``k_run_not_completed`` for a run scored
    while incomplete (a run its ceiling stopped is not resumed), and ``k_runs_not_same_n`` when the scored
    populations differ: the rule compares raw counts, which is fair only on the same instances."""
    out: dict[int, dict[str, Any]] = {}
    missing = []
    for k, (plan_file, run_dir) in K_PLANS.items():
        score_path = root / run_dir / "score.json"
        if not score_path.exists():
            missing.append(k)
            continue
        s = json.loads(score_path.read_text())
        row = s["table"].get(f"B2|{GLM}") or {}
        cov = row.get("correct_at_full_coverage") or {}
        out[k] = {"correct": cov.get("k"), "n": cov.get("n"), "status": s["run"].get("status"),
                  "plan_sha256": s["run"].get("plan_sha256"), "score": f"{run_dir}/score.json", "plan": plan_file}
        if out[k]["correct"] is None:
            missing.append(k)
    if missing:
        raise preflight.RunRefused("k_run_not_scored", missing)
    stale = [k for k, f in out.items()
             if f["plan_sha256"] != lifecycle.sha256_json(json.loads((root / K_PLANS[k][0]).read_text()))]
    if stale:
        raise preflight.RunRefused("k_score_not_of_its_plan", stale)
    if partial := [k for k, f in out.items() if f["status"] != "completed"]:
        raise preflight.RunRefused("k_run_not_completed", partial)
    if len({f["n"] for f in out.values()}) != 1:
        raise preflight.RunRefused("k_runs_not_same_n", {str(k): f["n"] for k, f in out.items()})
    return out
