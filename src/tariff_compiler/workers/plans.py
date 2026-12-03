"""The workers' paid plans, each written once before its run and run by the existing runner (``utc dev-run --plan``;
scored by ``utc dev-score --plan``), every call charged to the ``workers`` sub-budget, instances in sha256(label)
order (a run its ceiling stops is a fair prefix). Each plan states its rules before its run (``RULES``):

1. **tune** (``build_tune_plan``, ``utc plan-workers-tune``): the three workers on every tune instance, long documents
   included, keeping the holdout run's worst case out of the headroom it runs on.
2. **holdout** (``build_holdout_plan``, ``utc plan-workers-holdout``, once the tune run has completed): the same
   settings, as the tune run ran them (without the critic's repair if its shrink dropped it), on the dev holdout
   instances, run once and reported as totals only.

Worst case per instance (``instance_worst``, at the model's list price): the locator's $ cap (none for a document
short enough to skip it); the compile, B2 on the largest pages the compile can get; the critic's $ cap; and the
repair with the critic's findings: a second compile (B2 on the repair request: the first request, a reply at
``max_tokens``, the retry section with the feedback) and a second review.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import paths
from tariff_compiler.agent import tools
from tariff_compiler.bench.plan import DEEPSEEK, MODEL_SETTINGS
from tariff_compiler.compiler import prompt as ir_prompt
from tariff_compiler.data.blobs import sha256_file
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.llm.client import estimate_prompt_tokens
from tariff_compiler.llm.models import REPLY_EST_PER_TOKEN, price_for
from tariff_compiler.llm.template import Descriptor
from tariff_compiler.retrieval import query
from tariff_compiler.runs import preflight
from tariff_compiler.workers import critic
from tariff_compiler.workers.instance import AgentSettings, Settings

EXPERIMENT = "workers"
SUB_BUDGET_USD = 1.50
MODEL = DEEPSEEK
COMPILE_SETTINGS: dict[str, Any] = dict(MODEL_SETTINGS[DEEPSEEK])  # the retrieval arm's, so equal requests replay
LOCATOR = AgentSettings({"reasoning": {"enabled": False}, "max_tokens": 1024}, max_steps=8, max_usd=0.002,
                        wall_clock_s=300.0)
CRITIC = AgentSettings({"reasoning": {"enabled": False}, "max_tokens": 1536}, max_steps=3, max_usd=0.003,
                       wall_clock_s=300.0)
MAX_PAGES = 5  # the locator returns at most this many pages (the retrieval arm's default k)
SKIP_AT_MOST_PAGES = 2
FALLBACK_K = 5
MAX_SCHEMA_RETRIES = plan_mod.MAX_SCHEMA_RETRIES
CRITIC_REPAIRS = 1
MAX_CALLS = 100  # the machine's call count is not what bounds a job: each worker's own limits and the $ limit are
# An instance's list-price $ limit: the machine takes no step whose worst case would pass it, so no instance spends
# more, whatever its parts' worst cases add up to. With the holdout's 15 instances and the 98 tune ones at this cap,
# both runs fit the workers sub-budget with the critic repair kept.
MAX_USD_PER_INSTANCE = 0.013
WALL_CLOCK_S = 1800.0
MARKER_EST_PER_PAGE = 8  # estimator tokens a page's [page N] marker may add over the bound's own markers
FEEDBACK_EST = 3000  # estimator tokens the repair feedback may add over the retry section's ASCII bound (multibyte)
LOCATOR_PROMPT, CRITIC_PROMPT = "prereg/locator-prompt-v0.md", "prereg/critic-prompt-v0.md"

TUNE_PLAN = ("prereg/workers-tune-plan.json", "runs/workers-tune")
HOLDOUT_PLAN = ("prereg/workers-holdout-plan.json", "runs/workers-holdout")
RUN_DIRS = {"tune": TUNE_PLAN[1], "holdout": HOLDOUT_PLAN[1]}
CRITIC_REPAIR, LONG = "critic_repair", plan_mod.LONG_DOCUMENTS
SHRINK_ORDER = [CRITIC_REPAIR, LONG]
PARTS = ("locate", "compile", "critic", "repair")

RULES = {
    "workers": "Three workers with separate contexts, all on DeepSeek (deepseek/deepseek-v4.1-flash, its pinned "
               "endpoint, reasoning off, temperature 0), routed by the existing compile machine; no model chooses "
               "a state. Locate, Compile, the existing checks (V0, V1, runnable, V2; no V5, whose load is scaled "
               "from the answer key; no V4), Critic; then Repair with the critic's kept findings, or the existing "
               "guards (R_max 0: Accept when clean, else Abstain). Every step is a trace span.",
    "locator": "An agent with search and read_page only (the agent's tools and loop), ending with submit_pages: at "
               "most 5 pages kept, in page order. A document of at most 2 pages is not located: all its pages. "
               "When the locator ends without a valid submit_pages (a limit, a reply with no tool call, no page in "
               "range), the compile gets the page index's top 5 pages for the descriptor's query (the retrieval "
               "arm's pages), reason locate_failed.",
    "compiler": "The single-call retry baseline B2 (attempt 0 and at most one V0/V1 retry) on the pinned compile "
                "prompt with only the located pages, in page order behind their numbers in the whole document, as "
                "the retrieval arm sends them (an equal request replays from the response cache at $0). A repair "
                "is one more B2 from the repair request.",
    "critic": "Gets the located pages, the candidate printed as a plain rate sheet (seasons, periods by hours, "
              "prices with units, tiers, fixed and minimum charges; no JSON) and bill(load_id); returns findings "
              "{page, quote, problem} and one overall score 0-10. Code keeps a finding only if its page is located "
              "and its quote is on that page after V2's whitespace folding; the others are dropped and counted. A "
              "candidate that does not parse is not reviewed.",
    "routing": "After the critic: Repair with the kept findings (with the checks' own problem lines) if at least "
               "one finding was kept, a critic repair is left (1, or 0 once the shrink rule drops it) and the "
               "repair's worst case (its compile and its review) fits the instance's $ limit; otherwise the "
               "existing guards decide Accept or Abstain. The critic reviews the repaired output too. The overall "
               "score is reported and never routes anything.",
    "signals": "Reported per output, never used to route: S, the pinned verifier score without V4 (hard fail, V2 "
               "failures, V5 flag, from the existing scorer); C, the critic alone on the final output (kept "
               "findings, then 10 minus the overall score; an output the critic did not review, because it was "
               "skipped or its run ended without a review, is [1, 10]); S+C (S then C). An output is flagged by S "
               "when any part of S is nonzero, by C when it has a kept finding (or no review), by S+C when by "
               "either. Separation is reported on the runnable outputs (correct or "
               "incorrect): wrong and right outputs flagged (Wilson 95%), AUROC with its item counts, and accuracy "
               "on the outputs a score accepts at 80% coverage (the strictest threshold reaching it).",
    "worst_case": "Per instance, at list price, its parts: the locator's $ cap (none when it is skipped); the "
                  "compile, B2 at max_tokens on both calls with the instance's largest 5 pages (an upper bound for "
                  "any pages it can get); the critic's $ cap; and the critic repair, B2 on the repair request (that "
                  "bound, a reply at max_tokens, the retry section with feedback) plus a second critic cap. The "
                  "machine's $ limit for the instance is the sum of its parts (without the repair once the shrink "
                  "rule drops it), at most $0.013: the machine takes no step (a compile, a review, a repair with its "
                  "review) whose worst case would pass it, so a repair or review that does not fit is not made "
                  "(reason budget:usd_per_instance) and the instance's worst case is that limit. The runner holds "
                  "the plan's sum against min(slice_usd, the workers sub-budget's headroom less the holdout reserve "
                  "at the same settings).",
    "shrink": "Shrink order: the repair with the critic's findings first (every instance's repair part, and the "
              "holdout reserve's), then long documents, the most expensive first, until the worst case fits. "
              "Under --shrink the runner applies it and records it in the marker; without --shrink a plan that does "
              "not fit is refused before anything is sent. The holdout plan takes the tune run's settings.",
    "holdout": "Once the tune run has completed, `utc plan-workers-holdout` writes the holdout plan: the same "
               "settings on the dev holdout instances, run once; nothing is changed afterwards. Holdout results are "
               "reported as totals only.",
    "failure": "A worker run that ends without its end tool is a code (locate_failed, critic_failed), never retried "
               "shorter. A provider outage (a failed call) leaves the job unfinished for --resume, which runs it "
               "again; finished jobs replay from the cache at $0.",
}


@dataclass(frozen=True)
class Sources:
    """What the plans are built from: the pinned bench, the dev-holdout utilities, the baselines plan (its compile
    prompt, versions and V5 source), each row's descriptor and a document's pages (read only for instances that
    passed the dev check)."""

    bench: preflight.Bench
    holdout_utilities: frozenset[str]
    baselines_plan: Mapping[str, Any]
    descriptor_of: Any  # row -> Descriptor
    pages_of: Any  # doc sha256 -> pages
    root: Path = paths.ROOT

    def checked(self) -> tuple[list[dict[str, Any]], int]:
        kept, refused = preflight.dev_checked(self.bench)
        return sorted(kept, key=lambda r: plan_mod.sha_order(r["label"])), refused

    def split(self, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        hold = [r for r in rows if str(r["eiaid"]) in self.holdout_utilities]
        return [r for r in rows if str(r["eiaid"]) not in self.holdout_utilities], hold


def compile_est_bound(template: dict[str, str], descriptor: Descriptor, pages: list[str]) -> int:
    """An upper bound on the estimator size of any first compile request: the document's largest ``MAX_PAGES`` pages
    (by bytes; every set the compile can get has at most that many), plus a margin for their page markers."""
    n = min(len(pages), max(MAX_PAGES, FALLBACK_K))
    largest = sorted(sorted(range(1, len(pages) + 1), key=lambda i: (-len(pages[i - 1].encode()), i))[:n])
    est = estimate_prompt_tokens(ir_prompt.build_messages(template, descriptor, pages, largest))
    return est + MARKER_EST_PER_PAGE * n


def instance_worst(n_pages: int, est: int, retry_overhead: int) -> dict[str, float]:
    """One instance's worst case by part (``PARTS``), from its compile bound ``est``."""
    p, m = price_for(MODEL), int(COMPILE_SETTINGS["max_tokens"])
    repair_est = est + REPLY_EST_PER_TOKEN * m + retry_overhead + FEEDBACK_EST
    return {"locate": 0.0 if n_pages <= SKIP_AT_MOST_PAGES else LOCATOR.max_usd,
            "compile": round(p.compile_worst_usd(est, m, retry_overhead, MAX_SCHEMA_RETRIES), 9),
            "critic": CRITIC.max_usd,
            "repair": round(p.compile_worst_usd(repair_est, m, retry_overhead, MAX_SCHEMA_RETRIES) + CRITIC.max_usd, 9)}


def job_worst(parts: Mapping[str, float], critic_repair: bool) -> float:
    """An instance's worst case: its parts (the repair only when kept), at most ``MAX_USD_PER_INSTANCE``, the
    machine's $ limit for it."""
    return min(MAX_USD_PER_INSTANCE, float(sum(v for k, v in parts.items() if critic_repair or k != "repair")))


def totals(instances: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The plan's worst case: with and without the critic repair (each instance at most its $ limit), and by part
    before that limit."""
    by = {k: round(sum(float(i["worst_usd"][k]) for i in instances), 6) for k in PARTS}
    return {"total": round(sum(job_worst(i["worst_usd"], True) for i in instances), 6),
            "without_critic_repair": round(sum(job_worst(i["worst_usd"], False) for i in instances), 6),
            "by_part": by}


def _instances(src: Sources, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    template = ir_prompt.load_template(src.root / src.baselines_plan["prompt"]["path"])
    ro = int(src.baselines_plan["prompt"]["retry_overhead_tokens_est"])
    out = []
    for r in rows:
        pages = src.pages_of(r["doc_sha256"])
        est = compile_est_bound(template, src.descriptor_of(r), pages)
        out.append({k: r[k] for k in ("label", "eiaid", "doc_sha256", "complexity", "approx_tokens", "n_pages")}
                   | {"compile_prompt_tokens_est_bound": est, "worst_usd": instance_worst(len(pages), est, ro)})
    return out


def _prompt(root: Path, path: str) -> dict[str, Any]:
    return {"path": path, "sha256": sha256_file(root / path), "version": 0}


def workers_settings(root: Path, baselines_plan: Mapping[str, Any], critic_repairs: int) -> dict[str, Any]:
    """The workers' settings as a plan records them."""
    return {"model": MODEL,
            "locator": {"prompt": _prompt(root, LOCATOR_PROMPT), "settings": LOCATOR.settings,
                        "limits": {"max_steps": LOCATOR.max_steps, "max_usd": LOCATOR.max_usd,
                                   "wall_clock_s": LOCATOR.wall_clock_s},
                        "max_pages": MAX_PAGES, "skip_at_most_pages": SKIP_AT_MOST_PAGES,
                        "fallback": {"k": FALLBACK_K, **query.settings()}},
            "compiler": {"baseline": "B2", "prompt": dict(baselines_plan["prompt"]), "settings": COMPILE_SETTINGS,
                         "max_schema_retries": MAX_SCHEMA_RETRIES},
            "critic": {"prompt": _prompt(root, CRITIC_PROMPT), "settings": CRITIC.settings,
                       "limits": {"max_steps": CRITIC.max_steps, "max_usd": CRITIC.max_usd,
                                  "wall_clock_s": CRITIC.wall_clock_s},
                       "score_range": list(critic.SCORE_RANGE), "quote_chars": critic.QUOTE_CHARS,
                       "problem_chars": critic.PROBLEM_CHARS},
            "machine": {"r_max": 0, "critic_repairs": critic_repairs, "v4": False, "v5": False,
                        "max_calls": MAX_CALLS, "max_usd_per_instance": MAX_USD_PER_INSTANCE,
                        "wall_clock_s": WALL_CLOCK_S},
            "caps": {"search_k": tools.SEARCH_K, "query_chars": tools.QUERY_CHARS, "page_chars": tools.PAGE_CHARS,
                     "result_chars": tools.RESULT_CHARS},
            "estimates": {"marker_est_per_page": MARKER_EST_PER_PAGE, "feedback_est": FEEDBACK_EST}}


def _selection(rule: str, rows: Sequence[Mapping[str, Any]], refused: int, holdout: int) -> dict[str, Any]:
    return {"rule": rule, "n": len(rows), "refused_by_dev_check": refused,
            "long": sum(preflight.group_of(r) == "long" for r in rows), "docs": len({r["doc_sha256"] for r in rows}),
            "utilities": len({str(r["eiaid"]) for r in rows}), "holdout_instances": holdout}


@dataclass(frozen=True)
class _Spec:
    """What sets one workers plan apart from another."""

    kind: str  # tune | holdout
    rows: list[dict[str, Any]]
    selection: dict[str, Any]
    critic_repairs: int
    reserve: dict[str, float]


def _worst(insts: Sequence[Mapping[str, Any]], critic_repairs: int) -> dict[str, Any]:
    wc = totals(insts)
    return wc | ({} if critic_repairs else {"total": wc["without_critic_repair"]})


def _plan(src: Sources, spec: _Spec) -> dict[str, Any]:
    insts = _instances(src, spec.rows)
    wc = _worst(insts, spec.critic_repairs)
    base = src.baselines_plan
    return {"kind": spec.kind, "experiment": EXPERIMENT, "split_sha256": src.bench.split["sha256"],
            "order": "sha256(label)", "instances": insts, "selection": spec.selection,
            "calls_per_instance": [{"model": MODEL}], "models": {MODEL: dict(COMPILE_SETTINGS)},
            "workers": workers_settings(src.root, base, spec.critic_repairs), "versions": dict(base["versions"]),
            "v5_source": dict(base["v5_source"]), "sub_budget_usd": SUB_BUDGET_USD, "worst_case_usd": wc,
            "holdout_reserve_usd": spec.reserve,
            "slice_usd": min(plan_mod.ceil_cents(wc["total"]), SUB_BUDGET_USD), "shrink_order": list(SHRINK_ORDER),
            "rules": dict(RULES), "run_once": True}


def holdout_reserve(src: Sources) -> dict[str, float]:
    """The holdout run's worst case, with and without the critic repair, from the bench's dev holdout rows: what the
    tune plan keeps out of the headroom it runs on."""
    wc = totals(_instances(src, src.split(src.checked()[0])[1]))
    return {"with_critic_repair": wc["total"], "without_critic_repair": wc["without_critic_repair"]}


def build_tune_plan(src: Sources) -> dict[str, Any]:
    rows, refused = src.checked()
    tune = src.split(rows)[0]
    sel = _selection("every tune instance (dev GT-R passing the dev check, holdout utilities left out), long "
                     "documents included; sha256(label) order", tune, refused, 0)
    reserve = holdout_reserve(src)
    return {"plan": "Workers tune run: locator, compiler (B2) and critic on every tune dev instance",
            "name": "workers-tune", "run_dir": TUNE_PLAN[1],
            **_plan(src, _Spec("tune", tune, sel, CRITIC_REPAIRS, reserve))}


def build_holdout_plan(src: Sources, critic_repairs: int, tune: Mapping[str, Any]) -> dict[str, Any]:
    """The holdout plan at the tune run's settings (``critic_repairs`` as that run ran)."""
    rows, refused = src.checked()
    hold = src.split(rows)[1]
    sel = _selection("every dev holdout instance passing the dev check; sha256(label) order; reported as totals only",
                     hold, refused, len(hold))
    return {"plan": "Workers holdout run, once: the tune run's settings on the dev holdout",
            "name": "workers-holdout", "run_dir": HOLDOUT_PLAN[1],
            **_plan(src, _Spec("holdout", hold, sel, critic_repairs, {"with_critic_repair": 0.0,
                                                                       "without_critic_repair": 0.0})),
            "tune_run": dict(tune)}


# --- reading a plan -------------------------------------------------------------------------------------------------

def settings_of(plan: Mapping[str, Any], root: Path, critic_repairs: int, max_usd: float) -> Settings:
    """A validated plan's workers as one instance's run reads them; ``critic_repairs`` and ``max_usd`` (the
    instance's worst case) as the run applies them."""
    w = plan["workers"]

    def agent(part: Mapping[str, Any]) -> AgentSettings:
        lim = part["limits"]
        return AgentSettings(dict(part["settings"]), lim["max_steps"], lim["max_usd"], lim["wall_clock_s"])

    from tariff_compiler.workers.instance import load_prompts

    loc, crit, comp = load_prompts(root, {"locator": w["locator"]["prompt"]["path"],
                                          "critic": w["critic"]["prompt"]["path"],
                                          "compile": w["compiler"]["prompt"]["path"]})
    return Settings(w["model"], agent(w["locator"]), agent(w["critic"]), dict(w["compiler"]["settings"]),
                    w["compiler"]["max_schema_retries"], int(w["compiler"]["prompt"]["retry_overhead_tokens_est"]),
                    w["locator"]["max_pages"], w["locator"]["skip_at_most_pages"], w["locator"]["fallback"]["k"],
                    critic_repairs, w["machine"]["max_calls"], max_usd, w["machine"]["wall_clock_s"], loc, crit, comp)


# --- validation -----------------------------------------------------------------------------------------------------

def _settings_problems(plan: Mapping[str, Any], root: Path) -> list[str]:
    """The workers' settings, their prompts and the compile prompt (the baselines plan's, unchanged)."""
    w = plan.get("workers") or {}
    repairs = (w.get("machine") or {}).get("critic_repairs")
    prompts = {part: (w.get(part) or {}).get("prompt") or {} for part in ("locator", "critic", "compiler")}
    bad = {part: why for part, pr in prompts.items() if (why := preflight.prompt_problem(pr, root))}
    problems = [f"{part}_{why}" for part, why in bad.items()]
    baselines = read_json(root / plan_mod.PLAN_FILE)
    if baselines is None or prompts["compiler"] != baselines["prompt"]:
        problems.append("compile_prompt_not_the_baselines")
    if repairs not in (0, CRITIC_REPAIRS) or bad or w != workers_settings(root, {"prompt": prompts["compiler"]},
                                                                         int(repairs or 0)):
        problems.append("workers_settings_changed")
    if "compiler" not in bad and ir_prompt.retry_overhead_tokens(ir_prompt.load_template(
            root / prompts["compiler"]["path"])) != prompts["compiler"].get("retry_overhead_tokens_est"):
        problems.append("retry_overhead_mismatch")
    return problems


def _worst_problems(plan: Mapping[str, Any]) -> list[str]:
    """Each instance's worst case from its compile bound, and the plan's totals from them."""
    w = plan.get("workers") or {}
    insts = plan.get("instances", [])
    ro = int(((w.get("compiler") or {}).get("prompt") or {}).get("retry_overhead_tokens_est") or 0)
    repairs = int((w.get("machine") or {}).get("critic_repairs") or 0)
    if any(i.get("worst_usd") != instance_worst(i["n_pages"], i["compile_prompt_tokens_est_bound"], ro)
           for i in insts) or plan.get("worst_case_usd") != _worst(insts, repairs):
        return ["worst_case_mismatch"]
    return []


def validate_workers_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    """Problems that make a workers plan unrunnable (codes only)."""
    from tariff_compiler import holdout

    problems = preflight.identity_problems(plan, EXPERIMENT, split_sha256)
    if [c.get("model") for c in plan.get("calls_per_instance", [])] != [MODEL] or \
            plan.get("models") != {MODEL: COMPILE_SETTINGS}:
        problems.append("model_settings_not_pinned")
    labels = [i["label"] for i in plan.get("instances", [])]
    if labels != sorted(labels, key=plan_mod.sha_order) or len(set(labels)) != len(labels):
        problems.append("instances_not_in_sha256_order")
    if plan.get("rules") != RULES or plan.get("sub_budget_usd") != SUB_BUDGET_USD:
        problems.append("rules_changed")
    problems += _settings_problems(plan, root) + _worst_problems(plan)
    if plan.get("kind") not in RUN_DIRS or plan.get("run_dir") != RUN_DIRS.get(plan.get("kind", "")):
        problems.append("run_dir_invalid")
    if not 0 < plan.get("slice_usd", 0) <= SUB_BUDGET_USD:
        problems.append("slice_over_limit")
    if plan.get("shrink_order") != SHRINK_ORDER:
        problems.append("shrink_order_invalid")
    held = [str(i["eiaid"]) in holdout.load(root).holdout for i in plan.get("instances", [])]
    if any(held) != (plan.get("kind") == "holdout") or (plan.get("kind") == "holdout" and not all(held)):
        problems.append("holdout_side_wrong")
    return problems


def read_json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None
