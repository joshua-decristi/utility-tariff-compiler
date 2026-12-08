"""The oracle diagnostic's plans: their constants, pre-stated rules and validator. An oracle plan gives the retry
baseline (B2, with B1 as its first attempt) the answer key's pages of each instance's document in place of the whole
document, in the retrieval arm's page-numbered format. It measures whether the context limits accuracy; it is not a
system (``preflight.ORACLE_LABEL``), so every system runner refuses it and only the oracle path of ``utc dev-run
--plan`` runs it.

Five plans, one model each, run in ``STEPS`` order. Each plan holds the instances' IDs, sizes and worst cases, never
their page lists: those live in a git-ignored file (``pages_file``) the plan pins by its sha256 (``pages_sha256``),
written by ``oracle_plans`` (the only module of the system that reads the answer key) through ``utc plan-oracle``.
This module reads neither the answer key nor the recall measure.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from tariff_compiler.bench.plan import DEEPSEEK, GLM
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.llm.models import ModelNotAllowed, price_for
from tariff_compiler.runs import preflight

EXPERIMENT = "oracle_retrieval"
SUB_BUDGET_USD = 0.40  # the owner's sub-budget for this work
CONDITIONS = ("value_pages", "region")
STEPS = (  # (name, condition, group, model), in run order
    ("oracle-value-pages-long-glm", "value_pages", "long", GLM),
    ("oracle-value-pages-long-deepseek", "value_pages", "long", DEEPSEEK),
    ("oracle-region-long-glm", "region", "long", GLM),
    ("oracle-region-long-deepseek", "region", "long", DEEPSEEK),
    ("oracle-value-pages-short-deepseek", "value_pages", "short", DEEPSEEK),
)

CONDITIONS_RULE = (
    "Two oracle conditions, each a list of pages of the instance's document, sent in the baselines prompt in page "
    "order, each behind its [page N] marker with its number in the whole document (the retrieval arm's format; only "
    "the page list differs). Value pages: the pages of the pinned GT-R filter's region (gtr.match) that print one of "
    "the record's distinctive values (retrieval/recall.answer_pages). Region: every page of that region, which also "
    "holds season and time-of-use pages that print no price. An instance with no value page is left out of every "
    "oracle plan and counted (no_answer_pages). Holdout utilities are left out and counted. The per-instance page "
    "lists are kept out of the repository, in a git-ignored file this plan pins by its sha256 (pages_sha256); the "
    "plan holds totals only. Oracle (uses the answer key; not a system): never a system arm, never read by a routing "
    "or escalation rule, never run on the test split.")
DECISION_RULE = (
    "Population: every long tune instance (document over 20k tokens, holdout utilities left out) with at least one "
    "answer page. Context limits accuracy if, on that long population, the better oracle condition beats BM25 k = 5 "
    "by at least 10 points averaged over the two models, with both differences positive. One-sided exact McNemar is "
    "reported, not gating. A \"no\" is written \"the answer key's pages do not lift accuracy over BM25\", and "
    "\"context is not the limit\" only if the region oracle also fails to beat GLM's whole-document row. On \"no\", "
    "the oracle study closes with its report.")
DECISION_DEFINITIONS = (
    "Accuracy: the retry baseline's final output (B2) correct at full coverage (the scorecard's final accuracy). The "
    "two models: GLM and DeepSeek. BM25 k = 5: the committed retrieval-default run (k = 5). Paired instances of a "
    "condition: the population's instances scored (correct, incorrect or compile_failed) in all four of its rows (the "
    "condition on each model and BM25 k = 5 on each model) whose B2 job had its first attempt sent in all four. A job "
    "whose first attempt was not sent or was refused (a stopped run, a budget refusal) is left out of the pairs and "
    "counted; a job whose calls failed (an outage) stays in, scored compile_failed (failure_rule). Difference "
    "(points) for a model: 100 x (oracle correct - BM25 correct) / paired instances. A condition is eligible only if "
    "both of its models' oracle runs were scored; the better condition is the eligible one with the larger mean "
    "difference, a tie going to value pages. Yes: the better condition's mean difference is at least 10 points and "
    "both of its differences are greater than 0, in exact arithmetic. No eligible condition: the rule is not "
    "evaluated. Beat (region against GLM's whole document, on the instances scored and sent in both): strictly more "
    "correct; \"fails to beat\": equal or fewer. Partial: an oracle run whose rows enter the rule has a run marker "
    "that is not completed; the rule is then evaluated on the paired instances and the verdict says partial.")
SEQUENCE_RULE = (
    "Five plans, each run once by utc dev-run --plan, in step order: 1 value pages long GLM, 2 value pages long "
    "DeepSeek, 3 region long GLM, 4 region long DeepSeek, 5 value pages short DeepSeek. Each starts only if its worst "
    "case fits min(its ceiling, the oracle_retrieval sub-budget's headroom) when it starts; the runner refuses "
    "otherwise and nothing is sent. Shrink order, applied by that order: DeepSeek's short-document run (step 5) "
    "first, then the region condition on DeepSeek (step 4); step 5 runs only if step 4 ran. A step refused at its "
    "start ends the sequence: that step and every later one are reported as not run. A step that started is not "
    "resumed (a stopped run is a fair prefix), except the failure rule's one resume when every call that is not ok "
    "failed in a provider outage and none was refused or not sent; it is scored as it stands, and reported as "
    "partial with its refused and not-sent counts when its run marker is not completed. A step left partial only by "
    "calls its job's cap refused lets the next step run; a step stopped by the run's slice or the ledger ends the "
    "sequence, every later step not run. The ledger at its soft cap or a credit error from the provider stops all "
    "paid work. Short-document results are reported, not in the decision rule.")
WORST_CASE_RULE = (
    "Each job (an instance on the plan's model) is B2 at max_tokens on both calls, as in the baselines plan, on its "
    "real oracle prompt; worst_case_usd counts every job. per_instance_cap_usd is the largest job worst case rounded "
    "up to the next $0.0001: the runner refuses a run in which any job's worst case with the real prompt passes it, "
    "and holds every call against it and the run's ceiling; a call over its job's cap is refused alone and the run "
    "goes on. A job the response cache replays whole ($0, nothing sent: the same prompt was sent before) counts $0 "
    "toward the run's worst case (cached_jobs_free); the run marker records how many.")
FAILURE_RULE = plan_mod.FAILURE_RULE
RULES = {"conditions_rule": CONDITIONS_RULE, "decision_rule": DECISION_RULE,
         "decision_definitions": DECISION_DEFINITIONS, "sequence_rule": SEQUENCE_RULE,
         "worst_case_rule": WORST_CASE_RULE, "failure_rule": FAILURE_RULE}  # plan field -> its pre-stated text


def plan_file(name: str) -> str:
    return f"prereg/{name}-plan.json"


def run_dir(name: str) -> str:
    return f"runs/{name}"


def pages_file(name: str) -> str:
    """The git-ignored file of a step's page lists (``data/work/`` is never committed)."""
    return f"data/work/oracle-pages/{name}.json"


def pages_text(pages: Mapping[str, Sequence[int]]) -> str:
    """The page-list file's exact text: label -> 1-based page numbers. Its sha256 is the plan's ``pages_sha256``."""
    return json.dumps({label: list(p) for label, p in pages.items()}, sort_keys=True) + "\n"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def cap_of(worsts: Iterable[float]) -> float:
    """The per-instance cap: the largest job worst case rounded up to the next $0.0001."""
    return math.ceil(round(max(worsts) * 1e4, 6)) / 1e4


def job_worsts(plan: Mapping[str, Any], price_of: plan_mod.PriceOf = price_for) -> list[float]:
    """Each job's worst case (an instance on each of the plan's models): B2 at max_tokens on its estimated prompt, at
    ``price_of``."""
    ro = (plan.get("prompt") or {}).get("retry_overhead_tokens_est", 0)
    settings = plan.get("models") or {}
    return [price_of(c["model"]).compile_worst_usd(i["prompt_tokens_est"], settings[c["model"]]["max_tokens"], ro,
                                                   plan_mod.MAX_SCHEMA_RETRIES)
            for i in plan.get("instances", []) for c in plan.get("calls_per_instance", [])]


def validate_oracle_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    """Problems that make an oracle plan unrunnable (codes only): ``plan_problems`` then ``pages_problems``."""
    return plan_problems(plan, root, split_sha256) + pages_problems(plan, root)


def _step_of(plan: Mapping[str, Any]) -> tuple[Any, ...]:
    models = [c.get("model") for c in plan.get("calls_per_instance", [])]
    return plan.get("step"), plan.get("condition"), plan.get("group"), models, plan.get("run_dir"), \
        plan.get("pages_file")


def _expected_step(name: str) -> tuple[Any, ...] | None:
    for n, (step_name, condition, group, model) in enumerate(STEPS, 1):
        if step_name == name:
            return n, condition, group, [model], run_dir(name), pages_file(name)
    return None


def _cap_problem(plan: Mapping[str, Any]) -> bool:
    try:
        worsts = job_worsts(plan)
    except (KeyError, ValueError, TypeError, ModelNotAllowed):
        return True
    return not worsts or plan.get("per_instance_cap_usd") != cap_of(worsts)


def _steps_problem(plan: Mapping[str, Any]) -> bool:
    steps = plan.get("steps") or []
    if [s.get("name") for s in steps] != [name for name, *_ in STEPS]:
        return True
    own = [s for s in steps if s.get("name") == plan.get("name")]
    return len(own) != 1 or (own[0].get("n"), own[0].get("worst_case_usd")) != (
        len(plan.get("instances", [])), (plan.get("worst_case_usd") or {}).get("total"))


def plan_problems(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    """The plan's own rules (codes only; the page-list file is not read): the shared single-call rules on this
    sub-budget and the steps' run directories; marked oracle and not on the test split; one of ``STEPS`` with its
    condition, group, model, run directory and page-list file; the pre-stated texts; every instance in the plan's
    length group and none carrying a page list; the per-instance cap recomputed; the steps table."""
    problems = plan_mod.single_call_problems(
        plan, root, split_sha256, experiment=EXPERIMENT, settings_ok=plan_mod.amendment_1_settings,
        limit_usd=SUB_BUDGET_USD, run_dir_ok={run_dir(n) for n, *_ in STEPS}.__contains__)
    if plan.get("oracle") is not True:
        problems.append("not_an_oracle_plan")
    if preflight.targets_test(plan):
        problems.append("oracle_on_test")
    if _expected_step(str(plan.get("name"))) != _step_of(plan):
        problems.append("step_changed")
    if plan.get("oracle_label") != preflight.ORACLE_LABEL or plan.get("cached_jobs_free") is not True \
            or any(plan.get(field) != text for field, text in RULES.items()):
        problems.append("rules_changed")
    instances = plan.get("instances", [])
    if any(preflight.group_of(i) != plan.get("group") for i in instances):
        problems.append("instance_group_mismatch")
    if any("pages_sent" in i for i in instances):
        problems.append("pages_sent_in_plan")
    if _cap_problem(plan):
        problems.append("per_instance_cap_mismatch")
    if _steps_problem(plan):
        problems.append("steps_changed")
    return problems


def read_pages(plan: Mapping[str, Any], root: Path) -> dict[str, Any] | None:
    """The plan's page lists, or None unless the file exists, its sha256 is the plan's ``pages_sha256`` and its
    labels are the plan's instances'."""
    path = root / str(plan.get("pages_file", ""))
    if not plan.get("pages_file") or not path.is_file():
        return None
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != plan.get("pages_sha256"):
        return None
    pages = json.loads(data)
    if not isinstance(pages, dict) or set(pages) != {i["label"] for i in plan.get("instances", [])}:
        return None
    return pages


def out_of_range(pages: Mapping[str, Any], n_pages: Mapping[str, int]) -> list[str]:
    """The labels whose list is empty, not strictly increasing whole numbers, or holds a page outside
    ``1..n_pages``."""
    def bad(p: Any, n: int) -> bool:
        if not isinstance(p, list) or not p or any(type(x) is not int for x in p):
            return True
        return any(b <= a for a, b in zip(p, p[1:], strict=False)) or p[0] < 1 or p[-1] > n
    return sorted(label for label, p in pages.items() if bad(p, n_pages[label]))


def pages_problems(plan: Mapping[str, Any], root: Path) -> list[str]:
    """``pages_sent_changed`` unless the page-list file is the one the plan pins (``read_pages``); else
    ``pages_sent_invalid`` if a list is out of range (``out_of_range``) or the lists' total is not
    ``pages_sent_total``."""
    pages = read_pages(plan, root)
    if pages is None:
        return ["pages_sent_changed"]
    n_pages = {i["label"]: int(i["n_pages"]) for i in plan.get("instances", [])}
    if out_of_range(pages, n_pages) or sum(len(p) for p in pages.values()) != plan.get("pages_sent_total"):
        return ["pages_sent_invalid"]
    return []
