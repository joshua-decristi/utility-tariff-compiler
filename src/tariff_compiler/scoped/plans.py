"""The scoped arms' paid plans: their constants, pre-stated rules (``RULES``, written into every plan file before any
call), page source, worst cases and validator.

Every arm (``typed``, ``fixed``, ``model``, and the ``control``: B2 on the same pages) runs on GLM at reasoning effort
high, on each instance's pages as the existing workers' compiler was given them (``page_source``), so only the task
boundaries differ between arms. The populations and representatives are the effort-high comparison's own.

An instance entry holds its IDs, its group, its pages and page source, the existing workers' Locate $ on it, the
request-size estimates its worst cases come from, whether its control job is free (its request is the comparator's,
replayed from the cache) and its job worst case under every arm. Entries are the same in every arm's plan.

Subset plans are sized from the representative runs' measured cost (``measure``, ``size``): a cell (arm, group) is its
representative job's $ scaled to the group's mean request size; the cells kept and the short N are what fits the
sub-budget less the representative spend and the holdout reserve, shrinking long cells first. The holdout plan runs
the best new arm once on the dev holdout instances, sized at that reserve (``build_holdout_plan``).

This module reads call records of the existing workers' runs (their page lists and Locate $) and of the representative
runs (statuses, tokens and charges), documents and plans; never the answer key nor a reply.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import holdout
from tariff_compiler.bench.plan import GLM
from tariff_compiler.compiler import prompt as ir_prompt
from tariff_compiler.data.blobs import sha256_file
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun import reasoning_plans
from tariff_compiler.llm.client import estimate_prompt_tokens
from tariff_compiler.llm.template import Descriptor
from tariff_compiler.retrieval import oracle
from tariff_compiler.runs import lifecycle, preflight, records
from tariff_compiler.runs.preflight import RunRefused
from tariff_compiler.scoped import decompose, job, parts

EXPERIMENT = "scoped_workers"
SUB_BUDGET_USD = 1.50
ARMS = ("typed", "fixed", "model", "control")
NEW_ARMS = ARMS[:3]
GROUPS = ("short", "long")
MODEL = GLM
SETTINGS: dict[str, Any] = reasoning_plans.high(GLM)
TEMPERATURE = 0.0
MAX_SCHEMA_RETRIES = 1
MARGIN = 1.5
N_CAP = 39
N_FLOOR = 10
PROMPT = "prereg/scoped-prompt-v0.md"
PLAN_KINDS = ("representative", "subset", "holdout")
COMPARATOR = {g: reasoning_plans.plan_file(reasoning_plans.subset_name(GLM, g)) for g in GROUPS}
WORKERS_RUN = {"tune": "runs/workers-tune", "holdout": "runs/workers-holdout"}
WORKERS_RECORD = "deepseek.json"  # the existing workers' record file name under calls/<label>/
PAGE_SOURCES = ("whole_document", "located", "bm25_fallback")
IDS = ("label", "eiaid", "doc_sha256", "complexity", "approx_tokens", "n_pages")
SHRINK_STEPS = ((("model", "long"),), (("fixed", "long"),), (("typed", "long"), ("control", "long")))  # cells dropped
SEQUENCE = (("typed", "short"), ("fixed", "short"), ("model", "short"), ("control", "short"), ("typed", "long"),
            ("control", "long"), ("fixed", "long"), ("model", "long"))

SETTINGS_RULE = (
    "Amendment 29 (owner, 2026-12-08). Every arm runs on z-ai/glm-5.3-flash with the effort-high comparison's request "
    "settings exactly: reasoning {\"effort\": \"high\"}, max_tokens 32768, temperature 0, sample index 0, on "
    "relace/fp4 without fallbacks, priced at that comparison's table (amendment 28: 0.0399 input, 0.0815 output per 1M "
    "tokens). A plan is refused when these settings differ from the comparator plans'. max_tokens is never raised: a "
    "reply stopped at max_tokens is parsed as it is (a truncated part fails its check and starts its one retry; a "
    "final truncated part is missing), counted per row. Every call is charged to the scoped_workers sub-budget "
    "($1.50).")
POPULATION_RULE = (
    "Short: the 39 instances of the effort-high comparison's GLM short plan (the first 39 of the 59 short dev tune "
    "instances in sha256(label) order). Long: the 39 instances of its GLM long plan (every long dev tune instance). "
    "Order within each group: sha256(label). Representatives: the comparator's own (its long plan's representative "
    "block). Holdout: every dev holdout instance passing the dev check, sha256(label) order, reported as counts only.")
PAGE_SOURCE_RULE = (
    "Each instance's pages are the pages the existing workers' compiler was given: the located pages of that "
    "instance's record in runs/workers-tune (runs/workers-holdout for the holdout), whatever the locator's reason. "
    "Reason located: the locator's submitted pages (page source located; whole_document when they are every page). "
    "Reason locate_skipped:short_document: every page (whole_document). Reason locate_failed: the page index's top 5 "
    "for the descriptor's query that the record holds (bm25_fallback). The same pages serve every arm; a plan whose "
    "pages differ from the records is refused (page_source_changed), and a missing record or page list refuses the "
    "writer (page_source_missing). Each entry also records the list $ of the existing workers' Locate step on it "
    "(locator_usd; 0 when skipped), reported as the cost a system would add to locate and never used to route. "
    "Nothing here reads the answer key.")
SCOPE_RULE = (
    "Kinds, in canonical order: identity (applicability, a sentence of at most 300 characters that is context only), "
    "calendar (seasons, periods), energy, demand_tou, demand_flat, fixed (fixed_charges), minimum (minimum_charges); "
    "any part may carry assumptions and unsupported. A sub-task is a set of kinds and the pages it is sent: one call "
    "and at most one retry whose reply is one JSON object holding only its kinds' fields. Sub-tasks run one after "
    "another in dependency order: by the lowest canonical index among their kinds other than identity (an "
    "identity-only sub-task first). Typed parts: one sub-task with all seven kinds and every given page. Fixed scopes: "
    "identity; calendar; energy; demand_tou, demand_flat, fixed and minimum together, each with every given page. "
    "Model-defined scopes: the planner's split, else the fixed scopes. Control: the retry baseline B2 on the pinned IR "
    "prompt with the given pages and one schema retry.")
PART_RULE = (
    "A part is read as JSON (the format codes as everywhere; a top-level meta key is dropped) and validated by its "
    "sub-task's part schema, built from the IR types with unknown fields refused (a field of a kind the sub-task does "
    "not hold is v0_invalid). Its checks: V1 on a program built from the earlier sub-tasks' final parts and this one, "
    "keeping only the findings on this sub-task's fields; and, for a sub-task holding calendar with periods, every "
    "(daytype, month, hour) cell covered by some period (else calendar_cell_uncovered). A part failing its format, "
    "schema or checks is retried once with the failed lines. The first part is attempt 0's when it passed its schema; "
    "the final part the latest attempt's that did. A call with no reply is never retried within the job; the next "
    "sub-tasks still run. A retry of a sub-task without calendar started by a coverage finding after the calendar ran "
    "is counted (coverage_retries_outside_calendar), not acted on.")
CONTEXT_RULE = (
    "A later sub-task is given, as one JSON object built by code from earlier sub-tasks' final parts (never from the "
    "answer key): the applicability; the seasons (name, months) and period rules (no provenance) when it holds "
    "energy or demand_tou; the seasons alone when it holds demand_flat; none of what it fills itself; the text none "
    "when empty. Every {{ and }} in it is broken up so model text is never read as a placeholder. The context and the "
    "pages sent are scanned for instruction-like passages, which are logged and ignored.")
PLANNER_RULE = (
    "Model-defined scopes: one planner call given the descriptor, the given pages and their numbers, returning at "
    "most 7 sub-tasks, each its kinds and pages. Checked in this order, every problem reported: format; schema (kinds "
    "from the closed list, 1 to 7 sub-tasks, 1 to 7 kinds and 1 to 50 pages each); kind_repeated; page_not_given; "
    "no_charge_kind; calendar_missing. One retry with the problem lines; then the fixed scopes (plan_failed). A "
    "planner call with no reply is not retried: the fixed scopes at once (plan_not_answered). The two are counted "
    "apart.")
ASSEMBLY_RULE = (
    "The program is assembled by code from the parts: each field a part gave, in RateProgram's field order; "
    "assumptions and unsupported concatenated in sub-task order and capped; applicability never in the program. The "
    "final output assembles the final parts. The first output assembles the first parts, and is known only when "
    "every sub-task's attempt 0 saw the context the first parts give; otherwise it is left out of the first-output "
    "measures with the reason context_from_retried_part. Both outputs are scored by the existing scorer, unchanged. "
    "Flagged: the planner's attempt 0 failed or got no reply, or a sub-task's attempt 0 failed its format, schema or "
    "checks or got no reply; the control: B2's retry condition. No arm abstains.")
RECORD_RULE = (
    "Each job's record (git-ignored) holds IDs, the arm, the pages and page source, the planner's attempts and "
    "fallback, each sub-task's kinds, pages, context size, attempts, problem codes and outcome, the control's "
    "attempts, whether the first output is known, cap refusals, completeness and every call in the order made "
    "(status, cache key, error): codes and numbers only, never a reply, a page, the applicability or a program. A job "
    "is complete when every call answered or was refused by its own job's cap.")
COST_RULE = (
    "List $ of an ok attempt: its reported tokens at the table's prices, cached attempts counted. A row's own $ is "
    "its jobs' ok attempts' $; the scorecard's $ per compilation for a scoped arm or the control adds the existing "
    "workers' Locate $; the comparator's $ is its B2 attempts at the same table. Billed $: each ok attempt's cached "
    "reply's reported cost, missing ones counted.")
WORST_CASE_RULE = (
    "A call's worst case is its estimated prompt at the input price plus 32768 output tokens. cw(e) is one call and "
    "one retry at max_tokens on a first request of estimate e (the retry carrying that request, a reply at max_tokens "
    "and the scoped prompt's retry section). est_bound: the estimate of a sub-task request holding all seven kinds, "
    "every given page and an empty context, plus 16000 for a context. Job worst case: typed cw(est_bound); fixed 4 "
    "cw(est_bound); model cw(planner estimate) + 7 cw(est_bound); control B2's worst case on its first request with "
    "the IR prompt's retry overhead, and 0 when the job is free: its pages are the whole document and its label is in "
    "the comparator plan of its group (the request is then the comparator's, byte for byte, and replays from the "
    "cache). The per-instance cap is the largest job worst case rounded up to $0.0001, a free job counted at its B2 "
    "worst case (its calls are still held against the cap before the cache answers); a call over its job's cap is "
    "refused alone. The plan's worst case is the sum of its job worst cases. A representative plan's slice is that sum "
    "rounded up to the cent, at most $1.50.")
SIZING_RULE = (
    "Representative step: four plans, typed, fixed, model, control, each with the long then the short "
    "representative. Sizing refuses when a representative plan or run is missing or stopped short, or live charges "
    "pass 1.01 times their list $. A representative job's measured $ is its ok attempts' $ at the larger of charge "
    "and list price; a job with a failed attempt is measured at its job worst case; one with a call refused by its "
    "own cap at its ok attempts' $ plus its job worst case. cell(arm, group) = that $ times max(1, the group's mean "
    "B2 prompt estimate over the representative's). Holdout reserve = 1.5 x the holdout count x the largest short "
    "cell of the new arms. Available = $1.50 - the representative spend - the holdout reserve. The cost of a choice "
    "is the sum over kept cells of 1.5 x cell x paid jobs (the control's free jobs not paid). Start with all eight "
    "cells at N = 39 per group; while the cost passes the available $: drop model long; then fixed long; then typed "
    "long with the control long; then N short = the largest N from 10 to 39 that fits; none: subset_unaffordable. "
    "Each kept cell runs the first N of its group in sha256(label) order. Sizing reads no correctness.")
SEQUENCE_RULE = (
    "Representative plans run typed, fixed, model, control; subset plans, those written, typed short, fixed short, "
    "model short, control short, typed long, control long, fixed long, model long. The holdout reserve is held out of "
    "the headroom at start and during the run. Each plan starts only if its worst case (representative) or the "
    "smaller of its sized $ and its unfinished jobs' worst case (subset, holdout) fits min(its slice, the "
    "scoped_workers headroom less the reserve); otherwise nothing is sent and it and every later plan are not run. A "
    "run stopped by the slice or the ledger is a fair prefix, reported as partial, not resumed, and ends the "
    "sequence. A run left partial only by its own job caps or by calls still failed after the failure rule's one "
    "resume lets the next plan run. A credit error or the ledger at its soft cap stops all paid work.")
HOLDOUT_RULE = (
    "Once every subset run with a run marker is scored, the best new arm runs once on the dev holdout instances with "
    "its own pages from runs/workers-holdout; its sized $ is the holdout reserve, its slice its worst case rounded up "
    "to the cent (at most $1.50), and nothing is held back after it. Reported as counts only.")
REPORT_RULE = (
    "Dev tune only, exploratory, no multiplicity correction. Per group, on the instances scored and sent in the "
    "comparator (GLM effort high B2 on the whole document) and in every scoped row that ran the group (a job holding "
    "a call cut by the run's stop is left out and counted): the scorecard with Wilson 95% intervals; paired counts "
    "and the one-sided exact McNemar test of each arm against the comparator and of each new arm against the "
    "control, deciding nothing; errors by component; the long-document diagnosis' never-solved instances; the "
    "decompositions the planner chose; money. The existing workers and the committed retry baselines are labelled "
    "rows (model or setting differs). No label on any page.")
BEST_ARM_RULE = (
    "Only a run that completed informs a choice. Best new arm: among typed, fixed and model whose short subset run "
    "completed, the most correct on the paired instances of the groups in which every candidate's run completed; "
    "ties to the lower mean own list $ per instance, then typed, fixed, model; none or no paired instance: no best "
    "new arm and no holdout run. Best arm: among the best new arm, GLM effort high B2 and the existing workers, on the "
    "same instances, the most correct; ties to the lower mean $ per instance, then GLM effort high B2, then the "
    "existing workers; a row read from a run that did not complete is left out of the choice. The control is never a "
    "candidate.")

RULES: dict[str, str] = {
    "settings_rule": SETTINGS_RULE, "population_rule": POPULATION_RULE, "page_source_rule": PAGE_SOURCE_RULE,
    "scope_rule": SCOPE_RULE, "part_rule": PART_RULE, "context_rule": CONTEXT_RULE, "planner_rule": PLANNER_RULE,
    "assembly_rule": ASSEMBLY_RULE, "record_rule": RECORD_RULE, "cost_rule": COST_RULE,
    "worst_case_rule": WORST_CASE_RULE, "sizing_rule": SIZING_RULE, "sequence_rule": SEQUENCE_RULE,
    "holdout_rule": HOLDOUT_RULE, "report_rule": REPORT_RULE, "best_arm_rule": BEST_ARM_RULE,
    "failure_rule": plan_mod.FAILURE_RULE,
}


def rep_name(arm: str) -> str:
    return f"scoped-rep-{arm}"


def subset_name(arm: str, group: str) -> str:
    return f"scoped-{arm}-{group}"


HOLDOUT_NAME = "scoped-holdout"


def plan_file(name: str) -> str:
    return f"prereg/{name}-plan.json"


def run_dir(name: str) -> str:
    return f"runs/{name}"


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


@dataclass(frozen=True)
class Sources:
    """What the plans are built from, all under ``root``: the comparator plans (by group), the baselines plan (its IR
    prompt, versions and V5 source), the dev-holdout utilities, both prompts, each instance-table row by label (its
    descriptor and IDs) and a document's pages. The existing workers' records are read by ``record``."""

    root: Path
    split_sha256: str
    comparators: Mapping[str, Mapping[str, Any]]
    baselines_plan: Mapping[str, Any]
    holdout_utilities: frozenset[str]
    scoped_template: dict[str, str]
    ir_template: dict[str, str]
    rows: Mapping[str, Mapping[str, Any]]
    pages_of: Callable[[str], list[str]]
    descriptor_of: Callable[[Mapping[str, Any]], Descriptor]
    holdout_labels: tuple[str, ...] = ()  # the dev holdout instances passing the dev check, sha256(label) order

    def labels(self, group: str) -> list[str]:
        """The group's population in sha256(label) order."""
        return sorted((i["label"] for i in self.comparators[group]["instances"]), key=plan_mod.sha_order)

    def representatives(self) -> dict[str, str]:
        """The comparator's representative label per group."""
        rep = self.comparators["long"]["reasoning_effort"]["representative"]
        return {g: rep[g]["label"] for g in GROUPS}

    def record(self, run: str, label: str) -> dict[str, Any] | None:
        return read_record(self.root, run, label)


def read_record(root: Path, run: str, label: str) -> dict[str, Any] | None:
    """The existing workers' call record of ``label`` in ``run``, or None."""
    path = root / run / "calls" / label / WORKERS_RECORD
    return _json(path) if path.is_file() else None


def load_sources(root: Path, split_sha256: str, rows: Mapping[str, Mapping[str, Any]],  # noqa: PLR0913
                 pages_of: Callable[[str], list[str]], descriptor_of: Callable[[Mapping[str, Any]], Descriptor],
                 holdout_labels: Sequence[str] = ()) -> Sources:
    baselines = _json(root / plan_mod.PLAN_FILE)
    return Sources(root, split_sha256, {g: _json(root / COMPARATOR[g]) for g in GROUPS}, baselines,
                   holdout.holdout_utilities(root), parts.load(root / PROMPT),
                   ir_prompt.load_template(root / baselines["prompt"]["path"]), rows, pages_of, descriptor_of,
                   tuple(sorted(holdout_labels, key=plan_mod.sha_order)))


# --- page source and entries ----------------------------------------------------------------------------------------

def page_source(record: Mapping[str, Any] | None, n_pages: int) -> tuple[list[int], str]:
    """The pages the existing workers' compiler was given on this instance and their source. Refuses
    ``page_source_missing`` when there is no record or no page list."""
    located = ((record or {}).get("outcome") or {}).get("located") or {}
    pages, reason = located.get("pages"), str(located.get("reason", ""))
    every = list(range(1, n_pages + 1))
    if reason.startswith("locate_skipped:short_document"):
        return every, "whole_document"
    if not pages or not reason.startswith(("located", "locate_failed:")):
        raise RunRefused("page_source_missing")
    pages = [int(p) for p in pages]
    if reason.startswith("locate_failed:"):
        return pages, "bm25_fallback"
    return pages, "whole_document" if pages == every else "located"


def locator_usd(record: Mapping[str, Any]) -> float:
    """The list $ of the existing workers' Locate step on the instance (0 when it was skipped)."""
    attempts = (record.get("outcome") or {}).get("attempts") or []
    return round(sum(float(a.get("usd") or 0) for a in attempts if a.get("kind") == "locate"), 9)


def is_free(pages: Sequence[int], n_pages: int, label: str, comparator_labels: set[str]) -> bool:
    """The control job's request is the comparator's: every page, and the label in the comparator plan."""
    return list(pages) == list(range(1, n_pages + 1)) and label in comparator_labels


def _cw(est: int, ro: int) -> float:
    return reasoning_plans.price_of(MODEL).compile_worst_usd(est, SETTINGS["max_tokens"], ro, MAX_SCHEMA_RETRIES)


def job_worst(arm: str, entry: Mapping[str, Any], ro_s: int, ro_ir: int, *, free_at_zero: bool = True) -> float:
    """One job's worst case at the table's prices. A free control job is 0 unless ``free_at_zero`` is False (its
    calls are still held against the per-instance cap)."""
    if arm == "control":
        if entry["free"] and free_at_zero:
            return 0.0
        return round(_cw(entry["prompt_tokens_est"], ro_ir), 10)
    bound = _cw(entry["est_bound"], ro_s)
    n = {"typed": 1, "fixed": len(decompose.FIXED_GROUPS), "model": decompose.MAX_SUBTASKS}[arm]
    return round(n * bound + (_cw(entry["planner_est"], ro_s) if arm == "model" else 0.0), 10)


def _overheads(src: Sources) -> tuple[int, int]:
    return ir_prompt.retry_overhead_tokens(src.scoped_template), int(src.baselines_plan["prompt"][
        "retry_overhead_tokens_est"])


def _group_of(src: Sources, label: str, row: Mapping[str, Any]) -> str:
    for g in GROUPS:
        if any(i["label"] == label for i in src.comparators[g]["instances"]):
            return g
    return preflight.group_of(row)


def estimates(scoped_template: dict[str, str], ir_template: dict[str, str], desc: Descriptor, doc: list[str],
              pages: Sequence[int]) -> dict[str, int]:
    """The request-size estimates an instance's worst cases come from: the control's B2 first request on its pages,
    a sub-task request holding every kind and every given page plus room for a context, and the planner's request."""
    sent = {n: doc[n - 1] for n in pages}
    return {
        "prompt_tokens_est": estimate_prompt_tokens(ir_prompt.build_messages(ir_template, desc, doc, list(pages))),
        "est_bound": estimate_prompt_tokens(parts.subtask_messages(scoped_template, desc, parts.KINDS, sent, "none"))
        + parts.CONTEXT_EST,
        "planner_est": estimate_prompt_tokens(decompose.planner_messages(scoped_template, desc, sent))}


def entries(src: Sources, labels: Sequence[str], run: str) -> list[dict[str, Any]]:
    """Each label's entry, in the order given: IDs, group, pages and their source (from ``run``'s records), Locate $,
    the request estimates, whether its control job is free, and its job worst case under every arm."""
    ro_s, ro_ir = _overheads(src)
    out = []
    for label in labels:
        row = src.rows[label]
        doc = src.pages_of(row["doc_sha256"])
        record = src.record(run, label)
        pages, kind = page_source(record, len(doc))
        assert record is not None
        group = _group_of(src, label, row)
        comparator = {i["label"] for i in src.comparators[group]["instances"]}
        e: dict[str, Any] = {k: row[k] for k in IDS} | {
            "group": group, "pages": pages, "page_source": kind, "locator_usd": locator_usd(record),
            **estimates(src.scoped_template, src.ir_template, src.descriptor_of(row), doc, pages),
            "free": is_free(pages, len(doc), label, comparator)}
        e["worst_usd"] = {arm: job_worst(arm, e, ro_s, ro_ir) for arm in ARMS}
        out.append(e)
    return out


# --- plans ----------------------------------------------------------------------------------------------------------

def _money(instances: Sequence[Mapping[str, Any]], arm: str, ro_s: int, ro_ir: int) -> dict[str, Any]:
    """The plan's worst case (its job worst cases summed) and its per-instance cap."""
    total = round(sum(float(i["worst_usd"][arm]) for i in instances), 9)
    held = [job_worst(arm, i, ro_s, ro_ir, free_at_zero=False) for i in instances]
    return {"worst_case_usd": {"total": total}, "per_instance_cap_usd": oracle.cap_of(held)}


def plan_name(kind: str, arm: str, group: str | None) -> str:
    return rep_name(arm) if kind == "representative" else HOLDOUT_NAME if kind == "holdout" else \
        subset_name(arm, str(group))


def _plan(src: Sources, arm: str, kind: str, group: str | None, instances: list[dict[str, Any]]) -> dict[str, Any]:
    name = plan_name(kind, arm, group)
    ro_s, ro_ir = _overheads(src)
    scoped_prompt = {"path": PROMPT, "sha256": sha256_file(src.root / PROMPT), "retry_overhead_tokens_est": ro_s}
    money = _money(instances, arm, ro_s, ro_ir)
    base = src.baselines_plan
    return {
        "plan": f"Scoped workers, {arm} arm, {kind}: GLM at reasoning effort high on the existing workers' pages",
        "name": name, "run_dir": run_dir(name), "kind": kind, "experiment": EXPERIMENT,
        "split_sha256": src.split_sha256,
        "order": "long representative, then short representative" if kind == "representative" else "sha256(label)",
        "instances": instances,
        "calls_per_instance": [{"model": MODEL, "sample_index": 0, "temperature": TEMPERATURE}],
        "models": {MODEL: dict(SETTINGS)}, "price_overrides": reasoning_plans.override_block(),
        "prompt": dict(base["prompt"]),
        "scoped": {"arm": arm, "group": group,
                   "prompt": scoped_prompt,
                   "max_schema_retries": MAX_SCHEMA_RETRIES, "max_subtasks": decompose.MAX_SUBTASKS,
                   "context_est": parts.CONTEXT_EST},
        "page_source": page_source_counts(instances), "comparator": dict(COMPARATOR),
        "versions": dict(base["versions"]), "v5_source": dict(base["v5_source"]), "sub_budget_usd": SUB_BUDGET_USD,
        **money, "slice_usd": min(plan_mod.ceil_cents(money["worst_case_usd"]["total"]), SUB_BUDGET_USD),
        "holdout_reserve_usd": 0.0, "rules": dict(RULES), "run_once": True}


def page_source_counts(instances: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    got = Counter(i["page_source"] for i in instances)
    return {k: got[k] for k in PAGE_SOURCES}


def representative_labels(src: Sources) -> list[str]:
    reps = src.representatives()
    return [reps["long"], reps["short"]]


def build_representative_plans(src: Sources) -> dict[str, dict[str, Any]]:
    """One plan per arm, in ``ARMS`` order, by name: the long then the short representative. Refuses
    ``page_source_missing`` as ``page_source`` does."""
    instances = entries(src, representative_labels(src), WORKERS_RUN["tune"])
    return {rep_name(arm): _plan(src, arm, "representative", None, instances) for arm in ARMS}


# --- measured cost, sizing and the subset plans ---------------------------------------------------------------------

Cells = Mapping[tuple[str, str], float]  # (arm, group) -> $ of one job


@dataclass(frozen=True)
class Measured:
    """What the representative runs give the sizing rule: the cells, the spend those runs made, the holdout reserve
    and the $ left for the subsets, the jobs measured at their worst case (per arm), each group's entries in
    sha256(label) order, and the representative plans' sha256 and run states."""

    cells: dict[tuple[str, str], float]
    representative_spend_usd: float
    holdout_reserve_usd: float
    available_usd: float
    n_holdout: int
    at_worst: dict[str, dict[str, int]]
    entries: dict[str, list[dict[str, Any]]]
    representative_plans: dict[str, str]
    representative_runs: dict[str, dict[str, Any]]


def _list_usd(attempt: Mapping[str, Any]) -> float:
    return reasoning_plans.price_of(MODEL).usage_usd(attempt.get("prompt_tokens") or 0,
                                                     attempt.get("completion_tokens") or 0)


def _paid_usd(attempt: Mapping[str, Any]) -> float:
    return max(float(attempt.get("charged_usd") or 0.0), _list_usd(attempt))


def cell_usd(job_usd: float, rep_est: int, mean_est: float) -> float:
    """A cell: its representative job's $ scaled up (never down) by the group's mean request size over the
    representative's."""
    return round(job_usd * max(1.0, mean_est / rep_est), 9)


def holdout_reserve(cells: Cells, n_holdout: int) -> float:
    """1.5 x the holdout count x the dearest new arm's short cell."""
    return round(MARGIN * n_holdout * max(cells[arm, "short"] for arm in NEW_ARMS), 6)


Job = tuple[str, Mapping[str, Any], Mapping[str, Any]]  # (arm, plan instance, its job record)


def _representative_jobs(root: Path) -> tuple[list[Job], dict[str, str], dict[str, dict[str, Any]]]:
    """Every representative job with its record, the plans' sha256 and the runs' states. Refuses
    ``representative_plans_missing``, ``representative_run_missing`` and ``representative_incomplete`` (a plan
    instance with no record, or a record holding a call cut by the run's stop)."""
    names = {arm: rep_name(arm) for arm in ARMS}
    if missing := [n for n in names.values() if not (root / plan_file(n)).is_file()]:
        raise RunRefused("representative_plans_missing", missing)
    jobs: list[Job] = []
    shas, runs = {}, {}
    for arm, name in names.items():
        path = root / plan_file(name)
        plan = _json(path)
        shas[name] = sha256_file(path)
        marker = lifecycle.read_marker(root / plan["run_dir"])
        if marker is None:
            raise RunRefused("representative_run_missing", name)
        runs[name] = {"status": marker.get("status"), "plan_sha256": marker.get("plan_sha256")}
        recs = {r["label"]: r for r in records.load(root / plan["run_dir"]) if r.get("arm") == arm}
        for inst in plan["instances"]:
            rec = recs.get(inst["label"])
            if rec is None or any(job.stopped(c) for c in rec["calls"]):
                raise RunRefused("representative_incomplete", {"plan": name, "has_record": rec is not None})
            jobs.append((arm, inst, rec))
    return jobs, shas, runs


def _charged_over_list(jobs: Sequence[Job]) -> list[str]:
    """The arms whose live ok attempts were charged more than 1.01 times their list $ in total."""
    totals: dict[str, list[float]] = {}
    for arm, _, rec in jobs:
        for a in job.saved_attempts(rec):
            if a["status"] == "ok" and not a.get("cached"):
                t = totals.setdefault(arm, [0.0, 0.0])
                t[0] += float(a.get("charged_usd") or 0.0)
                t[1] += _list_usd(a)
    return [arm for arm in ARMS if arm in totals and totals[arm][0] > 1.01 * totals[arm][1]]


def measure(src: Sources) -> Measured:
    """The representative runs measured for the sizing rule (records read in batch; nothing per item returned).
    A job's $ is its ok attempts' $ (each at the larger of charge and list price, cached ones counted); a job with a
    failed call is measured at its job worst case, one with a call refused by its own cap at its ok $ plus its job
    worst case. The spend is every ok attempt's $ plus each job with a failed call at its worst case (its
    reservation stays held). Refuses as ``_representative_jobs`` does, then ``charged_over_list_price``."""
    jobs, shas, runs = _representative_jobs(src.root)
    if over := _charged_over_list(jobs):
        raise RunRefused("charged_over_list_price", over)
    spend = 0.0
    measured: dict[tuple[str, str], float] = {}
    at_worst = {arm: {"measured_at_worst_failed": 0, "measured_with_worst_cap_refused": 0} for arm in ARMS}
    for arm, inst, rec in jobs:
        worst = float(inst["worst_usd"][arm])
        ok = sum(_paid_usd(a) for a in job.saved_attempts(rec) if a["status"] == "ok")
        failed = any(c["status"] == "failed" for c in rec["calls"])
        capped = any(c["status"] == "refused" for c in rec["calls"])  # only its own cap: a stop was refused above
        spend += ok + (worst if failed else 0.0)
        if capped:
            at_worst[arm]["measured_with_worst_cap_refused"] += 1
        elif failed:
            at_worst[arm]["measured_at_worst_failed"] += 1
        measured[arm, inst["group"]] = round(ok + worst if capped else worst if failed else ok, 9)
    by_group = {g: entries(src, src.labels(g), WORKERS_RUN["tune"]) for g in GROUPS}
    reps = src.representatives()
    cells: dict[tuple[str, str], float] = {}
    for g in GROUPS:
        rep_est = next(e["prompt_tokens_est"] for e in by_group[g] if e["label"] == reps[g])
        mean_est = sum(e["prompt_tokens_est"] for e in by_group[g]) / len(by_group[g])
        for arm in ARMS:
            cells[arm, g] = cell_usd(measured[arm, g], rep_est, mean_est)
    reserve = holdout_reserve(cells, len(src.holdout_labels))
    rep_spend = round(spend, 9)
    return Measured(cells, rep_spend, reserve, round(SUB_BUDGET_USD - rep_spend - reserve, 6),
                    len(src.holdout_labels), at_worst, by_group, shas, runs)


def _paid_jobs(cell: tuple[str, str], n: int, free: Mapping[str, Sequence[bool]]) -> int:
    """Jobs of the cell's first N that are paid: all of them, but for the control its non-free ones."""
    arm, g = cell
    return n if arm != "control" else sum(not f for f in free[g][:n])


def _cost(cells: Cells, kept: Sequence[tuple[str, str]], n: Mapping[str, int],
          free: Mapping[str, Sequence[bool]]) -> float:
    return round(sum(MARGIN * cells[c] * _paid_jobs(c, n[c[1]], free) for c in kept), 6)


def size(cells: Cells, free: Mapping[str, Sequence[bool]], available_usd: float) -> dict[str, Any]:
    """The sizing rule. ``free``: per group, whether each of its population's control jobs is free, in sha256(label)
    order. Starts with every cell at its group's whole population (at most 39); while the cost passes the available
    $, applies the next shrink step (drop model long; fixed long; typed and control long; then the largest short N
    from 10 that fits). Returns the inputs, the steps applied, N per group kept, the cost and the kept cells in
    sequence order with their N and sized $. Refuses ``subset_unaffordable`` when no short N from 10 fits."""
    kept = [c for c in SEQUENCE if c in cells]
    n = {g: min(N_CAP, len(free[g])) for g in GROUPS}
    steps: list[str] = []
    for drop in SHRINK_STEPS:
        if _cost(cells, kept, n, free) <= available_usd:
            break
        kept = [c for c in kept if c not in drop]
        steps.append("+".join(f"{arm}-{g}" for arm, g in drop))
    if _cost(cells, kept, n, free) > available_usd:
        fits = [k for k in range(N_FLOOR, n["short"] + 1) if _cost(cells, kept, n | {"short": k}, free)
                <= available_usd]
        if not fits:
            raise RunRefused("subset_unaffordable", {"available_usd": available_usd, "shrink_steps": steps})
        n["short"] = max(fits)
        steps.append("n_short")
    groups = {g for _, g in kept}
    return {"cells": {arm: {g: cells[arm, g] for g in GROUPS if (arm, g) in cells} for arm in ARMS
                      if any((arm, g) in cells for g in GROUPS)},
            "free": {g: list(free[g]) for g in GROUPS}, "available_usd": available_usd, "margin": MARGIN,
            "shrink_steps": steps, "n": {g: n[g] for g in GROUPS if g in groups},
            "cost_usd": _cost(cells, kept, n, free),
            "sequence": [{"name": subset_name(arm, g), "arm": arm, "group": g, "n": n[g],
                          "sized_usd": _cost(cells, [(arm, g)], n, free)} for arm, g in kept]}


def cells_of_json(cells: Mapping[str, Mapping[str, float]]) -> dict[tuple[str, str], float]:
    """A plan's ``sizing.cells`` (arm -> group -> $) as ``size`` takes them."""
    return {(arm, g): usd for arm, by in cells.items() for g, usd in by.items()}


def build_subset_plans(src: Sources, measured: Measured) -> dict[str, dict[str, Any]]:
    """One plan per kept cell, in sequence order, by name: the first N of its group in sha256(label) order, its sized
    $, the available $ as its slice and the holdout reserve held back. Refuses as ``size`` does."""
    free = {g: [e["free"] for e in measured.entries[g]] for g in GROUPS}
    sized = size(measured.cells, free, measured.available_usd)
    block = sized | {"representative_spend_usd": measured.representative_spend_usd,
                     "holdout_reserve_usd": measured.holdout_reserve_usd, "n_holdout": measured.n_holdout,
                     "measured_at_worst": measured.at_worst, "representative_plans": measured.representative_plans,
                     "representative_runs": measured.representative_runs}
    out = {}
    for item in sized["sequence"]:
        plan = _plan(src, item["arm"], "subset", item["group"],
                     copy.deepcopy(measured.entries[item["group"]][:item["n"]]))
        plan["slice_usd"] = measured.available_usd
        plan["holdout_reserve_usd"] = measured.holdout_reserve_usd
        plan["sizing"] = copy.deepcopy(block) | {"sized_usd": item["sized_usd"]}
        out[item["name"]] = plan
    return out


def build_holdout_plan(src: Sources, arm: str, facts: Mapping[str, Any]) -> dict[str, Any]:
    """The best new arm on the dev holdout instances (sha256(label) order), each on the pages the existing workers'
    compiler was given there. ``facts``: ``holdout_reserve_usd`` (the subset plans' reserve, its sized $) and
    ``best_new`` (how the arm was chosen: counts and names only). Its slice is its worst case rounded up to the cent
    (at most the sub-budget) and nothing is held back after it."""
    instances = entries(src, src.holdout_labels, WORKERS_RUN["holdout"])
    plan = _plan(src, arm, "holdout", "short", instances)
    reserve = float(facts["holdout_reserve_usd"])
    plan["sizing"] = {"sized_usd": reserve, "holdout_reserve_usd": reserve, "best_new": copy.deepcopy(
        dict(facts["best_new"]))}
    return plan


# --- the validator --------------------------------------------------------------------------------------------------

def _scoped(plan: Mapping[str, Any]) -> Mapping[str, Any]:
    block = plan.get("scoped")
    return block if isinstance(block, Mapping) else {}


def _prompt_problems(plan: Mapping[str, Any], root: Path) -> list[str]:
    """Both prompts present at their sha256 with their retry overhead; the IR prompt the baselines plan's."""
    problems: list[str] = []
    scoped = _scoped(plan)
    for prompt, load in ((plan.get("prompt") or {}, ir_prompt.load_template), (scoped.get("prompt") or {}, parts.load)):
        if bad := preflight.prompt_problem(prompt, root):
            problems.append(bad)
        elif ir_prompt.retry_overhead_tokens(load(root / prompt["path"])) != prompt.get("retry_overhead_tokens_est"):
            problems.append("retry_overhead_mismatch")
    return problems


def _population(comparators: Mapping[str, Mapping[str, Any]], group: str) -> list[str]:
    return sorted((i["label"] for i in comparators[group]["instances"]), key=plan_mod.sha_order)


def _sizing(plan: Mapping[str, Any]) -> Mapping[str, Any]:
    block = plan.get("sizing")
    return block if isinstance(block, Mapping) else {}


def _sized(plan: Mapping[str, Any]) -> dict[str, Any] | None:
    """The sizing rule re-run on a subset plan's own cells, free jobs and available $ (None when it cannot be)."""
    s: Any = plan.get("sizing")
    try:
        return size(cells_of_json(s["cells"]), s["free"], s["available_usd"])
    except (RunRefused, KeyError, TypeError, AttributeError, ValueError):
        return None


def holdout_dev_labels(bench: preflight.Bench, root: Path) -> list[str]:
    """The dev holdout instances: the dev GT-R rows passing the dev check whose utility is a holdout utility, in
    sha256(label) order."""
    utilities = holdout.holdout_utilities(root)
    return sorted((r["label"] for r in preflight.dev_checked(bench)[0] if str(r["eiaid"]) in utilities),
                  key=plan_mod.sha_order)


def _rule_labels(plan: Mapping[str, Any], comparators: Mapping[str, Mapping[str, Any]], root: Path
                 ) -> list[str] | None:
    """The labels the plan's kind gives, in order: the long then the short representative; for a subset, the first N
    of its group's population, N from its sizing re-run; for the holdout, every dev holdout instance of the bench
    under ``root``."""
    if plan.get("kind") == "representative":
        rep = comparators["long"]["reasoning_effort"]["representative"]
        return [rep["long"]["label"], rep["short"]["label"]]
    if plan.get("kind") == "holdout":
        try:
            return holdout_dev_labels(preflight.load_bench(root), root) or None
        except (OSError, ValueError, KeyError, holdout.HoldoutUnavailable):
            return None
    group = _scoped(plan).get("group")
    sized = _sized(plan)
    if group not in GROUPS or sized is None or group not in sized["n"]:
        return None
    return _population(comparators, str(group))[:sized["n"][group]]


def _entry_problems(plan: Mapping[str, Any], root: Path, comparators: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The instances the plan's kind gives, with the comparator's IDs and groups (holdout: every one short); their
    pages the records', their money recomputed."""
    problems = []
    instances = plan.get("instances") or []
    holdout_plan = plan.get("kind") == "holdout"
    expected = {i["label"]: (g, {k: i.get(k) for k in IDS}) for g in GROUPS for i in comparators[g]["instances"]}
    labels = [i.get("label") for i in instances]
    if holdout_plan:
        ids_ok = all(i.get("group") == "short" for i in instances)
    else:
        ids_ok = all((i.get("group"), {k: i.get(k) for k in IDS}) == expected.get(str(i.get("label")))
                     for i in instances)
    if labels != _rule_labels(plan, comparators, root) or not ids_ok:
        problems.append("instances_not_the_rule's")
    run = WORKERS_RUN["holdout" if holdout_plan else "tune"]
    try:
        sources = [page_source(read_record(root, run, str(i.get("label"))), int(i["n_pages"])) for i in instances]
        locate = [locator_usd(read_record(root, run, str(i.get("label"))) or {}) for i in instances]
    except (RunRefused, KeyError, TypeError, ValueError, OSError):
        sources, locate = [], []
    if not sources or any((i.get("pages"), i.get("page_source"), i.get("locator_usd")) != (p, k, usd)
                          for i, (p, k), usd in zip(instances, sources, locate, strict=True)) \
            or plan.get("page_source") != page_source_counts(instances):
        problems.append("page_source_changed")
    return problems


def _money_problems(plan: Mapping[str, Any], arm: str, comparators: Mapping[str, Mapping[str, Any]]) -> list[str]:
    instances = plan.get("instances") or []
    scoped = plan.get("scoped") or {}
    try:
        ro_s = int(scoped["prompt"]["retry_overhead_tokens_est"])
        ro_ir = int(plan["prompt"]["retry_overhead_tokens_est"])
        comparator = {g: {i["label"] for i in comparators[g]["instances"]} for g in GROUPS}
        bad = any(i["free"] != is_free(i["pages"], int(i["n_pages"]), i["label"], comparator.get(i["group"], set()))
                  or i["worst_usd"] != {a: job_worst(a, i, ro_s, ro_ir) for a in ARMS} for i in instances)
        money = _money(instances, arm, ro_s, ro_ir) if instances else None
    except (KeyError, TypeError, ValueError):
        return ["worst_case_mismatch"]
    if bad or money is None or any(plan.get(k) != v for k, v in money.items()):
        return ["worst_case_mismatch"]
    return []


def _free(root: Path, comparators: Mapping[str, Mapping[str, Any]]) -> dict[str, list[bool]] | None:
    """Per group, whether each population instance's control job is free, in sha256(label) order (None when a
    record is missing)."""
    run = WORKERS_RUN["tune"]
    out = {}
    try:
        for g in GROUPS:
            n_pages = {i["label"]: int(i["n_pages"]) for i in comparators[g]["instances"]}
            out[g] = [is_free(page_source(read_record(root, run, label), n_pages[label])[0], n_pages[label], label,
                              set(n_pages)) for label in _population(comparators, g)]
    except (RunRefused, KeyError, TypeError, ValueError, OSError):
        return None
    return out


def _sizing_problems(plan: Mapping[str, Any], root: Path, comparators: Mapping[str, Mapping[str, Any]]
                     ) -> list[str]:
    """A subset plan's sizing block is the rule re-run on its own cells and available $, its free jobs the
    records', its cell one the rule keeps, and its sized $ that cell's. The holdout plan's sized $ is the holdout
    reserve it records."""
    s = _sizing(plan)
    if plan.get("kind") == "holdout":
        sized_usd = s.get("sized_usd")
        ok = isinstance(sized_usd, int | float) and sized_usd > 0 and sized_usd == s.get("holdout_reserve_usd")
        return [] if ok else ["sizing_mismatch"]
    sized = _sized(plan)
    cell = (_scoped(plan).get("arm"), _scoped(plan).get("group"))
    item = next((i for i in sized["sequence"] if (i["arm"], i["group"]) == cell), None) if sized else None
    if sized is None or item is None or any(s.get(k) != v for k, v in sized.items()) \
            or s.get("sized_usd") != item["sized_usd"] or s.get("free") != _free(root, comparators):
        return ["sizing_mismatch"]
    return []


def _slice_problems(plan: Mapping[str, Any]) -> list[str]:
    """Representative and holdout: the slice is the worst case rounded up to the cent (at most the sub-budget),
    nothing held back. Subset: the slice is the available $, the sized $ within it, the holdout reserve the sizing's."""
    slice_usd = plan.get("slice_usd")
    if not isinstance(slice_usd, int | float) or not 0 < slice_usd <= SUB_BUDGET_USD:
        return ["slice_over_limit"]
    if plan.get("kind") == "subset":
        s = _sizing(plan)
        sized_usd = s.get("sized_usd")
        ok = slice_usd == s.get("available_usd") and isinstance(sized_usd, int | float) and sized_usd <= slice_usd \
            and plan.get("holdout_reserve_usd") == s.get("holdout_reserve_usd")
        return [] if ok else ["slice_not_the_rule's"]
    total = (plan.get("worst_case_usd") or {}).get("total")
    if not isinstance(total, int | float) or slice_usd != min(plan_mod.ceil_cents(total), SUB_BUDGET_USD) \
            or plan.get("holdout_reserve_usd") != 0:
        return ["slice_not_the_rule's"]
    return []


def _identity_problems(plan: Mapping[str, Any]) -> list[str]:
    """Not an oracle plan; its arm, kind, name and run directory; the model and settings the rule pins."""
    problems = ["oracle_plan"] if "oracle" in plan else []
    scoped = _scoped(plan)
    arm, kind = scoped.get("arm"), plan.get("kind")
    if arm not in (NEW_ARMS if kind == "holdout" else ARMS):  # the control is never the holdout's arm
        problems.append("arm_invalid")
    if kind not in PLAN_KINDS:
        problems.append("kind_invalid")
    group_ok = scoped.get("group") is None if kind == "representative" else \
        scoped.get("group") == "short" if kind == "holdout" else scoped.get("group") in GROUPS
    name = plan_name(str(kind), str(arm), scoped.get("group")) if kind in PLAN_KINDS and group_ok else None
    if name is None or plan.get("name") != name or plan.get("run_dir") != run_dir(name):
        problems.append("run_dir_invalid")
    if plan.get("calls_per_instance") != [{"model": MODEL, "sample_index": 0, "temperature": TEMPERATURE}] \
            or plan.get("models") != {MODEL: SETTINGS}:
        problems.append("model_settings_not_pinned")
    return problems


def validate_scoped_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    """Problems that make a scoped plan unrunnable (codes only): its experiment and split; not an oracle plan; its
    arm, kind, name and run directory; the model, settings and route the rule pins (and the comparators' settings
    equal to them); the pre-stated rules; both prompts; its instances and their pages, from the records; its worst
    cases, cap and slice; for a subset plan, its sizing re-run; no holdout instance in a tune plan and only holdout
    instances in the holdout plan."""
    problems = preflight.identity_problems(plan, EXPERIMENT, split_sha256) + _identity_problems(plan)
    scoped = _scoped(plan)
    arm, kind = scoped.get("arm"), plan.get("kind")
    try:
        comparators = {g: _json(root / COMPARATOR[g]) for g in GROUPS}
        held = holdout.holdout_utilities(root)
    except (OSError, ValueError, holdout.HoldoutUnavailable):
        return [*problems, "sources_unreadable"]
    if any((c.get("models") or {}).get(MODEL) != SETTINGS for c in comparators.values()):
        problems.append("comparator_settings_differ")
    if plan.get("price_overrides") != reasoning_plans.override_block():
        problems.append("price_overrides_not_the_rule's")
    if plan.get("rules") != RULES or plan.get("run_once") is not True or plan.get("sub_budget_usd") != SUB_BUDGET_USD \
            or plan.get("comparator") != COMPARATOR or (scoped.get("prompt") or {}).get("path") != PROMPT \
            or (scoped.get("max_schema_retries"), scoped.get("max_subtasks"), scoped.get("context_est")) \
            != (MAX_SCHEMA_RETRIES, decompose.MAX_SUBTASKS, parts.CONTEXT_EST):
        problems.append("rules_changed")
    problems += _prompt_problems(plan, root)
    if kind in PLAN_KINDS and arm in ARMS:
        problems += _entry_problems(plan, root, comparators)
        problems += _money_problems(plan, str(arm), comparators)
    if kind in ("subset", "holdout"):
        problems += _sizing_problems(plan, root, comparators)
    problems += _slice_problems(plan)
    if any((str(i.get("eiaid")) in held) != (kind == "holdout") for i in plan.get("instances") or []):
        problems.append("holdout_side_wrong")
    return problems
