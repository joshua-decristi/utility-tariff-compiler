"""The energy-spec arm's paid plans: their constants, pre-stated rules (``RULES``, written into every plan file before
any call), stages, worst cases, sizing and validator.

The arm runs on GLM at reasoning effort high, on the whole document of every long dev tune instance of the effort-high
comparison's GLM long plan (the population). Plans: the representative (the comparator's long representative), then
stage 1 (8 never-solved, first those whose only wrong component under GLM effort high B2 is energy, and 4
always-solved), and stage 2 (the rest) only when the expansion rule says so.

Categories (``categories``) are recomputed by code from the committed runs at $0 wherever they are used: by the plan
writers, the scorer and the report. A plan file holds labels, order, stage, document numbers and the category counts
only; no instance carries a category. The validator never calls ``categories`` and reads no answer key: it checks
label-free structure, money, rules and prompt pins.

This module reads plans, documents (for request sizes) and the representative run's call records (statuses, tokens
and charges); never a reply.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import holdout
from tariff_compiler.bench.plan import GLM
from tariff_compiler.compiler import prompt as ir_prompt
from tariff_compiler.data.blobs import sha256_file
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun import reasoning_plans
from tariff_compiler.energy_spec.job import CAP_REFUSAL
from tariff_compiler.llm.client import estimate_prompt_tokens
from tariff_compiler.llm.template import Descriptor
from tariff_compiler.retrieval import oracle
from tariff_compiler.runs import lifecycle, preflight
from tariff_compiler.runs.preflight import RunRefused

EXPERIMENT = "spec_refinement"
SUB_BUDGET_USD = 1.50
MODEL = GLM
SETTINGS: dict[str, Any] = reasoning_plans.high(GLM)
TEMPERATURE = 0.0
MAX_SCHEMA_RETRIES = 1
MARGIN = 1.5
N_STAGE1 = {"never_solved": 8, "always_solved": 4}
N2_FLOOR = 10
PROMPT = "prereg/energy-spec-prompt-v0.md"
COMPARATOR = "prereg/reasoning-high-glm-long-plan.json"
SEGMENTED = "prereg/scoped-model-long-plan.json"
LONG_FAILURES_SUMMARY = "runs/dev-long-failures/summary.json"
KINDS = ("representative", "stage1", "stage2")
NAMES = {"representative": "energy-spec-rep", "stage1": "energy-spec-stage1", "stage2": "energy-spec-stage2"}
RECORD = "energy_spec.json"  # a job's record file name under calls/<label>/
IDS = ("label", "eiaid", "doc_sha256", "complexity", "approx_tokens", "n_pages")
ENTRY_KEYS = frozenset((*IDS, "group", "stage", "document", "prompt_tokens_est", "worst_usd"))
CATEGORIES = ("never_solved_energy", "never_solved_other", "always_solved", "other")

SETTINGS_RULE = (
    "Amendment 30. Every call runs on z-ai/glm-5.3-flash with the effort-high comparison's request settings exactly: "
    "reasoning {\"effort\": \"high\"}, max_tokens 32768, temperature 0, sample index 0, on relace/fp4 without "
    "fallbacks, priced at that comparison's table (amendment 28: 0.0399 input, 0.0815 output per 1M tokens). A plan is "
    "refused when these settings differ from the comparator plan's (prereg/reasoning-high-glm-long-plan.json). No new "
    "probe is run. max_tokens is never raised: a reply stopped at max_tokens is parsed as it is (a truncated spec "
    "fails its format and starts the retry; a final truncated spec is missing), counted. Every call is charged to the "
    "spec_refinement sub-budget ($1.50, formerly routing).")
SPEC_RULE = (
    "One JSON object per instance stating the document's own structure, by reference and with evidence; it does not "
    "mirror RateProgram. A top-level meta key is dropped; unknown fields are refused; numbers are finite JSON numbers; "
    "ids are 1 to 32 characters of letters, digits, underscore, dot and hyphen. Evidence is {page >= 1, quote of at "
    "most 400 characters}. schedule: {name <= 120, first_page, last_page, evidence}. seasons (at most 12): {id, months "
    "1..12} or {id, dates {start {month, day}, end {month, day}}}, exactly one, with evidence. periods (at most 48): "
    "{id, seasons (empty = all), daytypes from weekday, weekend, holiday (at least one), hours: 1 to 6 half-open "
    "24-hour intervals [start, end] with 0 <= start <= 23, 1 <= end <= 24, start != end, start > end wrapping past "
    "midnight, or rest_of_day true (exactly one of the two), evidence}. tiers (at most 20): {id, order >= 1, to_kwh or "
    "size_kwh (at most one; neither = the last, unbounded tier), seasons (empty = all), basis month, day, per_kw or "
    "other, evidence}. rates (at most 100): {id, value >= 0, unit $/kWh or ¢/kWh, charge_class base, rider, "
    "adjustment, supply or unknown, seasons (empty = all), period id or null (all hours), tier id or null (every "
    "tier), label <= 80, evidence}. exceptions (at most 20): {id, text <= 300, rates, evidence}, not translated. "
    "cross_references (at most 20): {id, target <= 120, page or null, rates, evidence}, not translated. ambiguities "
    "(at most 20): {id, question <= 300, 2 to 4 readings <= 200 each, rates, evidence or null}; rates are translated "
    "as written and the ambiguity is counted.")
CHECK_RULE = (
    "Checks on a parsed spec and the document's pages, none reading the answer key. References: duplicate_id (an id "
    "used twice in one list); ref_unresolved (a season, period, tier or rate id that does not exist, or a rate naming "
    "seasons when none are defined); xref_page_out_of_range; schedule_pages_invalid (first_page after last_page, or "
    "outside the document). Evidence: a rate is checked as an energy_price constant and a tier's to_kwh or size_kwh as "
    "an energy_max constant by the provenance check (ok, zero_exempt, keyword_class_missing, value_not_in_quote, "
    "quote_not_on_page, no_quote, bad_page); every other item's quote, an unbounded tier's included, is located on its "
    "cited page (bad_page, else no_quote, else quote_not_on_page, else ok). hours_not_in_quote: an interval end point "
    "(24 read as 0) not named in its quote; months_not_in_quote: the first or last month of a maximal cyclic run of a "
    "season's months (or a dated season's start or end month) not named in its quote. rate_outside_schedule_pages: a "
    "base rate cited outside the schedule's pages. A spec passes every check when it has no reference code, every "
    "evidence code ok or zero_exempt, no hours, months or schedule-page code, and its translation is not refused. "
    "Checks are reported as rates (attempt 0 and final) and as signals; the model sees them only as retry lines.")
TRANSLATION_RULE = (
    "Code resolves a spec to energy cells (daytype weekday or weekend, month, hour), deterministically, and never "
    "stops at a refusal: an item with a dangling reference is skipped and every refusal is counted, in this order: "
    "ref_unresolved, season_months_overlap, season_months_missing, rest_of_day_conflict, period_overlap, "
    "tier_order_repeated, tier_bounds_inconsistent, tier_basis_unsupported, tier_season_mismatch, no_base_rate, "
    "cells_uncovered. Seasons: none defined is one season of all months; a dated season holds each month whose 15th "
    "day lies in its cyclic range (counted mid_month_rule when it starts or ends mid-month); seasons must partition "
    "the year. Periods: their seasons' months x daytypes x hours; holidays are dropped (counted); rest_of_day is the "
    "hours no explicit period of that season and daytype covers. Tiers: per season by order, upper bounds accumulating "
    "(to_kwh, else the previous bound plus size_kwh, else unbounded); a basis other than month is refused and listed "
    "as untranslatable. Prices: the sum of the base rates applying to each cell and tier position, cents read as "
    "dollars; equal duplicate base rates are both summed and counted, never refused. Every fully priced cell is kept, "
    "also when refused. Untranslatable items: a base rate named by an ambiguity, a non-month tier basis in a used tier "
    "list, a holiday-only period priced by a base rate. Non-base rates, exceptions, cross-references and ambiguities "
    "never change a price.")
COMPOSITION_RULE = (
    "The program the arm outputs is GLM effort high B2's final output with its energy component replaced. Translated: "
    "one energy period per distinct per-cell tuple of (upper bound, price, rate ids) over the cell's tier positions, "
    "each price a constant per summed base rate citing that rate's evidence (cents written in dollars when a tier "
    "mixes units); a tier summing more than 5 base rates gets one summed constant citing the first 5 rates (counted "
    "prices_summed); more than 48 distinct tuples refuses the composition (too_many_periods). Seasons are rebuilt from "
    "the month signature (B2's season of the month, the energy weekday and weekend rows) so B2's demand charges keep "
    "their months; B2's time-of-use demand rules are copied into the new seasons; fixed, minimum and demand charges, "
    "assumptions, unsupported and meta are kept. Not translated (refused, or too_many_periods): the strict arm has no "
    "energy component; the fallback row (descriptive only) keeps B2's program. B2 output not valid: the energy-only "
    "program when translated, else no program (compile_failed, no_output). Scored by the existing scorer, unchanged.")
RETRY_RULE = (
    "The request is the spec prompt's system and open_book sections with the whole document behind [page N] markers; "
    "pages are scanned for instruction-like passages, logged and ignored. An attempt's problem lines, in order: "
    "format; schema; reference codes; evidence codes of base rates (value_not_in_quote, quote_not_on_page, no_quote, "
    "bad_page); translator refusals, a dangling id reported once as its reference line. Hour, month and schedule-page "
    "codes, keyword_class_missing, non-base items' evidence codes, the translator's counts and the composition's codes "
    "are reported only. Attempt 0 with any problem gets one retry shown the lines; a call with no reply is never "
    "retried within the job. The first spec is attempt 0's when it passed the schema; the final spec the latest "
    "attempt's that passed it.")
RECORD_RULE = (
    "Each job's record (runs/<run>/calls/<label>/energy_spec.json, git-ignored) holds ids, the stage, each attempt's "
    "status, cache key, cached flag, tokens, finish reason, charged and reserved $, route, error, parse reason and "
    "problem codes with counts, the calls in order, whether the first and final specs exist, cap refusals and "
    "completeness (every call ok or refused by the job's own cap): codes and numbers only, never a reply, a quote, "
    "page text or a value.")
POPULATION_RULE = (
    "Population: the 39 instances of the effort-high comparison's GLM long plan (every long dev tune instance), in "
    "sha256(label) order. Never-solved: the long-document diagnosis' never-solved instances recomputed from the "
    "committed runs, refused unless their count is its summary's (19). Always-solved: the instances some arm scored "
    "and every arm that scored solved, refused unless their count is the summary's (9). The never-solved and "
    "always-solved sets include the oracle arms' rows, as the long-document diagnosis does: this is instance "
    "selection, not a system decision. Energy-only never-solved (the arm's ceiling): the never-solved instances where "
    "GLM effort high B2's output, re-scored from the response cache (refused when a status differs from the committed "
    "one), is incorrect in the energy component alone (expected 16). Categories are recomputed by code wherever used; "
    "plan files hold labels, order, stage, document numbers and only the category counts. No key of a committed plan "
    "file names a category, but the categories are readable from it in effect: stage-1 membership plus the document "
    "number gives each of its 12 labels' category exactly. So the committed stage-1 plan says, for 12 dev tune labels, "
    "whether every earlier arm was right on them. Accepted: dev tune only (never holdout), label ids and counts only "
    "(no document text, quote or answer-key value), and the same facts are already recomputable at $0 from the "
    "committed runs. The runner's validator never re-scores; the scorer and the report refuse a plan whose recorded "
    "category counts differ from the recomputed ones. Documents are numbered 1 to 7 by their first population label. "
    "Stage 1 (12): 8 never-solved, drawn from the energy-only set first, then 4 always-solved; within each set, "
    "documents in order of their first label of the set, one label per document per round, each document's labels in "
    "sha256(label) order. Representative: the comparator's long representative. Stage 2 (at most 27): the population "
    "labels not in stage 1, sha256(label) order, written only when the expansion rule says expand.")
SEQUENCE_RULE = (
    "Representative run, then the stage-1 plan, the stage-1 run, its score and report, then the stage-2 plan (only on "
    "expand) and its run. Each plan starts only if its worst case (representative) or the smaller of its sized $ and "
    "its unfinished jobs' worst case (stage plans) fits min(its slice, the spec_refinement headroom); otherwise "
    "nothing is sent, no marker is written, and it and every later plan are not run. A run stopped by the slice or the "
    "ledger is a fair prefix (sha256(label) order), reported as partial, never resumed, and ends the sequence. If the "
    "representative's final spec is missing, paid work stops for the owner; no prompt revision is made from a paid "
    "reply.")
FACTS_RULE = (
    "Analysis time only. A fact is (rate, tier upper bound) with the set of (daytype, month, hour) cells where it "
    "applies, from the answer key's canonical energy (equal consecutive tiers merged) or from the spec's resolved "
    "cells (partial when refused). A key fact matches a candidate fact when the rates agree within the contract's 4%, "
    "the bounds are equal (both unbounded, or within 1e-6 relative) and the cell sets are equal. Recall = matched key "
    "facts / key facts; precision = matched candidate facts / candidate facts; pooled, Wilson intervals. A nonzero key "
    "rate is present in a spec when it agrees with some spec rate value of any class (cents read as dollars) or with "
    "some summed price of the spec's resolved cells; value recall of the arm and of B2 uses their canonical energy "
    "rates. The round trip (answer key to spec by code, translated back) is reported on every population instance.")
LOCALISATION_RULE = (
    "Analysis time only. Each wrong final output of the arm gets the first class that holds: no_spec; "
    "composition_execution (other_components: energy right, the bill differs elsewhere; refused: too_many_periods); "
    "translation (the spec's facts equal the key's, yet the composed energy differs or nothing runs); extraction (a "
    "nonzero key value not present in the spec); missing_provision (every value present, and the key varies between "
    "months, within a month or across tiers where the spec's covered cells are constant, with a witness pair among the "
    "covered cells); association (otherwise; sub-kind charge_class, season, period, tier or other from the first "
    "unmatched key fact). Limit of translation: facts come from the resolved spec, so a translator fault on a "
    "construct the round trip does not exercise (dated seasons, rest_of_day, size_kwh, cents, holidays) shows as "
    "extraction, missing_provision or association; each located output whose spec uses one is flagged outside round "
    "trip, and each whose translation was refused is flagged translator refused; classes are reported with and without "
    "each flag. Possible label issue (a flag): the final spec passes every check and prices a key cell at another "
    "value; sub-flag when the key value is printed on no schedule page. Counts only.")
COST_RULE = (
    "List $ of an ok attempt: its reported tokens at the table's prices, cached attempts counted. The arm's own $ is "
    "its job's ok attempts; its $ per compilation adds GLM effort high B2's attempts on the instance at the same table "
    "(the arm needs B2's output); the fallback row has the arm's cost. Billed $: each cached reply's reported cost.")
WORST_CASE_RULE = (
    "A job's worst case is one call and one retry at max_tokens 32768 on the spec request's estimated prompt, the "
    "retry carrying the request, a reply at max_tokens and the spec prompt's retry section, at the table's prices. The "
    "per-instance cap is the largest job worst case rounded up to $0.0001; the plan's worst case is their sum. The "
    "representative plan's slice is its worst case rounded up to the cent, at most $1.50.")
SIZING_RULE = (
    "A job's measured $ is its ok attempts' $ at the larger of charge and list price; a job with a failed attempt is "
    "measured at its worst case, one with a call refused by its own cap at its ok $ plus its worst case. Sizing "
    "refuses when the representative plan or run is missing or stopped short, or live charges pass 1.01 times their "
    "list $. Stage 1: projected = 1.5 x the representative's measured $ x the stage-1 request estimates summed / the "
    "representative's estimate; available = $1.50 - the representative spend; refused stage1_unaffordable when "
    "projected passes available; its sized $ is projected, its slice available. Stage 2: projected(N) = 1.5 x the mean "
    "measured $ of the sent stage-1 jobs x the first N stage-2 estimates summed / their mean estimate; available = "
    "$1.50 - the representative and stage-1 spend; N = 27 if it fits, else the largest N >= 10 that fits, else refused "
    "stage2_unaffordable. Shrink order: stage-2 N down to 10, then no stage 2; stage 1 is never shrunk. Sizing reads "
    "no correctness.")
RESOLVER_RULE = (
    "A resolver (one isolated call per ambiguity, its own row) is built only in a later step, and only if at least 3 "
    "of the 12 stage-1 instances have a final spec holding an untranslatable item (a base rate named by an ambiguity, "
    "a tier basis the program cannot hold, a holiday-only period priced by a base rate). Translator refusals and "
    "too_many_periods are not in the trigger; their count (final specs refused) is reported beside it.")
REPORT_RULE = (
    "Dev tune only, exploratory, no multiplicity correction, Wilson 95% on every rate. P: the arm's stage instances "
    "scored and sent in the arm (cut jobs counted), in GLM effort high B2 and in model-defined scopes; the "
    "representative enters money and runs only. The arm differs from B2 in four ways at once (an extra call, an "
    "energy-only task, checks fed into the retry, and the specification format with code translation), so the arm "
    "against B2 tests the arm, not the representation; first against final spec separates only the retry; no sentence "
    "credits the format with a gain. Before a stage plan is scored, P is empty and nothing replaces it: the planned "
    "stage-1 counts are shown, labelled planned, the arm not run. Contents: settings and rules; feasibility (round "
    "trip, facts, the arm's ceiling); stages by document number; the scorecard; accuracy, energy correct, regressions "
    "and gains, one-sided exact McNemar against B2 deciding nothing; spec fact precision and recall and the fact "
    "recall of B2 and the arm; failure location with and without each flag; checks as rates and signals; translation "
    "counts and the resolver trigger; the expansion rule and money. No label, document hash or quote on any page.")
EXPANSION_RULE = (
    "Evaluated on stage 1 only, and only when the stage-1 run's marker is completed (otherwise no expansion: stage 1 "
    "did not complete). Expand to the remaining 27 long tune instances when (a) the arm is correct on at least 2 of "
    "the 8 never-solved instances, in at least 2 different documents, and wrong on none of the 4 always-solved; or (b) "
    "the final spec's pooled fact recall over the 12 instances is at least 80%. Why: every stage-1 never-solved "
    "instance is inside the arm's ceiling; solves are not independent within a document, so (a) needs two documents "
    "(at most about 3.5% by luck at a 5% per-instance rate); an always-solved regression is a real warning. (b) is the "
    "localisation clause: at 80% recall the remaining failures sit in translation or composition. For scale, GLM "
    "effort high B2's own fact recall on the planned stage 1 is 7/26 (3/22 on its never-solved instances, 4/4 on its "
    "always-solved), so 80% means 21 of those 26 key facts. A no closes the work on stage 1. When (a) fires, an "
    "energy-only typed-part call on the whole document (the scoped prompt's calendar and energy kinds, its energy "
    "composed as the arm's) is queued for the owner before any sentence credits the representation; on attempt 0 only "
    "the format and the code translation then differ.")

RULES: dict[str, str] = {
    "settings_rule": SETTINGS_RULE, "spec_rule": SPEC_RULE, "check_rule": CHECK_RULE,
    "translation_rule": TRANSLATION_RULE, "composition_rule": COMPOSITION_RULE, "retry_rule": RETRY_RULE,
    "record_rule": RECORD_RULE, "population_rule": POPULATION_RULE, "sequence_rule": SEQUENCE_RULE,
    "facts_rule": FACTS_RULE, "localisation_rule": LOCALISATION_RULE, "cost_rule": COST_RULE,
    "worst_case_rule": WORST_CASE_RULE, "sizing_rule": SIZING_RULE, "resolver_rule": RESOLVER_RULE,
    "report_rule": REPORT_RULE, "expansion_rule": EXPANSION_RULE, "failure_rule": plan_mod.FAILURE_RULE,
}

Rescore = Callable[[Mapping[str, Any], Sequence[tuple[str, str, Collection[str]]]],
                   Mapping[tuple[str, str, str], Mapping[str, Any]]]


def plan_file(name: str) -> str:
    return f"prereg/{name}-plan.json"


def run_dir(name: str) -> str:
    return f"runs/{name}"


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


@dataclass(frozen=True)
class Sources:
    """What the plans are built from, all under ``root``: the comparator plan (the population and its
    representative), the baselines plan (its IR prompt block, versions and V5 source), the spec prompt, each
    instance-table row by label (its descriptor and IDs), a document's pages and the re-scorer of B2's outputs
    (default the long-document diagnosis' own)."""

    root: Path
    split_sha256: str
    comparator: Mapping[str, Any]
    baselines_plan: Mapping[str, Any]
    template: dict[str, str]
    rows: Mapping[str, Mapping[str, Any]]
    pages_of: Callable[[str], list[str]]
    descriptor_of: Callable[[Mapping[str, Any]], Descriptor]
    rescore: Rescore | None = None

    def labels(self) -> list[str]:
        """The population in sha256(label) order."""
        return population(self.comparator)

    def representative(self) -> str:
        return str(self.comparator["reasoning_effort"]["representative"]["long"]["label"])

    def rescorer(self) -> Rescore:
        if self.rescore is not None:
            return self.rescore
        from tariff_compiler.devrun.commands import long_failure_outputs
        return long_failure_outputs


def load_sources(root: Path, split_sha256: str, rows: Mapping[str, Mapping[str, Any]],  # noqa: PLR0913
                 pages_of: Callable[[str], list[str]], descriptor_of: Callable[[Mapping[str, Any]], Descriptor],
                 rescore: Rescore | None = None) -> Sources:
    return Sources(root, split_sha256, _json(root / COMPARATOR), _json(root / plan_mod.PLAN_FILE),
                   ir_prompt.load_template(root / PROMPT), rows, pages_of, descriptor_of, rescore)


def population(comparator: Mapping[str, Any]) -> list[str]:
    return sorted((i["label"] for i in comparator["instances"]), key=plan_mod.sha_order)


# --- categories and stages ------------------------------------------------------------------------------------------

def categories(root: Path, rescore: Rescore) -> dict[str, str]:
    """Each population label's category, recomputed from the committed runs ($0; the energy-only set re-scores B2's
    never-solved outputs from the response cache). Refuses ``stage_population_differs`` when the never-solved or
    always-solved count is not the long-document diagnosis summary's, and as ``long_failures.energy_only`` does."""
    from tariff_compiler.analysis import long_failures

    summary = _json(root / LONG_FAILURES_SUMMARY)
    ns = long_failures.never_solved(root)
    if len(ns) != summary["never_solved"]["n"]:
        raise RunRefused("stage_population_differs", {"never_solved": len(ns), "summary": summary["never_solved"]["n"]})
    always = long_failures.always_solved(root)
    stated = summary["matrix"]["categories"]["all"]["all"]["k"]
    if len(always) != stated:
        raise RunRefused("stage_population_differs", {"always_solved": len(always), "summary": stated})
    energy = long_failures.energy_only(root, rescore)
    return {x: "never_solved_energy" if x in energy else "never_solved_other" if x in ns else
            "always_solved" if x in always else "other" for x in population(_json(root / COMPARATOR))}


def doc_numbers(labels: Sequence[str], rows: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    """Each label's document number: documents numbered from 1 by their first label in sha256(label) order."""
    number: dict[str, int] = {}
    for x in sorted(labels, key=plan_mod.sha_order):
        number.setdefault(str(rows[x]["doc_sha256"]), len(number) + 1)
    return {x: number[str(rows[x]["doc_sha256"])] for x in labels}


def _spread(labels: Collection[str], docs: Mapping[str, int], k: int) -> list[str]:
    """Up to ``k`` labels: documents in order of their first label, one label per document per round, each
    document's labels in sha256(label) order."""
    by_doc: dict[int, list[str]] = {}
    for x in sorted(labels, key=plan_mod.sha_order):
        by_doc.setdefault(docs[x], []).append(x)
    out: list[str] = []
    while len(out) < k and any(by_doc.values()):
        for queue in by_doc.values():
            if queue and len(out) < k:
                out.append(queue.pop(0))
    return out


def stage1_labels(cats: Mapping[str, str], docs: Mapping[str, int]) -> list[str]:
    """Stage 1 in sha256(label) order: ``N_STAGE1`` never-solved, drawn from the energy-only set first, then the
    always-solved, each set spread over its documents."""
    def of(c: str) -> list[str]:
        return [x for x, v in cats.items() if v == c]

    energy = _spread(of("never_solved_energy"), docs, N_STAGE1["never_solved"])
    ns = energy + _spread(of("never_solved_other"), docs, N_STAGE1["never_solved"] - len(energy))
    return sorted(ns + _spread(of("always_solved"), docs, N_STAGE1["always_solved"]), key=plan_mod.sha_order)


def category_counts(cats: Mapping[str, str], labels: Collection[str]) -> dict[str, int]:
    return {c: sum(cats[x] == c for x in labels) for c in CATEGORIES}


# --- entries and money ----------------------------------------------------------------------------------------------

def job_worst(est: int, ro: int) -> float:
    """One job's worst case: a call and its one retry at max_tokens, at the table's prices."""
    return round(reasoning_plans.price_of(MODEL).compile_worst_usd(est, SETTINGS["max_tokens"], ro,
                                                                   MAX_SCHEMA_RETRIES), 10)


def _overhead(src: Sources) -> int:
    return ir_prompt.retry_overhead_tokens(src.template)


def entries(src: Sources, labels: Sequence[str], stage: str, docs: Mapping[str, int]) -> list[dict[str, Any]]:
    """Each label's entry, in the order given: IDs, group, stage, document number, the spec request's estimate and
    its job worst case. No category."""
    ro = _overhead(src)
    out = []
    for label in labels:
        row = src.rows[label]
        doc = src.pages_of(row["doc_sha256"])
        est = estimate_prompt_tokens(ir_prompt.build_messages(src.template, src.descriptor_of(row), doc))
        out.append({k: row[k] for k in IDS} | {"group": "long", "stage": stage, "document": docs[label],
                                                 "prompt_tokens_est": est, "worst_usd": job_worst(est, ro)})
    return out


def _money(instances: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    worsts = [float(i["worst_usd"]) for i in instances]
    return {"worst_case_usd": {"total": round(sum(worsts), 9)}, "per_instance_cap_usd": oracle.cap_of(worsts)}


def _plan(src: Sources, kind: str, instances: list[dict[str, Any]]) -> dict[str, Any]:
    name = NAMES[kind]
    money = _money(instances)
    base = src.baselines_plan
    return {
        "plan": f"Energy specification, {kind}: GLM at reasoning effort high on the whole document; its energy "
                "replaces GLM effort high B2's",
        "name": name, "run_dir": run_dir(name), "kind": kind, "experiment": EXPERIMENT,
        "split_sha256": src.split_sha256,
        "order": "the comparator's long representative" if kind == "representative" else "sha256(label)",
        "instances": instances,
        "calls_per_instance": [{"model": MODEL, "sample_index": 0, "temperature": TEMPERATURE}],
        "models": {MODEL: dict(SETTINGS)}, "price_overrides": reasoning_plans.override_block(),
        "prompt": dict(base["prompt"]),
        "energy_spec": {"stage": kind, "prompt": {"path": PROMPT, "sha256": sha256_file(src.root / PROMPT),
                                                  "retry_overhead_tokens_est": _overhead(src)},
                        "max_schema_retries": MAX_SCHEMA_RETRIES},
        "comparator": COMPARATOR, "segmented": SEGMENTED,
        "versions": dict(base["versions"]), "v5_source": dict(base["v5_source"]), "sub_budget_usd": SUB_BUDGET_USD,
        **money, "slice_usd": min(plan_mod.ceil_cents(money["worst_case_usd"]["total"]), SUB_BUDGET_USD),
        "rules": dict(RULES), "run_once": True}


def build_representative_plan(src: Sources) -> dict[str, Any]:
    """The comparator's long representative, alone."""
    docs = doc_numbers(src.labels(), {i["label"]: i for i in src.comparator["instances"]})
    return _plan(src, "representative", entries(src, [src.representative()], "representative", docs))


# --- measured cost and the stage-1 plan -----------------------------------------------------------------------------

@dataclass(frozen=True)
class Measured:
    """A run's jobs measured for sizing: per job its label, request estimate and measured $; the run's spend (ok
    attempts plus each job with a failed call at its worst case, its reservation still held); the jobs measured at
    their worst case; the plan's sha256 and the run's state."""

    jobs: list[dict[str, Any]]
    spend_usd: float
    at_worst: dict[str, int]
    plan_sha256: str
    run: dict[str, Any]


def _list_usd(attempt: Mapping[str, Any]) -> float:
    return reasoning_plans.price_of(MODEL).usage_usd(attempt.get("prompt_tokens") or 0,
                                                     attempt.get("completion_tokens") or 0)


def _stopped(call: Mapping[str, Any]) -> bool:
    """A call cut by the run's stop: not sent, or refused by anything but its own job's cap."""
    return call["status"] == "not_sent" or (call["status"] == "refused"
                                            and not str(call.get("error", "")).startswith(CAP_REFUSAL))


def measure(root: Path, name: str) -> Measured:
    """The run of plan ``name`` measured for sizing (records read in batch; nothing per item returned); each job
    says whether it was sent (it holds an ok or failed call). Refuses ``<kind>_run_missing`` (no plan or no run
    marker), ``<kind>_incomplete`` (a plan instance with no record, or a record holding a call cut by the run's stop)
    and ``charged_over_list_price`` (live ok attempts charged more than 1.01 times their list $ in total), where
    ``<kind>`` is the plan's: ``representative`` or ``stage1``."""
    kind = next(k for k, v in NAMES.items() if v == name)
    path = root / plan_file(name)
    marker = lifecycle.read_marker(root / run_dir(name)) if path.is_file() else None
    if marker is None:
        raise RunRefused(f"{kind}_run_missing", {"plan": path.is_file()})
    plan = _json(path)
    jobs, spend, charged, listed = [], 0.0, 0.0, 0.0
    at_worst = {"measured_at_worst_failed": 0, "measured_with_worst_cap_refused": 0}
    for inst in plan["instances"]:
        rec_path = root / plan["run_dir"] / "calls" / inst["label"] / RECORD
        rec = _json(rec_path) if rec_path.is_file() else None
        if rec is None or any(_stopped(c) for c in rec["calls"]):
            raise RunRefused(f"{kind}_incomplete", {"has_record": rec is not None})
        ok = [a for a in rec["attempts"] if a["status"] == "ok"]
        for a in ok:
            if not a.get("cached"):
                charged += float(a.get("charged_usd") or 0.0)
                listed += _list_usd(a)
        ok_usd = sum(max(float(a.get("charged_usd") or 0.0), _list_usd(a)) for a in ok)
        worst = float(inst["worst_usd"])
        failed = any(c["status"] == "failed" for c in rec["calls"])
        capped = any(c["status"] == "refused" for c in rec["calls"])  # only its own cap: a stop was refused above
        spend += ok_usd + (worst if failed else 0.0)
        if capped:
            at_worst["measured_with_worst_cap_refused"] += 1
        elif failed:
            at_worst["measured_at_worst_failed"] += 1
        usd = ok_usd + worst if capped else worst if failed else ok_usd
        jobs.append({"label": inst["label"], "est": int(inst["prompt_tokens_est"]), "usd": round(usd, 9),
                     "sent": bool(ok) or failed})
    if charged > 1.01 * listed:
        raise RunRefused("charged_over_list_price", name)
    return Measured(jobs, round(spend, 9), at_worst, sha256_file(path),
                    {"status": marker.get("status"), "plan_sha256": marker.get("plan_sha256")})


def size_stage1(rep_usd: float, rep_est: int, est_sum: int, available_usd: float) -> float:
    """Stage 1's sized $: 1.5 x the representative's measured $ scaled by the stage's summed request estimates over
    the representative's. Refuses ``stage1_unaffordable`` when it passes the available $."""
    projected = round(MARGIN * rep_usd * est_sum / rep_est, 9)
    if projected > available_usd:
        raise RunRefused("stage1_unaffordable", {"projected_usd": projected, "available_usd": available_usd})
    return projected


def _stage1_sizing(sizing: Mapping[str, Any], est_sum: int) -> dict[str, Any]:
    """The sizing block's derived fields from its measured inputs."""
    available = round(SUB_BUDGET_USD - float(sizing["representative_spend_usd"]), 9)
    sized = size_stage1(float(sizing["rep_usd"]), int(sizing["rep_est"]), est_sum, available)
    return {"est_sum": est_sum, "margin": MARGIN, "available_usd": available, "sized_usd": sized}


def build_stage1_plan(src: Sources) -> dict[str, Any]:
    """Stage 1, sized from the representative run's measured cost. Refuses as ``measure``, ``categories`` and
    ``size_stage1`` do."""
    m = measure(src.root, NAMES["representative"])
    cats = categories(src.root, src.rescorer())
    labels = src.labels()
    docs = doc_numbers(labels, {i["label"]: i for i in src.comparator["instances"]})
    chosen = stage1_labels(cats, docs)
    instances = entries(src, chosen, "stage1", docs)
    rep = m.jobs[0]
    measured = {"rep_usd": rep["usd"], "rep_est": rep["est"], "representative_spend_usd": m.spend_usd,
                "measured_at_worst": m.at_worst, "representative_plan": {NAMES["representative"]: m.plan_sha256},
                "representative_run": m.run}
    sizing = measured | _stage1_sizing(measured, sum(i["prompt_tokens_est"] for i in instances))
    plan = _plan(src, "stage1", instances)
    plan["category_counts"] = {"population": category_counts(cats, labels), "stage": category_counts(cats, chosen)}
    plan["slice_usd"] = sizing["available_usd"]
    plan["sizing"] = sizing
    return plan


# --- the stage-2 plan -----------------------------------------------------------------------------------------------

def size_stage2(mean_usd: float, mean_est: float, ests: Sequence[int], available_usd: float) -> tuple[int, float]:
    """Stage 2's N and sized $: projected(N) = 1.5 x the mean measured $ of stage 1's sent jobs x the first N
    estimates summed / their mean estimate; N is all of them if that fits, else the largest N >= ``N2_FLOOR`` that
    fits. Refuses ``stage2_unaffordable`` when none does."""
    for n in range(len(ests), min(N2_FLOOR, len(ests)) - 1, -1):
        projected = round(MARGIN * mean_usd * sum(ests[:n]) / mean_est, 9)
        if projected <= available_usd:
            return n, projected
    raise RunRefused("stage2_unaffordable", {"available_usd": available_usd, "floor": N2_FLOOR})


def _stage2_sizing(sizing: Mapping[str, Any]) -> dict[str, Any]:
    """The sizing block's derived fields from its measured inputs."""
    spent = float(sizing["representative_spend_usd"]) + float(sizing["stage1_spend_usd"])
    available = round(SUB_BUDGET_USD - spent, 9)
    n, sized = size_stage2(float(sizing["mean_usd"]), float(sizing["mean_est"]),
                           [int(e) for e in sizing["stage2_ests"]], available)
    return {"margin": MARGIN, "available_usd": available, "n": n, "sized_usd": sized}


def expansion_gate(expansion: Mapping[str, Any]) -> None:
    """Refuses ``stage1_not_scored`` (no stage-1 plan, run or score) and ``expansion_rule_not_met`` (the rule's
    counts, no labels) unless the expansion rule on the scored stage 1 says expand."""
    from tariff_compiler.analysis import spec_report

    if expansion["stage1_status"] not in (spec_report.COMPLETED, spec_report.PARTIAL):
        raise RunRefused("stage1_not_scored", {"stage1_status": expansion["stage1_status"]})
    if not expansion["expand"]:
        raise RunRefused("expansion_rule_not_met", {k: expansion[k] for k in (
            "stage1_status", "clause", "ns_correct", "ns_by_document", "as_wrong", "recall_k", "recall_n")})


def build_stage2_plan(src: Sources, expansion: Mapping[str, Any]) -> dict[str, Any]:
    """Stage 2, only when the expansion rule on the scored stage 1 says expand: the population labels not in the
    committed stage-1 plan, sha256(label) order, cut to N by the measured cost of the representative and stage-1
    runs. Refuses as ``expansion_gate``, ``measure``, ``categories`` and ``size_stage2`` do."""
    expansion_gate(expansion)
    rep = measure(src.root, NAMES["representative"])
    s1 = measure(src.root, NAMES["stage1"])
    sent = [j for j in s1.jobs if j["sent"]]
    if not sent:
        raise RunRefused("stage1_nothing_sent", {"jobs": len(s1.jobs)})
    cats = categories(src.root, src.rescorer())
    labels = src.labels()
    docs = doc_numbers(labels, {i["label"]: i for i in src.comparator["instances"]})
    rest = [x for x in labels if x not in {j["label"] for j in s1.jobs}]
    candidates = entries(src, rest, "stage2", docs)
    measured = {"mean_usd": round(sum(j["usd"] for j in sent) / len(sent), 9),
                "mean_est": round(sum(j["est"] for j in sent) / len(sent), 9),
                "representative_spend_usd": rep.spend_usd, "stage1_spend_usd": s1.spend_usd,
                "stage2_ests": [i["prompt_tokens_est"] for i in candidates],
                "measured_at_worst": s1.at_worst,
                "earlier_plans": {NAMES["representative"]: rep.plan_sha256, NAMES["stage1"]: s1.plan_sha256},
                "earlier_runs": {NAMES["representative"]: rep.run, NAMES["stage1"]: s1.run}}
    sizing = measured | _stage2_sizing(measured)
    instances = candidates[:sizing["n"]]
    plan = _plan(src, "stage2", instances)
    plan["category_counts"] = {"population": category_counts(cats, labels),
                               "stage": category_counts(cats, [i["label"] for i in instances])}
    plan["slice_usd"] = sizing["available_usd"]
    plan["sizing"] = sizing
    return plan


# --- the validator --------------------------------------------------------------------------------------------------

def _block(plan: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    block = plan.get(key)
    return block if isinstance(block, Mapping) else {}


def _identity_problems(plan: Mapping[str, Any]) -> list[str]:
    problems = ["oracle_plan"] if "oracle" in plan else []
    kind = plan.get("kind")
    if kind not in KINDS:
        problems.append("kind_invalid")
    name = NAMES.get(str(kind))
    if name is None or plan.get("name") != name or plan.get("run_dir") != run_dir(name) \
            or _block(plan, "energy_spec").get("stage") != kind:
        problems.append("run_dir_invalid")
    if plan.get("calls_per_instance") != [{"model": MODEL, "sample_index": 0, "temperature": TEMPERATURE}] \
            or plan.get("models") != {MODEL: SETTINGS}:
        problems.append("model_settings_not_pinned")
    return problems


def _prompt_problems(plan: Mapping[str, Any], root: Path) -> list[str]:
    """Both prompts present at their sha256 with their retry overhead."""
    problems: list[str] = []
    for prompt in (_block(plan, "prompt"), _block(_block(plan, "energy_spec"), "prompt")):
        if bad := preflight.prompt_problem(prompt, root):
            problems.append(bad)
        elif ir_prompt.retry_overhead_tokens(ir_prompt.load_template(root / prompt["path"])) \
                != prompt.get("retry_overhead_tokens_est"):
            problems.append("retry_overhead_mismatch")
    return problems


def _stage2_labels(plan: Mapping[str, Any], pop: Sequence[str], root: Path) -> list[str] | None:
    """The population labels not in the committed stage-1 plan, sha256(label) order, cut to the sizing's N."""
    try:
        done = {i["label"] for i in _json(root / plan_file(NAMES["stage1"]))["instances"]}
        n = _block(plan, "sizing")["n"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return [x for x in pop if x not in done][:n] if type(n) is int else None


def _rule_labels_ok(plan: Mapping[str, Any], labels: Sequence[Any], pop: Sequence[str], root: Path) -> bool:
    kind = plan.get("kind")
    if kind == "stage2":
        return labels == _stage2_labels(plan, pop, root)
    return len(labels) == (1 if kind == "representative" else sum(N_STAGE1.values()) if kind == "stage1" else -1)


def _instance_problems(plan: Mapping[str, Any], comparator: Mapping[str, Any], root: Path) -> list[str]:
    """Label-free: labels in the population, in sha256(label) order, the kind's count (the comparator's
    representative for the representative; for stage 2 the population less the committed stage-1 plan's labels, cut
    to the sizing's N), exact keys, the comparator's IDs, the plan's stage and the document number the population
    gives."""
    instances = plan.get("instances") or []
    pop = population(comparator)
    by_label = {i["label"]: i for i in comparator["instances"]}
    labels = [i.get("label") for i in instances]
    problems = ["not_long"] if any(x not in by_label for x in labels) else []
    docs = doc_numbers(pop, by_label)
    ok = labels == sorted(labels, key=lambda x: plan_mod.sha_order(str(x))) and len(set(labels)) == len(labels) \
        and _rule_labels_ok(plan, labels, pop, root) and all(
            set(i) == ENTRY_KEYS and i["label"] in by_label and i["group"] == "long" and i["stage"] == plan.get("kind")
            and i["document"] == docs[i["label"]] and {k: i[k] for k in IDS} == {k: by_label[i["label"]].get(k)
                                                                                for k in IDS} for i in instances)
    if plan.get("kind") == "representative" and labels != [
            comparator["reasoning_effort"]["representative"]["long"]["label"]]:
        ok = False
    return problems if ok else [*problems, "instances_not_the_rule's"]


def _counts_problems(plan: Mapping[str, Any], n_population: int) -> list[str]:
    """Shape only: the two count blocks over exactly the four categories, non-negative integers, the stage's summing
    to the plan's instances and the population's to the population."""
    counts = plan.get("category_counts")
    if plan.get("kind") == "representative":
        return [] if counts is None else ["category_counts_invalid"]
    try:
        blocks = (counts["population"], counts["stage"])
        ok = set(counts) == {"population", "stage"} and all(
            list(b) == list(CATEGORIES) and all(type(v) is int and v >= 0 for v in b.values()) for b in blocks) \
            and sum(blocks[1].values()) == len(plan.get("instances") or []) and sum(blocks[0].values()) == n_population
    except (KeyError, TypeError, AttributeError):
        ok = False
    return [] if ok else ["category_counts_invalid"]


def _money_problems(plan: Mapping[str, Any]) -> list[str]:
    instances = plan.get("instances") or []
    try:
        ro = int(plan["energy_spec"]["prompt"]["retry_overhead_tokens_est"])
        bad = any(i["worst_usd"] != job_worst(int(i["prompt_tokens_est"]), ro) for i in instances)
        money = _money(instances) if instances else None
    except (KeyError, TypeError, ValueError):
        return ["worst_case_mismatch"]
    if bad or money is None or any(plan.get(k) != v for k, v in money.items()):
        return ["worst_case_mismatch"]
    return []


def _sized(plan: Mapping[str, Any]) -> dict[str, Any] | None:
    """A stage plan's sizing re-run on its own measured inputs and the plan's estimates (stage 2: the plan's
    estimates must be the first N of its sizing's); None when it differs from the recorded block or cannot run."""
    s = _block(plan, "sizing")
    try:
        ests = [int(i["prompt_tokens_est"]) for i in plan.get("instances") or []]
        if plan.get("kind") == "stage1":
            derived = _stage1_sizing(s, sum(ests))
        else:
            derived = _stage2_sizing(s)
            if ests != list(s["stage2_ests"])[:derived["n"]]:
                return None
    except (RunRefused, KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    return derived if all(s.get(k) == v for k, v in derived.items()) else None


def _slice_problems(plan: Mapping[str, Any]) -> list[str]:
    """Representative: the slice is the worst case rounded up to the cent (at most the sub-budget). Stage plans: the
    sizing re-run (``_sized``), the slice its available $."""
    slice_usd = plan.get("slice_usd")
    if not isinstance(slice_usd, int | float) or not 0 < slice_usd <= SUB_BUDGET_USD:
        return ["slice_over_limit"]
    if plan.get("kind") in ("stage1", "stage2"):
        derived = _sized(plan)
        if derived is None:
            return ["sizing_mismatch"]
        return [] if slice_usd == derived["available_usd"] else ["slice_not_the_rule's"]
    total = _block(plan, "worst_case_usd").get("total")
    if not isinstance(total, int | float) or slice_usd != min(plan_mod.ceil_cents(total), SUB_BUDGET_USD):
        return ["slice_not_the_rule's"]
    return []


def validate_spec_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    """Problems that make an energy-spec plan unrunnable (codes only), from label-free structure alone: its
    experiment and split; not an oracle plan; its kind, name and run directory; the model, settings and route the rule
    pins (and the comparator's settings equal to them); the pre-stated rules; both prompts; its instances; the shape
    of its category counts; its worst cases, cap, slice and sizing; no holdout instance. It never computes a
    category nor reads the answer key."""
    problems = preflight.identity_problems(plan, EXPERIMENT, split_sha256) + _identity_problems(plan)
    try:
        comparator = _json(root / COMPARATOR)
        held = holdout.holdout_utilities(root)
    except (OSError, ValueError, holdout.HoldoutUnavailable):
        return [*problems, "sources_unreadable"]
    if (comparator.get("models") or {}).get(MODEL) != SETTINGS:
        problems.append("comparator_settings_differ")
    if plan.get("price_overrides") != reasoning_plans.override_block():
        problems.append("price_overrides_not_the_rule's")
    spec = _block(plan, "energy_spec")
    if plan.get("rules") != RULES or plan.get("run_once") is not True or plan.get("sub_budget_usd") != SUB_BUDGET_USD \
            or (plan.get("comparator"), plan.get("segmented")) != (COMPARATOR, SEGMENTED) \
            or _block(spec, "prompt").get("path") != PROMPT or spec.get("max_schema_retries") != MAX_SCHEMA_RETRIES:
        problems.append("rules_changed")
    problems += _prompt_problems(plan, root)
    problems += _instance_problems(plan, comparator, root)
    problems += _counts_problems(plan, len(comparator["instances"]))
    problems += _money_problems(plan)
    problems += _slice_problems(plan)
    if any(str(i.get("eiaid")) in held for i in plan.get("instances") or []):
        problems.append("holdout_side_wrong")
    return problems
