"""The reasoning-effort comparison's constants, names and pre-stated rules.

GLM, DeepSeek and Qwen run the retry baseline (B1 and B2) with reasoning effort high and max_tokens 32768, everything
else unchanged, on the same dev tune instances and pages as each model's committed retry-baseline rows. Every rule
that decides the effort, the instances, the sizing, the sequence and the report is written here (``RULES``), into
each plan file before any call at effort high.

This module reads no answer key, page list or document.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tariff_compiler import holdout, paths
from tariff_compiler.bench.plan import DEEPSEEK, GLM, MODEL_SETTINGS
from tariff_compiler.compiler.baselines import BASELINES
from tariff_compiler.devrun import frontier_plans as fp
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun.plan import FAILURE_RULE, QWEN, QWEN_SETTINGS
from tariff_compiler.llm.models import ROSTER, ModelNotAllowed, ModelPrice, price_for
from tariff_compiler.retrieval import oracle
from tariff_compiler.runs.preflight import RunRefused

EXPERIMENT = "reasoning_high"
# experiments whose plans send at the override table
PRICED_EXPERIMENTS = (EXPERIMENT, "scoped_workers", "spec_refinement")
SUB_BUDGET_USD = 0.70  # the owner's sub-budget for this work
MODELS = (GLM, DEEPSEEK, QWEN)
NAMES = {GLM: "GLM", DEEPSEEK: "DeepSeek", QWEN: "Qwen"}
KEYS = {GLM: "glm", DEEPSEEK: "deepseek", QWEN: "qwen"}
COMMITTED: dict[str, dict[str, Any]] = {GLM: MODEL_SETTINGS[GLM], DEEPSEEK: MODEL_SETTINGS[DEEPSEEK],
                                        QWEN: QWEN_SETTINGS}
MAX_TOKENS = 32768
TEMPERATURE = 0.0
MARGIN = 1.5
N_CAP = 39  # the long population
N_FLOOR = 10
N_MIN = 5
# (model, length group), in the sequence order: set 2's cells first
CELLS = ((GLM, "long"), (DEEPSEEK, "long"), (QWEN, "short"), (GLM, "short"), (DEEPSEEK, "short"), (QWEN, "long"))
GROUPS = ("short", "long")
CORE = CELLS[:5]
LONG_FIRST = CELLS[:3]
EXTRA = (QWEN, "long")
EFFORT_RANK = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
# the committed GLM long run's real prompt tokens over its plan's prompt estimates (2,077,517 / 3,706,686)
PROMPT_TOKENS_PER_EST = 0.5605
CONDITION = {cell: "bm25_k5" if cell in ((DEEPSEEK, "long"), (QWEN, "long")) else "whole_document" for cell in CELLS}
ENTRY_PLAN = {("whole_document", "short"): "prereg/m3-dev-plan.json",
              ("whole_document", "long"): "prereg/long-dev-plan.json",
              ("bm25_k5", "long"): "prereg/retrieval-default-plan.json"}
COMMITTED_RUN = {(GLM, "short"): "runs/m3-dev", (GLM, "long"): "runs/long-dev", (DEEPSEEK, "short"): "runs/m3-dev",
                 (DEEPSEEK, "long"): "runs/retrieval-default", (QWEN, "short"): "runs/qwen-dev"}
PROBE_PLAN = "prereg/reasoning-high-probe-plan.json"
PROBE_PLAN_NAME = "reasoning-high-probes"
PROBE_DIR = "runs/reasoning-high-probes"

# The public OpenRouter listing read 2026-12-08T12:14Z: per model, the endpoint these plans use (its listed prices per
# 1M tokens). The model-level supported efforts; Qwen's names none. Qwen's pinned alibaba/us-east-1 is no longer
# listed; its one listed endpoint, alibaba, is the one here (``OVERRIDES``).
LISTING_READ_AT = "2026-12-08T12:14Z"
LISTING: dict[str, dict[str, Any]] = {
    GLM: {"read_at": LISTING_READ_AT, "supported_efforts": ["max", "high", "low"], "endpoint": "relace/fp4",
          "provider_name": "Relace", "endpoint_lists_reasoning": True, "max_completion_tokens": 131072,
          "context_length": 1048576, "usd_per_m_in": 0.0399, "usd_per_m_out": 0.0784, "usd_per_request": 0,
          "internal_reasoning_per_m": None, "cache_write_per_m": None},
    DEEPSEEK: {"read_at": LISTING_READ_AT, "supported_efforts": ["max", "high", "low", "none"], "endpoint": "wafer/us",
               "provider_name": "Wafer", "endpoint_lists_reasoning": True, "max_completion_tokens": 943718,
               "context_length": 1048576, "usd_per_m_in": 0.0503, "usd_per_m_out": 0.48, "usd_per_request": 0,
               "internal_reasoning_per_m": None, "cache_write_per_m": None},
    QWEN: {"read_at": LISTING_READ_AT, "supported_efforts": None, "endpoint": "alibaba", "provider_name": "Alibaba",
           "endpoint_lists_reasoning": True, "max_completion_tokens": 131072, "context_length": 1000000,
           "usd_per_m_in": 0.113, "usd_per_m_out": 0.382, "usd_per_request": 0, "internal_reasoning_per_m": None,
           "cache_write_per_m": 0.177},
}


def _listed_price(model: str) -> ModelPrice:
    """The roster's entry moved to the listed endpoint and priced at the higher of the pinned and the listed price per
    token type, input also at least the listed cache-write price (a provider may bill prompt tokens at it)."""
    pinned, listed = ROSTER[model], LISTING[model]
    return replace(pinned, endpoint=listed["endpoint"], provider_name=listed["provider_name"],
                   usd_per_m_in=max(pinned.usd_per_m_in, listed["usd_per_m_in"], listed["cache_write_per_m"] or 0.0),
                   usd_per_m_out=max(pinned.usd_per_m_out, listed["usd_per_m_out"]),
                   usd_per_m_prompt=listed["usd_per_m_in"])


# The owner's default after the listing (amendment 28), for these plans only: GLM keeps relace/fp4 at its listed prompt
# price; Qwen runs on alibaba. The roster, and every committed figure priced from it, is unchanged.
OVERRIDES: dict[str, ModelPrice] = {m: _listed_price(m) for m in (GLM, QWEN)}


def price_of(model: str) -> ModelPrice:
    """The route and prices every reservation, list $ and cap of these plans use."""
    return OVERRIDES.get(model) or price_for(model)


def override_block(overrides: Mapping[str, ModelPrice] = OVERRIDES) -> dict[str, dict[str, Any]]:
    """The override table as a plan file records it."""
    return {m: {"endpoint": p.endpoint, "provider_name": p.provider_name, "route": p.route(),
                "usd_per_m_in": p.usd_per_m_in, "usd_per_m_prompt": p.listed_prompt_per_m,
                "usd_per_m_out": p.usd_per_m_out} for m, p in overrides.items()}


def plan_prices(plan: Mapping[str, Any]) -> dict[str, ModelPrice]:
    """The prices a plan file's calls are sent at: none for a plan without ``price_overrides``; the override table for
    a plan of an experiment in ``PRICED_EXPERIMENTS`` that records it unchanged; any other refused
    ``price_overrides_not_the_rule's``."""
    if "price_overrides" not in plan:
        return {}
    if plan.get("experiment") not in PRICED_EXPERIMENTS or plan["price_overrides"] != override_block():
        raise RunRefused("price_overrides_not_the_rule's", plan.get("name"))
    return dict(OVERRIDES)


def rep_name(model: str, group: str) -> str:
    return f"reasoning-high-rep-{KEYS[model]}-{group}"


def subset_name(model: str, group: str) -> str:
    return f"reasoning-high-{KEYS[model]}-{group}"


def plan_file(name: str) -> str:
    return f"prereg/{name}-plan.json"


def run_dir(name: str) -> str:
    return f"runs/{name}"


def probe_file(model: str, variant: str) -> str:
    return f"{PROBE_DIR}/{model.replace('/', '-')}-{variant}.json"


EFFORT_RULE = (
    "Each model runs the retry baseline (B1 and B2, one V0/V1 schema retry) with the unchanged prompt and schema, at "
    "temperature 0, on its endpoint (the price rule's), with reasoning {\"effort\": E} and max_tokens 32768; "
    "nothing else changes. Efforts rank: reasoning off < minimal < low < medium < high < xhigh < max. E is high when "
    "the model's listing names high among its supported efforts, or names no efforts (OpenRouter then sets the "
    "reasoning budget from the effort and max_tokens); otherwise E is the highest effort the listing names above the "
    "model's committed setting, and the model's rows say so; with none, the model is not run. The endpoint is never "
    "changed beyond the price rule. A model is not run, and the owner is asked, when its endpoint is not listed, or "
    "lists a prompt or completion price above the price every reservation and list $ uses (the price rule's), does "
    "not list reasoning among its supported parameters, lists a maximum completion "
    "below 32768, a per-request price, an internal-reasoning price above its completion price, or a cache-write price "
    "above its input price. A length group is not run for a model when the endpoint's listed context is below that "
    "group's need: the largest prompt estimate among the group's entries times 0.5605 (real prompt tokens per "
    "estimate on the committed GLM long run), plus twice 32768 (a retry's previous reply and its own reply), plus the "
    "retry template's estimate. Each model's first call is a probe at exactly these settings; it passes when it "
    "reports ok, or when its only problem is prompt_tokens_over_estimate by at most 32 tokens. If that probe is "
    "refused with HTTP 400 or 422, or as reasoning required, one more probe is made at the fallback effort: the "
    "highest effort below E and above the committed setting that the listing names (medium, else low, when it names "
    "none); if it passes, the model runs at the fallback effort and its rows say so. There is no other fallback. A "
    "model with no passing probe is not run, and its rows say why. A model with any representative call still "
    "failed, after the failure rule's one resume, with HTTP 4xx other than 401, 402, 403, 404 and 429 rejects the "
    "request; a model with any representative call still failed with a transport error (the per-call deadline or a "
    "silent read) does not finish at this effort within the harness's limits; either runs no subset, its rows say "
    "why, and the owner is asked. A model whose every representative reply reports 0 reasoning tokens (none "
    "unreported) runs no subset: its effort did not turn reasoning on. A model whose live representative calls were "
    "charged more than 1.01 times their list $ in total runs no subset (the guard reserves at list price), its rows "
    "say why, and the owner is asked; the other models go on. HTTP 401, 402 or 403 on any call stops all paid work. "
    "Rows name their setting; a conclusion is about that setting, not the model's ceiling.")
MAX_TOKENS_RULE = (
    "max_tokens is 32768 for every model at effort high, in every plan, and is never raised. A reply stopped at "
    "max_tokens (finish reason length) is scored as it parses (a hard fail if it does not, after B2's one schema "
    "retry) and counted per row. 32768 is under every endpoint's maximum completion (131,072 for GLM's "
    "relace/fp4 and Qwen's alibaba; 943,718 for DeepSeek's wafer/us), twice GLM's committed 16,384 and "
    "eight times DeepSeek's and Qwen's 4,096. A larger cap is not taken: every call reserves its estimated prompt at "
    "the input price plus max_tokens at the output price, and a retry's estimated prompt also carries the previous "
    "reply at max_tokens, so a larger cap holds more of the sub-budget while the runner's concurrent calls are open "
    "and leaves less of what the 1.5 margin keeps at the end of a sized run; and the runner's unchanged 300 s "
    "per-call deadline ends a reply long before 131,072 tokens at these providers' speeds. A call the deadline or a "
    "silent read ends is compile_failed (the failure rule) and counted per row.")
POPULATION_RULE = (
    "Population: the dev tune instances, the dev-holdout utilities left out: 59 up to 20k tokens (the baselines "
    "plan's), 39 over (the long-document plan's). Each model runs where its committed retry-baseline rows ran: short "
    "documents whole for GLM, DeepSeek and Qwen (the baselines plan's entries); long documents whole for GLM (the "
    "long-document plan's entries) and BM25 k = 5 for DeepSeek and Qwen (the retrieval-default plan's entries, pages "
    "and retrieval settings). Committed rows: GLM runs/m3-dev and runs/long-dev; DeepSeek runs/m3-dev and "
    "runs/retrieval-default; Qwen runs/qwen-dev. Qwen has no committed long-document row: its long rows stand alone, "
    "without a paired baseline.")
REPRESENTATIVE_RULE = (
    "In each length group's population, the instance whose document token count (approx_tokens) is closest to the "
    "population's median (the middle value, or the mean of the two middle values); ties go to the smallest "
    "sha256(label). Each runs on every model that passed its probe, in that model's condition for its group, except "
    "a group the effort rule's context need leaves out for that model, one plan per model and group, before any "
    "subset plan is written.")
SIZING_RULE = (
    "Measured cost as the frontier comparison's (amendment 23): a job's measured $ is the sum over its ok attempts of "
    "the larger of the charge and the list $ of its reported tokens; a job with a failed attempt is measured at its "
    "B2 worst case; a job with a call refused by its own cap at its ok attempts' $ plus its B2 worst case, and such "
    "jobs are counted. A cell (model, length group) is its representative job's measured $. Available $ = $0.70 "
    "minus the probes' charges minus the representative spend (every ok attempt, cached ones included, at the larger "
    "of charge and list $, plus each job with a failed attempt at its B2 worst case). Sizing starts only if the "
    "frontier comparison's checks before sizing pass on the representative runs, except the charge check: a model "
    "charged above 1.01 times its list $ is left out (the effort rule) and sizing goes on for the others. For a set "
    "of cells and N, the cost is the sum over the cells of 1.5 × N × the cell's $, rounded to $0.000001; N(set) is "
    "the largest N from 1 to 39 whose cost is at most the available $ (0 if none). Long documents first. Set 1: GLM "
    "long, DeepSeek long, Qwen short, GLM short, DeepSeek short; if N(set 1) is at least 10, it runs at that N. "
    "Otherwise set 2: GLM long, DeepSeek long, Qwen short (the short cells of GLM and DeepSeek dropped), at N(set 2) "
    "if at least 5, reported as anecdotal below 10; otherwise no subset is run. A model with no passing probe, or "
    "left out after its representative runs, has no cells, and a length group the context need leaves out has no "
    "cell for that model; a set holds only cells that exist. When set 2 holds the same cells as set 1, it is not "
    "evaluated again: the step 'at N if at least 5, reported as anecdotal below 10; otherwise no subset' applies to "
    "set 1's N. Qwen long, which has no committed row, runs only if money allows: at the largest N from 5 to 39 "
    "whose cost fits what the chosen set leaves (not at all when no set is chosen). Each cell's instances are the "
    "first N of its group's population in sha256(label) order. Each plan's sized $ is its own cell's cost; its slice "
    "is the available $. Each call still reserves its worst case against the slice and the sub-budget, and the "
    "slice then keeps what the call was charged. A call that ends with a transport error or no reported usage keeps "
    "its whole reservation held in the ledger until it is reconciled, so the guard can refuse a later call before a "
    "plan's sized $ is reached; that run is then a fair prefix under the sequence rule.")
SEQUENCE_RULE = (
    "Representative and subset plans each run in this order, those written: GLM long, DeepSeek long, Qwen short, GLM "
    "short, DeepSeek short, Qwen long (set 2's cells first, so Qwen's only paired comparison runs before the short "
    "cells set 2 drops); every representative plan before any subset plan. Each starts only if its worst case "
    "(representative) or the smaller of its sized $ and its unfinished jobs' worst case (subset) fits min(its slice, "
    "the reasoning_high headroom) when it starts; otherwise it is refused, nothing is sent, and it and every later "
    "plan are reported as not run. A run whose marker is not completed is scored with --allow-incomplete. Only a "
    "slice or ledger refusal ends the sequence: that run is a fair prefix in sha256(label) order, reported as partial "
    "and not resumed. A run left partial only by calls their own job's cap refused, or by calls still failed after "
    "the failure rule's resume, is reported as partial and lets the next plan run. A credit error or the ledger at "
    "its soft cap stops all paid work.")
REPORT_RULE = (
    "Dev tune counts with Wilson 95% intervals. Each model's committed row and its effort-high row are on the same "
    "instances: those scored and sent in both, per length group and over both. Paired counts and the one-sided exact "
    "McNemar test (effort high better) are reported and decide nothing; no sentence says one setting is better. Each "
    "row gives reasoning and completion tokens per instance, calls stopped at max_tokens, calls ended by a transport "
    "error (the per-call deadline or a silent read), and $ per correct at list price and at the provider-billed cost "
    "(each call's billed cost as its reply recorded it). Qwen's long-document rows stand alone. Every row names its "
    "reasoning setting and max_tokens. No holdout run.")

PRICE_RULE = (
    "Amendment 28 (owner default, 2026-12-08), for these plans only; the roster and every committed figure are "
    "unchanged. The endpoint and the prices per 1M tokens every reservation, list $ and per-instance cap of these "
    "plans use, from the public listing read 2026-12-08T12:14Z: GLM on its pinned relace/fp4 at the higher of the "
    "pinned and the listed price per token type, 0.0399 input (listed 0.0399, pinned 0.0356) and 0.0815 output "
    "(pinned 0.0815, listed 0.0784); Qwen on alibaba, the only endpoint its listing names (the pinned "
    "alibaba/us-east-1 is no longer listed), route order [alibaba] without fallbacks, at 0.177 input (the higher of "
    "pinned 0.15, listed prompt 0.113 and listed cache-write 0.177, since a provider may bill prompt tokens at its "
    "cache-write price) and 0.47 output (pinned 0.47, listed 0.382); DeepSeek on its pinned wafer/us at its pinned "
    "0.051 / 0.567. Every plan file records this table, and a call is sent at it only when the recorded table is "
    "this one.")

RULES: dict[str, str] = {
    "price_rule": PRICE_RULE,
    "effort_rule": EFFORT_RULE,
    "max_tokens_rule": MAX_TOKENS_RULE,
    "population_rule": POPULATION_RULE,
    "representative_rule": REPRESENTATIVE_RULE,
    "sizing_rule": SIZING_RULE,
    "sequence_rule": SEQUENCE_RULE,
    "report_rule": REPORT_RULE,
    "failure_rule": FAILURE_RULE,
}


# --- the effort rule on the listing -----------------------------------------------------------------------------------

def _rank(committed: Mapping[str, Any]) -> int:
    r = committed.get("reasoning") or {}
    return EFFORT_RANK.index("off" if r.get("enabled") is False else r["effort"])


def _named(supported: Sequence[str] | None) -> list[str]:
    return [e for e in supported or () if e in EFFORT_RANK]


def effort_for(supported: Sequence[str] | None, committed: Mapping[str, Any]) -> str | None:
    """High when the listing names high or names no efforts; else the highest named effort above the committed
    setting; else None (the model is not run)."""
    if not supported or "high" in supported:
        return "high"
    above = [e for e in _named(supported) if EFFORT_RANK.index(e) > _rank(committed)]
    return max(above, key=EFFORT_RANK.index, default=None)


def fallback_effort(supported: Sequence[str] | None, committed: Mapping[str, Any]) -> str | None:
    """The effort a probe refused at ``effort_for`` falls back to: the highest named effort below it and above the
    committed setting (medium, else low, when the listing names none); None when there is none."""
    first = effort_for(supported, committed)
    if first is None:
        return None
    names = _named(supported) if supported else ["medium", "low"]
    below = [e for e in names if _rank(committed) < EFFORT_RANK.index(e) < EFFORT_RANK.index(first)]
    return max(below, key=EFFORT_RANK.index, default=None)


EFFORT = {m: effort_for(LISTING[m]["supported_efforts"], COMMITTED[m]) for m in MODELS}
FALLBACK_EFFORT = {m: fallback_effort(LISTING[m]["supported_efforts"], COMMITTED[m]) for m in MODELS}


def high(model: str, variant: str = "primary") -> dict[str, Any]:
    effort = EFFORT[model] if variant == "primary" else FALLBACK_EFFORT[model]
    return {"reasoning": {"effort": effort}, "max_tokens": MAX_TOKENS}


def listing_exclusion(model: str, overrides: Mapping[str, ModelPrice] = OVERRIDES) -> list[str]:
    """Every listing code that leaves the model out, in a fixed order; empty when it may run. Prices are compared with
    the ones the plans use (``overrides``, else the roster's), per 1M and rounded to 6 places."""
    lst = LISTING[model]
    price = overrides.get(model) or price_for(model)
    codes = []
    if lst["endpoint"] != price.endpoint:
        codes.append("endpoint_not_listed")
    if round(lst["usd_per_m_in"], 6) > price.usd_per_m_in or round(lst["usd_per_m_out"], 6) > price.usd_per_m_out:
        codes.append("price_above_roster")
    if not lst["endpoint_lists_reasoning"]:
        codes.append("endpoint_lists_no_reasoning")
    if lst["max_completion_tokens"] < MAX_TOKENS:
        codes.append("max_completion_below_32768")
    if lst["usd_per_request"]:
        codes.append("per_request_price")
    if (lst["internal_reasoning_per_m"] or 0) > price.usd_per_m_out:
        codes.append("internal_reasoning_price_above_completion")
    if round(lst["cache_write_per_m"] or 0, 6) > price.usd_per_m_in:
        codes.append("cache_write_price_above_input")
    if effort_for(lst["supported_efforts"], COMMITTED[model]) is None:
        codes.append("no_effort_above_committed")
    return codes


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


def population_entries(root: Path, model: str, group: str) -> list[dict[str, Any]]:
    """The cell's entries from its entry plan, restricted to the group's tune population (the whole-document entry
    plan's labels, dev-holdout utilities left out)."""
    held = holdout.holdout_utilities(root)
    labels = {i["label"] for i in _json(root / ENTRY_PLAN["whole_document", group])["instances"]
              if str(i.get("eiaid")) not in held}
    entries = _json(root / ENTRY_PLAN[CONDITION[model, group], group])["instances"]
    return [i for i in entries if i["label"] in labels]


def context_need(model: str, group: str, root: Path | None = None) -> int:
    """Context tokens one job of the cell may need: the largest prompt estimate times real tokens per estimate, plus a
    retry's previous reply and its own reply, plus the retry template."""
    root = paths.ROOT if root is None else root
    plan = _json(root / ENTRY_PLAN[CONDITION[model, group], group])
    largest = max(i["prompt_tokens_est"] for i in population_entries(root, model, group))
    return (math.ceil(round(PROMPT_TOKENS_PER_EST * largest, 6)) + 2 * MAX_TOKENS
            + plan["prompt"]["retry_overhead_tokens_est"])


def cell_exclusion(model: str, group: str, root: Path | None = None) -> str | None:
    context = LISTING[model]["context_length"]
    return "context_below_need" if context is not None and context < context_need(model, group, root) else None


def _probe_entry(model: str, variant: str, effort: str) -> dict[str, Any]:
    return {"model": model, "variant": variant, "reasoning": {"effort": effort}, "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE, "out": probe_file(model, variant)}


def build_probe_plan(split_sha256: str, root: Path | None = None) -> dict[str, Any]:
    """The probe plan: every rule, the listing, the override table, each eligible model's settings, the listing and
    context exclusions, and one probe entry per eligible model and variant at exactly the settings a run sends."""
    eligible = [m for m in MODELS if not listing_exclusion(m)]
    settings = {m: {"committed": COMMITTED[m], "primary": high(m),
                    "fallback": high(m, "fallback") if FALLBACK_EFFORT[m] else None,
                    "effort": EFFORT[m], "fallback_effort": FALLBACK_EFFORT[m]} for m in eligible}
    groups = sorted({g for _, g in CELLS})
    need = {m: {g: context_need(m, g, root) for g in groups} for m in eligible}
    cells = {m: {g: code for g in groups if (code := cell_exclusion(m, g, root))} for m in eligible}
    probes = [_probe_entry(m, v, e) for m in eligible
              for v, e in (("primary", EFFORT[m]), ("fallback", FALLBACK_EFFORT[m])) if e is not None]
    return {"plan": "the reasoning-effort comparison's probes: one small paid call per model at exactly the settings "
                    "its runs send, and one at the fallback effort only when the effort rule calls for it",
            "name": PROBE_PLAN_NAME, "experiment": EXPERIMENT, "split_sha256": split_sha256,
            "sub_budget_usd": SUB_BUDGET_USD, **RULES, "listing": LISTING, "price_overrides": override_block(),
            "settings": settings, "not_run": {m: c for m in MODELS if (c := listing_exclusion(m))},
            "cell_exclusions": {m: c for m, c in cells.items() if c}, "context_need": need, "probes": probes}


# --- the probe records and the representative plans -------------------------------------------------------------------

def _pin(record: Mapping[str, Any]) -> tuple[Any, ...]:
    return record.get("pinned_endpoint"), record.get("price_in_per_m"), record.get("price_out_per_m")


def _record(probes: Mapping[str, Mapping[str, Any]], model: str, variant: str) -> Mapping[str, Any]:
    """The model's probe record for ``variant``. Refuses ``probe_missing:<model>`` when there is none, and
    ``probe_stale:<model>`` when it was made on another endpoint or listed price than the ones these plans send at
    (``price_of``): a probe speaks only for the route it was sent on."""
    rec = probes.get(probe_file(model, variant))
    if rec is None:
        raise RunRefused(f"probe_missing:{model}")
    p = price_of(model)
    if _pin(rec) != (p.endpoint, p.listed_prompt_per_m, p.usd_per_m_out):
        raise RunRefused(f"probe_stale:{model}", {"variant": variant, "probed": list(_pin(rec))})
    return rec


def _labels(settings: Mapping[str, Any]) -> dict[str, str]:
    return {"reasoning_label": fp.reasoning_label(settings), "temperature_label": fp.temperature_label(TEMPERATURE)}


def choose(probe_plan: Mapping[str, Any], probes: Mapping[str, Mapping[str, Any]]) -> dict[str, fp.Choice]:
    """The effort rule per model (in ``MODELS`` order) on the probe records: a model the listing left out keeps its
    codes; a passing primary probe runs effort ``EFFORT``; a primary refused with HTTP 400 or 422 or as reasoning
    required runs the fallback effort when its fallback probe passes; any other model is excluded with its probes'
    problems. Refuses ``probe_missing:<model>`` (a primary record, or a fallback record the rule calls for, not made),
    ``probe_stale:<model>`` and ``no_model_passed``."""
    out: dict[str, fp.Choice] = {}
    for m in MODELS:
        if m not in probe_plan["settings"]:
            codes = tuple(probe_plan["not_run"].get(m) or ("not_in_probe_plan",))
            out[m] = fp.Choice(m, m, None, None, TEMPERATURE, {"temperature_label": "temperature 0"}, codes)
            continue
        primary = _record(probes, m, "primary")
        variant: str | None = None
        excluded = list(primary.get("problems") or [])
        if fp.probe_passes(primary):
            variant = "primary"
        elif excluded and all(p.startswith(fp.FALLBACK_REFUSALS) for p in excluded) and FALLBACK_EFFORT[m]:
            fallback = _record(probes, m, "fallback")
            if fp.probe_passes(fallback):
                variant = "fallback"
            else:
                excluded += list(fallback.get("problems") or [])
        if variant is None:
            out[m] = fp.Choice(m, m, None, None, TEMPERATURE, {"temperature_label": "temperature 0"},
                               tuple(excluded) or ("no_passing_probe",))
        else:
            settings = high(m, variant)
            out[m] = fp.Choice(m, m, variant, settings, TEMPERATURE, _labels(settings))
    if all(c.variant is None for c in out.values()):
        raise RunRefused("no_model_passed", {m: list(c.excluded) for m, c in out.items()})
    return out


@dataclass(frozen=True)
class ReasoningSources:
    """What the plans are built from, all committed files under ``root``: the three entry plans (by path), each length
    group's tune population (the whole-document entry plan's entries, dev-holdout utilities left out), the probe plan
    and the probe records."""

    root: Path
    split_sha256: str
    entry_plans: Mapping[str, Mapping[str, Any]]
    populations: Mapping[str, list[dict[str, Any]]]
    probe_plan: Mapping[str, Any]
    probes: Mapping[str, Mapping[str, Any]]

    def entries(self, model: str, group: str) -> dict[str, dict[str, Any]]:
        """The cell's entry plan's entries by label (whole document or BM25 k = 5)."""
        return {i["label"]: i for i in self.entry_plans[ENTRY_PLAN[CONDITION[model, group], group]]["instances"]}

    def labels(self, group: str) -> set[str]:
        return {i["label"] for i in self.populations[group]}


def load_sources(root: Path, split_sha256: str) -> ReasoningSources:
    entry_plans = {p: _json(root / p) for p in ENTRY_PLAN.values()}
    held = holdout.holdout_utilities(root)
    populations = {g: [i for i in entry_plans[ENTRY_PLAN["whole_document", g]]["instances"]
                       if str(i.get("eiaid")) not in held] for g in GROUPS}
    probe_plan = _json(root / PROBE_PLAN)
    return ReasoningSources(root, split_sha256, entry_plans, populations, probe_plan,
                            fp.read_probes(root, probe_plan))


def representatives(src: ReasoningSources) -> dict[str, Mapping[str, Any]]:
    """Per length group (short, then long), its representative instance's population entry."""
    return {g: fp.representative(src.populations[g]) for g in GROUPS}


def _representative_block(src: ReasoningSources) -> dict[str, Any]:
    return {g: {"label": r["label"], "approx_tokens": r["approx_tokens"],
                "median_approx_tokens": float(statistics.median(int(i["approx_tokens"]) for i in src.populations[g])),
                "population_n": len(src.populations[g])} for g, r in representatives(src).items()}


def _settings_block(choices: Mapping[str, fp.Choice]) -> dict[str, Any]:
    """The included models' settings entries and the models the listing or the probes excluded, as a plan's
    ``reasoning_effort`` block holds them."""
    return {"settings": {m: c.entry() | {"effort": c.settings["reasoning"]["effort"],
                                         "max_tokens": c.settings["max_tokens"]}
                         for m, c in choices.items() if c.settings is not None},
            "excluded": {m: list(c.excluded) for m, c in choices.items() if c.variant is None}}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _common(src: ReasoningSources) -> dict[str, Any]:
    base = src.entry_plans[ENTRY_PLAN["bm25_k5", "long"]]
    return {"experiment": EXPERIMENT, "split_sha256": src.split_sha256, "baselines": list(BASELINES),
            "max_schema_retries": plan_mod.MAX_SCHEMA_RETRIES, "samples": 1, "order": "sha256(label)",
            "prompt": dict(base["prompt"]), "versions": dict(base["versions"]), "v5_source": dict(base["v5_source"]),
            "sub_budget_usd": SUB_BUDGET_USD, **RULES, "cached_jobs_free": True, "run_once": True,
            "shrink_order": [], "price_overrides": override_block()}


def _plan(src: ReasoningSources, cell: tuple[str, str], choice: fp.Choice, labels: Sequence[str],
          block: dict[str, Any]) -> dict[str, Any]:
    """One plan of the block's step: one model, one length group, in that cell's condition, each entry copied whole
    from its entry plan (a BM25 plan also copies the retrieval settings, so the runner re-derives the pages it
    sends)."""
    assert choice.settings is not None, "an excluded model gets no plan"
    model, group = cell
    name = (rep_name if block["step"] == "representative" else subset_name)(model, group)
    condition = CONDITION[cell]
    by = src.entries(model, group)
    instances = [copy.deepcopy(by[lab]) for lab in sorted(labels, key=plan_mod.sha_order)]
    models_ = {model: dict(choice.settings)}
    given = "the whole document" if condition == "whole_document" else "BM25 k = 5 pages"
    plan: dict[str, Any] = {"plan": f"{NAMES[model]}: the retry baseline (B1 and B2) at "
                                    f"{choice.labels['reasoning_label']}, {group} documents, with {given}",
                            "name": name, "run_dir": run_dir(name), **_common(src)}
    if condition == "bm25_k5":
        plan["retrieval"] = copy.deepcopy(src.entry_plans[ENTRY_PLAN[condition, group]]["retrieval"])
    worst = plan_mod.worst_by_model(instances, [model], models_, plan["prompt"]["retry_overhead_tokens_est"],
                                    price_of)
    plan |= {"instances": instances,
             "calls_per_instance": [{"model": model, "sample_index": 0, "temperature": TEMPERATURE}],
             "models": models_, "worst_case_usd": worst, "slice_usd": plan_mod.ceil_cents(worst["total"]),
             "reasoning_effort": block}
    plan["per_instance_cap_usd"] = oracle.cap_of(oracle.job_worsts(plan, price_of))
    return plan


def _block(src: ReasoningSources, step: str, cell: tuple[str, str], choices: Mapping[str, fp.Choice]
           ) -> dict[str, Any]:
    model, group = cell
    return {"step": step, "model": model, "group": group, "condition": CONDITION[cell],
            "entries_from": ENTRY_PLAN[CONDITION[cell], group], "committed_run": COMMITTED_RUN.get(cell),
            "probe_plan_sha256": _sha256_file(src.root / PROBE_PLAN), **_settings_block(choices),
            "cell_exclusions": copy.deepcopy(src.probe_plan.get("cell_exclusions", {})),
            "representative": _representative_block(src)}


def _cell_excluded(probe_plan: Mapping[str, Any], cell: tuple[str, str]) -> bool:
    model, group = cell
    return group in (probe_plan.get("cell_exclusions") or {}).get(model, {})


def build_representative_plans(src: ReasoningSources) -> dict[str, dict[str, Any]]:
    """One plan per included model's cell, except the cells the probe plan's context need leaves out, in ``CELLS``
    order, by name: one instance, the group's representative. Refuses as ``choose`` does."""
    choices = choose(src.probe_plan, src.probes)
    reps = representatives(src)
    out = {}
    for cell in CELLS:
        model, group = cell
        if choices[model].variant is None or _cell_excluded(src.probe_plan, cell):
            continue
        out[rep_name(model, group)] = _plan(src, cell, choices[model], [reps[group]["label"]],
                                            _block(src, "representative", cell, choices))
    return out


# --- measured cost, sizing and the subset -----------------------------------------------------------------------------

Cells = Mapping[tuple[str, str], float]  # (model, length group) -> its representative job's measured $
_TRANSPORT = "transport:"


@dataclass(frozen=True)
class ReasoningMeasured:
    """What the representative runs give the sizing rule: the cells of the models still in (``cells``), the spend,
    the available $, the models left out after the representative runs with their codes, the jobs a call of which
    its own cap refused, the probe records' choices, and the representative plans' sha256 and run states."""

    cells: dict[tuple[str, str], float]
    probe_spend_usd: float
    representative_spend_usd: float
    available_usd: float
    excluded_after_representative: dict[str, list[str]]
    cap_refused_jobs: int
    choices: dict[str, fp.Choice]
    representative_plans: dict[str, str]
    representative_runs: dict[str, dict[str, Any]]


def _b2_worst(job: fp.Job) -> float:
    """The job's B2 worst case at its plan's settings and these plans' prices."""
    m = job.record["model"]
    return price_of(m).compile_worst_usd(job.inst["prompt_tokens_est"], job.plan["models"][m]["max_tokens"],
                                         job.plan["prompt"]["retry_overhead_tokens_est"], plan_mod.MAX_SCHEMA_RETRIES)


def _after_representative(jobs: Sequence[fp.Job], over_list: Sequence[str]) -> list[str]:
    """One model's codes after its representative runs, in the sizing rule's order: an endpoint rejection, a call
    ended by a transport error, effort high reporting no reasoning, charged over its list $."""
    codes = fp.rejection_codes(jobs)
    if any(str(a.get("error", "")).startswith(_TRANSPORT) for j in jobs for a in fp.attempts_with(j.record, "failed")):
        codes.append("transport_failed_at_high")
    oks = [a for j in jobs for a in fp.attempts_with(j.record, "ok")]
    if oks and all(a.get("reasoning_tokens") == 0 for a in oks):
        codes.append("no_reasoning_at_high")
    if jobs and jobs[0].record["model"] in over_list:
        codes.append("charged_over_list_price")
    return codes


def measure(src: ReasoningSources) -> ReasoningMeasured:
    """The representative runs measured for the sizing rule (call records read in batch; nothing per item is
    returned). Refuses ``representative_plans_missing`` first when no representative plan is written, then as
    ``choose`` does, then with the codes of ``fp.load_jobs`` and ``fp.check_representative_jobs``. A model charged over
    its list $ is left out, not refused."""
    if not any((src.root / plan_file(rep_name(*cell))).is_file() for cell in CELLS):
        raise RunRefused("representative_plans_missing")
    choices = choose(src.probe_plan, src.probes)
    names = [rep_name(*cell) for cell in CELLS
             if choices[cell[0]].variant is not None and not _cell_excluded(src.probe_plan, cell)]
    jobs, shas, runs = fp.load_jobs(src.root, names)
    fp.check_representative_jobs(jobs, price_of)
    over_list = fp.charged_over_list(jobs, price_of)
    spend = 0.0
    for j in jobs:
        spend += sum(fp.attempt_usd(a, price_of(j.record["model"])) for a in fp.attempts_with(j.record, "ok"))
        if fp.attempts_with(j.record, "failed"):
            spend += _b2_worst(j)
    excluded: dict[str, list[str]] = {}
    cells: dict[tuple[str, str], float] = {}
    for m in MODELS:
        mine = [j for j in jobs if j.record["model"] == m]
        if not mine:
            continue
        if codes := _after_representative(mine, over_list):
            excluded[m] = codes
            continue
        for j in mine:
            cells[(m, j.plan["reasoning_effort"]["group"])] = fp.job_usd(
                j.record, j.plan, price_of(m), cap_rule=False, failed_worst=_b2_worst(j))
    probes = round(fp.probe_spend(src.root, PROBE_DIR), 9)
    rep = round(spend, 9)
    return ReasoningMeasured({c: cells[c] for c in CELLS if c in cells}, probes, rep,
                             round(SUB_BUDGET_USD - probes - rep, 6), excluded,
                             sum(fp.cap_refused(j.record) for j in jobs), choices, shas, runs)


def _cost(cells: Cells, keys: Sequence[tuple[str, str]], n: int) -> float:
    return round(sum(MARGIN * n * cells[k] for k in keys), 6)


def _largest_n(cells: Cells, keys: Sequence[tuple[str, str]], available: float, start: int = 1) -> int:
    return max((n for n in range(start, N_CAP + 1) if _cost(cells, keys, n) <= available), default=0)


def size(cells: Cells, available_usd: float) -> dict[str, Any]:
    """The sizing rule on the cells: every set evaluated with its N (set 2 left out when it holds set 1's cells), the
    chosen cells with their N (``chosen``: model -> group -> N), whether the subset is anecdotal (N below 10), each
    chosen cell's sized $ and the plans in sequence order with their sized $. Refuses ``no_model_has_cells`` when no
    cell of set 1 exists and ``subset_unaffordable`` when no set reaches N = 5 (or set 1 none, set 2 holding no
    cell)."""
    first = [c for c in CORE if c in cells]
    if not first:
        raise RunRefused("no_model_has_cells", {"cells": [list(c) for c in cells]})
    n1 = _largest_n(cells, first, available_usd)
    sets = [{"cells": [list(c) for c in first], "n": n1}]
    pick: tuple[list[tuple[str, str]], int] | None = (first, n1) if n1 >= N_FLOOR else None
    if pick is None:
        second = [c for c in LONG_FIRST if c in cells]
        if second == first:
            pick = (first, n1) if n1 >= N_MIN else None
        elif second:
            n2 = _largest_n(cells, second, available_usd)
            sets.append({"cells": [list(c) for c in second], "n": n2})
            pick = (second, n2) if n2 >= N_MIN else None
    if pick is None:
        raise RunRefused("subset_unaffordable", {"available_usd": available_usd, "sets": sets})
    keys, n = pick
    chosen = dict.fromkeys(keys, n)
    left = round(available_usd - _cost(cells, keys, n), 6)
    if EXTRA in cells and (extra_n := _largest_n(cells, [EXTRA], left, N_MIN)):
        chosen[EXTRA] = extra_n
    sized = {c: _cost(cells, [c], k) for c, k in chosen.items()}
    order = [c for c in CELLS if c in chosen]
    nested: dict[str, dict[str, int]] = {}
    sized_nested: dict[str, dict[str, float]] = {}
    for m, g in order:
        nested.setdefault(m, {})[g] = chosen[m, g]
        sized_nested.setdefault(m, {})[g] = sized[m, g]
    return {"sets": sets, "chosen": nested, "anecdotal": n < N_FLOOR, "sized_usd": sized_nested,
            "sequence": [{"name": subset_name(*c), "sized_usd": sized[c]} for c in order]}


def cells_of_json(cells: Mapping[str, Mapping[str, float]]) -> dict[tuple[str, str], float]:
    """A plan's ``sizing.cells`` (model -> group -> $) as ``size`` takes them."""
    return {(m, g): usd for m, by in cells.items() for g, usd in by.items()}


def subset_labels(src: ReasoningSources, group: str, n: int) -> list[str]:
    """The first N labels of the group's population in sha256(label) order."""
    return sorted(src.labels(group), key=plan_mod.sha_order)[:n]


def _sizing_block(measured: ReasoningMeasured, sized: Mapping[str, Any]) -> dict[str, Any]:
    cells: dict[str, dict[str, float]] = {}
    for (m, g), usd in measured.cells.items():
        cells.setdefault(m, {})[g] = usd
    return {"available_usd": measured.available_usd, "probe_spend_usd": measured.probe_spend_usd,
            "representative_spend_usd": measured.representative_spend_usd, "margin": MARGIN, "cells": cells,
            "excluded_after_representative": measured.excluded_after_representative,
            "cap_refused_jobs": measured.cap_refused_jobs, "sets": sized["sets"], "chosen": sized["chosen"],
            "anecdotal": sized["anecdotal"], "sequence": sized["sequence"]}


def build_subset_plans(src: ReasoningSources, measured: ReasoningMeasured) -> dict[str, dict[str, Any]]:
    """One plan per chosen cell, in sequence order, by name: the first N of its group's population at the model's
    effort-rule settings, its sized $ and, as its slice, the available $. Refuses as ``size`` does."""
    sized = size(measured.cells, measured.available_usd)
    sizing = _sizing_block(measured, sized)
    out = {}
    for cell in CELLS:
        model, group = cell
        n = sized["chosen"].get(model, {}).get(group)
        if not n:
            continue
        block = _block(src, "subset", cell, measured.choices) | {
            "representative_plans": dict(measured.representative_plans),
            "representative_runs": copy.deepcopy(measured.representative_runs)}
        plan = _plan(src, cell, measured.choices[model], subset_labels(src, group, n), block)
        plan["slice_usd"] = measured.available_usd
        plan["sizing"] = copy.deepcopy(sizing) | {"sized_usd": sized["sized_usd"][model][group]}
        out[subset_name(model, group)] = plan
    return out


# --- the validator ----------------------------------------------------------------------------------------------------

RUN_DIRS = frozenset(run_dir(f(m, g)) for f in (rep_name, subset_name) for m, g in CELLS)


def _settings_ok(model: str, settings: dict[str, Any]) -> list[str]:
    if model not in MODELS:
        return [f"model_not_in_this_comparison:{model}"]
    allowed = [high(model)] + ([high(model, "fallback")] if FALLBACK_EFFORT[model] else [])
    return [] if settings in allowed else [f"model_settings_not_the_rule's:{model}"]


def _name_parts(name: str) -> tuple[str, tuple[str, str]] | None:
    """(step, cell) of a plan name of this comparison, None for any other name."""
    for step, named in (("representative", rep_name), ("subset", subset_name)):
        for cell in CELLS:
            if named(*cell) == name:
                return step, cell
    return None


def _step_problem(plan: Mapping[str, Any], parts: tuple[str, tuple[str, str]] | None) -> bool:
    """The block does not match the plan's name (step, model, group, condition, entry plan, committed run), the run
    directory is not the name's, or the plan is not one call to the block's model."""
    b = plan.get("reasoning_effort")
    calls = plan.get("calls_per_instance") or []
    if parts is None or not isinstance(b, Mapping) or len(calls) != 1:
        return True
    step, cell = parts
    model = calls[0].get("model")
    return ((b.get("step"), b.get("model"), b.get("group"), b.get("condition"), b.get("entries_from"),
             b.get("committed_run"), plan.get("run_dir"), model, list(plan.get("models") or []))
            != (step, *cell, CONDITION[cell], ENTRY_PLAN[CONDITION[cell], cell[1]], COMMITTED_RUN.get(cell),
                run_dir(str(plan.get("name"))), cell[0], [cell[0]]))


def _settings_problem(plan: Mapping[str, Any], src: ReasoningSources) -> bool:
    """The call's model and settings, or the block's settings and exclusions, are not what ``choose`` gives on the
    committed probe records (or it gives nothing: a record missing or stale, or no model passed)."""
    try:
        choices = choose(src.probe_plan, src.probes)
    except RunRefused:
        return True
    b = plan.get("reasoning_effort") or {}
    calls = plan.get("calls_per_instance") or []
    model = calls[0].get("model") if calls else None
    choice = choices.get(str(model))
    shared = _settings_block(choices)
    return (choice is None or choice.settings is None or plan.get("models") != {model: choice.settings}
            or (b.get("settings"), b.get("excluded")) != (shared["settings"], shared["excluded"]))


def _cap_problem(plan: Mapping[str, Any]) -> bool:
    try:
        worsts = oracle.job_worsts(plan, price_of)
    except (KeyError, ValueError, TypeError, ModelNotAllowed):
        return True
    return not worsts or plan.get("per_instance_cap_usd") != oracle.cap_of(worsts)


def _instance_problems(plan: Mapping[str, Any], src: ReasoningSources, cell: tuple[str, str]) -> list[str]:
    problems = []
    condition = CONDITION[cell]
    if "oracle" in plan:
        problems.append("oracle_flag_mismatch")
    bm25 = src.entry_plans[ENTRY_PLAN["bm25_k5", "long"]]
    if ("retrieval" in plan) if condition == "whole_document" else plan.get("retrieval") != bm25.get("retrieval"):
        problems.append("retrieval_settings_changed")
    instances = plan.get("instances") or []
    expected = src.entries(*cell)
    if any(expected.get(i.get("label")) != i for i in instances):
        problems.append("instance_entry_changed")
    if any(i.get("label") not in src.labels(cell[1]) for i in instances):
        problems.append("instance_not_in_population")
    return problems


def _representative_problems(plan: Mapping[str, Any], src: ReasoningSources, group: str) -> list[str]:
    b = plan.get("reasoning_effort") or {}
    if [i.get("label") for i in plan.get("instances") or []] != [representatives(src)[group]["label"]] \
            or b.get("representative") != _representative_block(src):
        return ["not_the_representative_instances"]
    return []


def _subset_problems(plan: Mapping[str, Any], src: ReasoningSources, cell: tuple[str, str]) -> list[str]:
    """The sizing rule re-run on the plan's own cells and available $, and the instances it gives this cell."""
    sizing = plan.get("sizing") if isinstance(plan.get("sizing"), Mapping) else {}
    try:
        sized = size(cells_of_json(sizing.get("cells") or {}), sizing["available_usd"])
    except (RunRefused, KeyError, TypeError, AttributeError):
        return ["sizing_mismatch"]
    model, group = cell
    n = sized["chosen"].get(model, {}).get(group)
    problems = []
    if n is None or any(sizing.get(k) != sized[k] for k in ("sets", "chosen", "anecdotal", "sequence")) \
            or sizing.get("sized_usd") != sized["sized_usd"][model][group]:
        problems.append("sizing_mismatch")
    if n is not None and [i.get("label") for i in plan.get("instances") or []] != subset_labels(src, group, n):
        problems.append("instances_not_the_rule's")
    sized_usd, slice_usd = sizing.get("sized_usd"), plan.get("slice_usd")
    if not all(isinstance(v, int | float) for v in (sized_usd, slice_usd)) \
            or not sized_usd <= slice_usd <= sizing["available_usd"]:
        problems.append("sized_over_slice")
    return problems


def _probe_problems(plan: Mapping[str, Any], src: ReasoningSources,
                    parts: tuple[str, tuple[str, str]] | None) -> list[str]:
    """The probe plan the block names, the settings its probe records give, and its cell exclusions."""
    problems = []
    b = plan.get("reasoning_effort") if isinstance(plan.get("reasoning_effort"), Mapping) else {}
    if b.get("probe_plan_sha256") != _sha256_file(src.root / PROBE_PLAN):
        problems.append("probe_plan_changed")
    if _settings_problem(plan, src):
        problems.append("settings_not_the_rule's")
    if (parts is not None and _cell_excluded(src.probe_plan, parts[1])) \
            or b.get("cell_exclusions") != src.probe_plan.get("cell_exclusions", {}):
        problems.append("cell_excluded")
    return problems


def validate_reasoning_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    """Problems that make a reasoning-effort plan unrunnable (codes only): the shared single-call rules on this
    sub-budget (a model of this comparison at the effort rule's settings, sample 0 at temperature 0, its run
    directories, worst cases at the plans' own prices); the route and price table; the block's step, model, group,
    condition and single call; the probe plan it was written from and the settings the probe records give; the
    probe plan's cell exclusions; the pre-stated rules and the per-instance cap; the condition's own entries and
    retrieval settings; every instance in its length group's population; for a representative plan, the
    representative instance; for a subset plan, the sizing rule on its own cells and available $, the instances its N
    gives and its sized $ within its slice within the available $."""
    parts = _name_parts(str(plan.get("name")))
    problems = plan_mod.single_call_problems(
        plan, root, split_sha256, experiment=EXPERIMENT, settings_ok=_settings_ok, limit_usd=SUB_BUDGET_USD,
        run_dir_ok=RUN_DIRS.__contains__, worst_fits_slice=parts is not None and parts[0] == "representative",
        price_of=price_of)
    if plan.get("price_overrides") != override_block():
        problems.append("price_overrides_not_the_rule's")
    if _step_problem(plan, parts):
        problems.append("step_changed")
    try:
        src = load_sources(root, split_sha256)
    except (OSError, ValueError, holdout.HoldoutUnavailable):
        return [*problems, "sources_unreadable"]
    problems += _probe_problems(plan, src, parts)
    if any(plan.get(k) != v for k, v in RULES.items()) or plan.get("cached_jobs_free") is not True \
            or plan.get("shrink_order") != []:
        problems.append("rules_changed")
    if _cap_problem(plan):
        problems.append("per_instance_cap_mismatch")
    if parts is not None:
        problems += _instance_problems(plan, src, parts[1])
        problems += (_representative_problems(plan, src, parts[1][1]) if parts[0] == "representative"
                     else _subset_problems(plan, src, parts[1]))
    return problems
