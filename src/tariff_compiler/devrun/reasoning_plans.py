"""The reasoning-effort comparison's constants, names and pre-stated rules.

GLM, DeepSeek and Qwen run the retry baseline (B1 and B2) with reasoning effort high and max_tokens 32768, everything
else unchanged, on the same dev tune instances and pages as each model's committed retry-baseline rows. Every rule
that decides the effort, the instances, the sizing, the sequence and the report is written here (``RULES``), into
each plan file before any call at effort high.

This module reads no answer key, page list or document.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from tariff_compiler import holdout, paths
from tariff_compiler.bench.plan import DEEPSEEK, GLM, MODEL_SETTINGS
from tariff_compiler.devrun.plan import FAILURE_RULE, QWEN, QWEN_SETTINGS
from tariff_compiler.llm.models import ROSTER, ModelPrice, price_for
from tariff_compiler.runs.preflight import RunRefused

EXPERIMENT = "reasoning_high"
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
    a plan of this comparison that records it unchanged; any other refused ``price_overrides_not_the_rule's``."""
    if "price_overrides" not in plan:
        return {}
    if plan.get("experiment") != EXPERIMENT or plan["price_overrides"] != override_block():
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
