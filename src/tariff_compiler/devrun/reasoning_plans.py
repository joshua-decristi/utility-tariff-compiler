"""The reasoning-effort comparison's constants, names and pre-stated rules.

GLM, DeepSeek and Qwen run the retry baseline (B1 and B2) with reasoning effort high and max_tokens 32768, everything
else unchanged, on the same dev tune instances and pages as each model's committed retry-baseline rows. Every rule
that decides the effort, the instances, the sizing, the sequence and the report is written here (``RULES``), into
each plan file before any call at effort high.

This module reads no answer key, page list or document.
"""

from __future__ import annotations

from typing import Any

from tariff_compiler.bench.plan import DEEPSEEK, GLM, MODEL_SETTINGS
from tariff_compiler.devrun.plan import FAILURE_RULE, QWEN, QWEN_SETTINGS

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
PROBE_DIR = "runs/reasoning-high-probes"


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
    "temperature 0, on its pinned endpoint, with reasoning {\"effort\": E} and max_tokens 32768; nothing else changes. "
    "Efforts rank: reasoning off < minimal < low < medium < high < xhigh < max. E is high when the model's listing "
    "names high among its supported efforts, or names no efforts (OpenRouter then sets the reasoning budget from the "
    "effort and max_tokens); otherwise E is the highest effort the listing names above the model's committed setting, "
    "and the model's rows say so; with none, the model is not run. The endpoint is never changed. A model is not run, "
    "and the owner is asked, when its pinned endpoint lists a prompt or completion price above the pinned price every "
    "reservation and list $ uses, does not list reasoning among its supported parameters, lists a maximum completion "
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
    "retry) and counted per row. 32768 is under every pinned endpoint's maximum completion (131,072 for GLM's "
    "relace/fp4 and Qwen's alibaba/us-east-1; 943,718 for DeepSeek's wafer/us), twice GLM's committed 16,384 and "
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

RULES: dict[str, str] = {
    "effort_rule": EFFORT_RULE,
    "max_tokens_rule": MAX_TOKENS_RULE,
    "population_rule": POPULATION_RULE,
    "representative_rule": REPRESENTATIVE_RULE,
    "sizing_rule": SIZING_RULE,
    "sequence_rule": SEQUENCE_RULE,
    "report_rule": REPORT_RULE,
    "failure_rule": FAILURE_RULE,
}
