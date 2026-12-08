"""The frontier-model comparison's plans: their constants, pre-stated rules and the probe plan.

Two frontier models run the retry baseline (B1 and B2) with the unchanged prompt and schema, under two retrieval
conditions: the existing retrieval (BM25 k = 5) and the oracle diagnostic's value pages (uses the answer key; not a
system). Every rule that decides settings, sizing, sequence and the report is written here, into each plan file,
before any frontier call (``RULES``). Each model's first call is a probe, one per settings variant, from the probe plan
(``build_probe_plan``, ``utc plan-frontier-probes``); ``utc probe --out`` writes each record at ``probe_file``.

This module reads neither the answer key nor the recall measure.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from tariff_compiler.devrun.plan import FAILURE_RULE
from tariff_compiler.llm import models

EXPERIMENT = "frontier_models"
SUB_BUDGET_USD = 3.00  # the owner's sub-budget for this work

SOL = "openai/gpt-6.2-sol"
GEMINI = "google/gemini-4-neon"
MODELS = (SOL, GEMINI)  # cheaper first
NAMES = {SOL: "GPT 6.2 Sol", GEMINI: "Gemini 4 Neon"}
SHORT = {SOL: "gpt", GEMINI: "gemini"}

# The temperature rule on the listing read 2026-12-07: Sol's supported parameters do not name temperature, Gemini's do.
TEMPERATURE: dict[str, float | None] = {SOL: None, GEMINI: 0.0}
# The settings rule's lowest effort: the first of minimal, low, medium, high, xhigh, max that the listing's
# supported_efforts names, ``low`` when it names none.
FORCED_EFFORT = {SOL: "low", GEMINI: "low"}
PRIMARY: dict[str, Any] = {"reasoning": {"enabled": False}, "max_tokens": 4096}
PRIMARY_8192: dict[str, Any] = {"reasoning": {"enabled": False}, "max_tokens": 8192}
PROBE_MAX_TOKENS = {"primary": 256, "fallback": 1024}

RUNNER_DEADLINE_S = 300.0  # OpenRouterClient's per-call deadline, which the runs keep
BATCH_LATENCY_LIMIT_S = 60.0  # one fifth of the runner's deadline
PROBE_ESTIMATE_SLACK = 32  # chat-template tokens a 29-byte probe prompt may carry over the estimate
MARGIN = 1.5
N_TARGET = 20
N_FLOOR = 10
N_ANECDOTAL_MIN = 5
N_MAX = 98  # 59 short and 39 long: the populations

LONG_POP = "prereg/oracle-value-pages-long-glm-plan.json"
SHORT_POP = "prereg/oracle-value-pages-short-deepseek-plan.json"
BM25_PLAN = "prereg/retrieval-default-plan.json"
PROBE_PLAN = "prereg/frontier-probe-plan.json"
PROBE_PLAN_NAME = "frontier-probes"

REPRESENTATIVE_NAMES = ("frontier-rep-bm25-gpt", "frontier-rep-bm25-gemini", "frontier-rep-oracle-gpt",
                        "frontier-rep-oracle-gemini")  # in sequence order
SUBSET_NAMES = ("frontier-bm25-gpt", "frontier-bm25-gemini", "frontier-oracle-gpt", "frontier-oracle-gemini")


def forced(model: str) -> dict[str, Any]:
    """The forced settings of a base model: its lowest reasoning effort, max_tokens 8192."""
    return {"reasoning": {"effort": FORCED_EFFORT[model]}, "max_tokens": 8192}


def plan_file(name: str) -> str:
    return f"prereg/{name}-plan.json"


def run_dir(name: str) -> str:
    return f"runs/{name}"


def probe_file(model: str, variant: str) -> str:
    return f"runs/frontier-probes/{model.replace('/', '-').replace(':', '-')}-{variant}.json"


def batch_id(model: str) -> str | None:
    """The model's ``:batch`` id when it is on the roster (the batch rule's first condition), else None."""
    b = model + ":batch"
    return b if b in models.ROSTER else None


def reasoning_mandatory(model: str) -> bool:
    """The roster's ``reasoning_mandatory`` (the listing's); False for a model not on the roster yet."""
    p = models.ROSTER.get(model)
    return p is not None and p.reasoning_mandatory


SETTINGS_RULE = (
    "Each frontier model runs the retry baseline (B1 and B2, one V0/V1 schema retry) with the unchanged prompt and "
    'schema. Primary settings: reasoning {"enabled": false}, max_tokens 4096. A model runs its forced settings, '
    'reasoning {"effort": the lowest effort its listing names}, max_tokens 8192, when its listing marks reasoning '
    "mandatory, or when its primary probe passes but reports reasoning tokens, or when its primary probe is refused "
    "with HTTP 400 or 422 or the client's reasoning_required; in the last two cases only after a probe with the forced "
    "settings passes. The lowest effort is the first of minimal, low, medium, high, xhigh, max that the listing's "
    "supported efforts name (never none), and low when it names none. A probe passes when it reports ok, or when its "
    "only problem is prompt_tokens_over_estimate by at most 32 tokens (chat-template tokens on a 29-byte prompt). A "
    "model with no passing probe is not run, and its rows say why. The probe sends no prompt schema, so it cannot show "
    "whether an endpoint rejects the unchanged schema: a model with any representative call that is still failed "
    "after the failure rule's one resume with HTTP 4xx other than 401, 402, 403, 404 and 429 is treated as that hard "
    "fail. HTTP 404 is OpenRouter's no-endpoint error (no endpoint or allowed provider can serve the pinned route): it "
    "is the failure rule's outage, resumed once, never a rejection. A rejected model is not run in the subset, its "
    "rows say why, the owner is asked, and the harness is not changed for it. HTTP 401, 402 or 403 on any "
    "representative call stops all paid work. Rows are labelled with their reasoning setting; a conclusion is about "
    "that setting, not the model's ceiling.")

TEMPERATURE_RULE = (
    "Temperature 0 for a model whose listing names temperature among its supported parameters; otherwise the request "
    "carries no temperature (the provider's default) and the model's rows say 'provider default temperature'.")

BATCH_RULE = (
    "A model's :batch variant (half price) is used only if the listing shows that id with an endpoint passing the "
    "endpoint rule (it is then on the roster) and its probe, at the settings the model runs, passes and answers within "
    "60 s, one fifth of the runner's 300 s deadline per call (a compile reply is longer than the probe's); the "
    "transport also fails any connect, read or write silent for 30 s. Otherwise the standard id runs. If any "
    "representative call on a :batch id fails with a transport error (an error starting 'transport:': "
    "DeadlineExceeded, ReadTimeout, ConnectTimeout, WriteTimeout, PoolTimeout or any other), the subset runs the "
    "standard id, with that model's measured $ re-priced at the standard id's list price.")

OUTPUT_CAP_RULE = (
    "A model with any representative call stopped at max_tokens (finish reason length), in either condition, runs the "
    "subset at max_tokens 8192, and its measured $ counts each such call's output at 8192 tokens. A model already at "
    "8192 keeps 8192 (no higher cap), and the plan says so.")

REPRESENTATIVE_RULE = (
    "In each length group's population (the oracle diagnostic's tune instances with at least one answer page: 59 "
    "short, 39 long), the instance whose document token count (approx_tokens) is closest to the population's median "
    "(the middle value, or the mean of the two middle values); ties go to the smallest sha256(label). Both run on "
    "every frontier model that passed its probe, in both conditions, in one plan per model and condition, before any "
    "subset plan is written.")

CONDITIONS_RULE = (
    "Existing retrieval: BM25 k = 5, the committed retrieval-default plan's pages and prompt (each instance's entry is "
    "that plan's). Oracle (uses the answer key; not a system): the instance's value pages from the oracle diagnostic's "
    'page lists, in the same page-numbered prompt; an oracle plan carries "oracle": true and runs only on the oracle '
    "path.")

SIZING_RULE = (
    "Measured cost. A job is one instance on one model under one condition. Its measured $ is the sum over its ok "
    "attempts of the larger of the charge and the list $ of the reported tokens at the model's price, plus, when the "
    "output-cap rule moves the model from 4096 to 8192 tokens, (8192 - completion tokens) at the output price for each "
    "attempt stopped at max_tokens. A job with a failed attempt is measured at its B2 worst case at the subset's "
    "settings. A job with a call refused by its own cap is measured at its ok attempts' $ plus its B2 worst case at "
    "the subset's settings, and such jobs are counted. Under the batch switch, ok attempts are re-priced at the "
    "standard id's list price and the worst case uses the standard id. A model with any representative attempt still "
    "failed with HTTP 4xx other than 401, 402, 403, 404 and 429 has no cells. A cell (model, condition) is the "
    "measured $ of its short and its long representative job. Available $ = $3.00 minus the probes' charges minus "
    "the representative spend: every ok attempt, cached ones included, at the larger of its charge and its list $, "
    "plus each job with a failed attempt at its B2 worst case at the representative settings. Sizing starts only if "
    "every representative attempt is ok, failed (after the failure rule's one resume) or refused by its own cap; no "
    "call failed with HTTP 401, 402 or 403; no live attempt has more prompt tokens than its estimate; no ok attempt "
    "was served by a provider other than the pinned one; and per model the charges are at most 1.01 times the list $. "
    "N is sized from measured cost (amendment 23). For a set of (model, condition) cells and N, ⌈0.6N⌉ short and "
    "⌊0.4N⌋ long instances cost Σ over the cells of 1.5 × (⌈0.6N⌉ × short job $ + ⌊0.4N⌋ × long job $), rounded to "
    "$0.000001; N(set) is the largest N from 1 to 98 whose cost is at most the available $ (0 if none). Sets, in the "
    "shrink order: every cell; without value pages on Gemini 4 Neon; without value pages on either model. The subset "
    "is the first set whose N is at least 20, at that N; else the last set at its N if at least 10; else N = 10 on GPT "
    "6.2 Sol (BM25) and the largest N from 5 to 98 on Gemini 4 Neon (BM25) that fits what is left, reported as "
    "anecdotal (Gemini 4 Neon not run if none fits); if GPT 6.2 Sol at N = 10 does not fit, no subset is run. A model "
    "that passed no probe, or that the endpoint-rejection sentence of the settings rule left out, has no cells; if "
    "only Gemini 4 Neon has cells, the fallback is its largest N from 5. Instances: the first ⌈0.6N⌉ short and ⌊0.4N⌋ "
    "long of the populations, each in sha256(label) order. Each plan's sized $ is its own cell's cost; its slice is "
    "the available $. Each call still reserves its worst case against the slice and the sub-budget, and the slice "
    "then keeps what the call was charged.")

SEQUENCE_RULE = (
    "Representative and subset plans each run in this order, those written: BM25 GPT 6.2 Sol, BM25 Gemini 4 Neon, "
    "value pages GPT 6.2 Sol, value pages Gemini 4 Neon; every representative plan before any subset plan. Each starts "
    "only if its worst case (representative) or the smaller of its sized $ and its unfinished jobs' worst case "
    "(subset) fits min(its slice, the frontier_models headroom) when it starts; otherwise it is refused, nothing is "
    "sent, and it and every later plan are reported as not run. A run whose marker is not completed is scored with "
    "--allow-incomplete. Only a slice or ledger refusal (a call refused by its slice or by the ledger, or a call not "
    "sent after one) ends the sequence: that run is a fair prefix in sha256(label) order, reported as partial and not "
    "resumed. A run left partial only by calls their own job's cap refused (each refused alone), or by calls still "
    "failed after the failure rule's resume, is reported as partial and lets the next plan run. A credit error or the "
    "ledger at its soft cap stops all paid work.")

REPORT_RULE = (
    "Dev tune counts with Wilson 95% intervals; no test. A sentence that one model is better than another is written "
    "only when their paired difference in final accuracy, on the instances both scored and sent, is at least 30 "
    "points: '<A> is better than <B> here: <a> against <b> correct of <n> paired dev instances, <d> points "
    "(exploratory, no test).' Otherwise: '<A> and <B>: <a> and <b> correct of <n>, <±d> points; under 30 points, no "
    "claim either way.' Sentences only for the all-instances group. Every row of a condition, frontier and small, is "
    "on the same instances: those every frontier model that ran in that condition scored and sent (a small model's "
    "row only where its committed runs cover them). A small model whose committed runs in a condition leave out a "
    "length group reads '—' for that group and for all instances, with the reason: the oracle diagnostic ran short "
    "documents with DeepSeek only, so GLM's value-pages rows for short and for all instances are '—'. A shared "
    "instance that a small model's run did not send, or that its run does not hold, is left out of that row and "
    "counted. A frontier model's other scored instances are counted and shown apart, never in the headline or a "
    "paired sentence. Every oracle row is labelled 'oracle (uses the answer key; not a system)'; every row names its "
    "reasoning setting and temperature. No holdout run.")

RULES: dict[str, str] = {
    "settings_rule": SETTINGS_RULE,
    "temperature_rule": TEMPERATURE_RULE,
    "batch_rule": BATCH_RULE,
    "output_cap_rule": OUTPUT_CAP_RULE,
    "conditions_rule": CONDITIONS_RULE,
    "representative_rule": REPRESENTATIVE_RULE,
    "sizing_rule": SIZING_RULE,
    "sequence_rule": SEQUENCE_RULE,
    "report_rule": REPORT_RULE,
    "failure_rule": FAILURE_RULE,
}


def _probe_entries(model: str, base: str) -> list[dict[str, Any]]:
    """``model`` is the base id or its ``:batch`` id; settings are the base model's."""
    common = {"model": model, "temperature": TEMPERATURE[base]}
    effort = {"effort": FORCED_EFFORT[base]}
    if reasoning_mandatory(base):
        return [common | {"variant": "primary", "reasoning": effort, "max_tokens": PROBE_MAX_TOKENS["fallback"],
                          "out": probe_file(model, "primary")}]
    return [common | {"variant": v, "reasoning": r, "max_tokens": PROBE_MAX_TOKENS[v], "out": probe_file(model, v)}
            for v, r in (("primary", {"enabled": False}), ("fallback", effort))]


def build_probe_plan(split_sha256: str) -> dict[str, Any]:
    """The probe plan: every rule, each base model's settings, and one probe entry per model id (standard, then its
    ``:batch`` id when on the roster) and variant, each with the record path ``utc probe --out`` writes."""
    settings = {m: {"primary": forced(m) if reasoning_mandatory(m) else PRIMARY, "fallback": forced(m),
                    "temperature": TEMPERATURE[m], "forced_effort": FORCED_EFFORT[m],
                    "reasoning_mandatory": reasoning_mandatory(m), "batch_id": batch_id(m)} for m in MODELS}
    probes = [e for m in MODELS for mid in (m, batch_id(m)) if mid is not None for e in _probe_entries(mid, m)]
    return {"plan": "the frontier models' probes: one small paid call per model and settings variant, before any "
                    "frontier run",
            "name": PROBE_PLAN_NAME, "experiment": EXPERIMENT, "split_sha256": split_sha256,
            "sub_budget_usd": SUB_BUDGET_USD, **RULES, "settings": settings, "probes": probes}


_OVER_ESTIMATE = re.compile(r"^prompt_tokens_over_estimate:(\d+)>(\d+)$")


def probe_passes(out: Mapping[str, Any]) -> bool:
    """The settings rule's pass: ok, or a single problem ``prompt_tokens_over_estimate`` by at most
    ``PROBE_ESTIMATE_SLACK`` tokens."""
    if out.get("ok"):
        return True
    problems = out.get("problems") or []
    m = _OVER_ESTIMATE.match(problems[0]) if len(problems) == 1 else None
    return m is not None and int(m[1]) - int(m[2]) <= PROBE_ESTIMATE_SLACK
