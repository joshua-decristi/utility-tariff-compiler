"""The frontier-model comparison's plans: their constants, pre-stated rules and the probe plan.

Two frontier models run the retry baseline (B1 and B2) with the unchanged prompt and schema, under two retrieval
conditions: the existing retrieval (BM25 k = 5) and the oracle diagnostic's value pages (uses the answer key; not a
system). Every rule that decides settings, sizing, sequence and the report is written here, into each plan file,
before any frontier call (``RULES``). Each model's first call is a probe, one per settings variant, from the probe plan
(``build_probe_plan``, ``utc plan-frontier-probes``); ``utc probe --out`` writes each record at ``probe_file``.
The settings rule on those records (``choose_models``) gives each model's id and settings for the representative
plans (``build_representative_plans``, ``utc plan-frontier-representative``): one model and one condition each, on
the short and the long instance nearest their population's median size. Their runs' call records, read in batch
(``measure``), give each model and condition's measured $ per short and long job, and the sizing rule (``size``) on
those and the money left chooses the subset plans' cells and N (``build_subset_plans``, ``utc plan-frontier-subset``).
``validate_frontier_plan`` re-derives what a plan may hold from the same committed files.

This module reads neither the answer key nor the recall measure: a value-pages plan copies the page lists the oracle
diagnostic's writer already wrote.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from tariff_compiler.compiler.baselines import BASELINES
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun.plan import FAILURE_RULE
from tariff_compiler.llm import models
from tariff_compiler.retrieval import oracle
from tariff_compiler.runs import lifecycle, preflight, records
from tariff_compiler.runs.preflight import RunRefused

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
    """The roster's ``reasoning_mandatory`` (the listing's). A model not on the roster is refused: its settings would
    otherwise be fixed without its listing."""
    p = models.ROSTER.get(model)
    if p is None:
        raise RunRefused(f"model_not_on_roster:{model}")
    return p.reasoning_mandatory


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


# --- the settings rule on the probe records ---------------------------------------------------------------------------

_FALLBACK_REFUSALS = ("call_failed:http_400", "call_failed:http_422", "reasoning_required")


@dataclass(frozen=True)
class Choice:
    """What the settings and batch rules give one base model. ``model_id`` is the id its runs send (the base id or
    its ``:batch`` id); ``variant`` is the probe variant whose settings it runs, None when the model is excluded, in
    which case ``excluded`` holds the probe problems that excluded it."""

    model_id: str
    base: str
    variant: str | None
    settings: dict[str, Any] | None
    temperature: float | None
    labels: dict[str, str]
    excluded: tuple[str, ...] = ()

    def entry(self) -> dict[str, Any]:
        """The model's entry in a plan's ``frontier.settings``."""
        return {"base": self.base, "variant": self.variant, **self.labels, "batch": self.model_id != self.base}


def base_of(model_id: str) -> str:
    return model_id.removesuffix(":batch")


def reasoning_label(settings: Mapping[str, Any]) -> str:
    r = settings.get("reasoning") or {}
    what = "reasoning off" if r.get("enabled") is False else f"reasoning effort {r.get('effort')}"
    return f"{what}, max_tokens {settings.get('max_tokens')}"


def temperature_label(temperature: float | None) -> str:
    return "provider default temperature" if temperature is None else f"temperature {temperature:g}"


def _reasoning_tokens(out: Mapping[str, Any]) -> int:
    return int(out.get("reasoning_tokens") or 0)


def _fallback_eligible(primary: Mapping[str, Any]) -> bool:
    if probe_passes(primary):
        return _reasoning_tokens(primary) > 0
    problems = primary.get("problems") or []
    return bool(problems) and all(p.startswith(_FALLBACK_REFUSALS) for p in problems)


def _batch_answers(out: Mapping[str, Any] | None) -> bool:
    """The batch rule's probe condition: the probe passes and answered within ``BATCH_LATENCY_LIMIT_S``."""
    latency = None if out is None else out.get("latency_s")
    return out is not None and probe_passes(out) and latency is not None and latency <= BATCH_LATENCY_LIMIT_S


def choose_models(probe_plan: Mapping[str, Any], probes: Mapping[str, Mapping[str, Any]]) -> dict[str, Choice]:
    """The settings, temperature and batch rules per base model (in ``MODELS`` order) on the probe records.
    ``probes``: probe-file path -> the record ``utc probe --out`` wrote (a probe not made has no key). Refuses
    ``probe_missing:<model>`` when a base model has no primary record, or no fallback record although its primary
    made the fallback eligible (the probe is still owed); ``no_frontier_model_passed`` when every model is excluded."""
    out: dict[str, Choice] = {}
    for m in MODELS:
        s = probe_plan["settings"][m]
        primary = probes.get(probe_file(m, "primary"))
        if primary is None:
            raise RunRefused(f"probe_missing:{m}")
        variant: str | None = None
        excluded = list(primary.get("problems") or [])
        if probe_passes(primary) and (s["reasoning_mandatory"] or _reasoning_tokens(primary) == 0):
            variant = "primary"
        elif not s["reasoning_mandatory"] and _fallback_eligible(primary):
            fallback = probes.get(probe_file(m, "fallback"))
            if fallback is None:
                raise RunRefused(f"probe_missing:{m}")
            if probe_passes(fallback):
                variant = "fallback"
            else:
                excluded += list(fallback.get("problems") or [])
        temperature = s["temperature"]
        if variant is None:
            out[m] = Choice(m, m, None, None, temperature, {"temperature_label": temperature_label(temperature)},
                            tuple(excluded) or ("no_passing_probe",))
            continue
        settings = dict(s[variant])
        b = s["batch_id"]
        model_id = b if b is not None and _batch_answers(probes.get(probe_file(b, variant))) else m
        labels = {"reasoning_label": reasoning_label(settings), "temperature_label": temperature_label(temperature)}
        out[m] = Choice(model_id, m, variant, settings, temperature, labels)
    if all(c.variant is None for c in out.values()):
        raise RunRefused("no_frontier_model_passed", {m: list(c.excluded) for m, c in out.items()})
    return out


def read_probes(root: Path, probe_plan: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The probe records on disk under ``root``, by the probe plan's ``out`` paths (a probe not made is absent)."""
    paths_ = [e["out"] for e in probe_plan["probes"]]
    return {p: json.loads((root / p).read_text()) for p in paths_ if (root / p).is_file()}


# --- the representative tariffs ---------------------------------------------------------------------------------------

CONDITIONS = {"bm25": "bm25_k5", "oracle": "value_pages"}  # name part -> condition


def representative_name(condition: str, model: str) -> str:
    part = next(k for k, v in CONDITIONS.items() if v == condition)
    return f"frontier-rep-{part}-{SHORT[model]}"


def representative(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """The representative rule on one population's instance entries: the one whose ``approx_tokens`` is closest to
    the median, ties to the smallest sha256(label)."""
    sizes = sorted(int(r["approx_tokens"]) for r in rows)
    mid = len(sizes) // 2
    median = Fraction(sizes[mid]) if len(sizes) % 2 else Fraction(sizes[mid - 1] + sizes[mid], 2)
    return min(rows, key=lambda r: (abs(int(r["approx_tokens"]) - median), plan_mod.sha_order(r["label"])))


def _median(rows: Sequence[Mapping[str, Any]]) -> float:
    return float(statistics.median(int(r["approx_tokens"]) for r in rows))


@dataclass(frozen=True)
class FrontierSources:
    """What the frontier plans are built from, all committed or pinned files under ``root``: the retrieval-default
    plan (BM25 k = 5), the two oracle population plans, their value pages merged (label -> pages, read through the
    files they pin), the probe plan and the probe records."""

    root: Path
    split_sha256: str
    bm25_plan: Mapping[str, Any]
    long_pop: Mapping[str, Any]
    short_pop: Mapping[str, Any]
    value_pages: Mapping[str, list[int]]
    probe_plan: Mapping[str, Any]
    probes: Mapping[str, Mapping[str, Any]]

    def population(self, group: str) -> list[dict[str, Any]]:
        return list((self.long_pop if group == "long" else self.short_pop)["instances"])

    def representatives(self) -> dict[str, Mapping[str, Any]]:
        """Per length group (short, then long), its representative instance's population entry."""
        return {g: representative(self.population(g)) for g in ("short", "long")}


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


def load_sources(root: Path, split_sha256: str) -> FrontierSources:
    """The sources under ``root``; refuses ``pages_sent_changed`` when a population plan's page-list file is not the
    one it pins."""
    long_pop, short_pop = _json(root / LONG_POP), _json(root / SHORT_POP)
    pages: dict[str, list[int]] = {}
    for pop in (long_pop, short_pop):
        lists = oracle.read_pages(pop, root)
        if lists is None:
            raise RunRefused("pages_sent_changed", pop.get("name"))
        pages |= lists
    probe_plan = _json(root / PROBE_PLAN)
    return FrontierSources(root, split_sha256, _json(root / BM25_PLAN), long_pop, short_pop, pages, probe_plan,
                           read_probes(root, probe_plan))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _representative_block(src: FrontierSources) -> dict[str, Any]:
    reps = src.representatives()
    return {g: {"label": r["label"], "approx_tokens": r["approx_tokens"],
                "median_approx_tokens": _median(src.population(g)), "population_n": len(src.population(g))}
            for g, r in reps.items()}


def _common(src: FrontierSources) -> dict[str, Any]:
    base = src.bm25_plan
    return {"experiment": EXPERIMENT, "split_sha256": src.split_sha256, "baselines": list(BASELINES),
            "max_schema_retries": plan_mod.MAX_SCHEMA_RETRIES, "samples": 1, "order": "sha256(label)",
            "prompt": dict(base["prompt"]), "versions": dict(base["versions"]), "v5_source": dict(base["v5_source"]),
            "sub_budget_usd": SUB_BUDGET_USD, **RULES, "cached_jobs_free": True, "run_once": True,
            "shrink_order": []}


def _entries(src: FrontierSources, condition: str, labels: Sequence[str]) -> list[dict[str, Any]]:
    """The labels' instance entries in sha256(label) order: the retrieval-default plan's (BM25) or the population
    plans' (value pages)."""
    pool = src.bm25_plan["instances"] if condition == "bm25_k5" else src.population("short") + src.population("long")
    by = {i["label"]: i for i in pool}
    return [copy.deepcopy(by[lab]) for lab in sorted(labels, key=plan_mod.sha_order)]


def _plan(src: FrontierSources, name: str, choice: Choice, labels: Sequence[str],
          frontier: dict[str, Any]) -> tuple[dict[str, Any], dict[str, list[int]] | None]:
    """One frontier plan (one model, the condition its ``frontier`` block names) and, for value pages, its page
    lists."""
    assert choice.settings is not None, "an excluded model gets no plan"
    condition = frontier["condition"]
    instances = _entries(src, condition, labels)
    models_ = {choice.model_id: dict(choice.settings)}
    given = "BM25 k = 5 pages" if condition == "bm25_k5" else f"the answer key's value pages; {preflight.ORACLE_LABEL}"
    plan: dict[str, Any] = {"plan": f"{NAMES[choice.base]}: the retry baseline (B1 and B2) with {given}",
                            "name": name, "run_dir": run_dir(name), **_common(src)}
    lists = None
    if condition == "bm25_k5":
        plan["retrieval"] = copy.deepcopy(src.bm25_plan["retrieval"])
    else:
        lists = {i["label"]: list(src.value_pages[i["label"]]) for i in instances}
        plan |= {"oracle": True, "oracle_label": preflight.ORACLE_LABEL, "condition": condition,
                 "pages_file": oracle.pages_file(name), "pages_sha256": oracle.sha256_text(oracle.pages_text(lists)),
                 "pages_sent_total": sum(len(p) for p in lists.values())}
    worst = plan_mod.worst_by_model(instances, [choice.model_id], models_,
                                    plan["prompt"]["retry_overhead_tokens_est"])
    plan |= {"instances": instances,
             "calls_per_instance": [{"model": choice.model_id, "sample_index": 0, "temperature": choice.temperature}],
             "models": models_, "worst_case_usd": worst, "slice_usd": plan_mod.ceil_cents(worst["total"]),
             "frontier": frontier}
    plan["per_instance_cap_usd"] = oracle.cap_of(oracle.job_worsts(plan))
    return plan, lists


def _settings_block(choices: Mapping[str, Choice]) -> dict[str, Any]:
    """The included models' settings entries and the models the probes excluded, as a plan's ``frontier`` holds
    them."""
    return {"settings": {c.model_id: c.entry() for c in choices.values() if c.variant is not None},
            "excluded": {m: list(c.excluded) for m, c in choices.items() if c.variant is None}}


def _representative_frontier(src: FrontierSources, choices: Mapping[str, Choice]) -> dict[str, Any]:
    """The ``frontier`` block every representative plan shares (its condition is added per plan)."""
    return {"step": "representative", "probe_plan_sha256": _sha256_file(src.root / PROBE_PLAN),
            **_settings_block(choices), "representative": _representative_block(src)}


def build_representative_plans(src: FrontierSources
                               ) -> dict[str, tuple[dict[str, Any], dict[str, list[int]] | None]]:
    """One plan per included model and condition, in sequence order, by name, each with its page lists (value
    pages) or None (BM25). Refuses as ``choose_models`` does."""
    choices = choose_models(src.probe_plan, src.probes)
    shared = _representative_frontier(src, choices)
    labels = [r["label"] for r in src.representatives().values()]
    out = {}
    for condition in CONDITIONS.values():
        for m in MODELS:
            if choices[m].variant is not None:
                name = representative_name(condition, m)
                out[name] = _plan(src, name, choices[m], labels, {"condition": condition} | copy.deepcopy(shared))
    return out


# --- measured cost, sizing and the subset -----------------------------------------------------------------------------

GROUPS = ("short", "long")
CELL_ORDER = tuple((m, c) for c in CONDITIONS.values() for m in MODELS)  # the sequence order
# The shrink order's removals, each applied to the set before it: value pages on Gemini, then on either model.
SHRINK_DROPS = (((GEMINI, "value_pages"),), ((GEMINI, "value_pages"), (SOL, "value_pages")))
_UNAUTHORIZED = ("http_401", "http_402", "http_403")
_NOT_REJECTIONS = (*_UNAUTHORIZED, "http_404", "http_429")  # HTTP 4xx a model is not rejected for
_CAP_REFUSAL = "InstanceCapExceeded"

Cells = Mapping[tuple[str, str], tuple[float, float]]  # (base model, condition) -> (short job $, long job $)


def subset_name(condition: str, model: str) -> str:
    return representative_name(condition, model).replace("frontier-rep-", "frontier-", 1)


def n_split(n: int) -> tuple[int, int]:
    """⌈0.6N⌉ short and ⌊0.4N⌋ long instances."""
    return (3 * n + 4) // 5, (2 * n) // 5


def _cost(cells: Cells, keys: Sequence[tuple[str, str]], n: int) -> float:
    ns, nl = n_split(n)
    return round(sum(MARGIN * (ns * cells[k][0] + nl * cells[k][1]) for k in keys), 6)


def _largest_n(cells: Cells, keys: Sequence[tuple[str, str]], available: float, start: int = 1) -> int:
    return max((n for n in range(start, N_MAX + 1) if _cost(cells, keys, n) <= available), default=0)


def size(cells: Cells, available_usd: float) -> dict[str, Any]:
    """The sizing rule on the cells: every set in the shrink order with its N, the chosen cells with their N
    (``chosen``: base -> condition -> N), whether the subset is the anecdotal fallback, each chosen cell's sized $
    and the plans in sequence order with their sized $. Refuses ``subset_unaffordable`` when GPT 6.2 Sol at N = 10
    does not fit (or, with only Gemini 4 Neon's cells, no N from 5 does), and ``no_frontier_model_passed`` when no
    model has cells."""
    keys = [k for k in CELL_ORDER if k in cells]
    if not keys:
        raise RunRefused("no_frontier_model_passed", "no model has cells")
    sets: list[tuple[list[tuple[str, str]], list[tuple[str, str]], int]] = [([], keys, _largest_n(cells, keys,
                                                                                                    available_usd))]
    for removal in SHRINK_DROPS:
        drops = [k for k in removal if k in cells]
        kept = [k for k in keys if k not in drops]
        if kept and all(kept != s[1] for s in sets):
            sets.append((drops, kept, _largest_n(cells, kept, available_usd)))
    chosen: dict[tuple[str, str], int] = {}
    anecdotal = False
    pick = next((s for s in sets if s[2] >= N_TARGET), sets[-1] if sets[-1][2] >= N_FLOOR else None)
    if pick is not None:
        chosen = dict.fromkeys(pick[1], pick[2])
    else:
        anecdotal, left = True, available_usd
        sol, gemini = (SOL, "bm25_k5"), (GEMINI, "bm25_k5")
        if sol in cells:
            cost = _cost(cells, [sol], N_FLOOR)
            if cost > available_usd:
                raise RunRefused("subset_unaffordable", {"sol_n10_usd": cost, "available_usd": available_usd})
            chosen[sol], left = N_FLOOR, round(available_usd - cost, 6)
        if gemini in cells and (n := _largest_n(cells, [gemini], left, N_ANECDOTAL_MIN)):
            chosen[gemini] = n
        if not chosen:
            raise RunRefused("subset_unaffordable", {"available_usd": available_usd})
    sized = {k: _cost(cells, [k], n) for k, n in chosen.items()}
    nested: dict[str, dict[str, Any]] = {}
    sized_nested: dict[str, dict[str, float]] = {}
    for (m, c), n in chosen.items():
        nested.setdefault(m, {})[c] = n
        sized_nested.setdefault(m, {})[c] = sized[(m, c)]
    return {"sets": [{"drops": [list(k) for k in d], "n": n} for d, _, n in sets], "chosen": nested,
            "anecdotal": anecdotal, "sized_usd": sized_nested,
            "sequence": [{"name": subset_name(c, m), "sized_usd": sized[(m, c)]} for m, c in CELL_ORDER
                         if (m, c) in chosen]}


def cells_of_json(cells: Mapping[str, Mapping[str, Mapping[str, float]]]) -> dict[tuple[str, str], tuple[float, float]]:
    """A plan's ``sizing.cells`` (base -> condition -> short_usd, long_usd) as ``size`` takes them."""
    return {(m, c): (v["short_usd"], v["long_usd"]) for m, by in cells.items() for c, v in by.items()}


def subset_labels(src: FrontierSources, n: int) -> list[str]:
    """The first ⌈0.6N⌉ short and ⌊0.4N⌋ long population labels, each group in sha256(label) order, merged in
    sha256(label) order."""
    picked = [lab for g, k in zip(GROUPS, n_split(n), strict=True)
              for lab in sorted((i["label"] for i in src.population(g)), key=plan_mod.sha_order)[:k]]
    return sorted(picked, key=plan_mod.sha_order)


def subset_choice(choice: Choice, output_cap: str, batch_switched: bool) -> Choice:
    """A model's representative choice after the output-cap rule (``fired``: max_tokens 8192) and the batch switch
    (the standard id)."""
    if choice.settings is None:
        return choice
    settings = dict(choice.settings)
    if output_cap == "fired":
        settings["max_tokens"] = PRIMARY_8192["max_tokens"]
    labels = {"reasoning_label": reasoning_label(settings), "temperature_label": choice.labels["temperature_label"]}
    return Choice(choice.base if batch_switched else choice.model_id, choice.base, choice.variant, settings,
                  choice.temperature, labels)


def _list_usd(attempt: Mapping[str, Any], price: models.ModelPrice) -> float:
    return price.usage_usd(attempt.get("prompt_tokens") or 0, attempt.get("completion_tokens") or 0)


def _ok_usd(attempt: Mapping[str, Any], price: models.ModelPrice, *, charged: bool) -> float:
    listed = _list_usd(attempt, price)
    return max(float(attempt.get("charged_usd") or 0.0), listed) if charged else listed


def _status(record: Mapping[str, Any], status: str) -> list[Mapping[str, Any]]:
    return [a for a in record["attempts"] if a.get("status") == status]


def _cap_refused(record: Mapping[str, Any]) -> bool:
    return any(str(a.get("error", "")).startswith(_CAP_REFUSAL) for a in _status(record, "refused"))


def job_usd(record: Mapping[str, Any], plan: Mapping[str, Any], price: models.ModelPrice, *, cap_rule: bool,
            failed_worst: float) -> float:
    """The measured $ of one representative job (its call record), priced at ``price``: the record's own model's
    (each ok attempt at the larger of its charge and its list $) or, under the batch switch, the standard id's (list
    $ only). ``cap_rule``: the output-cap rule fired for the model, which moves it to 8192 tokens when ``plan`` ran it
    at 4096. ``failed_worst``: the job's B2 worst case at the subset's settings, the whole job's $ when an attempt
    failed and the margin for the call its own cap refused."""
    if _status(record, "failed"):
        return failed_worst
    oks = _status(record, "ok")
    total = sum(_ok_usd(a, price, charged=price.model == record["model"]) for a in oks)
    if cap_rule and plan["models"][record["model"]]["max_tokens"] == PRIMARY["max_tokens"]:
        out = PRIMARY_8192["max_tokens"]
        total += sum((out - a.get("completion_tokens", 0)) * price.usd_per_m_out / 1e6
                     for a in oks if a.get("finish_reason") == "length")
    if _cap_refused(record):
        total += failed_worst
    return round(total, 9)


def _b2_worst(model: str, inst: Mapping[str, Any], plan: Mapping[str, Any], max_tokens: int) -> float:
    return plan_mod.call_worst_usd(model, inst["prompt_tokens_est"], plan["prompt"]["retry_overhead_tokens_est"],
                                   plan_mod.MAX_SCHEMA_RETRIES, max_tokens)


@dataclass(frozen=True)
class Job:
    """One representative job: its plan's name and plan, its instance entry and its call record."""

    name: str
    plan: Mapping[str, Any]
    inst: Mapping[str, Any]
    record: Mapping[str, Any]


@dataclass(frozen=True)
class Measured:
    """What the representative runs give the sizing rule. ``choices``: each base model's settings for the subset
    (after the output-cap rule and the batch switch); ``cells`` hold only the models with cells."""

    cells: dict[tuple[str, str], tuple[float, float]]
    probe_spend_usd: float
    representative_spend_usd: float
    available_usd: float
    output_cap_rule: dict[str, str]
    batch_switched: dict[str, bool]
    excluded_after_representative: dict[str, list[str]]
    cap_refused_jobs: int
    choices: dict[str, Choice]
    representative_plans: dict[str, str]
    representative_runs: dict[str, dict[str, Any]]


def probe_spend(root: Path) -> float:
    """The probe records' charges (``runs/frontier-probes/``, failed ones included; null counts 0)."""
    return sum(float(json.loads(p.read_text()).get("charged_usd") or 0.0)
               for p in sorted((root / "runs/frontier-probes").rglob("*.json")))


def _jobs(src: FrontierSources, choices: Mapping[str, Choice]) -> tuple[list[Job], dict[str, str],
                                                                         dict[str, dict[str, Any]]]:
    """Every representative job with its record, the plans' sha256 and the runs' markers; refuses
    ``representative_plans_missing``, ``representative_run_missing`` and (a job with no record)
    ``representative_run_incomplete``."""
    names = [representative_name(c, m) for c in CONDITIONS.values() for m in MODELS if choices[m].variant is not None]
    missing = [n for n in names if not (src.root / plan_file(n)).is_file()]
    if missing:
        raise RunRefused("representative_plans_missing", missing)
    jobs, shas, runs = [], {}, {}
    for name in names:
        path = src.root / plan_file(name)
        plan = _json(path)
        shas[name] = _sha256_file(path)
        marker = lifecycle.read_marker(src.root / plan["run_dir"])
        if marker is None:
            raise RunRefused("representative_run_missing", name)
        runs[name] = {"status": marker.get("status"), "plan_sha256": marker.get("plan_sha256")}
        recs = {(r["label"], r["model"]): r for r in records.load(src.root / plan["run_dir"])}
        for inst in plan["instances"]:
            for call in plan["calls_per_instance"]:
                rec = recs.get((inst["label"], call["model"]))
                if rec is None:
                    raise RunRefused("representative_run_incomplete", {"plan": name, "job_without_record": True})
                jobs.append(Job(name, plan, inst, rec))
    return jobs, shas, runs


def _check(jobs: Sequence[Job]) -> None:
    """The checks before sizing, in the sizing rule's order."""
    attempts = [(j, a) for j in jobs for a in j.record["attempts"]]
    for j, a in attempts:
        if a.get("status") == "not_sent" or (a.get("status") == "refused"
                                             and not str(a.get("error", "")).startswith(_CAP_REFUSAL)):
            raise RunRefused("representative_run_incomplete", {"plan": j.name, "status": a.get("status")})
    for j, a in attempts:
        if a.get("status") == "failed" and str(a.get("error", "")).startswith(_UNAUTHORIZED):
            raise RunRefused("representative_call_unauthorized", {"plan": j.name, "error": a["error"][:8]})
    live = [(j, a) for j, a in attempts if a.get("status") == "ok" and not a.get("cached")]
    if any(a.get("prompt_tokens", 0) > a.get("prompt_tokens_est", 0) for _, a in live):
        raise RunRefused("prompt_tokens_over_estimate")
    for j, a in attempts:
        served = a.get("served_by")
        pinned = models.price_for(j.record["model"]).provider_name
        if a.get("status") == "ok" and served is not None and served.strip().lower() != pinned.lower():
            raise RunRefused("route_changed", {"plan": j.name, "served_by": served})
    by_model: dict[str, list[float]] = {}
    for j, a in live:
        t = by_model.setdefault(j.record["model"], [0.0, 0.0])
        t[0] += float(a.get("charged_usd") or 0.0)
        t[1] += _list_usd(a, models.price_for(j.record["model"]))
    over = sorted(m for m, (charged, listed) in by_model.items() if charged > 1.01 * listed)
    if over:
        raise RunRefused("charged_over_list_price", over)


def _rejections(jobs: Sequence[Job]) -> list[str]:
    codes = {f"endpoint_rejected_request:{a['error'].split(':')[0]}" for j in jobs for a in _status(j.record, "failed")
             if str(a.get("error", "")).startswith("http_4") and not a["error"].startswith(_NOT_REJECTIONS)}
    return sorted(codes)


def measure(src: FrontierSources) -> Measured:
    """The representative runs measured for the sizing rule (call records read in batch; nothing per item is
    returned): the checks before sizing, each included model's output-cap and batch-switch outcome, the models
    the endpoint-rejection sentence leaves out, the cells, the spend and the available $. Refuses as ``choose_models``
    does, then with the codes of ``_jobs`` and ``_check``; ``representative_plans_missing`` first when no
    representative plan is written."""
    if not any((src.root / plan_file(n)).is_file() for n in REPRESENTATIVE_NAMES):
        raise RunRefused("representative_plans_missing")
    choices = choose_models(src.probe_plan, src.probes)
    jobs, shas, runs = _jobs(src, choices)
    _check(jobs)
    included = [m for m in MODELS if choices[m].variant is not None]
    by_base = {m: [j for j in jobs if base_of(j.record["model"]) == m] for m in included}
    spend = 0.0
    for j in jobs:
        price = models.price_for(j.record["model"])
        spend += sum(_ok_usd(a, price, charged=True) for a in _status(j.record, "ok"))
        if _status(j.record, "failed"):
            spend += _b2_worst(j.record["model"], j.inst, j.plan, j.plan["models"][j.record["model"]]["max_tokens"])
    cap_rule, switched, excluded, subset_choices = {}, {}, {}, dict(choices)
    cells: dict[tuple[str, str], tuple[float, float]] = {}
    for m in included:
        c = choices[m]
        assert c.settings is not None
        attempts = [a for j in by_base[m] for a in j.record["attempts"]]
        if not any(a.get("finish_reason") == "length" for a in attempts):
            cap_rule[m] = "not_fired"
        else:
            cap_rule[m] = "fired" if c.settings["max_tokens"] == PRIMARY["max_tokens"] else "fired_already_8192"
        switched[m] = c.model_id != m and any(str(a.get("error", "")).startswith("transport:")
                                              for a in attempts if a.get("status") == "failed")
        sc = subset_choices[m] = subset_choice(c, cap_rule[m], switched[m])
        assert sc.settings is not None
        if codes := _rejections(by_base[m]):
            excluded[m] = codes
            continue
        price = models.price_for(sc.model_id)
        for cond in CONDITIONS.values():
            per_group = {preflight.group_of(j.inst): job_usd(
                j.record, j.plan, price, cap_rule=cap_rule[m] == "fired",
                failed_worst=_b2_worst(sc.model_id, j.inst, j.plan, sc.settings["max_tokens"]))
                for j in by_base[m] if j.plan["frontier"]["condition"] == cond}
            cells[(m, cond)] = (per_group["short"], per_group["long"])
    probes = round(probe_spend(src.root), 9)
    rep = round(spend, 9)
    return Measured(cells, probes, rep, round(SUB_BUDGET_USD - probes - rep, 6), cap_rule, switched, excluded,
                    sum(_cap_refused(j.record) for j in jobs), subset_choices, shas, runs)


def _sizing_block(measured: Measured, sized: Mapping[str, Any]) -> dict[str, Any]:
    cells: dict[str, dict[str, Any]] = {}
    for (m, c), (short, long_) in measured.cells.items():
        cells.setdefault(m, {})[c] = {"short_usd": short, "long_usd": long_}
    return {"available_usd": measured.available_usd, "probe_spend_usd": measured.probe_spend_usd,
            "representative_spend_usd": measured.representative_spend_usd, "margin": MARGIN, "cells": cells,
            "excluded_after_representative": measured.excluded_after_representative,
            "cap_refused_jobs": measured.cap_refused_jobs, "output_cap_rule": measured.output_cap_rule,
            "batch_switched": measured.batch_switched, "sets": sized["sets"], "chosen": sized["chosen"],
            "anecdotal": sized["anecdotal"], "sequence": sized["sequence"]}


def build_subset_plans(src: FrontierSources, measured: Measured
                       ) -> dict[str, tuple[dict[str, Any], dict[str, list[int]] | None]]:
    """One plan per chosen cell, in sequence order, by name, each with its page lists (value pages) or None (BM25):
    the cell's N instances at the model's subset settings, its sized $ and, as its slice, the available $. Refuses as
    ``size`` does."""
    sized = size(measured.cells, measured.available_usd)
    block = _sizing_block(measured, sized)
    shared = {"probe_plan_sha256": _sha256_file(src.root / PROBE_PLAN), **_settings_block(measured.choices),
              "representative_plans": measured.representative_plans,
              "representative_runs": measured.representative_runs}
    out = {}
    for m, cond in CELL_ORDER:
        n = sized["chosen"].get(m, {}).get(cond)
        if n:
            name = subset_name(cond, m)
            frontier = {"step": "subset", "condition": cond} | copy.deepcopy(shared)
            plan, lists = _plan(src, name, measured.choices[m], subset_labels(src, n), frontier)
            plan["slice_usd"] = measured.available_usd
            plan["sizing"] = copy.deepcopy(block) | {"sized_usd": sized["sized_usd"][m][cond]}
            out[name] = (plan, lists)
    return out


# --- the validator ----------------------------------------------------------------------------------------------------

RUN_DIRS = frozenset(run_dir(n) for n in (*REPRESENTATIVE_NAMES, *SUBSET_NAMES))


def _settings_ok(model: str, settings: dict[str, Any]) -> list[str]:
    base = base_of(model)
    if base not in MODELS:
        return [f"model_not_frontier:{model}"]
    return [] if settings in (PRIMARY, PRIMARY_8192, forced(base)) else [f"model_settings_not_frontier:{model}"]


def _temperature_of(model: str) -> float | None:
    return TEMPERATURE.get(base_of(model), 0.0)


def _name_parts(name: str) -> tuple[str, str, str] | None:
    """(step, condition, base model) of a frontier plan name, None for any other name."""
    for step, names in (("representative", REPRESENTATIVE_NAMES), ("subset", SUBSET_NAMES)):
        if name in names:
            *_, part, key = name.split("-")
            return step, CONDITIONS[part], next(m for m, k in SHORT.items() if k == key)
    return None


def _cap_problem(plan: Mapping[str, Any]) -> bool:
    try:
        worsts = oracle.job_worsts(plan)
    except (KeyError, ValueError, TypeError, models.ModelNotAllowed):
        return True
    return not worsts or plan.get("per_instance_cap_usd") != oracle.cap_of(worsts)


def _step_problem(plan: Mapping[str, Any], parts: tuple[str, str, str] | None) -> bool:
    f = plan.get("frontier")
    calls = plan.get("calls_per_instance") or []
    if parts is None or not isinstance(f, Mapping) or len(calls) != 1:
        return True
    step, condition, base = parts
    model = calls[0].get("model")
    return (f.get("step"), f.get("condition"), plan.get("run_dir"), base_of(str(model)), list(plan.get("models") or [])
            ) != (step, condition, run_dir(str(plan.get("name"))), base, [model])


def _instance_problems(plan: Mapping[str, Any], src: FrontierSources, condition: str) -> list[str]:
    problems = []
    instances = plan.get("instances", [])
    if condition == "bm25_k5":
        if "oracle" in plan:
            problems.append("oracle_flag_mismatch")
        if plan.get("retrieval") != src.bm25_plan.get("retrieval"):
            problems.append("retrieval_settings_changed")
        expected = {i["label"]: i for i in src.bm25_plan["instances"]}
    else:
        if plan.get("oracle") is not True or plan.get("oracle_label") != preflight.ORACLE_LABEL:
            problems.append("oracle_flag_mismatch")
        expected = {i["label"]: i for i in src.population("short") + src.population("long")}
    if any(expected.get(i.get("label")) != i for i in instances):
        problems.append("instance_entry_changed")
    if condition == "value_pages":
        if any("pages_sent" in i for i in instances):
            problems.append("pages_sent_in_plan")
        pages = oracle.pages_problems(plan, src.root)
        lists = oracle.read_pages(plan, src.root)
        if not pages and any(lists[lab] != src.value_pages.get(lab) for lab in lists or {}):
            pages = ["pages_sent_changed"]  # re-pinned pages that are not the oracle diagnostic's
        problems += pages
    groups = {g: {i["label"] for i in src.population(g)} for g in ("short", "long")}
    if any(i.get("label") not in groups[preflight.group_of(i)] for i in instances):
        problems.append("instance_not_in_population")
    return problems


def _settings_problem(plan: Mapping[str, Any], src: FrontierSources) -> bool:
    """The plan's model id, settings and ``frontier`` settings and exclusions are not what the settings and batch
    rules give on the probe records (or the rules give nothing: a probe record missing or no model passed); for a
    subset plan, after the output-cap rule and the batch switch its ``sizing`` records."""
    try:
        choices = choose_models(src.probe_plan, src.probes)
    except RunRefused:
        return True
    f = plan.get("frontier") or {}
    if f.get("step") == "subset":
        sizing = plan.get("sizing") or {}
        caps, switched = sizing.get("output_cap_rule") or {}, sizing.get("batch_switched") or {}
        choices = {m: subset_choice(c, caps.get(m, "not_fired"), switched.get(m) is True)
                   for m, c in choices.items()}
    calls = plan.get("calls_per_instance") or []
    model = calls[0].get("model") if calls else None
    choice = choices.get(base_of(str(model)))
    shared = _settings_block(choices)
    return (choice is None or choice.variant is None or model != choice.model_id
            or plan.get("models") != {choice.model_id: choice.settings}
            or (f.get("settings"), f.get("excluded")) != (shared["settings"], shared["excluded"]))


def _representative_problems(plan: Mapping[str, Any], src: FrontierSources) -> list[str]:
    reps = [r["label"] for r in src.representatives().values()]
    f = plan.get("frontier") if isinstance(plan.get("frontier"), Mapping) else {}
    if sorted(i.get("label") for i in plan.get("instances", [])) != sorted(reps) \
            or f.get("representative") != _representative_block(src):
        return ["not_the_representative_instances"]
    return []


def _subset_problems(plan: Mapping[str, Any], src: FrontierSources, condition: str, base: str) -> list[str]:
    """The sizing rule re-run on the plan's own cells and available $, and the instances it gives this cell."""
    sizing = plan.get("sizing") or {}
    try:
        sized = size(cells_of_json(sizing.get("cells") or {}), sizing["available_usd"])
    except (RunRefused, KeyError, TypeError, AttributeError):
        return ["sizing_mismatch"]
    n = sized["chosen"].get(base, {}).get(condition)
    problems = []
    if n is None or any(sizing.get(k) != sized[k] for k in ("sets", "chosen", "anecdotal", "sequence")) \
            or sizing.get("sized_usd") != sized["sized_usd"][base][condition]:
        problems.append("sizing_mismatch")
    if n is not None and [i.get("label") for i in plan.get("instances", [])] != subset_labels(src, n):
        problems.append("instances_not_the_rule's")
    slice_usd = plan.get("slice_usd", 0)
    if not sizing.get("sized_usd", 0) <= slice_usd <= sizing["available_usd"]:
        problems.append("sized_over_slice")
    return problems


def validate_frontier_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    """Problems that make a frontier plan unrunnable (codes only): the shared single-call rules on this sub-budget
    (frontier models at their pre-stated settings and temperatures, the frontier run directories); the ``frontier``
    block's step, condition, run directory and single model; the probe plan it was written from and the settings the
    probe records give; the pre-stated rules and the per-instance cap; each condition's own entries and pages; every
    instance in its length group's population; for a representative plan, the representative instances; for a subset
    plan, the sizing rule on its own cells and available $, the instances its N gives and its sized $ within its
    slice within the available $."""
    parts = _name_parts(str(plan.get("name")))
    representative_step = parts is not None and parts[0] == "representative"
    problems = plan_mod.single_call_problems(
        plan, root, split_sha256, experiment=EXPERIMENT, settings_ok=_settings_ok, limit_usd=SUB_BUDGET_USD,
        run_dir_ok=RUN_DIRS.__contains__, temperature_of=_temperature_of, worst_fits_slice=representative_step)
    if _step_problem(plan, parts):
        problems.append("step_changed")
    try:
        src = load_sources(root, split_sha256)
    except RunRefused:
        return [*problems, "pages_sent_changed"]
    f = plan.get("frontier") if isinstance(plan.get("frontier"), Mapping) else {}
    if f.get("probe_plan_sha256") != _sha256_file(root / PROBE_PLAN):
        problems.append("probe_plan_changed")
    if _settings_problem(plan, src):
        problems.append("settings_not_the_rule's")
    if any(plan.get(k) != v for k, v in RULES.items()) or plan.get("cached_jobs_free") is not True \
            or plan.get("shrink_order") != []:
        problems.append("rules_changed")
    if _cap_problem(plan):
        problems.append("per_instance_cap_mismatch")
    if parts is not None:
        problems += _instance_problems(plan, src, parts[1])
        problems += (_representative_problems(plan, src) if representative_step
                     else _subset_problems(plan, src, parts[1], parts[2]))
    return problems
