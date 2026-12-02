"""The M3 dev-run plan (hillclimb §2.2: "B1 and B2 for both models"; spec §13.2), written once to
``prereg/m3-dev-plan.json`` before the run and committed.

Selection is mechanical and uses no model output (R5): every dev GT-R instance (status ``gtr``, dev in
``split.json``) whose document is at most ``DOC_TOKEN_LIMIT`` tokens (the instance table's bytes/4 count; the same
20k limit the P0.5 spike and spec §14.3(5) use for dev documents) and that passes the runner's dev check (label,
utility and every utility citing the document are dev), in label order. Instances over the limit are counted.

Calls: each model once per instance (sample 0, temperature 0.0), with the per-model reasoning and ``max_tokens`` of
prereg/AMENDMENTS.md amendment 1 (``bench/plan.MODEL_SETTINGS``). B2 adds at most ``MAX_SCHEMA_RETRIES`` retries.
Every call is charged to experiment ``dev_runs`` and to a run slice of ``SLICE_USD``.

Worst case, in the client's estimator units (UTF-8 bytes / 2 + 16 per message): a first prompt is the document
(2 x the table's bytes/4 tokens) plus the measured prompt overhead for the instance's descriptor and page count; a
retry prompt adds the previous reply (at most ``max_tokens`` tokens, counted at ``REPLY_EST_PER_TOKEN`` estimator
tokens each, i.e. 4 bytes per token) and the retry template. Each call reserves ``max_tokens`` at the output price.
The runner re-checks the real prompts before the run and holds every call's worst case against the slice.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tariff_compiler import paths, viewer
from tariff_compiler.bench.plan import DEEPSEEK, GLM, MODEL_SETTINGS
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.engine.contract import SCORING_VERSION
from tariff_compiler.engine.engine import ENGINE_VERSION
from tariff_compiler.ir.importer import IMPORTER_VERSION
from tariff_compiler.ir.model import IR_VERSION
from tariff_compiler.llm.client import disables_reasoning
from tariff_compiler.llm.models import ModelNotAllowed, price_for
from tariff_compiler.spike.run import check_dev

EXPERIMENT = "dev_runs"
SUB_BUDGET_USD = 3.25  # hillclimb §2.1(3)
SLICE_USD = 1.00  # this run's share of dev_runs (hillclimb M3 scope: worst case <= $1.00)
DOC_TOKEN_LIMIT = 20_000
MAX_SCHEMA_RETRIES = 1
REPLY_EST_PER_TOKEN = 2
PROMPT_PATH = "prereg/m3-ir-prompt.md"
PLAN_PATH = paths.ROOT / "prereg" / "m3-dev-plan.json"
CALLS = (
    {"model": GLM, "sample_index": 0, "temperature": 0.0},
    {"model": DEEPSEEK, "sample_index": 0, "temperature": 0.0},
)
BASELINES = ("B1", "B2")


def select(rows: list[dict[str, Any]], split: dict[str, Any], index: viewer.Index) -> tuple[list[dict[str, Any]], dict[str, int]]:
    dev = [r for r in rows if r["status"] == "gtr" and split["instances"].get(r["label"]) == "dev"]
    over = [r for r in dev if (r.get("approx_tokens") or 0) > DOC_TOKEN_LIMIT]
    within = [r for r in dev if (r.get("approx_tokens") or 0) <= DOC_TOKEN_LIMIT]
    probe = {"instances": [{"label": r["label"], "eiaid": r["eiaid"], "doc_sha256": r["doc_sha256"]} for r in within]}
    refused = {b["label"] for b in check_dev(probe, split, index)}
    chosen = sorted((r for r in within if r["label"] not in refused), key=lambda r: r["label"])
    return chosen, {"dev_gtr": len(dev), "over_doc_token_limit": len(over), "refused_by_dev_check": len(refused)}


def first_prompt_est(template: dict[str, str], row: dict[str, Any], descriptor: dict[str, Any]) -> int:
    return 2 * int(row["approx_tokens"]) + prompt_mod.overhead_tokens(template, int(row["n_pages"]), descriptor)


def call_worst_usd(model: str, first_est: int, retry_overhead: int, retries: int, max_tokens: int | None = None) -> float:
    price, mt = price_for(model), max_tokens if max_tokens is not None else MODEL_SETTINGS[model]["max_tokens"]
    retry_est = first_est + REPLY_EST_PER_TOKEN * mt + retry_overhead
    return price.worst_case_usd(first_est, mt) + retries * price.worst_case_usd(retry_est, mt)


def worst_case_usd(instances: list[dict[str, Any]], retry_overhead: int, retries: int = MAX_SCHEMA_RETRIES) -> dict[str, float]:
    by: Counter = Counter()
    for inst in instances:
        for c in CALLS:
            by[c["model"]] += call_worst_usd(c["model"], inst["prompt_tokens_est"], retry_overhead, retries)
    return {m: round(v, 6) for m, v in sorted(by.items())} | {"total": round(sum(by.values()), 6)}


def build_plan(rows: list[dict[str, Any]], split: dict[str, Any], index: viewer.Index, *, root: Path = paths.ROOT,
               descriptor_of: Callable[[dict[str, Any]], dict[str, Any]], eia861_zip_sha256: str | None) -> dict[str, Any]:
    template = prompt_mod.load_template(root / PROMPT_PATH)
    chosen, counts = select(rows, split, index)
    instances = [{"label": r["label"], "eiaid": r["eiaid"], "doc_sha256": r["doc_sha256"], "complexity": r["complexity"],
                  "approx_tokens": r["approx_tokens"], "n_pages": r["n_pages"],
                  "prompt_tokens_est": first_prompt_est(template, r, descriptor_of(r))} for r in chosen]
    retry_overhead = prompt_mod.retry_overhead_tokens(template)
    return {
        "plan": "M3 dev run: B1 and B2 for both models on dev GT-R (hillclimb §2.2, spec §13.2)",
        "experiment": EXPERIMENT,
        "split_sha256": split["sha256"],
        "selection": {"rule": "dev GT-R (status gtr), document <= doc_token_limit tokens, passes the dev check; label order",
                      "doc_token_limit": DOC_TOKEN_LIMIT, **counts, "n": len(instances),
                      "docs": len({r["doc_sha256"] for r in chosen}), "utilities": len({str(r["eiaid"]) for r in chosen}),
                      "by_complexity": dict(sorted(Counter(r["complexity"] for r in chosen).items()))},
        "instances": instances,
        "calls_per_instance": list(CALLS),
        "baselines": list(BASELINES),
        "max_schema_retries": MAX_SCHEMA_RETRIES,
        "samples": 1,
        "models": {m: dict(MODEL_SETTINGS[m]) for m in sorted({c["model"] for c in CALLS})},
        "models_source": "prereg/AMENDMENTS.md amendment 1 (bench/plan.MODEL_SETTINGS)",
        "prompt": {"path": PROMPT_PATH, "sha256": prompt_mod.sha256(root / PROMPT_PATH),
                   "retry_overhead_tokens_est": retry_overhead},
        "versions": {"ir_version": IR_VERSION, "importer_version": IMPORTER_VERSION, "scoring_version": SCORING_VERSION,
                     "engine_version": ENGINE_VERSION},
        "v5_source": {"eia861_zip_sha256": eia861_zip_sha256},
        "sub_budget_usd": SUB_BUDGET_USD,
        "slice_usd": SLICE_USD,
        "worst_case_usd": worst_case_usd(instances, retry_overhead),
        "worst_case_assumptions": f"first prompt = 2 x approx_tokens + measured overhead; retry prompt adds "
                                  f"{REPLY_EST_PER_TOKEN} estimator tokens per max_tokens and the retry template; "
                                  f"max_tokens out on every call; {MAX_SCHEMA_RETRIES} retry per (instance, model)",
        "run_once": True,
    }


def validate_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    """Problems that make the plan unrunnable (codes only)."""
    problems: list[str] = []
    if plan.get("experiment") != EXPERIMENT:
        problems.append(f"experiment:{plan.get('experiment')}")
    if plan.get("split_sha256") != split_sha256:
        problems.append("split_sha256_mismatch")
    for m in sorted({c["model"] for c in plan.get("calls_per_instance", [])}):
        try:
            price = price_for(m)
        except ModelNotAllowed:
            problems.append(f"model_not_allowed:{m}")
            continue
        s = (plan.get("models") or {}).get(m) or {}
        if s != MODEL_SETTINGS.get(m):
            problems.append(f"model_settings_not_amendment_1:{m}")
        if price.reasoning_mandatory and (s.get("reasoning") is None or disables_reasoning(s.get("reasoning"))):
            problems.append(f"reasoning_disabled_on_mandatory:{m}")
    if plan.get("max_schema_retries") != MAX_SCHEMA_RETRIES or plan.get("baselines") != list(BASELINES):
        problems.append("baselines_or_retries_changed")
    pr = plan.get("prompt") or {}
    if not pr.get("path") or not (root / pr["path"]).is_file():
        problems.append("prompt_missing")
    elif prompt_mod.sha256(root / pr["path"]) != pr.get("sha256"):
        problems.append("prompt_sha256_mismatch")
    else:
        template = prompt_mod.load_template(root / pr["path"])
        if prompt_mod.retry_overhead_tokens(template) != pr.get("retry_overhead_tokens_est"):
            problems.append("retry_overhead_mismatch")
    wc = plan.get("worst_case_usd") or {}
    recomputed = worst_case_usd(plan.get("instances", []), pr.get("retry_overhead_tokens_est", 0), plan.get("max_schema_retries", 0))
    if abs(recomputed.get("total", 0) - wc.get("total", -1)) > 1e-6:
        problems.append("worst_case_mismatch")
    if wc.get("total", 0) > plan.get("slice_usd", 0):
        problems.append("worst_case_over_slice")
    if plan.get("slice_usd", 0) > min(SLICE_USD, plan.get("sub_budget_usd", 0)):
        problems.append("slice_over_limit")
    return problems
