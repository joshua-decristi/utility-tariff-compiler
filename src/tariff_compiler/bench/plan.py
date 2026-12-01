"""P0.5 spike plan (spec §19.2 P0.5 as restricted by hillclimb v6 §2.2): which dev instances, which calls,
and the worst-case cost at the pinned prices. Written once to ``prereg/p05-plan.json`` before any paid call.

Selection is mechanical and uses no model output (R5): dev GT-R instances (status ``gtr``) whose document is
at most ``DOC_TOKEN_LIMIT`` tokens (the instance table's bytes/4 count), stratified by complexity with
largest-remainder allocation (every non-empty stratum gets at least one), ordered inside a stratum by a
seeded hash of the label, with at most ``PER_UTILITY`` instances per utility and ``PER_DOC`` per document
(relaxed only if a stratum cannot be filled otherwise).
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from typing import Any

from tariff_compiler.bench.split import COMPLEXITY_ORDER
from tariff_compiler.llm.client import estimate_prompt_tokens
from tariff_compiler.llm.models import price_for
from tariff_compiler.llm.probe import PROBE_MAX_TOKENS, PROBE_MESSAGES

SEED = "utc-p05-v1"
N_INSTANCES = 20
DOC_TOKEN_LIMIT = 20_000
PER_UTILITY = 3
PER_DOC = 2
GLM, DEEPSEEK = "z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash"
MAX_TOKENS = 4096  # spec §14.4: <=20k in / 4k out; covers reasoning (spec §14.3)
PROMPT_OVERHEAD_TOKENS_EST = 3000  # instructions + output schema, in the client's estimator units; re-checked in M2
# One row per call made for each instance (hillclimb §2.2): GLM x3 samples, DeepSeek x1, one closed-book GLM.
CALLS = (
    {"model": GLM, "arm": "open_book", "sample_index": 0, "temperature": 0.0},
    {"model": GLM, "arm": "open_book", "sample_index": 1, "temperature": 0.7},
    {"model": GLM, "arm": "open_book", "sample_index": 2, "temperature": 0.7},
    {"model": DEEPSEEK, "arm": "open_book", "sample_index": 0, "temperature": 0.0},
    {"model": GLM, "arm": "closed_book", "sample_index": 0, "temperature": 0.0},
)
PROBES = ({"model": GLM}, {"model": DEEPSEEK})


def _h(label: str) -> str:
    return hashlib.sha256(f"{SEED}|{label}".encode()).hexdigest()


def allocate(sizes: dict[str, int], n: int) -> dict[str, int]:
    """Largest-remainder allocation of ``n`` over strata, at least 1 per non-empty stratum, capped at its size."""
    strata = sorted((k for k, v in sizes.items() if v > 0), key=lambda k: COMPLEXITY_ORDER.index(k) if k in COMPLEXITY_ORDER else 99)
    total = sum(sizes[k] for k in strata)
    n = min(n, total)
    quota = {k: n * sizes[k] / total for k in strata}
    alloc = {k: min(sizes[k], max(1, math.floor(quota[k]))) for k in strata}
    while sum(alloc.values()) > n:  # the minimum of one pushed us over: take from the largest allocation
        k = max(strata, key=lambda s: (alloc[s], -strata.index(s)))
        alloc[k] -= 1
    order = sorted(strata, key=lambda k: (-(quota[k] - math.floor(quota[k])), strata.index(k)))
    while sum(alloc.values()) < n:
        k = next(s for s in order if alloc[s] < sizes[s])
        alloc[k] += 1
        order.remove(k)
        order.append(k)
    return alloc


def select(rows: list[dict[str, Any]], split_instances: dict[str, str], n: int = N_INSTANCES) -> list[dict[str, Any]]:
    pool = [r for r in rows if r["status"] == "gtr" and split_instances.get(r["label"]) == "dev"
            and (r.get("approx_tokens") or math.inf) <= DOC_TOKEN_LIMIT]
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in pool:
        by_stratum[r["complexity"]].append(r)
    alloc = allocate({k: len(v) for k, v in by_stratum.items()}, n)
    chosen: list[dict[str, Any]] = []
    per_util: Counter = Counter()
    per_doc: Counter = Counter()
    for k in sorted(alloc, key=lambda s: COMPLEXITY_ORDER.index(s) if s in COMPLEXITY_ORDER else 99):
        cands = sorted(by_stratum[k], key=lambda r: _h(r["label"]))
        picked: list[dict[str, Any]] = []
        for relaxed in (False, True):
            for r in cands:
                if len(picked) == alloc[k]:
                    break
                if r in picked:
                    continue
                if not relaxed and (per_util[str(r["eiaid"])] >= PER_UTILITY or per_doc[r["doc_sha256"]] >= PER_DOC):
                    continue
                picked.append(r)
                per_util[str(r["eiaid"])] += 1
                per_doc[r["doc_sha256"]] += 1
        chosen += picked
    return chosen


def worst_case_usd(chosen: list[dict[str, Any]]) -> dict[str, float]:
    """Worst case at the pinned prices, with the client's estimator: document bytes/2 (= 2 x the table's
    bytes/4 tokens) + the prompt overhead, and ``MAX_TOKENS`` out for every call."""
    by_model: Counter = Counter()
    for r in chosen:
        doc_est = 2 * int(r["approx_tokens"]) + PROMPT_OVERHEAD_TOKENS_EST
        for c in CALLS:
            prompt = doc_est if c["arm"] == "open_book" else PROMPT_OVERHEAD_TOKENS_EST
            by_model[c["model"]] += price_for(c["model"]).worst_case_usd(prompt, MAX_TOKENS)
    for p in PROBES:
        by_model[p["model"]] += price_for(p["model"]).worst_case_usd(estimate_prompt_tokens(PROBE_MESSAGES), PROBE_MAX_TOKENS)
    return {m: round(v, 6) for m, v in sorted(by_model.items())} | {"total": round(sum(by_model.values()), 6)}


def build_plan(rows: list[dict[str, Any]], split: dict[str, Any]) -> dict[str, Any]:
    chosen = select(rows, split["instances"])
    return {
        "plan": "P0.5 spike (spec §19.2 P0.5 restricted by hillclimb v6 §2.2)",
        "split_sha256": split["sha256"],
        "selection": {"seed": SEED, "n": len(chosen), "doc_token_limit": DOC_TOKEN_LIMIT, "per_utility": PER_UTILITY,
                      "per_doc": PER_DOC, "by_complexity": dict(Counter(r["complexity"] for r in chosen)),
                      "utilities": len({str(r["eiaid"]) for r in chosen}), "docs": len({r["doc_sha256"] for r in chosen})},
        "instances": [{k: r[k] for k in ("label", "eiaid", "doc_sha256", "complexity", "approx_tokens")} for r in chosen],
        "calls_per_instance": list(CALLS),
        "probes": list(PROBES),
        "max_tokens": MAX_TOKENS,
        "reasoning": {"enabled": False},
        "prompt": {"status": "written in M2 (P0.5 tooling); its path and sha256 are added here before the run, and any "
                   "change after that is logged in DECISIONS.md (hillclimb §2.2: output-format fixes only)",
                   "path": None, "sha256": None, "overhead_tokens_est": PROMPT_OVERHEAD_TOKENS_EST},
        "experiment": "spike",
        "sub_budget_usd": 1.00,
        "worst_case_usd": worst_case_usd(chosen),
        "run_once": True,
    }
