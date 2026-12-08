"""The oracle plan writer: the one module of the system that reads the answer key to choose pages. For each dev
GT-R instance passing the dev check (holdout utilities left out) it takes two page lists of its document from the
answer key: the value pages (``recall.answer_pages``) and the whole GT-R region (``gtr.match``), and builds the five
plans of ``oracle.STEPS`` with their page lists. The plans hold IDs, sizes and money only; the lists go to the
git-ignored files the plans pin by sha256 (written by ``commands.plan_oracle``).
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from typing import Any

from tariff_compiler.bench import gtr
from tariff_compiler.bench.plan import DEEPSEEK, DOC_TOKEN_LIMIT, GLM, MODEL_SETTINGS
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.compiler.baselines import BASELINES
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.llm.client import estimate_prompt_tokens
from tariff_compiler.retrieval import oracle, recall
from tariff_compiler.retrieval.plans import Sources
from tariff_compiler.runs import preflight

MODEL_NAME = {GLM: "GLM", DEEPSEEK: "DeepSeek"}
CONDITION_TEXT = {"value_pages": ("value pages", "the answer key's pages"),
                  "region": ("region", "the answer key's whole region")}
GROUP_TEXT = {"long": f"documents over {DOC_TOKEN_LIMIT // 1000}k tokens",
              "short": f"documents up to {DOC_TOKEN_LIMIT // 1000}k tokens"}
GROUP_RULE = {"long": "whose document is over doc_token_limit tokens",
              "short": "whose document is at most doc_token_limit tokens"}


def answer_and_region(record: Mapping[str, Any], pages: list[str]) -> tuple[list[int], list[int], bool]:
    """(value pages, region pages, whether the region is the filter's ambiguous union), all 1-based."""
    m = gtr.match(dict(record), pages)
    return recall.answer_pages(record, pages), [p + 1 for p in m.region], m.region_ambiguous


def _population(src: Sources, record_of: Callable[[str], Mapping[str, Any]], group: str, checked: list[dict[str, Any]],
                refused: int) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, list[int]]]]:
    """A length group's population counts, its rows (sha256(label) order) and their page lists per condition."""
    in_group = [r for r in checked if preflight.group_of(r) == group]
    tune = [r for r in in_group if str(r["eiaid"]) not in src.holdout_utilities]
    lists: dict[str, dict[str, list[int]]] = {c: {} for c in oracle.CONDITIONS}
    rows, ambiguous = [], 0
    for r in tune:
        value, region, amb = answer_and_region(record_of(r["label"]), src.pages_of(r["doc_sha256"]))
        if value:
            rows.append(r)
            lists["value_pages"][r["label"]], lists["region"][r["label"]] = value, region
            ambiguous += amb
    counts = {"rule": f"dev GT-R (status gtr) passing the dev check {GROUP_RULE[group]}, holdout utilities left "
                      "out, at least one answer page; sha256(label) order",
              "dev_checked": len(checked), "refused_by_dev_check": refused, "in_group": len(in_group),
              "holdout_left_out": len(in_group) - len(tune), "no_answer_pages": len(tune) - len(rows), "n": len(rows),
              "docs": len({r["doc_sha256"] for r in rows}), "utilities": len({str(r["eiaid"]) for r in rows}),
              "value_pages_total": sum(len(p) for p in lists["value_pages"].values()),
              "region_pages_total": sum(len(p) for p in lists["region"].values()), "region_ambiguous": ambiguous}
    return counts, rows, lists


def _instances(src: Sources, rows: list[dict[str, Any]], lists: Mapping[str, list[int]]) -> list[dict[str, Any]]:
    """Each row's plan entry, with the estimator size of its real first oracle prompt and no page list."""
    template = prompt_mod.load_template(src.root / src.baselines_plan["prompt"]["path"])
    out = []
    for r in rows:
        pages = src.pages_of(r["doc_sha256"])
        first = prompt_mod.build_messages(template, src.descriptor_of(r), pages, lists[r["label"]])
        out.append({"label": r["label"], "eiaid": r["eiaid"], "doc_sha256": r["doc_sha256"],
                    "complexity": r["complexity"], "approx_tokens": r["approx_tokens"], "n_pages": r["n_pages"],
                    "prompt_tokens_est": estimate_prompt_tokens(first)})
    return out


def _plan(src: Sources, step: int, population: Mapping[str, Any], instances: list[dict[str, Any]],
          lists: Mapping[str, list[int]]) -> dict[str, Any]:
    name, condition, group, model = oracle.STEPS[step - 1]
    base = src.baselines_plan
    settings = {model: dict(MODEL_SETTINGS[model])}
    plan: dict[str, Any] = {
        "plan": f"Oracle diagnostic, {CONDITION_TEXT[condition][0]}, {GROUP_TEXT[group]}, {MODEL_NAME[model]}: the "
                f"retry baseline (B1 and B2) given {CONDITION_TEXT[condition][1]}; {preflight.ORACLE_LABEL}",
        "name": name, "run_dir": oracle.run_dir(name), "oracle": True, "oracle_label": preflight.ORACLE_LABEL,
        "condition": condition, "group": group, "step": step, "experiment": oracle.EXPERIMENT,
        "split_sha256": src.bench.split["sha256"], "baselines": list(BASELINES),
        "max_schema_retries": plan_mod.MAX_SCHEMA_RETRIES, "samples": 1, "order": "sha256(label)",
        "prompt": dict(base["prompt"]), "versions": dict(base["versions"]), "v5_source": dict(base["v5_source"]),
        "calls_per_instance": [{"model": model, "sample_index": 0, "temperature": 0.0}], "models": settings,
        "sub_budget_usd": oracle.SUB_BUDGET_USD, "slice_usd": oracle.SUB_BUDGET_USD, "shrink_order": [],
        **oracle.RULES, "cached_jobs_free": True, "run_once": True, "population": copy.deepcopy(dict(population)),
        "pages_file": oracle.pages_file(name), "pages_sha256": oracle.sha256_text(oracle.pages_text(lists)),
        "pages_sent_total": sum(len(p) for p in lists.values()), "instances": instances,
        "worst_case_usd": plan_mod.worst_by_model(instances, [model], settings,
                                                  base["prompt"]["retry_overhead_tokens_est"]),
    }
    plan["per_instance_cap_usd"] = oracle.cap_of(oracle.job_worsts(plan))
    return plan


def build_oracle_plans(src: Sources, record_of: Callable[[str], Mapping[str, Any]]
                       ) -> dict[str, tuple[dict[str, Any], dict[str, list[int]]]]:
    """The five plans of ``oracle.STEPS`` by step name, each with its page lists (label -> 1-based pages). Records
    and documents are read only for the tune instances of each group (holdout utilities never)."""
    kept, refused = preflight.dev_checked(src.bench)
    checked = sorted(kept, key=lambda r: plan_mod.sha_order(r["label"]))
    groups = {g: _population(src, record_of, g, checked, refused) for g in ("long", "short")}
    population = {g: counts for g, (counts, _, _) in groups.items()}
    out = {}
    for step, (name, condition, group, _) in enumerate(oracle.STEPS, 1):
        _, rows, lists = groups[group]
        out[name] = (_plan(src, step, population, _instances(src, rows, lists[condition]), lists[condition]),
                     lists[condition])
    steps = [{"step": p["step"], "name": name, "plan": oracle.plan_file(name), "run_dir": p["run_dir"],
              "condition": p["condition"], "group": p["group"], "model": p["calls_per_instance"][0]["model"],
              "n": len(p["instances"]), "worst_case_usd": p["worst_case_usd"]["total"]}
             for name, (p, _) in out.items()]
    total = round(sum(s["worst_case_usd"] for s in steps), 6)
    for p, _ in out.values():
        p["steps"], p["steps_worst_case_total_usd"] = copy.deepcopy(steps), total
    return out
