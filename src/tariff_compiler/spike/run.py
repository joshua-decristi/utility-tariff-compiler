"""P0.5 runner: executes ``prereg/p05-plan.json`` exactly once (spec §19.2 P0.5, hillclimb v6 §2.1-2.2), in
``runs/p05/`` through the run lifecycle (``runs/lifecycle.py``: its refusals, marker, call records and summary).

The spike's own parts:
- its plan check (``validate_plan``): settings the provider accepts for every model, probe reasoning equal to the
  spike's, prompt file present with the pinned sha256 and its overhead within the plan's estimate, worst case
  consistent and within the sub-budget;
- a dirty tree is refused naming ``WATCHED``;
- it has no run slice: the summed worst case of every planned call, with the real prompts, is held against the
  ``spike`` sub-budget's headroom alone;
- every call goes through the guard (experiment ``spike``) and the cache, so a resumed run replays finished calls
  for $0. Each call's record (reply text included) goes to the git-ignored ``runs/p05/calls/``; the summary and the
  marker hold aggregates and identifiers only.

``load_bench``, ``bench_unpinned`` and ``check_dev`` (``runs/preflight.py``) are imported here because the replay
check (``replay_keys.py``) imports them from this module (frozen names, docs/contraction.md).
"""

from __future__ import annotations

import subprocess
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import paths, viewer
from tariff_compiler.bench import plan as plan_mod
from tariff_compiler.data.extract import instruction_hits
from tariff_compiler.llm.client import (
    CallFailed,
    KeyNotFound,
    OpenRouterClient,
    PaidCallsDisabled,
    estimate_prompt_tokens,
)
from tariff_compiler.llm.ledger import BudgetRefused
from tariff_compiler.llm.models import price_for
from tariff_compiler.runs import lifecycle, preflight
from tariff_compiler.runs.preflight import RunRefused, bench_unpinned, check_dev, load_bench
from tariff_compiler.runs.records import token_totals
from tariff_compiler.spike import prompt as prompt_mod
from tariff_compiler.spike.parse import parse

EXPERIMENT = "spike"
P05_DIR = paths.ROOT / "runs" / "p05"
WATCHED = ("src", "prereg", "bench-v0", "pyproject.toml", "uv.lock")
GIT_TIMEOUT_S = 30
Job = tuple[dict[str, Any], dict[str, Any], list[dict[str, str]]]  # (instance, planned call, messages)

__all__ = ["EXPERIMENT", "P05_DIR", "WATCHED", "SpikeDeps", "bench_unpinned", "call_name", "check_dev", "git_commit",
           "load_bench", "model_settings", "run_spike", "summarize_run", "validate_plan"]


def model_settings(plan: dict[str, Any], model: str) -> dict[str, Any]:
    """The plan's request settings for ``model``. prereg-v0's plan had one top-level ``reasoning`` / ``max_tokens``
    for every model; it is read the same way so that its GLM setting is reported, not skipped."""
    if "models" in plan:
        return plan["models"].get(model) or {}
    return {"reasoning": plan.get("reasoning"), "max_tokens": plan.get("max_tokens")}


def validate_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    def no_max_tokens(m: str, s: dict[str, Any]) -> list[str]:
        return [] if isinstance(s.get("max_tokens"), int) and s["max_tokens"] > 0 else [f"no_max_tokens:{m}"]

    problems = preflight.identity_problems(plan, EXPERIMENT, split_sha256)
    models = {c["model"] for c in plan.get("calls_per_instance", [])} | {p["model"] for p in plan.get("probes", [])}
    problems += preflight.model_problems(sorted(models), lambda m: model_settings(plan, m), no_max_tokens)
    for p in plan.get("probes", []):
        if p.get("reasoning") != model_settings(plan, p["model"]).get("reasoning"):
            problems.append(f"probe_reasoning_differs:{p['model']}")
    pr = plan.get("prompt") or {}
    if bad_prompt := preflight.prompt_problem(pr, root):
        problems.append(bad_prompt)
    else:
        tmpl = prompt_mod.load_template(root / pr["path"])
        desc = {"utility": "x" * 80, "eiaid": 999999, "sector": "Commercial", "schedule": "x" * 120}
        if prompt_mod.overhead_tokens(tmpl, 100, desc) > pr.get("overhead_tokens_est", 0):
            problems.append("prompt_overhead_over_estimate")
    wc = plan.get("worst_case_usd") or {}
    if preflight.worst_case_differs(plan_mod.worst_case_usd(plan.get("instances", [])), wc):
        problems.append("worst_case_mismatch")
    if wc.get("total", 0) > plan.get("sub_budget_usd", 0):
        problems.append("worst_case_over_sub_budget")
    return problems


def git_commit(root: Path = paths.ROOT) -> tuple[str, bool]:
    """(HEAD commit, whether anything under ``WATCHED`` differs from it, untracked files included). Each git call is
    cut off after ``GIT_TIMEOUT_S`` (a hung credential helper or fsmonitor hook): ``RunRefused("git_unavailable")``."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True,
                              timeout=GIT_TIMEOUT_S).stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain", "--", *WATCHED], cwd=root, capture_output=True, text=True,
                            check=True, timeout=GIT_TIMEOUT_S).stdout
    except (subprocess.TimeoutExpired, OSError):
        raise RunRefused("git_unavailable") from None
    return head, bool(st.strip())


@dataclass
class SpikeDeps:
    plan: dict[str, Any]
    split: dict[str, Any]
    index: viewer.Index
    descriptor_of: Callable[[str], dict[str, Any]]  # label -> utility, eiaid, sector, schedule
    load_pages: Callable[[str], list[str]]  # doc sha256 -> page texts or DocumentUnavailable (only after check_dev)
    client: OpenRouterClient
    bench_sha256: dict[str, str]  # Bench.sha256 of the files ``split`` and ``index`` were built from
    commit: Callable[[], tuple[str, bool]] = git_commit
    out_dir: Path = P05_DIR
    root: Path = paths.ROOT


def call_name(call: dict[str, Any]) -> str:
    return f"{call['model'].split('/')[0]}-{call['arm']}-s{call['sample_index']}"


def _finish_reason(raw: dict[str, Any]) -> str | None:
    try:
        return raw["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        return None


def run_spike(deps: SpikeDeps, *, resume: bool = False, workers: int = 4) -> dict[str, Any]:
    plan = deps.plan

    def calls(docs: dict[str, list[str]]) -> lifecycle.Calls[Job]:
        template = prompt_mod.load_template(deps.root / plan["prompt"]["path"])
        jobs: list[Job] = []
        hits_total = 0
        for inst in plan["instances"]:
            desc = deps.descriptor_of(inst["label"])
            pages = docs[inst["doc_sha256"]]
            hits = [[p + 1, name] for p, name in instruction_hits(pages)]  # data, never obeyed (R6); IDs + pattern only
            hits_total += len(hits)
            deps.client.spans.write("prompt_instruction_hits", experiment=EXPERIMENT, label=inst["label"],
                                    doc_sha256=inst["doc_sha256"], hits=hits)
            for call in plan["calls_per_instance"]:
                if call["arm"] == "open_book":
                    msgs = prompt_mod.build_messages(template, "open_book", desc, pages)
                else:
                    msgs = prompt_mod.build_messages(template, "closed_book", desc)
                jobs.append((inst, call, msgs))
        worst = sum(price_for(c["model"]).worst_case_usd(estimate_prompt_tokens(msgs),
                                                         model_settings(plan, c["model"])["max_tokens"])
                    for _, c, msgs in jobs)
        stop = threading.Event()

        def one(job: Job) -> dict[str, Any]:
            inst, call, msgs = job
            rec: dict[str, Any] = {"label": inst["label"], "eiaid": inst["eiaid"], "doc_sha256": inst["doc_sha256"],
                                   "complexity": inst["complexity"],
                                   **{k: call[k] for k in ("model", "arm", "sample_index", "temperature")}}
            if stop.is_set():
                return rec | {"status": "not_sent", "error": "run_stopped"}
            s = model_settings(plan, call["model"])
            try:
                r = deps.client.chat(experiment=EXPERIMENT, model=call["model"], messages=msgs,
                                     max_tokens=s["max_tokens"], temperature=call["temperature"],
                                     sample_index=call["sample_index"], reasoning=s["reasoning"])
            except BudgetRefused as e:  # includes PaidWorkStopped: nothing more is sent
                stop.set()
                return rec | {"status": "refused", "error": type(e).__name__}
            except (CallFailed, PaidCallsDisabled, KeyNotFound) as e:
                return rec | {"status": "failed", "error": str(e)[:300]}
            finish = _finish_reason(r.raw)
            usage = r.raw.get("usage") or {}
            return rec | {"status": "ok", "cache_key": r.cache_key, "cached": r.cached, "finish_reason": finish,
                          "prompt_tokens": r.prompt_tokens, "prompt_tokens_est": r.prompt_tokens_est,
                          "completion_tokens": r.completion_tokens,
                          "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                          "charged_usd": r.charged_usd, "served_by": r.raw.get("provider"),
                          "parse_reason": parse(r.content, finish).reason, "content": r.content}

        return lifecycle.Calls(EXPERIMENT, None, jobs, worst, one, call_name,
                               lambda recs: lifecycle.Summary.of(summarize_run(recs, hits_total)),
                               marker_head=lifecycle.plan_pins(plan))

    opened = lifecycle.open_run(deps, Path(deps.out_dir), validate_plan, resume=resume, dirty_detail=list(WATCHED))
    return lifecycle.execute(deps, opened, calls, workers=workers)


def summarize_run(records: list[dict[str, Any]], instruction_hits_total: int = 0, lock: Any = None) -> dict[str, Any]:
    """Aggregates; failed calls are listed by ID for tune utilities only while the dev-holdout lock is on."""
    from tariff_compiler import holdout

    lock = lock or holdout.load()
    failed, withheld = lock.tune_only([r for r in records if r["status"] in ("failed", "refused")],
                                      lambda r: r.get("eiaid"))
    by: dict[str, Counter] = {}
    for r in records:
        c = by.setdefault(call_name(r), Counter())
        c[r["status"]] += 1
        if r["status"] == "ok":
            c[f"parse:{r['parse_reason']}"] += 1
            c["finish:" + str(r.get("finish_reason"))] += 1
    return {
        "calls": len(records),
        "ok": sum(r["status"] == "ok" for r in records),
        "failed": sum(r["status"] == "failed" for r in records),
        "refused": sum(r["status"] == "refused" for r in records),
        "not_sent": sum(r["status"] == "not_sent" for r in records),
        "complete": all(r["status"] == "ok" for r in records),
        "by_call": {k: dict(sorted(v.items())) for k, v in sorted(by.items())},
        "by_model": token_totals((r["model"], r) for r in records),
        "failed_calls": [{k: r[k] for k in ("label", "model", "arm", "sample_index", "error")} for r in failed],
        "failed_calls_holdout_withheld": withheld,
        "instruction_hits": instruction_hits_total,
    }
