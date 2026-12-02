"""M3 dev-run runner: executes ``prereg/m3-dev-plan.json`` exactly once (hillclimb §2.1-2.2), in ``runs/m3-dev/``
through the run lifecycle (``runs/lifecycle.py``: its refusals, marker, call records and summary).

The run's own parts: its plan check (``devrun.plan.validate_plan``: models, amendment-1 settings, prompt sha256, worst
case <= slice; B3 passes its own, ``devrun/b3.py``); the worst case of every planned call with the real prompts
(retries bounded as in the plan) is held against both the run slice and the ``dev_runs`` sub-budget's headroom; each
(instance, model) runs B2 (``compiler.baselines.compile_b2``; B1 is its attempt 0) through the guard, the response
cache and the run's ``SliceGuard``, so a resumed run replays finished calls at $0. Per-call records (reply text
included) go to the git-ignored ``runs/m3-dev/calls/``; the summary and the marker hold aggregates and identifiers only.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import holdout, paths, viewer
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.compiler.baselines import ClientSender, SliceGuard, compile_b2
from tariff_compiler.data.extract import instruction_hits
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.client import OpenRouterClient, estimate_prompt_tokens
from tariff_compiler.runs import lifecycle
from tariff_compiler.runs.records import token_totals
from tariff_compiler.spike.run import git_commit

DEV_DIR = paths.ROOT / "runs" / "m3-dev"

Job = tuple[dict[str, Any], dict[str, Any], list[dict[str, str]], int]  # (instance, call, first prompt, hits)


@dataclass
class DevDeps:
    plan: dict[str, Any]
    split: dict[str, Any]
    index: viewer.Index
    descriptor_of: Callable[[str], dict[str, Any]]  # label -> utility, eiaid, sector, schedule
    meta_of: Callable[[str], Meta]  # label -> IR meta (from the instance table; never from a model)
    load_pages: Callable[[str], list[str]]  # doc sha256 -> pages (only after check_dev)
    client: OpenRouterClient
    bench_sha256: dict[str, str]
    commit: Callable[[], tuple[str, bool]] = git_commit
    out_dir: Path = DEV_DIR
    root: Path = paths.ROOT


def call_name(call: dict[str, Any]) -> str:
    return f"{call['model'].split('/')[0]}-s{call['sample_index']}"


def run_dev(deps: DevDeps, *, resume: bool = False, workers: int = 4,
            validate: lifecycle.Validator = plan_mod.validate_plan) -> dict[str, Any]:
    """``validate`` is the plan's own validator (M3's by default; B3 passes its own, ``devrun/b3.py``)."""
    plan = deps.plan

    def calls(docs: dict[str, list[str]]) -> lifecycle.Calls[Job]:
        template = prompt_mod.load_template(deps.root / plan["prompt"]["path"])
        retry_overhead = plan["prompt"]["retry_overhead_tokens_est"]
        retries = plan["max_schema_retries"]
        jobs: list[Job] = []
        worst = 0.0
        for inst in plan["instances"]:
            pages = docs[inst["doc_sha256"]]
            hits = [[p + 1, name] for p, name in instruction_hits(pages)]  # data, never obeyed (R6): IDs + pattern only
            deps.client.spans.write("prompt_instruction_hits", experiment=plan["experiment"], label=inst["label"],
                                    doc_sha256=inst["doc_sha256"], hits=hits)
            first = prompt_mod.build_messages(template, deps.descriptor_of(inst["label"]), pages)
            est = estimate_prompt_tokens(first)
            for call in plan["calls_per_instance"]:
                worst += plan_mod.call_worst_usd(call["model"], est, retry_overhead, retries,
                                                 plan["models"][call["model"]]["max_tokens"])
                jobs.append((inst, call, first, len(hits)))
        guard = SliceGuard(plan["slice_usd"])
        stop = threading.Event()  # a refusal (ledger or slice) stops every job: nothing more is sent

        def one(job: Job) -> dict[str, Any]:
            inst, call, first, n_hits = job
            send = ClientSender(deps.client, plan["experiment"], call["model"], plan["models"][call["model"]],
                                call["temperature"], call["sample_index"], guard, stop)
            attempts = compile_b2(send, template, first, deps.meta_of(inst["label"]), retries)
            return {"label": inst["label"], "eiaid": inst["eiaid"], "doc_sha256": inst["doc_sha256"],
                    "complexity": inst["complexity"], **{k: call[k] for k in ("model", "sample_index", "temperature")},
                    "instruction_hits": n_hits, "attempts": [a.as_dict() for a in attempts]}

        return lifecycle.Calls(plan["experiment"], plan["slice_usd"], jobs, worst, one, call_name,
                               lambda recs: lifecycle.Summary.of(summarize_run(recs, guard.held_usd)),
                               marker_head=lifecycle.plan_pins(plan))

    return lifecycle.execute(deps, lifecycle.open_run(deps, Path(deps.out_dir), validate, resume=resume), calls,
                             workers=workers)


def summarize_run(records: list[dict[str, Any]], slice_held_usd: float = 0.0, lock: holdout.Lock | None = None
                  ) -> dict[str, Any]:
    """Aggregates; ``failed_calls`` lists a failed or refused call by ID only for tune utilities while the dev-holdout
    lock is on (holdout ones are counted in ``failed_calls_holdout_withheld``)."""
    lock = lock or holdout.load()
    status: Counter = Counter()
    first_parse: Counter = Counter()
    retried: Counter = Counter()
    failed = []
    for r in records:
        atts = r["attempts"]
        for a in atts:
            status[a["status"]] += 1
            if a["status"] in ("failed", "refused"):
                failed.append({"label": r["label"], "eiaid": r.get("eiaid"), "model": r["model"], "attempt": a["index"],
                               "error": a["error"][:120]})
        if atts and atts[0]["status"] == "ok":
            first_parse[f"{r['model']}|{atts[0]['parse_reason']}"] += 1
        retried[f"{r['model']}|retries={len(atts) - 1}"] += 1
    complete = all(a["status"] == "ok" for r in records for a in r["attempts"]) and all(r["attempts"] for r in records)
    failed, withheld = lock.tune_only(failed, lambda f: f["eiaid"])
    return {
        "jobs": len(records), "calls": sum(status.values()), "by_status": dict(sorted(status.items())),
        "complete": complete, "attempt0_parse": dict(sorted(first_parse.items())), "retries": dict(sorted(retried.items())),
        "by_model": token_totals((r["model"], a) for r in records for a in r["attempts"]),
        "failed_calls": failed,
        "failed_calls_holdout_withheld": withheld,
        "instruction_hits": sum(r.get("instruction_hits", 0) for r in records),
        "slice_held_usd": round(slice_held_usd, 6),
    }
