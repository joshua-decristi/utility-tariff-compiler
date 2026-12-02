"""M3 dev-run runner: executes ``prereg/m3-dev-plan.json`` exactly once (hillclimb §2.1-2.2).

Order of checks, each a refusal (``RunRefused`` with a reason code; IDs only, never content) before anything is sent.
The P0.5 runner's checks are reused as they are (``spike/run.py``):
0. ``bench_unpinned``: the split and instance table are the bytes pinned in ``prereg/hashes.json``;
1. ``plan_invalid``: ``devrun.plan.validate_plan`` (models, amendment-1 settings, prompt sha256, worst case <= slice);
2. ``non_dev_instance``: every instance's label, utility and every utility citing its document are dev. This runs
   before any document is loaded or any prompt is built;
3. ``uncommitted_changes``: nothing under src/, prereg/, bench-v0/, pyproject.toml, uv.lock differs from HEAD;
4. the run marker ``runs/m3-dev/run_marker.json`` (commit hash, plan sha256): ``already_run`` if completed;
   ``already_started`` unless ``resume``; ``resume_mismatch`` if the commit or plan differs; ``nothing_to_resume``;
5. ``document_unavailable``: every plan document loads with text;
6. ``paid_calls_disabled`` / ``key_not_found``: the paid switch and key (``client.transport``);
7. ``worst_case_over_headroom``: the worst case of every planned call with the real prompts (retries bounded as in
   the plan) fits both the run slice and the ``dev_runs`` sub-budget's headroom in the ledger.
Then the marker is written and each (instance, model) runs B2 (``compiler.baselines.compile_b2``; B1 is its attempt
0) through the guard, the response cache and the run's ``SliceGuard``, so a resumed run replays finished calls at $0.
Per-call records (reply text included) go to the git-ignored ``runs/m3-dev/calls/``; the summary and the marker hold
aggregates and identifiers only.
"""

from __future__ import annotations

import json
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import holdout, paths, viewer
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.compiler.baselines import ClientSender, SliceGuard, compile_b2
from tariff_compiler.data.extract import instruction_hits
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.client import KeyNotFound, OpenRouterClient, PaidCallsDisabled, estimate_prompt_tokens
from tariff_compiler.spike.run import SpikeRefused as RunRefused
from tariff_compiler.spike.run import _now, bench_unpinned, check_dev, git_commit, load_documents, sha256_json

DEV_DIR = paths.ROOT / "runs" / "m3-dev"
MARKER = "run_marker.json"
SUMMARY = "summary.json"
CALLS_DIR = "calls"  # git-ignored

__all__ = ["DEV_DIR", "DevDeps", "RunRefused", "run_dev"]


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
            validate: Callable[[dict[str, Any], Path, str], list[str]] = plan_mod.validate_plan) -> dict[str, Any]:
    """``validate`` is the plan's own validator (M3's by default; B3 passes its own, ``devrun/b3.py``)."""
    plan, out = deps.plan, Path(deps.out_dir)
    if stale := bench_unpinned(deps.root, deps.bench_sha256):
        raise RunRefused("bench_unpinned", stale)
    if problems := validate(plan, deps.root, deps.split["sha256"]):
        raise RunRefused("plan_invalid", problems)
    if bad := check_dev(plan, deps.split, deps.index):
        raise RunRefused("non_dev_instance", bad)
    commit, dirty = deps.commit()
    if dirty:
        raise RunRefused("uncommitted_changes")
    plan_sha = sha256_json(plan)
    marker_path = out / MARKER
    if marker_path.exists():
        m = json.loads(marker_path.read_text())
        if m.get("status") == "completed":
            raise RunRefused("already_run", {"commit": m.get("commit"), "completed_at": m.get("completed_at")})
        if not resume:
            raise RunRefused("already_started", {"commit": m.get("commit"), "started_at": m.get("started_at")})
        if (m.get("commit"), m.get("plan_sha256")) != (commit, plan_sha):
            raise RunRefused("resume_mismatch", {"marker_commit": m.get("commit"), "commit": commit})
    elif resume:
        raise RunRefused("nothing_to_resume")
    docs = load_documents(plan, deps.load_pages)
    try:
        deps.client.transport  # noqa: B018 -- switch and key before the marker or any prompt
    except PaidCallsDisabled:
        raise RunRefused("paid_calls_disabled") from None
    except KeyNotFound:
        raise RunRefused("key_not_found") from None

    template = prompt_mod.load_template(deps.root / plan["prompt"]["path"])
    retry_overhead = plan["prompt"]["retry_overhead_tokens_est"]
    retries = plan["max_schema_retries"]
    jobs = []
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
    budget = deps.client.ledger.budgets().get(plan["experiment"], 0.0)
    t = deps.client.ledger.totals(plan["experiment"])
    headroom = min(plan["slice_usd"], budget - t.committed_usd - t.held_usd)
    if worst > headroom:
        raise RunRefused("worst_case_over_headroom", {"worst_case_usd": round(worst, 6), "headroom_usd": round(headroom, 6)})

    out.mkdir(parents=True, exist_ok=True)
    marker = {"status": "started", "commit": commit, "plan_sha256": plan_sha, "prompt_sha256": plan["prompt"]["sha256"],
              "split_sha256": plan["split_sha256"], "started_at": _now(), "resumes": 0,
              "preflight_worst_case_usd": round(worst, 6)}
    if resume:
        prev = json.loads(marker_path.read_text())
        marker |= {"started_at": prev["started_at"], "resumes": prev.get("resumes", 0) + 1}
    marker_path.write_text(json.dumps(marker, indent=2) + "\n")

    guard = SliceGuard(plan["slice_usd"])
    stop = threading.Event()  # a refusal (ledger or slice) stops every job: nothing more is sent

    def one(job: tuple[dict[str, Any], dict[str, Any], list[dict[str, str]], int]) -> dict[str, Any]:
        inst, call, first, n_hits = job
        send = ClientSender(deps.client, plan["experiment"], call["model"], plan["models"][call["model"]],
                            call["temperature"], call["sample_index"], guard, stop)
        attempts = compile_b2(send, template, first, deps.meta_of(inst["label"]), retries)
        return {"label": inst["label"], "eiaid": inst["eiaid"], "doc_sha256": inst["doc_sha256"],
                "complexity": inst["complexity"], **{k: call[k] for k in ("model", "sample_index", "temperature")},
                "instruction_hits": n_hits, "attempts": [a.as_dict() for a in attempts]}

    with ThreadPoolExecutor(max(1, workers)) as ex:
        records = list(ex.map(one, jobs))
    calls_dir = out / CALLS_DIR
    calls_dir.mkdir(parents=True, exist_ok=True)
    for rec in records:
        d = calls_dir / rec["label"]
        d.mkdir(exist_ok=True)
        (d / f"{call_name(rec)}.json").write_text(json.dumps(rec, indent=2) + "\n")

    summary = summarize_run(records, guard.held_usd)
    marker |= {"status": "completed" if summary["complete"] else "started"} | (
        {"completed_at": _now()} if summary["complete"] else {})
    marker_path.write_text(json.dumps(marker, indent=2) + "\n")
    (out / SUMMARY).write_text(json.dumps(summary | {"commit": commit, "plan_sha256": plan_sha}, indent=2) + "\n")
    return summary | {"marker": marker}


def summarize_run(records: list[dict[str, Any]], slice_held_usd: float = 0.0, lock: holdout.Lock | None = None
                  ) -> dict[str, Any]:
    """Aggregates; ``failed_calls`` lists a failed or refused call by ID only for tune utilities while the dev-holdout
    lock is on (holdout ones are counted in ``failed_calls_holdout_withheld``)."""
    lock = lock or holdout.load()
    status: Counter = Counter()
    first_parse: Counter = Counter()
    retried: Counter = Counter()
    by_model: dict[str, dict[str, float]] = {}
    failed = []
    for r in records:
        atts = r["attempts"]
        for a in atts:
            status[a["status"]] += 1
            if a["status"] == "ok":
                t = by_model.setdefault(r["model"], dict.fromkeys(
                    ("calls", "cached", "prompt_tokens", "completion_tokens", "reasoning_tokens", "charged_usd",
                     "prompt_tokens_over_estimate"), 0))
                t["calls"] += 1
                t["cached"] += int(a["cached"])
                t["prompt_tokens"] += a["prompt_tokens"]
                t["completion_tokens"] += a["completion_tokens"]
                t["reasoning_tokens"] += a.get("reasoning_tokens") or 0
                t["charged_usd"] = round(t["charged_usd"] + a["charged_usd"], 9)
                t["prompt_tokens_over_estimate"] += int(not a["cached"] and a["prompt_tokens"] > a["prompt_tokens_est"])
            elif a["status"] in ("failed", "refused"):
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
        "by_model": dict(sorted(by_model.items())), "failed_calls": failed,
        "failed_calls_holdout_withheld": withheld,
        "instruction_hits": sum(r.get("instruction_hits", 0) for r in records),
        "slice_held_usd": round(slice_held_usd, 6),
    }
