"""M4 paid dev runs, each run once from ``prereg/m4-dev-plan.json``: (a) the repair loop on GLM, (b) B2-n on GLM.

Refusals before anything is sent (``RunRefused`` with a reason code; IDs only), in order, as the M3 runner:
``bench_unpinned``; ``plan_invalid`` (``m4plan.validate_plan``); ``non_dev_instance`` (before any document is
loaded or prompt built); ``uncommitted_changes``; the run marker (``already_run`` / ``already_started`` /
``resume_mismatch`` / ``nothing_to_resume``); B2-n only: ``loop_not_completed``, ``no_derivation``,
``n_over_plan_max``; ``document_unavailable``; ``paid_calls_disabled`` / ``key_not_found``;
``worst_case_over_headroom`` (the real prompts' worst case against min(run slice, ``dev_runs`` headroom)).

(a) per instance: the orchestrator (``orchestrator.machine``) with the H1 config, one GLM tier, R_MAX_RUN repairs,
    through the guard, the response cache and the run's ``SliceGuard``; a per-instance $ limit equal to the
    instance's planned worst case; transitions and verifications go to the spans file.
(b) per instance and sample s = 1..n-1: B2 (``compile_b2``, one V0/V1 retry) at the plan's temperature.
Records go to the git-ignored ``runs/m4-dev/<run>/calls/``; marker and summary hold IDs and aggregates only. A run cut
short (an outage, a refusal) stays ``started`` and resumes on the same commit, replaying finished calls at $0.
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

from tariff_compiler import paths, viewer
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.compiler.baselines import ClientSender, SliceGuard, compile_b2
from tariff_compiler.data.extract import instruction_hits
from tariff_compiler.devrun import m4plan
from tariff_compiler.devrun import plan as m3plan
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.client import KeyNotFound, OpenRouterClient, PaidCallsDisabled, estimate_prompt_tokens
from tariff_compiler.llm.models import price_for
from tariff_compiler.orchestrator.machine import Config, Limits, Orchestrator, Tier
from tariff_compiler.spike.run import SpikeRefused as RunRefused
from tariff_compiler.spike.run import _now, bench_unpinned, check_dev, git_commit, load_documents, sha256_json
from tariff_compiler.verify.checks import InstanceVerifier

M4_DIR = paths.ROOT / "runs" / "m4-dev"
LOOP, B2N = "loop", "b2n"
MARKER, SUMMARY, CALLS_DIR = "run_marker.json", "summary.json", "calls"
DERIVATION = "derivation.json"
GLM_FAMILY = "z-ai"

__all__ = ["B2N", "LOOP", "M4Deps", "M4_DIR", "RunRefused", "glm_tier", "loop_config", "run_b2n", "run_loop"]


@dataclass
class M4Deps:
    plan: dict[str, Any]
    split: dict[str, Any]
    index: viewer.Index
    descriptor_of: Callable[[str], dict[str, Any]]
    meta_of: Callable[[str], Meta]
    load_pages: Callable[[str], list[str]]  # only after check_dev
    client: OpenRouterClient
    bench_sha256: dict[str, str]
    commit: Callable[[], tuple[str, bool]] = git_commit
    out_dir: Path = M4_DIR  # runs/m4-dev; each run in its own subdirectory
    root: Path = paths.ROOT


def glm_tier(send: Any, settings: dict[str, Any]) -> Tier:
    p = price_for(m4plan.GLM)
    return Tier("cheap", m4plan.GLM, GLM_FAMILY, send, p.usd_per_m_in, p.usd_per_m_out, settings["max_tokens"])


def loop_config(r_max: int, max_usd: float, *, name: str = "loop-h1") -> Config:
    """Spec §4 H1: one model, V0-V2 feedback, V5 disabled, V4 disabled (so no escalation)."""
    return Config(name, r_max, v4=False, v5=False, tau_v4=None,
                  limits=Limits(1 + r_max, max_usd, m4plan.WALL_CLOCK_S))


def _marker(out: Path, commit: str, plan_sha: str, resume: bool) -> dict[str, Any] | None:
    path = out / MARKER
    if path.exists():
        m = json.loads(path.read_text())
        if m.get("status") == "completed":
            raise RunRefused("already_run", {"commit": m.get("commit"), "completed_at": m.get("completed_at")})
        if not resume:
            raise RunRefused("already_started", {"commit": m.get("commit"), "started_at": m.get("started_at")})
        if (m.get("commit"), m.get("plan_sha256")) != (commit, plan_sha):
            raise RunRefused("resume_mismatch", {"marker_commit": m.get("commit"), "commit": commit})
        return m
    if resume:
        raise RunRefused("nothing_to_resume")
    return None


def _checks(deps: M4Deps, out: Path, resume: bool, extra: Callable[[], None] | None = None) -> tuple[str, str, dict[str, Any] | None]:
    plan = deps.plan
    if stale := bench_unpinned(deps.root, deps.bench_sha256):
        raise RunRefused("bench_unpinned", stale)
    if problems := m4plan.validate_plan(plan, deps.root, deps.split["sha256"]):
        raise RunRefused("plan_invalid", problems)
    if bad := check_dev(plan, deps.split, deps.index):
        raise RunRefused("non_dev_instance", bad)
    commit, dirty = deps.commit()
    if dirty:
        raise RunRefused("uncommitted_changes")
    plan_sha = sha256_json(plan)
    prev = _marker(out, commit, plan_sha, resume)
    if extra is not None:
        extra()
    return commit, plan_sha, prev


def _transport(deps: M4Deps) -> None:
    try:
        deps.client.transport  # noqa: B018 -- switch and key before the marker or any prompt
    except PaidCallsDisabled:
        raise RunRefused("paid_calls_disabled") from None
    except KeyNotFound:
        raise RunRefused("key_not_found") from None


def _first(deps: M4Deps, template: dict[str, str], inst: dict[str, Any], pages: list[str], run: str) -> list[dict[str, str]]:
    """The first prompt; instruction-like passages in the document are logged (IDs + pattern names) and never obeyed (R6)."""
    hits = [[p + 1, name] for p, name in instruction_hits(pages)]
    deps.client.spans.write("prompt_instruction_hits", experiment=m4plan.EXPERIMENT, run=run, label=inst["label"],
                            doc_sha256=inst["doc_sha256"], hits=hits)
    return prompt_mod.build_messages(template, deps.descriptor_of(inst["label"]), pages)


def _headroom(deps: M4Deps, worst: float, slice_usd: float) -> None:
    budget = deps.client.ledger.budgets().get(m4plan.EXPERIMENT, 0.0)
    t = deps.client.ledger.totals(m4plan.EXPERIMENT)
    headroom = min(slice_usd, budget - t.committed_usd - t.held_usd)
    if worst > headroom:
        raise RunRefused("worst_case_over_headroom", {"worst_case_usd": round(worst, 6), "headroom_usd": round(headroom, 6)})


def _start(out: Path, commit: str, plan_sha: str, prev: dict[str, Any] | None, worst: float, **extra: Any) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    marker = {"status": "started", "commit": commit, "plan_sha256": plan_sha, "started_at": _now(), "resumes": 0,
              "preflight_worst_case_usd": round(worst, 6), **extra}
    if prev is not None:
        marker |= {"started_at": prev["started_at"], "resumes": prev.get("resumes", 0) + 1}
    (out / MARKER).write_text(json.dumps(marker, indent=2) + "\n")
    return marker


def _finish(out: Path, marker: dict[str, Any], records: list[dict[str, Any]], name: Callable[[dict[str, Any]], str],
            summary: dict[str, Any]) -> dict[str, Any]:
    calls = out / CALLS_DIR
    for rec in records:
        d = calls / rec["label"]
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{name(rec)}.json").write_text(json.dumps(rec, indent=2) + "\n")
    marker |= {"status": "completed" if summary["complete"] else "started"} | (
        {"completed_at": _now()} if summary["complete"] else {})
    (out / MARKER).write_text(json.dumps(marker, indent=2) + "\n")
    (out / SUMMARY).write_text(json.dumps(summary | {"commit": marker["commit"], "plan_sha256": marker["plan_sha256"]},
                                          indent=2) + "\n")
    return summary | {"marker": marker}


def run_loop(deps: M4Deps, *, resume: bool = False, workers: int = 4) -> dict[str, Any]:
    plan, out = deps.plan, Path(deps.out_dir) / LOOP
    commit, plan_sha, prev = _checks(deps, out, resume)
    docs = load_documents(plan, deps.load_pages)
    _transport(deps)
    template = prompt_mod.load_template(deps.root / plan["prompt"]["path"])
    ro, r_max = plan["prompt"]["retry_overhead_tokens_est"], plan["loop"]["r_max_run"]
    jobs, worst = [], 0.0
    for inst in plan["instances"]:
        first = _first(deps, template, inst, docs[inst["doc_sha256"]], LOOP)
        worst += m3plan.call_worst_usd(m4plan.GLM, estimate_prompt_tokens(first), ro, r_max)
        jobs.append((inst, first))
    _headroom(deps, worst, plan["loop"]["slice_usd"])
    marker = _start(out, commit, plan_sha, prev, worst, run="loop", r_max_run=r_max)
    guard, stop = SliceGuard(plan["loop"]["slice_usd"]), threading.Event()

    def one(job: tuple[dict[str, Any], list[dict[str, str]]]) -> dict[str, Any]:
        inst, first = job
        send = ClientSender(deps.client, m4plan.EXPERIMENT, m4plan.GLM, plan["settings"], 0.0, 0, guard, stop)
        verify = InstanceVerifier(docs[inst["doc_sha256"]], deps.meta_of(inst["label"]))  # V5 disabled (H1)
        o = Orchestrator(loop_config(r_max, inst["loop_worst_usd"]), [glm_tier(send, plan["settings"])], template, first,
                         verify, emit=deps.client.spans.write, label=inst["label"]).run()
        d = o.as_dict()
        return {"label": inst["label"], "eiaid": inst["eiaid"], "doc_sha256": inst["doc_sha256"],
                "complexity": inst["complexity"], "model": m4plan.GLM, "r_max_run": r_max, "outcome": d,
                "complete": all(a["status"] == "ok" for a in d["attempts"])}

    with ThreadPoolExecutor(max(1, workers)) as ex:
        records = list(ex.map(one, jobs))
    return _finish(out, marker, records, lambda r: "loop", summarize_loop(records, guard.held_usd))


def summarize_loop(records: list[dict[str, Any]], slice_held_usd: float = 0.0) -> dict[str, Any]:
    status: Counter = Counter()
    decisions: Counter = Counter()
    repairs: Counter = Counter()
    charged = cached = 0.0
    for r in records:
        o = r["outcome"]
        decisions[f"{o['decision']}:{o['reason']}"] += 1
        repairs[sum(t["to"] == "Repair" for t in o["transitions"])] += 1
        for a in o["attempts"]:
            status[a["status"]] += 1
            charged += a.get("charged_usd") or 0.0
            cached += int(bool(a.get("cached")))
    return {"jobs": len(records), "calls": sum(status.values()), "by_status": dict(sorted(status.items())),
            "complete": all(r["complete"] for r in records), "decisions": dict(sorted(decisions.items())),
            "repairs": {str(k): v for k, v in sorted(repairs.items())}, "cached_calls": int(cached),
            "charged_usd": round(charged, 6), "slice_held_usd": round(slice_held_usd, 6)}


def run_b2n(deps: M4Deps, *, resume: bool = False, workers: int = 4) -> dict[str, Any]:
    plan, base = deps.plan, Path(deps.out_dir)
    out = base / B2N
    holder: dict[str, int] = {}

    def gate() -> None:
        lm = base / LOOP / MARKER
        if not lm.exists() or json.loads(lm.read_text()).get("status") != "completed":
            raise RunRefused("loop_not_completed")
        dp = base / DERIVATION
        if not dp.exists():
            raise RunRefused("no_derivation")
        der = json.loads(dp.read_text())
        n = der.get("n")
        if n is None or n > plan["b2n"]["n_max"] or n < 3 or n % 2 == 0:
            raise RunRefused("n_over_plan_max", {"n": n, "n_max": plan["b2n"]["n_max"]})
        holder["n"] = n

    commit, plan_sha, prev = _checks(deps, out, resume, gate)
    n = holder["n"]
    docs = load_documents(plan, deps.load_pages)
    _transport(deps)
    template = prompt_mod.load_template(deps.root / plan["prompt"]["path"])
    ro, temp = plan["prompt"]["retry_overhead_tokens_est"], plan["b2n"]["temperature_samples_1_plus"]
    jobs, worst = [], 0.0
    for inst in plan["instances"]:
        first = _first(deps, template, inst, docs[inst["doc_sha256"]], B2N)
        for s in range(1, n):
            worst += m3plan.call_worst_usd(m4plan.GLM, estimate_prompt_tokens(first), ro, plan["b2n"]["max_schema_retries"])
            jobs.append((inst, first, s))
    _headroom(deps, worst, plan["b2n"]["slice_usd"])
    marker = _start(out, commit, plan_sha, prev, worst, run="b2n", n=n)
    guard, stop = SliceGuard(plan["b2n"]["slice_usd"]), threading.Event()

    def one(job: tuple[dict[str, Any], list[dict[str, str]], int]) -> dict[str, Any]:
        inst, first, s = job
        send = ClientSender(deps.client, m4plan.EXPERIMENT, m4plan.GLM, plan["settings"], temp, s, guard, stop)
        atts = compile_b2(send, template, first, deps.meta_of(inst["label"]), plan["b2n"]["max_schema_retries"])
        return {"label": inst["label"], "eiaid": inst["eiaid"], "doc_sha256": inst["doc_sha256"],
                "complexity": inst["complexity"], "model": m4plan.GLM, "sample_index": s, "temperature": temp,
                "attempts": [a.as_dict() for a in atts]}

    with ThreadPoolExecutor(max(1, workers)) as ex:
        records = list(ex.map(one, jobs))
    from tariff_compiler.devrun.run import summarize_run
    return _finish(out, marker, records, lambda r: f"glm-s{r['sample_index']}", summarize_run(records, guard.held_usd) | {"n": n})
