"""M4 paid dev runs, each run once from ``prereg/m4-dev-plan.json`` through the run lifecycle (``runs/lifecycle.py``:
its refusals, marker, call records and summary), each in its own directory under ``runs/m4-dev/``: (a) the repair loop
on GLM, (b) B2-n on GLM. Their plan check is ``m4plan.validate_plan``; their worst case is held against min(run slice,
``dev_runs`` headroom). B2-n alone refuses, after the run marker and before any document is loaded:
``loop_not_completed``, ``no_derivation``, ``n_over_plan_max``.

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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import paths, viewer
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.compiler.baselines import ClientSender, SliceGuard, compile_b2
from tariff_compiler.data.extract import instruction_hits
from tariff_compiler.devrun import m4plan
from tariff_compiler.devrun import plan as m3plan
from tariff_compiler.devrun.run import summarize_run
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.client import OpenRouterClient, estimate_prompt_tokens
from tariff_compiler.llm.models import price_for
from tariff_compiler.orchestrator.machine import Config, Limits, Orchestrator, Tier
from tariff_compiler.runs import lifecycle, preflight
from tariff_compiler.spike.run import git_commit
from tariff_compiler.verify.checks import InstanceVerifier

M4_DIR = paths.ROOT / "runs" / "m4-dev"
LOOP, B2N = "loop", "b2n"
DERIVATION = "derivation.json"
GLM_FAMILY = "z-ai"
LoopJob = tuple[dict[str, Any], list[dict[str, str]]]  # (instance, first prompt)
B2nJob = tuple[dict[str, Any], list[dict[str, str]], int]  # (instance, first prompt, sample index)

__all__ = ["B2N", "LOOP", "M4Deps", "M4_DIR", "glm_tier", "loop_config", "run_b2n", "run_loop"]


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


def _first(deps: M4Deps, template: dict[str, str], inst: dict[str, Any], pages: list[str], run: str) -> list[dict[str, str]]:
    """The first prompt; instruction-like passages in the document are logged (IDs + pattern names) and never obeyed (R6)."""
    hits = [[p + 1, name] for p, name in instruction_hits(pages)]
    deps.client.spans.write("prompt_instruction_hits", experiment=m4plan.EXPERIMENT, run=run, label=inst["label"],
                            doc_sha256=inst["doc_sha256"], hits=hits)
    return prompt_mod.build_messages(template, deps.descriptor_of(inst["label"]), pages)


def run_loop(deps: M4Deps, *, resume: bool = False, workers: int = 4) -> dict[str, Any]:
    plan = deps.plan

    def calls(docs: dict[str, list[str]]) -> lifecycle.Calls[LoopJob]:
        template = prompt_mod.load_template(deps.root / plan["prompt"]["path"])
        ro, r_max = plan["prompt"]["retry_overhead_tokens_est"], plan["loop"]["r_max_run"]
        jobs: list[LoopJob] = []
        worst = 0.0
        for inst in plan["instances"]:
            first = _first(deps, template, inst, docs[inst["doc_sha256"]], LOOP)
            worst += m3plan.call_worst_usd(m4plan.GLM, estimate_prompt_tokens(first), ro, r_max)
            jobs.append((inst, first))
        guard, stop = SliceGuard(plan["loop"]["slice_usd"]), threading.Event()

        def one(job: LoopJob) -> dict[str, Any]:
            inst, first = job
            send = ClientSender(deps.client, m4plan.EXPERIMENT, m4plan.GLM, plan["settings"], 0.0, 0, guard, stop)
            verify = InstanceVerifier(docs[inst["doc_sha256"]], deps.meta_of(inst["label"]))  # V5 disabled (H1)
            o = Orchestrator(loop_config(r_max, inst["loop_worst_usd"]), [glm_tier(send, plan["settings"])], template,
                             first, verify, emit=deps.client.spans.write, label=inst["label"]).run()
            d = o.as_dict()
            return {"label": inst["label"], "eiaid": inst["eiaid"], "doc_sha256": inst["doc_sha256"],
                    "complexity": inst["complexity"], "model": m4plan.GLM, "r_max_run": r_max, "outcome": d,
                    "complete": all(a["status"] == "ok" for a in d["attempts"])}

        return lifecycle.Calls(m4plan.EXPERIMENT, plan["loop"]["slice_usd"], jobs, worst, one, lambda r: "loop",
                               lambda recs: lifecycle.Summary.of(summarize_loop(recs, guard.held_usd)),
                               marker_tail={"run": "loop", "r_max_run": r_max})

    opened = lifecycle.open_run(deps, Path(deps.out_dir) / LOOP, m4plan.validate_plan, resume=resume)
    return lifecycle.execute(deps, opened, calls, workers=workers)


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


def derived_n(base: Path, plan: dict[str, Any]) -> int:
    """B2-n's n, from ``derivation.json`` once the loop run is completed; refuses ``loop_not_completed``,
    ``no_derivation`` or ``n_over_plan_max`` (n must be odd, >= 3 and <= the plan's n_max)."""
    lm = base / LOOP / lifecycle.MARKER
    if not lm.exists() or json.loads(lm.read_text()).get("status") != "completed":
        raise preflight.RunRefused("loop_not_completed")
    dp = base / DERIVATION
    if not dp.exists():
        raise preflight.RunRefused("no_derivation")
    n: int | None = json.loads(dp.read_text()).get("n")
    if n is None or n > plan["b2n"]["n_max"] or n < 3 or n % 2 == 0:
        raise preflight.RunRefused("n_over_plan_max", {"n": n, "n_max": plan["b2n"]["n_max"]})
    return n


def run_b2n(deps: M4Deps, *, resume: bool = False, workers: int = 4) -> dict[str, Any]:
    plan, base = deps.plan, Path(deps.out_dir)
    opened = lifecycle.open_run(deps, base / B2N, m4plan.validate_plan, resume=resume)
    n = derived_n(base, plan)

    def calls(docs: dict[str, list[str]]) -> lifecycle.Calls[B2nJob]:
        template = prompt_mod.load_template(deps.root / plan["prompt"]["path"])
        ro, temp = plan["prompt"]["retry_overhead_tokens_est"], plan["b2n"]["temperature_samples_1_plus"]
        retries = plan["b2n"]["max_schema_retries"]
        jobs: list[B2nJob] = []
        worst = 0.0
        for inst in plan["instances"]:
            first = _first(deps, template, inst, docs[inst["doc_sha256"]], B2N)
            for s in range(1, n):
                worst += m3plan.call_worst_usd(m4plan.GLM, estimate_prompt_tokens(first), ro, retries)
                jobs.append((inst, first, s))
        guard, stop = SliceGuard(plan["b2n"]["slice_usd"]), threading.Event()

        def one(job: B2nJob) -> dict[str, Any]:
            inst, first, s = job
            send = ClientSender(deps.client, m4plan.EXPERIMENT, m4plan.GLM, plan["settings"], temp, s, guard, stop)
            atts = compile_b2(send, template, first, deps.meta_of(inst["label"]), retries)
            return {"label": inst["label"], "eiaid": inst["eiaid"], "doc_sha256": inst["doc_sha256"],
                    "complexity": inst["complexity"], "model": m4plan.GLM, "sample_index": s, "temperature": temp,
                    "attempts": [a.as_dict() for a in atts]}

        return lifecycle.Calls(m4plan.EXPERIMENT, plan["b2n"]["slice_usd"], jobs, worst, one,
                               lambda r: f"glm-s{r['sample_index']}",
                               lambda recs: lifecycle.Summary.of(summarize_run(recs, guard.held_usd) | {"n": n}),
                               marker_tail={"run": "b2n", "n": n})

    return lifecycle.execute(deps, opened, calls, workers=workers)
