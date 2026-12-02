"""The dev runners. Each executes its plan exactly once (hillclimb §2.1-2.2) through the run lifecycle
(``runs/lifecycle.py``: its refusals, marker, call records and summary), in a run directory of its own; every call
goes through the guard, the response cache and the run's ``SliceGuard``, so a run cut short (an outage, a refusal)
stays ``started`` and resumes on the same commit, replaying finished calls at $0. Per-call records (reply text
included) go to the git-ignored ``<run dir>/calls/``; the marker and the summary hold IDs and aggregates only.

- ``run_dev``, the baselines run (``prereg/m3-dev-plan.json``, ``runs/m3-dev/``; its plan check
  ``plan.validate_plan``: models, amendment-1 settings, prompt sha256, worst case <= slice; B3 passes its own,
  ``devrun/b3.py``): each (instance, model) runs B2 (``compiler.baselines.compile_b2``; B1 is its attempt 0). The
  worst case of every planned call with the real prompts (retries bounded as in the plan) is held against both the
  run slice and the ``dev_runs`` sub-budget's headroom.
- ``run_loop`` and ``run_b2n``, the loop plan's two runs (``prereg/m4-dev-plan.json``, each in its own directory
  under ``runs/m4-dev/``; their plan check ``plan.validate_loop_plan``; worst case held against min(run slice,
  ``dev_runs`` headroom)):
  (a) the repair loop, per instance: the orchestrator (``orchestrator.machine``) with the H1 config, one GLM tier,
      R_MAX_RUN repairs, and a per-instance $ limit equal to the instance's planned worst case; transitions and
      verifications go to the spans file.
  (b) B2-n, per instance and sample s = 1..n-1: B2 (``compile_b2``, one V0/V1 retry) at the plan's temperature.
      B2-n alone refuses, after the run marker and before any document is loaded: ``loop_not_completed``,
      ``no_derivation``, ``n_over_plan_max``.
"""

from __future__ import annotations

import json
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import holdout, paths, viewer
from tariff_compiler.bench.plan import GLM
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.compiler.baselines import ClientSender, SliceGuard, compile_b2
from tariff_compiler.data.extract import instruction_hits
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.client import OpenRouterClient, estimate_prompt_tokens
from tariff_compiler.llm.models import price_for
from tariff_compiler.orchestrator.machine import Config, Limits, Orchestrator, Tier
from tariff_compiler.runs import lifecycle, preflight
from tariff_compiler.runs.records import token_totals
from tariff_compiler.spike.run import git_commit
from tariff_compiler.verify.checks import InstanceVerifier

DEV_DIR = paths.ROOT / "runs" / "m3-dev"  # the baselines run
M4_DIR = paths.ROOT / "runs" / "m4-dev"  # the loop plan's runs, each in its own subdirectory
LOOP, B2N = "loop", "b2n"
DERIVATION = "derivation.json"
GLM_FAMILY = "z-ai"

Job = tuple[dict[str, Any], dict[str, Any], list[dict[str, str]], int]  # (instance, call, first prompt, hits)
LoopJob = tuple[dict[str, Any], list[dict[str, str]]]  # (instance, first prompt)
B2nJob = tuple[dict[str, Any], list[dict[str, str]], int]  # (instance, first prompt, sample index)


@dataclass
class RunDeps:
    """What a dev run reads (``lifecycle.Inputs``) and the directory it runs in (``DEV_DIR`` for the baselines run,
    ``M4_DIR`` for the loop plan's runs)."""

    plan: dict[str, Any]
    split: dict[str, Any]
    index: viewer.Index
    descriptor_of: Callable[[str], dict[str, Any]]  # label -> utility, eiaid, sector, schedule
    meta_of: Callable[[str], Meta]  # label -> IR meta (from the instance table; never from a model)
    load_pages: Callable[[str], list[str]]  # doc sha256 -> pages (only after check_dev)
    client: OpenRouterClient
    bench_sha256: dict[str, str]
    out_dir: Path
    root: Path
    commit: Callable[[], tuple[str, bool]] = git_commit


def call_name(call: dict[str, Any]) -> str:
    return f"{call['model'].split('/')[0]}-s{call['sample_index']}"


def run_dev(deps: RunDeps, *, resume: bool = False, workers: int = 4,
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


# --- the loop plan's runs --------------------------------------------------------------------------------------------

def glm_tier(send: Any, settings: dict[str, Any]) -> Tier:
    p = price_for(GLM)
    return Tier("cheap", GLM, GLM_FAMILY, send, p.usd_per_m_in, p.usd_per_m_out, settings["max_tokens"])


def loop_config(r_max: int, max_usd: float, *, name: str = "loop-h1") -> Config:
    """Spec §4 H1: one model, V0-V2 feedback, V5 disabled, V4 disabled (so no escalation)."""
    return Config(name, r_max, v4=False, v5=False, tau_v4=None,
                  limits=Limits(1 + r_max, max_usd, plan_mod.WALL_CLOCK_S))


def _first(deps: RunDeps, template: dict[str, str], inst: dict[str, Any], pages: list[str], run: str) -> list[dict[str, str]]:
    """The first prompt; instruction-like passages in the document are logged (IDs + pattern names) and never obeyed (R6)."""
    hits = [[p + 1, name] for p, name in instruction_hits(pages)]
    deps.client.spans.write("prompt_instruction_hits", experiment=plan_mod.EXPERIMENT, run=run, label=inst["label"],
                            doc_sha256=inst["doc_sha256"], hits=hits)
    return prompt_mod.build_messages(template, deps.descriptor_of(inst["label"]), pages)


def run_loop(deps: RunDeps, *, resume: bool = False, workers: int = 4) -> dict[str, Any]:
    plan = deps.plan

    def calls(docs: dict[str, list[str]]) -> lifecycle.Calls[LoopJob]:
        template = prompt_mod.load_template(deps.root / plan["prompt"]["path"])
        ro, r_max = plan["prompt"]["retry_overhead_tokens_est"], plan["loop"]["r_max_run"]
        jobs: list[LoopJob] = []
        worst = 0.0
        for inst in plan["instances"]:
            first = _first(deps, template, inst, docs[inst["doc_sha256"]], LOOP)
            worst += plan_mod.call_worst_usd(GLM, estimate_prompt_tokens(first), ro, r_max)
            jobs.append((inst, first))
        guard, stop = SliceGuard(plan["loop"]["slice_usd"]), threading.Event()

        def one(job: LoopJob) -> dict[str, Any]:
            inst, first = job
            send = ClientSender(deps.client, plan_mod.EXPERIMENT, GLM, plan["settings"], 0.0, 0, guard, stop)
            verify = InstanceVerifier(docs[inst["doc_sha256"]], deps.meta_of(inst["label"]))  # V5 disabled (H1)
            o = Orchestrator(loop_config(r_max, inst["loop_worst_usd"]), [glm_tier(send, plan["settings"])], template,
                             first, verify, emit=deps.client.spans.write, label=inst["label"]).run()
            d = o.as_dict()
            return {"label": inst["label"], "eiaid": inst["eiaid"], "doc_sha256": inst["doc_sha256"],
                    "complexity": inst["complexity"], "model": GLM, "r_max_run": r_max, "outcome": d,
                    "complete": all(a["status"] == "ok" for a in d["attempts"])}

        return lifecycle.Calls(plan_mod.EXPERIMENT, plan["loop"]["slice_usd"], jobs, worst, one, lambda r: "loop",
                               lambda recs: lifecycle.Summary.of(summarize_loop(recs, guard.held_usd)),
                               marker_tail={"run": "loop", "r_max_run": r_max})

    opened = lifecycle.open_run(deps, Path(deps.out_dir) / LOOP, plan_mod.validate_loop_plan, resume=resume)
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
    if not lifecycle.completed(lifecycle.read_marker(base / LOOP)):
        raise preflight.RunRefused("loop_not_completed")
    dp = base / DERIVATION
    if not dp.exists():
        raise preflight.RunRefused("no_derivation")
    n: int | None = json.loads(dp.read_text()).get("n")
    if n is None or n > plan["b2n"]["n_max"] or n < 3 or n % 2 == 0:
        raise preflight.RunRefused("n_over_plan_max", {"n": n, "n_max": plan["b2n"]["n_max"]})
    return n


def run_b2n(deps: RunDeps, *, resume: bool = False, workers: int = 4) -> dict[str, Any]:
    plan, base = deps.plan, Path(deps.out_dir)
    opened = lifecycle.open_run(deps, base / B2N, plan_mod.validate_loop_plan, resume=resume)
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
                worst += plan_mod.call_worst_usd(GLM, estimate_prompt_tokens(first), ro, retries)
                jobs.append((inst, first, s))
        guard, stop = SliceGuard(plan["b2n"]["slice_usd"]), threading.Event()

        def one(job: B2nJob) -> dict[str, Any]:
            inst, first, s = job
            send = ClientSender(deps.client, plan_mod.EXPERIMENT, GLM, plan["settings"], temp, s, guard, stop)
            atts = compile_b2(send, template, first, deps.meta_of(inst["label"]), retries)
            return {"label": inst["label"], "eiaid": inst["eiaid"], "doc_sha256": inst["doc_sha256"],
                    "complexity": inst["complexity"], "model": GLM, "sample_index": s, "temperature": temp,
                    "attempts": [a.as_dict() for a in atts]}

        return lifecycle.Calls(plan_mod.EXPERIMENT, plan["b2n"]["slice_usd"], jobs, worst, one,
                               lambda r: f"glm-s{r['sample_index']}",
                               lambda recs: lifecycle.Summary.of(summarize_run(recs, guard.held_usd) | {"n": n}),
                               marker_tail={"run": "b2n", "n": n})

    return lifecycle.execute(deps, opened, calls, workers=workers)
