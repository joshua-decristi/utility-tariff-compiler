"""B3 (spec §13.2): frontier single-shot + schema retry, the H3 upper bound. Built and tested on the fake transport only.

The frontier model (spec §14.2: ``anthropic/claude-opus-5.5:batch``, fallback ``anthropic/claude-opus-5.5``) is not
one of the two models the owner allows for this run (hillclimb §2.1 rule 1), so the guard refuses it: ``run_b3``
checks every planned model against the guard's allow-list (``llm.models.price_for``) first and refuses
``model_not_allowed`` before the bench, the plan, any document, the marker or the client is touched. No B3 plan is
committed and none is run (hillclimb §2.3: "Escalation to mid, B3 frontier, H3: code built and tested with the fake
transport. Not run").

If the owner ever allows the model, the run is M3's runner (``devrun/run.run_dev``) with B3's plan and validator:
the same pinned IR prompt, B2 semantics (attempt 0 = single shot, one V0/V1 schema retry), the same refusals,
marker, slice guard and cache. The plan takes at most ``MAX_INSTANCES`` dev instances (spec §14.3(5): Opus last, on
<= 5 dev instances with documents <= 20k tokens) from the M3 plan, in ``sha256(label)`` order, and charges its own
sub-budget ``EXPERIMENT``, which the ledger does not hold today (so the ledger would refuse it too).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.devrun import plan as m3plan
from tariff_compiler.devrun.run import DevDeps, RunRefused, run_dev
from tariff_compiler.llm.models import ModelNotAllowed, price_for

FRONTIER = "anthropic/claude-opus-5.5:batch"
FRONTIER_FALLBACK = "anthropic/claude-opus-5.5"
FRONTIER_MODELS = (FRONTIER, FRONTIER_FALLBACK)
EXPERIMENT = "b3"
MAX_INSTANCES = 5
SETTINGS = {"reasoning": {"enabled": False}, "max_tokens": 4096}
BASELINES = ("B3",)


def build_plan(m3_plan: dict[str, Any], model: str = FRONTIER, n: int = MAX_INSTANCES, slice_usd: float = 0.0) -> dict[str, Any]:
    """A B3 plan over the first ``n`` M3-plan instances in sha256(label) order (never written or run here)."""
    chosen = sorted(m3_plan["instances"], key=lambda i: hashlib.sha256(i["label"].encode()).hexdigest())[:n]
    return {"plan": "B3: frontier single-shot + schema retry (spec §13.2); built, not run (hillclimb §2.3)",
            "experiment": EXPERIMENT, "split_sha256": m3_plan["split_sha256"],
            "instances": chosen, "calls_per_instance": [{"model": model, "sample_index": 0, "temperature": 0.0}],
            "baselines": list(BASELINES), "max_schema_retries": m3plan.MAX_SCHEMA_RETRIES, "samples": 1,
            "models": {model: dict(SETTINGS)}, "prompt": dict(m3_plan["prompt"]), "slice_usd": slice_usd,
            "run_once": True}


def not_allowed(plan: dict[str, Any]) -> list[str]:
    """Planned models the guard refuses (its allow-list; nothing is reserved or sent to find out)."""
    out = []
    for m in sorted({c["model"] for c in plan.get("calls_per_instance", [])}):
        try:
            price_for(m)
        except ModelNotAllowed:
            out.append(m)
    return out


def validate_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    """Problems that make a B3 plan unrunnable (codes only)."""
    problems = []
    if plan.get("experiment") != EXPERIMENT:
        problems.append(f"experiment:{plan.get('experiment')}")
    if plan.get("split_sha256") != split_sha256:
        problems.append("split_sha256_mismatch")
    calls = plan.get("calls_per_instance") or []
    if len(calls) != 1 or calls[0]["model"] not in FRONTIER_MODELS or calls[0]["temperature"] != 0.0:
        problems.append("calls_not_one_frontier_single_shot")
    if plan.get("baselines") != list(BASELINES) or plan.get("max_schema_retries") != m3plan.MAX_SCHEMA_RETRIES:
        problems.append("baselines_or_retries_changed")
    if len(plan.get("instances") or []) > MAX_INSTANCES:
        problems.append("over_max_instances")
    pr = plan.get("prompt") or {}
    if pr.get("path") != m3plan.PROMPT_PATH or not (root / pr["path"]).is_file() \
            or prompt_mod.sha256(root / pr["path"]) != pr.get("sha256"):
        problems.append("prompt_not_the_pinned_ir_prompt")
    return problems


def run_b3(deps: DevDeps, *, resume: bool = False, workers: int = 4) -> dict[str, Any]:
    """Refuses ``model_not_allowed`` (the guard) before anything else; otherwise M3's runner on B3's plan."""
    if refused := not_allowed(deps.plan):
        raise RunRefused("model_not_allowed", refused)
    return run_dev(deps, resume=resume, workers=workers, validate=validate_plan)
