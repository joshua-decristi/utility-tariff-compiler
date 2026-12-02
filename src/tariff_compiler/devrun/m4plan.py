"""The M4 dev plan (``prereg/m4-dev-plan.json``), written and committed before any M4 paid call.

Two paid runs, each run once (hillclimb §2.2: "the repair loop and B2-n on GLM"), on the M3 dev instances (the 74 of
``prereg/m3-dev-plan.json``), experiment ``dev_runs``:

(a) **Repair loop**, spec §4 H1 config: GLM only, V0-V2 feedback, V5 disabled, V4 disabled, no escalation, run once
    at ``R_MAX_RUN`` repairs. Attempt 0 and any V0/V1-only repair are the M3 run's own requests (cache, $0).
(b) **B2-n** on GLM: samples 1..n-1 of the B2 config (one V0/V1 retry) at ``B2N_TEMPERATURE``; sample 0 is the M3
    run's GLM B2 (cache, counted). n comes from the rule below and must be <= ``N_MAX``.

Pre-registered dev parameters (spec §8.1, §13.4; the procedures are also written into the plan file):

* **R_max** in ``R_MAX_GRID``: the loop with R_max = r is the prefix of the R_MAX_RUN run that stops after r repairs
  (replayed from the cache, $0). The chosen R_max has the most dev instances correct at full coverage; a tie goes
  to the smaller R_max.
* **n** (spec H1): the smallest odd n >= 3 whose B2-n mean $ per instance >= the loop's dev mean $ at the chosen
  R_max. Both are list-price $ from reported usage, cached calls counted (``baselines.list_usd``). B2-n's mean $
  before it runs is estimated as n x the mean $ of the M3 GLM B2 (sample 0, all its attempts). If n > N_MAX,
  B2-n is not run (refused ``n_over_plan_max``) and the owner decides.
* **tau_v4** in ``TAU_GRID`` (None = no bound): the full system on dev (GLM loop at the chosen R_max with V5 on,
  two-family reference set, selection, no escalation) is replayed from the cache once with no bound; coverage(tau)
  = share of dev instances that reach Select with V4 <= tau, over the instances whose replay did not end with
  ``replay_cache_miss``. tau_v4 = the smallest tau whose coverage >= min(``TAU_TARGET_COVERAGE``, coverage(None)).
* **Full system on dev is a proxy** (amendment 5): no paid call is planned for it. It replays the loop run's calls
  with V5 on; a request those runs never made (a V5-driven repair) ends the instance ``Abstain(replay_cache_miss)``.

Worst cases, in the client's estimator units, as in M3 (``devrun.plan.call_worst_usd``): every call at max_tokens
out; a repair or retry prompt = the first prompt + the previous reply (2 estimator tokens per max_token) + the retry
template. Cached calls are counted at their full worst case (conservative). Each run's worst case fits its slice,
and the two slices fit ``COMBINED_LIMIT_USD``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from tariff_compiler import paths
from tariff_compiler.bench.plan import DEEPSEEK, GLM, MODEL_SETTINGS
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.devrun import plan as m3plan

EXPERIMENT = "dev_runs"
PLAN_PATH = paths.ROOT / "prereg" / "m4-dev-plan.json"
M3_PLAN = "prereg/m3-dev-plan.json"
R_MAX_RUN = 3
R_MAX_GRID = (1, 2, 3)
N_MAX = 3
B2N_TEMPERATURE = 0.7  # as the P0.5 spike's GLM samples 1-2 (prereg/owner-ratification.md P6)
B2N_RETRIES = 1  # B2's one V0/V1 retry (M3, Q25)
TAU_GRID: tuple[float | None, ...] = (0, 1, 2, 3, 5, 10, None)
TAU_TARGET_COVERAGE = 0.80
LOOP_SLICE_USD = 0.75
B2N_SLICE_USD = 0.70
COMBINED_LIMIT_USD = 1.50
WALL_CLOCK_S = 1800.0

PROCEDURES = {
    "r_max": f"Run the loop once at R_max = {R_MAX_RUN}. For each r in {list(R_MAX_GRID)}, the loop with R_max = r is "
             "the cache replay that stops after r repairs (a deterministic prefix, $0). Choose the r with the most dev "
             "instances correct at full coverage (spec §13.0); a tie goes to the smaller r.",
    "n": "n = the smallest odd n >= 3 with n x mean$(M3 GLM B2, sample 0, all attempts) >= mean$(loop at the chosen "
         "R_max); $ = list price from reported usage, cached calls counted (spec §4 H1). Run B2-n only if "
         f"n <= {N_MAX}; otherwise refuse (n_over_plan_max) and leave it to the owner. The realized B2-n mean $ is "
         "reported beside the estimate.",
    "tau_v4": f"Replay the full system on dev from the cache once with no V4 bound. coverage(tau) = share of dev "
              f"instances reaching Select with V4 <= tau, over the instances whose replay ended without "
              f"replay_cache_miss (those are left out of numerator and denominator and reported as a count). "
              f"tau_v4 = the smallest tau in {list(TAU_GRID)} (null = no bound) with coverage(tau) >= "
              f"min({TAU_TARGET_COVERAGE}, coverage(null)).",
    "full_system": "The dev full system is a labelled proxy, not a paid run: a $0 replay of the repair-loop run's "
                   "calls (H1, V5 off) with V5 on, plus the M3 DeepSeek B2 sample 0 as the reference (cache). A request "
                   "the runs never made (e.g. a repair V5 asks for) is not sent: the instance ends "
                   "Abstain(replay_cache_miss) and outputs its best guess so far. The results table labels the row "
                   "a proxy and shows the replay misses per row; misses are left out of tau_v4's coverage and are "
                   "never picked as a trace.",
    "selection": "Behavioural clusters = connected components of §13.0 equivalence (symmetric sizing) among runnable "
                 "candidates; the largest cluster wins; ties: fewest V2 failures, then cheapest model, then sample "
                 "order (B2-n: sample index).",
    "v4": "Two-family V4 (hillclimb §2.3): a GLM item against the DeepSeek reference (M3 B2 sample 0) and a DeepSeek "
          "item against the GLM reference, in integer tolerance units, worst when the comparator is missing or not "
          "runnable. A second GLM sample is reported beside it as a same-model proxy, never mixed in.",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def loop_worst(instances: list[dict[str, Any]], retry_overhead: int, r_max: int = R_MAX_RUN) -> list[float]:
    return [m3plan.call_worst_usd(GLM, i["prompt_tokens_est"], retry_overhead, r_max) for i in instances]


def b2n_worst(instances: list[dict[str, Any]], retry_overhead: int, n: int) -> float:
    """Samples 1..n-1 of GLM B2 (attempt 0 + one retry each); sample 0 is the M3 run's."""
    per = sum(m3plan.call_worst_usd(GLM, i["prompt_tokens_est"], retry_overhead, B2N_RETRIES) for i in instances)
    return (n - 1) * per


def build_plan(m3: dict[str, Any], root: Path = paths.ROOT) -> dict[str, Any]:
    ro = m3["prompt"]["retry_overhead_tokens_est"]
    instances = [{k: i[k] for k in ("label", "eiaid", "doc_sha256", "complexity", "approx_tokens", "n_pages",
                                    "prompt_tokens_est")} for i in m3["instances"]]
    per = loop_worst(instances, ro)
    for i, w in zip(instances, per, strict=True):
        i["loop_worst_usd"] = round(w, 9)
    loop_total = round(sum(per), 6)
    b2n = {str(n): round(b2n_worst(instances, ro, n), 6) for n in range(3, N_MAX + 1, 2)}
    return {
        "plan": "M4 dev runs: (a) repair loop on GLM (spec §4 H1 config), (b) B2-n on GLM (hillclimb §2.2)",
        "experiment": EXPERIMENT,
        "split_sha256": m3["split_sha256"],
        "m3_plan": {"path": M3_PLAN, "sha256": sha256_file(root / M3_PLAN)},
        "instances": instances,
        "model": GLM,
        "settings": dict(MODEL_SETTINGS[GLM]),
        "reference_models": {"z-ai": GLM, "deepseek": DEEPSEEK},
        "prompt": dict(m3["prompt"]),
        "loop": {"config": "H1: GLM only, V0-V2 feedback, V5 disabled, V4 disabled, no escalation",
                 "r_max_run": R_MAX_RUN, "r_max_grid": list(R_MAX_GRID), "sample_index": 0, "temperature": 0.0,
                 "limits": {"max_calls": 1 + R_MAX_RUN, "max_usd_per_instance": "loop_worst_usd of the instance",
                            "wall_clock_s": WALL_CLOCK_S},
                 "worst_case_usd": loop_total, "slice_usd": LOOP_SLICE_USD},
        "b2n": {"n_max": N_MAX, "max_schema_retries": B2N_RETRIES, "sample0": "M3 dev run GLM B2 sample 0 (cache)",
                "temperature_samples_1_plus": B2N_TEMPERATURE, "worst_case_usd_by_n": b2n,
                "worst_case_usd": b2n[str(N_MAX)], "slice_usd": B2N_SLICE_USD},
        "combined_worst_case_usd": round(loop_total + b2n[str(N_MAX)], 6),
        "combined_limit_usd": COMBINED_LIMIT_USD,
        "tau_grid": list(TAU_GRID),
        "tau_target_coverage": TAU_TARGET_COVERAGE,
        "procedures": PROCEDURES,
        "worst_case_assumptions": "as prereg/m3-dev-plan.json: every call at max_tokens out; a repair/retry prompt "
                                  "adds the previous reply at 2 estimator tokens per max_token and the retry template; "
                                  "calls that will replay from the cache are counted in full",
        "run_once": True,
    }


def validate_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    """Problems that make the plan unrunnable (codes only)."""
    problems: list[str] = []
    m3_path = root / M3_PLAN
    if not m3_path.is_file() or sha256_file(m3_path) != (plan.get("m3_plan") or {}).get("sha256"):
        problems.append("m3_plan_changed")
        return problems
    m3 = json.loads(m3_path.read_text())
    if plan.get("experiment") != EXPERIMENT:
        problems.append(f"experiment:{plan.get('experiment')}")
    if plan.get("split_sha256") != split_sha256:
        problems.append("split_sha256_mismatch")
    if plan.get("model") != GLM or plan.get("settings") != MODEL_SETTINGS[GLM]:
        problems.append("model_or_settings_changed")
    if [i["label"] for i in plan.get("instances", [])] != [i["label"] for i in m3["instances"]]:
        problems.append("instances_not_m3")
    pr = plan.get("prompt") or {}
    if pr != m3["prompt"] or prompt_mod.sha256(root / pr.get("path", "")) != pr.get("sha256"):
        problems.append("prompt_changed")
    rebuilt = build_plan(m3, root)
    for k in ("loop", "b2n", "combined_worst_case_usd", "instances", "procedures"):
        if plan.get(k) != rebuilt[k]:
            problems.append(f"{k}_mismatch")
    if plan.get("loop", {}).get("worst_case_usd", 1e9) > plan.get("loop", {}).get("slice_usd", 0):
        problems.append("loop_worst_case_over_slice")
    if plan.get("b2n", {}).get("worst_case_usd", 1e9) > plan.get("b2n", {}).get("slice_usd", 0):
        problems.append("b2n_worst_case_over_slice")
    if plan.get("loop", {}).get("slice_usd", 1e9) + plan.get("b2n", {}).get("slice_usd", 1e9) > COMBINED_LIMIT_USD:
        problems.append("slices_over_combined_limit")
    return problems


# --- the pre-registered rules ----------------------------------------------------------------------------------------

def choose_r_max(correct_by_r: dict[int, int]) -> int:
    """Most instances correct at full coverage; a tie goes to the smaller R_max."""
    return min(correct_by_r, key=lambda r: (-correct_by_r[r], r))


def derive_n(loop_mean_usd: float, b2_mean_usd: float, limit: int = 99) -> int | None:
    """Smallest odd n >= 3 with n x B2 mean $ >= the loop's mean $ (None if no n <= ``limit`` does)."""
    for n in range(3, limit + 1, 2):
        if n * b2_mean_usd >= loop_mean_usd:
            return n
    return None


def choose_tau(coverage: dict[float | None, float]) -> float | None:
    """The smallest tau (None = no bound, the largest) with coverage >= min(target, coverage(None))."""
    target = min(TAU_TARGET_COVERAGE, coverage[None])
    order = sorted((t for t in coverage if t is not None)) + [None]
    return next(t for t in order if coverage[t] >= target - 1e-12)
