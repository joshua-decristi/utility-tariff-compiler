"""The dev-run plans, each written once before its run and committed: the baselines plan
(``prereg/m3-dev-plan.json``: ``build_plan``, ``validate_plan``) and the loop plan built from it
(``prereg/m4-dev-plan.json``: ``build_loop_plan``, ``validate_loop_plan``), with the loop plan's pre-registered rules
(``choose_r_max``, ``derive_n``, ``choose_tau``). Every call of both is charged to experiment ``dev_runs``.

**The baselines plan**: B1 and B2 for both models.

Selection is mechanical and uses no model output (a model never decides what is measured): every dev GT-R instance
(status ``gtr``, dev in ``split.json``) whose document is at most ``DOC_TOKEN_LIMIT`` tokens (the instance table's
bytes/4 count; the spike's 20k limit, ``bench/plan.py``, which keeps dev documents cheap) and that passes the runner's
dev check (label, utility and every utility citing the document are dev), in label order. Instances over the limit are
counted.

Calls: each model once per instance (sample 0, temperature 0.0), with the per-model reasoning and ``max_tokens`` of
prereg/AMENDMENTS.md amendment 1 (``bench/plan.MODEL_SETTINGS``). B2 adds at most ``MAX_SCHEMA_RETRIES`` retries.
Every call is charged to a run slice of ``SLICE_USD``.

Worst case, in the client's estimator units (UTF-8 bytes / 2 + 16 per message): a first prompt is the document
(2 x the table's bytes/4 tokens) plus the measured prompt overhead for the instance's descriptor and page count; a
retry prompt adds the previous reply (at most ``max_tokens`` tokens, counted at ``REPLY_EST_PER_TOKEN`` estimator
tokens each, i.e. 4 bytes per token) and the retry template. Each call reserves ``max_tokens`` at the output price.
The runner re-checks the real prompts before the run and holds every call's worst case against the slice.

**The loop plan.** Two paid runs on GLM, each run once, the repair loop and B2-n, on the
baselines plan's dev instances (the 74 of ``prereg/m3-dev-plan.json``):

(a) **Repair loop**: GLM only, V0-V2 feedback, V5 disabled, V4 disabled, no escalation, run once
    at ``R_MAX_RUN`` repairs. Attempt 0 and any V0/V1-only repair are the baselines run's own requests (cache, $0).
(b) **B2-n** on GLM: samples 1..n-1 of the B2 config (one V0/V1 retry) at ``B2N_TEMPERATURE``; sample 0 is the baselines
    run's GLM B2 (cache, counted). n comes from the rule below and must be <= ``N_MAX``.

Pre-registered dev parameters (the procedures are also written into the plan file):

* **R_max** in ``R_MAX_GRID``: the loop with R_max = r is the prefix of the R_MAX_RUN run that stops after r repairs
  (replayed from the cache, $0). The chosen R_max has the most dev instances correct at full coverage; a tie goes
  to the smaller R_max.
* **n**, so that B2-n spends at least what the loop spends: the smallest odd n >= 3 whose B2-n mean $ per instance >=
  the loop's dev mean $ at the chosen R_max. Both are list-price $ from reported usage, cached calls counted
  (``baselines.list_usd``). B2-n's mean $ before it runs is estimated as n x the mean $ of the baselines run's GLM B2
  (sample 0, all its attempts). If n > N_MAX, B2-n is not run (refused ``n_over_plan_max``) and the owner decides.
* **tau_v4** in ``TAU_GRID`` (None = no bound): the full system on dev (GLM loop at the chosen R_max with V5 on,
  two-family reference set, selection, no escalation) is replayed from the cache once with no bound; coverage(tau)
  = share of dev instances that reach Select with V4 <= tau, over the instances whose replay did not end with
  ``replay_cache_miss``. tau_v4 = the smallest tau whose coverage >= min(``TAU_TARGET_COVERAGE``, coverage(None)).
* **Full system on dev is a proxy** (amendment 5): no paid call is planned for it. It replays the loop run's calls
  with V5 on; a request those runs never made (a V5-driven repair) ends the instance ``Abstain(replay_cache_miss)``.

Worst cases as in the baselines plan (``call_worst_usd``): every call at max_tokens out; a repair or retry prompt =
the first prompt + the previous reply (2 estimator tokens per max_token) + the retry template. Cached calls are
counted at their full worst case (conservative). Each run's worst case fits its slice, and the two slices fit
``COMBINED_LIMIT_USD``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tariff_compiler import paths, viewer
from tariff_compiler.bench.plan import DEEPSEEK, DOC_TOKEN_LIMIT, GLM, MODEL_SETTINGS
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.compiler.baselines import BASELINES
from tariff_compiler.data import blobs
from tariff_compiler.engine.contract import SCORING_VERSION
from tariff_compiler.engine.engine import ENGINE_VERSION
from tariff_compiler.ir.importer import IMPORTER_VERSION
from tariff_compiler.ir.model import IR_VERSION
from tariff_compiler.llm.ledger import RUN_BUDGETS
from tariff_compiler.llm.models import REPLY_EST_PER_TOKEN, ListPrice, price_for
from tariff_compiler.llm.template import Descriptor
from tariff_compiler.runs import preflight
from tariff_compiler.runs.preflight import Instance, check_dev

EXPERIMENT = "dev_runs"
SUB_BUDGET_USD = RUN_BUDGETS[EXPERIMENT]  # the guard holds every call of both plans against it
SLICE_USD = 1.00  # this run's share of dev_runs: its worst case may not pass $1.00
MAX_SCHEMA_RETRIES = 1
PROMPT_PATH = "prereg/m3-ir-prompt.md"
PLAN_FILE = "prereg/m3-dev-plan.json"
PLAN_PATH = paths.ROOT / PLAN_FILE
CALLS = (
    {"model": GLM, "sample_index": 0, "temperature": 0.0},
    {"model": DEEPSEEK, "sample_index": 0, "temperature": 0.0},
)
FAMILIES = {GLM: "z-ai", DEEPSEEK: "deepseek"}  # each model's family: the reference set has one member per family

Settings = dict[str, Any]  # a model's request settings as a plan pins them: reasoning and max_tokens


# --- a plan as its runs read it ---------------------------------------------------------------------------------------
# A plan's JSON is what is pinned and hashed (the run marker's plan_sha256) and what its validator checks; once the
# validator has passed, a run or a scorer parses the parts it reads here, once. ``to_json`` gives back exactly the keys
# ``from_json`` read (the whole pinned plan is the file's; ``build_plan`` and ``build_loop_plan`` write it).

@dataclass(frozen=True)
class LoopInstance(Instance):
    """An instance of the loop plan: its planned worst case is its $ limit in the loop."""

    loop_worst_usd: float

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> LoopInstance:
        return cls(d["label"], d["eiaid"], d["doc_sha256"], d["complexity"], d["loop_worst_usd"])

    def to_json(self) -> dict[str, Any]:
        return self.ids() | {"loop_worst_usd": self.loop_worst_usd}


@dataclass(frozen=True)
class Call:
    """One planned call per instance (``calls_per_instance``)."""

    model: str
    sample_index: int
    temperature: float | None  # as the plan holds it: 0 and 0.0 give different cache keys; None (null) sends none

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Call:
        return cls(d["model"], d["sample_index"], d["temperature"])

    def to_json(self) -> dict[str, Any]:
        return {"model": self.model, "sample_index": self.sample_index, "temperature": self.temperature}


@dataclass(frozen=True)
class DevPlan:
    """The baselines plan (or B3's, ``devrun/b3.py``) as ``run.run_dev`` reads it."""

    experiment: str  # the ledger sub-budget every call is charged to
    instances: tuple[Instance, ...]
    calls: tuple[Call, ...]  # per instance
    settings: Mapping[str, Settings]  # model -> its request settings
    prompt_path: str
    retry_overhead: int  # the retry template's estimator tokens
    max_schema_retries: int
    slice_usd: float
    shrink_order: tuple[str, ...] = ()  # models a run with --shrink drops, in order, until it fits (further plans)
    retrieval_k: int | None = None  # send only the k pages the page index ranks best (retrieval plans); None: all
    cached_jobs_free: bool = False  # a job the response cache replays whole adds $0 to the worst case (plans saying so)
    pages_sent: Mapping[str, tuple[int, ...]] = field(default_factory=dict)  # label -> the pages a retrieval plan names
    per_instance_cap_usd: float | None = None  # each job's own $ cap, held per call (plans stating one)
    sized_usd: float | None = None  # the plan's cost sized from measured cost (plans with ``sizing``); None: unsized

    @classmethod
    def from_json(cls, plan: Mapping[str, Any]) -> DevPlan:
        return cls(plan["experiment"], tuple(Instance.from_json(i) for i in plan["instances"]),
                   tuple(Call.from_json(c) for c in plan["calls_per_instance"]), plan["models"], plan["prompt"]["path"],
                   plan["prompt"]["retry_overhead_tokens_est"], plan["max_schema_retries"], plan["slice_usd"],
                   tuple(plan.get("shrink_order") or ()), (plan.get("retrieval") or {}).get("k"),
                   bool(plan.get("cached_jobs_free", False)),
                   {i["label"]: tuple(i["pages_sent"]) for i in plan["instances"] if "pages_sent" in i},
                   plan.get("per_instance_cap_usd"), (plan.get("sizing") or {}).get("sized_usd"))

    def to_json(self) -> dict[str, Any]:
        def inst(i: Instance) -> dict[str, Any]:
            sent = self.pages_sent.get(i.label)
            return i.to_json() | ({} if sent is None else {"pages_sent": list(sent)})

        out = {"experiment": self.experiment, "instances": [inst(i) for i in self.instances],
               "calls_per_instance": [c.to_json() for c in self.calls], "models": dict(self.settings),
               "prompt": {"path": self.prompt_path, "retry_overhead_tokens_est": self.retry_overhead},
               "max_schema_retries": self.max_schema_retries, "slice_usd": self.slice_usd}
        out |= {"shrink_order": list(self.shrink_order)} if self.shrink_order else {}
        out |= {"cached_jobs_free": True} if self.cached_jobs_free else {}
        out |= {"per_instance_cap_usd": self.per_instance_cap_usd} if self.per_instance_cap_usd is not None else {}
        out |= {"sizing": {"sized_usd": self.sized_usd}} if self.sized_usd is not None else {}
        return out | ({"retrieval": {"k": self.retrieval_k}} if self.retrieval_k is not None else {})


@dataclass(frozen=True)
class LoopRun:
    """The loop plan's repair-loop run (a), and the R_max values its replays are scored at."""

    r_max_run: int
    r_max_grid: tuple[int, ...]
    slice_usd: float


@dataclass(frozen=True)
class B2nRun:
    """The loop plan's B2-n run (b): samples 1..n-1 of GLM B2."""

    n_max: int
    max_schema_retries: int
    temperature: float  # of samples 1 and up
    slice_usd: float


@dataclass(frozen=True)
class LoopPlan:
    """The loop plan as its two runs and its scorer read it (every call is GLM's, charged to ``EXPERIMENT``)."""

    instances: tuple[LoopInstance, ...]
    settings: Settings  # GLM's request settings
    prompt_path: str
    retry_overhead: int
    loop: LoopRun
    b2n: B2nRun
    procedures: Mapping[str, str]  # the pre-registered rules as the plan states them (``PROCEDURES``)

    @classmethod
    def from_json(cls, plan: Mapping[str, Any]) -> LoopPlan:
        loop, b2n = plan["loop"], plan["b2n"]
        return cls(tuple(LoopInstance.from_json(i) for i in plan["instances"]), plan["settings"],
                   plan["prompt"]["path"], plan["prompt"]["retry_overhead_tokens_est"],
                   LoopRun(loop["r_max_run"], tuple(loop["r_max_grid"]), loop["slice_usd"]),
                   B2nRun(b2n["n_max"], b2n["max_schema_retries"], b2n["temperature_samples_1_plus"], b2n["slice_usd"]),
                   plan["procedures"])

    def to_json(self) -> dict[str, Any]:
        loop, b2n = self.loop, self.b2n
        return {"instances": [i.to_json() for i in self.instances], "settings": self.settings,
                "prompt": {"path": self.prompt_path, "retry_overhead_tokens_est": self.retry_overhead},
                "loop": {"r_max_run": loop.r_max_run, "r_max_grid": list(loop.r_max_grid), "slice_usd": loop.slice_usd},
                "b2n": {"n_max": b2n.n_max, "max_schema_retries": b2n.max_schema_retries,
                        "temperature_samples_1_plus": b2n.temperature, "slice_usd": b2n.slice_usd},
                "procedures": dict(self.procedures)}


def select(rows: list[dict[str, Any]], split: dict[str, Any], index: viewer.Index) -> tuple[list[dict[str, Any]], dict[str, int]]:
    dev = preflight.gtr_on(rows, split, "dev")
    over = [r for r in dev if preflight.group_of(r) == "long"]
    within = [r for r in dev if preflight.group_of(r) == "short"]
    probe = {"instances": [{"label": r["label"], "eiaid": r["eiaid"], "doc_sha256": r["doc_sha256"]} for r in within]}
    refused = {b["label"] for b in check_dev(probe, split, index)}
    chosen = sorted((r for r in within if r["label"] not in refused), key=lambda r: r["label"])
    return chosen, {"dev_gtr": len(dev), "over_doc_token_limit": len(over), "refused_by_dev_check": len(refused)}


def first_prompt_est(template: dict[str, str], row: dict[str, Any], descriptor: Descriptor) -> int:
    return 2 * int(row["approx_tokens"]) + prompt_mod.overhead_tokens(template, int(row["n_pages"]), descriptor)


PriceOf = Callable[[str], ListPrice]


def call_worst_usd(model: str, first_est: int, retry_overhead: int, retries: int, max_tokens: int | None = None) -> float:
    mt = max_tokens if max_tokens is not None else MODEL_SETTINGS[model]["max_tokens"]
    return price_for(model).compile_worst_usd(first_est, mt, retry_overhead, retries)


def worst_case_usd(instances: list[dict[str, Any]], retry_overhead: int, retries: int = MAX_SCHEMA_RETRIES) -> dict[str, float]:
    by: Counter = Counter()
    for inst in instances:
        for c in CALLS:
            by[c["model"]] += call_worst_usd(c["model"], inst["prompt_tokens_est"], retry_overhead, retries)
    return {m: round(v, 6) for m, v in sorted(by.items())} | {"total": round(sum(by.values()), 6)}


def build_plan(rows: list[dict[str, Any]], split: dict[str, Any], index: viewer.Index, *, root: Path = paths.ROOT,
               descriptor_of: Callable[[dict[str, Any]], Descriptor], eia861_zip_sha256: str | None) -> dict[str, Any]:
    template = prompt_mod.load_template(root / PROMPT_PATH)
    chosen, counts = select(rows, split, index)
    instances = [{"label": r["label"], "eiaid": r["eiaid"], "doc_sha256": r["doc_sha256"], "complexity": r["complexity"],
                  "approx_tokens": r["approx_tokens"], "n_pages": r["n_pages"],
                  "prompt_tokens_est": first_prompt_est(template, r, descriptor_of(r))} for r in chosen]
    retry_overhead = prompt_mod.retry_overhead_tokens(template)
    return {
        "plan": "M3 dev run: B1 and B2 for both models on dev GT-R (hillclimb §2.2, spec §13.2)",
        "experiment": EXPERIMENT,
        "split_sha256": split["sha256"],
        "selection": {"rule": "dev GT-R (status gtr), document <= doc_token_limit tokens, passes the dev check; label order",
                      "doc_token_limit": DOC_TOKEN_LIMIT, **counts, "n": len(instances),
                      "docs": len({r["doc_sha256"] for r in chosen}), "utilities": len({str(r["eiaid"]) for r in chosen}),
                      "by_complexity": dict(sorted(Counter(r["complexity"] for r in chosen).items()))},
        "instances": instances,
        "calls_per_instance": list(CALLS),
        "baselines": list(BASELINES),
        "max_schema_retries": MAX_SCHEMA_RETRIES,
        "samples": 1,
        "models": {m: dict(MODEL_SETTINGS[m]) for m in sorted({c["model"] for c in CALLS})},
        "models_source": "prereg/AMENDMENTS.md amendment 1 (bench/plan.MODEL_SETTINGS)",
        "prompt": {"path": PROMPT_PATH, "sha256": prompt_mod.sha256(root / PROMPT_PATH),
                   "retry_overhead_tokens_est": retry_overhead},
        "versions": {"ir_version": IR_VERSION, "importer_version": IMPORTER_VERSION, "scoring_version": SCORING_VERSION,
                     "engine_version": ENGINE_VERSION},
        "v5_source": {"eia861_zip_sha256": eia861_zip_sha256},
        "sub_budget_usd": SUB_BUDGET_USD,
        "slice_usd": SLICE_USD,
        "worst_case_usd": worst_case_usd(instances, retry_overhead),
        "worst_case_assumptions": f"first prompt = 2 x approx_tokens + measured overhead; retry prompt adds "
                                  f"{REPLY_EST_PER_TOKEN} estimator tokens per max_tokens and the retry template; "
                                  f"max_tokens out on every call; {MAX_SCHEMA_RETRIES} retry per (instance, model)",
        "run_once": True,
    }


def amendment_1_settings(model: str, settings: dict[str, Any]) -> list[str]:
    """A model's request settings are amendment 1's (``MODEL_SETTINGS``)."""
    return [] if settings == MODEL_SETTINGS.get(model) else [f"model_settings_not_amendment_1:{model}"]


def validate_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    """Problems that make the plan unrunnable (codes only)."""
    problems = preflight.identity_problems(plan, EXPERIMENT, split_sha256)
    problems += preflight.model_problems(sorted({c["model"] for c in plan.get("calls_per_instance", [])}),
                                         lambda m: (plan.get("models") or {}).get(m) or {}, amendment_1_settings)
    if plan.get("max_schema_retries") != MAX_SCHEMA_RETRIES or plan.get("baselines") != list(BASELINES):
        problems.append("baselines_or_retries_changed")
    pr = plan.get("prompt") or {}
    if bad_prompt := preflight.prompt_problem(pr, root):
        problems.append(bad_prompt)
    else:
        template = prompt_mod.load_template(root / pr["path"])
        if prompt_mod.retry_overhead_tokens(template) != pr.get("retry_overhead_tokens_est"):
            problems.append("retry_overhead_mismatch")
    wc = plan.get("worst_case_usd") or {}
    recomputed = worst_case_usd(plan.get("instances", []), pr.get("retry_overhead_tokens_est", 0), plan.get("max_schema_retries", 0))
    if preflight.worst_case_differs(recomputed, wc):
        problems.append("worst_case_mismatch")
    if wc.get("total", 0) > plan.get("slice_usd", 0):
        problems.append("worst_case_over_slice")
    if plan.get("slice_usd", 0) > min(SLICE_USD, plan.get("sub_budget_usd", 0)):
        problems.append("slice_over_limit")
    return problems


# --- the loop plan ---------------------------------------------------------------------------------------------------

LOOP_PLAN_PATH = paths.ROOT / "prereg" / "m4-dev-plan.json"
R_MAX_RUN = 3
R_MAX_GRID = (1, 2, 3)
N_MAX = 3
B2N_TEMPERATURE = 0.7  # as the spike's GLM samples 1-2 (prereg/owner-ratification.md P6)
B2N_RETRIES = 1  # B2's one V0/V1 retry, as in the baselines run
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
    return blobs.sha256_file(Path(path))


def loop_worst(instances: list[dict[str, Any]], retry_overhead: int, r_max: int = R_MAX_RUN) -> list[float]:
    return [call_worst_usd(GLM, i["prompt_tokens_est"], retry_overhead, r_max) for i in instances]


def b2n_worst(instances: list[dict[str, Any]], retry_overhead: int, n: int) -> float:
    """Samples 1..n-1 of GLM B2 (attempt 0 + one retry each); sample 0 is the baselines run's."""
    per = sum(call_worst_usd(GLM, i["prompt_tokens_est"], retry_overhead, B2N_RETRIES) for i in instances)
    return (n - 1) * per


def build_loop_plan(m3: dict[str, Any], root: Path = paths.ROOT) -> dict[str, Any]:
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
        "m3_plan": {"path": PLAN_FILE, "sha256": sha256_file(root / PLAN_FILE)},
        "instances": instances,
        "model": GLM,
        "settings": dict(MODEL_SETTINGS[GLM]),
        "reference_models": {FAMILIES[m]: m for m in (GLM, DEEPSEEK)},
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


def validate_loop_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    """Problems that make the plan unrunnable (codes only)."""
    problems: list[str] = []
    m3_path = root / PLAN_FILE
    if not m3_path.is_file() or sha256_file(m3_path) != (plan.get("m3_plan") or {}).get("sha256"):
        problems.append("m3_plan_changed")
        return problems
    m3 = json.loads(m3_path.read_text())
    problems += preflight.identity_problems(plan, EXPERIMENT, split_sha256)
    if plan.get("model") != GLM or plan.get("settings") != MODEL_SETTINGS[GLM]:
        problems.append("model_or_settings_changed")
    if [i["label"] for i in plan.get("instances", [])] != [i["label"] for i in m3["instances"]]:
        problems.append("instances_not_m3")
    pr = plan.get("prompt") or {}
    if pr != m3["prompt"] or prompt_mod.sha256(root / pr.get("path", "")) != pr.get("sha256"):
        problems.append("prompt_changed")
    rebuilt = build_loop_plan(m3, root)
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
    order = sorted(t for t in coverage if t is not None) + [None]
    return next(t for t in order if coverage[t] >= target - 1e-12)


# --- further single-call baseline plans: a third model on the short documents, all three on the long ones ----------
# Each is the baselines run (B1 and B2: one call, one V0/V1 retry) on other models or instances, run by the same runner
# (``run.run_dev`` with ``validate_baseline_plan``) into a run directory of its own, and charged to the ``diagnosis``
# sub-budget. Instances run in sha256(label) order, so a run its ceiling stops is a fair prefix.

QWEN = "qwen/qwen3.8-flash"
DIAGNOSIS = "diagnosis"
DIAGNOSIS_USD = 0.80  # the sub-budget the owner set for this work
PROBE_ALLOWANCE_USD = 0.01  # kept back from the sub-budget for Qwen's probes (a probe's worst case is < $0.001)
# DeepSeek's settings (reasoning off, 4096 tokens), decided before Qwen's first call. Pre-stated fallback, applied
# only if the probe with these settings is refused: the lowest reasoning effort with max_tokens raised to cover it,
# as was done for GLM (amendment 1).
QWEN_SETTINGS: dict[str, Any] = {"reasoning": {"enabled": False}, "max_tokens": 4096}
QWEN_FALLBACK: dict[str, Any] = {"reasoning": {"effort": "low"}, "max_tokens": 16384}
PROBE_MAX_TOKENS = {"primary": 256, "fallback": 1024}  # as DeepSeek's and GLM's probes
LONG_SHRINK_ORDER = (QWEN, DEEPSEEK)  # dropped first to last when the long plan's worst case does not fit
BASELINE_PLANS = {"qwen-short": ("prereg/qwen-dev-plan.json", "runs/qwen-dev"),
                  "long": ("prereg/long-dev-plan.json", "runs/long-dev")}
FALLBACK_SUFFIX = "-fallback"
SETTINGS_RULE = (f"Qwen runs with {json.dumps(QWEN_SETTINGS, sort_keys=True)} (DeepSeek's settings). Only if its probe "
                 f"with these settings is refused does the fallback apply: {json.dumps(QWEN_FALLBACK, sort_keys=True)} "
                 "(the lowest reasoning effort, max_tokens raised to cover reasoning), written as the plan files "
                 f"with the suffix '{FALLBACK_SUFFIX}' by `utc plan-baselines --qwen-fallback` and recorded as an "
                 "amendment. GLM and DeepSeek keep amendment 1's settings.")
FAILURE_RULE = ("Never retried shorter. A reply cut off at max_tokens (finish_reason length) is scored as it parses "
                "(a hard fail if it does not, after B2's one schema retry). A call that fails for time (the client's "
                "deadline) or any error other than a provider outage leaves its output missing: compile_failed, a hard "
                "fail. A provider outage (an HTTP 5xx or no-endpoint error) is retried later, as for the existing "
                "arms: the run is resumed once with --resume (finished calls replay at $0) only if every failed call "
                "in its summary is an outage, since a resume re-sends every failed call. Whatever is still failed is "
                "scored with --allow-incomplete and counted in the summary.")
SHRINK_RULE = ("If the plan's worst case does not fit min(ceiling, the diagnosis sub-budget's headroom), the "
               "orchestrator runs it with --shrink: its models are dropped in shrink_order (Qwen first, then "
               "DeepSeek) until it fits; the dropped models are written into the run marker and reported as not run.")


def sha_order(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _settings(model: str, qwen: Settings) -> Settings:
    return dict(qwen) if model == QWEN else dict(MODEL_SETTINGS[model])


def worst_by_model(instances: list[dict[str, Any]], models: list[str], settings: Mapping[str, Settings],
                   retry_overhead: int, price_of: PriceOf = price_for) -> dict[str, float]:
    """B2's worst case per model and in total, each model at ``price_of``."""
    by = {m: sum(price_of(m).compile_worst_usd(i["prompt_tokens_est"], settings[m]["max_tokens"], retry_overhead,
                                               MAX_SCHEMA_RETRIES) for i in instances) for m in models}
    return {m: round(v, 6) for m, v in sorted(by.items())} | {"total": round(sum(by.values()), 6)}


def ceil_cents(x: float) -> float:
    return math.ceil(round(x * 100, 6)) / 100


def build_baseline_plans(rows: list[dict[str, Any]], split: dict[str, Any], index: viewer.Index, m3: dict[str, Any], *,
                         descriptor_of: Callable[[dict[str, Any]], Descriptor], holdout_utilities: frozenset[str],
                         root: Path = paths.ROOT, fallback: bool = False) -> dict[str, dict[str, Any]]:
    """The two plans, by name (``BASELINE_PLANS``): Qwen's retry baseline on the baselines plan's 74 short dev
    instances, and the retry baseline of all three models on the dev GT-R instances over the 20k-token limit (passing
    the dev check). The short plan's ceiling is its worst case rounded up to the cent. The long plan's ceiling is the
    sub-budget less the probe allowance: what it may really use is min(ceiling, the sub-budget's headroom when it
    starts, i.e. after the short run's actual spend), which the runner holds its worst case to, dropping models in
    ``shrink_order`` under --shrink. ``holdout_utilities``: counted per plan
    (holdout instances are run, once, like the others, and reported as totals)."""
    qwen = QWEN_FALLBACK if fallback else QWEN_SETTINGS
    template = prompt_mod.load_template(root / PROMPT_PATH)
    ro = prompt_mod.retry_overhead_tokens(template)
    keys = ("label", "eiaid", "doc_sha256", "complexity", "approx_tokens", "n_pages", "prompt_tokens_est")
    short = sorted(({k: i[k] for k in keys} for i in m3["instances"]), key=lambda i: sha_order(i["label"]))
    dev = preflight.gtr_on(rows, split, "dev")
    over = [r for r in dev if preflight.group_of(r) == "long"]
    probe = {"instances": [{"label": r["label"], "eiaid": r["eiaid"], "doc_sha256": r["doc_sha256"]} for r in over]}
    refused = {b["label"] for b in check_dev(probe, split, index)}
    chosen = sorted((r for r in over if r["label"] not in refused), key=lambda r: sha_order(r["label"]))
    long = [{k: r[k] for k in keys[:-1]} | {"prompt_tokens_est": first_prompt_est(template, r, descriptor_of(r))}
            for r in chosen]
    common = {"experiment": DIAGNOSIS, "split_sha256": split["sha256"], "baselines": list(BASELINES),
              "max_schema_retries": MAX_SCHEMA_RETRIES, "samples": 1, "order": "sha256(label)",
              "prompt": dict(m3["prompt"]), "versions": dict(m3["versions"]), "v5_source": dict(m3["v5_source"]),
              "sub_budget_usd": DIAGNOSIS_USD, "settings_rule": SETTINGS_RULE, "failure_rule": FAILURE_RULE,
              "run_once": True}
    out: dict[str, dict[str, Any]] = {}
    # the short plan's ceiling is fixed by the primary settings; under the fallback the plan keeps the longest
    # sha256-order prefix whose worst case fits that same ceiling, so it never takes more of the sub-budget
    short_ceiling = ceil_cents(worst_by_model(short, [QWEN], {QWEN: QWEN_SETTINGS}, ro)["total"])
    n_all = len(short)
    while fallback and short and worst_by_model(short, [QWEN], {QWEN: qwen}, ro)["total"] > short_ceiling:
        short = short[:-1]
    sw = worst_by_model(short, [QWEN], {QWEN: qwen}, ro)
    out["qwen-short"] = {
        "plan": "Qwen retry baseline (B1 and B2) on the baselines plan's short dev instances",
        "name": "qwen-short", "run_dir": BASELINE_PLANS["qwen-short"][1], **common,
        "selection": {"rule": "the instances of prereg/m3-dev-plan.json (dev GT-R, document <= doc_token_limit "
                              "tokens, dev check), in sha256(label) order; under Qwen's fallback settings, the longest "
                              "prefix of that order whose worst case fits the ceiling set by the primary settings",
                      "doc_token_limit": DOC_TOKEN_LIMIT, "n": len(short), "of": n_all,
                      "m3_plan_sha256": sha256_file(root / PLAN_FILE),
                      "holdout_instances": sum(str(i["eiaid"]) in holdout_utilities for i in short)},
        "instances": short, "calls_per_instance": [{"model": QWEN, "sample_index": 0, "temperature": 0.0}],
        "models": {QWEN: dict(qwen)},
        "probes": [{"model": QWEN, "variant": v, "reasoning": s["reasoning"], "max_tokens": PROBE_MAX_TOKENS[v]}
                   for v, s in (("primary", QWEN_SETTINGS), ("fallback", QWEN_FALLBACK))],
        "worst_case_usd": sw, "slice_usd": short_ceiling, "shrink_order": [],
    }
    models = [GLM, DEEPSEEK, QWEN]
    settings = {m: _settings(m, qwen) for m in models}
    lw = worst_by_model(long, models, settings, ro)
    out["long"] = {
        "plan": "Retry baseline (B1 and B2) of GLM, DeepSeek and Qwen on the dev instances over the token limit",
        "name": "long", "run_dir": BASELINE_PLANS["long"][1], **common,
        "selection": {"rule": "dev GT-R (status gtr) whose document is over doc_token_limit tokens (the instance "
                              "table's bytes/4 count), passing the dev check; sha256(label) order",
                      "doc_token_limit": DOC_TOKEN_LIMIT, "over_doc_token_limit": len(over),
                      "refused_by_dev_check": len(refused), "n": len(long),
                      "docs": len({r["doc_sha256"] for r in chosen}),
                      "utilities": len({str(r["eiaid"]) for r in chosen}),
                      "approx_tokens_total": sum(int(r["approx_tokens"]) for r in chosen),
                      "approx_tokens_max": max((int(r["approx_tokens"]) for r in chosen), default=0),
                      "holdout_instances": sum(str(r["eiaid"]) in holdout_utilities for r in chosen)},
        "instances": long,
        "calls_per_instance": [{"model": m, "sample_index": 0, "temperature": 0.0} for m in models],
        "models": settings, "worst_case_usd": lw,
        "slice_usd": round(DIAGNOSIS_USD - PROBE_ALLOWANCE_USD, 2),
        "shrink_order": list(LONG_SHRINK_ORDER), "shrink_rule": SHRINK_RULE,
    }
    return out


def shrunk(models: list[str], worst: Mapping[str, float], order: list[str], room: float) -> list[str]:
    """The models dropped, in ``order``, until the rest's summed worst case fits ``room`` (all of ``order`` at most)."""
    dropped: list[str] = []
    for m in order:
        if sum(worst[x] for x in models if x not in dropped) <= room + 1e-9:
            break
        dropped.append(m)
    return dropped


LONG_DOCUMENTS = "long_documents"  # a shrink_order entry that drops long-document instances instead of a model


def fit_long_documents(instances: Sequence[Mapping[str, Any]], worst: Mapping[str, float], room: float, *,
                       shrink: bool, dropped_before: Sequence[str] = ()) -> list[str]:
    """The labels of the long-document instances a run leaves out: those its first start left out (``dropped_before``,
    from its marker), then, under ``shrink``, long ones still owing something, the most expensive first (by worst
    case, then by document size), until the rest's summed worst case fits ``room`` (all of them at most). A job
    that costs nothing (finished, or replayed whole from the cache) is never dropped: leaving it out saves nothing."""
    dropped = list(dropped_before)
    long = sorted((i for i in instances if preflight.group_of(i) == "long" and i["label"] not in dropped
                   and worst.get(i["label"], 0.0) > 0),
                  key=lambda i: (-worst.get(i["label"], 0.0), -int(i["approx_tokens"]), i["label"]))
    for i in long if shrink else ():
        if kept_worst(instances, worst, dropped) <= room:
            break
        dropped.append(i["label"])
    return dropped


def kept_worst(instances: Sequence[Mapping[str, Any]], worst: Mapping[str, float], dropped: Sequence[str]) -> float:
    """The summed worst case of the instances not in ``dropped``: what a run checks against its room."""
    return float(sum(worst.get(i["label"], 0.0) for i in instances if i["label"] not in dropped))


DROPPED_LABELS = "dropped_labels"  # the marker's record of the long-document instances a run left out


def dropped_pins(dropped: Sequence[str]) -> dict[str, str | int]:
    """What a run's marker records of the long-document instances it left out (nothing when none)."""
    return {"dropped_instances": len(dropped), DROPPED_LABELS: ",".join(dropped)} if dropped else {}


def dropped_before(marker: Mapping[str, Any]) -> list[str]:
    """The long-document instances an earlier start of the same run left out, as its marker records them."""
    return [lab for lab in str(marker.get(DROPPED_LABELS, "")).split(",") if lab]


def _calls_problem(calls: Sequence[Mapping[str, Any]],
                   temperature_of: Callable[[str], float | None] | None) -> str | None:
    """A call that is not sample 0 at temperature 0, or (given ``temperature_of``) not at the temperature it pins for
    the call's model; None when every call is."""
    if temperature_of is None:
        bad = any(c.get("sample_index") != 0 or c.get("temperature") != 0.0 for c in calls)
        return "calls_not_sample_0_at_temperature_0" if bad else None
    bad = any(c.get("sample_index") != 0 or "temperature" not in c
              or c["temperature"] != temperature_of(str(c.get("model"))) for c in calls)
    return "calls_not_sample_0_at_pinned_temperature" if bad else None


def single_call_problems(plan: dict[str, Any], root: Path, split_sha256: str, *, experiment: str,
                         settings_ok: Callable[[str, dict[str, Any]], list[str]], limit_usd: float,
                         run_dir_ok: Callable[[str], bool],
                         temperature_of: Callable[[str], float | None] | None = None,
                         worst_fits_slice: bool = True, price_of: PriceOf = price_for) -> list[str]:
    """The rules every further single-call plan shares (codes only): it charges ``experiment`` on the split in use;
    its models are allowed and their settings pass ``settings_ok``; B1 and B2 with one retry, sample 0 at temperature
    0 (or, given ``temperature_of``, at the temperature it pins for the call's model, None meaning none sent),
    instances in sha256(label) order; the prompt is the pinned one; the worst case is the instances' (B2 per model)
    and what is left after the shrink order fits the slice (unless ``worst_fits_slice`` is False: a plan sized from
    measured cost), which fits min(``limit_usd``, the plan's sub-budget); the run directory passes ``run_dir_ok``. The
    worst case is recomputed, at ``price_of``, only when every model can be priced."""
    problems = preflight.identity_problems(plan, experiment, split_sha256)
    models = [c["model"] for c in plan.get("calls_per_instance", [])]
    settings = plan.get("models") or {}
    problems += preflight.model_problems(models, lambda m: settings.get(m) or {}, settings_ok)
    if plan.get("max_schema_retries") != MAX_SCHEMA_RETRIES or plan.get("baselines") != list(BASELINES):
        problems.append("baselines_or_retries_changed")
    if bad_calls := _calls_problem(plan.get("calls_per_instance", []), temperature_of):
        problems.append(bad_calls)
    labels = [i["label"] for i in plan.get("instances", [])]
    if labels != sorted(labels, key=sha_order) or len(set(labels)) != len(labels):
        problems.append("instances_not_in_sha256_order")
    pr = plan.get("prompt") or {}
    if bad_prompt := preflight.prompt_problem(pr, root):
        problems.append(bad_prompt)
    elif (prompt_mod.retry_overhead_tokens(prompt_mod.load_template(root / pr["path"]))
          != pr.get("retry_overhead_tokens_est")):
        problems.append("retry_overhead_mismatch")
    priced = not any(p.startswith("model_not_allowed:") for p in problems)
    if priced and all("max_tokens" in (settings.get(m) or {}) for m in models):
        recomputed = worst_by_model(plan.get("instances", []), models, settings,
                                    pr.get("retry_overhead_tokens_est", 0), price_of)
        if recomputed != plan.get("worst_case_usd"):
            problems.append("worst_case_mismatch")
        order = list(plan.get("shrink_order") or [])
        if not set(order) <= set(models) or len(order) >= len(models):
            problems.append("shrink_order_invalid")
        elif worst_fits_slice and sum(recomputed[m] for m in models if m not in order) > plan.get("slice_usd", 0):
            problems.append("worst_case_over_slice_after_shrink")
    if plan.get("slice_usd", 1e9) > min(limit_usd, plan.get("sub_budget_usd", 0)):
        problems.append("slice_over_limit")
    if not run_dir_ok(str(plan.get("run_dir", ""))):
        problems.append("run_dir_invalid")
    return problems


def validate_baseline_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    """Problems that make a further baseline plan unrunnable (codes only)."""
    def allowed(m: str, s: dict[str, Any]) -> list[str]:
        ok = s in (QWEN_SETTINGS, QWEN_FALLBACK) if m == QWEN else s == MODEL_SETTINGS.get(m)
        return [] if ok else [f"model_settings_not_pinned:{m}"]

    def own_dir(d: str) -> bool:
        return d.startswith("runs/") and d not in ("runs/m3-dev", "runs/m4-dev") and "/" not in d[5:]

    return single_call_problems(plan, root, split_sha256, experiment=DIAGNOSIS, settings_ok=allowed,
                                limit_usd=DIAGNOSIS_USD, run_dir_ok=own_dir)
