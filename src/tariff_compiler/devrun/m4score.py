"""$0 derivation and scoring of the loop dev runs (repair loop and B2-n): replies come from the response cache, bills
from PySAM.

Every configuration is re-run from the cache by the same code that made the calls (``CacheSender``: a request the
run never made is a counted ``cache_miss``, never a call):

* **B1 / B2, both models**: the baselines run's records (``devrun.score``'s rules).
* **Repair loop** at R_max = r: the orchestrator with the repair-loop configuration replayed with R_max = r (a prefix of
  the paid R_MAX_RUN run). ``derive`` applies the plan's rules: R_max (most correct, tie -> smaller) and then n for
  B2-n.
* **B2-n**: GLM B2 samples 0..n-1 (sample 0 = the baselines run's), behavioural-majority selection with the fewest-V2-
  failures tie-break (``orchestrator.select``).
* **Full system, dev proxy** (two families, no escalation: the mid model is not allowed): the GLM loop at the
  chosen R_max with V5 on, fan-out to the DeepSeek reference (the baselines run's DeepSeek B2, cache), selection, V4
  against tau_v4. It is a replay of calls made by the repair loop run (V5 off), so a V5-driven repair (or any request)
  that run never made is not sent: the instance ends ``Abstain(replay_cache_miss)`` with its best guess so far (plan
  procedure ``full_system``). Misses are counted per row, left out of tau_v4's coverage and never picked as a trace.
  tau_v4 follows the plan's rule from a replay with no bound; the reported row is the replay at the chosen tau.

Per item (instance x configuration), against the GT program (importer -> IR -> P): ``status`` (the scoring contract,
full coverage: everything but ``correct`` is wrong), hard fail, V2 failures, two-family V4 (vs the other family's
baseline B2 sample 0; worst when that member is not runnable), V5 flag, ``S = (hard_fail, V2 failures, V4, V5)`` and
``S' = (hard_fail, V4, V5)``, list-price $ (cached calls counted). Selective accuracy at 80% coverage ranks items by a
score (lower first) and accepts the strictest threshold reaching 80% (ties enter together; the achieved coverage is
reported). AUROCs are over runnable items only, errors = incorrect. Dev, descriptive, Wilson intervals on item counts,
not clustered by utility.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Literal, NotRequired, TypedDict

from tariff_compiler.bench.plan import DEEPSEEK, GLM
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.compiler.baselines import Attempt, CacheSender, final_attempt, list_usd
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.devrun.plan import FAMILIES, DevPlan, LoopInstance, LoopPlan, Settings
from tariff_compiler.devrun.run import SavedLoop, glm_tier, loop_config, saved_attempts
from tariff_compiler.devrun.score import RowIds, Score, ScoreFields, score_one
from tariff_compiler.engine.canon import NotScorable
from tariff_compiler.engine.contract import ProbeContext
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.ir.importer import ImportFailed
from tariff_compiler.ir.model import Meta
from tariff_compiler.ir.project import ProjectionError
from tariff_compiler.ir.roundtrip import ir_leg
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.llm.models import price_for
from tariff_compiler.llm.template import Descriptor
from tariff_compiler.orchestrator.machine import (
    REPLAY_CACHE_MISS,
    Config,
    Limits,
    Member,
    Orchestrator,
    Outcome,
    OutcomeRecord,
    ReferenceSet,
)
from tariff_compiler.orchestrator.select import Candidate, Comparator, contract_verdict, select, v4
from tariff_compiler.orchestrator.trace import jsonable
from tariff_compiler.runs import preflight, stats
from tariff_compiler.runs.stats import pct
from tariff_compiler.verify.checks import InstanceVerifier, check
from tariff_compiler.verify.v5 import V5Status, v5

REF_FAMILIES = list(FAMILIES.values())
CONFIGS = (f"B1|{GLM}", f"B1|{DEEPSEEK}", f"B2|{GLM}", f"B2|{DEEPSEEK}", "loop", "B2-n", "full_system")
TARGET_COVERAGE = 0.80


# --- what the scorer writes -------------------------------------------------------------------------------------------
# The items (``items.jsonl``), the derivation (``derivation.json``) and the tau choice are JSON records whose keys the
# golden files and the frozen tests hold as dicts; each format is typed here, once.

class _ConfigKeys(RowIds):
    config: str  # one of ``CONFIGS``


class UnscoredRow(_ConfigKeys):
    """A configuration with no score: no GT program (``gt_unavailable``, with its reason) or not run (``not_run``)."""

    status: Literal["gt_unavailable", "not_run"]
    reason: NotRequired[str]


class RunInfo(TypedDict, total=False):
    """What a configuration's run reports beside its score: the orchestrator's decision (loop, full system) or the
    selection among the B2-n samples."""

    decision: str
    decision_reason: str
    replay_cache_miss: bool  # key = ``REPLAY_CACHE_MISS``: the replay needed a call the run never made
    reached_select: bool
    v4_at_select: float | None
    b2n_selected: str
    b2n_selection: str
    b2n_clusters: list[list[str]]
    b2n_samples_with_output: int


class _ScoredConfig(_ConfigKeys, ScoreFields, RunInfo):
    """A configuration's output scored against the GT program, with its $, two-family V4 and the scores
    ``S = (hard_fail, V2 failures, V4, V5)`` and ``S' = (hard_fail, V4, V5)``."""

    model: str
    usd: float
    v4: float  # infinite (written "worst") when the comparator is missing or not runnable
    S_prime: list[float]


class SameModelProxy(TypedDict, total=False):
    v4_same_model_proxy: float  # GLM B2 only: V4 against B2-n sample 1, reported beside two-family V4


class ConfigRow(_ScoredConfig, SameModelProxy):
    """A scored configuration row as ``items.jsonl`` holds it."""


Row = ConfigRow | UnscoredRow


class ScoredItem(TypedDict):
    """One instance's rows, one per configuration, and (when it has a GT program) the two replayed outcomes."""

    label: str
    rows: list[Row]
    loop_outcome: NotRequired[OutcomeRecord]
    full_outcome: NotRequired[OutcomeRecord]


class Derivation(TypedDict):
    """R_max and n by the plan's rules (``derive``)."""

    r_max_grid: list[int]
    correct_by_r: dict[str, int]
    loop_mean_usd_by_r: dict[str, float]
    r_max: int
    loop_mean_usd: float
    b2_glm_mean_usd: float
    n: int | None
    n_max: int
    b2n_runnable: bool
    b2n_estimated_mean_usd: float | None
    cache_misses: dict[str, int]
    replay_differs_from_run: list[str]  # tune labels only once the command has applied the holdout lock
    instances: int
    rule: str
    # added by the command that writes it (``commands.derive_n``, ``commands.m4_score``)
    loop_commit: NotRequired[str | None]
    record_replay: NotRequired[dict[str, Any]]
    replay_differs_from_run_holdout_withheld: NotRequired[int]


class TauChoice(TypedDict):
    """tau_v4 by the plan's rule (``choose_tau``)."""

    tau_v4: float | None
    coverage_by_tau: dict[str, float]
    instances_in_coverage: int
    replay_cache_miss: int  # key = ``REPLAY_CACHE_MISS``: instances left out of the coverage
    rule: str


ScoreField = Literal["S", "S_prime"]


@dataclass
class Inst:
    """An instance as the replays score it. ``plan`` is the loop plan's instance entry as the file holds it: the replay
    check (``replay_keys.py``, frozen with this class, ``replay_loop`` and ``Sources``) builds ``Inst`` from that JSON
    and passes the plan's JSON to ``replay_loop``. The scorer reads the entry through ``instance``."""

    plan: dict[str, Any]
    gt: dict[str, Any] | None  # canonical GT program, None if unavailable
    gt_reason: str
    ctx: ProbeContext
    pages: list[str]
    meta: Meta | None
    eia: float | None
    first: list[dict[str, str]]

    @property
    def label(self) -> str:
        label: str = self.plan["label"]
        return label

    @cached_property
    def instance(self) -> LoopInstance:
        """The plan entry, parsed."""
        return LoopInstance.from_json(self.plan)


@dataclass
class Sources:
    """The saved call records the replays and the scorer read. The maps hold each record as saved (the replay check,
    ``replay_keys.py``, frozen with this class, builds ``Sources`` from them); the scorer reads them only through the
    parsed views below, each parsed once."""

    cache: ResponseCache
    m3: dict[tuple[str, str], dict[str, Any]]  # (label, model) -> baselines-run record (sample 0), reply text replayed
    loop: dict[str, dict[str, Any]]  # label -> loop record
    b2n: dict[tuple[str, int], dict[str, Any]] = field(default_factory=dict)  # (label, sample) -> B2-n record
    misses: Counter[str] = field(default_factory=Counter)

    @cached_property
    def m3_attempts(self) -> dict[tuple[str, str], list[Attempt]]:
        """(label, model) -> the attempts of the baselines run's B2 job (sample 0)."""
        return {k: saved_attempts(r) for k, r in self.m3.items()}

    @cached_property
    def b2n_attempts(self) -> dict[tuple[str, int], list[Attempt]]:
        """(label, sample) -> the attempts of a B2-n sample's B2 job."""
        return {k: saved_attempts(r) for k, r in self.b2n.items()}

    @cached_property
    def loop_reasons(self) -> dict[str, list[str]]:
        """label -> the reason of every transition the paid loop run made."""
        return {label: [t["reason"] for t in SavedLoop.from_json(r).outcome["transitions"]]
                for label, r in self.loop.items()}


def build_insts(plan: dict[str, Any], template: dict[str, str], *, gt_for: Callable[[str], dict[str, Any]],
                pages_for: Callable[[str], list[str]], panel_for: Callable[[str], Any], meta_for: Callable[[str], Meta | None],
                eia_price_for: Callable[[Any, str], float | None],
                descriptor_for: Callable[[str], Descriptor]) -> list[Inst]:
    """Each instance's inputs: the V4 reference set and every replay and score built on it take their prompts from
    here, so an oracle plan is refused (``oracle_not_a_system``) before anything is read."""
    preflight.refuse_oracle(plan)
    out = []
    for p in plan["instances"]:
        record = gt_for(p["label"])
        try:
            gt, why = ir_leg(record), ""
        except (ImportFailed, ProjectionError, NotScorable) as e:
            gt, why = None, f"gt:{getattr(e, 'reason', type(e).__name__)}"
        pages = pages_for(p["doc_sha256"])
        out.append(Inst(p, gt, why, ProbeContext.build(panel_for(record["sector"]), record), pages, meta_for(p["label"]),
                        eia_price_for(p["eiaid"], record["sector"]),
                        prompt_mod.build_messages(template, descriptor_for(p["label"]), pages)))
    return out


# --- replays ----------------------------------------------------------------------------------------------------------
# ``derive``, ``choose_tau`` and ``score_instance`` take the plans as parsed once by their caller.

def replay_h1(inst: Inst, src: Sources, settings: Settings, template: dict[str, str], r_max: int) -> Outcome:
    """The repair loop at ``r_max`` repairs, replayed from the cache with GLM's request ``settings``."""
    send = CacheSender(src.cache, GLM, settings, 0.0, 0)
    out = Orchestrator(loop_config(r_max, inst.instance.loop_worst_usd), [glm_tier(send, settings)], template,
                       inst.first, InstanceVerifier(inst.pages, inst.meta), label=inst.label).run()
    src.misses[f"loop:r{r_max}"] += send.misses
    return out


def replay_loop(inst: Inst, src: Sources, plan: Mapping[str, Any], template: dict[str, str], r_max: int) -> Outcome:
    """``replay_h1`` from the loop plan's JSON: the replay check (``replay_keys.py``, frozen) calls it so."""
    return replay_h1(inst, src, plan["settings"], template, r_max)


def replay_full(inst: Inst, src: Sources, plan: LoopPlan, ref_settings: Mapping[str, Settings],
                template: dict[str, str], r_max: int, tau: float | None, engine: BillEngine) -> Outcome:
    """``ref_settings``: each reference model's request settings, as the baselines plan pinned them."""
    def v5_status(canon: dict[str, Any]) -> V5Status:
        return v5(engine, canon, inst.ctx, inst.eia).status

    verify = InstanceVerifier(inst.pages, inst.meta, v5_status)
    send = CacheSender(src.cache, GLM, plan.settings, 0.0, 0)
    ref_senders = {m: CacheSender(src.cache, m, ref_settings[m], 0.0, 0) for m in (GLM, DEEPSEEK)}
    members = []
    for model, ref_send in ref_senders.items():
        p = price_for(model)
        members.append(Member(family=FAMILIES[model], model=model, send=ref_send, usd_per_m_in=p.usd_per_m_in,
                              usd_per_m_out=p.usd_per_m_out, max_tokens=ref_send.settings["max_tokens"]))
    refs = ReferenceSet(members, template, inst.first, inst.meta, verify, plan.retry_overhead)
    ref_calls, ref_usd = refs.worst([FAMILIES[DEEPSEEK]])
    cfg = Config("full_system", r_max, v4=True, v5=True, tau_v4=tau,
                 limits=Limits(1 + r_max + ref_calls, inst.instance.loop_worst_usd + ref_usd, plan_mod.WALL_CLOCK_S))
    out = Orchestrator(cfg, [glm_tier(send, plan.settings)], template, inst.first, verify, references=refs,
                       comparator=Comparator(contract_verdict(engine, inst.ctx)), label=inst.label).run()
    src.misses["full_system"] += send.misses + sum(r.misses for r in ref_senders.values())
    return out


def _cost(model: str, atts: list[Attempt]) -> float:
    price = price_for(model)
    return sum(list_usd(price, a) for a in atts)


def _canon(a: Attempt | None, meta: Meta | None) -> dict[str, Any] | None:
    """The reply's runnable canonical program, or None."""
    return None if a is None else check(a.content, a.finish_reason, meta, None).canon


# --- derivation of R_max and n ----------------------------------------------------------------------------------------

def _correct(inst: Inst, a: Attempt | None, engine: BillEngine) -> bool:
    if inst.gt is None:
        return False
    return score_one(a, gt=inst.gt, ctx=inst.ctx, pages=inst.pages, meta=inst.meta, engine=engine,
                     eia_price=inst.eia).status == "correct"


def derive(plan: LoopPlan, insts: list[Inst], src: Sources, template: dict[str, str], engine: BillEngine
           ) -> Derivation:
    grid = list(plan.loop.r_max_grid)
    correct: dict[int, int] = {}
    usd: dict[int, float] = {}
    replay_differs = []
    for r in grid:
        outs = [replay_h1(i, src, plan.settings, template, r) for i in insts]
        correct[r] = sum(_correct(i, o.best_attempt, engine) for i, o in zip(insts, outs, strict=True))
        usd[r] = sum(o.usd for o in outs) / len(outs)
        if r == plan.loop.r_max_run:  # the replay of the full run must retrace the paid run
            for i, o in zip(insts, outs, strict=True):
                if [t["reason"] for t in o.transitions] != src.loop_reasons[i.label]:
                    replay_differs.append(i.label)
    r_star = plan_mod.choose_r_max(correct)
    b2_mean = sum(_cost(GLM, src.m3_attempts.get((i.label, GLM), [])) for i in insts) / len(insts)
    n = plan_mod.derive_n(usd[r_star], b2_mean)
    return {"r_max_grid": grid, "correct_by_r": {str(r): correct[r] for r in grid},
            "loop_mean_usd_by_r": {str(r): round(usd[r], 9) for r in grid}, "r_max": r_star,
            "loop_mean_usd": round(usd[r_star], 9), "b2_glm_mean_usd": round(b2_mean, 9), "n": n,
            "n_max": plan.b2n.n_max, "b2n_runnable": n is not None and n <= plan.b2n.n_max,
            "b2n_estimated_mean_usd": None if n is None else round(n * b2_mean, 9),
            "cache_misses": dict(src.misses), "replay_differs_from_run": replay_differs, "instances": len(insts),
            "rule": plan.procedures["r_max"] + " " + plan.procedures["n"]}


# --- scoring ----------------------------------------------------------------------------------------------------------

def b2n_output(inst: Inst, src: Sources, n: int, cmp: Comparator) -> tuple[Attempt | None, float, RunInfo]:
    """(selected sample's B2 output, $ of all n samples, selection info)."""
    finals, cost, cands = [], 0.0, []
    for s in range(n):
        atts = src.m3_attempts.get((inst.label, GLM), []) if s == 0 else src.b2n_attempts.get((inst.label, s), [])
        cost += _cost(GLM, atts)
        a = final_attempt(atts, "B2")
        finals.append(a)
        checked = None if a is None else check(a.content, a.finish_reason, inst.meta, inst.pages)
        canon = None if checked is None else checked.canon
        v2f = 0 if checked is None or checked.v2 is None else checked.v2.failures
        cands.append(Candidate(f"s{s}", GLM, FAMILIES[GLM], canon, v2f, order=s, payload=a))
    sel = select(cands, cmp)
    chosen = sel.selected or cands[0]
    return chosen.payload, cost, {"b2n_selected": chosen.id, "b2n_selection": sel.reason, "b2n_clusters": sel.clusters,
                                  "b2n_samples_with_output": sum(a is not None for a in finals)}


@dataclass(frozen=True)
class InstanceOutputs:
    """An instance's scored item and, per scored configuration, the output it scored and that output's score (the
    error breakdown reads both; ``items.jsonl`` holds the item only)."""

    item: ScoredItem
    outputs: Mapping[str, Attempt | None] = field(default_factory=dict)
    scores: Mapping[str, Score] = field(default_factory=dict)


def score_instance(inst: Inst, src: Sources, plan: LoopPlan, m3plan: DevPlan, template: dict[str, str],
                   engine: BillEngine, *, r_max: int, n: int | None, tau: float | None) -> ScoredItem:
    """``m3plan``: the baselines plan, whose settings the reference models' replays send with."""
    return score_instance_outputs(inst, src, plan, m3plan, template, engine, r_max=r_max, n=n, tau=tau).item


def score_instance_outputs(inst: Inst, src: Sources, plan: LoopPlan, m3plan: DevPlan, template: dict[str, str],
                           engine: BillEngine, *, r_max: int, n: int | None, tau: float | None) -> InstanceOutputs:
    """``score_instance``, keeping each configuration's output and score beside the item."""
    label, eiaid, complexity = inst.label, inst.instance.eiaid, inst.instance.complexity
    if inst.gt is None:
        return InstanceOutputs({"label": label, "rows": [
            UnscoredRow(label=label, eiaid=eiaid, complexity=complexity, config=c, status="gt_unavailable",
                        reason=inst.gt_reason) for c in CONFIGS]})
    cmp = Comparator(contract_verdict(engine, inst.ctx))
    m3 = {m: src.m3_attempts.get((inst.label, m), []) for m in (GLM, DEEPSEEK)}
    outputs: dict[str, tuple[str, Attempt | None, float, RunInfo]] = {}
    for m in (GLM, DEEPSEEK):
        outputs[f"B1|{m}"] = (m, final_attempt(m3[m], "B1"), _cost(m, m3[m][:1]), {})
        outputs[f"B2|{m}"] = (m, final_attempt(m3[m], "B2"), _cost(m, m3[m]), {})
    loop = replay_h1(inst, src, plan.settings, template, r_max)
    outputs["loop"] = (GLM, loop.best_attempt, loop.usd, {"decision": loop.decision, "decision_reason": loop.reason,
                                                          REPLAY_CACHE_MISS: loop.reason == REPLAY_CACHE_MISS})
    if n is not None and all((inst.label, s) in src.b2n for s in range(1, n)):
        a, cost, info = b2n_output(inst, src, n, cmp)
        outputs["B2-n"] = (GLM, a, cost, info)
    full = replay_full(inst, src, plan, m3plan.settings, template, r_max, tau, engine)
    bg = full.best_guess
    outputs["full_system"] = (bg.model if bg else GLM, full.best_attempt, full.usd,
                              {"decision": full.decision, "decision_reason": full.reason, "reached_select": full.selection is not None,
                               "v4_at_select": full.v4, REPLAY_CACHE_MISS: full.reason == REPLAY_CACHE_MISS})
    scores = {c: score_one(outputs[c][1], gt=inst.gt, ctx=inst.ctx, pages=inst.pages, meta=inst.meta, engine=engine,
                           eia_price=inst.eia) for c in CONFIGS if c in outputs}
    # the reference set: each family's baseline B2 output (sample 0), as its B2 row scored it
    refs = [Candidate(f"ref:{FAMILIES[m]}", m, FAMILIES[m], scores[f"B2|{m}"].canon, 0, order=k, reference=True)
            for k, m in enumerate((GLM, DEEPSEEK))]
    rows: list[Row] = []
    for c in CONFIGS:
        if c not in outputs:
            rows.append(UnscoredRow(label=label, eiaid=eiaid, complexity=complexity, config=c, status="not_run"))
            continue
        model, _, cost, info = outputs[c]
        scored = scores[c]
        item = Candidate(c, model, FAMILIES[model], scored.canon, scored.v2_failures, order=99)
        d4 = v4(item, refs, cmp, REF_FAMILIES)
        hf, v2f, v5f = int(scored.hard_fail), scored.v2_failures, int(scored.v5_flag)
        proxy: SameModelProxy = {}
        if c == f"B2|{GLM}" and (inst.label, 1) in src.b2n:
            s1 = _canon(final_attempt(src.b2n_attempts[(inst.label, 1)], "B2"), inst.meta)
            proxy["v4_same_model_proxy"] = cmp.d(item, Candidate("s1", GLM, FAMILIES[GLM], s1, 0, order=1))
        row = ConfigRow(label=label, eiaid=eiaid, complexity=complexity, config=c, model=model, usd=round(cost, 9),
                        **info, **scored.to_json(), v4=d4, S_prime=[hf, d4, v5f], **proxy)
        row["S"] = [hf, v2f, d4, v5f]  # with V4 (``Score.to_json``'s S has none)
        rows.append(row)
    item: ScoredItem = {"label": inst.label, "rows": rows, "loop_outcome": loop.as_dict(), "full_outcome": full.as_dict()}
    return InstanceOutputs(item, {c: o[1] for c, o in outputs.items()}, scores)


def tau_population(outcomes: list[Outcome]) -> list[Outcome]:
    """The instances tau_v4's coverage is over: every replay that did not need a call the run never made."""
    return [o for o in outcomes if o.reason != REPLAY_CACHE_MISS]


def tau_coverage(outcomes: list[Outcome]) -> dict[float | None, float]:
    """coverage(tau) = share of instances reaching Select with V4 <= tau (None: reaching Select), over
    ``tau_population`` (replay cache misses are left out of numerator and denominator and counted separately)."""
    pop = tau_population(outcomes)
    n = len(pop)
    cov: dict[float | None, float] = {}
    for t in plan_mod.TAU_GRID:
        k = sum(o.selection is not None and (t is None or (o.v4 is not None and o.v4 <= t)) for o in pop)
        cov[t] = k / n if n else 0.0
    return cov


def choose_tau(plan: LoopPlan, m3plan: DevPlan, insts: list[Inst], src: Sources, template: dict[str, str],
               engine: BillEngine, r_max: int) -> TauChoice:
    outs = [replay_full(i, src, plan, m3plan.settings, template, r_max, None, engine) for i in insts]
    cov = tau_coverage(outs)
    tau = plan_mod.choose_tau(cov)
    return {"tau_v4": tau, "coverage_by_tau": {str(k): round(v, 4) for k, v in cov.items()},
            "instances_in_coverage": len(tau_population(outs)), REPLAY_CACHE_MISS: len(outs) - len(tau_population(outs)),
            "rule": plan.procedures["tau_v4"]}


# --- summaries ----------------------------------------------------------------------------------------------------------

def _key(field: ScoreField) -> Callable[[ConfigRow], tuple[float, ...]]:
    return lambda r: tuple(float(x) for x in r[field])


def selective(rows: list[ConfigRow], field: ScoreField, target: float = TARGET_COVERAGE) -> dict[str, Any] | None:
    """Accuracy on the items whose score is <= the strictest threshold that covers >= ``target`` of the items."""
    if not rows:
        return None
    key = _key(field)
    n = len(rows)
    for t in sorted({key(r) for r in rows}):
        acc = [r for r in rows if key(r) <= t]
        if len(acc) / n >= target - 1e-12:
            return {"coverage": round(len(acc) / n, 4), "threshold": jsonable(list(t)),
                    "accuracy": stats.rate(sum(r["status"] == "correct" for r in acc), len(acc))}
    return None


def curve(rows: list[ConfigRow], field: ScoreField) -> list[dict[str, Any]]:
    key = _key(field)
    n = len(rows)
    pts = []
    for t in sorted({key(r) for r in rows}):
        acc = [r for r in rows if key(r) <= t]
        k = sum(r["status"] == "correct" for r in acc)
        pts.append({"threshold": jsonable(list(t)), "coverage": round(len(acc) / n, 4), "k": k, "n": len(acc),
                    "selective_accuracy": round(k / len(acc), 4)})
    return pts


def _auroc(rows: list[ConfigRow], score: Callable[[ConfigRow], Any]) -> dict[str, Any]:
    run = [r for r in rows if r["status"] in ("correct", "incorrect")]
    a = stats.auroc([score(r) for r in run], [r["status"] == "incorrect" for r in run])
    return {"auroc": None if a is None else round(a, 4), "items": len(run), "errors": sum(r["status"] == "incorrect" for r in run)}


def _scored(rows: list[Row]) -> list[ConfigRow]:
    return [r for r in rows if r["status"] != "gt_unavailable" and r["status"] != "not_run"]


def summarize(items: list[ScoredItem]) -> dict[str, Any]:
    by: dict[str, list[Row]] = defaultdict(list)
    for it in items:
        for r in it["rows"]:
            by[r["config"]].append(r)
    table: dict[str, Any] = {}
    for c in CONFIGS:
        rs = _scored(by.get(c, []))
        if not rs:
            table[c] = {"n": 0, "not_run": sum(r["status"] == "not_run" for r in by.get(c, []))}
            continue
        t = {"n": len(rs), "correct_at_full_coverage": stats.rate(sum(r["status"] == "correct" for r in rs), len(rs)),
             "hard_fail": stats.rate(sum(bool(r["hard_fail"]) for r in rs), len(rs)),
             "usd_per_instance": round(sum(r["usd"] for r in rs) / len(rs), 9),
             "selective_at_80_S": selective(rs, "S"), "selective_at_80_S_prime": selective(rs, "S_prime"),
             "auroc_S": _auroc(rs, _key("S")), "auroc_S_prime": _auroc(rs, _key("S_prime")),
             "auroc_v4_two_family": _auroc(rs, lambda r: r["v4"]),
             "reasons": dict(sorted(Counter(r["reason"] for r in rs).items()))}
        if any(REPLAY_CACHE_MISS in r for r in rs):  # rows replayed through the orchestrator (loop, full system)
            t[REPLAY_CACHE_MISS] = sum(bool(r.get(REPLAY_CACHE_MISS)) for r in rs)
        if any("v4_same_model_proxy" in r for r in rs):
            t["auroc_v4_same_model_proxy"] = _auroc([r for r in rs if "v4_same_model_proxy" in r],
                                                    lambda r: r["v4_same_model_proxy"])
        if c == "full_system":
            acc = [r for r in rs if r.get("decision") == "accept"]
            t["accepted"] = {"coverage": stats.rate(len(acc), len(rs)),
                             "accuracy": stats.rate(sum(r["status"] == "correct" for r in acc), len(acc)),
                             "decisions": dict(sorted(Counter(f"{r['decision']}:{r['decision_reason']}" for r in rs).items()))}
            t["risk_coverage_S"], t["risk_coverage_S_prime"] = curve(rs, "S"), curve(rs, "S_prime")
        if c == "loop":
            t["risk_coverage_S"], t["risk_coverage_S_prime"] = curve(rs, "S"), curve(rs, "S_prime")
        if c == "B2-n":
            t["selection_reasons"] = dict(sorted(Counter(r["b2n_selection"] for r in rs).items()))
        table[c] = t
    utilities = len({it["rows"][0]["eiaid"] for it in items if it["rows"]})
    out: dict[str, Any] = jsonable({"instances": len(items), "utilities": utilities, "table": table})
    return out


def _sel(s: dict[str, Any] | None) -> str:
    return "—" if not s else f"{pct(s['accuracy'])} at {100 * s['coverage']:.0f}%"


def _au(a: dict[str, Any] | None) -> str:
    return "—" if not a or a.get("auroc") is None else f"{a['auroc']:.3f} ({a['errors']}/{a['items']})"


LABELS = {f"B1|{GLM}": "B1 GLM", f"B1|{DEEPSEEK}": "B1 DeepSeek", f"B2|{GLM}": "B2 GLM", f"B2|{DEEPSEEK}": "B2 DeepSeek",
          "loop": "Repair loop (GLM, H1)", "B2-n": "B2-n (GLM)",
          "full_system": "Full system, dev proxy (two families, no escalation, V5 repairs not run)"}


def render(summary: dict[str, Any], derivation: Derivation, tau: TauChoice, meta: dict[str, Any]) -> str:
    t = summary["table"]
    lines = [
        "# Loop dev results: repair loop, B2-n and the full system on dev GT-R (generated by `utc m4-dev-score`, $0)",
        "",
        f"Instances {summary['instances']} in {summary['utilities']} utilities (the single-call baselines' dev "
        f"instances). Runs: {meta.get('runs')}. Cache misses during replay: {meta.get('cache_misses')}.",
        "",
        "Dev only, descriptive: Wilson 95% on item counts, not clustered by utility. Two models only: "
        "**two-family V4** (one cross-family comparator, not the design's two); no Qwen; no escalation to mid (the "
        "guard refuses it), so the full system abstains where the design would escalate. $ = list price from reported "
        "usage, cached calls counted. Selective accuracy at 80%: items ranked by the score, the strictest threshold "
        "covering >= 80% (achieved coverage shown). AUROC over runnable items (errors/items).",
        "",
        f"Pre-registered dev parameters (prereg/m4-dev-plan.json): R_max = **{derivation.get('r_max')}** "
        f"(correct by R_max {derivation.get('correct_by_r')}; loop mean $ by R_max {derivation.get('loop_mean_usd_by_r')}); "
        f"n = **{derivation.get('n')}** (loop mean ${derivation.get('loop_mean_usd')}, GLM B2 mean "
        f"${derivation.get('b2_glm_mean_usd')}); tau_v4 = **{tau.get('tau_v4')}** (coverage by tau "
        f"{tau.get('coverage_by_tau')} over {tau.get('instances_in_coverage')} instances; "
        f"{tau.get(REPLAY_CACHE_MISS)} replay cache misses left out).",
        "",
        "**Full system = dev proxy** (plan procedure `full_system`): a $0 replay of the repair loop run's calls with "
        "V5 on. "
        "A repair V5 would ask for (or any request) that run never made is not sent: the instance abstains with "
        f"`{REPLAY_CACHE_MISS}` and outputs its best guess so far. Those instances are counted in the "
        "\"Replay misses\" column, left out of tau_v4's coverage and never picked as a trace. Selection at the cheap "
        "tier with two families: the system candidate reaches Select only when clean (0 V2 failures) and GLM is the "
        "cheaper model, so every two-way disagreement is a tie the system candidate wins; the DeepSeek reference is "
        "never the full system's output on dev and selection does not change it.",
        "",
        "| Config | n | Correct @ full coverage | Hard-fail | $ / instance | Sel. acc. @80% (S) | Sel. acc. @80% (S') "
        "| AUROC S | AUROC S' | AUROC two-family V4 | Replay misses |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in CONFIGS:
        r = t.get(c, {})
        if not r.get("n"):
            lines.append(f"| {LABELS[c]} | not run | | | | | | | | | |")
            continue
        misses = r.get(REPLAY_CACHE_MISS)
        lines.append(f"| {LABELS[c]} | {r['n']} | {pct(r['correct_at_full_coverage'])} | {pct(r['hard_fail'])} | "
                     f"{r['usd_per_instance']:.6f} | {_sel(r['selective_at_80_S'])} | {_sel(r['selective_at_80_S_prime'])} | "
                     f"{_au(r['auroc_S'])} | {_au(r['auroc_S_prime'])} | {_au(r['auroc_v4_two_family'])} | "
                     f"{'—' if misses is None else misses} |")
    fs = t.get("full_system", {})
    if fs.get("n"):
        lines += ["", f"Full system decisions at tau_v4 = {tau.get('tau_v4')}: accepted {pct(fs['accepted']['coverage'])}, "
                      f"accuracy on accepted {pct(fs['accepted']['accuracy'])}; {fs['accepted']['decisions']}."]
    g = t.get(f"B2|{GLM}", {})
    if g.get("auroc_v4_same_model_proxy"):
        lines += ["", f"Same-model proxy (GLM B2 sample 0 vs sample 1, never mixed into two-family V4): AUROC "
                      f"{_au(g['auroc_v4_same_model_proxy'])}."]
    for c in ("loop", "full_system"):
        r = t.get(c, {})
        if r.get("n"):
            lines += ["", f"Risk–coverage on dev, {LABELS[c]} (coverage → selective accuracy):", "",
                      "| Score | Points |", "| --- | --- |"]
            for f, name in (("risk_coverage_S", "S"), ("risk_coverage_S_prime", "S'")):
                pts = ", ".join(f"{100 * p['coverage']:.0f}% → {100 * p['selective_accuracy']:.1f}%" for p in r[f])
                lines.append(f"| {name} | {pts} |")
    lines += ["", "Reason codes per config:", ""]
    for c in CONFIGS:
        if t.get(c, {}).get("n"):
            lines.append(f"- {LABELS[c]}: {t[c]['reasons']}")
    return "\n".join(lines) + "\n"

