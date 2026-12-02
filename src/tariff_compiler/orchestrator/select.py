"""Selection among candidates and V4 disagreement (spec §8.1 selection rule, §10.2 V4), two families only.

* **Equivalence** = the §13.0 scoring contract between two candidates (``contract.score`` with symmetric sizing:
  panel bills within eps, probe differentials within eps_d, bill-immaterial differences equivalent by design).
* **Behavioural clusters** = connected components of that relation among the *runnable* candidates (a candidate
  that fails V0 or does not project to a runnable program has no bills and joins no cluster). Known limitation
  (pre-registered, spec §8.1): components can chain (A~B, B~C, A!~C).
* **Selection**: the largest cluster wins; ties go to the fewest V2 failures (the cluster's best member), then the
  cheapest model, then candidate order. Inside the winning cluster the representative is chosen by the same keys
  (V2 failures, cheapest model, order). With two candidates that disagree the result is always a tie (hillclimb
  §2.3), so the tie-break decides. Reason codes: ``single``, ``majority``, ``tie:v2_failures``,
  ``tie:cheapest_model``, ``tie:order``, ``no_runnable_candidate``.
* **V4** in integer tolerance units (spec §10.2): ``d(a, b) = 0`` if equivalent, else ``max(1, floor(ratio))`` where
  ratio = max(panel |Δbill|/ε, probe |Δdiff|/ε_d); no runnable program on either side or an engine error = worst
  (``inf``). A reference-family item is compared with the members of the *other* families: ``V4 = max d``. Any other
  item (an escalated output) gets the mean over leave-one-family-out groups of the group's max d. Invalid members
  are excluded; no valid comparator = worst. With GLM and DeepSeek only this is **two-family V4**: one comparator
  (hillclimb §2.3). A same-model second sample is a proxy reported beside it, never mixed in.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from tariff_compiler.llm.models import ModelNotAllowed, price_for

if TYPE_CHECKING:
    from tariff_compiler.engine.contract import ProbeContext
    from tariff_compiler.engine.engine import BillEngine

WORST = math.inf

# Ordering only ("cheapest model", spec §8.1), never a reservation: the guard's roster for the two allowed models,
# the spec §14.2 list ((in, out) $ per 1M tokens; ranked by in + out) for the others, which are never called
# (hillclimb §2.1).
SPEC_PRICES = {"qwen/qwen3.8-flash": (0.15, 0.47), "openai/gpt-6.1-terra": (1.00, 5.00),
               "openai/gpt-6.1-terra:batch": (0.50, 2.50), "anthropic/claude-opus-5.5": (4.00, 20.00)}
SPEC_LIST_PRICE = {m: usd_in + usd_out for m, (usd_in, usd_out) in SPEC_PRICES.items()}


def price_rank(model: str) -> float:
    try:
        p = price_for(model)
        return p.usd_per_m_in + p.usd_per_m_out
    except ModelNotAllowed:
        return SPEC_LIST_PRICE.get(model, math.inf)


@dataclass(frozen=True)
class Candidate[P = None]:
    """One program competing in selection. ``P`` is what the caller keeps with it (the orchestrator: the attempt and
    its verification); selection never reads it."""
    id: str  # e.g. "system:cheap", "ref:deepseek", "s1"
    model: str
    family: str
    canon: dict[str, Any] | None  # runnable canonical program, or None
    v2_failures: int
    order: int  # last-resort tie-break: lower first
    reference: bool = False
    payload: P | None = None

    @property
    def runnable(self) -> bool:
        return self.canon is not None


Verdict = Callable[[dict[str, Any], dict[str, Any]], tuple[bool, float]]  # (a_canon, b_canon) -> (equivalent, ratio)


class Comparator:
    """§13.0 equivalence and tolerance-unit disagreement between candidates, memoized per unordered pair of ids.

    ``verdict(a_canon, b_canon) -> (equivalent, ratio)``; the real one is ``contract_verdict``; tests pass a table."""

    def __init__(self, verdict: Verdict) -> None:
        self._verdict = verdict
        self._memo: dict[frozenset[str], tuple[bool, float]] = {}

    def _pair(self, a: Candidate[object], b: Candidate[object]) -> tuple[bool, float]:
        if not a.runnable or not b.runnable:
            return False, WORST
        k = frozenset((a.id, b.id))
        if k not in self._memo:
            self._memo[k] = self._verdict(a.canon, b.canon)  # type: ignore[arg-type]
        return self._memo[k]

    def equivalent(self, a: Candidate[object], b: Candidate[object]) -> bool:
        return self._pair(a, b)[0]

    def d(self, a: Candidate[object], b: Candidate[object]) -> float:
        return tolerance_units(*self._pair(a, b))


def tolerance_units(equivalent: bool, ratio: float) -> float:
    """V4's quantization of one comparison (spec §10.2): 0 if equivalent, worst for an infinite ratio, else
    ``max(1, floor(ratio))``. A caller with no equivalence of its own passes ``ratio <= 1``."""
    if equivalent:
        return 0.0
    if math.isinf(ratio):
        return WORST
    return float(max(1, math.floor(ratio)))


def contract_verdict(engine: BillEngine, ctx: ProbeContext) -> Verdict:
    from tariff_compiler.engine.contract import score
    from tariff_compiler.engine.engine import EngineError

    def verdict(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, float]:
        try:
            v = score(engine, a, b, ctx, symmetric_sizing=True)
        except EngineError:
            return False, WORST
        return v.correct, v.disagreement
    return verdict


def clusters[P](cands: Sequence[Candidate[P]], cmp: Comparator) -> list[list[Candidate[P]]]:
    """Connected components of the equivalence among runnable candidates, each in candidate order."""
    run = sorted((c for c in cands if c.runnable), key=lambda c: c.order)
    parent = list(range(len(run)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(run)):
        for j in range(i + 1, len(run)):
            if cmp.equivalent(run[i], run[j]):
                parent[find(j)] = find(i)
    groups: dict[int, list[Candidate[P]]] = {}
    for i, c in enumerate(run):
        groups.setdefault(find(i), []).append(c)
    return list(groups.values())


def _member_key(c: Candidate[object]) -> tuple[int, float, int]:
    return c.v2_failures, price_rank(c.model), c.order


def _cluster_key(g: Sequence[Candidate[object]]) -> tuple[int, int, float, int]:
    best = min(g, key=_member_key)
    return -len(g), *_member_key(best)


@dataclass
class Selection[P]:
    selected: Candidate[P] | None
    reason: str
    clusters: list[list[str]] = field(default_factory=list)  # candidate ids per cluster, winner first

    def cluster_of(self, cid: str) -> list[str]:
        return next((g for g in self.clusters if cid in g), [])


TIE_REASONS = ("tie:v2_failures", "tie:cheapest_model", "tie:order")


def select[P](cands: Sequence[Candidate[P]], cmp: Comparator) -> Selection[P]:
    groups = sorted(clusters(cands, cmp), key=_cluster_key)
    if not groups:
        return Selection(None, "no_runnable_candidate")
    ids = [[c.id for c in g] for g in groups]
    winner = min(groups[0], key=_member_key)
    if len(groups) == 1:
        return Selection(winner, "single" if len(groups[0]) == 1 else "majority", ids)
    a, b = _cluster_key(groups[0]), _cluster_key(groups[1])
    if a[0] != b[0]:
        reason = "majority"
    else:
        reason = TIE_REASONS[next((i for i in (1, 2) if a[i] != b[i]), 3) - 1]
    return Selection(winner, reason, ids)


def v4(item: Candidate[object], pool: Sequence[Candidate[object]], cmp: Comparator,
       reference_families: Sequence[str]) -> float:
    """Two-family V4 of ``item`` against the other candidates in ``pool`` (see the module docstring). An item of a
    reference family is compared with the members of the other reference families; any other item with the mean of
    the leave-one-family-out groups."""
    others = [c for c in pool if c is not item and c.runnable and c.family in reference_families]
    if item.family in reference_families:
        return max((cmp.d(item, c) for c in others if c.family != item.family), default=WORST)
    groups = []
    for left_out in sorted(set(reference_families)):
        valid = [c for c in others if c.family != left_out]
        if valid:
            groups.append(max(cmp.d(item, c) for c in valid))
    if not groups:
        return WORST
    return sum(groups) / len(groups)
