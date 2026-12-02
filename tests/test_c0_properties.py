"""C0 (hillclimb v10 §12.1 F): property tests for the invariants a refactor could break, protected from
contraction-base on.

Hypothesis, invented programs and requests only, derandomized like the two property tests in ``test_ir.py`` so the
default suite stays deterministic. Each oracle is stated from the spec or a hand-kept model, never from the code's own
output: the importer round trip (spec §7.3), one period per cell (§6), canonicalization as a fixed point (§13.0),
self-scoring and symmetric scoring (§13.0), the ledger's caps (§14.3, hillclimb §2.1), the cache key (§13.1) and
order-free selection (§8.1).
"""

from __future__ import annotations

import copy
import json
import random
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from tariff_compiler.compiler.baselines import SliceExhausted, SliceGuard
from tariff_compiler.engine.canon import INF, NotScorable, canonicalize
from tariff_compiler.engine.contract import ProbeContext, Profile, score
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.ir.expand import expand
from tariff_compiler.ir.importer import import_record
from tariff_compiler.ir.roundtrip import ir_leg, roundtrip
from tariff_compiler.llm.client import CHAT_URL, request_material
from tariff_compiler.llm.ledger import BudgetRefused, Ledger
from tariff_compiler.orchestrator.select import Candidate, Comparator, select

GLM, DS = "z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash"
PROPS = settings(derandomize=True, max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])

# --- invented URDB-shaped records -------------------------------------------------------------------------------------

price_st = st.integers(1, 500).map(lambda c: c / 1000)  # $/kWh, three decimals


@st.composite
def urdb_record(draw: st.DrawFn, max_periods: int = 3) -> dict[str, Any]:
    """A scoreable-shaped energy record: 1-3 periods, flat or two-tier at one shared breakpoint, any 12x24 schedules
    built from a few distinct rows, a fixed charge in $/month or $/day and an optional minimum charge."""
    n = draw(st.integers(1, max_periods))
    two_tier = draw(st.booleans())
    bp = draw(st.sampled_from([200, 500, 1000]))
    struct = [
        [{"rate": draw(price_st), **({"max": bp} if two_tier else {})}]
        + ([{"rate": draw(price_st)}] if two_tier else [])
        for _ in range(n)
    ]
    row_st = st.lists(st.integers(0, n - 1), min_size=24, max_size=24)
    wd_rows, we_rows = draw(st.lists(row_st, min_size=1, max_size=3)), draw(st.lists(row_st, min_size=1, max_size=3))
    wd = [list(wd_rows[draw(st.integers(0, len(wd_rows) - 1))]) for _ in range(12)]
    we = [list(we_rows[draw(st.integers(0, len(we_rows) - 1))]) for _ in range(12)]
    r: dict[str, Any] = {
        "energyratestructure": struct,
        "energyweekdayschedule": wd,
        "energyweekendschedule": we,
        "fixedchargefirstmeter": draw(st.integers(0, 3000)) / 100,
        "fixedchargeunits": draw(st.sampled_from(["$/month", "$/day"])),
    }
    if draw(st.booleans()):
        r |= {"mincharge": draw(st.integers(0, 2000)) / 100, "minchargeunits": "$/month"}
    return r


def as_urdb(canon: dict[str, Any]) -> dict[str, Any]:
    """A canonical program written back as a URDB-shaped record ($/month, $/kWh), so canonicalization can be applied
    a second time. Test-local inverse of the documented canonical shape (canon.canonicalize docstring)."""
    r: dict[str, Any] = {
        "fixedchargefirstmeter": canon["fixed_monthly"],
        "fixedchargeunits": "$/month",
        "mincharge": canon["min_monthly"],
        "minchargeunits": "$/month",
    }
    if canon["energy"] is not None:
        r["energyratestructure"] = [
            [{"rate": p, **({} if mx >= INF else {"max": mx})} for mx, p in period]
            for period in canon["energy"]["tiers"]
        ]
        r["energyweekdayschedule"], r["energyweekendschedule"] = canon["energy"]["weekday"], canon["energy"]["weekend"]
    return r


# 1. importer round trip ----------------------------------------------------------------------------------------------


@PROPS
@given(r=urdb_record())
def test_property_importer_round_trip_is_identical_for_any_lossless_record(r):
    """Spec §7.3: record -> importer -> IR -> P -> canonicalize equals record -> canonicalize."""
    try:
        raw = canonicalize(r)
    except NotScorable:
        assume(False)
    assert ir_leg(r) == raw
    assert roundtrip(r) == "identical"


# 2. one period per cell, through the importer ------------------------------------------------------------------------


@PROPS
@given(r=urdb_record())
def test_property_imported_programs_expand_to_exactly_one_period_per_cell_matching_the_schedules(r):
    """Spec §6: every (daytype, month, hour) cell gets exactly one period, and it is the period the record's own
    schedule names (up to the importer's period names)."""
    imp = import_record(r)
    assert imp.program is not None and not imp.dropped
    names = [p.period for p in imp.program.energy]
    ex = expand(imp.program, names)
    assert ex.ok and not ex.overlap and not ex.uncovered
    for got, want in ((ex.weekday, r["energyweekdayschedule"]), (ex.weekend, r["energyweekendschedule"])):
        # same partition of cells: two cells share a period in the expansion iff they share one in the record
        mapping: dict[int, int] = {}
        for m in range(12):
            for h in range(24):
                assert mapping.setdefault(want[m][h], got[m][h]) == got[m][h]
        assert len(set(mapping.values())) == len(mapping)


# 3. canonicalizing twice equals canonicalizing once ------------------------------------------------------------------


@PROPS
@given(r=urdb_record())
def test_property_canonicalization_is_a_fixed_point(r):
    try:
        once = canonicalize(r)
    except NotScorable:
        assume(False)
    assert canonicalize(as_urdb(once)) == once


# 4. scoring a program against itself, and symmetric scoring ----------------------------------------------------------


@pytest.fixture(scope="module")
def scoring(tmp_path_factory):
    d = tmp_path_factory.mktemp("panel")
    hours = np.arange(8760)
    shapes = {"flat1kw": np.full(8760, 1.0), "evening": 0.5 + 1.0 * ((hours % 24) >= 17) * ((hours % 24) < 21)}
    panel = []
    for name, arr in shapes.items():
        np.save(d / f"{name}.npy", arr)
        panel.append(Profile(name, str(d / f"{name}.npy"), arr))
    with BillEngine(cache_path=tmp_path_factory.mktemp("bills") / "bills.sqlite", workers=2) as engine:
        yield engine, ProbeContext.build(panel)


@settings(
    derandomize=True,
    max_examples=12,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
@given(a=urdb_record(max_periods=2), b=urdb_record(max_periods=2))
def test_property_a_program_scores_correct_against_itself_and_symmetric_sizing_is_symmetric(scoring, a, b):
    """Spec §13.0: identical bills on every panel profile and probe are within any epsilon; with symmetric sizing the
    probe set is built from both programs, so swapping GT and candidate cannot change the verdict or its ratios."""
    engine, ctx = scoring
    try:
        ca, cb = canonicalize(a), canonicalize(b)
    except NotScorable:
        assume(False)
    self_v = score(engine, ca, copy.deepcopy(ca), ctx)
    assert self_v.correct and self_v.panel_ratio == 0.0 and self_v.probe_ratio == 0.0
    ab, ba = score(engine, ca, cb, ctx, symmetric_sizing=True), score(engine, cb, ca, ctx, symmetric_sizing=True)
    assert ab.correct == ba.correct and ab.n_probes == ba.n_probes
    assert ab.panel_ratio == pytest.approx(ba.panel_ratio) and ab.probe_ratio == pytest.approx(ba.probe_ratio)


# 5. the ledger never exceeds a sub-budget or the soft cap ------------------------------------------------------------

op_st = st.one_of(
    st.tuples(
        st.just("reserve"),
        st.sampled_from(["spike", "dev_runs", "unallocated"]),
        st.sampled_from([GLM, DS]),
        st.integers(0, 4000).map(lambda c: c / 100000),
    ),
    st.tuples(st.just("commit"), st.integers(0, 50), st.floats(0.0, 1.0)),
    st.tuples(st.just("error"), st.integers(0, 50)),
    st.tuples(st.just("reconcile"), st.integers(0, 50), st.floats(0.0, 1.0)),
)


@settings(derandomize=True, max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(ops=st.lists(op_st, min_size=1, max_size=40))
def test_property_ledger_never_exceeds_a_sub_budget_or_the_soft_cap(tmp_path_factory, ops):
    """Hillclimb §2.1 rules 2-3 (spec §14.3): with every settlement at or below its reserved worst case, committed +
    held never exceeds the soft cap or any sub-budget, and a reservation is refused exactly when it would. The oracle
    is a hand-kept model of the ledger's rows; a release is an errored call reconciled at a charge <= its reserve."""
    cap = 0.10
    led = Ledger(tmp_path_factory.mktemp("led") / "ledger.sqlite", soft_cap_usd=cap)
    budgets = led.budgets()
    assert sum(budgets.values()) <= cap + 1e-12  # seeded sub-budgets scale down to the lower cap
    rows: list[dict[str, Any]] = []  # model of the ledger: experiment, reserved, status, charged

    def sums(exp: str | None = None) -> tuple[float, float]:
        sel = [r for r in rows if exp is None or r["exp"] == exp]
        return (
            sum(r["charged"] for r in sel if r["status"] == "committed"),
            sum(r["reserved"] for r in sel if r["status"] in ("reserved", "errored")),
        )

    for op in ops:
        if op[0] == "reserve":
            _, exp, model, worst = op
            c, h = sums()
            ec, eh = sums(exp)
            fits = c + h + worst <= cap and ec + eh + worst <= budgets[exp]
            try:
                rid = led.reserve(exp, model, 100, 100, worst)
            except BudgetRefused:
                assert not fits
            else:
                assert fits
                rows.append({"id": rid, "exp": exp, "reserved": worst, "status": "reserved", "charged": 0.0})
        else:
            open_ = [
                r for r in rows if r["status"] in (("reserved",) if op[0] in ("commit", "error") else ("errored",))
            ]
            if op[0] == "commit":
                open_ += [r for r in rows if r["status"] == "errored"]
            if not open_:
                continue
            r = open_[op[1] % len(open_)]
            if op[0] == "commit":
                cost = r["reserved"] * op[2]
                charged = led.commit(
                    r["id"], prompt_tokens=1, completion_tokens=1, computed_cost_usd=cost, provider_cost_usd=None
                )
                assert charged == pytest.approx(cost)
                r |= {"status": "committed", "charged": cost}
            elif op[0] == "error":
                led.mark_errored(r["id"], "http_503")
                r["status"] = "errored"
            else:
                led.reconcile_errored(r["id"], r["reserved"] * op[2], "invented")
                r |= {"status": "committed", "charged": r["reserved"] * op[2]}
        t = led.totals()
        c, h = sums()
        assert (t.committed_usd, t.held_usd) == (pytest.approx(c), pytest.approx(h))
        assert t.committed_usd + t.held_usd <= cap + 1e-9
        for exp, b in budgets.items():
            te = led.totals(exp)
            assert te.committed_usd + te.held_usd <= b + 1e-9


@settings(derandomize=True, max_examples=200, deadline=None)
@given(ops=st.lists(st.tuples(st.booleans(), st.integers(0, 300).map(lambda c: c / 1000)), max_size=40))
def test_property_slice_guard_never_holds_more_than_its_slice(ops):
    """The dev run's slice on top of the ledger: a hold is refused exactly when it would pass the slice; a release
    returns what a hold took."""
    g, held, holds = SliceGuard(0.5), 0.0, []
    for is_hold, usd in ops:
        if is_hold:
            try:
                g.hold(usd)
            except SliceExhausted:
                assert held + usd > 0.5 + 1e-12
            else:
                assert held + usd <= 0.5 + 1e-12
                held += usd
                holds.append(usd)
        elif holds:
            back = holds.pop()
            g.release(back)
            held -= back
        assert g.held_usd == pytest.approx(held) and g.held_usd <= 0.5 + 1e-12


# 6. the cache key ----------------------------------------------------------------------------------------------------

text_st = st.text(st.characters(codec="utf-8"), max_size=30)
FIELDS: dict[str, Any] = {
    "url": st.sampled_from([CHAT_URL, "https://example.invalid/v1/chat"]),
    "model": st.sampled_from([GLM, DS]),
    "messages": st.lists(
        st.fixed_dictionaries({"role": st.sampled_from(["system", "user", "assistant"]), "content": text_st}),
        min_size=1,
        max_size=3,
    ),
    "max_tokens": st.integers(1, 20000),
    "temperature": st.sampled_from([0.0, 0.7, 1.0]),
    "sample_index": st.integers(0, 3),
    "reasoning": st.sampled_from([None, {"effort": "low"}, {"enabled": False}]),
    "response_format": st.sampled_from([None, {"type": "json_object"}]),
}
request_st = st.fixed_dictionaries(FIELDS)


def _req_key(q: dict[str, Any]) -> str:
    return request_material(
        q["url"],
        q["model"],
        q["messages"],
        max_tokens=q["max_tokens"],
        temperature=q["temperature"],
        sample_index=q["sample_index"],
        reasoning=q["reasoning"],
        response_format=q["response_format"],
    )[1]


def _reordered(obj: Any, rng: random.Random) -> Any:
    """The same value with every dict's insertion order shuffled."""
    if isinstance(obj, dict):
        items = list(obj.items())
        rng.shuffle(items)
        return {k: _reordered(v, rng) for k, v in items}
    if isinstance(obj, list):
        return [_reordered(v, rng) for v in obj]
    return obj


@settings(derandomize=True, max_examples=300, deadline=None)
@given(q=request_st, seed=st.integers(0, 2**16), field=st.sampled_from(sorted(FIELDS)), data=st.data())
def test_property_cache_key_is_equal_for_equal_requests_and_differs_when_any_field_differs(q, seed, field, data):
    assert _req_key(_reordered(json.loads(json.dumps(q)), random.Random(seed))) == _req_key(q)
    other = dict(q)
    if field == "messages":
        i = data.draw(st.integers(0, len(q["messages"]) - 1))
        msgs = copy.deepcopy(q["messages"])
        msgs[i]["content"] = data.draw(text_st.filter(lambda s: s != q["messages"][i]["content"]))
        other["messages"] = msgs
    else:
        other[field] = data.draw(FIELDS[field].filter(lambda v: v != q[field]))
    assert _req_key(other) != _req_key(q)


# 7. selection is independent of candidate order ----------------------------------------------------------------------


@settings(derandomize=True, max_examples=300, deadline=None)
@given(n=st.integers(1, 6), data=st.data())
def test_property_selection_gives_the_same_winner_and_clusters_for_any_order_of_the_same_candidates(n, data):
    """Spec §8.1: clusters are the connected components of equivalence; the winner and the reason depend on the
    candidates, not on the order they are listed in (``Candidate.order`` is a property of the candidate)."""
    models = [(GLM, "z-ai"), (DS, "deepseek")]
    cands = []
    for i in range(n):
        model, fam = data.draw(st.sampled_from(models))
        runnable = data.draw(st.booleans()) or i == 0
        cands.append(
            Candidate(f"c{i}", model, fam, {"id": f"c{i}"} if runnable else None, data.draw(st.integers(0, 2)), i)
        )
    eq = {frozenset((f"c{i}", f"c{j}")) for i in range(n) for j in range(i + 1, n) if data.draw(st.booleans())}
    cmp = Comparator(lambda a, b: (frozenset((a["id"], b["id"])) in eq, 0.5))
    base = select(cands, cmp)
    perm = data.draw(st.permutations(cands))
    got = select(perm, cmp)
    assert (got.selected.id if got.selected else None) == (base.selected.id if base.selected else None)
    assert got.reason == base.reason
    assert got.clusters == base.clusters  # each cluster listed in candidate order
