"""Scoring of the spike's replies ($0: replies come from the response cache, bills from PySAM).

Per reply: parse (reason-coded) -> ``canonicalize`` (``unscorable:<reason>``) -> ``contract.score`` against the GT
record (the scoring contract; bill-immaterial errors are correct and counted) -> ``correct`` / ``incorrect``. Anything
that does not reach a verdict is ``compile_failed`` and counts as incorrect at full coverage.

Signals (with two model families):
- **V2 (citation check):** every scored number needs a citation whose quote is on the cited page (whitespace
  collapsed) and contains the value in a recognized form (as printed, or cents printed for a dollar value); with a
  declared ``"op": "sum"`` 2-3 numbers in the quote may sum to it (V2's arithmetic path). ``V2 failures`` = scored
  numbers without a passing citation. The keyword-neighbourhood clause of V2 is not checked here.
- **Two-family V4:** GLM sample 0 vs DeepSeek sample 0, ``compare`` with symmetric sizing, quantized to integer
  tolerance units (0 = within tolerance, else floor of the ratio); no valid comparator = worst (``inf``). It is
  the same value for both items. A GLM sample-1 comparison is reported beside it as a same-model proxy only.
- **Closed-book recall** (contamination control): the share of GT's nonzero scored constants (rates, tier maxima, fixed
  and minimum charges, after unit canonicalization) whose value the closed-book reply puts in the same field: the same
  component and tier index at some hour (month for flat demand) where GT's period uses it. It needs no bill: it is
  computed from the canonical reply whether or not PySAM runs. A parsed reply that does not canonicalize (e.g. a
  malformed schedule) is scored on its fixed and minimum charges only (``scalar_charges``; its rates and maxima count as
  missed), and the number of such replies is reported beside the rate (``parsed_not_canonicalizable``).
- **convention_mismatch** (a base-convention error, e.g. a rider added into a price): an incorrect runnable reply whose
  structure matches GT (same tier maxima at every hour) and whose every differing price exceeds GT's by a sum of one or
  two numbers printed in the document.
"""

from __future__ import annotations

import bisect
import itertools
import math
from collections import Counter, defaultdict
from collections.abc import Callable
from decimal import Decimal
from typing import Any, Literal, NotRequired, TypedDict

from tariff_compiler.bench import lexicon as lx
from tariff_compiler.bench.plan import DEEPSEEK, GLM
from tariff_compiler.engine.canon import NotScorable, canonicalize
from tariff_compiler.engine.contract import ProbeContext, Profile, compare, score
from tariff_compiler.engine.engine import BillEngine, EngineError
from tariff_compiler.orchestrator.select import tolerance_units
from tariff_compiler.runs import stats
from tariff_compiler.spike.parse import scored_numbers
from tariff_compiler.spike.run import Arm, Key, SavedCall, SavedReply, SpikePlan

WORST = math.inf
COMPONENTS = (("energy", "energyratestructure"), ("demand_tou", "demandratestructure"), ("demand_flat", "flatdemandstructure"))
REL, ABS = 1e-9, 1e-9
EXPLAIN_TOL = 5e-7  # "exactly explain": a delta and its on-page sum agree to the 6th decimal


# --- V2 ------------------------------------------------------------------------------------------------------

def _norm(s: str) -> str:
    return " ".join(s.split())


def check_citation(value: float, cit: dict[str, Any], pages: list[str]) -> str:
    page, quote = cit.get("page"), cit.get("quote")
    if not isinstance(page, int) or isinstance(page, bool) or not 1 <= page <= len(pages):
        return "bad_page"
    if not isinstance(quote, str) or not quote.strip():
        return "no_quote"
    if _norm(quote) not in _norm(pages[page - 1]):
        return "quote_not_on_page"
    occ = lx.occurrences([quote])
    target = lx.to_decimal(value)
    if any(target in (o.value, o.dollars()) for o in occ):
        return "ok"
    if cit.get("op") == "sum":
        for vals in ([o.value for o in occ], [o.dollars() for o in occ]):
            for r in (2, 3):
                if any(sum(c, Decimal(0)) == target for c in itertools.combinations(vals, r)):
                    return "ok"
    return "value_not_in_quote"


class V2Check(TypedDict):
    numbers: int  # scored numbers in the reply
    failures: int  # of those, without a passing citation
    codes: dict[str, int]  # check code -> count


def v2_check(program: dict[str, Any], citations: list[dict[str, Any]], pages: list[str]) -> V2Check:
    by_path: dict[str, dict[str, Any]] = {}
    for c in citations:
        if isinstance(c.get("path"), str):
            by_path.setdefault(c["path"], c)
    codes: Counter[str] = Counter()
    for path, value in scored_numbers(program):
        cit = by_path.get(path)
        codes["no_citation" if cit is None else check_citation(value, cit, pages)] += 1
    n = sum(codes.values())
    return {"numbers": n, "failures": n - codes["ok"], "codes": dict(sorted(codes.items()))}


# --- closed-book recall ----------------------------------------------------------------------------------

def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=REL, abs_tol=ABS)


def gt_constants(record: dict[str, Any]) -> list[tuple[str, int | None, int | None, str, float]]:
    """(component, period, tier, kind, canonical value) of every nonzero scored constant in the GT record."""
    c = canonicalize(record)
    out: list[tuple[str, int | None, int | None, str, float]] = []
    for comp in ("fixed_monthly", "min_monthly"):
        if c[comp]:
            out.append((comp, None, None, "amount", c[comp]))
    for comp, key in COMPONENTS:
        for p, tiers in enumerate(record.get(key) or []):
            for t, tier in enumerate(tiers):
                rate = c[comp]["tiers"][p][t][1]
                if rate:
                    out.append((comp, p, t, "rate", rate))
                if tier.get("max") is not None and float(tier["max"]):
                    out.append((comp, p, t, "max", float(tier["max"])))
    return out


def _cells(canon: dict[str, Any], comp: str, p: int) -> list[tuple[Any, ...]]:
    part = canon[comp]
    if comp == "demand_flat":
        return [(m,) for m in range(12) if part["months"][m] == p]
    return [(d, m, h) for d in ("weekday", "weekend") for m in range(12) for h in range(24) if part[d][m][h] == p]


def _tiers_at(canon: dict[str, Any] | None, comp: str, cell: tuple[Any, ...]) -> list[tuple[float, float]] | None:
    part = (canon or {}).get(comp)
    if not part:
        return None
    if comp == "demand_flat":
        return part["tiers"][part["months"][cell[0]]]
    d, m, h = cell
    return part["tiers"][part[d][m][h]]


def scalar_charges(program: dict[str, Any]) -> dict[str, Any]:
    """The fixed and minimum monthly charges of a program that does not canonicalize as a whole, each through the
    same ``canonicalize`` code on that field and its unit alone (None if that fails); no rate component."""
    out: dict[str, Any] = {"fixed_monthly": None, "min_monthly": None, "energy": None, "demand_tou": None, "demand_flat": None}
    for comp, fields in (("fixed_monthly", ("fixedchargefirstmeter", "fixedchargeunits")),
                         ("min_monthly", ("mincharge", "minchargeunits"))):
        try:
            out[comp] = canonicalize({f: program[f] for f in fields if f in program})[comp]
        except (NotScorable, TypeError, ValueError):
            pass
    return out


def recall(record: dict[str, Any], cand: dict[str, Any] | None) -> tuple[int, int]:
    """(GT constants the candidate reproduces in the same field, GT constants). ``cand`` is canonical, the
    ``scalar_charges`` of a reply that does not canonicalize, or None."""
    gt = canonicalize(record)
    consts = gt_constants(record)
    hits = 0
    for comp, p, t, kind, v in consts:
        if p is None:
            hits += cand is not None and cand.get(comp) is not None and _close(cand[comp], v)
            continue
        idx = 0 if kind == "max" else 1
        hits += any((tb := _tiers_at(cand, comp, cell)) is not None and t < len(tb) and _close(tb[t][idx], v)
                    for cell in _cells(gt, comp, p))
    return hits, len(consts)


# --- convention_mismatch -----------------------------------------------------------------------------------

def _price_pairs(gt: dict[str, Any], cand: dict[str, Any]) -> set[tuple[float, float]] | None:
    """Distinct (GT price, candidate price) pairs that differ at aligned cells; None if the structures differ."""
    pairs: set[tuple[float, float]] = set()
    for comp, _ in COMPONENTS:
        a, b = gt[comp], cand[comp]
        if not a and not b:
            continue
        if not a or not b:
            return None
        cells = [(m,) for m in range(12)] if comp == "demand_flat" else \
            [(d, m, h) for d in ("weekday", "weekend") for m in range(12) for h in range(24)]
        for cell in cells:
            ta, tb = _tiers_at(gt, comp, cell), _tiers_at(cand, comp, cell)
            if ta is None or tb is None or len(ta) != len(tb):
                return None
            for (ma, ra), (mb, rb) in zip(ta, tb, strict=True):
                if not _close(ma, mb):
                    return None
                if not _close(ra, rb):
                    pairs.add((ra, rb))
    for comp in ("fixed_monthly", "min_monthly"):
        if not _close(gt[comp], cand[comp]):
            pairs.add((gt[comp], cand[comp]))
    return pairs


def convention_mismatch(gt: dict[str, Any], cand: dict[str, Any], pages: list[str]) -> bool:
    pairs = _price_pairs(gt, cand)
    if not pairs:
        return False
    vals = sorted({float(o.dollars()) for o in lx.occurrences(pages) if o.dollars() > 0})

    def has(x: float) -> bool:
        i = bisect.bisect_left(vals, x - EXPLAIN_TOL)
        return i < len(vals) and vals[i] <= x + EXPLAIN_TOL

    for ra, rb in pairs:  # a lower candidate price (d < 0) can never match a positive printed sum
        d = rb - ra
        if not (has(d) or any(has(d - v) for v in vals if v < d)):
            return False
    return True


# --- V4 ------------------------------------------------------------------------------------------------------

def v4(engine: BillEngine, a: dict[str, Any] | None, b: dict[str, Any] | None, ctx: ProbeContext) -> float:
    """Disagreement in integer tolerance units: 0 within tolerance, else floor(ratio); worst if either
    side has no runnable program."""
    if a is None or b is None:
        return WORST
    try:
        r = compare(engine, a, b, ctx, symmetric_sizing=True).disagreement
    except EngineError:
        return WORST
    return tolerance_units(r <= 1.0, r)


# --- scoring -------------------------------------------------------------------------------------------------

Status = Literal["correct", "incorrect", "compile_failed"]


class Signals(TypedDict):
    """What a planned call scored: ``reason`` is ``ok`` or why its reply got no verdict. ``_verdict`` gives the fields
    of the reply alone; recall and V4 are added per instance."""

    status: Status
    reason: str
    v2: NotRequired[V2Check]  # open book, once the reply parsed
    bill_immaterial: NotRequired[bool]  # with a verdict
    disagreement_vs_gt: NotRequired[float]  # with a verdict
    convention_mismatch: NotRequired[bool]  # open book, incorrect
    recall_scalars_only: NotRequired[bool]  # closed book, parsed but not canonicalizable
    recall_hits: NotRequired[int]  # closed book
    recall_total: NotRequired[int]  # closed book
    v4_two_family: NotRequired[float]  # GLM and DeepSeek sample 0, open book
    v4_same_model_proxy: NotRequired[float]  # GLM sample 0, open book


class ScoreRow(Signals):
    """One row per planned call (``items.jsonl``): IDs and signals, never text."""

    label: str
    eiaid: int
    complexity: str
    model: str
    arm: Arm
    sample_index: int


def key(label: str, model: str, arm: str, sample: int) -> Key:
    return label, model, arm, sample


def _verdict(arm: Arm, saved: SavedCall | None, gt: dict[str, Any], ctx: ProbeContext, pages: list[str],
             engine: BillEngine) -> tuple[Signals, dict[str, Any] | None, dict[str, Any] | None]:
    """A planned call's verdict, its canonical program if it got a verdict (V4 compares those), and what closed-book
    recall is scored on (the canonical program, the ``scalar_charges`` of one that does not canonicalize, or None)."""
    if saved is None or not isinstance(saved.outcome, SavedReply):
        return {"status": "compile_failed", "reason": f"no_output:{saved.status if saved else 'missing'}"}, None, None
    parsed = saved.outcome.parsed
    if not parsed.ok or parsed.program is None:
        return {"status": "compile_failed", "reason": f"parse:{parsed.reason}"}, None, None
    program = parsed.program
    v2 = v2_check(program, parsed.citations, pages) if arm == "open_book" else None
    verdict_cand = recall_cand = None
    try:
        cand = canonicalize(program)
    except NotScorable as e:
        out: Signals = {"status": "compile_failed", "reason": f"unscorable:{e.reason}"}
        if arm == "closed_book":
            recall_cand, out["recall_scalars_only"] = scalar_charges(program), True
    else:
        recall_cand = cand  # recall needs no bill
        try:
            v = score(engine, gt, cand, ctx)
        except EngineError as e:
            out = {"status": "compile_failed", "reason": f"engine_error:{e.reason}"}
        else:
            verdict_cand = cand
            out = {"status": "correct" if v.correct else "incorrect", "reason": "ok",
                   "bill_immaterial": v.bill_immaterial, "disagreement_vs_gt": round(v.disagreement, 3)}
            if not v.correct and arm == "open_book":
                out["convention_mismatch"] = convention_mismatch(gt, cand, pages)
    if v2 is not None:
        out["v2"] = v2
    return out, verdict_cand, recall_cand


def score_outputs(plan: dict[str, Any], records: list[dict[str, Any]], *, gt_for: Callable[[str], dict[str, Any]],
                  pages_for: Callable[[str], list[str]], panel_for: Callable[[str], list[Profile]],
                  engine: BillEngine) -> list[ScoreRow]:
    """One row per planned call: status, reason, V2, V4, recall, convention flag. Rows carry IDs, never text."""
    p = SpikePlan.from_json(plan)
    saved = {c.key: c for c in map(SavedCall.from_json, records)}
    rows: list[ScoreRow] = []
    for inst in p.instances:
        record = gt_for(inst.label)
        gt = canonicalize(record)
        ctx = ProbeContext.build(panel_for(record["sector"]), record)
        pages = pages_for(inst.doc_sha256)
        canons: dict[Key, dict[str, Any]] = {}
        by_key: dict[Key, ScoreRow] = {}
        for call in p.calls:
            k = key(inst.label, call.model, call.arm, call.sample_index)
            verdict, cand, recall_cand = _verdict(call.arm, saved.get(k), gt, ctx, pages, engine)
            row: ScoreRow = {"label": inst.label, "eiaid": inst.eiaid, "complexity": inst.complexity,
                             "model": call.model, "arm": call.arm, "sample_index": call.sample_index, **verdict}
            if cand is not None:
                canons[k] = cand
            if call.arm == "closed_book":
                row["recall_hits"], row["recall_total"] = recall(record, recall_cand)
            by_key[k] = row
            rows.append(row)
        g0, g1 = key(inst.label, GLM, "open_book", 0), key(inst.label, GLM, "open_book", 1)
        d0 = key(inst.label, DEEPSEEK, "open_book", 0)
        two = v4(engine, canons.get(g0), canons.get(d0), ctx)
        for k in (g0, d0):
            if k in by_key:
                by_key[k]["v4_two_family"] = two
        if g0 in by_key:
            by_key[g0]["v4_same_model_proxy"] = v4(engine, canons.get(g0), canons.get(g1), ctx)
    return rows


def _runnable(r: ScoreRow) -> bool:
    return r["status"] in ("correct", "incorrect")


def _signal(rows: list[ScoreRow], value: Callable[[ScoreRow], float | None]) -> dict[str, Any]:
    """How well a signal (``value``: None on a row that does not carry it) ranks the runnable rows that carry it by
    error, and the error rates of the rows it flags (value > 0) and does not."""
    items = [(r, x) for r in rows if _runnable(r) and (x := value(r)) is not None]
    wrong = [r["status"] == "incorrect" for r, _ in items]
    a = stats.auroc([x for _, x in items], wrong)
    f = [r for r, x in items if x > 0]
    nf = [r for r, x in items if not x > 0]
    return {
        "items": len(items), "errors": sum(wrong), "auroc": round(a, 4) if a is not None else None,
        "error_rate_flagged": stats.rate(sum(r["status"] == "incorrect" for r in f), len(f)),
        "error_rate_not_flagged": stats.rate(sum(r["status"] == "incorrect" for r in nf), len(nf)),
        "above_chance": a is not None and a > 0.5,
    }


def summarize(rows: list[ScoreRow], *, test_instances: int, test_utilities: int) -> dict[str, Any]:
    out: dict[str, Any] = {"instances": len({r["label"] for r in rows}), "utilities": len({r["eiaid"] for r in rows}),
                           "replies": len(rows)}
    groups: dict[str, list[ScoreRow]] = defaultdict(list)
    for r in rows:
        groups[f"{r['model']}|{r['arm']}|s{r['sample_index']}"].append(r)
        groups[f"{r['model']}|{r['arm']}|all"].append(r)
    out["correct_at_full_coverage"] = {g: stats.rate(sum(r["status"] == "correct" for r in v), len(v)) for g, v in sorted(groups.items())}
    out["compile_failed"] = {g: stats.rate(sum(r["status"] == "compile_failed" for r in v), len(v)) for g, v in sorted(groups.items())}
    out["reasons"] = dict(sorted(Counter(r["reason"] for r in rows).items()))
    out["bill_immaterial_correct"] = sum(bool(r.get("bill_immaterial")) for r in rows)
    out["v2"] = _signal(rows, lambda r: r["v2"]["failures"] if "v2" in r else None) | {
        "citation_codes": dict(sorted(sum((Counter(r["v2"]["codes"]) for r in rows if "v2" in r), Counter()).items()))}
    out["v4_two_family"] = _signal(rows, lambda r: r.get("v4_two_family")) | {
        "label": "two-family V4 (GLM vs DeepSeek): one cross-family comparator, not the design's two"}
    out["v4_same_model_proxy"] = _signal(rows, lambda r: r.get("v4_same_model_proxy")) | {
        "label": "same-model proxy (GLM sample 0 vs sample 1); never mixed into two-family V4"}
    cb = [r for r in rows if r["arm"] == "closed_book"]
    out["closed_book_recall"] = stats.rate(sum(r["recall_hits"] for r in cb), sum(r["recall_total"] for r in cb)) | {
        "replies": len(cb), "parsed_not_canonicalizable": sum(bool(r.get("recall_scalars_only")) for r in cb),
        "note": "pooled over constants; not clustered by instance or utility; a reply that parsed but did not "
                "canonicalize is scored on its fixed and minimum charges only"}
    ob = [r for r in rows if r["arm"] == "open_book"]
    wrong_runnable = [r for r in ob if r["status"] == "incorrect"]
    conv = sum(bool(r.get("convention_mismatch")) for r in wrong_runnable)
    out["convention_mismatch"] = {"of_incorrect_runnable": stats.rate(conv, len(wrong_runnable)),
                                  "of_open_book_replies": stats.rate(conv, len(ob))}
    out["power"] = power(rows, test_instances=test_instances, test_utilities=test_utilities)
    return out


def power(rows: list[ScoreRow], *, test_instances: int, test_utilities: int) -> dict[str, Any]:
    """Re-derived MDE (the H1 comparison, McNemar; prereg/owner-ratification.md) and the H4 error-corpus floor
    feasibility, projected from dev to GT-R test."""
    by = {(r["label"], r["model"], r["sample_index"]): r for r in rows if r["arm"] == "open_book"}
    labels = sorted({r["label"] for r in rows})
    util = {r["label"]: r["eiaid"] for r in rows}

    def ok(label: str, model: str, s: int) -> bool | None:
        r = by.get((label, model, s))
        return None if r is None else r["status"] == "correct"

    pairs = [(ok(lab, GLM, 0), ok(lab, GLM, 1)) for lab in labels]
    pairs = [p for p in pairs if None not in p]
    psi = sum(a != b for a, b in pairs) / len(pairs) if pairs else None

    def err(model: str) -> float | None:
        v = [by[(lab, model, 0)]["status"] == "incorrect" for lab in labels if (lab, model, 0) in by]
        return sum(v) / len(v) if v else None

    any_err = [lab for lab in labels
               if any((r := by.get((lab, m, 0))) is not None and r["status"] == "incorrect" for m in (GLM, DEEPSEEK))]
    p_any = len(any_err) / len(labels) if labels else 0.0
    u_share = len({util[lab] for lab in any_err}) / len(set(util.values())) if util else 0.0
    e_glm, e_ds = err(GLM) or 0.0, err(DEEPSEEK) or 0.0
    low = test_instances * p_any
    high = test_instances * (2 * e_glm + e_ds)
    inst_proj, util_proj = test_instances * p_any, test_utilities * u_share
    mde = {}
    for name, p in (("measured_psi", psi), ("psi_0.10", 0.10), ("psi_0.20", 0.20), ("psi_0.30", 0.30)):
        m = stats.mde_mcnemar(test_instances, p) if p else None
        mde[name] = {"psi": round(p, 4) if p is not None else None, "mde": round(m, 4) if m else None}
    return {
        "test_gtr_instances": test_instances, "test_utilities": test_utilities,
        "h1_mde_mcnemar": mde | {"note": "alpha 0.05 two-sided, power 0.8 (Connor 1987); measured psi = GLM sample 0 vs "
                                         "sample 1 discordance on dev (same-model proxy for two configs)"},
        "h4_floor": {
            "floor": {"errors": 60, "instances": 30, "utilities": 15},
            "error_rate_glm_s0": round(e_glm, 4), "error_rate_deepseek_s0": round(e_ds, 4),
            "share_instances_any_error": round(p_any, 4), "share_utilities_any_error": round(u_share, 4),
            "projected_distinct_errors": {"low": round(low, 1), "high": round(high, 1)},
            "projected_error_instances": round(inst_proj, 1), "projected_error_utilities": round(util_proj, 1),
            "feasible_on_gtr_a_alone": low >= 60 and inst_proj >= 30 and util_proj >= 15,
            "note": "stratum (a) on GT-R test only: B2-GLM, B2-DeepSeek, loop-GLM (taken as B2-GLM's error rate). "
                    "low = every config's errors on an instance collapse to one; high = none collapse. GT-P (b) is "
                    "not built yet and only adds errors. Runnable incorrect replies only",
        },
    }
