"""Why the verifiers miss: every wrong runnable output that the citation check (V2) or two-family cross-model
agreement (V4) let through, sorted into one of three classes by rules fixed before they were run:

* ``departs_from_pinned``: the verifier did not do what its pinned text says (a bug; fixed only with a failing
  invented fixture and an amendment, otherwise listed for the owner);
* ``malformed_citation``: the model's citation is too loose to pin a value (a prompt matter);
* ``behaves_as_pinned``: the verifier did what it is pinned to do and the error is outside what it checks (a finding
  for the owner).

**A V2 miss** is an ``incorrect`` (runnable, scored) output with no V2 failure. In order:

1. ``departs_from_pinned`` / ``presence_recheck_disagrees``: a nonzero constant cited with op ``identity`` that V2
   passed, where a second, independent reading of the pinned rule finds no match: the quote's whitespace-separated
   tokens in order on the cited page, and the value equal to a number in the located quote as printed, or in the
   constant's own currency when the number carries a cents mark (``¢`` or "cents"). Only that clause is re-read; the
   keyword-class clause uses the shared lexicon and is not re-implemented.
2. ``behaves_as_pinned`` / ``structural_error``: every reason code of the output is structural (``wrong_period``,
   ``wrong_season``, ``wrong_tier``, ``missing_component``): V2 checks values against their quotes, not where a value
   applies.
3. ``malformed_citation`` / ``over_broad_quote``: a span of the output quotes more than ``MAX_SUM_SPAN_NUMBERS`` (8)
   numbers, the limit the pinned sum rule puts on one summand (amendment 3): such a quote holds many candidate
   values and does not pin the one cited.
4. ``behaves_as_pinned`` / ``value_on_page``: the wrong value is printed in its quote in the field's keyword class
   (for example a sibling schedule's price, or a rider added to a base price).

**A V4 miss** is an ``incorrect`` output whose two-family V4 is 0 (equivalent, under the scoring contract with
symmetric sizing, to the other family's baseline B2 output). In order:

1. ``departs_from_pinned`` / ``agreement_recheck_disagrees``: re-scoring the output against that comparator with the
   contract (``contract.score``, symmetric sizing) does not find them equivalent, or there is no runnable comparator.
2. ``behaves_as_pinned`` / ``families_agree_on_wrong``: the comparator is wrong too (a correlated error), or
   ``within_tolerance_of_right``: the comparator is right and the output sits within tolerance of it while failing
   against GT (tolerance is not transitive; the pinned known limitation).

``malformed_citation`` never applies to V4.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any

from tariff_compiler import holdout
from tariff_compiler.compiler.baselines import Attempt
from tariff_compiler.devrun.plan import FAMILIES
from tariff_compiler.engine.contract import ProbeContext, score
from tariff_compiler.engine.engine import BillEngine, EngineError
from tariff_compiler.ir.model import Constant, Meta, constants
from tariff_compiler.runs import stats
from tariff_compiler.verify.checks import check
from tariff_compiler.verify.v2 import MAX_SUM_SPAN_NUMBERS

STRUCTURAL = frozenset({"wrong_period", "wrong_season", "wrong_tier", "missing_component"})
CLASSES = ("departs_from_pinned", "malformed_citation", "behaves_as_pinned")
# a number as printed: 1,234.5 / 0.0765 / .0765 (prices are often printed "$.0765"), with an optional cents mark
_NUMBER = re.compile(r"(?<![\d.])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(\s*(?:¢|cents?\b))?", re.I)

Miss = dict[str, Any]


def _numbers(text: str) -> list[tuple[Decimal, bool]]:
    """(value, cents mark) of each number in ``text``."""
    out = []
    for m in _NUMBER.finditer(text):
        try:
            out.append((Decimal(m.group(1).replace(",", "")), bool(m.group(2))))
        except InvalidOperation:
            continue
    return out


def _located(quote: str, page: str) -> bool:
    return bool(quote.split()) and " ".join(quote.split()) in " ".join(page.split())


def presence_holds(c: Constant, pages: Sequence[str]) -> bool:
    """The pinned presence clause, read independently of ``verify/v2.py``, for one identity-cited constant."""
    v = Decimal(repr(c.value)).normalize()
    for s in c.provenance.spans:
        if not 1 <= s.page <= len(pages) or not _located(s.quote, pages[s.page - 1]):
            continue
        for x, cents in _numbers(s.quote):
            dollars = x / 100 if cents else x
            own = dollars * 100 if c.unit.startswith("¢") else dollars
            if x.normalize() == v or own.normalize() == v:
                return True
    return False


def v2_miss(row: Mapping[str, Any], attempt: Attempt | None, meta: Meta | None, pages: Sequence[str]) -> Miss | None:
    """The class of a V2 miss (``None`` if the row is not one)."""
    if row["status"] != "incorrect" or (row.get("v2") or {}).get("failures", 1) != 0 or attempt is None:
        return None
    checked = check(attempt.content, attempt.finish_reason, meta, list(pages))
    program = checked.parsed.program
    assert program is not None and checked.v2 is not None  # an incorrect verdict needs a parsed, checked program
    recheck = [path for path, _, c in constants(program) if c.value != 0 and c.provenance.op == "identity"
               and checked.v2.by_path.get(path) == "ok" and not presence_holds(c, pages)]
    if recheck:
        return {"class": "departs_from_pinned", "detail": "presence_recheck_disagrees", "constants": len(recheck)}
    if set(row["codes"]) <= STRUCTURAL:
        return {"class": "behaves_as_pinned", "detail": "structural_error"}
    if any(len(_numbers(s.quote)) > MAX_SUM_SPAN_NUMBERS for _, _, c in constants(program) for s in c.provenance.spans):
        return {"class": "malformed_citation", "detail": "over_broad_quote"}
    return {"class": "behaves_as_pinned", "detail": "value_on_page"}


def v4_miss(row: Mapping[str, Any], canon: dict[str, Any] | None, comparators: Sequence[tuple[dict[str, Any] | None, str]],
            ctx: ProbeContext, engine: BillEngine) -> Miss | None:
    """The class of a V4 miss (``None`` if the row is not one). ``comparators``: the other family's baseline B2
    canonical program and its status against GT, for each other reference family."""
    if row["status"] != "incorrect" or row.get("v4") != 0 or canon is None:
        return None
    valid = [(c, st) for c, st in comparators if c is not None]
    try:
        agree = bool(valid) and all(score(engine, c, canon, ctx, symmetric_sizing=True).correct for c, _ in valid)
    except EngineError:
        agree = False
    if not agree:
        return {"class": "departs_from_pinned", "detail": "agreement_recheck_disagrees"}
    if all(st != "correct" for _, st in valid):
        return {"class": "behaves_as_pinned", "detail": "families_agree_on_wrong"}
    return {"class": "behaves_as_pinned", "detail": "within_tolerance_of_right"}


def comparators_for(model: str, b2: Mapping[str, tuple[dict[str, Any] | None, str]]) -> list[tuple[dict[str, Any] | None, str]]:
    """The other reference families' baseline B2 (canonical program, status) for an output of ``model``; ``b2`` is by
    model."""
    return [v for m, v in b2.items() if FAMILIES[m] != FAMILIES[model]]


def summarize(rows: list[Mapping[str, Any]], lock: holdout.Lock) -> dict[str, Any]:
    """The committed result: per verifier, the misses by class and detail (counts and Wilson shares of that
    verifier's misses, holdout included), tune misses by ID, holdout misses counted, and the owner list (every
    ``departs_from_pinned``, tune by ID)."""
    out: dict[str, Any] = {
        "about": "Dev verifier misses of the existing dev runs, from `utc error-breakdown` ($0): each incorrect output "
                 "that the citation check (V2) or two-family cross-model agreement (V4) let through, sorted by the "
                 "rules in diagnosis/misses.py. IDs, codes and counts only; tune items listed, holdout counted. Shares "
                 "are dev, Wilson 95% on output counts, not clustered by utility.",
        "label": "dev",
        "incorrect_outputs": sum(r["status"] == "incorrect" for r in rows),
    }
    for v in ("v2", "v4"):
        misses = [r for r in rows if r.get(f"{v}_miss")]
        n = len(misses)
        tune, withheld = lock.tune_only(misses, lambda r: r["eiaid"])
        classes = Counter(r[f"{v}_miss"]["class"] for r in misses)
        details = Counter(f"{r[f'{v}_miss']['class']}/{r[f'{v}_miss']['detail']}" for r in misses)
        out[v] = {"misses": n, "by_class": {c: stats.rate(classes[c], n) for c in CLASSES if classes[c]},
                  "by_detail": dict(sorted(details.items())),
                  "by_config": dict(sorted(Counter(r["config"] for r in misses).items())),
                  "items": [{"label": r["label"], "config": r["config"], **r[f"{v}_miss"]}
                            for r in sorted(tune, key=lambda r: (r["label"], r["config"]))],
                  "holdout_withheld": withheld}
    departs = [(v, r) for v in ("v2", "v4") for r in rows if (r.get(f"{v}_miss") or {}).get("class") == "departs_from_pinned"]
    tune_departs, held = lock.tune_only(departs, lambda vr: vr[1]["eiaid"])
    out["for_owner"] = {"departs_from_pinned": [{"verifier": v, "label": r["label"], "config": r["config"],
                                                 "detail": r[f"{v}_miss"]["detail"]} for v, r in tune_departs],
                        "departs_from_pinned_holdout_withheld": held}
    return out
