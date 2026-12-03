"""The free measure of retrieval ($0, no model call): how often the top k pages hold the pages where the answer key's
schedule is printed.

**Where the answer key puts its schedule.** The bench stores no page numbers, so they are recomputed here with the
pinned GT-R filter itself (``bench/gtr.py``, unchanged): ``gtr.match`` anchors the URDB record to its document and
gives the region the presence check reads (each page holding a value of the record that is printed only once in the
document, with the pages either side). The answer-key pages are the region's pages that print one of the record's
distinctive values (its prices and charges, ``gtr.distinctive_values``, matched as the filter matches them, cents or
dollars), so a neighbouring page that holds none of them is not counted. An instance whose region prints none of its
values has no answer-key page and is counted apart (``no_answer_pages``).

The answer key grades the pages retrieval picked; it never chooses them (``query.select_pages`` sees the descriptor
and the pages only).

Per instance and k: the answer-key pages in the top k (``hit``) and in all (``of``). Totals per length group
(``short``: document up to the 20k-token limit; ``long``: over; ``all``):

* ``page_recall``: answer-key pages found / answer-key pages, over the group's instances. This is the headline, and
  the one the ``RECALL_FLOOR`` test reads at the largest k;
* ``all_pages``: instances whose every answer-key page is in the top k;
* ``any_page``: instances with at least one in the top k.

Rates carry a Wilson 95% interval on their count (pages are not independent within a document, so the page interval
is narrower than the truth). Holdout instances are in every total and are also given as counts of their own (no rate).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from tariff_compiler.bench import gtr
from tariff_compiler.bench import lexicon as lx
from tariff_compiler.bench.plan import DOC_TOKEN_LIMIT
from tariff_compiler.llm.template import Descriptor
from tariff_compiler.retrieval import query
from tariff_compiler.runs import stats

K_GRID = (3, 5, 10)
RECALL_FLOOR = 0.90  # page recall at the largest k under this: the report says so and lists embeddings for the owner
GROUPS = ("short", "long", "all")


def answer_pages(record: Mapping[str, Any], pages: list[str]) -> list[int]:
    """The 1-based pages of the GT-R region that print one of the record's distinctive values."""
    occ = lx.occurrences(pages)
    region = set(gtr.match(dict(record), pages, occ).region)  # 0-based
    values = gtr.distinctive_values(dict(record))
    return sorted({o.page + 1 for o in occ if o.page in region and any(gtr._eq(o, v) for v in values)})


@dataclass(frozen=True)
class Found:
    """One instance: its length group, whether it is holdout, how many answer-key pages it has, and per k how many of
    them are in the top k."""

    group: str
    holdout: bool
    of: int
    hit: Mapping[int, int]


def found_in_top(descriptor: Descriptor, record: Mapping[str, Any], pages: list[str]) -> tuple[int, dict[int, int]]:
    """(answer-key pages, per k in ``K_GRID`` how many of them the top k pages hold). The top k are picked by
    ``query.select_pages``, the same call the plans use for the pages they send, from the descriptor alone."""
    want = set(answer_pages(record, pages))
    return len(want), {k: len(want & set(query.select_pages(descriptor, pages, k))) for k in K_GRID}


def _totals(found: list[Found], k: int) -> dict[str, Any]:
    counted = [f for f in found if f.of]
    return {"instances": len(found), "no_answer_pages": len(found) - len(counted),
            "page_recall": stats.rate(sum(f.hit[k] for f in counted), sum(f.of for f in counted)),
            "all_pages": stats.rate(sum(f.hit[k] == f.of for f in counted), len(counted)),
            "any_page": stats.rate(sum(f.hit[k] > 0 for f in counted), len(counted))}


def _counts_only(totals: dict[str, Any]) -> dict[str, Any]:
    """The holdout is reported as counts: a rate of its own would be a held-out score that could steer later choices."""
    return {m: {"k": v["k"], "n": v["n"]} if isinstance(v, dict) else v for m, v in totals.items()}


def summarize(found: list[Found]) -> dict[str, Any]:
    """Totals per length group and k, the holdout's own totals, and whether page recall over all instances at the
    largest k is under ``RECALL_FLOOR``."""
    by_group = {g: [f for f in found if g in ("all", f.group)] for g in GROUPS}
    table = {g: {str(k): _totals(fs, k) for k in K_GRID} for g, fs in by_group.items()}
    top = table["all"][str(max(K_GRID))]["page_recall"]
    under = top["rate"] is not None and top["rate"] < RECALL_FLOOR
    return {"label": "dev", "table": table,
            "holdout_totals": {str(k): _counts_only(_totals([f for f in found if f.holdout], k)) for k in K_GRID},
            "largest_k": max(K_GRID), "recall_floor": RECALL_FLOOR, "under_floor_at_largest_k": under,
            "owner_note": ("Keyword page recall at the largest k is under the floor: embedding search is listed for "
                           "the owner.") if under else None}


def measure(rows: list[dict[str, Any]], *, descriptor_of: Callable[[dict[str, Any]], Descriptor],
            record_of: Callable[[str], Mapping[str, Any]], pages_of: Callable[[str], list[str]],
            holdout_utilities: frozenset[str]) -> list[Found]:
    """``rows``: the instance-table rows to measure (dev only, checked by the caller before any document loads)."""
    out = []
    for r in rows:
        of, hit = found_in_top(descriptor_of(r), record_of(r["label"]), pages_of(r["doc_sha256"]))
        group = "long" if int(r["approx_tokens"]) > DOC_TOKEN_LIMIT else "short"
        out.append(Found(group, str(r["eiaid"]) in holdout_utilities, of, hit))
    return out
