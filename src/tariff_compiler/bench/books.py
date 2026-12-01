"""P0.3: count tariff books and GT-L candidates (cheap heuristic count only; GT-L itself is runway).

* Book: a fetched document with >= 20 pages, or cited by >= 10 distinct URDB schedules.
* GT-L candidate: a record on a book whose distinctive numbers all occur within one window of
  <= 5 consecutive pages, and every qualifying window overlaps a single location (a unique
  full-number-set span).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from tariff_compiler.bench import gtr
from tariff_compiler.bench import lexicon as lx

BOOK_MIN_PAGES = 20
BOOK_MIN_SCHEDULES = 10
WINDOW = 5


def is_book(n_pages: int, n_schedules: int) -> bool:
    return n_pages >= BOOK_MIN_PAGES or n_schedules >= BOOK_MIN_SCHEDULES


def unique_span(record: dict[str, Any], pages: list[str], occ: list[lx.Occurrence]) -> tuple[int, int] | None:
    values = list(gtr.distinctive_values(record))
    if not values:
        return None
    pages_of = {v: {o.page for o in occ if o.value == v or (o.cents and o.dollars() == v)} for v in values}
    if any(not p for p in pages_of.values()):
        return None
    ok = [s for s in range(max(1, len(pages) - WINDOW + 1)) if all(any(s <= p < s + WINDOW for p in ps) for ps in pages_of.values())]
    if not ok or max(ok) - min(ok) >= WINDOW:
        return None
    return min(ok), max(ok) + WINDOW - 1


def count(records: list[dict[str, Any]], docs: dict[str, list[str]], doc_of: dict[str, str]) -> dict[str, Any]:
    """``docs``: sha -> pages; ``doc_of``: record label -> doc sha."""
    schedules: dict[str, set[str]] = defaultdict(set)
    for r in records:
        if r["label"] in doc_of:
            schedules[doc_of[r["label"]]].add(r.get("name", ""))
    books = {sha for sha, pages in docs.items() if is_book(len(pages), len(schedules.get(sha, ())))}
    occ_cache: dict[str, list[lx.Occurrence]] = {}
    cands: list[str] = []
    cand_books: set[str] = set()
    for r in records:
        sha = doc_of.get(r["label"])
        if sha not in books:
            continue
        if sha not in occ_cache:
            occ_cache[sha] = lx.occurrences(docs[sha])
        if unique_span(r, docs[sha], occ_cache[sha]):
            cands.append(r["label"])
            cand_books.add(sha)
    on_books = sum(1 for r in records if doc_of.get(r["label"]) in books)
    return {
        "books": len(books),
        "records_on_books": on_books,
        "records_total_with_docs": sum(1 for r in records if r["label"] in doc_of),
        "gtl_candidates": len(cands),
        "gtl_candidate_books": len(cand_books),
        "h2_requirement": ">=100 items in >=20 books",
        "rule": {"book_min_pages": BOOK_MIN_PAGES, "book_min_schedules": BOOK_MIN_SCHEDULES, "window_pages": WINDOW},
    }
