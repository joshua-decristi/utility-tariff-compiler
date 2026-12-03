"""Keyword ranking (BM25) of one document's pages, from the extracted page text.

Fixed before any run, so a ranking is a function of the pages and the query alone:

* tokens: lowercase runs of ASCII letters and digits (``TOKEN``); a token in ``STOPWORDS`` is dropped from pages and
  queries alike;
* BM25 with ``K1`` and ``B``; idf = ln(1 + (N - df + 0.5) / (df + 0.5)), which is never negative, so a term found on
  every page still adds a little rather than taking away;
* a query is a set of terms (a term repeated in the query counts once), summed in sorted term order so the float sums
  are the same on every run;
* ties are broken by page number (the earlier page first).

Page numbers are 1-based, as the ``[page N]`` markers of a prompt and the spans of a model's citations give them.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable

K1 = 1.5
B = 0.75
TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset({"a", "an", "and", "as", "at", "by", "for", "in", "is", "of", "on", "or", "the", "to", "with"})
VERSION = "bm25-1"  # names the tokenizer, stopwords, K1, B and tie-break above; a plan pins it


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class PageIndex:
    """BM25 over the pages of one document, built once and ranked against any number of queries."""

    def __init__(self, pages: list[str]) -> None:
        self.tf = [Counter(tokens(p)) for p in pages]
        self.length = [sum(c.values()) for c in self.tf]
        self.avg_length = sum(self.length) / len(pages) if pages else 0.0
        self.df: Counter[str] = Counter(t for c in self.tf for t in c)

    @property
    def n_pages(self) -> int:
        return len(self.tf)

    def idf(self, term: str) -> float:
        df = self.df[term]
        return math.log(1 + (self.n_pages - df + 0.5) / (df + 0.5))

    def score(self, page: int, terms: Iterable[str]) -> float:
        """BM25 of the 1-based ``page`` for the set of ``terms``."""
        tf, length = self.tf[page - 1], self.length[page - 1]
        if self.avg_length == 0:
            return 0.0
        norm = K1 * (1 - B + B * length / self.avg_length)
        total = 0.0
        for t in sorted(set(terms)):
            f = tf[t]
            if f:
                total += self.idf(t) * f * (K1 + 1) / (f + norm)
        return total

    def rank(self, terms: Iterable[str]) -> list[int]:
        """Every 1-based page number, best first; equal scores in page order."""
        query = sorted(set(terms))
        return sorted(range(1, self.n_pages + 1), key=lambda p: (-self.score(p, query), p))

    def top(self, terms: Iterable[str], k: int) -> list[int]:
        """The ``k`` best pages (all of them if the document has no more), in page order."""
        if k < 1:
            raise ValueError("k must be at least 1")
        return sorted(self.rank(terms)[:k])
