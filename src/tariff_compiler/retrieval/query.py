"""The retrieval query: built from the target descriptor the prompt already shows the model and a fixed list of
generic terms, and from nothing else. No field of the answer key (the URDB record: its rates, tiers, periods,
months) reaches it, so the answer key can grade retrieval but never steer it.

* ``DESCRIPTOR_FIELDS``: the descriptor's utility name, sector and schedule name. The EIA id is left out: it is a
  database number, not something a tariff page prints.
* ``GENERIC_TERMS``: words that mark a page of rates in any tariff, written down before any retrieval run.
* ``K_GRID``: the numbers of top pages a prompt may send, written down before any retrieval run.
"""

from __future__ import annotations

from typing import Any

from tariff_compiler.llm.template import Descriptor, descriptor_values
from tariff_compiler.retrieval import index
from tariff_compiler.retrieval.index import PageIndex, tokens

K_GRID = (3, 5, 10)
DESCRIPTOR_FIELDS = ("utility", "sector", "schedule")
GENERIC_TERMS = ("rate", "schedule", "charge", "charges", "energy", "kwh", "demand", "kw", "customer", "monthly",
                 "minimum", "summer", "winter", "peak")


def query_terms(descriptor: Descriptor) -> list[str]:
    """The query's terms, sorted and without repeats."""
    values = descriptor_values(descriptor)
    text = " ".join(str(values[f]) for f in DESCRIPTOR_FIELDS)
    return sorted(set(tokens(text)) | set(GENERIC_TERMS))


def select_pages(descriptor: Descriptor, pages: list[str], k: int) -> list[int]:
    """The 1-based numbers of the ``k`` pages that rank best for the descriptor's query, in page order."""
    return PageIndex(pages).top(query_terms(descriptor), k)


def settings() -> dict[str, Any]:
    """The index and query settings a result file or a plan records, so that a later change to either shows."""
    return {"index": index.VERSION, "k1": index.K1, "b": index.B, "token": index.TOKEN.pattern,
            "stopwords": sorted(index.STOPWORDS), "descriptor_fields": list(DESCRIPTOR_FIELDS),
            "generic_terms": list(GENERIC_TERMS), "tie_break": "page number, earlier first"}
