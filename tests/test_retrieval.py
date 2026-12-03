"""The page index (BM25 over a document's pages) and the descriptor-only query, on invented pages.

Expected orders and scores are worked by hand from the BM25 formula with k1 = 1.5, b = 0.75 and
idf = ln(1 + (N - df + 0.5) / (df + 0.5)); every page here is invented.
"""

from __future__ import annotations

import math

import pytest

from tariff_compiler.retrieval import query
from tariff_compiler.retrieval.index import PageIndex, tokens

# token lengths 3, 2, 1 (average 2); "charge" is on pages 1 and 2, "customer" (twice) on page 1 only
PAGES = ["customer charge customer", "energy charge", "index"]


def test_tokens_are_lowercase_letter_and_digit_runs_without_stopwords():
    assert tokens("Rate RS-1: the Customer Charge, $10.00 per Month of use") == [
        "rate", "rs", "1", "customer", "charge", "10", "00", "per", "month", "use"]


def test_a_score_is_the_bm25_sum_worked_by_hand():
    idx = PageIndex(PAGES)
    # page 1, "customer": tf 2, length 3 -> norm = 1.5 * (0.25 + 0.75 * 3/2) = 2.0625; df 1 of 3 -> idf ln(8/3)
    assert idx.score(1, ["customer"]) == pytest.approx(math.log(8 / 3) * 2 * 2.5 / (2 + 2.0625))
    # page 2, "charge": tf 1, length 2 (the average) -> norm 1.5; df 2 -> idf ln(1.6)
    assert idx.score(2, ["charge"]) == pytest.approx(math.log(1.6) * 2.5 / (1 + 1.5))
    # a query is a set: a repeated term counts once; a term on no page adds nothing
    assert idx.score(1, ["customer", "customer", "tariff"]) == idx.score(1, ["customer"])
    assert idx.score(3, ["charge"]) == 0.0


def test_ranking_normalises_page_length_and_breaks_ties_by_page_number():
    idx = PageIndex(PAGES)
    # "charge" once on page 1 (3 tokens) and on page 2 (2 tokens): the shorter page ranks first; page 3 has none
    assert idx.rank(["charge"]) == [2, 1, 3]
    # nothing matches: every score is 0, so page order
    assert idx.rank(["tariff"]) == [1, 2, 3]
    # identical pages tie: the earlier first
    assert PageIndex(["rate a", "other words", "rate a"]).rank(["rate"]) == [1, 3, 2]


def test_top_k_returns_the_best_pages_in_page_order_and_every_page_of_a_short_document():
    idx = PageIndex(PAGES)
    # page 1 scores on "customer" (ln(8/3) x 5/4.0625), page 2 on "energy" (ln(8/3) x 2.5/2.5), page 3 on neither
    assert idx.rank(["customer", "energy"]) == [1, 2, 3]
    assert idx.top(["energy"], 1) == [2]
    assert idx.top(["charge"], 1) == [2] and idx.top(["charge"], 2) == [1, 2]
    assert idx.top(["charge"], 10) == [1, 2, 3]
    with pytest.raises(ValueError):
        idx.top(["charge"], 0)
DESCRIPTOR = {"utility": "Synthetic Light & Power", "eiaid": 4242, "sector": "Residential",
              "schedule": "Schedule RS-2 Time of Use"}


def test_the_query_is_the_descriptors_words_and_the_fixed_generic_terms_only():
    terms = query.query_terms(DESCRIPTOR)
    descriptor_words = {"synthetic", "light", "power", "residential", "schedule", "rs", "2", "time", "use"}
    assert set(terms) == descriptor_words | set(query.GENERIC_TERMS)
    assert "4242" not in terms and terms == sorted(set(terms))  # the EIA id is not a page word
    other = query.query_terms(DESCRIPTOR | {"schedule": "Schedule GS-1"})
    assert {"gs", "1"} <= set(other) and not {"rs", "2", "time", "use"} & set(other)


def test_changing_only_the_answer_key_changes_neither_the_query_nor_the_pages_picked():
    """The descriptor comes from the instance-table row; the row's answer-key fields (status, complexity, program
    hash, presence, the filter's flags) are changed, and nothing the query or the page choice sees moves."""
    from tariff_compiler.devrun.wiring import row_descriptor

    row = {"label": "L1", "eiaid": 4242, "utility": DESCRIPTOR["utility"], "sector": "Residential",
           "name": DESCRIPTOR["schedule"], "doc_sha256": "d", "status": "gtr", "complexity": "flat",
           "program_hash": "p" * 64, "presence": "present", "strict_ok": True, "region_ambiguous": False,
           "gtr_plus": False, "n_pages": 4, "approx_tokens": 60}
    changed = row | {"status": "gtr_unknown", "complexity": "TOU+tiers", "program_hash": "q" * 64,
                     "presence": "unknown", "strict_ok": False, "region_ambiguous": True, "gtr_plus": True}
    pages = ["Index of schedules", "Schedule RS-2 Time of Use. Residential. Energy charge 11.25 cents per kWh",
             "Schedule GS-1 General Service. Customer charge $14.00 per month", "Riders and adjustments 0.40"]
    assert row_descriptor(row) == row_descriptor(changed)
    assert query.query_terms(row_descriptor(row)) == query.query_terms(row_descriptor(changed))
    picked = [query.select_pages(row_descriptor(r), pages, 2) for r in (row, changed)]
    assert picked[0] == picked[1] == [2, 3]
