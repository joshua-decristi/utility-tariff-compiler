"""The page index (BM25 over a document's pages), on invented pages.

Expected orders and scores are worked by hand from the BM25 formula with k1 = 1.5, b = 0.75 and
idf = ln(1 + (N - df + 0.5) / (df + 0.5)); every page here is invented.
"""

from __future__ import annotations

import math

import pytest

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
