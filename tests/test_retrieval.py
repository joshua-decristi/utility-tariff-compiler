"""The page index (BM25 over a document's pages) and the descriptor-only query, on invented pages.

Expected orders and scores are worked by hand from the BM25 formula with k1 = 1.5, b = 0.75 and
idf = ln(1 + (N - df + 0.5) / (df + 0.5)); every page here is invented.
"""

from __future__ import annotations

import math

import pytest

from tariff_compiler.retrieval import query, recall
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


# --- the free measure: recall of the answer key's schedule pages ---------------------------------------------------

DOC = ["Cover page", "Schedule A. Energy charge 11.25¢ per kWh",
       "Schedule A continued. Customer charge $14.00 per month", "Schedule B. Energy charge 9.00¢ per kWh"]
RECORD = {"label": "A", "sector": "Residential", "fixedchargefirstmeter": 14.0,
          "energyratestructure": [[{"rate": 0.1125}]]}


def test_answer_pages_are_the_filter_region_pages_that_print_one_of_the_records_values():
    # 11.25¢ (= $0.1125) is printed once, on page 2, and $14.00 once, on page 3: the filter's region is pages 1-4
    # (each seed page with its neighbours); pages 1 and 4 print none of the record's values
    assert recall.answer_pages(RECORD, DOC) == [2, 3]
    other = RECORD | {"fixedchargefirstmeter": 0, "energyratestructure": [[{"rate": 0.09}]]}
    assert recall.answer_pages(other, DOC) == [4]  # 9.00¢: the answer key changes what is graded
    # $14.00 printed again far away (page 6) is not a seed, and page 6 is outside the region: not an answer page
    far = DOC[:3] + ["Rider page", "Another rider", "Summary of charges: customer charge $14.00"]
    assert recall.answer_pages(RECORD, far) == [2, 3]


def test_measure_groups_by_document_length_and_counts_holdout_apart():
    desc = {"utility": "Synthetic Light", "eiaid": 1, "sector": "Residential", "schedule": "Schedule A"}
    rows = [{"label": "A", "eiaid": 1, "doc_sha256": "d", "approx_tokens": 20_000},
            {"label": "B", "eiaid": 2, "doc_sha256": "d", "approx_tokens": 20_001}]
    found = recall.measure(rows, descriptor_of=lambda r: desc, record_of=lambda lab: RECORD, pages_of={"d": DOC}.get,
                           holdout_utilities=frozenset({"2"}))
    assert [(f.group, f.holdout, f.of) for f in found] == [("short", False, 2), ("long", True, 2)]
    # page 1 ("Cover page") shares no query term, so the top 3 are pages 2-4 and hold both answer-key pages
    assert found[0].hit[3] == 2 and found[0].hit[10] == 2



# five invented pages; the descriptor's query (synthetic, light, residential, schedule, a + the generic terms) finds
# words on pages 1-4 (on pages 3 and 4 only "schedule"), and page 5 shares none of them, so it scores 0 and ranks last
RANKED_DOC = ["Schedule A. Residential service. Energy charge 11.25¢ per kWh in summer and winter",
              "Schedule A continued. Customer charge per month. Demand charge per kW",
              "Schedule A notes", "Schedule A riders and adjustments", "Table 7. 13.37¢"]


def test_the_measure_grades_the_descriptors_pages_and_the_records_values_never_move_them():
    """Two records that differ only in their price: one printed on page 1, one only on page 5, which the descriptor's
    query ranks last. The second is missed at k = 3 (a measure whose ranking read the record's values would find it),
    and for both records the pages graded are exactly the ones the plans send, ``query.select_pages``."""
    desc = {"utility": "Synthetic Light", "eiaid": 1, "sector": "Residential", "schedule": "Schedule A"}
    on_first = {"label": "A", "sector": "Residential", "energyratestructure": [[{"rate": 0.1125}]]}
    on_last = on_first | {"energyratestructure": [[{"rate": 0.1337}]]}
    assert (recall.answer_pages(on_first, RANKED_DOC), recall.answer_pages(on_last, RANKED_DOC)) == ([1], [5])
    assert recall.found_in_top(desc, on_last, RANKED_DOC) == (1, {3: 0, 5: 1, 10: 1})
    for record in (on_first, on_last):
        want = set(recall.answer_pages(record, RANKED_DOC))
        of, hit = recall.found_in_top(desc, record, RANKED_DOC)
        assert (of, hit) == (1, {k: len(want & set(query.select_pages(desc, RANKED_DOC, k))) for k in (3, 5, 10)})

def _f(group, holdout, of, hits):
    return recall.Found(group, holdout, of, dict(zip((3, 5, 10), hits, strict=True)))


def test_recall_totals_by_group_and_k_with_the_holdout_apart_and_the_floor_at_the_largest_k():
    found = [_f("short", False, 2, (2, 2, 2)), _f("long", True, 4, (1, 2, 4)), _f("long", False, 0, (0, 0, 0)),
             _f("long", False, 3, (0, 1, 2))]
    s = recall.summarize(found)
    long3, long10, all10 = s["table"]["long"]["3"], s["table"]["long"]["10"], s["table"]["all"]["10"]
    assert (long3["instances"], long3["no_answer_pages"]) == (3, 1)  # the instance with no answer page is apart
    measures = ("page_recall", "all_pages", "any_page")
    assert [(long3[m]["k"], long3[m]["n"]) for m in measures] == [(1, 7), (0, 2), (1, 2)]
    assert [(long10[m]["k"], long10[m]["n"]) for m in measures] == [(6, 7), (1, 2), (2, 2)]
    assert (all10["page_recall"]["k"], all10["page_recall"]["n"]) == (8, 9)
    # the holdout is given as counts only: no rate or interval of its own
    assert s["holdout_totals"]["10"] == {"instances": 1, "no_answer_pages": 0, "page_recall": {"k": 4, "n": 4},
                                         "all_pages": {"k": 1, "n": 1}, "any_page": {"k": 1, "n": 1}}
    assert s["under_floor_at_largest_k"] is True and "embedding" in s["owner_note"]  # 8/9 < 90%
    exactly = recall.summarize([_f("long", False, 10, (3, 5, 9))])  # 9/10 is the floor itself: not under it
    assert exactly["under_floor_at_largest_k"] is False and exactly["owner_note"] is None


def test_the_recall_population_is_dev_gtr_passing_the_dev_check(tmp_path):
    from tariff_compiler.runs.preflight import dev_checked, load_bench
    from test_devrun import ROWS, SPLIT, X9, _root, _write_bench

    root = _root(tmp_path)
    for rows, want, refused in ((ROWS, ["L1", "L2", "L4"], 0), (ROWS + [X9], ["L1", "L4"], 1)):
        _write_bench(root, SPLIT, rows)  # L3 is test, L5 is gtr_unknown; X9 (test utility) also cites L2's document
        got, n_refused = dev_checked(load_bench(root))
        assert ([r["label"] for r in got], n_refused) == (want, refused)


def test_the_recall_command_writes_where_out_points_and_defaults_to_the_committed_file(tmp_path, monkeypatch):
    """The command line passes --out to the measure, so a check can write to scratch and leave the tracked file be."""
    from tariff_compiler import cli
    from tariff_compiler.retrieval import commands

    seen = []
    stub = {k: None for k in ("table", "holdout_totals", "population", "under_floor_at_largest_k", "owner_note")}
    monkeypatch.setattr(commands, "retrieval_recall", lambda out=None: seen.append(out) or stub)
    cli.main(["retrieval-recall", "--out", str(tmp_path / "recall.json")])
    cli.main(["retrieval-recall"])
    assert seen == [tmp_path / "recall.json", None]
