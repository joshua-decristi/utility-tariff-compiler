"""P0.2 split freeze and P0.3 book / GT-L counting."""

from __future__ import annotations

import pytest

from tariff_compiler.bench import books, split
from tariff_compiler.bench import lexicon as lx


def _instances(n_utils: int, per_util: int = 1, complexity: str = "flat", status: str = "gtr", start: int = 0):
    return [{"label": f"u{u}-{i}", "eiaid": u, "status": status, "complexity": complexity, "doc_sha256": f"d{u}"}
            for u in range(start, start + n_utils) for i in range(per_util)]


def test_split_is_utility_level_stratified_30_70_and_deterministic():
    inst = _instances(100) + _instances(40, per_util=5, complexity="demand", start=100) + \
        _instances(5, status="gtr_unknown", start=200)
    s = split.make_split(inst)
    by_util: dict[int, set[str]] = {}
    for r in inst:
        by_util.setdefault(r["eiaid"], set()).add(s["instances"][r["label"]])
    assert all(len(v) == 1 for v in by_util.values())  # never split a utility
    dev_flat = sum(s["utilities"][str(u)] == "dev" for u in range(100))
    dev_demand = sum(s["utilities"][str(u)] == "dev" for u in range(100, 140))
    assert dev_flat == 30 and dev_demand == 12  # 30% of each stratum (systematic sampling)
    assert all(str(u) in s["utilities"] for u in range(200, 205))  # unknown-only utilities follow the split
    assert split.make_split(list(reversed(inst)))["sha256"] == s["sha256"]


def test_freeze_writes_once_and_refuses_a_different_split(tmp_path):
    p = tmp_path / "split.json"
    a = split.make_split(_instances(10))
    split.freeze(a, p)
    split.freeze(a, p)  # identical content: allowed (idempotent rebuild)
    with pytest.raises(FileExistsError):
        split.freeze(split.make_split(_instances(11)), p)


def test_gtl_candidate_requires_a_unique_full_number_span():
    record = {"fixedchargefirstmeter": 9.37, "energyratestructure": [[{"rate": 0.11873}]]}
    filler = "General terms."
    pages = [filler] * 30
    pages[12] = "Customer Charge $9.37 per month"
    pages[13] = "Energy $0.11873 per kWh"
    assert books.unique_span(record, pages, lx.occurrences(pages)) == (9, 16)
    pages[25] = "Customer Charge $9.37 per month Energy $0.11873 per kWh"  # second complete span elsewhere
    assert books.unique_span(record, pages, lx.occurrences(pages)) is None
    assert books.is_book(20, 1) and books.is_book(3, 10) and not books.is_book(19, 9)
