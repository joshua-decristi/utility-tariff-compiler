"""P0.2 split freeze and P0.3 book / GT-L counting."""

from __future__ import annotations

import json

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


def test_overlay_moves_inspected_test_utilities_to_dev_and_never_back():
    inst = _instances(100)  # 100 flat utilities, one instance and one doc each: 30 dev / 70 test
    base = split.make_split(inst)
    dev = sorted(u for u, s in base["utilities"].items() if s == "dev")
    test = sorted(u for u, s in base["utilities"].items() if s == "test")
    moves = {test[0]: "opened in debugging", test[1]: "fixture", dev[0]: "fixture", "999": "discovery"}
    out = split.apply_overlay(base, inst, moves)
    assert out["overlay"]["moved_to_dev"] == {test[0]: "opened in debugging", test[1]: "fixture"}
    assert out["overlay"]["already_dev"] == [dev[0]] and out["overlay"]["not_in_split"] == ["999"]
    assert out["base_sha256"] == base["sha256"] and out["sha256"] != base["sha256"]
    changed = {u for u in base["utilities"] if out["utilities"][u] != base["utilities"][u]}
    assert changed == {test[0], test[1]} and out["instances"][f"u{test[0]}-0"] == "dev"
    assert out["counts"]["dev"]["gtr"] == {"instances": 32, "utilities": 32, "docs": 32}
    assert out["counts"]["test"]["gtr"] == {"instances": 68, "utilities": 68, "docs": 68}
    assert out["overlay"]["flags"] == []
    # Deterministic: same base, instances and moved set in any order give the same split.
    assert split.apply_overlay(base, list(reversed(inst)), dict(reversed(list(moves.items()))))["sha256"] == out["sha256"]


def test_overlay_flags_a_test_split_below_the_spec_floors():
    base = split.make_split(_instances(100))
    test = sorted(u for u, s in base["utilities"].items() if s == "test")
    out = split.apply_overlay(base, _instances(100), {u: "r" for u in test[:31]})  # 70 - 31 = 39 test docs
    assert out["counts"]["test"]["gtr"]["docs"] == 39
    assert out["overlay"]["flags"] == ["test GT-R docs 39 < 40"]
    out = split.apply_overlay(base, _instances(100), {u: "r" for u in test[:56]})  # 14 test utilities
    assert out["overlay"]["flags"] == ["test GT-R docs 14 < 40", "test utilities 14 < 15"]
    out = split.apply_overlay(base, _instances(100), {u: "r" for u in test[:30]})  # exactly the 40-doc floor
    assert out["counts"]["test"]["gtr"]["docs"] == 40 and out["overlay"]["flags"] == []
    out = split.apply_overlay(base, _instances(100), {u: "r" for u in test[:55]})  # exactly the 15-utility floor
    assert out["counts"]["test"]["gtr"]["utilities"] == 15
    assert out["overlay"]["flags"] == ["test GT-R docs 15 < 40"]


def test_freeze_overlay_keeps_the_base_as_v0_and_migrates_split_json_once(tmp_path):
    inst = _instances(10)
    base = split.make_split(inst)
    test = sorted(u for u, s in base["utilities"].items() if s == "test")
    final = split.apply_overlay(base, inst, {test[0]: "r"})
    v0, cur = tmp_path / "split-v0.json", tmp_path / "split.json"
    split.freeze(base, cur)  # the pre-overlay checkout: split.json holds the base split
    split.freeze_overlay(base, final, v0, cur)
    assert json.loads(v0.read_text())["sha256"] == base["sha256"]
    assert json.loads(cur.read_text())["sha256"] == final["sha256"]
    split.freeze_overlay(base, final, v0, cur)  # idempotent
    other = split.apply_overlay(base, inst, {test[1]: "r"})
    with pytest.raises(FileExistsError):
        split.freeze_overlay(base, other, v0, cur)  # a frozen overlay is never replaced
