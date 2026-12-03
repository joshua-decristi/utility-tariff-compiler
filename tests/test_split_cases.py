"""Checks on the pinned ``bench/split.py`` at its public functions, for mutants an earlier suite let through.

Oracle: the split rule as the module's docstring states it, re-derived here from hashlib and math alone:
utilities are the units; strata are (GT-R instance-count bucket 1 / 2-3 / 4-9 / 10+, dominant complexity, ties broken
by the order demand, TOU+tiers, TOU, tiered, flat, then anything else), plus "0|unknown_only" for utilities with no
GT-R instance; inside a stratum utilities are ordered by u("order", eiaid) and the i-th is dev iff
floor(0.3 (i+1) + off) > floor(0.3 i + off) with off = u("offset", bucket, complexity), where
u(*parts) = int(sha256("utc-split-v1|" + "|".join(parts))[:15], 16) / 16**15. A split's sha256 is the sha256 of its
sorted-key JSON without the sha256 field. Every instance here is invented.
"""

from __future__ import annotations

import hashlib
import json
import math

from tariff_compiler.bench import split as sp


def u(*parts: str) -> float:
    return int(hashlib.sha256("|".join(("utc-split-v1", *parts)).encode()).hexdigest()[:15], 16) / 16**15


def rows(eiaid: str, *complexities: str, status: str = "gtr") -> list[dict]:
    return [
        {"label": f"L{eiaid}-{i}", "eiaid": eiaid, "status": status, "complexity": c, "doc_sha256": f"d{eiaid}"}
        for i, c in enumerate(complexities)
    ]


INSTANCES = (
    rows("1", "flat")
    + rows("2", "flat", "flat")
    + rows("3", "tiered", "TOU", "flat")
    + rows("4", *["flat"] * 4)
    + rows("9", *["flat"] * 9)
    + rows("10", *["flat"] * 10)
    + rows("w", "weird", "flat")
    + rows("u1", "flat", status="gtr_unknown")
    + rows("u2", "TOU", status="gtr_unknown")
    + [r for i in range(10) for r in rows(f"a{i}", "demand")]
)
STRATA = {
    ("0", "unknown_only"): ["u1", "u2"],
    ("1", "demand"): [f"a{i}" for i in range(10)],
    ("1", "flat"): ["1"],
    ("10+", "flat"): ["10"],
    ("2-3", "TOU"): ["3"],
    ("2-3", "flat"): ["2", "w"],
    ("4-9", "flat"): ["4", "9"],
}


def expected_assignment() -> dict[str, str]:
    out = {}
    for key in sorted(STRATA):
        off = u("offset", *key)
        for i, x in enumerate(sorted(STRATA[key], key=lambda x: u("order", x))):
            out[x] = "dev" if math.floor(0.3 * (i + 1) + off) > math.floor(0.3 * i + off) else "test"
    return out


def sha_of(split: dict) -> str:
    return hashlib.sha256(
        json.dumps({k: v for k, v in split.items() if k != "sha256"}, sort_keys=True).encode()
    ).hexdigest()


def counts(assign: dict[str, str]) -> dict:
    out: dict = {}
    for s in ("dev", "test"):
        for st in ("gtr", "gtr_unknown"):
            rs = [r for r in INSTANCES if assign[r["eiaid"]] == s and r["status"] == st]
            out.setdefault(s, {})[st] = {
                "instances": len(rs),
                "utilities": len({r["eiaid"] for r in rs}),
                "docs": len({r["doc_sha256"] for r in rs}),
            }
    return out


def test_make_split_strata_assignment_counts_and_hash_follow_the_pinned_rule():
    s = sp.make_split(INSTANCES)
    assign = expected_assignment()
    assert s["strata"] == {f"{a}|{b}": len(v) for (a, b), v in sorted(STRATA.items())}
    assert s["strata"] == {
        "0|unknown_only": 2,
        "1|demand": 10,
        "1|flat": 1,
        "10+|flat": 1,
        "2-3|TOU": 1,
        "2-3|flat": 2,
        "4-9|flat": 2,
    }
    assert s["utilities"] == dict(sorted(assign.items()))
    assert sum(v == "dev" for k, v in assign.items() if k.startswith("a")) == 3  # 30% of a 10-utility stratum
    assert s["instances"] == {r["label"]: assign[r["eiaid"]] for r in sorted(INSTANCES, key=lambda r: r["label"])}
    assert s["counts"] == counts(assign)
    assert (s["seed"], s["dev_fraction"], s["unit"]) == ("utc-split-v1", 0.3, "utility (eiaid)")
    assert s["sha256"] == sha_of(s) and list(s) == [
        "seed",
        "dev_fraction",
        "unit",
        "strata",
        "counts",
        "utilities",
        "instances",
        "sha256",
    ]


def test_apply_overlay_moves_test_to_dev_only_and_records_the_rule_moves_and_flags():
    base = sp.make_split(INSTANCES)
    test_u = next(x for x, v in base["utilities"].items() if v == "test")
    dev_u = next(x for x, v in base["utilities"].items() if v == "dev")
    out = sp.apply_overlay(base, INSTANCES, {"zz": "r3", dev_u: "r2", test_u: "r1"})
    assign = dict(base["utilities"]) | {test_u: "dev"}
    assert out["utilities"] == dict(sorted(assign.items())) and out["counts"] == counts(assign)
    assert out["base_sha256"] == base["sha256"] and out["strata"] == base["strata"]
    # The rule text keeps its original wording: it is part of the hashed split body, and that hash is pinned.
    assert out["overlay"] | {"flags": None} == {
        "rule": "utilities inspected individually by an agent move test -> dev (hillclimb v6 §3 step 2); "
        "never dev -> test",
        "moved_to_dev": {test_u: "r1"},
        "already_dev": [dev_u],
        "not_in_split": ["zz"],
        "flags": None,
    }
    t = counts(assign)["test"]["gtr"]
    assert out["overlay"]["flags"] == [f"test GT-R docs {t['docs']} < 40", f"test utilities {t['utilities']} < 15"]
    assert out["sha256"] == sha_of(out) and out["sha256"] != base["sha256"]


def test_freeze_writes_two_space_sorted_json_and_load_moves_reads_eiaid_and_reason(tmp_path):
    split = {"b": 1, "a": {"d": 2, "c": [1]}, "sha256": "h"}
    path = tmp_path / "split.json"
    assert sp.freeze(split, path) == "h"
    assert (
        path.read_text()
        == '{\n  "a": {\n    "c": [\n      1\n    ],\n    "d": 2\n  },\n  "b": 1,\n  "sha256": "h"\n}\n'
    )
    pre = tmp_path / "preinspected.json"
    pre.write_text(json.dumps({"utilities": [{"eiaid": 5, "reason": "viewed"}, {"eiaid": "7", "reason": "fixture"}]}))
    assert sp.load_moves(pre) == {"5": "viewed", "7": "fixture"}


def test_dominant_complexity_breaks_count_ties_by_the_pinned_order():
    s = sp.make_split(
        rows("p", "flat", "tiered", "tiered") + rows("q", "TOU+tiers", "demand") + rows("r", "weird", "weird", "flat")
    )
    assert s["strata"] == {"2-3|demand": 1, "2-3|tiered": 1, "2-3|weird": 1}
