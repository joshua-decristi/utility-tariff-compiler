#!/usr/bin/env python3
"""Scorecard and findings ledger for the graded loops (hillclimb v10 §12.4-§12.6, §12.8).

Reads the two reviewers' JSON for a cycle, keeps the findings ledger, and computes per cell: the grade (from its open
findings, never from a reviewer's number), the lock, the best grade so far; across cycles: progress and the two stop
rules. State lives in one JSON file (default ``.agent/project/contraction-ledger.json``, outside ``docs/``).

Reviewer JSON (one file per reviewer per cycle; the brief of §12.5 asks for exactly this)::

    {
      "reviewer": "r1",                       # any id; two distinct ids per cycle
      "grades": {"devrun/3": 3, ...},         # every cell it was given: "<package>/<category 1-5>", "whole-repo/2",
                                              # or in C3 "<tests/file.py>/t"; integer 1-5
      "open_findings": {"F7": "fixed", "F9": "open"},   # each open finding it was shown, in the cells it graded
      "new_findings": [{"cell": "devrun/3", "kind": "structural" | "small", "file": "src/...", "line": 12,
                        "what": "what is wrong", "fix": "the change that would fix it"}]
    }

Rules implemented:

* **Grade** of a cell from its open findings (§12.4): none 5; small only 4; one structural 3; two 2; three or more 1.
  Findings ruled out of reach or against do not count.
* **Ledger**: a finding from either reviewer is open. It closes only when both reviewers of a later cycle report it
  ``fixed`` (``confirmations``), or by a ruling (``rule``). A cell not graded this cycle carries its findings over.
* **No finding, no deduction**: a reviewer's grade below 5 in a cell where it raised or kept no finding is listed in
  ``sent_back`` (send it back once; without a finding it counts as 5, which the computed grade already is).
* **Locks**: a cell with no open finding after a grading is locked; from a package's third grading on (the third cycle
  in which any of its cells is graded, counting the cycle being ingested), every cell of that package is locked, so a
  new finding raised in that third grading is already held to the lock. In a locked cell, a new finding counts only on
  a line changed since the lock (``--changed`` maps file -> changed line numbers); others are ``rejected_locked``.
* **Settled list**: a new finding whose (cell, file, line) matches a settled entry is ``rejected_settled``. Rulings
  against a finding and confirmed fixes add entries ("do not ask to reverse this").
* **Best grade**: the highest computed grade a cell has had; a merged package (``--merge new=old1,old2``) starts from
  the lowest best grade of the packages it replaced.
* **Progress** in a gate-passing cycle: some cell reaches a new best grade, or the count of open structural findings
  across the scorecard reaches a new low. A grade or count that worsens and comes back is not progress.
* **Plateau** stop: three gate-passing cycles in a row with no progress, reverted cycles not counted (they neither
  break nor extend the run).
* **Nothing left to try** stop: every open finding is blocked or out of reach. A finding is blocked once two changes
  that named it have been reverted (``revert``).
* **Done**: every cell is 5.
* **Mutant rulings** (§12.2): the third reviewer's ruling on a mutant the implementer proposed as equivalent
  (``rule-mutant``) is kept as ``mutant_rulings["M<k>"] = {module, mutant, outcome}``. An entry of
  ``contraction/equivalent-mutants.json`` stops counting only if it is ``{"ruling": "M<k>", ...}`` with that ruling's
  module and mutant and the outcome ``equivalent`` (``tools/mutation.py`` checks; the gate fails on any other entry).

The state file also holds ``packages`` (package -> number of cycles in which it was graded).

Commands::

    scorecard.py ingest --cycle N --gate pass|fail REVIEW.json REVIEW.json [--changed changed.json] [--merge new=a,b]
    scorecard.py revert --cycle N --findings F1,F2       # the cycle's change was reverted; it named these findings
    scorecard.py rule --finding F --outcome against|out_of_reach|upheld
    scorecard.py rule-mutant --module src/.../m.py --mutant qualname#n --outcome equivalent|not_equivalent
    scorecard.py status
    (all take --state PATH)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
DEFAULT_STATE = REPO / ".agent" / "project" / "contraction-ledger.json"
COUNTED = ("open", "blocked")  # statuses that count against a grade (blocked = still unfixed)


def new_state() -> dict[str, Any]:
    return {"cycles": [], "findings": {}, "cells": {}, "settled": [], "next_id": 1, "low_structural": None,
            "no_progress_run": 0, "stop": None, "packages": {}, "mutant_rulings": {}}


def package_of(cell: str) -> str:
    return cell.rsplit("/", 1)[0]


def grade_from(findings: list[dict[str, Any]]) -> int:
    counted = [f for f in findings if f["status"] in COUNTED]
    structural = sum(f["kind"] == "structural" for f in counted)
    if structural >= 3:
        return 1
    if structural:
        return 4 - structural
    return 4 if counted else 5


def cell_findings(state: dict[str, Any], cell: str) -> list[dict[str, Any]]:
    return [f for f in state["findings"].values() if f["cell"] == cell]


def open_structural(state: dict[str, Any]) -> int:
    return sum(f["status"] in COUNTED and f["kind"] == "structural" for f in state["findings"].values())


def _settled(state: dict[str, Any], nf: dict[str, Any]) -> bool:
    return any(s.get("cell") == nf["cell"] and s.get("file") == nf.get("file") and s.get("line") == nf.get("line")
               for s in state["settled"])


def ingest(state: dict[str, Any], cycle: int, reviews: list[dict[str, Any]], *, gate_passed: bool,
           changed: dict[str, list[int]] | None = None, merge: dict[str, list[str]] | None = None) -> dict[str, Any]:
    """Apply one cycle's two reviews. Returns the cycle record (also appended to ``state["cycles"]``)."""
    if len(reviews) != 2 or len({r["reviewer"] for r in reviews}) != 2:
        raise ValueError("a cycle needs two reviews from two distinct reviewers")
    changed = changed or {}
    graded = sorted(set(reviews[0]["grades"]) | set(reviews[1]["grades"]))
    for new, olds in (merge or {}).items():
        bests = [state["cells"][o]["best"] for o in olds if o in state["cells"]]
        cell = state["cells"].setdefault(new, {"gradings": 0, "locked_at": None, "best": None, "history": []})
        if bests:
            cell["best"] = min(bests)
    record: dict[str, Any] = {"cycle": cycle, "gate": "pass" if gate_passed else "fail", "graded": graded, "new": [],
                              "closed": [], "rejected_locked": [], "rejected_settled": [], "sent_back": []}
    # 1. confirmations of fixes: both reviewers must say "fixed"
    for fid, f in state["findings"].items():
        if f["status"] != "open" or f["cell"] not in graded or f["raised_cycle"] >= cycle:
            continue
        if all(r.get("open_findings", {}).get(fid) == "fixed" for r in reviews):
            f["status"] = "closed"
            f["closed_cycle"] = cycle
            state["settled"].append({"cell": f["cell"], "file": f.get("file"), "line": f.get("line"), "why": "fixed"})
            record["closed"].append(fid)
    # this cycle is a grading of every package it grades: count it before new findings are judged (§12.5: the lock
    # holds from the package's third grading on, that grading included)
    packages = state.setdefault("packages", {})
    for pkg in sorted({package_of(c) for c in graded}):
        packages[pkg] = packages.get(pkg, 0) + 1
    # 2. new findings, subject to locks and the settled list
    for r in reviews:
        for nf in r.get("new_findings", []):
            cell = state["cells"].get(nf["cell"], {})
            if _settled(state, nf):
                record["rejected_settled"].append(nf["cell"])
                continue
            locked = cell.get("locked_at") is not None or packages.get(package_of(nf["cell"]), 0) >= 3
            if locked and nf.get("line") not in changed.get(nf.get("file", ""), []):
                record["rejected_locked"].append(nf["cell"])
                continue
            fid = f"F{state['next_id']}"
            state["next_id"] += 1
            state["findings"][fid] = {**{k: nf.get(k) for k in ("cell", "kind", "file", "line", "what", "fix")},
                                      "id": fid, "reviewer": r["reviewer"], "raised_cycle": cycle, "status": "open",
                                      "reverts": 0}
            record["new"].append(fid)
    # 3. grades, no-finding-no-deduction, locks, best grades
    improved = False
    grades: dict[str, int] = {}
    for c in graded:
        cell = state["cells"].setdefault(c, {"gradings": 0, "locked_at": None, "best": None, "history": []})
        cell["gradings"] += 1
        g = grade_from(cell_findings(state, c))
        grades[c] = g
        cell["history"].append([cycle, g])
        for r in reviews:
            mine = [f for f in cell_findings(state, c) if f["status"] == "open" and
                    (f["reviewer"] == r["reviewer"] or r.get("open_findings", {}).get(f["id"]) == "open")]
            if r["grades"].get(c, 5) < 5 and not mine:
                record["sent_back"].append([r["reviewer"], c])
        if gate_passed and (cell["best"] is None or g > cell["best"]):
            improved |= cell["best"] is not None
            cell["best"] = g
        if not any(f["status"] == "open" for f in cell_findings(state, c)) and cell["locked_at"] is None:
            cell["locked_at"] = cycle
    for c, cell in state["cells"].items():
        if packages.get(package_of(c), 0) >= 3 and cell["locked_at"] is None:
            cell["locked_at"] = cycle
    # 4. progress and stops (gate-passing cycles only)
    count = open_structural(state)
    if gate_passed:
        new_low = state["low_structural"] is None or count < state["low_structural"]
        progress = improved or (new_low and state["low_structural"] is not None)
        if state["low_structural"] is None or count < state["low_structural"]:
            state["low_structural"] = count
        # the first gate-passing cycle is the baseline: it starts the count rather than extending it
        record["progress"] = progress or not any(c["gate"] == "pass" for c in state["cycles"])
    record |= {"grades": grades, "open_structural": count}
    state["cycles"].append(record)
    state["no_progress_run"] = no_progress_run(state)
    state["stop"] = stop_reason(state)
    record["stop"] = state["stop"]
    return record


def revert(state: dict[str, Any], cycle: int, findings: list[str]) -> list[str]:
    """A cycle's change was reverted. Each finding it named counts one revert; at two it is blocked."""
    blocked = []
    for fid in findings:
        f = state["findings"][fid]
        f["reverts"] += 1
        if f["reverts"] >= 2 and f["status"] == "open":
            f["status"] = "blocked"
            blocked.append(fid)
    for c in state["cycles"]:
        if c["cycle"] == cycle:
            c["reverted"] = True
    state["no_progress_run"] = no_progress_run(state)
    state["stop"] = stop_reason(state)
    return blocked


def rule(state: dict[str, Any], fid: str, outcome: str) -> None:
    """A third reviewer's ruling on a dispute or an out-of-reach claim; it stands."""
    f = state["findings"][fid]
    if outcome == "against":
        f["status"] = "ruled_against"
        state["settled"].append({"cell": f["cell"], "file": f.get("file"), "line": f.get("line"),
                                 "why": "ruled against"})
    elif outcome == "out_of_reach":
        f["status"] = "out_of_reach"
        state["settled"].append({"cell": f["cell"], "file": f.get("file"), "line": f.get("line"),
                                 "why": "out of reach"})
    elif outcome != "upheld":
        raise ValueError(f"unknown outcome {outcome!r}")
    f["ruling"] = outcome
    state["stop"] = stop_reason(state)


def rule_mutant(state: dict[str, Any], module: str, mutant: str, outcome: str) -> str:
    """The third reviewer's ruling on a mutant proposed as equivalent (§12.2); returns its id ``M<k>``, which the
    entry in ``contraction/equivalent-mutants.json`` must cite."""
    if outcome not in ("equivalent", "not_equivalent"):
        raise ValueError(f"unknown outcome {outcome!r}")
    rulings = state.setdefault("mutant_rulings", {})
    rid = f"M{len(rulings) + 1}"
    rulings[rid] = {"module": module, "mutant": mutant, "outcome": outcome}
    return rid


def no_progress_run(state: dict[str, Any]) -> int:
    """Gate-passing, non-reverted cycles since the last one that made progress."""
    run = 0
    for c in state["cycles"]:
        if c["gate"] != "pass" or c.get("reverted"):
            continue
        run = 0 if c.get("progress") else run + 1
    return run


def current_grades(state: dict[str, Any]) -> dict[str, int]:
    return {c: grade_from(cell_findings(state, c)) for c in state["cells"]}


def stop_reason(state: dict[str, Any]) -> str | None:
    grades = current_grades(state)
    if grades and all(g == 5 for g in grades.values()):
        return "done"
    live = [f for f in state["findings"].values() if f["status"] in ("open", "blocked", "out_of_reach")]
    if live and all(f["status"] in ("blocked", "out_of_reach") for f in live):
        return "nothing_left_to_try"
    if state["no_progress_run"] >= 3:
        return "plateau"
    return None


def status(state: dict[str, Any]) -> dict[str, Any]:
    return {"grades": current_grades(state),
            "best": {c: v["best"] for c, v in state["cells"].items()},
            "locked": sorted(c for c, v in state["cells"].items() if v["locked_at"] is not None),
            "open": sorted(fid for fid, f in state["findings"].items() if f["status"] == "open"),
            "blocked": sorted(fid for fid, f in state["findings"].items() if f["status"] == "blocked"),
            "out_of_reach": sorted(fid for fid, f in state["findings"].items() if f["status"] == "out_of_reach"),
            "open_structural": open_structural(state), "no_progress_run": state["no_progress_run"],
            "stop": stop_reason(state)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--state", type=Path, default=DEFAULT_STATE)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("ingest")
    i.add_argument("--cycle", type=int, required=True)
    i.add_argument("--gate", choices=("pass", "fail"), required=True)
    i.add_argument("reviews", nargs=2, type=Path)
    i.add_argument("--changed", type=Path)
    i.add_argument("--merge", action="append", default=[])
    r = sub.add_parser("revert")
    r.add_argument("--cycle", type=int, required=True)
    r.add_argument("--findings", required=True)
    u = sub.add_parser("rule")
    u.add_argument("--finding", required=True)
    u.add_argument("--outcome", required=True, choices=("against", "out_of_reach", "upheld"))
    m = sub.add_parser("rule-mutant")
    m.add_argument("--module", required=True)
    m.add_argument("--mutant", required=True)
    m.add_argument("--outcome", required=True, choices=("equivalent", "not_equivalent"))
    sub.add_parser("status")
    a = ap.parse_args(argv)
    state = json.loads(a.state.read_text()) if a.state.exists() else new_state()
    if a.cmd == "ingest":
        merge = {m.split("=")[0]: m.split("=")[1].split(",") for m in a.merge}
        out: Any = ingest(state, a.cycle, [json.loads(p.read_text()) for p in a.reviews], gate_passed=a.gate == "pass",
                          changed=json.loads(a.changed.read_text()) if a.changed else None, merge=merge)
    elif a.cmd == "revert":
        out = {"blocked": revert(state, a.cycle, a.findings.split(","))}
    elif a.cmd == "rule":
        rule(state, a.finding, a.outcome)
        out = status(state)
    elif a.cmd == "rule-mutant":
        out = {"ruling": rule_mutant(state, a.module, a.mutant, a.outcome)}
    else:
        out = status(state)
    if a.cmd != "status":
        a.state.parent.mkdir(parents=True, exist_ok=True)
        a.state.write_text(json.dumps(state, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
