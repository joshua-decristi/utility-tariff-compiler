#!/usr/bin/env python3
"""The v11 stage machine of a graded loop (hillclimb v11 §12.2, §12.4-§12.6; §12.8 for C3 and §13.4 for the docs pass).

``tools/scorecard.py`` is frozen at ``contraction-base`` and still ingests the reviews, keeps the findings ledger and
computes grades, locks and best grades. This script runs beside it on the same ledger file (``--state``) and keeps
every value of its own under the one key ``"stages"``. It never writes the scorecard's ``stop``, ``no_progress_run``,
``low_structural`` or any cycle's ``progress`` (the scorecard rewrites those; ignore them). Outside its key it writes
only a finding's ``status`` (``blocked``, ``closed``, ``note``) or ``kind``, and a cell's ``locked_at``.

**Run it after every ``tools/scorecard.py`` command.** Every command below first syncs: it records each ledger cycle it
has not seen (stage-1 progress), moves the low mark and the best grades to what the ledger now shows (so a ruling moves
them without being progress; a fix not yet judged is still counted open there), settles work-list items whose findings
were ruled, and takes any stage transition that is due. ``status`` (alias ``sync``) does only that.

What it owns
------------
* **Stage**: ``structural`` (stage 1) -> ``triage`` (2) -> ``sweep`` (3) -> ``closing`` (4) -> ``structural-again``
  (stage 1 again, only if the closing grading recorded a structural finding) -> ``done``.
* **Stage-1 progress** of a cycle: a confirmed fix of a counted structural finding (closed by both reviewers in that
  cycle) after which the count of open structural findings is below the low mark, or the fixed finding's cell is above
  its best grade. A small finding closing, a ruling, or a count or grade that worsens and comes back is not progress.
  The first counted cycle of a run is its baseline. A cycle counts when its gate passed and it was not reverted. The
  marks move only with a counted cycle (and with rulings): a fix confirmed in a cycle that does not count is
  ``carried`` and judged at the next counted cycle, against the marks as they stood. A cycle reverted after it was
  recorded gives its marks back and carries its fixes, if no later cycle was recorded (else a warning).
* **Plateau**: counted cycles since the last progress (reverted cycles neither break nor extend the run); stage 1 ends
  at 3, or as soon as no counted structural finding is **workable** (open and not blocked). In ``structural-again`` only
  structural findings raised in the closing grading or later are counted, workable and set the low mark. Reading of
  "at the first grading after which no structural finding is workable": the end is checked on every sync, so a revert
  or a ruling that leaves nothing workable ends stage 1 at once (nothing is left to refactor before another grading).
* **Notes**: a reviewer's separate ``notes`` list and every finding the filter removes, one per file and line, kept out
  of every grade and off the settled list.
* **Triage** (§12.6 table): two answers per open small finding (``fixed`` | ``counts`` | ``note``). Both fixed: closed.
  Both counts, or counts + fixed: work list. Both note, or note + fixed: a note. Counts + note: the third reviewer rules
  once on all such findings together (``counts`` | ``note``). Cells left with no open finding are locked.
* **Work list**: one item per finding (``worklist --group`` joins findings one change would fix), with the package of
  its file after following ``contraction/rename_map.json`` (``pairs``, then module renames). An item whose files are in
  two packages, or that comes from a whole-repo cell, is flagged ``crosses``; no batch starts until ``worklist
  --assign W=pkg`` puts it with the package that will hold the single definition (``assign_due`` lists them). In C3 a
  package is a test file, and ``--assign`` is how several test files form one batch.
* **Sweep**: a batch is the items of one package and takes the next unused cycle number. A reverted batch is retried
  once, split by cost (the finding's category; ``--split-by file`` at init for C3). A finding is blocked once two
  reverted changes named it: its stage-1 reverts (the scorecard's ``reverts``) plus its reverted batches. An item is
  done when a kept commit names it, when it is blocked, or when a ruling settles it.
* **Closing grading**: takes the next unused cycle number; its cells are every cell whose package changed since its
  last grading and every cell with a work-list item; it is shown every work-list finding. A cell's package (its name
  up to the last ``/``) holds a file when it equals the file's package or is a directory above the file: in the docs
  pass (§13.4) the rows are ``README.md/<category>``, ``docs/architecture.md/<category>`` and the package pages as one
  directory row, e.g. ``docs/packages/<category>``.
* **Kind rulings**: only before a change naming the finding was committed. Ruled down from structural, a finding goes
  straight to the work list (never triaged, never a note).
* **Endings**: Clean (no finding open), Structural clean (no structural finding open), Plateau (a stage-1 run ended on
  a plateau), Blocked (no plateau, every open structural finding blocked); with every cell below 5, its open findings
  and why they did not move, and the number of notes. An open structural finding that is not blocked, with no plateau
  (e.g. a small finding ruled up after stage 1), fits no row: ``ending`` is null and ``outside_table`` lists those
  findings (owner queue Q53).
* **Merges**: ``record --merge new=old1,old2`` seeds the new cell's best grade with the lowest best of the cells it
  replaced, whether or not another command ran between the scorecard's ingest and ``record``; it is refused if the new
  cell was graded in an earlier cycle.

Filter (before ``tools/scorecard.py ingest``)
---------------------------------------------
``filter REVIEW.json --out FILTERED.json`` writes the review the scorecard should ingest. In ``structural`` it removes
nothing. In ``structural-again`` it removes every small finding. In ``closing`` it also removes every structural finding
not on a line changed since the cell's last grading (the ``--changed`` map given to ``closing start``, the format
``tools/scorecard.py ingest --changed`` takes: ``{file: [lines]}``, each file's lines changed since the last grading of
the package that holds it). A finding with ``"source": "cold-read"`` (a core question failed by the readers) or
``"claims-pass"`` (an unsupported claim) is exempt from that line rule (§13.4: recorded whatever line it is on); a
small one is still removed after the triage. ``--changed-out FILE`` writes the map to pass to ``scorecard.py ingest
--changed``: the given lines plus the line of every kept cold-read or claims-pass finding of this cycle so far (filter
both reviews with the same FILE, so a lock does not reject such a finding either). Such a finding with no line (a
failed core question names a file only) passes the lock through a ``null`` listed after that file's lines: the
scorecard's check ``line not in changed[file]`` matches ``None`` only against ``null``. A line-less finding of another
source on that file passes the lock in that cycle too, as any finding on an exempt line does; in ``closing`` the filter
has already removed it (no line is a line changed since the last grading). Everything removed, and the
review's ``notes`` list (``[{"cell", "file", "line", "what"}]``), is kept as notes. It also lists, for sending back
once, structural findings whose ``changes`` is not one of modules / interface / responsibility and small findings with
no ``cost``.

Commands (all take ``--state PATH``; output is JSON)::

    stages.py init [--git-range contraction-base..HEAD --commit-prefix C1 | --named-log FILE] [--split-by cost|file]
                                                       # git log runs with a 60 s timeout; a failure is an error
    stages.py status                                   # alias: sync
    stages.py filter REVIEW.json --out FILTERED.json [--changed changed.json] [--changed-out CHANGED.json]
    stages.py record --cycle N [--named F1,F2] [--reverted] [--merge new=old1,old2]     # after scorecard ingest/revert
                                                       # --reverted: the cycle does not count; refused for a cycle
                                                       # whose change named findings until scorecard.py revert has
                                                       # reverted it (only that revert counts toward blocking)
    stages.py triage list
    stages.py triage ingest ANSWERS.json [ANSWERS.json ...]  # {"reviewer": id, "answers": {"F7": "counts" | {...}}}
    stages.py triage rule RULING.json                  # third reviewer: {"F7": "counts" | "note", ...}
    stages.py worklist [--group F1,F2] [--assign W3=devrun ...]   # also lists assign_due
    stages.py sweep next                               # start (or show) the next batch
    stages.py sweep done --cycle N [--items W1,W2]     # batch kept; the commit named these items (default: all)
    stages.py sweep reverted --cycle N                 # batch reverted (do not run scorecard.py revert for it)
    stages.py closing start [--changed changed.json]
    stages.py rule-kind --finding F --kind small|structural [--disputed-in N]
    stages.py ending

Sequence for one stage-1 cycle: ``filter`` both reviews (same ``--changed-out``) -> ``scorecard.py ingest --cycle N``
on the filtered files with ``--changed`` that map ->
(on a failed gate ``scorecard.py revert``) -> ``record --cycle N --named ...``. ``status`` gives the stage, the plateau
count, the workable structural ids, whether stage 1 is over, the next cycle number and the next action, one of:
``cycle`` (grade cycle N), ``triage-answers`` (findings still without two answers), ``triage-rule`` (the split
findings for the third reviewer), ``worklist-assign`` (crossing items), ``sweep-next``, ``sweep-gate`` (a batch waits
for its gate result: ``sweep done`` or ``sweep reverted``), ``closing-start``, ``closing-grade`` (its cycle and cells)
and ``ending``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

REPO = Path(__file__).resolve().parents[1]
DEFAULT_STATE = REPO / ".agent" / "project" / "contraction-ledger.json"
KEY = "stages"
STRUCTURAL_STAGES = ("structural", "structural-again")
STAGE_NUMBER = {"structural": "1", "triage": "2", "sweep": "3", "closing": "4", "structural-again": "1 (again)",
                "done": "done"}
PLATEAU = 3
ANSWERS = ("fixed", "counts", "note")
TRIAGE_TABLE = {  # §12.6: the two answers -> what happens to the finding
    frozenset({"fixed"}): "closed",
    frozenset({"counts"}): "work",
    frozenset({"counts", "fixed"}): "work",
    frozenset({"note"}): "note",
    frozenset({"note", "fixed"}): "note",
    frozenset({"counts", "note"}): "third",
}
STRUCTURAL_CHANGES = ("modules", "interface", "responsibility")  # §12.4: what a structural finding's fix changes
ITEM_DONE = ("done", "blocked", "ruled")
ANYWHERE = ("cold-read", "claims-pass")  # §13.4: these findings are recorded whatever line they are on
GIT_TIMEOUT = 60  # seconds for `git log` at init
COMMIT_RE = re.compile(r'^(?:Revert ")?\[(?P<prefix>[A-Z]\d+)-c(?P<cycle>\d+)\]')


class StagesError(Exception):
    """A command the stage machine refuses; nothing is written."""


def _load_scorecard() -> ModuleType:
    """The scorecard's own grade rule and statuses, so a grade is computed in one place only."""
    spec = importlib.util.spec_from_file_location("contraction_stages_scorecard", REPO / "tools" / "scorecard.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sc = _load_scorecard()


def new_stages(split_by: str = "cost") -> dict[str, Any]:
    return {"stage": "structural", "run": 1, "floor": 0, "split_by": split_by, "cycles": {}, "low": None, "best": {},
            "best_from": {}, "stage1_ends": [], "notes": {}, "triage": None, "items": {}, "next_item": 1, "batches": [],
            "retry_queue": [], "batch_reverts": {}, "closed_small": [], "kind_rulings": {}, "named": {},
            "used_cycles": [], "closing": None, "ending": None, "warnings": [], "carried": [], "undo": None,
            "reverted_cycles": [], "anywhere": {}, "anywhere_lineless": {}}


# --- reading the ledger ---------------------------------------------------------------------------------------------


def _st(state: dict[str, Any]) -> dict[str, Any]:
    if KEY not in state:
        raise StagesError("the ledger has no 'stages' key: run `stages.py init` first")
    st: dict[str, Any] = state[KEY]
    return st


def _finding(state: dict[str, Any], fid: str) -> dict[str, Any]:
    if fid not in state["findings"]:
        raise StagesError(f"unknown finding {fid}")
    f: dict[str, Any] = state["findings"][fid]
    return f


def is_open(f: dict[str, Any]) -> bool:
    """Open counts against the grade; a blocked finding is still open (§12.6)."""
    return f["status"] in sc.COUNTED


def counted_structural(state: dict[str, Any], st: dict[str, Any]) -> list[dict[str, Any]]:
    return [f for f in state["findings"].values()
            if f["kind"] == "structural" and is_open(f) and f["raised_cycle"] >= st["floor"]]


def workable_structural(state: dict[str, Any], st: dict[str, Any]) -> list[str]:
    """Open and not blocked; the cells with the most workable findings first (§12.6 step 2)."""
    work = [f for f in counted_structural(state, st) if f["status"] == "open"]
    per_cell: dict[str, int] = {}
    for f in work:
        per_cell[f["cell"]] = per_cell.get(f["cell"], 0) + 1
    work.sort(key=lambda f: (-per_cell[f["cell"]], f["cell"], int(f["id"][1:])))
    return [f["id"] for f in work]


def live_grades(state: dict[str, Any]) -> dict[str, int]:
    grades: dict[str, int] = sc.current_grades(state)
    return grades


def next_cycle(state: dict[str, Any], st: dict[str, Any]) -> int:
    used = [c["cycle"] for c in state["cycles"]] + st["used_cycles"]
    return max(used, default=0) + 1


def last_cycle(state: dict[str, Any], st: dict[str, Any]) -> int:
    return next_cycle(state, st) - 1


# --- files and packages ---------------------------------------------------------------------------------------------


def package_of_file(path: str) -> str:
    """``src/tariff_compiler/<pkg>/...`` -> ``pkg``; a top-level module -> ``toplevel``; else the path is the row."""
    parts = Path(path).parts
    if len(parts) >= 3 and parts[:2] == ("src", "tariff_compiler"):
        return "toplevel" if len(parts) == 3 else parts[2]
    return path


def _file_of(qual: str, root: Path) -> str | None:
    parts = qual.split(".")
    for k in range(len(parts), 0, -1):
        cand = "src/" + "/".join(parts[:k]) + ".py"
        if (root / cand).exists():
            return cand
    return None


def _moved_to(path: str, rename_map: dict[str, Any], root: Path) -> str | None:
    for pair in rename_map.get("pairs", []):
        if path in pair.get("from", []):
            new: str = pair["new"]
            return new
    if not (path.startswith("src/") and path.endswith(".py")):
        return None
    module = path[4:-3].replace("/", ".")
    targets = sorted({t for r in rename_map.get("renames", []) if r["old"].startswith(module + ".")
                      for t in [_file_of(r["new"], root)] if t and t != path})
    return targets[0] if targets else None


def resolve_file(path: str, rename_map: dict[str, Any], root: Path) -> str:
    """Where a cited file lives now: follow the rename map until the file exists (or the map says nothing more)."""
    seen: set[str] = set()
    while path and not (root / path).exists() and path not in seen:
        seen.add(path)
        nxt = _moved_to(path, rename_map, root)
        if nxt is None:
            break
        path = nxt
    return path


# --- syncing with the scorecard ------------------------------------------------------------------------------------


def _counts(entry: dict[str, Any]) -> bool:
    return bool(entry["gate"] == "pass" and not entry["reverted"])


def plateau_count(st: dict[str, Any]) -> int:
    """Counted cycles of the current run since its last progress; its first counted cycle is the baseline."""
    run, seen = 0, False
    for _, e in sorted(st["cycles"].items(), key=lambda kv: int(kv[0])):
        if e["run"] != st["run"] or not _counts(e):
            continue
        if not seen:
            seen, run = True, 0
            continue
        run = 0 if e["progress"] else run + 1
    return run


def _grade_at(state: dict[str, Any], cell: str, cycle: int) -> int | None:
    """A cell's grade as the ledger computed it at its last grading up to ``cycle``."""
    grades = [g for c, g in state["cells"].get(cell, {}).get("history", []) if c <= cycle]
    return grades[-1] if grades else None


def _evaluate_cycle(state: dict[str, Any], st: dict[str, Any], rec: dict[str, Any], count: int,
                    reverted: bool) -> dict[str, Any]:
    """A counted cycle judges its own confirmed structural fixes and those ``carried`` from cycles that did not count
    since the last counted one (their gate failed or they were reverted: the marks did not move with them)."""
    entry = {"run": st["run"], "kind": "structural", "gate": rec["gate"], "reverted": reverted,
             "progress": False, "fixes": [], "carried": [], "open_structural": count}
    fixes = [fid for fid in rec.get("closed", []) if state["findings"][fid]["kind"] == "structural"
             and state["findings"][fid]["raised_cycle"] >= st["floor"]]
    entry["fixes"] = fixes
    if not _counts(entry):
        st["carried"] = [*st["carried"], *(f for f in fixes if f not in st["carried"])]
        return entry
    entry["carried"], st["carried"] = st["carried"], []
    baseline = not any(e["run"] == st["run"] and _counts(e) for e in st["cycles"].values())
    judged = entry["carried"] + fixes
    if not baseline and judged:
        new_low = st["low"] is not None and count < st["low"]
        new_best = False
        for fid in judged:
            cell = state["findings"][fid]["cell"]
            grade, best = _grade_at(state, cell, rec["cycle"]), st["best"].get(cell)
            new_best |= grade is not None and best is not None and grade > best
        entry["progress"] = new_low or new_best
    return entry


def _move_marks(st: dict[str, Any], count: int | None, grades: dict[str, int], cycle: int) -> None:
    """``cycle``: the ledger cycle these grades come from; a cell's first best records it (see ``record``'s merge)."""
    if count is not None:
        st["low"] = count if st["low"] is None else min(st["low"], count)
    for cell, g in grades.items():
        if st["best"].get(cell) is None:
            st["best"][cell] = g
            st.setdefault("best_from", {})[cell] = cycle
        else:
            st["best"][cell] = max(st["best"][cell], g)


def _marks_view(state: dict[str, Any], st: dict[str, Any]) -> tuple[int, dict[str, int]]:
    """The open structural count and the grades as the ledger shows them, with every carried fix still open: a ruling
    moves the marks at once, an uncredited fix only at the next counted cycle."""
    carried = {fid for fid in st["carried"] if not is_open(state["findings"][fid])}
    grades = {cell: sc.grade_from([f | {"status": "open"} if f["id"] in carried else f
                                   for f in sc.cell_findings(state, cell)]) for cell in state["cells"]}
    return len(counted_structural(state, st)) + len(carried), grades


def _undo_marks(state: dict[str, Any], st: dict[str, Any], n: int) -> None:
    """A counted cycle reverted after it was recorded: it no longer counts. If it is the last cycle recorded, its marks
    are taken back and its fixes are carried to the next counted cycle."""
    entry = st["cycles"][str(n)]
    if entry["reverted"]:
        return
    entry["reverted"] = True
    if entry["kind"] != "structural" or entry["gate"] != "pass":
        return
    undo = st["undo"]
    if undo is None or undo["cycle"] != n:
        st["warnings"].append(f"cycle {n} was reverted after a later cycle was recorded: its marks stay")
        return
    st["low"], st["best"], st["best_from"] = undo["low"], undo["best"], undo["best_from"]
    st["carried"] = entry["carried"] + [f for f in entry["fixes"] if f not in entry["carried"]]
    entry["progress"], entry["carried"], st["undo"] = False, [], None


def _record_closing(state: dict[str, Any], st: dict[str, Any], rec: dict[str, Any]) -> None:
    k = rec["cycle"]
    swept = [fid for item in st["items"].values() for fid in item["findings"]]
    new_structural = [fid for fid in rec.get("new", []) if state["findings"][fid]["kind"] == "structural"]
    st["closing"] |= {"recorded": True, "confirmed": [f for f in swept if state["findings"][f]["status"] == "closed"],
                      "not_confirmed": [f for f in swept if is_open(state["findings"][f])],
                      "new_structural": new_structural}
    if new_structural:
        st["run"], st["floor"], st["stage"] = 2, k, "structural-again"
        st["low"] = len(counted_structural(state, st))
    else:
        st["stage"] = "done"
    st["carried"] = []
    st["cycles"][str(k)] = {"run": st["run"], "kind": "closing", "gate": rec["gate"],
                            "reverted": bool(rec.get("reverted")), "progress": False, "fixes": [],
                            "open_structural": len(counted_structural(state, st))}


def _is_reverted(st: dict[str, Any], rec: dict[str, Any]) -> bool:
    return bool(rec.get("reverted")) or rec["cycle"] in st["reverted_cycles"]


def _record_cycles(state: dict[str, Any], st: dict[str, Any]) -> None:
    for rec in state["cycles"]:  # a revert after the cycle was recorded
        if _is_reverted(st, rec) and str(rec["cycle"]) in st["cycles"]:
            _undo_marks(state, st, rec["cycle"])
    pending = sorted((c for c in state["cycles"] if str(c["cycle"]) not in st["cycles"]), key=lambda c: c["cycle"])
    if st["floor"] > 0 and len(pending) > 1:
        raise StagesError(f"cycles {[c['cycle'] for c in pending]} were ingested without stages.py in between")
    for rec in pending:
        n = rec["cycle"]
        if st["stage"] == "closing" and st["closing"] and st["closing"]["cycle"] == n:
            _record_closing(state, st, rec)
            continue
        if st["stage"] not in STRUCTURAL_STAGES:
            st["cycles"][str(n)] = {"run": st["run"], "kind": "out_of_stage", "gate": rec["gate"], "reverted": True,
                                    "progress": False, "fixes": [], "open_structural": None}
            st["warnings"].append(f"cycle {n} was ingested in stage {st['stage']}, where nothing is graded")
            continue
        # the scorecard's own count is the stage-1 count while every structural finding counts (floor 0); later
        # only the newest cycle can be pending, so the ledger as it stands is the state after it
        count = rec["open_structural"] if st["floor"] == 0 else len(counted_structural(state, st))
        undo = {"cycle": n, "low": st["low"], "best": dict(st["best"]), "best_from": dict(st["best_from"])}
        entry = st["cycles"][str(n)] = _evaluate_cycle(state, st, rec, count, _is_reverted(st, rec))
        if _counts(entry):  # the marks move only with a counted cycle
            st["undo"] = undo
            _move_marks(st, count, rec.get("grades", {}), n)


def _settle_items(state: dict[str, Any], st: dict[str, Any]) -> None:
    for item in st["items"].values():
        if item["status"] in ITEM_DONE:
            continue
        live = [fid for fid in item["findings"] if state["findings"][fid]["kind"] == "small"]
        if live != item["findings"]:
            item["findings"] = live
        if not any(is_open(state["findings"][fid]) for fid in live):
            item["status"] = "ruled"


def _end_stage1(state: dict[str, Any], st: dict[str, Any], root: Path) -> None:
    if st["stage"] not in STRUCTURAL_STAGES or not any(e["run"] == st["run"] for e in st["cycles"].values()):
        return  # stage 1 ends at a grading: a run with no recorded cycle has not been graded yet
    if not workable_structural(state, st):
        reason = "no_workable"
    elif plateau_count(st) >= PLATEAU:
        reason = "plateau"
    else:
        return
    st["stage1_ends"].append({"run": st["run"], "reason": reason, "after_cycle": last_cycle(state, st),
                              "open_structural": sorted(f["id"] for f in counted_structural(state, st))})
    if st["stage"] == "structural-again":
        st["stage"] = "done"
    else:
        _start_triage(state, st, root)


def _start_triage(state: dict[str, Any], st: dict[str, Any], root: Path) -> None:
    ruled_down = {fid for fid, r in st["kind_rulings"].items() if r["to"] == "small"}
    findings = sorted((fid for fid, f in state["findings"].items()
                       if f["kind"] == "small" and is_open(f) and fid not in ruled_down), key=lambda x: int(x[1:]))
    st["stage"] = "triage"
    st["triage"] = {"findings": findings, "answers": {}, "third": {}, "outcomes": {}, "done": False}
    _finish_triage_if_complete(state, st, root)


def sync(state: dict[str, Any], root: Path = REPO) -> dict[str, Any]:
    """Bring the stage machine up to date with whatever the scorecard did since the last run."""
    st = _st(state)
    _record_cycles(state, st)
    if any(e["run"] == st["run"] for e in st["cycles"].values()):  # marks start at the run's first grading
        _move_marks(st, *_marks_view(state, st), max((c["cycle"] for c in state["cycles"]), default=0))
    _settle_items(state, st)
    _end_stage1(state, st, root)
    if st["stage"] == "triage":
        _finish_triage_if_complete(state, st, root)
    if st["stage"] == "sweep" and _sweep_over(st):
        st["stage"] = "closing"
    if st["stage"] == "done":
        st["ending"] = ending(state, st)
    return st


# --- notes and the filter --------------------------------------------------------------------------------------------


def add_note(st: dict[str, Any], note: dict[str, Any]) -> bool:
    """One note per file and line; the first one kept wins."""
    key = f"{note.get('file')}:{note.get('line')}"
    if key in st["notes"]:
        return False
    st["notes"][key] = {k: note.get(k) for k in ("cell", "file", "line", "what", "source", "reviewer", "cycle")}
    return True


def _removal(stage: str, nf: dict[str, Any], changed: dict[str, list[int]]) -> str | None:
    """Why the filter takes a new finding out of a review, or None to keep it."""
    if stage != "structural" and nf.get("kind") == "small":
        return "small finding after the triage"
    if stage == "closing" and nf.get("source") not in ANYWHERE and nf.get("line") not in changed.get(
            nf.get("file") or "", []):
        return "structural finding not on a line changed since the cell's last grading"
    return None


def _incomplete(nf: dict[str, Any]) -> str | None:
    """§12.4: a structural finding names what its fix changes, a small one its cost; otherwise it is sent back once."""
    if nf.get("kind") == "structural" and nf.get("changes") not in STRUCTURAL_CHANGES:
        return "structural finding names none of modules / interface / responsibility"
    if nf.get("kind") == "small" and not nf.get("cost"):
        return "small finding states no cost"
    return None


def _keep_anywhere(st: dict[str, Any], cyc: int, nf: dict[str, Any]) -> None:
    """Remember the line of a kept cold-read or claims-pass finding, for the scorecard's ``--changed``. A finding with
    no line (a core question failed by the readers) marks its file instead: ``--changed-out`` then lists ``null`` for
    that file, the only value ``scorecard.py``'s lock check matches a line-less finding against."""
    if nf.get("source") not in ANYWHERE or not nf.get("file"):
        return
    file, line = nf["file"], nf.get("line")
    if line is None:
        files = st.setdefault("anywhere_lineless", {}).setdefault(str(cyc), [])
        files += [] if file in files else [file]
        return
    lines = st["anywhere"].setdefault(str(cyc), {}).setdefault(file, [])
    lines += [] if line in lines else [line]


def _changed_for_scorecard(changed: dict[str, Any], anywhere: dict[str, list[int]],
                           lineless: list[str]) -> dict[str, list[Any]]:
    """Each file's changed lines in order, then ``null`` if a line-less finding on it must pass the lock (a ``null``
    in the given map is kept too)."""
    merged: dict[str, set[int]] = {}
    whole: set[str] = set(lineless)
    for src in (changed, anywhere):
        for file, lines in src.items():
            merged.setdefault(file, set()).update(ln for ln in lines if ln is not None)
            whole |= {file} if None in lines else set()
    for file in whole:
        merged.setdefault(file, set())
    return {f: [*sorted(ls), *([None] if f in whole else [])] for f, ls in sorted(merged.items())}


def filter_review(state: dict[str, Any], review: dict[str, Any], changed: dict[str, Any] | None = None,
                  root: Path = REPO) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (the review the scorecard should ingest, a summary). Removed findings and the notes list become notes.
    The summary's ``changed`` is the map to pass to ``scorecard.py ingest --changed``: the given lines plus the line of
    every kept cold-read or claims-pass finding of this cycle (so a lock does not reject it either)."""
    st = sync(state, root)
    stage = st["stage"]
    if stage not in (*STRUCTURAL_STAGES, "closing"):
        raise StagesError(f"nothing is graded in stage {stage}")
    if stage == "closing":
        if not st["closing"]:
            raise StagesError("run `closing start` before filtering the closing grading's reviews")
        changed = changed if changed is not None else st["closing"]["changed"]
    who, cyc = review.get("reviewer"), next_cycle(state, st) if stage != "closing" else st["closing"]["cycle"]
    kept, removed, send_back = [], [], []
    for nf in review.get("new_findings", []):
        reason = _removal(stage, nf, changed or {})
        if reason:
            removed.append(nf)
            add_note(st, {**nf, "source": f"filtered: {reason}", "reviewer": who, "cycle": cyc})
            continue
        kept.append(nf)
        _keep_anywhere(st, cyc, nf)
        why = _incomplete(nf)
        if why:
            send_back.append({"cell": nf["cell"], "file": nf.get("file"), "line": nf.get("line"), "why": why})
    for note in review.get("notes", []):
        add_note(st, {**note, "source": "reviewer notes", "reviewer": who, "cycle": cyc})
    out = {k: v for k, v in review.items() if k != "notes"} | {"new_findings": kept}
    summary = {"mode": stage, "kept": len(kept), "removed": len(removed), "notes": len(st["notes"]),
               "send_back": send_back,
               "changed": _changed_for_scorecard(changed or {}, st["anywhere"].get(str(cyc), {}),
                                                 st.get("anywhere_lineless", {}).get(str(cyc), []))}
    return out, summary


# --- recording a cycle --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CycleFacts:
    """What the orchestrator knows about a cycle beyond the reviews: the findings its committed change named, whether
    that change was reverted, and the packages it merged (new cell -> the cells it replaced)."""

    cycle: int
    named: tuple[str, ...] = ()
    reverted: bool = False
    merge: dict[str, list[str]] = field(default_factory=dict)


def record(state: dict[str, Any], facts: CycleFacts, root: Path = REPO) -> dict[str, Any]:
    """After ``scorecard.py ingest`` (and ``revert``) of a cycle: its progress, the findings its change named."""
    st = _st(state)
    _refuse_own_revert_of_named(state, st, facts)
    for new, olds in facts.merge.items():
        _seed_merged(st, new, olds, facts.cycle)
    for fid in facts.named:
        _finding(state, fid)
        if facts.cycle not in st["named"].setdefault(fid, []):
            st["named"][fid].append(facts.cycle)
    if facts.reverted and facts.cycle not in st["reverted_cycles"]:
        st["reverted_cycles"].append(facts.cycle)
    sync(state, root)
    entry: dict[str, Any] | None = st["cycles"].get(str(facts.cycle))
    if entry is None:
        raise StagesError(f"cycle {facts.cycle} is not in the ledger: ingest it with tools/scorecard.py first")
    return entry


def _refuse_own_revert_of_named(state: dict[str, Any], st: dict[str, Any], facts: CycleFacts) -> None:
    """A reverted change that named findings is reverted with ``tools/scorecard.py revert``: its ``reverts`` is the one
    count of stage-1 reverts toward blocking (§12.6), so ``record --reverted`` never stands in for it."""
    if not (facts.reverted or facts.cycle in st["reverted_cycles"]):
        return
    named = sorted(set(facts.named) | {fid for fid, cs in st["named"].items() if facts.cycle in cs},
                   key=lambda x: int(x[1:]) if x[1:].isdigit() else 0)
    rec = next((c for c in state["cycles"] if c["cycle"] == facts.cycle), None)
    if named and rec is not None and not rec.get("reverted"):
        raise StagesError(f"cycle {facts.cycle}'s change named {named}: revert it with `tools/scorecard.py revert "
                          f"--cycle {facts.cycle} --findings {','.join(named)}` (only its revert counts toward "
                          f"blocking), then record")


def _seed_merged(st: dict[str, Any], new: str, olds: list[str], cycle: int) -> None:
    """A merged package's cell starts from the lowest best grade of the cells it replaced (§12.6). The same result
    whether or not another command already synced cycle ``cycle``: a best derived from that cycle's grades or later is
    raised to the seed, never kept below it."""
    bests = [st["best"][o] for o in olds if st["best"].get(o) is not None]
    if not bests:
        return
    since = st.setdefault("best_from", {}).get(new)
    if new not in st["best"]:
        st["best"][new], st["best_from"][new] = min(bests), cycle
    elif since is not None and since >= cycle:
        st["best"][new] = max(min(bests), st["best"][new])
    else:
        raise StagesError(f"{new} was graded before cycle {cycle}: a merge names the new package's cell in the cycle "
                          f"of its first grading")


# --- triage ----------------------------------------------------------------------------------------------------------


def _rename_map(root: Path) -> dict[str, Any]:
    path = root / "contraction" / "rename_map.json"
    data: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    return data


def triage_list(state: dict[str, Any], root: Path = REPO) -> dict[str, list[dict[str, Any]]]:
    st = sync(state, root)
    tri = st["triage"]
    if tri is None:
        raise StagesError("the triage has not started (stage 1 is not over)")
    rmap = _rename_map(root)
    by_pkg: dict[str, list[dict[str, Any]]] = {}
    for fid in tri["findings"]:
        f = state["findings"][fid]
        now = resolve_file(f.get("file") or "", rmap, root)
        by_pkg.setdefault(package_of_file(now), []).append(
            {"id": fid, "cell": f["cell"], "file": f.get("file"), "file_now": now, "line": f.get("line"),
             "what": f.get("what"), "fix": f.get("fix"), "answers": sorted(tri["answers"].get(fid, {}))})
    return by_pkg


def _answer(raw: Any) -> dict[str, Any]:
    ans = {"answer": raw} if isinstance(raw, str) else dict(raw)
    if ans.get("answer") not in ANSWERS:
        raise StagesError(f"a triage answer is one of {ANSWERS}, not {ans.get('answer')!r}")
    return ans


def triage_ingest(state: dict[str, Any], files: list[dict[str, Any]], root: Path = REPO) -> dict[str, Any]:
    st = sync(state, root)
    tri = st["triage"]
    if st["stage"] != "triage" or tri is None:
        raise StagesError(f"triage answers are taken in stage triage, not {st['stage']}")
    taken, rejected = 0, []
    for doc in files:
        who = doc["reviewer"]
        for fid, raw in doc["answers"].items():
            prior = tri["answers"].setdefault(fid, {}) if fid in tri["findings"] else None
            if prior is None:
                rejected.append([fid, "not on the triage list"])
            elif who not in prior and len(prior) >= 2:
                rejected.append([fid, "already has two answers"])
            else:
                prior[who] = _answer(raw)
                taken += 1
    for fid, prior in tri["answers"].items():
        if len(prior) == 2:
            tri["outcomes"][fid] = TRIAGE_TABLE[frozenset(a["answer"] for a in prior.values())]
    _finish_triage_if_complete(state, st, root)
    return {"taken": taken, "rejected": rejected, "stage": st["stage"], **_triage_progress(tri)}


def _triage_progress(tri: dict[str, Any]) -> dict[str, Any]:
    return {"unanswered": [f for f in tri["findings"] if f not in tri["outcomes"]],
            "for_third_reviewer": [f for f in tri["findings"]
                                   if tri["outcomes"].get(f) == "third" and f not in tri["third"]]}


def triage_rule(state: dict[str, Any], ruling: dict[str, str], root: Path = REPO) -> dict[str, Any]:
    """The third reviewer rules once, on every counts-versus-note finding together."""
    st = sync(state, root)
    tri = st["triage"]
    if st["stage"] != "triage" or tri is None:
        raise StagesError(f"a triage ruling is taken in stage triage, not {st['stage']}")
    progress = _triage_progress(tri)
    if progress["unanswered"]:
        raise StagesError(f"the third reviewer rules after every finding has two answers: {progress['unanswered']}")
    due = progress["for_third_reviewer"]
    if sorted(ruling) != sorted(due):
        raise StagesError(f"the ruling must cover exactly the split findings {due}, once")
    bad = {f: r for f, r in ruling.items() if r not in ("counts", "note")}
    if bad:
        raise StagesError(f"a third-reviewer ruling is counts or note: {bad}")
    tri["third"] |= ruling
    _finish_triage_if_complete(state, st, root)
    return {"stage": st["stage"], **_triage_progress(tri)}


def _final_outcome(tri: dict[str, Any], fid: str) -> str | None:
    out: str | None = tri["outcomes"].get(fid)
    if out == "third":
        rul = tri["third"].get(fid)
        return None if rul is None else ("work" if rul == "counts" else "note")
    return out


def _apply_outcome(state: dict[str, Any], st: dict[str, Any], fid: str, out: str | None, root: Path) -> None:
    f = state["findings"][fid]
    if out == "closed":
        f["status"] = "closed"
        st["closed_small"].append(fid)
    elif out == "note":
        f["status"] = "note"
        add_note(st, {**f, "source": "triage", "reviewer": None, "cycle": last_cycle(state, st)})
    else:
        add_item(state, st, [fid], root)


def _finish_triage_if_complete(state: dict[str, Any], st: dict[str, Any], root: Path) -> None:
    tri = st["triage"]
    if tri is None or tri["done"]:
        return
    live = [fid for fid in tri["findings"]
            if state["findings"][fid]["kind"] == "small" and is_open(state["findings"][fid])]
    if any(_final_outcome(tri, fid) is None for fid in live):
        return
    for fid in live:
        _apply_outcome(state, st, fid, _final_outcome(tri, fid), root)
    for fid, r in st["kind_rulings"].items():
        if r["to"] == "small" and is_open(state["findings"][fid]) and not _item_of(st, fid):
            add_item(state, st, [fid], root, ruled_down=True)
    lock = last_cycle(state, st)
    for cell, rec in state["cells"].items():
        if rec.get("locked_at") is None and not any(is_open(f) for f in sc.cell_findings(state, cell)):
            rec["locked_at"] = lock
    tri["done"] = True
    tri["counts"] = {o: sum(_final_outcome(tri, f) == o for f in live) for o in ("closed", "work", "note")}
    st["stage"] = "sweep"
    if _sweep_over(st):
        st["stage"] = "closing"


# --- work list and sweep -------------------------------------------------------------------------------------------


def _item_of(st: dict[str, Any], fid: str) -> str | None:
    return next((iid for iid, it in st["items"].items() if fid in it["findings"]), None)


def _item_shape(state: dict[str, Any], fids: list[str], root: Path) -> dict[str, Any]:
    """Where an item's findings live now, its package, and whether it crosses packages (then ``--assign`` is due)."""
    rmap = _rename_map(root)
    files = {fid: resolve_file(state["findings"][fid].get("file") or "", rmap, root) for fid in fids}
    pkgs = sorted({package_of_file(p) for p in files.values()})
    cells = {sc.package_of(state["findings"][fid]["cell"]) for fid in fids}
    return {"package": pkgs[0] if pkgs else "toplevel", "files": files,
            "crosses": len(pkgs) > 1 or "whole-repo" in cells, "assigned": False}


def add_item(state: dict[str, Any], st: dict[str, Any], fids: list[str], root: Path,
             ruled_down: bool = False) -> str:
    iid = f"W{st['next_item']}"
    st["next_item"] += 1
    blocked = all(state["findings"][fid]["status"] == "blocked" for fid in fids)
    st["items"][iid] = {"id": iid, "findings": list(fids), **_item_shape(state, fids, root),
                        "cost": state["findings"][fids[0]]["cell"].rsplit("/", 1)[1], "ruled_down": ruled_down,
                        "status": "blocked" if blocked else "todo", "batches": [], "retry": False, "commit": None}
    return iid


def assign_due(st: dict[str, Any]) -> list[str]:
    """Items that cross packages and still wait for ``worklist --assign`` to the package of the single definition."""
    return [iid for iid, it in st["items"].items()
            if it["crosses"] and not it.get("assigned") and it["status"] == "todo"]


def worklist(state: dict[str, Any], group: list[str] | None, assign: dict[str, str], root: Path = REPO
             ) -> dict[str, Any]:
    st = sync(state, root)
    if group:
        found = [_item_of(st, fid) for fid in group]
        iids = list(dict.fromkeys(i for i in found if i is not None))
        if len(iids) != len(set(found)) or any(st["items"][i]["batches"] for i in iids):
            raise StagesError("only findings on the work list whose items no batch has taken can be grouped")
        keep, *rest = iids
        for iid in rest:
            st["items"][keep]["findings"] += st["items"].pop(iid)["findings"]
        st["items"][keep] |= _item_shape(state, st["items"][keep]["findings"], root)
    for iid, pkg in assign.items():
        if iid not in st["items"]:
            raise StagesError(f"unknown work-list item {iid}")
        st["items"][iid] |= {"package": pkg, "assigned": True}
    by_pkg: dict[str, list[dict[str, Any]]] = {}
    for it in st["items"].values():
        by_pkg.setdefault(it["package"], []).append(it)
    return {"stage": st["stage"], "packages": by_pkg, "assign_due": assign_due(st)}


def _sweep_over(st: dict[str, Any]) -> bool:
    pending = any(b["outcome"] is None for b in st["batches"])
    return not pending and all(it["status"] in ITEM_DONE for it in st["items"].values())


def _retry_batch(st: dict[str, Any]) -> dict[str, Any] | None:
    while st["retry_queue"]:
        spec = st["retry_queue"].pop(0)
        for i in spec["items"]:
            st["items"][i]["retry"] = False
        items = [i for i in spec["items"] if st["items"][i]["status"] == "todo"]
        if items:
            return {"package": spec["package"], "items": items, "split": spec["split"], "retry_of": spec["retry_of"]}
    return None


def _fresh_batch(st: dict[str, Any]) -> dict[str, Any] | None:
    """All the untried items of one package: the package with the most first."""
    fresh: dict[str, list[str]] = {}
    for iid, it in st["items"].items():
        if it["status"] == "todo" and not it["retry"]:
            fresh.setdefault(it["package"], []).append(iid)
    if not fresh:
        return None
    pkg = min(fresh, key=lambda p: (-len(fresh[p]), p))
    return {"package": pkg, "items": fresh[pkg], "split": None, "retry_of": None}


def sweep_next(state: dict[str, Any], root: Path = REPO) -> dict[str, Any] | None:
    st = sync(state, root)
    if st["stage"] != "sweep":
        raise StagesError(f"sweep batches run in stage sweep, not {st['stage']}")
    pending = [b for b in st["batches"] if b["outcome"] is None]
    if pending:
        return dict(pending[0])
    if assign_due(st):
        raise StagesError(f"items {assign_due(st)} cross packages: `worklist --assign` each to the package that will "
                          f"hold the single definition first")
    batch = _retry_batch(st) or _fresh_batch(st)
    if batch is None:
        return None
    n = next_cycle(state, st)
    st["used_cycles"].append(n)
    batch |= {"cycle": n, "outcome": None,
              "findings": [fid for i in batch["items"] for fid in st["items"][i]["findings"]]}
    for i in batch["items"]:
        st["items"][i]["batches"].append(n)
    st["batches"].append(batch)
    return dict(batch)


def _batch(st: dict[str, Any], cycle: int) -> dict[str, Any]:
    b: dict[str, Any]
    for b in st["batches"]:
        if b["cycle"] == cycle:
            if b["outcome"] is not None:
                raise StagesError(f"batch {cycle} is already {b['outcome']}")
            return b
    raise StagesError(f"no sweep batch has cycle {cycle}")


def sweep_done(state: dict[str, Any], cycle: int, items: list[str] | None, root: Path = REPO) -> dict[str, Any]:
    st = sync(state, root)
    b = _batch(st, cycle)
    named = items if items is not None else b["items"]
    if not set(named) <= set(b["items"]):
        raise StagesError(f"items {sorted(set(named) - set(b['items']))} are not in batch {cycle}")
    b["outcome"] = "kept"
    for iid in named:
        it = st["items"][iid]
        it["status"], it["commit"] = "done", cycle
        for fid in it["findings"]:
            st["named"].setdefault(fid, []).append(cycle)
    sync(state, root)
    return {"batch": b, "stage": st["stage"]}


def sweep_reverted(state: dict[str, Any], cycle: int, root: Path = REPO) -> dict[str, Any]:
    """A finding named by two reverted changes is blocked (§12.6), counting the stage-1 reverts the scorecard holds
    (``reverts``) and the reverted batches; what is left of a reverted batch is retried, split by cost."""
    st = sync(state, root)
    b = _batch(st, cycle)
    b["outcome"] = "reverted"
    blocked = []
    for fid in b["findings"]:
        st["named"].setdefault(fid, []).append(cycle)
        st["batch_reverts"][fid] = st["batch_reverts"].get(fid, 0) + 1
        f = state["findings"][fid]
        if f.get("reverts", 0) + st["batch_reverts"][fid] >= 2 and f["status"] == "open":
            f["status"] = "blocked"
            blocked.append(fid)
    splits: dict[str, list[str]] = {}
    for iid in b["items"]:
        it = st["items"][iid]
        if all(state["findings"][fid]["status"] == "blocked" for fid in it["findings"]):
            it["status"] = "blocked"
        elif it["status"] == "todo":
            key = it["cost"] if st["split_by"] == "cost" else sorted(it["files"].values())[0]
            splits.setdefault(key, []).append(iid)
            it["retry"] = True
    for key in sorted(splits):
        st["retry_queue"].append({"package": b["package"], "items": splits[key], "split": key, "retry_of": cycle})
    sync(state, root)
    return {"blocked": blocked, "retries": [s for s in st["retry_queue"] if s["retry_of"] == cycle],
            "stage": st["stage"]}


# --- closing grading -------------------------------------------------------------------------------------------------


def _holds(row: str, pkg: str) -> bool:
    """A cell's package (row) holds a file's package: the same, or a directory row (the docs pass's package pages)."""
    return row == pkg or pkg.startswith(row + "/")


def closing_start(state: dict[str, Any], changed: dict[str, Any], root: Path = REPO) -> dict[str, Any]:
    st = sync(state, root)
    if st["stage"] != "closing":
        raise StagesError(f"the closing grading runs in stage closing, not {st['stage']}")
    if st["closing"]:
        return dict(st["closing"])
    pkgs = {package_of_file(f) for f, lines in changed.items() if lines}
    cells = {c for c in state["cells"] if any(_holds(sc.package_of(c), p) for p in pkgs)
             or (pkgs and sc.package_of(c) == "whole-repo")}
    work = [fid for it in st["items"].values() for fid in it["findings"]]
    cells |= {state["findings"][fid]["cell"] for fid in work}
    if not cells:
        st["closing"] = {"cycle": None, "cells": [], "findings": [], "changed": changed, "recorded": True,
                         "confirmed": [], "not_confirmed": [], "new_structural": []}
        st["stage"] = "done"
        st["ending"] = ending(state, st)
        return dict(st["closing"])
    k = next_cycle(state, st)
    st["used_cycles"].append(k)
    st["closing"] = {"cycle": k, "cells": sorted(cells), "findings": sorted(work, key=lambda x: int(x[1:])),
                     "changed": changed, "recorded": False}
    return dict(st["closing"])


# --- kind rulings ----------------------------------------------------------------------------------------------------


def rule_kind(state: dict[str, Any], fid: str, kind: str, disputed_in: int | None, root: Path = REPO
              ) -> dict[str, Any]:
    """§12.5: a finding's kind may be ruled only before a change naming it was committed."""
    st = sync(state, root)
    f = _finding(state, fid)
    if kind not in ("small", "structural") or kind == f["kind"]:
        raise StagesError(f"{fid} is {f['kind']}; a kind ruling changes it to the other kind")
    if not is_open(f):
        raise StagesError(f"{fid} is {f['status']}, not open")
    when = disputed_in if disputed_in is not None else next_cycle(state, st)  # default: the dispute is ruled now
    earlier = [c for c in st["named"].get(fid, []) if c < when]
    if earlier:
        raise StagesError(f"a change naming {fid} was committed in cycle {earlier[0]}, before the dispute")
    st["kind_rulings"][fid] = {"from": f["kind"], "to": kind, "disputed_in": when, "after_cycle": last_cycle(state, st)}
    f["kind"] = kind
    tri = st["triage"]
    if tri is not None and fid in tri["findings"]:
        tri["findings"].remove(fid)  # a finding ruled either way is not triaged: its answers are not applied
    if kind == "small" and tri is not None and tri["done"]:
        add_item(state, st, [fid], root, ruled_down=True)
        if st["stage"] != "sweep":
            st["warnings"].append(f"{fid} was ruled down after the sweep: it is on the work list, unswept")
    if kind == "structural" and st["stage"] not in STRUCTURAL_STAGES:  # its work-list item drops it on the sync
        st["warnings"].append(f"{fid} was ruled up to structural after stage 1: no structural cycle will work it")
    sync(state, root)
    return {"finding": fid, "kind": kind, "stage": st["stage"], "item": _item_of(st, fid)}


# --- endings and status ----------------------------------------------------------------------------------------------


def _why_small(st: dict[str, Any], fid: str) -> str:
    iid = _item_of(st, fid)
    if iid is None:
        return "small finding not on the work list"
    if st["items"][iid]["status"] == "done":
        return "swept, but the closing reviewers did not both confirm the fix"
    return f"on the work list, not swept ({st['items'][iid]['status']})"


def _why(st: dict[str, Any], f: dict[str, Any]) -> str:
    """Why an open finding did not move, for the ending's per-cell record."""
    if f["status"] == "blocked":
        return "blocked: two reverted changes named it"
    if f["kind"] == "small":
        return _why_small(st, f["id"])
    if f["raised_cycle"] < st["floor"]:
        return "raised before the closing grading, so not workable in the second structural run"
    if any(e["reason"] == "plateau" for e in st["stage1_ends"]):
        return "stage 1 ended on a plateau before it was fixed"
    return "open structural finding"


def ending(state: dict[str, Any], st: dict[str, Any]) -> dict[str, Any]:
    open_f = [f for f in state["findings"].values() if is_open(f)]
    structural = sorted((f["id"] for f in open_f if f["kind"] == "structural"), key=lambda x: int(x[1:]))
    small = sorted((f["id"] for f in open_f if f["kind"] == "small"), key=lambda x: int(x[1:]))
    blocked = sorted((f["id"] for f in open_f if f["status"] == "blocked"), key=lambda x: int(x[1:]))
    plateau = any(e["reason"] == "plateau" for e in st["stage1_ends"])
    unblocked = [fid for fid in structural if fid not in blocked]
    name: str | None
    outside = None
    if not open_f:
        name = "Clean"
    elif not structural:
        name = "Structural clean"
    elif plateau:
        name = "Plateau"
    elif not unblocked:
        name = "Blocked"
    else:  # §12.6's table has no row for this (owner queue Q53): reported, never labelled
        name = None
        outside = {"unblocked_open_structural": unblocked,
                   "why": "no stage-1 run ended on a plateau and these open structural findings are not blocked: no "
                          "row of the §12.6 ending table fits (owner queue Q53)"}
    below = {}
    for cell, g in sorted(live_grades(state).items()):
        if g < 5:
            below[cell] = {"grade": g, "open": [{"id": f["id"], "kind": f["kind"], "status": f["status"],
                                                 "why": _why(st, f)}
                                                for f in sc.cell_findings(state, cell) if is_open(f)]}
    return {"ending": name, "outside_table": outside, "final": st["stage"] == "done", "open_structural": structural,
            "open_small": small,
            "blocked": blocked, "all_open_structural_blocked": set(structural) <= set(blocked),
            "stage1_ends": st["stage1_ends"], "below_5": below, "notes": len(st["notes"]),
            "triage": (st["triage"] or {}).get("counts"),
            "closing": {k: (st["closing"] or {}).get(k) for k in ("cycle", "confirmed", "not_confirmed")}}


def _next_action(state: dict[str, Any], st: dict[str, Any]) -> dict[str, Any]:
    stage = st["stage"]
    if stage in STRUCTURAL_STAGES:
        return {"do": "cycle", "cycle": next_cycle(state, st)}
    if stage == "triage":
        prog = _triage_progress(st["triage"])
        if prog["unanswered"]:
            return {"do": "triage-answers", "findings": prog["unanswered"]}
        return {"do": "triage-rule", "findings": prog["for_third_reviewer"]}
    return _next_step_action(st)


def _next_step_action(st: dict[str, Any]) -> dict[str, Any]:
    stage = st["stage"]
    if stage == "sweep":
        pending = [b["cycle"] for b in st["batches"] if b["outcome"] is None]
        if pending:
            return {"do": "sweep-gate", "cycle": pending[0]}
        return {"do": "worklist-assign", "items": assign_due(st)} if assign_due(st) else {"do": "sweep-next"}
    if stage == "closing":
        if not st["closing"]:
            return {"do": "closing-start"}
        return {"do": "closing-grade", "cycle": st["closing"]["cycle"], "cells": st["closing"]["cells"]}
    return {"do": "ending"}


def status(state: dict[str, Any], root: Path = REPO) -> dict[str, Any]:
    st = sync(state, root)
    return {"stage": st["stage"], "stage_number": STAGE_NUMBER[st["stage"]], "run": st["run"],
            "plateau": plateau_count(st),
            "workable_structural": workable_structural(state, st),
            "open_structural": len(counted_structural(state, st)), "low": st["low"],
            "stage1_over": st["stage"] not in STRUCTURAL_STAGES, "stage1_ends": st["stage1_ends"],
            "next_cycle": next_cycle(state, st), "next_action": _next_action(state, st), "notes": len(st["notes"]),
            "work_items": {s: sum(it["status"] == s for it in st["items"].values())
                           for s in ("todo", "done", "blocked", "ruled")},
            "warnings": st["warnings"]}


# --- init ------------------------------------------------------------------------------------------------------------


def named_from_log(text: str, prefix: str) -> dict[str, list[int]]:
    """Finding ids named by each loop commit (``[C1-c9] ... F11, F80``), reverted ones included: they were committed.
    ``text`` is ``git log --format=%B%x1e``."""
    named: dict[str, list[int]] = {}
    for msg in text.split("\x1e"):
        m = COMMIT_RE.match(msg.strip())
        if not m or m.group("prefix") != prefix:
            continue
        for fid in re.findall(r"\bF\d+\b", msg):
            cycles = named.setdefault(fid, [])
            if int(m.group("cycle")) not in cycles:
                cycles.append(int(m.group("cycle")))
    return named


def init(state: dict[str, Any], split_by: str, named: dict[str, list[int]], root: Path = REPO) -> dict[str, Any]:
    if KEY in state:
        raise StagesError("the ledger already has a 'stages' key")
    state[KEY] = new_stages(split_by)
    state[KEY]["named"] = {fid: sorted(c) for fid, c in named.items() if fid in state["findings"]}
    return status(state, root)


# --- CLI -------------------------------------------------------------------------------------------------------------


def _read(path: Path) -> Any:
    return json.loads(path.read_text())


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--state", type=Path, default=DEFAULT_STATE)
    ap.add_argument("--repo", type=Path, default=REPO, help="the tree whose rename map and files are read")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("--git-range")
    i.add_argument("--commit-prefix", default="C1")
    i.add_argument("--named-log", type=Path)
    i.add_argument("--split-by", choices=("cost", "file"), default="cost")
    sub.add_parser("status")
    sub.add_parser("sync")
    f = sub.add_parser("filter")
    f.add_argument("review", type=Path)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--changed", type=Path)
    f.add_argument("--changed-out", type=Path)
    r = sub.add_parser("record")
    r.add_argument("--cycle", type=int, required=True)
    r.add_argument("--named", default="")
    r.add_argument("--reverted", action="store_true")
    r.add_argument("--merge", action="append", default=[])
    t = sub.add_parser("triage")
    tsub = t.add_subparsers(dest="tcmd", required=True)
    tsub.add_parser("list")
    tsub.add_parser("ingest").add_argument("answers", nargs="+", type=Path)
    tsub.add_parser("rule").add_argument("ruling", type=Path)
    w = sub.add_parser("worklist")
    w.add_argument("--group", default="")
    w.add_argument("--assign", action="append", default=[])
    s = sub.add_parser("sweep")
    ssub = s.add_subparsers(dest="scmd", required=True)
    ssub.add_parser("next")
    d = ssub.add_parser("done")
    d.add_argument("--cycle", type=int, required=True)
    d.add_argument("--items")
    ssub.add_parser("reverted").add_argument("--cycle", type=int, required=True)
    c = sub.add_parser("closing")
    csub = c.add_subparsers(dest="ccmd", required=True)
    csub.add_parser("start").add_argument("--changed", type=Path)
    k = sub.add_parser("rule-kind")
    k.add_argument("--finding", required=True)
    k.add_argument("--kind", required=True, choices=("small", "structural"))
    k.add_argument("--disputed-in", type=int)
    sub.add_parser("ending")
    return ap


def _ids(text: str | None) -> list[str]:
    return [x for x in (text or "").split(",") if x]


def _init_named(a: argparse.Namespace) -> dict[str, list[int]]:
    if a.named_log:
        return named_from_log(a.named_log.read_text(), a.commit_prefix)
    if a.git_range:
        return named_from_log(_git_log(a.repo, a.git_range), a.commit_prefix)
    return {}


def _git_log(repo: Path, rng: str) -> str:
    try:
        out: str = subprocess.run(["git", "log", "--format=%B%x1e", rng], cwd=repo, capture_output=True, text=True,
                                  check=True, timeout=GIT_TIMEOUT).stdout
    except subprocess.TimeoutExpired as e:
        raise StagesError(f"git log {rng} timed out after {GIT_TIMEOUT} s") from e
    except subprocess.CalledProcessError as e:
        raise StagesError(f"git log {rng} failed: {(e.stderr or '').strip()}") from e
    except OSError as e:
        raise StagesError(f"git log {rng} failed: {e}") from e
    return out


def _filter(a: argparse.Namespace, state: dict[str, Any], root: Path) -> Any:
    out, summary = filter_review(state, _read(a.review), _read(a.changed) if a.changed else None, root)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    if a.changed_out:
        a.changed_out.write_text(json.dumps(summary["changed"], indent=1) + "\n")
    return summary


def _record(a: argparse.Namespace, state: dict[str, Any], root: Path) -> Any:
    merge = {m.split("=")[0]: m.split("=")[1].split(",") for m in a.merge}
    facts = CycleFacts(a.cycle, tuple(_ids(a.named)), a.reverted, merge)
    return {"cycle": record(state, facts, root), **status(state, root)}


def _triage(a: argparse.Namespace, state: dict[str, Any], root: Path) -> Any:
    if a.tcmd == "list":
        return triage_list(state, root)
    if a.tcmd == "ingest":
        return triage_ingest(state, [_read(p) for p in a.answers], root)
    return triage_rule(state, _read(a.ruling), root)


def _sweep(a: argparse.Namespace, state: dict[str, Any], root: Path) -> Any:
    if a.scmd == "next":
        return {"batch": sweep_next(state, root), "stage": _st(state)["stage"]}
    if a.scmd == "done":
        return sweep_done(state, a.cycle, _ids(a.items) if a.items is not None else None, root)
    return sweep_reverted(state, a.cycle, root)


COMMANDS: dict[str, Any] = {
    "init": lambda a, state, root: init(state, a.split_by, _init_named(a), root),
    "status": lambda a, state, root: status(state, root),
    "sync": lambda a, state, root: status(state, root),
    "filter": _filter,
    "record": _record,
    "triage": _triage,
    "worklist": lambda a, state, root: worklist(state, _ids(a.group), dict(x.split("=", 1) for x in a.assign), root),
    "sweep": _sweep,
    "closing": lambda a, state, root: closing_start(state, _read(a.changed) if a.changed else {}, root),
    "rule-kind": lambda a, state, root: rule_kind(state, a.finding, a.kind, a.disputed_in, root),
    "ending": lambda a, state, root: ending(state, sync(state, root)),
}


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    if not a.state.exists():
        print(json.dumps({"error": f"no ledger at {a.state}: tools/scorecard.py writes it"}))
        return 2
    state = json.loads(a.state.read_text())
    try:
        out = COMMANDS[a.cmd](a, state, a.repo)
    except StagesError as e:
        print(json.dumps({"error": str(e)}))
        return 2
    tmp = a.state.with_suffix(a.state.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=1) + "\n")
    tmp.replace(a.state)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
