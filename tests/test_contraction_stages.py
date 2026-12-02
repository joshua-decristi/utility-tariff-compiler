"""contraction/stages.py (hillclimb v11 §12.2, §12.4-§12.6): the stage machine beside tools/scorecard.py.

Every test drives the real ``tools/scorecard.py`` and ``contraction/stages.py`` through their CLIs on a temporary ledger
and a temporary tree (never the real ledger), the way the orchestrator does: filter a review, ingest it with the
scorecard, then record the cycle with the stage machine. Expected values are §12.6 applied by hand to the invented
findings below. After every stages command the ledger outside the ``stages`` key must be unchanged, apart from a
finding's ``status`` or ``kind`` and a cell's ``locked_at`` (§12.2: the only values it may write there).
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, TypedDict, Unpack

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


sc = _load(ROOT / "tools" / "scorecard.py", "stages_test_scorecard")
stages = _load(ROOT / "contraction" / "stages.py", "contraction_stages")

A = "src/tariff_compiler/alpha/one.py"
B = "src/tariff_compiler/beta/two.py"
C = "src/tariff_compiler/gamma/three.py"


def _scorecard_view(state: dict[str, Any]) -> dict[str, Any]:
    """The ledger minus what stages.py may write: its own key, a finding's status and kind, a cell's locked_at."""
    view = {k: v for k, v in state.items() if k != "stages"}
    view["findings"] = {fid: {k: v for k, v in f.items() if k not in ("status", "kind")}
                        for fid, f in state.get("findings", {}).items()}
    view["cells"] = {c: {k: v for k, v in rec.items() if k != "locked_at"} for c, rec in state.get("cells", {}).items()}
    return view


class Grading(TypedDict, total=False):
    """``fixed``: both reviewers confirm the fix; ``fixed_by_one``: only the first does. New findings and notes come
    from the first reviewer. ``changed`` goes to the scorecard; ``named`` and ``merge`` to ``stages.py record``.
    ``status_first``: ``stages.py status`` runs between the scorecard's ingest and ``record``."""

    fixed: tuple[str, ...]
    fixed_by_one: tuple[str, ...]
    new: tuple[dict[str, Any], ...]
    notes: tuple[dict[str, Any], ...]
    gate: str
    changed: dict[str, list[int]]
    named: str
    merge: str
    status_first: bool


class Loop:
    """A temporary ledger and tree, driven through both CLIs."""

    def __init__(self, tmp: Path, capsys: pytest.CaptureFixture[str]) -> None:
        self.tmp, self.capsys = tmp, capsys
        self.state = tmp / "ledger.json"
        self.repo = tmp / "repo"
        for f in (A, B, C, "src/tariff_compiler/top.py"):
            (self.repo / f).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / f).write_text("x = 1\n")
        (self.repo / "contraction").mkdir()
        (self.repo / "contraction" / "rename_map.json").write_text(json.dumps({
            "renames": [{"old": "tariff_compiler.gamma.old.Thing", "new": "tariff_compiler.beta.two.Thing"}],
            "adapters": [], "pairs": [{"new": B, "from": ["src/tariff_compiler/alpha/gone.py"]}]}))
        self.state.write_text(json.dumps(sc.new_state()))
        self.files = 0

    def ledger(self) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(self.state.read_text())
        return data

    def scorecard(self, *args: str) -> Any:
        assert sc.main(["--state", str(self.state), *args]) == 0
        return json.loads(self.capsys.readouterr().out)

    def stages(self, *args: str, ok: bool = True) -> Any:
        before = _scorecard_view(self.ledger())
        rc = stages.main(["--state", str(self.state), "--repo", str(self.repo), *args])
        out = json.loads(self.capsys.readouterr().out)
        assert rc == (0 if ok else 2), out
        assert _scorecard_view(self.ledger()) == before
        return out

    def write(self, doc: Any) -> str:
        self.files += 1
        path = self.tmp / f"doc{self.files}.json"
        path.write_text(json.dumps(doc))
        return str(path)

    def grade(self, cycle: int, grades: list[str], **g: Unpack[Grading]) -> dict[str, Any]:
        """One grading: both reviews filtered, ingested by the scorecard, recorded by the stage machine."""
        fixed, fixed_by_one = g.get("fixed", ()), g.get("fixed_by_one", ())
        new, notes, gate, changed = g.get("new", ()), g.get("notes", ()), g.get("gate", "pass"), g.get("changed")
        named, merge = g.get("named", ""), g.get("merge", "")
        r1 = {"reviewer": f"c{cycle}a", "grades": dict.fromkeys(grades, 5), "new_findings": list(new),
              "open_findings": dict.fromkeys(fixed + fixed_by_one, "fixed"), "notes": list(notes)}
        r2 = {"reviewer": f"c{cycle}b", "grades": dict.fromkeys(grades, 5), "new_findings": [],
              "open_findings": dict.fromkeys(fixed, "fixed") | dict.fromkeys(fixed_by_one, "open")}
        paths = []
        for r in (r1, r2):
            filtered = self.tmp / f"filtered{cycle}{r['reviewer']}.json"
            self.stages("filter", self.write(r), "--out", str(filtered))
            paths.append(str(filtered))
        extra = ["--changed", self.write(changed)] if changed else []
        self.scorecard("ingest", "--cycle", str(cycle), "--gate", gate, *paths, *extra)
        if g.get("status_first"):
            self.stages("status")
        out: dict[str, Any] = self.stages("record", "--cycle", str(cycle), *(["--named", named] if named else []),
                                          *(["--merge", merge] if merge else []))
        return out


def finding(cell: str, kind: str, file: str, line: int | None, **extra: Any) -> dict[str, Any]:
    base = {"cell": cell, "kind": kind, "file": file, "line": line, "what": f"w{line}", "fix": f"f{line}"}
    base |= {"changes": "modules"} if kind == "structural" else {"cost": "a constant written twice"}
    return base | extra


@pytest.fixture
def loop(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Loop:
    lp = Loop(tmp_path, capsys)
    lp.stages("init")
    return lp


# --- stage 1: progress and plateau ------------------------------------------------------------------------------------


def test_stage_one_plateau_counts_only_confirmed_structural_fixes_at_a_new_low_or_best(loop: Loop) -> None:
    # cycle 1 (baseline): structural F1 a/1, F2 b/1, F3 c/1, small F4 a/2. Open structural 3.
    loop.grade(1, ["alpha/1", "alpha/2", "beta/1", "gamma/1"],
               new=(finding("alpha/1", "structural", A, 10), finding("beta/1", "structural", B, 20),
                    finding("gamma/1", "structural", C, 30), finding("alpha/2", "small", A, 40)))
    st = loop.stages("status")
    assert (st["stage"], st["plateau"], st["workable_structural"], st["low"]) == ("structural", 0,
                                                                                  ["F1", "F2", "F3"], 3)
    assert st["next_action"] == {"do": "cycle", "cycle": 2}
    # cycle 2: F1 confirmed fixed, open structural 3 -> 2, a new low: progress
    out = loop.grade(2, ["alpha/1"], fixed=("F1",))
    assert out["cycle"]["progress"] is True and out["plateau"] == 0
    # cycle 3: a new structural F5 in a/1 (locked, so on a changed line); nothing fixed: no progress, plateau 1
    out = loop.grade(3, ["alpha/1"], new=(finding("alpha/1", "structural", A, 11),), changed={A: [11]})
    assert out["cycle"]["progress"] is False and out["plateau"] == 1
    # cycle 4: the gate failed; cycle 5: passed, then reverted. Neither breaks nor extends the run.
    assert loop.grade(4, ["alpha/1"], gate="fail")["plateau"] == 1
    loop.scorecard("ingest", "--cycle", "5", "--gate", "pass",
                   loop.write({"reviewer": "x", "grades": {"alpha/1": 5}}),
                   loop.write({"reviewer": "y", "grades": {"alpha/1": 5}}))
    assert loop.stages("record", "--cycle", "5", "--reverted")["plateau"] == 1
    assert "scorecard.py revert" in loop.stages("record", "--cycle", "5", "--named", "F5", ok=False)["error"]
    # cycle 6: F5 (structural) and F4 (small) confirmed. Open structural back to 2 = the low; a/1 back to 5 = its best;
    # a/2 reaches a new best only by a small finding closing. A count that worsened and came back: no progress.
    out = loop.grade(6, ["alpha/1", "alpha/2"], fixed=("F5", "F4"))
    assert (out["cycle"]["fixes"], out["cycle"]["progress"], out["plateau"]) == (["F5"], False, 2)
    # a ruling takes F3 out of reach: open structural 2 -> 1; the low moves with it, and that is not progress
    loop.scorecard("rule", "--finding", "F3", "--outcome", "out_of_reach")
    st = loop.stages("status")
    assert (st["low"], st["plateau"], st["stage"]) == (1, 2, "structural")
    # cycle 7: F2 confirmed, but new structural F6 in the same cell and F7 in a new cell gamma/2: open structural 2 (not
    # below the low 1), b/1 back at 3 (its best). Third counted cycle without progress: stage 1 ends on a plateau.
    out = loop.grade(7, ["beta/1", "gamma/2"], fixed=("F2",), new=(finding("beta/1", "structural", B, 21),
                                                                   finding("gamma/2", "structural", C, 40)))
    assert (out["cycle"]["fixes"], out["cycle"]["progress"], out["plateau"]) == (["F2"], False, 3)
    assert out["stage1_over"] is True
    assert out["stage1_ends"] == [{"run": 1, "reason": "plateau", "after_cycle": 7, "open_structural": ["F6", "F7"]}]
    # no small finding is open, so the triage and the sweep are empty. The closing grading (cycle 8) records a new
    # structural F8 on a changed line: stage 1 runs again, where only F8 is workable and counted (F6, F7 are not)
    assert (out["stage"], out["next_action"]) == ("closing", {"do": "closing-start"})
    closing = loop.stages("closing", "start", "--changed", loop.write({B: [22]}))
    assert (closing["cycle"], closing["cells"]) == (8, ["beta/1"])
    assert loop.stages("status")["next_action"] == {"do": "closing-grade", "cycle": 8, "cells": ["beta/1"]}
    out = loop.grade(8, ["beta/1"], new=(finding("beta/1", "structural", B, 22),), changed={B: [22]})
    assert (out["stage"], out["workable_structural"], out["open_structural"], out["plateau"]) == (
        "structural-again", ["F8"], 1, 0)
    assert out["next_action"] == {"do": "cycle", "cycle": 9}
    # cycle 9: F7, recorded before the closing grading, is confirmed fixed and takes gamma/2 from 3 to 5, above its
    # best. Only findings recorded in the closing grading or later count now: not progress, plateau 1
    out = loop.grade(9, ["gamma/2"], fixed=("F7",))
    assert (out["cycle"]["fixes"], out["cycle"]["progress"], out["plateau"]) == ([], False, 1)
    out = loop.grade(10, ["beta/1"], fixed=("F8",))
    assert out["stage1_ends"][1] == {"run": 2, "reason": "no_workable", "after_cycle": 10, "open_structural": []}
    assert out["next_action"] == {"do": "ending"}
    end = loop.stages("ending")
    assert (end["ending"], end["final"], end["open_structural"]) == ("Plateau", True, ["F6"])
    assert end["below_5"] == {"beta/1": {"grade": 3, "open": [
        {"id": "F6", "kind": "structural", "status": "open",
         "why": "raised before the closing grading, so not workable in the second structural run"}]}}


def test_a_fix_taking_its_cell_to_a_new_best_is_progress_and_a_merge_seeds_the_new_cell_after_a_status(
        loop: Loop) -> None:
    # cycle 1: structural F1 a/1, F2 b/1 (open structural 2; a/1 best 3)
    loop.grade(1, ["alpha/1", "beta/1"], new=(finding("alpha/1", "structural", A, 1),
                                              finding("beta/1", "structural", B, 2)))
    # cycle 2: F1 fixed, new structural F3 in c/1: still 2 open (no new low), but a/1 goes 3 -> 5: progress
    out = loop.grade(2, ["alpha/1", "gamma/1"], fixed=("F1",), new=(finding("gamma/1", "structural", C, 3),))
    assert (out["cycle"]["progress"], out["plateau"]) == (True, 0)
    # cycle 3: package delta replaces alpha (a/1 best 5); its first grading raises structural F4 (delta/1 at 3). The
    # orchestrator runs `status` between the scorecard's ingest and `record --merge`: the merge still seeds delta/1
    out = loop.grade(3, ["delta/1"], new=(finding("delta/1", "structural", A, 4),), merge="delta/1=alpha/1",
                     status_first=True)
    assert out["plateau"] == 1
    # cycle 4: F4 fixed takes delta/1 to 5, which is not above the best it started from (5); new F5 keeps the count
    # at 3: no progress
    out = loop.grade(4, ["delta/1", "gamma/1"], fixed=("F4",), new=(finding("gamma/1", "structural", C, 5),))
    assert (out["cycle"]["fixes"], out["cycle"]["progress"], out["plateau"]) == (["F4"], False, 2)


@pytest.mark.parametrize("status_first", [False, True], ids=["record-after-ingest", "status-between"])
def test_a_merged_cell_starts_from_the_lowest_best_of_the_cells_it_replaced(loop: Loop, status_first: bool) -> None:
    # cycle 1: structural F1 a/1, F2 b/1 (open structural 2; both cells at 3)
    loop.grade(1, ["alpha/1", "beta/1"], new=(finding("alpha/1", "structural", A, 1),
                                              finding("beta/1", "structural", B, 2)))
    # cycle 2: F1 fixed: open structural 1 (the low), a/1 best 5; b/1 best 3
    assert loop.grade(2, ["alpha/1"], fixed=("F1",))["cycle"]["progress"] is True
    # cycle 3: delta/1 replaces a/1 (best 5) and b/1 (best 3), so it starts from 3; its first grading raises F3
    # (delta/1 at 3, open structural 2). The same whether or not `status` ran between the ingest and `record`.
    out = loop.grade(3, ["delta/1"], new=(finding("delta/1", "structural", A, 3),), merge="delta/1=alpha/1,beta/1",
                     status_first=status_first)
    assert (out["cycle"]["progress"], out["plateau"]) == (False, 1)
    # cycle 4: F3 fixed takes delta/1 to 5, above the 3 it started from; open structural back to 1, not below the low:
    # progress by the new best alone
    out = loop.grade(4, ["delta/1"], fixed=("F3",))
    assert (out["cycle"]["fixes"], out["cycle"]["progress"], out["plateau"]) == (["F3"], True, 0)


def test_init_catches_up_cycles_already_ingested_and_reads_named_findings_from_git(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    lp = Loop(tmp_path, capsys)
    # three cycles ingested by the scorecard alone, before the stage machine existed
    r = {"reviewer": "a", "grades": {"alpha/1": 5, "beta/1": 5},
         "new_findings": [finding("alpha/1", "structural", A, 10), finding("beta/1", "structural", B, 20)]}
    lp.scorecard("ingest", "--cycle", "1", "--gate", "pass", lp.write(r), lp.write({"reviewer": "b", "grades": {}}))
    for n, opened in ((2, {"F1": "fixed"}), (3, {})):
        lp.scorecard("ingest", "--cycle", str(n), "--gate", "pass",
                     *(lp.write({"reviewer": w, "grades": {"alpha/1": 5}, "open_findings": opened}) for w in "ab"))
    git = ["git", "-C", str(lp.repo), "-c", "user.email=t@t", "-c", "user.name=t", "-c", "commit.gpgsign=false",
           "-c", "core.hooksPath=/dev/null"]
    for var in [k for k in os.environ if k.startswith("GIT_")]:  # a hook's GIT_DIR or GIT_INDEX_FILE must not leak in
        monkeypatch.delenv(var)
    subprocess.run([*git, "init", "-q"], check=True)
    for msg in ("[C1-c2] one change (alpha/1: F1)", 'Revert "[C1-c3] another (beta/1: F2)"', "[C3-c1] tests F2"):
        subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", msg], check=True)
    out = lp.stages("init", "--git-range", "HEAD", "--commit-prefix", "C1")
    # cycle 1 baseline; cycle 2 F1 fixed at a new low (2 -> 1): progress; cycle 3 nothing: plateau 1
    assert (out["plateau"], out["workable_structural"], out["next_cycle"]) == (1, ["F2"], 4)
    assert lp.ledger()["stages"]["named"] == {"F1": [2], "F2": [3]}
    assert lp.stages("init", ok=False)["error"] == "the ledger already has a 'stages' key"


# --- stage 2: the triage ---------------------------------------------------------------------------------------------


def _small_findings_then_triage(loop: Loop) -> None:
    """Cycle 1 raises only small findings, so no structural finding is workable after it: the triage starts."""
    loop.grade(1, ["alpha/2", "alpha/3", "alpha/4", "alpha/5", "beta/1", "beta/2", "beta/3", "gamma/1"], new=(
        finding("alpha/2", "small", A, 1), finding("alpha/3", "small", A, 2),
        finding("beta/1", "small", "src/tariff_compiler/alpha/gone.py", 3), finding("alpha/4", "small", A, 4),
        finding("alpha/5", "small", A, 5), finding("beta/2", "small", B, 6), finding("beta/3", "small", B, 7),
        finding("gamma/1", "small", "src/tariff_compiler/gamma/old.py", 8)))


def test_triage_applies_every_row_of_the_table_and_the_third_reviewers_ruling(loop: Loop) -> None:
    _small_findings_then_triage(loop)
    st = loop.stages("status")
    assert (st["stage"], st["stage1_ends"][0]["reason"]) == ("triage", "no_workable")
    assert st["next_action"] == {"do": "triage-answers", "findings": [f"F{n}" for n in range(1, 9)]}
    # the list follows the rename map: gone.py moved to beta/two.py (pairs), gamma.old's names moved to beta.two
    listed = loop.stages("triage", "list")
    assert {p: [f["id"] for f in fs] for p, fs in listed.items()} == {
        "alpha": ["F1", "F2", "F4", "F5"], "beta": ["F3", "F6", "F7", "F8"]}
    assert [f["file_now"] for f in listed["beta"]] == [B, B, B, B]
    t1 = {"F1": "fixed", "F2": "counts", "F3": "counts", "F4": "note", "F5": "note", "F6": "counts", "F7": "note",
          "F8": "counts"}
    t2 = {"F1": "fixed", "F2": "counts", "F3": "fixed", "F4": "note", "F5": "fixed", "F6": "note", "F7": "counts"}
    out = loop.stages("triage", "ingest", loop.write({"reviewer": "t1", "answers": t1}),
                      loop.write({"reviewer": "t2", "answers": {k: {"answer": v, "why": "."} for k, v in t2.items()}}))
    assert (out["unanswered"], out["for_third_reviewer"]) == (["F8"], ["F6", "F7"])
    # a third answer to one finding is refused; the third reviewer cannot rule while a finding lacks two answers
    out = loop.stages("triage", "ingest", loop.write({"reviewer": "t3", "answers": {"F1": "counts", "F99": "note"}}))
    assert out["rejected"] == [["F1", "already has two answers"], ["F99", "not on the triage list"]]
    assert "after every finding has two answers" in loop.stages("triage", "rule", loop.write({}), ok=False)["error"]
    loop.stages("triage", "ingest", loop.write({"reviewer": "t2", "answers": {"F8": "counts"}}))
    assert loop.stages("status")["next_action"] == {"do": "triage-rule", "findings": ["F6", "F7"]}
    # the ruling covers all the split findings together, once
    error = loop.stages("triage", "rule", loop.write({"F6": "counts"}), ok=False)["error"]
    assert "exactly the split findings" in error
    out = loop.stages("triage", "rule", loop.write({"F6": "counts", "F7": "note"}))
    assert out["stage"] == "sweep"
    led = loop.ledger()
    assert {fid: f["status"] for fid, f in led["findings"].items()} == {
        "F1": "closed", "F2": "open", "F3": "open", "F4": "note", "F5": "note", "F6": "open", "F7": "note",
        "F8": "open"}
    assert led["stages"]["triage"]["counts"] == {"closed": 1, "work": 4, "note": 3}
    assert led["stages"]["closed_small"] == ["F1"]
    assert sorted(led["stages"]["notes"]) == [f"{A}:4", f"{A}:5", f"{B}:7"]
    # cells left with no open finding are locked; a note does not lower a grade
    assert {c: v["locked_at"] for c, v in led["cells"].items() if v["locked_at"] is not None} == {
        "alpha/2": 1, "alpha/4": 1, "alpha/5": 1, "beta/3": 1}
    assert sc.current_grades(led)["alpha/4"] == 5
    wl = loop.stages("worklist")["packages"]
    assert {p: [i["findings"] for i in items] for p, items in wl.items()} == {
        "alpha": [["F2"]], "beta": [["F3"], ["F6"], ["F8"]]}
    # findings one change would fix become one item
    wl = loop.stages("worklist", "--group", "F6,F8", "--assign", "W1=beta")["packages"]
    assert [i["findings"] for i in wl["beta"]] == [["F2"], ["F3"], ["F6", "F8"]]


# --- the filter ------------------------------------------------------------------------------------------------------


def test_filter_keeps_everything_in_stage_one_and_keeps_notes_one_per_file_and_line(loop: Loop) -> None:
    review = {"reviewer": "r", "grades": {"alpha/1": 4}, "new_findings": [
        finding("alpha/1", "structural", A, 1, changes=None), finding("alpha/1", "small", A, 2, cost=None)],
        "notes": [{"cell": "alpha/5", "file": A, "line": 9, "what": "order"},
                  {"cell": "alpha/5", "file": A, "line": 9, "what": "same line again"}]}
    out_path = loop.tmp / "out.json"
    summary = loop.stages("filter", loop.write(review), "--out", str(out_path))
    assert (summary["mode"], summary["kept"], summary["removed"], summary["notes"]) == ("structural", 2, 0, 1)
    assert [s["why"] for s in summary["send_back"]] == [
        "structural finding names none of modules / interface / responsibility", "small finding states no cost"]
    filtered = json.loads(out_path.read_text())
    assert "notes" not in filtered and filtered["new_findings"] == review["new_findings"]
    assert loop.ledger()["stages"]["notes"][f"{A}:9"]["what"] == "order"


# --- kind rulings ----------------------------------------------------------------------------------------------------


def test_kind_rulings_only_before_a_naming_commit_and_ruled_down_goes_to_the_work_list(loop: Loop) -> None:
    loop.grade(1, ["alpha/1", "beta/1", "gamma/1"], new=(
        finding("alpha/1", "structural", A, 1), finding("beta/1", "structural", B, 2),
        finding("gamma/1", "structural", C, 3)))
    loop.grade(2, ["alpha/1"], named="F1")  # cycle 2's change named F1
    # disputed in cycle 3: a change naming F1 was committed before -> refused; disputed in cycle 2 (before that
    # cycle's commit) -> allowed
    assert "committed in cycle 2" in loop.stages("rule-kind", "--finding", "F1", "--kind", "small", ok=False)["error"]
    out = loop.stages("rule-kind", "--finding", "F1", "--kind", "small", "--disputed-in", "2")
    assert out["kind"] == "small" and loop.ledger()["findings"]["F1"]["kind"] == "small"
    # the ruling took the open structural count from 3 to 2: the low moves, and it is not progress
    st = loop.stages("status")
    assert (st["low"], st["plateau"], st["workable_structural"]) == (2, 1, ["F2", "F3"])
    # F2 and F3 are ruled against; no structural finding is workable: triage. F1 is not triaged: it is on the work
    # list already, and a triage answer for it is refused.
    for fid in ("F2", "F3"):
        loop.scorecard("rule", "--finding", fid, "--outcome", "against")
    st = loop.stages("status")
    assert st["stage"] == "sweep"
    item = loop.stages("worklist")["packages"]["alpha"][0]
    assert {k: item[k] for k in ("id", "findings", "package", "files", "crosses", "ruled_down", "status")} == {
        "id": "W1", "findings": ["F1"], "package": "alpha", "files": {"F1": A}, "crosses": False,
        "ruled_down": True, "status": "todo"}
    assert loop.ledger()["findings"]["F1"]["status"] == "open"
    # a kind cannot be ruled twice in the same direction, and a structural ruling needs an open finding
    assert "a kind ruling changes it" in loop.stages("rule-kind", "--finding", "F1", "--kind", "small",
                                                     ok=False)["error"]
    assert "not open" in loop.stages("rule-kind", "--finding", "F2", "--kind", "small", ok=False)["error"]


def test_a_finding_ruled_up_after_stage_one_leaves_the_triage_and_the_work_list_and_no_ending_fits(
        loop: Loop) -> None:
    loop.grade(1, ["alpha/2", "beta/2", "gamma/2"], new=(
        finding("alpha/2", "small", A, 1), finding("beta/2", "small", B, 2), finding("gamma/2", "small", C, 3)))
    loop.stages("triage", "ingest", loop.write({"reviewer": "t1", "answers": {"F1": "counts"}}))
    # during the triage F1 is ruled up to structural: it leaves the triage list, its answer is not applied, and it
    # counts as structural
    loop.stages("rule-kind", "--finding", "F1", "--kind", "structural")
    listed = loop.stages("triage", "list")
    assert {p: [f["id"] for f in fs] for p, fs in listed.items()} == {"beta": ["F2"], "gamma": ["F3"]}
    st = loop.stages("status")
    assert (st["next_action"], st["open_structural"]) == ({"do": "triage-answers", "findings": ["F2", "F3"]}, 1)
    assert st["warnings"] == ["F1 was ruled up to structural after stage 1: no structural cycle will work it"]
    both = {"F2": "counts", "F3": "counts"}
    loop.stages("triage", "ingest", loop.write({"reviewer": "t1", "answers": both}),
                loop.write({"reviewer": "t2", "answers": both}))
    # F3 is ruled up while on the work list: it leaves its item, which the ruling settled. F1 is on no item.
    loop.stages("rule-kind", "--finding", "F3", "--kind", "structural")
    wl = loop.stages("worklist")["packages"]
    assert {p: [(i["id"], i["findings"], i["status"]) for i in items] for p, items in wl.items()} == {
        "beta": [("W1", ["F2"], "todo")], "gamma": [("W2", [], "ruled")]}
    assert loop.stages("sweep", "next")["batch"]["items"] == ["W1"]
    loop.stages("sweep", "done", "--cycle", "2")
    assert loop.stages("closing", "start", "--changed", loop.write({}))["cells"] == ["beta/2"]
    assert loop.grade(3, ["beta/2"], fixed=("F2",))["stage"] == "done"
    # no stage-1 run ended on a plateau, and the open structural F1 and F3 are not blocked: neither Plateau nor
    # Blocked (nor Clean, nor Structural clean) describes it
    end = loop.stages("ending")
    assert (end["ending"], end["open_structural"], end["blocked"], end["all_open_structural_blocked"]) == (
        None, ["F1", "F3"], [], False)
    assert end["outside_table"]["unblocked_open_structural"] == ["F1", "F3"]


def test_a_finding_ruled_down_after_the_triage_goes_straight_to_the_work_list_never_a_note(loop: Loop) -> None:
    loop.grade(1, ["alpha/1", "beta/2"], new=(finding("alpha/1", "structural", A, 10),
                                              finding("beta/2", "small", B, 20)))
    loop.grade(2, ["alpha/1"], fixed=("F1",))
    both = {"F2": "counts"}
    loop.stages("triage", "ingest", loop.write({"reviewer": "t1", "answers": both}),
                loop.write({"reviewer": "t2", "answers": both}))
    loop.stages("sweep", "next")
    loop.stages("sweep", "done", "--cycle", "3")
    loop.stages("closing", "start", "--changed", loop.write({B: [21]}))
    out = loop.grade(4, ["beta/2"], fixed=("F2",), new=(finding("beta/2", "structural", B, 21),), changed={B: [21]})
    assert (out["stage"], out["workable_structural"]) == ("structural-again", ["F3"])
    # F3 (recorded in the closing grading) is ruled down: on the work list at once, never triaged, never a note
    assert loop.stages("rule-kind", "--finding", "F3", "--kind", "small")["item"] == "W2"
    item = loop.stages("worklist")["packages"]["beta"][1]
    assert (item["id"], item["findings"], item["ruled_down"], item["status"]) == ("W2", ["F3"], True, "todo")
    led = loop.ledger()
    assert led["findings"]["F3"]["status"] == "open" and f"{B}:21" not in led["stages"]["notes"]
    st = loop.stages("status")
    assert (st["stage"], st["warnings"]) == ("done", ["F3 was ruled down after the sweep: it is on the work list, "
                                                      "unswept"])
    end = loop.stages("ending")
    assert (end["ending"], end["open_small"]) == ("Structural clean", ["F3"])
    assert end["below_5"]["beta/2"]["open"] == [
        {"id": "F3", "kind": "small", "status": "open", "why": "on the work list, not swept (todo)"}]


# --- stage 3: the sweep ----------------------------------------------------------------------------------------------


def test_sweep_batches_by_package_retries_a_reverted_batch_split_by_cost_and_blocks_twice_reverted(loop: Loop) -> None:
    loop.grade(1, ["beta/2", "beta/3", "alpha/2", "gamma/2"], new=(
        finding("beta/2", "small", B, 1), finding("beta/3", "small", B, 2), finding("alpha/2", "small", A, 3),
        finding("gamma/2", "small", C, 4)))
    both = {"F1": "counts", "F2": "counts", "F3": "counts", "F4": "counts"}
    loop.stages("triage", "ingest", loop.write({"reviewer": "t1", "answers": both}),
                loop.write({"reviewer": "t2", "answers": both}))
    # a ruling settles W4 (F4) before any batch takes it: no batch below takes it, and the sweep ends without it
    loop.scorecard("rule", "--finding", "F4", "--outcome", "against")
    st = loop.stages("status")
    assert (st["work_items"], st["next_action"]) == ({"todo": 3, "done": 0, "blocked": 0, "ruled": 1},
                                                     {"do": "sweep-next"})
    assert [(i["id"], i["status"]) for i in loop.stages("worklist")["packages"]["gamma"]] == [("W4", "ruled")]
    # the package with the most items first; a batch takes the next unused cycle number (the ledger holds 1)
    b = loop.stages("sweep", "next")["batch"]
    assert (b["cycle"], b["package"], b["items"], b["findings"]) == (2, "beta", ["W1", "W2"], ["F1", "F2"])
    assert loop.stages("status")["next_action"] == {"do": "sweep-gate", "cycle": 2}
    assert loop.stages("sweep", "next")["batch"]["cycle"] == 2  # still pending: shown again, not a new batch
    out = loop.stages("sweep", "reverted", "--cycle", "2")
    assert out["blocked"] == []
    assert loop.stages("status")["next_action"] == {"do": "sweep-next"}
    assert [(r["split"], r["items"]) for r in out["retries"]] == [("2", ["W1"]), ("3", ["W2"])]
    # the retry of cost 2 is reverted too: F1 has been in two reverted batches and is blocked
    assert loop.stages("sweep", "next")["batch"].items() >= {"cycle": 3, "items": ["W1"], "retry_of": 2}.items()
    assert loop.stages("sweep", "reverted", "--cycle", "3")["blocked"] == ["F1"]
    led = loop.ledger()
    assert led["findings"]["F1"]["status"] == "blocked" and led["stages"]["items"]["W1"]["status"] == "blocked"
    assert sc.current_grades(led)["beta/2"] == 4  # a blocked finding is still open
    assert loop.stages("sweep", "next")["batch"]["items"] == ["W2"]
    assert loop.stages("sweep", "done", "--cycle", "4", "--items", "W3", ok=False)["error"] == (
        "items ['W3'] are not in batch 4")
    # batch 4 is kept, but its commit named no item: W2 is not done and is taken again (alpha first on a tie)
    loop.stages("sweep", "done", "--cycle", "4", "--items", "")
    assert loop.stages("sweep", "next")["batch"].items() >= {"cycle": 5, "package": "alpha", "items": ["W3"]}.items()
    loop.stages("sweep", "done", "--cycle", "5")
    assert loop.stages("sweep", "next")["batch"].items() >= {"cycle": 6, "package": "beta", "items": ["W2"]}.items()
    loop.stages("sweep", "done", "--cycle", "6")
    assert loop.stages("sweep", "done", "--cycle", "6", ok=False)["error"] == "batch 6 is already kept"
    st = loop.stages("status")
    assert (st["stage"], st["work_items"], st["next_cycle"], st["next_action"]) == (
        "closing", {"todo": 0, "done": 2, "blocked": 1, "ruled": 1}, 7, {"do": "closing-start"})
    assert loop.ledger()["stages"]["named"] == {"F1": [2, 3], "F2": [2, 6], "F3": [5]}


def test_c3_retries_a_reverted_batch_split_by_file_and_an_item_crossing_packages_waits_for_its_package(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lp = Loop(tmp_path, capsys)  # a C3 ledger (§12.8): cells are test files, a reverted batch is retried by file
    lp.stages("init", "--split-by", "file")
    x, y, z = "tests/test_x.py", "tests/test_y.py", "tests/test_z.py"
    lp.grade(1, [f"{x}/t", f"{y}/t", f"{z}/t"], new=(
        finding(f"{x}/t", "small", x, 1), finding(f"{y}/t", "small", y, 2), finding(f"{z}/t", "small", z, 3)))
    both = dict.fromkeys(("F1", "F2", "F3"), "counts")
    lp.stages("triage", "ingest", lp.write({"reviewer": "t1", "answers": both}),
              lp.write({"reviewer": "t2", "answers": both}))
    wl = lp.stages("worklist")
    assert {p: [(i["id"], i["crosses"]) for i in items] for p, items in wl["packages"].items()} == {
        x: [("W1", False)], y: [("W2", False)], z: [("W3", False)]}
    # one change fixes F2 and F3, which sit in two packages: the item crosses, and no batch starts until it has one
    out = lp.stages("worklist", "--group", "F2,F3")
    item = out["packages"][y][0]
    assert (item["id"], item["findings"], item["files"], item["crosses"]) == ("W2", ["F2", "F3"], {"F2": y, "F3": z},
                                                                              True)
    assert out["assign_due"] == ["W2"]
    assert lp.stages("status")["next_action"] == {"do": "worklist-assign", "items": ["W2"]}
    assert "worklist --assign" in lp.stages("sweep", "next", ok=False)["error"]
    # the orchestrator puts both items in one batch of test files; reverted, it is retried once per file
    assert lp.stages("worklist", "--assign", "W1=suite", "--assign", "W2=suite")["assign_due"] == []
    b = lp.stages("sweep", "next")["batch"]
    assert (b["cycle"], b["package"], b["items"]) == (2, "suite", ["W1", "W2"])
    out = lp.stages("sweep", "reverted", "--cycle", "2")
    assert [(r["split"], r["items"]) for r in out["retries"]] == [(x, ["W1"]), (y, ["W2"])]


# --- stage 4 and the second structural run ---------------------------------------------------------------------------


def test_closing_grading_filters_to_changed_structural_lines_then_reruns_stage_one(loop: Loop) -> None:
    loop.grade(1, ["alpha/1", "alpha/2", "beta/2"],
               new=(finding("alpha/1", "structural", A, 10), finding("alpha/2", "small", A, 20),
                    finding("beta/2", "small", B, 30)),
               notes=({"cell": "alpha/5", "file": A, "line": 50, "what": "naming"},))
    out = loop.grade(2, ["alpha/1"], fixed=("F1",))
    assert (out["stage"], out["stage1_ends"][0]["reason"]) == ("triage", "no_workable")
    both = {"F2": "counts", "F3": "counts"}
    loop.stages("triage", "ingest", loop.write({"reviewer": "t1", "answers": both}),
                loop.write({"reviewer": "t2", "answers": {"F2": "counts", "F3": "fixed"}}))
    for cycle in (3, 4):
        assert loop.stages("sweep", "next")["batch"]["cycle"] == cycle
        if cycle == 3:  # nothing is graded between batches
            assert loop.stages("filter", loop.write({}), "--out", str(loop.tmp / "x"),
                               ok=False)["error"] == "nothing is graded in stage sweep"
        loop.stages("sweep", "done", "--cycle", str(cycle))
    assert loop.stages("filter", loop.write({}), "--out", str(loop.tmp / "x"), ok=False)["error"] == (
        "run `closing start` before filtering the closing grading's reviews")
    # graded at the closing: the cells of a changed package (beta) and every cell with a work-list item (alpha/2)
    assert loop.stages("status")["next_action"] == {"do": "closing-start"}
    changed = {B: [30, 31]}
    closing = loop.stages("closing", "start", "--changed", loop.write(changed))
    assert (closing["cycle"], closing["cells"], closing["findings"]) == (5, ["alpha/2", "beta/2"], ["F2", "F3"])
    assert loop.stages("status")["next_action"] == {"do": "closing-grade", "cycle": 5, "cells": ["alpha/2", "beta/2"]}
    # the closing grading: a small finding and the structural ones on unchanged lines (A:99, and A:31, whose line
    # number changed only in B) become notes; the structural one on a changed line is recorded. F2's fix is confirmed
    # by both, F3's by one only.
    out = loop.grade(5, closing["cells"], fixed=("F2",), fixed_by_one=("F3",), changed=changed, new=(
        finding("alpha/2", "small", A, 21), finding("alpha/2", "structural", A, 99),
        finding("alpha/2", "structural", A, 31), finding("beta/2", "structural", B, 31)))
    led = loop.ledger()
    assert [(led["findings"][f]["file"], led["findings"][f]["line"]) for f in led["cycles"][-1]["new"]] == [(B, 31)]
    assert {f"{A}:21", f"{A}:99", f"{A}:31"} <= set(led["stages"]["notes"])
    assert out["stage"] == "structural-again" and out["workable_structural"] == ["F4"]
    assert led["stages"]["closing"].items() >= {"confirmed": ["F2"], "not_confirmed": ["F3"],
                                                "new_structural": ["F4"]}.items()
    # in the second run a small finding is filtered out; F4 fixed leaves nothing workable: C1 is done
    assert loop.stages("status")["next_cycle"] == 6
    out = loop.grade(6, ["beta/2"], fixed=("F4",), new=(finding("beta/2", "small", B, 32),))
    assert out["stage"] == "done" and out["stage1_ends"][1]["reason"] == "no_workable"
    assert out["next_action"] == {"do": "ending"}
    end = loop.stages("ending")
    assert (end["ending"], end["open_structural"], end["open_small"]) == ("Structural clean", [], ["F3"])
    assert end["below_5"] == {"beta/2": {"grade": 4, "open": [
        {"id": "F3", "kind": "small", "status": "open",
         "why": "swept, but the closing reviewers did not both confirm the fix"}]}}
    # notes: the reviewer's note, the three closing removals and the second run's small finding
    assert (end["notes"], end["triage"]) == (5, {"closed": 0, "work": 2, "note": 0})


def test_ending_clean_when_no_finding_is_open(loop: Loop) -> None:
    loop.grade(1, ["alpha/1"], new=(finding("alpha/1", "structural", A, 10),))
    assert loop.grade(2, ["alpha/1"], fixed=("F1",))["stage"] == "closing"
    assert loop.stages("closing", "start", "--changed", loop.write({}))["cells"] == []
    end = loop.stages("ending")
    assert (end["ending"], end["final"], end["below_5"]) == ("Clean", True, {})


@pytest.mark.parametrize("mixed", [False, True])
def test_ending_blocked_only_when_every_open_structural_finding_was_reverted_twice(loop: Loop, mixed: bool) -> None:
    # cycle 1: structural F1 a/1; "mixed" adds small F2 b/2
    small = (finding("beta/2", "small", B, 20),) if mixed else ()
    loop.grade(1, ["alpha/1", "beta/1", "beta/2"], new=(finding("alpha/1", "structural", A, 10), *small))
    for cycle in (2, 3):
        loop.grade(cycle, ["beta/1"], named="F1")
        loop.scorecard("revert", "--cycle", str(cycle), "--findings", "F1")
    st = loop.stages("status")
    assert st["stage1_ends"] == [{"run": 1, "reason": "no_workable", "after_cycle": 3, "open_structural": ["F1"]}]
    assert st["plateau"] == 0  # both cycles were reverted after they were recorded
    if mixed:  # F2 counts and counts, then is ruled up to structural after stage 1: open and not blocked
        both = {"F2": "counts"}
        loop.stages("triage", "ingest", loop.write({"reviewer": "t1", "answers": both}),
                    loop.write({"reviewer": "t2", "answers": both}))
        loop.stages("rule-kind", "--finding", "F2", "--kind", "structural")
    loop.stages("closing", "start", "--changed", loop.write({}))
    end = loop.stages("ending")
    if mixed:  # one of two open structural findings is blocked: not "every", so no row fits (Q53)
        assert (end["ending"], end["open_structural"], end["blocked"], end["all_open_structural_blocked"]) == (
            None, ["F1", "F2"], ["F1"], False)
        assert end["outside_table"]["unblocked_open_structural"] == ["F2"]
        return
    assert (end["ending"], end["blocked"], end["all_open_structural_blocked"]) == ("Blocked", ["F1"], True)
    assert end["below_5"]["alpha/1"]["open"][0]["why"] == "blocked: two reverted changes named it"


# --- review round 1 (S1-S4) ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("by", ["new-low", "new-best"])
@pytest.mark.parametrize("how", ["gate-fail", "reverted-after-record"])
def test_a_fix_confirmed_in_a_cycle_that_does_not_count_is_judged_at_the_next_counted_cycle(loop: Loop, how: str,
                                                                                         by: str) -> None:
    # cycle 1 (baseline): structural F1 a/1, F2 b/1, F3 c/1: open structural 3, the low; a/1 best 3
    loop.grade(1, ["alpha/1", "beta/1", "gamma/1"], new=(
        finding("alpha/1", "structural", A, 1), finding("beta/1", "structural", B, 2),
        finding("gamma/1", "structural", C, 3)))
    # cycle 2 does not count (its gate failed, or it passed and was reverted after `record`), but both its reviewers
    # confirm F1, fixed by an earlier change (a/1 3 -> 5): open structural 2; with "new-best" it also raises structural
    # F4 in c/1, so the count stays 3. The marks stay where they were: low 3, a/1 best 3.
    new = (finding("gamma/1", "structural", C, 4),) if by == "new-best" else ()
    loop.grade(2, ["alpha/1", "gamma/1"], fixed=("F1",), new=new, gate="fail" if how == "gate-fail" else "pass")
    if how == "reverted-after-record":
        loop.scorecard("revert", "--cycle", "2", "--findings", "F2")
    count = 3 if by == "new-best" else 2
    st = loop.stages("status")
    assert (st["low"], st["plateau"], st["open_structural"]) == (3, 0, count)
    # cycle 3, the next counted cycle, judges the fix of F1: the count 2 is below the low 3 ("new-low"), or a/1 at 5 is
    # above its best 3 ("new-best"): progress either way
    out = loop.grade(3, ["beta/1"])
    assert (out["cycle"]["carried"], out["cycle"]["progress"], out["plateau"], out["low"]) == (["F1"], True, 0, count)
    # cycles 4 and 5: nothing; two counted cycles without progress, so stage 1 is not over
    assert loop.grade(4, ["beta/1"])["plateau"] == 1
    out = loop.grade(5, ["beta/1"])
    assert (out["plateau"], out["stage1_over"]) == (2, False)


def test_a_small_finding_named_by_a_reverted_stage_one_change_is_blocked_by_its_first_reverted_batch(
        loop: Loop) -> None:
    # cycle 1: structural F1 a/1, small F2 b/2
    loop.grade(1, ["alpha/1", "beta/2"], new=(finding("alpha/1", "structural", A, 10),
                                              finding("beta/2", "small", B, 20)))
    # cycle 2's change names F1 and F2 (step 2: the small fix lies in code it rewrites); its gate fails, it is reverted
    loop.grade(2, ["alpha/1"], named="F1,F2", gate="fail")
    # stages.py does not revert a change that named findings: only the scorecard's revert counts toward blocking, so
    # `record --reverted` is refused for such a cycle (with or without --named) until the ledger shows it reverted
    before = loop.ledger()
    for extra in (["--named", "F1,F2"], []):
        out = loop.stages("record", "--cycle", "2", *extra, "--reverted", ok=False)
        assert "tools/scorecard.py revert --cycle 2 --findings F1,F2" in out["error"]
    assert loop.ledger() == before
    loop.scorecard("revert", "--cycle", "2", "--findings", "F1,F2")
    loop.stages("record", "--cycle", "2", "--named", "F1,F2", "--reverted")  # taken once the scorecard reverted it
    # cycle 3: F1 confirmed fixed, nothing structural is workable: the triage puts F2 on the work list
    assert loop.grade(3, ["alpha/1"], fixed=("F1",))["stage"] == "triage"
    both = {"F2": "counts"}
    loop.stages("triage", "ingest", loop.write({"reviewer": "t1", "answers": both}),
                loop.write({"reviewer": "t2", "answers": both}))
    assert loop.stages("sweep", "next")["batch"]["items"] == ["W1"]
    # the batch (cycle 4) is reverted: the second reverted change that named F2, so F2 is blocked and not retried
    out = loop.stages("sweep", "reverted", "--cycle", "4")
    assert (out["blocked"], out["retries"], out["stage"]) == (["F2"], [], "closing")
    led = loop.ledger()
    assert (led["findings"]["F2"]["status"], led["stages"]["items"]["W1"]["status"]) == ("blocked", "blocked")


def test_init_turns_a_git_failure_or_timeout_into_an_error(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    lp = Loop(tmp_path, capsys)
    assert "git log no-such-ref-x9 failed" in lp.stages("init", "--git-range", "no-such-ref-x9", ok=False)["error"]

    def hang(cmd: list[str], **kw: Any) -> None:
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])  # a call without a timeout fails here

    monkeypatch.setattr(subprocess, "run", hang)
    assert "timed out" in lp.stages("init", "--git-range", "HEAD", ok=False)["error"]
    assert "stages" not in lp.ledger()


def test_docs_closing_grading_records_cold_read_and_claims_pass_findings_whatever_line_they_are_on(
        loop: Loop) -> None:
    # §13.4's final pass: rows are files (README.md) or a directory (docs/packages, the package pages as one row)
    readme, page, other = "README.md", "docs/packages/devrun.md", "docs/packages/plan.md"
    loop.grade(1, ["README.md/1", "docs/packages/1", "docs/packages/3"], new=(
        finding("README.md/1", "structural", readme, 10), finding("docs/packages/3", "small", page, 5)))
    assert loop.grade(2, ["README.md/1"], fixed=("F1",))["stage"] == "triage"
    both = {"F2": "counts"}
    loop.stages("triage", "ingest", loop.write({"reviewer": "t1", "answers": both}),
                loop.write({"reviewer": "t2", "answers": both}))
    loop.stages("sweep", "next")
    loop.stages("sweep", "done", "--cycle", "3")
    # the sweep changed a package page: the whole row is graded (docs/packages/1 as well), the README is not
    changed = {page: [5]}
    closing = loop.stages("closing", "start", "--changed", loop.write(changed))
    assert (closing["cycle"], closing["cells"]) == (4, ["docs/packages/1", "docs/packages/3"])
    # a failed core question (cold read) and an unsupported claim (claims pass) on unchanged lines are kept; a plain
    # structural finding on an unchanged line and a small claims-pass finding become notes
    r1 = {"reviewer": "c4a", "grades": dict.fromkeys(closing["cells"], 5), "open_findings": {"F2": "fixed"},
          "new_findings": [finding("docs/packages/3", "structural", page, 40, source="cold-read"),
                           finding("docs/packages/1", "structural", other, 7, source="claims-pass"),
                           # a core question failed with no line: the scorecard's lock matches it only through null
                           finding("docs/packages/1", "structural", other, None, source="cold-read"),
                           finding("docs/packages/3", "structural", page, 41),
                           finding("docs/packages/1", "small", other, 8, source="claims-pass")]}
    r2 = {"reviewer": "c4b", "grades": dict.fromkeys(closing["cells"], 5), "open_findings": {"F2": "fixed"},
          "new_findings": []}
    changed_out, paths = loop.tmp / "changed4.json", []
    for r in (r1, r2):
        paths.append(str(loop.tmp / f"filtered4{r['reviewer']}.json"))
        loop.stages("filter", loop.write(r), "--out", paths[-1], "--changed-out", str(changed_out))
    # docs/packages/1 is locked (no finding after cycle 1): the scorecard takes its finding only on a changed line
    assert json.loads(changed_out.read_text()) == {page: [5, 40], other: [7, None]}
    loop.scorecard("ingest", "--cycle", "4", "--gate", "pass", *paths, "--changed", str(changed_out))
    out = loop.stages("record", "--cycle", "4")
    led = loop.ledger()
    assert [(led["findings"][f]["file"], led["findings"][f]["line"]) for f in led["cycles"][-1]["new"]] == [
        (page, 40), (other, 7), (other, None)]
    assert led["cycles"][-1]["rejected_locked"] == []
    assert {f"{page}:41", f"{other}:8"} <= set(led["stages"]["notes"])
    assert (out["stage"], sorted(out["workable_structural"])) == ("structural-again", ["F3", "F4", "F5"])
