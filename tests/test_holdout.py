"""The dev-holdout lock (hillclimb v7.1 §11.3): when it is on, what ends it, and how per-item reporters withhold holdout.

Synthetic roots and items only; the one real-data check reads the committed lock's state and the holdout's size (a
total), never an item.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tariff_compiler import holdout, paths
from tariff_compiler.devrun import commands as m4wiring
from tariff_compiler.devrun.run import summarize_run
from tariff_compiler.spike.run import summarize_run as spike_summarize_run

DRAW = {"version": "dev-holdout-v1", "holdout_utilities": ["7", "8"], "tune_utilities_in_plan": ["1", "2"]}


def _root(tmp_path, draw=DRAW):
    (tmp_path / "prereg").mkdir(exist_ok=True)
    (tmp_path / holdout.HOLDOUT_FILE).write_text(json.dumps(draw))
    return tmp_path


def test_the_lock_is_on_until_a_valid_e3_end_marker_exists_and_fails_closed_otherwise(tmp_path):
    root = _root(tmp_path)
    lock = holdout.load(root)
    assert (lock.holdout, lock.locked, lock.marker_problem) == (frozenset({"7", "8"}), True, None)
    marker = root / holdout.END_MARKER_FILE
    for content, problem in (("not json", "marker_unreadable"),
                             (json.dumps(["x"]), "marker_malformed"),
                             (json.dumps(holdout.end_marker(root, "abc1234") | {"reason": "owner_said_so"}),
                              "marker_wrong_version_or_reason"),
                             (json.dumps(holdout.end_marker(root, "abc1234") | {"holdout_sha256": "0" * 64}),
                              "marker_for_another_holdout_file"),
                             (json.dumps(holdout.end_marker(root, "abc1234") | {"e3_end_commit": "HEAD"}),
                              "marker_without_commit"),
                             (json.dumps(holdout.end_marker(root, "abc1234") | {"e3_end_commit": "abc12"}),
                              "marker_without_commit")):
        marker.write_text(content)
        lock = holdout.load(root)
        assert (lock.locked, lock.marker_problem) == (True, problem), problem
    marker.unlink()
    with pytest.raises(ValueError):
        holdout.write_end_marker(root, "not-a-commit")
    holdout.write_end_marker(root, "abc1234", note="E3 round 2 decided")
    assert (holdout.load(root).locked, holdout.load(root).marker_problem) == (False, None)
    with pytest.raises(FileExistsError):
        holdout.write_end_marker(root, "abc1234")
    # editing the holdout file after the marker was written relocks (the marker names the file it ended)
    (root / holdout.HOLDOUT_FILE).write_text(json.dumps(DRAW | {"holdout_utilities": ["7"]}))
    assert (holdout.load(root).locked, holdout.load(root).marker_problem) == (True, "marker_for_another_holdout_file")
    # no holdout file, or not a dev-holdout-v1 draw: nothing per-item may be reported
    for draw in (DRAW | {"version": "v0"}, DRAW | {"holdout_utilities": []}, {"x": 1}):
        (root / holdout.HOLDOUT_FILE).write_text(json.dumps(draw))
        with pytest.raises(holdout.HoldoutUnavailable):
            holdout.load(root)
    (root / holdout.HOLDOUT_FILE).unlink()
    with pytest.raises(holdout.HoldoutUnavailable):
        holdout.load(root)


def test_the_committed_lock_is_on_with_the_drawn_holdout():
    """The draw of 2026-12-01 (DECISIONS.md D10, tag dev-holdout-v1): six utilities; no end marker yet (E3 has not
    ended)."""
    lock = holdout.load(paths.ROOT)
    assert lock.locked and lock.holdout == frozenset({"20151", "19436", "15473", "18339", "60402", "4150"})
    assert not (paths.ROOT / holdout.END_MARKER_FILE).exists()


def test_reporters_list_tune_ids_and_count_holdout_or_unknown_utilities():
    lock = holdout.Lock(frozenset({"7"}), True)
    items = [{"id": "a", "u": 1}, {"id": "b", "u": 7}, {"id": "c", "u": None}, {"id": "d", "u": "7"}]
    kept, withheld = lock.tune_only(items, lambda i: i["u"])
    assert ([i["id"] for i in kept], withheld) == (["a"], 3)
    off = holdout.Lock(frozenset({"7"}), False)
    assert off.tune_only(items, lambda i: i["u"]) == (items, 0)
    assert lock.report_ids(["La", "Lb"], {"La": 1, "Lb": 7}.get) == {"tune": ["La"], "holdout_withheld": 1}


def _rec(label, eiaid, status):
    return {"label": label, "eiaid": eiaid, "model": "m", "sample_index": 0,
            "attempts": [{"index": 0, "status": status, "error": f"{status} detail", "cached": False}]}


def test_run_summaries_name_failed_calls_of_tune_utilities_only():
    lock = holdout.Lock(frozenset({"7"}), True)
    recs = [_rec("Ltune", 1, "failed"), _rec("Lhold", 7, "refused")]
    out = summarize_run(recs, lock=lock)
    assert [f["label"] for f in out["failed_calls"]] == ["Ltune"] and out["failed_calls_holdout_withheld"] == 1
    assert out["by_status"] == {"failed": 1, "refused": 1}  # totals still cover holdout
    spike = [{"label": "Ltune", "eiaid": 1, "model": "m", "arm": "open_book", "sample_index": 0, "status": "failed",
              "error": "e"}, {"label": "Lhold", "eiaid": 7, "model": "m", "arm": "open_book", "sample_index": 0,
                              "status": "refused", "error": "e"}]
    out = spike_summarize_run(spike, lock=lock)
    assert [f["label"] for f in out["failed_calls"]] == ["Ltune"] and out["failed_calls_holdout_withheld"] == 1
    assert (out["failed"], out["refused"]) == (1, 1)


def test_the_derivation_names_replay_differences_of_tune_instances_only():
    lock = holdout.Lock(frozenset({"7"}), True)
    insts = [SimpleNamespace(label="La", plan={"eiaid": 1}), SimpleNamespace(label="Lb", plan={"eiaid": 7})]
    der = {"replay_differs_from_run": ["La", "Lb"]}
    m4wiring._withhold_ids(der, insts, lock)  # type: ignore[arg-type]
    assert der == {"replay_differs_from_run": ["La"], "replay_differs_from_run_holdout_withheld": 1}

