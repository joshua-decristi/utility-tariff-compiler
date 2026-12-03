"""Checks for guard behaviour a mutation run found unchecked: the holdout lock's end marker, the span writer and log
scrubber, and the dev-only viewer's audit trail.

Synthetic roots, indexes and documents only, so no real item is shown. Expected values are literals from the module
docstrings and the dev-only viewing rule, worked out by hand.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from tariff_compiler import holdout, obs, viewer

DRAW = {"version": "dev-holdout-v1", "holdout_utilities": ["7", "8"], "tune_utilities_in_plan": ["1", "2"]}
SECONDS = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00"


def _root(tmp_path: Path) -> Path:
    (tmp_path / "prereg").mkdir(exist_ok=True)
    (tmp_path / holdout.HOLDOUT_FILE).write_text(json.dumps(DRAW))
    return tmp_path


# --- holdout lock -----------------------------------------------------------------------------------------------------

def test_an_end_marker_needs_a_lowercase_hex_commit_and_is_written_as_two_space_json(tmp_path):
    root = _root(tmp_path)
    for bad in ("XXXXXXX", "ABC1234", "abc123"):
        with pytest.raises(ValueError):
            holdout.write_end_marker(root, bad)
    marker = root / holdout.END_MARKER_FILE
    marker.write_text(json.dumps(holdout.end_marker(root, "abc1234") | {"e3_end_commit": "XXXXXXX"}))
    lock = holdout.load(root)
    assert (lock.holdout, lock.locked, lock.marker_problem) == (frozenset({"7", "8"}), True, "marker_without_commit")
    marker.unlink()
    out = holdout.write_end_marker(root, "abc1234")
    sha = holdout._sha(root / holdout.HOLDOUT_FILE)
    assert holdout.end_marker(root, "abc1234")["note"] == ""
    expected = {"version": "dev-holdout-v1", "reason": "e3_ended", "holdout_sha256": sha, "e3_end_commit": "abc1234",
                "note": ""}
    assert out.read_text() == json.dumps(expected, indent=2) + "\n"
    out.unlink()
    holdout.write_end_marker(root, "abc1234", note="lock ended")
    assert json.loads(out.read_text())["note"] == "lock ended"
    lock = holdout.load(root)
    assert (lock.holdout, lock.locked, lock.marker_problem) == (frozenset({"7", "8"}), False, None)


# --- spans and the scrubber -------------------------------------------------------------------------------------------

def test_a_span_writer_creates_its_directories_and_writes_paths_as_text(tmp_path):
    w = obs.SpanWriter(tmp_path / "data" / "spans" / "x.jsonl")
    w.write("k", where=Path("a") / "b")
    rec = json.loads(w.path.read_text())
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}\+00:00", rec.pop("ts"))
    assert rec == {"kind": "k", "where": "a/b"}


def test_secrets_of_eight_characters_or_more_are_redacted_and_shorter_values_are_left_alone(monkeypatch):
    monkeypatch.setattr(obs, "_REGISTERED", set())
    obs.register_secret("Qz8kWv2m")  # exactly 8
    assert obs.scrub("a Qz8kWv2m b") == "a [REDACTED] b"
    monkeypatch.setenv("OPENROUTER_API_KEY", "Pq7jRt3n")
    assert obs.scrub("x Pq7jRt3n y") == "x [REDACTED] y"
    monkeypatch.setenv("OPENROUTER_API_KEY", "short")
    assert obs.scrub("a short text") == "a short text"


# --- viewer audit trail -----------------------------------------------------------------------------------------------

SPLIT = {"utilities": {"1": "dev", "2": "test", "3": "dev", "7": "dev"}}
ROWS = [{"label": "Ldev", "eiaid": 1, "doc_sha256": "doc_dev"}, {"label": "Ldev3", "eiaid": 3, "doc_sha256": "doc_dev"},
        {"label": "Ltest", "eiaid": 2, "doc_sha256": "doc_test"},
        {"label": "Lhold", "eiaid": 7, "doc_sha256": "doc_hold"}]


def _index(lock=None) -> viewer.Index:
    return viewer.Index.build(SPLIT, ROWS, lock)


def _entries(log: Path) -> list[dict]:
    out = []
    for line in log.read_text().splitlines():
        e = json.loads(line)
        assert line == json.dumps(e, sort_keys=True)  # one sorted JSON object per line
        assert re.fullmatch(SECONDS, e.pop("ts"))
        out.append(e)
    return out


def _doc(pages, error=None, hits=()):
    return lambda sha: SimpleNamespace(pages=pages, error=error, instruction_hits=list(hits))


def test_every_viewer_decision_is_logged_with_its_agent_and_exact_fields(tmp_path, monkeypatch):
    monkeypatch.delenv("UTC_AGENT", raising=False)
    log = tmp_path / "root" / "bench" / "inspect_log.jsonl"  # its directories are created on first use
    viewer.view_record("Ldev", _index(), lambda lab: {"b": 1, "a": 2}, log)
    monkeypatch.setenv("UTC_AGENT", "guard-test")
    viewer.view_doc("doc_dev", _index(), _doc(["p1", "p2"], hits=[(1, "ignore_instructions")]), page=2, log=log)
    with pytest.raises(viewer.NotDev) as e:
        viewer.view_doc("doc_dev", _index(), _doc([], error="pdf_broken"), log=log)
    assert e.value.reason == "extract_error"
    for page in (0, 3):
        with pytest.raises(viewer.NotDev):
            viewer.view_doc("doc_dev", _index(), _doc(["p1", "p2"]), page=page, log=log)
    with pytest.raises(viewer.NotDev):
        viewer.view_doc("doc_nobody", _index(), _doc(["p1"]), log=log)
    assert _entries(log) == [
        {"agent": "unknown", "kind": "record", "id": "Ldev", "decision": "shown", "reason": "dev", "eiaids": ["1"]},
        {"agent": "guard-test", "kind": "doc", "id": "doc_dev", "page": 2, "decision": "shown", "reason": "dev",
         "eiaids": ["1", "3"], "instruction_hits": [[2, "ignore_instructions"]]},
        {"agent": "guard-test", "kind": "doc", "id": "doc_dev", "decision": "refused", "reason": "extract_error",
         "eiaids": ["1", "3"]},
        {"agent": "guard-test", "kind": "doc", "id": "doc_dev", "decision": "refused", "reason": "no_page_0",
         "eiaids": ["1", "3"]},
        {"agent": "guard-test", "kind": "doc", "id": "doc_dev", "decision": "refused", "reason": "no_page_3",
         "eiaids": ["1", "3"]},
        {"agent": "guard-test", "kind": "doc", "id": "doc_nobody", "decision": "refused", "reason": "unknown_doc",
         "eiaids": []},
    ]


def test_a_record_is_shown_as_sorted_two_space_json_and_a_doc_page_by_page(tmp_path):
    log = tmp_path / "log.jsonl"
    assert viewer.view_record("Ldev", _index(), lambda lab: {"b": 1, "a": 2}, log) == '{\n  "a": 2,\n  "b": 1\n}'
    text = viewer.view_doc("doc_dev", _index(), _doc(["one", "two"]), log=log)
    assert text == ("# doc doc_dev (2 pages); instruction-like passages (ignored, logged): []\n"
                    "\n--- page 1 ---\none\n\n--- page 2 ---\ntwo")
    assert viewer.view_doc("doc_dev", _index(), _doc(["one", "two"]), page=1, log=log).endswith("--- page 1 ---\none")
    # a partial extraction (an error, but pages) and an empty document without an error are shown, not refused
    assert viewer.view_doc("doc_dev", _index(), _doc(["only"], error="truncated"), log=log).endswith("only")
    assert viewer.view_doc("doc_dev", _index(), _doc([]), log=log).startswith("# doc doc_dev (0 pages)")


def test_the_audit_writes_one_summary_line_with_counts_only(tmp_path):
    lock = holdout.Lock(frozenset({"7"}), True)
    log = tmp_path / "log.jsonl"
    out = viewer.audit_non_dev(_index(lock), log)
    assert out["passed"] is True
    (summary,) = _entries(log)
    assert summary.pop("agent")
    assert summary == {"kind": "audit", "decision": "summary", "passed": True,
                       "counts": {"records": {"non_dev": 1, "refused": 1, "loaded": 0},
                                  "docs": {"non_dev": 1, "refused": 1, "loaded": 0},
                                  "outputs": {"non_dev": 1, "refused": 1, "loaded": 0}},
                       "holdout_counts": {"records": {"holdout_locked": 1, "refused": 1, "loaded": 0},
                                          "docs": {"holdout_locked": 1, "refused": 1, "loaded": 0},
                                          "outputs": {"holdout_locked": 1, "refused": 1, "loaded": 0}}}
