"""The dev commands' seams: a scorer's output paths, the traces' input and output paths, a run's holdout lock and
clock, and the root of the pinned bench are parameters; left out, each is the committed one, read when called."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, cast

import pytest

from tariff_compiler import holdout, paths
from tariff_compiler.devrun import commands
from tariff_compiler.devrun.run import RunDeps, run_dev
from tariff_compiler.runs import preflight
from tariff_compiler.runs.preflight import RunRefused
from test_devrun import DS, GOOD_L1, ROWS, SPLIT, Fake, _deps, _root, _write_bench

LOCK = holdout.Lock(frozenset({"9"}), True)


def test_score_outputs_default_to_the_committed_paths_in_force_when_called(tmp_path, monkeypatch):
    monkeypatch.setattr(commands, "DEV_SCORE", tmp_path / "s.json")
    monkeypatch.setattr(commands, "RESULTS", tmp_path / "r.md")
    assert commands.ScoreOutputs.dev().score == tmp_path / "s.json"
    assert commands.ScoreOutputs.loop().results == tmp_path / "r.md"


def test_traces_read_and_write_where_they_are_told(tmp_path, monkeypatch):
    monkeypatch.setattr(commands, "ITEMS", tmp_path / "committed-items.jsonl")
    monkeypatch.setattr(commands, "TRACES", tmp_path / "committed-traces")
    items = tmp_path / "items.jsonl"
    with pytest.raises(RunRefused) as e:
        commands.m4_traces(LOCK, items_path=items, traces_dir=tmp_path / "traces")
    assert e.value.reason == "no_m4_score"
    items.write_text("")
    out = commands.m4_traces(LOCK, items_path=items, traces_dir=tmp_path / "traces")
    assert (out["repair_fixed"], out["correct_abstain"], out["holdout_withheld"]) == (None, None, 0)
    assert sorted(p.name for p in (tmp_path / "traces").iterdir()) == ["escalation_fake.html"]
    assert not (tmp_path / "committed-traces").exists()


def _blank_deps(lock: holdout.Lock | None) -> RunDeps:
    blank = cast(Any, SimpleNamespace())
    return RunDeps(plan={}, split={}, index=blank, descriptor_of=dict, meta_of=blank, load_pages=list, client=blank,
                   bench_sha256={}, out_dir=paths.ROOT, root=paths.ROOT, lock=lock)


def test_a_run_reports_under_the_lock_it_is_given_else_the_pinned_one_read_when_it_summarizes(tmp_path, monkeypatch):
    assert _blank_deps(LOCK).holdout_lock() is LOCK
    (tmp_path / "prereg").mkdir()
    (tmp_path / holdout.HOLDOUT_FILE).write_text(json.dumps({"version": holdout.VERSION, "holdout_utilities": [7]}))
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    assert _blank_deps(None).holdout_lock() == holdout.Lock(frozenset({"7"}), True)


def test_a_dev_run_summarizes_under_its_lock_and_stamps_its_marker_with_its_clock(tmp_path):
    """DeepSeek is down: each instance's DeepSeek call fails. L1 is utility 1 (holdout under the lock given), L2 is
    utility 2 (tune): only L2's failed call is listed, L1's is counted."""
    deps = _deps(tmp_path, Fake(glm_replies=(GOOD_L1,), fail_models=(DS,)))
    deps.lock, deps.now = holdout.Lock(frozenset({"1"}), True), lambda: "2000-01-01T00:00:00+00:00"
    out = run_dev(deps, workers=1)
    assert [(f["label"], f["model"]) for f in out["failed_calls"]] == [("L2", DS)]
    assert out["failed_calls_holdout_withheld"] == 1
    marker = json.loads((deps.out_dir / "run_marker.json").read_text())
    assert (marker["status"], marker["started_at"]) == ("started", "2000-01-01T00:00:00+00:00")


def test_the_pinned_bench_is_read_under_the_root_given_else_the_project_root_in_force(tmp_path, monkeypatch):
    root = _root(tmp_path)
    _write_bench(root, SPLIT, ROWS)
    assert [r["label"] for r in preflight.pinned_bench(root).rows] == [r["label"] for r in ROWS]
    monkeypatch.setattr(paths, "ROOT", root)
    assert preflight.pinned_bench().split == SPLIT
    _write_bench(root, SPLIT | {"note": "edited"}, ROWS, pin=False)
    with pytest.raises(RunRefused) as e:
        preflight.pinned_bench()
    assert (e.value.reason, e.value.detail) == ("bench_unpinned", ["bench-v0/split.json"])
