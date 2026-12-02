"""A path a function defaults to is read from its module when the function is called, not when it is defined: a
caller (or a test) that moves the project root or an output path is followed by a call that passes nothing."""

from __future__ import annotations

import json

from tariff_compiler import holdout, paths, prereg
from tariff_compiler.data.blobs import sha256_bytes
from tariff_compiler.spike import wiring


def test_the_holdout_lock_is_read_under_the_project_root_in_force_when_called(tmp_path, monkeypatch):
    (tmp_path / "prereg").mkdir()
    (tmp_path / holdout.HOLDOUT_FILE).write_text(json.dumps({"version": holdout.VERSION, "holdout_utilities": [7]}))
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    assert holdout.load() == holdout.Lock(frozenset({"7"}), True)


def test_the_prereg_hashes_are_recomputed_under_the_project_root_in_force_when_called(tmp_path, monkeypatch):
    for i, rel in enumerate(prereg.ARTIFACTS + prereg.SOURCES):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(f"invented {i}".encode())
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    now = prereg.compute()
    assert now["untracked"] == {}
    assert now["artifacts"] == {rel: sha256_bytes(f"invented {i}".encode()) for i, rel in enumerate(prereg.ARTIFACTS)}
    n = len(prereg.ARTIFACTS)
    assert now["sources"] == {rel: sha256_bytes(f"invented {n + i}".encode()) for i, rel in enumerate(prereg.SOURCES)}


def test_plan_spike_writes_to_the_spike_plan_path_in_force_when_called(tmp_path, monkeypatch):
    """Over the committed bench, the rebuilt spike plan is the committed one, so it is rewritten unchanged."""
    committed = (paths.ROOT / "prereg" / "p05-plan.json").read_text()
    out = tmp_path / "plan.json"
    out.write_text(committed)
    monkeypatch.setattr(wiring, "SPIKE_PLAN", out)
    got = wiring.plan_spike()
    assert got["sha256_before"] == got["sha256_after"] == sha256_bytes(committed.encode())
    assert out.read_text() == committed
