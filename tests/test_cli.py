"""`utc sensitivity` exit status and options, through the real CLI entry point. The pipeline is
replaced by a stub returning a fixed summary: the real run needs the local corpus and is covered by
the manual checks; here the boundary under test is the CLI's pass/fail decision and its plumbing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tariff_compiler import cli, pipeline


def _summary(passed: bool, fits: bool) -> dict:
    return {"records": 1, "material_mutants": 1, "material_incorrect_rate": 1.0, "immaterial_excluded": 0,
            "identity_encodings": 1, "identity_correct_rate": 1.0, "passed": passed, "runtime": {},
            "compute_gate": {"fits_one_night": fits}}


@pytest.mark.parametrize("passed,fits,exit_code", [(True, True, None), (True, False, 1), (False, True, 1), (False, False, 1)])
def test_sensitivity_exits_1_when_label_test_or_compute_gate_fails(monkeypatch, passed, fits, exit_code):
    monkeypatch.setattr(pipeline, "sensitivity", lambda *a, **k: _summary(passed, fits))
    if exit_code is None:
        cli.main(["sensitivity"])
    else:
        with pytest.raises(SystemExit) as e:
            cli.main(["sensitivity"])
        assert e.value.code == exit_code


def test_sensitivity_passes_budget_and_output_path(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(pipeline, "sensitivity", lambda *a, **k: seen.append((a, k)) or _summary(True, True))
    cli.main(["sensitivity"])
    cli.main(["sensitivity", "--split", "test", "--budget-hours", "0.5", "--out", str(tmp_path / "s.json")])
    assert seen == [(("dev", 0), {"budget_hours": 8.0, "out": pipeline.SENSITIVITY}),
                    (("test", 0), {"budget_hours": 0.5, "out": Path(tmp_path / "s.json")})]


def test_sensitivity_rows_file_follows_the_committed_artifact_only(monkeypatch, tmp_path):
    """The per-row work file (data/work/sensitivity_rows.jsonl) describes the run behind the committed
    ``bench-v0/sensitivity.json``. A replay written elsewhere (``--out``, possibly ``--limit``) must not
    replace it, or the work file would stop matching the committed summary and a scratch replay would
    write into the repo. Synthetic split/instances; the scorer is stubbed at ``sens.run``."""
    from tariff_compiler import paths
    from tariff_compiler.bench import build, split
    from tariff_compiler.data import corpus
    from tariff_compiler.engine import sensitivity as sens

    (tmp_path / "split.json").write_text('{"instances": {"L1": "dev"}, "counts": {"test": {"gtr": {"instances": 3}}}}')
    (tmp_path / "instances.jsonl").write_text('{"label": "L1", "status": "gtr", "doc_sha256": "x"}\n')
    committed = tmp_path / "bench" / "sensitivity.json"
    work = tmp_path / "work"
    rows = [{"label": "L1", "kind": "identity", "correct": True}]
    manifests = []

    class _Engine:
        def __init__(self, **k): pass
        def close(self): pass

    monkeypatch.setattr(split, "SPLIT_PATH", tmp_path / "split.json")
    monkeypatch.setattr(build, "INSTANCES", tmp_path / "instances.jsonl")
    monkeypatch.setattr(paths, "WORK", work)
    monkeypatch.setattr(pipeline, "SENSITIVITY", committed)
    monkeypatch.setattr(pipeline, "working_records", lambda: ([{"label": "L1"}], None))
    monkeypatch.setattr(corpus, "load_manifest", lambda: {})
    monkeypatch.setattr(pipeline, "panel_from_dir", lambda s, d: [])
    monkeypatch.setattr(pipeline, "BillEngine", _Engine)
    monkeypatch.setattr(pipeline, "write_manifest", lambda: manifests.append(1))
    monkeypatch.setattr(sens, "run", lambda *a: (rows, _summary(True, True)))
    monkeypatch.setattr(sens, "compute_gate", lambda s, **k: {"fits_one_night": True})

    scratch = tmp_path / "scratch" / "s.json"
    cli.main(["sensitivity", "--out", str(scratch)])
    assert scratch.exists()
    assert not (work / "sensitivity_rows.jsonl").exists(), "a replay to --out replaced the committed run's rows file"
    assert manifests == []

    cli.main(["sensitivity", "--out", str(committed)])
    assert [json.loads(x) for x in (work / "sensitivity_rows.jsonl").read_text().splitlines()] == rows
    assert manifests == [1]


def test_sensitivity_examples_about_non_dev_items_keep_id_and_reason_code_only(monkeypatch, tmp_path):
    """R1: batch output about single items prints ID + reason code for anything outside dev."""
    from tariff_compiler.bench import build, split
    from tariff_compiler.data import corpus
    from tariff_compiler.engine import sensitivity as sens

    (tmp_path / "split.json").write_text(json.dumps(
        {"instances": {"Ld": "dev", "Lt": "test"}, "counts": {"test": {"gtr": {"instances": 3}}}}))
    (tmp_path / "instances.jsonl").write_text(
        '{"label": "Ld", "status": "gtr", "doc_sha256": "x"}\n{"label": "Lt", "status": "gtr", "doc_sha256": "y"}\n')

    class _Engine:
        def __init__(self, **k): pass
        def close(self): pass

    full = {"op": "constant_swap", "max_rel_change": 0.3, "disagreement": 0.01, "worst": {"bill": 81.2}}
    summary = _summary(True, True) | {
        "missed_material_examples": [{"label": "Ld", **full}, {"label": "Lt", **full}],
        "identity_failures": [{"label": "Lt", "op": "cents", "worst": {"bill": 3.0}, "outcome": "engine_error:timeout"}]}
    monkeypatch.setattr(split, "SPLIT_PATH", tmp_path / "split.json")
    monkeypatch.setattr(build, "INSTANCES", tmp_path / "instances.jsonl")
    monkeypatch.setattr(pipeline, "working_records", lambda: ([{"label": "Ld"}, {"label": "Lt"}], None))
    monkeypatch.setattr(corpus, "load_manifest", lambda: {})
    monkeypatch.setattr(pipeline, "panel_from_dir", lambda s, d: [])
    monkeypatch.setattr(pipeline, "BillEngine", _Engine)
    monkeypatch.setattr(sens, "run", lambda *a: ([], json.loads(json.dumps(summary))))
    monkeypatch.setattr(sens, "compute_gate", lambda s, **k: {"fits_one_night": True})
    out = tmp_path / "s.json"
    cli.main(["sensitivity", "--split", "test", "--out", str(out)])
    s = json.loads(out.read_text())
    assert s["missed_material_examples"] == [{"label": "Ld", **full}, {"label": "Lt", "op": "constant_swap"}]
    assert s["identity_failures"] == [{"label": "Lt", "op": "cents", "outcome": "engine_error:timeout"}]
