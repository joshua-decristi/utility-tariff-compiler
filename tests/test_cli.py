"""`utc sensitivity` exit status and options, through the real CLI entry point. The pipeline is
replaced by a stub returning a fixed summary: the real run needs the local corpus and is covered by
the manual checks; here the boundary under test is the CLI's pass/fail decision and its plumbing."""

from __future__ import annotations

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
