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
    """Batch output about single items prints ID + reason code for anything outside dev."""
    from tariff_compiler.bench import build, split
    from tariff_compiler.data import corpus
    from tariff_compiler.engine import sensitivity as sens

    (tmp_path / "split.json").write_text(json.dumps(
        {"instances": {"Ld": "dev", "Lt": "test"}, "counts": {"test": {"gtr": {"instances": 3}}}}))
    (tmp_path / "instances.jsonl").write_text(
        '{"label": "Ld", "status": "gtr", "doc_sha256": "x", "eiaid": 1}\n'
        '{"label": "Lt", "status": "gtr", "doc_sha256": "y", "eiaid": 2}\n')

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


@pytest.mark.parametrize("locked", [True, False])
def test_sensitivity_examples_about_holdout_utilities_are_withheld_while_the_lock_is_on(monkeypatch, tmp_path, locked):
    """Dev-holdout lock: a per-item reporter filters to tune utilities before it writes; holdout examples are a
    count only (``*_holdout_withheld``), and so is an example whose utility is unknown. Synthetic split and lock:
    utility 9 is holdout, utility 1 is tune; with the lock ended, every dev example is listed again."""
    from tariff_compiler import holdout
    from tariff_compiler.bench import build, split
    from tariff_compiler.data import corpus
    from tariff_compiler.engine import sensitivity as sens

    (tmp_path / "split.json").write_text(json.dumps(
        {"instances": {"Ld": "dev", "Lh": "dev", "Lu": "dev"}, "counts": {"test": {"gtr": {"instances": 3}}}}))
    (tmp_path / "instances.jsonl").write_text(
        '{"label": "Ld", "status": "gtr", "doc_sha256": "x", "eiaid": 1}\n'
        '{"label": "Lh", "status": "gtr", "doc_sha256": "y", "eiaid": 9}\n'
        '{"label": "Lu", "status": "gtr", "doc_sha256": "z"}\n')

    class _Engine:
        def __init__(self, **k): pass
        def close(self): pass

    full = {"op": "constant_swap", "max_rel_change": 0.3, "disagreement": 0.01, "worst": {"bill": 81.2}}
    ident = {"op": "cents", "disagreement": 0.2, "worst": {"bill": 3.0}}
    summary = _summary(True, True) | {
        "missed_material_examples": [{"label": "Lh", **full}, {"label": "Ld", **full}, {"label": "Lu", **full}],
        "identity_failures": [{"label": "Lh", **ident}, {"label": "Ld", **ident}]}
    monkeypatch.setattr(split, "SPLIT_PATH", tmp_path / "split.json")
    monkeypatch.setattr(build, "INSTANCES", tmp_path / "instances.jsonl")
    monkeypatch.setattr(pipeline, "working_records", lambda: ([{"label": x} for x in ("Ld", "Lh", "Lu")], None))
    monkeypatch.setattr(corpus, "load_manifest", lambda: {})
    monkeypatch.setattr(pipeline, "panel_from_dir", lambda s, d: [])
    monkeypatch.setattr(pipeline, "BillEngine", _Engine)
    monkeypatch.setattr(sens, "run", lambda *a: ([], json.loads(json.dumps(summary))))
    monkeypatch.setattr(sens, "compute_gate", lambda s, **k: {"fits_one_night": True})
    monkeypatch.setattr(holdout, "load", lambda *a, **k: holdout.Lock(frozenset({"9"}), locked))
    out = tmp_path / "s.json"
    cli.main(["sensitivity", "--split", "dev", "--out", str(out)])
    s = json.loads(out.read_text())
    if locked:
        assert s["missed_material_examples"] == [{"label": "Ld", **full}]
        assert s["identity_failures"] == [{"label": "Ld", **ident}]
        assert (s["missed_material_examples_holdout_withheld"], s["identity_failures_holdout_withheld"]) == (2, 1)
        assert "Lh" not in out.read_text() and "Lu" not in out.read_text()
    else:
        assert s["missed_material_examples"] == summary["missed_material_examples"]
        assert s["identity_failures"] == summary["identity_failures"]
        assert (s["missed_material_examples_holdout_withheld"], s["identity_failures_holdout_withheld"]) == (0, 0)


# The earlier OpenCode ledger's schema and limits (tag m1-p0-foundation): what the OpenRouter ledger must never inherit.
_OPENCODE_SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE budgets (experiment TEXT PRIMARY KEY, cap_usd REAL NOT NULL CHECK (cap_usd >= 0));
CREATE TABLE calls (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, experiment TEXT NOT NULL, model TEXT NOT NULL,
    prompt_tokens_est INTEGER NOT NULL, max_tokens INTEGER NOT NULL, reserved_usd REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('reserved', 'errored', 'committed')), provider_cost_usd REAL,
    computed_cost_usd REAL, charged_usd REAL, prompt_tokens INTEGER, completion_tokens INTEGER, error TEXT,
    settled_at TEXT);
INSERT INTO meta VALUES ('soft_cap_usd', '2.75');
INSERT INTO budgets VALUES ('spike', 0.40), ('dev_runs', 2.35);
"""


def test_ledger_starts_this_run_at_zero_under_owner_limits_and_reports_opencode_spend_separately(
        tmp_path, monkeypatch, capsys):
    """The OpenRouter ledger starts at $0 with the owner's limits; the earlier OpenCode records are kept in their own
    file and reported separately, with their real totals, so no spend is hidden."""
    import sqlite3

    from tariff_compiler import paths

    assert paths.LEDGER_DB != paths.LEGACY_OPENCODE_LEDGER_DB  # the run ledger is never the OpenCode file
    legacy = tmp_path / "ledger.sqlite"
    con = sqlite3.connect(legacy)
    con.executescript(_OPENCODE_SCHEMA)
    con.executemany("INSERT INTO calls VALUES (?, '2026-11-20', 'spike', 'm', 10, 10, 0.1, 'committed', ?, ?, ?, 10, 10,"
                    " NULL, '2026-11-20')", [(f"c{i}", usd, usd, usd) for i, usd in enumerate((0.25, 0.125, 0.0625))])
    con.commit()
    con.close()
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(paths, "LEDGER_DB", tmp_path / "ledger-openrouter.sqlite")
    monkeypatch.setattr(paths, "LEGACY_OPENCODE_LEDGER_DB", legacy)
    cli.main(["ledger"])
    out = json.loads(capsys.readouterr().out)
    assert (out["soft_cap_usd"], out["committed_usd"], out["held_usd"], out["by_model"] in ({}, [])) == (9.75, 0, 0, True)
    assert {e: b["cap_usd"] for e, b in out["sub_budgets"].items()} == {"spike": 1.00, "dev_runs": 3.25, "unallocated": 0.50}
    assert out["legacy_opencode"] == {"path": "ledger.sqlite", "calls": 3, "charged_usd": 0.4375}
    assert out["ledger"] == str(tmp_path / "ledger-openrouter.sqlite")  # full path, so a temp root is visible


def test_ledger_set_soft_cap_raises_a_temp_ledgers_stored_cap_and_refuses_past_the_constant(tmp_path, monkeypatch,
                                                                                            capsys):
    """The owner command that moves a ledger made under the old limits ($4.75 stored) to the new soft cap ($9.75);
    a value above the in-code cap exits 2 and changes nothing. Runs on a temp ledger only."""
    from tariff_compiler import paths
    from tariff_compiler.llm.ledger import Ledger

    db = tmp_path / "ledger-openrouter.sqlite"
    Ledger(db, soft_cap_usd=4.75)
    monkeypatch.setattr(paths, "LEDGER_DB", db)  # outside the repository: the report must still print, not raise
    monkeypatch.setattr(paths, "LEGACY_OPENCODE_LEDGER_DB", tmp_path / "absent.sqlite")
    with pytest.raises(SystemExit) as e:
        cli.main(["ledger", "set-soft-cap", "--usd", "10.00"])
    assert e.value.code == 2 and "outside" in json.loads(capsys.readouterr().err)["refused"]
    assert Ledger(db).soft_cap() == 4.75
    cli.main(["ledger", "set-soft-cap", "--usd", "9.75"])
    out = json.loads(capsys.readouterr().out)
    assert (out["soft_cap_usd"], out["ledger"]) == (9.75, str(db))
    cli.main(["ledger", "set-budget", "--experiment", "diagnosis", "--usd", "0.80"])
    out = json.loads(capsys.readouterr().out)
    assert out["sub_budgets"]["diagnosis"]["cap_usd"] == 0.80 and Ledger(db).soft_cap() == 9.75
