"""``tools/gate.py static`` on a throwaway repository: mypy and ruff fail above their baselines, when the checker did
not finish, and when a suppression is added; CI runs the same command."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
_spec = importlib.util.spec_from_file_location("tool_gate", TOOLS / "gate.py")
assert _spec and _spec.loader
gate = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = gate
_spec.loader.exec_module(gate)


@pytest.fixture
def grepo(tmp_path, monkeypatch) -> Path:
    """A repository holding a baseline of 3 mypy errors, 5 ruff findings, 1 type: ignore and 1 noqa."""
    repo = tmp_path / "grepo"
    files = {
        "src/gpkg/__init__.py": "",
        "src/gpkg/mod.py": "def name():\n    return 1  # type: ignore[no-any-return]\n",
        "tests/test_lint.py": "import os  # noqa: F401\n",
        "docs/static-baseline.json": json.dumps({"mypy_errors": 3, "ruff_findings": 5, "type_ignores": 1, "noqa": 1}),
        "prereg/hashes.json": json.dumps({"sources": {"src/gpkg/pinned.py": "h"}}),
    }
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    monkeypatch.setattr(gate, "REPO", repo)
    return repo


def _proc(code: int, out: str = "", err: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(["x"], code, out, err)


def test_a_detail_never_overwrites_the_verdict():
    assert gate.entry(False, {"passed": True, "n": 3}) == {"passed": False, "n": 3}
    assert gate.entry(True, {"n": 3})["passed"] is True


def test_mypy_and_ruff_fail_above_their_baselines(grepo, monkeypatch):
    for counts, passed in (({"src/gpkg/mod.py": 3}, True), ({"src/gpkg/mod.py": 4}, False),
                           ({"src/gpkg/pinned.py": 1}, True)):
        monkeypatch.setattr(gate, "mypy_counts", lambda c=counts: c)
        assert gate.g_mypy()[0] is passed, counts
    for n, passed in ((5, True), (4, True), (6, False)):
        monkeypatch.setattr(gate, "ruff_count", lambda n=n: n)
        assert gate.g_ruff()[0] is passed


def test_mypy_and_ruff_fail_when_the_checker_did_not_finish_or_a_suppression_was_added(grepo, monkeypatch):
    """A blocking mypy error (exit 2, or "prevented further checking") hides every other error, and a ruff crash
    prints nothing: neither may count as fewer findings. Added ``type: ignore`` / ``noqa`` lines would lower the
    counts instead of fixing anything."""
    one = "src/gpkg/mod.py:2: error: Returning Any  [no-any-return]\nFound 1 error in 1 file\n"
    for proc, passed in (
        (_proc(1, one), True),
        (_proc(0, "Success: no issues found\n"), True),
        (_proc(2, "src/gpkg/bad.py:2: error: Unexpected EOF\nFound 1 error in 1 file (errors prevented further "
                  "checking)\n"), False),
        (_proc(1, "src/gpkg/bad.py: error: Duplicate module named 'bad'\n"
                  "Found 1 error in 1 file (errors prevented further checking)\n"), False),
        (_proc(2, "", "mypy: can't read file 'src'\n"), False),
        (_proc(1, "src/gpkg/a.py:3: error: X  [misc]\nFound 1 error in 1 file (errors prevented further checking)\n"),
         False),
        (_proc(1, "", "something crashed\n"), False),  # exit 1 with no error line: not a finished check
    ):
        monkeypatch.setattr(gate, "sh", lambda *a, p=proc, **k: p)
        ok, d = gate.g_mypy()
        assert ok is passed, proc.stdout
        assert ("tool_failed" in d) is (not passed)
    for proc, passed in ((_proc(1, json.dumps([{}] * 5)), True), (_proc(0, "[]"), True), (_proc(2, ""), False),
                         (_proc(2, "[]"), False), (_proc(1, ""), False), (_proc(0, ""), False),
                         (_proc(1, "error: not json"), False), (_proc(1, "{}"), False),
                         (_proc(1, json.dumps([{}] * 6)), False)):
        monkeypatch.setattr(gate, "sh", lambda *a, p=proc, **k: p)
        assert gate.g_ruff()[0] is passed, proc
    # suppressions: the baseline holds 1 type: ignore in src/ and 1 noqa
    monkeypatch.setattr(gate, "mypy_counts", lambda: {})
    monkeypatch.setattr(gate, "ruff_count", lambda: 0)
    assert gate.g_mypy()[0] and gate.g_ruff()[0]
    extra = grepo / "src/gpkg/extra.py"
    for text in ("x = 1  # type: ignore\n", "# mypy: ignore-errors\n", "# mypy: disable-error-code=arg-type\n",
                 "import typing\n\n\n@typing.no_type_check\ndef f(): ...\n"):
        extra.write_text(text)
        ok, d = gate.g_mypy()
        assert not ok and d["type_ignores"] == 2, text
    extra.write_text("x = 1  # noqa: E501\n")
    ok, d = gate.g_ruff()
    assert not ok and d["noqa"] == 2
    extra.unlink()
    # a coded ignore in a hash-pinned file is allowed and counted apart; an uncoded one fails
    (grepo / "src/gpkg/pinned.py").write_text("x: int = f()  # type: ignore[no-any-return]  # reason\n")
    ok, d = gate.g_mypy()
    assert ok and d["type_ignores_sealed"] == 1 and d["type_ignores"] == 1
    (grepo / "src/gpkg/pinned.py").write_text("x: int = f()  # type: ignore\n")
    ok, d = gate.g_mypy()
    assert not ok and d["uncoded_ignores_sealed"] == 1


def test_ci_runs_the_static_checks_and_static_fails_when_a_checker_crashes(grepo, monkeypatch, capsys):
    ci = (Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml").read_text()
    assert "uv run python tools/gate.py static" in ci and "grep -c" not in ci
    monkeypatch.setattr(gate, "mypy_counts", lambda: {})
    monkeypatch.setattr(gate, "ruff_count", lambda: 0)
    assert gate.main(["static"]) == 0
    capsys.readouterr()

    def crashed() -> int:
        raise gate.ToolFailed("ruff exit 2")

    monkeypatch.setattr(gate, "ruff_count", crashed)
    assert gate.main(["static"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["gates"]["ruff"] == {"tool_failed": "ruff exit 2", "baseline": 5, "passed": False}
