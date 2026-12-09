"""``utc dev-rehearsal``, ``utc dev-scorecard``, ``utc dev-oracle-report``, ``utc dev-frontier-report`` and
``utc dev-reasoning-report``: their summaries and pages (and the rehearsal's chart), written from the committed runs
($0); and ``utc dev-long-failures``, ``utc dev-scoped-report`` and ``utc dev-spec-report``, which also re-score
committed outputs from the response cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tariff_compiler import holdout, paths
from tariff_compiler.analysis import (
    chart,
    frontier_report,
    long_failures,
    oracle_report,
    reasoning_report,
    rehearsal,
    report,
    scoped_report,
    scorecard,
    scorecard_page,
    spec_report,
)

SUMMARY = Path("runs/dev-rehearsal/summary.json")
PAGE = Path("docs/dev-rehearsal.md")
CHART = Path("docs") / report.CHART
SCORECARD_SUMMARY = Path("runs/dev-scorecard/summary.json")
SCORECARD_PAGE = Path("docs/dev-scorecard.md")
ORACLE_SUMMARY = Path("runs/dev-oracle/summary.json")
ORACLE_PAGE = Path("docs/dev-oracle.md")
FRONTIER_SUMMARY = Path("runs/dev-frontier/summary.json")
FRONTIER_PAGE = Path("docs/dev-frontier.md")
REASONING_SUMMARY = Path("runs/dev-reasoning/summary.json")
REASONING_PAGE = Path("docs/dev-reasoning.md")
LONG_FAILURES_SUMMARY = Path("runs/dev-long-failures/summary.json")
LONG_FAILURES_PAGE = Path("docs/dev-long-failures.md")
SCOPED_SUMMARY = Path("runs/dev-scoped/summary.json")
SCOPED_PAGE = Path("docs/dev-scoped.md")
SPEC_SUMMARY = Path("runs/dev-spec/summary.json")
SPEC_PAGE = Path("docs/dev-spec.md")


def dev_rehearsal(root: Path | None = None, out: Path | None = None) -> dict[str, Any]:
    """Reads the committed runs under ``root`` (default: the project root) and writes the three files at the same
    relative paths under ``out`` (default: ``root``), so a check can run it without touching the committed copies.
    Returns counts and the written paths only."""
    root = paths.ROOT if root is None else root
    outcomes, holdout_runs, plans = rehearsal.load_all(root)
    s = rehearsal.summarize(outcomes, holdout_runs, holdout.load(root), plans)
    base = root if out is None else Path(out)
    for rel in (SUMMARY, PAGE, CHART):
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
    (base / SUMMARY).write_text(json.dumps(s, indent=1) + "\n")
    (base / PAGE).write_text(report.render(s))
    (base / CHART).write_text(chart.render(s, rehearsal.MARK))
    written = [SUMMARY, PAGE, CHART] if out is None else [base / r for r in (SUMMARY, PAGE, CHART)]
    return {"arms": len(s["arms"]), "pairs": len(s["pairs"]), "written": [str(w) for w in written]}


def dev_scorecard(root: Path | None = None, out: Path | None = None) -> dict[str, Any]:
    """Like ``dev_rehearsal``: reads the committed runs under ``root`` and writes the scorecard's summary and page at
    the same relative paths under ``out`` (default: ``root``). Returns counts and the written paths only."""
    root = paths.ROOT if root is None else root
    cards, held = scorecard.load(root)
    s = scorecard.summarize(cards, held, holdout.load(root))
    base = root if out is None else Path(out)
    for rel in (SCORECARD_SUMMARY, SCORECARD_PAGE):
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
    (base / SCORECARD_SUMMARY).write_text(json.dumps(s, indent=1) + "\n")
    (base / SCORECARD_PAGE).write_text(scorecard_page.render(s))
    written = [SCORECARD_SUMMARY, SCORECARD_PAGE] if out is None else \
        [base / r for r in (SCORECARD_SUMMARY, SCORECARD_PAGE)]
    return {"arms": len(s["arms"]), "written": [str(w) for w in written]}


def dev_oracle_report(root: Path | None = None, out: Path | None = None) -> dict[str, Any]:
    """Like ``dev_scorecard``: reads the committed oracle plans and runs under ``root`` and writes the oracle report's
    summary and page at the same relative paths under ``out`` (default: ``root``). Returns counts and the written
    paths only."""
    root = paths.ROOT if root is None else root
    s = oracle_report.summarize(root)
    base = root if out is None else Path(out)
    for rel in (ORACLE_SUMMARY, ORACLE_PAGE):
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
    (base / ORACLE_SUMMARY).write_text(json.dumps(s, indent=1) + "\n")
    (base / ORACLE_PAGE).write_text(oracle_report.render(s))
    written = [ORACLE_SUMMARY, ORACLE_PAGE] if out is None else [base / r for r in (ORACLE_SUMMARY, ORACLE_PAGE)]
    return {"steps_scored": sum(st["scored"] for st in s["steps"]), "evaluated": s["decision"]["evaluated"],
            "written": [str(w) for w in written]}


def dev_frontier_report(root: Path | None = None, out: Path | None = None) -> dict[str, Any]:
    """Like ``dev_oracle_report``: reads the committed frontier plans, probe records and runs under ``root`` and writes
    the frontier report's summary and page at the same relative paths under ``out`` (default: ``root``). Returns
    counts and the written paths only."""
    root = paths.ROOT if root is None else root
    s = frontier_report.summarize(root)
    base = root if out is None else Path(out)
    for rel in (FRONTIER_SUMMARY, FRONTIER_PAGE):
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
    (base / FRONTIER_SUMMARY).write_text(json.dumps(s, indent=1) + "\n")
    (base / FRONTIER_PAGE).write_text(frontier_report.render(s))
    written = [FRONTIER_SUMMARY, FRONTIER_PAGE] if out is None else \
        [base / r for r in (FRONTIER_SUMMARY, FRONTIER_PAGE)]
    return {"shared_n": {c: v["shared_n"] for c, v in s["conditions"].items()},
            "runs_written": sum(r["written"] for r in s["runs"]), "written": [str(w) for w in written]}


def dev_reasoning_report(root: Path | None = None, out: Path | None = None) -> dict[str, Any]:
    """Like ``dev_frontier_report``: reads the committed reasoning-effort plans, probe records and runs under ``root``
    and writes the report's summary and page at the same relative paths under ``out`` (default: ``root``). Returns
    counts and the written paths only."""
    root = paths.ROOT if root is None else root
    s = reasoning_report.summarize(root)
    base = root if out is None else Path(out)
    for rel in (REASONING_SUMMARY, REASONING_PAGE):
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
    (base / REASONING_SUMMARY).write_text(json.dumps(s, indent=1) + "\n")
    (base / REASONING_PAGE).write_text(reasoning_report.render(s))
    written = [REASONING_SUMMARY, REASONING_PAGE] if out is None else \
        [base / r for r in (REASONING_SUMMARY, REASONING_PAGE)]
    return {"pairs": len(s["pairs"]), "runs_written": sum(r["written"] for r in s["runs"]),
            "written": [str(w) for w in written]}


def dev_long_failures(out: Path | None = None) -> dict[str, Any]:
    """$0: why the long dev tune instances fail (``long_failures``), from the committed plans and runs under the
    project root, the wrong outputs re-scored from the response cache and checked against the committed statuses,
    and the answer key's region flags. Writes the summary and page at the same relative paths under ``out`` (default:
    the project root). Returns counts, the reading rule and its named candidates (codes, never labels)."""
    from tariff_compiler.devrun.commands import long_failure_outputs
    from tariff_compiler.retrieval.commands import region_ambiguity

    root = paths.ROOT
    s = long_failures.summarize(long_failures.load(root, long_failure_outputs, region_ambiguity))
    base = root if out is None else Path(out)
    for rel in (LONG_FAILURES_SUMMARY, LONG_FAILURES_PAGE):
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
    (base / LONG_FAILURES_SUMMARY).write_text(json.dumps(s, indent=1) + "\n")
    (base / LONG_FAILURES_PAGE).write_text(long_failures.render(s))
    written = [LONG_FAILURES_SUMMARY, LONG_FAILURES_PAGE] if out is None else \
        [base / r for r in (LONG_FAILURES_SUMMARY, LONG_FAILURES_PAGE)]
    return {"never_solved": s["never_solved"]["n"], "reading": s["reading"]["rule"], "named": s["reading"]["named"],
            "arms": len(s["arms"]), "written": [str(w) for w in written]}


def dev_scoped_report(root: Path | None = None, out: Path | None = None) -> dict[str, Any]:
    """Like ``dev_reasoning_report``: reads the committed scoped plans and runs, the comparator's runs and the labelled
    arms under ``root`` and writes the scoped report's summary and page at the same relative paths under ``out``
    (default: ``root``). The comparator's wrong outputs are re-scored from the response cache. Returns counts, the
    chosen arms (names, never labels) and the written paths only."""
    root = paths.ROOT if root is None else root
    s = scoped_report.summarize(root)
    base = root if out is None else Path(out)
    for rel in (SCOPED_SUMMARY, SCOPED_PAGE):
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
    (base / SCOPED_SUMMARY).write_text(json.dumps(s, indent=1) + "\n")
    (base / SCOPED_PAGE).write_text(scoped_report.render(s))
    written = [SCOPED_SUMMARY, SCOPED_PAGE] if out is None else [base / r for r in (SCOPED_SUMMARY, SCOPED_PAGE)]
    return {"paired_n": s["paired_n"], "best_new": s["best_new"]["arm"], "best_arm": s["best_arm"]["arm"],
            "runs_scored": sum(r["status"] in ("completed", "started (partial)") for r in s["runs"]),
            "written": [str(w) for w in written]}


def dev_spec_report(root: Path | None = None, out: Path | None = None) -> dict[str, Any]:
    """Like ``dev_scoped_report``: reads the committed energy-spec plans and runs, the comparator's runs, the
    model-defined scopes run, the answer key and the documents under ``root`` and writes the energy-spec report's
    summary and page at the same relative paths under ``out`` (default: ``root``). Categories are recomputed from the
    response cache. Returns counts and the written paths only."""
    root = paths.ROOT if root is None else root
    s = spec_report.summarize(root)
    base = root if out is None else Path(out)
    for rel in (SPEC_SUMMARY, SPEC_PAGE):
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
    (base / SPEC_SUMMARY).write_text(json.dumps(s, indent=1) + "\n")
    (base / SPEC_PAGE).write_text(spec_report.render(s))
    written = [SPEC_SUMMARY, SPEC_PAGE] if out is None else [base / r for r in (SPEC_SUMMARY, SPEC_PAGE)]
    return {"paired_n": s["paired_n"], "round_trip": s["feasibility"]["round_trip"]["k"],
            "expansion": s["expansion"]["clause"], "written": [str(w) for w in written]}
