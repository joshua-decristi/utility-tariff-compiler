"""``utc dev-rehearsal`` and ``utc dev-scorecard``: their summaries and pages (and the rehearsal's chart), written
from the committed runs ($0)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tariff_compiler import holdout, paths
from tariff_compiler.analysis import chart, rehearsal, report, scorecard, scorecard_page

SUMMARY = Path("runs/dev-rehearsal/summary.json")
PAGE = Path("docs/dev-rehearsal.md")
CHART = Path("docs") / report.CHART
SCORECARD_SUMMARY = Path("runs/dev-scorecard/summary.json")
SCORECARD_PAGE = Path("docs/dev-scorecard.md")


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
