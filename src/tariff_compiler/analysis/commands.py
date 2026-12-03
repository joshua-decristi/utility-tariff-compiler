"""``utc dev-rehearsal``: the rehearsal summary, page and chart, written from the committed runs ($0)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tariff_compiler import holdout, paths
from tariff_compiler.analysis import chart, rehearsal, report

SUMMARY = Path("runs/dev-rehearsal/summary.json")
PAGE = Path("docs/dev-rehearsal.md")
CHART = Path("docs") / report.CHART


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
