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


def dev_rehearsal(root: Path | None = None) -> dict[str, Any]:
    """Writes the three files under ``root`` (default: the project root); returns counts only."""
    root = paths.ROOT if root is None else root
    outcomes, holdout_runs = rehearsal.load_all(root)
    s = rehearsal.summarize(outcomes, holdout_runs, holdout.load(root))
    (root / SUMMARY).parent.mkdir(parents=True, exist_ok=True)
    (root / SUMMARY).write_text(json.dumps(s, indent=1) + "\n")
    (root / PAGE).write_text(report.render(s))
    (root / CHART).write_text(chart.render(s, rehearsal.MARK))
    return {"arms": len(s["arms"]), "pairs": len(s["pairs"]), "written": [str(SUMMARY), str(PAGE), str(CHART)]}
