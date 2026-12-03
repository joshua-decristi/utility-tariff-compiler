#!/usr/bin/env python3
"""The static checks, held to "does not rise" against ``docs/static-baseline.json``.

  mypy   ``mypy --strict`` errors in src/ do not rise above the baseline. It fails if mypy exits other than 0/1 or
         prints "prevented further checking" (a blocking error hides the others, so its count would fall). The count
         of type-check suppressions (``# type: ignore``, ``# mypy: ignore-errors`` / ``disable-error-code``,
         ``@no_type_check``) in src/ outside the hash-pinned files does not rise, and in the pinned files every
         ``type: ignore`` must name its error code.
  ruff   the count of findings on src/ and tests/ does not rise, nor the count of ``# noqa`` comments; it fails if ruff
         exits other than 0/1 or its JSON does not parse.

Output is counts only. Exit 0 only when both pass. This is what CI runs (``.github/workflows/ci.yml``); with
``uv run pytest`` and ``tools/replay_check.py`` it is what "the suite passes" means.

    uv run python tools/gate.py static
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
STATIC_BASELINE = "docs/static-baseline.json"
# suppressions that would lower a count instead of fixing it
TYPE_SUPPRESSION = re.compile(
    r"#\s*type:\s*ignore|#\s*mypy:\s*(ignore-errors|disable-error-code)|@(typing\.)?no_type_check")
UNCODED_IGNORE = re.compile(r"#\s*type:\s*ignore(?!\[)")
NOQA = re.compile(r"#\s*noqa", re.IGNORECASE)


def at(rel: str) -> Path:
    return REPO / rel


def sh(*cmd: str, timeout: float = 3600) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), cwd=REPO, capture_output=True, text=True, timeout=timeout)


class ToolFailed(Exception):
    """A checker did not finish its check (crash, blocking error, unparseable output): its count means nothing."""


def mypy_counts() -> dict[str, int]:
    """Errors per src/ file. mypy exits 1 when it found errors and 2 when it could not check (a syntax error, a
    duplicate module): then it reports only the blocking error, so the count would fall. That raises ``ToolFailed``."""
    p = sh(sys.executable, "-m", "mypy")
    text = p.stdout + p.stderr
    if p.returncode not in (0, 1) or "prevented further checking" in text:
        raise ToolFailed(f"mypy exit {p.returncode}: {(text.strip().splitlines() or [''])[-1][:200]}")
    per: dict[str, int] = {}
    for ln in p.stdout.splitlines():
        m = re.match(r"^(src/[^:]+):\d+: error:", ln)
        if m:
            per[m[1]] = per.get(m[1], 0) + 1
    if p.returncode == 1 and not per:
        raise ToolFailed("mypy exit 1 with no error line in src/")
    return per


def ruff_count() -> int:
    """Findings on src/ and tests/. ruff exits 0 (none) or 1 (some); anything else, or output that is not a JSON
    list, raises ``ToolFailed``."""
    p = sh(sys.executable, "-m", "ruff", "check", "src", "tests", "--output-format=json")
    if p.returncode not in (0, 1):
        raise ToolFailed(f"ruff exit {p.returncode}")
    try:
        found = json.loads(p.stdout)
    except ValueError as e:
        raise ToolFailed("ruff output is not JSON") from e
    if not isinstance(found, list):
        raise ToolFailed("ruff output is not a list")
    return len(found)


def _py_lines(roots: tuple[str, ...]) -> list[tuple[str, str]]:
    out = []
    for root in roots:
        for f in sorted(at(root).rglob("*.py")) if at(root).is_dir() else []:
            rel = f.relative_to(REPO).as_posix()
            out += [(rel, ln) for ln in f.read_text(errors="replace").splitlines()]
    return out


def sealed() -> list[str]:
    """The hash-pinned source files (``prereg/hashes.json``)."""
    return sorted(json.loads(at("prereg/hashes.json").read_text())["sources"])


def suppression_counts() -> dict[str, int]:
    """Type-check suppressions in src/ outside / inside the pinned files, uncoded ``type: ignore`` in the pinned
    files, and ``# noqa`` in src/ and tests/."""
    pinned = set(sealed())
    counts = {"type_ignores": 0, "type_ignores_sealed": 0, "uncoded_ignores_sealed": 0, "noqa": 0}
    for rel, ln in _py_lines(("src",)):
        if TYPE_SUPPRESSION.search(ln):
            counts["type_ignores_sealed" if rel in pinned else "type_ignores"] += 1
        if rel in pinned and UNCODED_IGNORE.search(ln):
            counts["uncoded_ignores_sealed"] += 1
    counts["noqa"] = sum(1 for _, ln in _py_lines(("src", "tests")) if NOQA.search(ln))
    return counts


def g_mypy() -> tuple[bool, dict[str, Any]]:
    static = json.loads(at(STATIC_BASELINE).read_text())
    base = static["mypy_errors"]
    try:
        now = mypy_counts()
    except ToolFailed as e:
        return False, {"tool_failed": str(e), "baseline": base}
    total = sum(now.values())
    in_sealed = sum(v for f, v in now.items() if f in sealed())
    sup = suppression_counts()
    ignores_base = static.get("type_ignores")
    ignores_ok = ignores_base is not None and sup["type_ignores"] <= ignores_base
    ok = total <= base and ignores_ok and sup["uncoded_ignores_sealed"] == 0
    return ok, {"errors": total, "baseline": base, "in_sealed": in_sealed, "type_ignores": sup["type_ignores"],
                "type_ignores_baseline": ignores_base, "type_ignores_sealed": sup["type_ignores_sealed"],
                "uncoded_ignores_sealed": sup["uncoded_ignores_sealed"]}


def g_ruff() -> tuple[bool, dict[str, Any]]:
    static = json.loads(at(STATIC_BASELINE).read_text())
    base = static["ruff_findings"]
    try:
        now = ruff_count()
    except ToolFailed as e:
        return False, {"tool_failed": str(e), "baseline": base}
    noqa, noqa_base = suppression_counts()["noqa"], static.get("noqa")
    ok = now <= base and noqa_base is not None and noqa <= noqa_base
    return ok, {"findings": now, "baseline": base, "noqa": noqa, "noqa_baseline": noqa_base}


def entry(ok: bool, detail: dict[str, Any]) -> dict[str, Any]:
    """A check's report entry: its details, then the verdict (a detail can never overwrite ``passed``)."""
    return {**detail, "passed": bool(ok)}


def static() -> dict[str, Any]:
    rep: dict[str, Any] = {"gates": {}}
    for name, fn in (("mypy", g_mypy), ("ruff", g_ruff)):
        ok, detail = fn()
        rep["gates"][name] = entry(ok, detail)
    rep["passed"] = all(g["passed"] for g in rep["gates"].values())
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("check", choices=("static",))
    ap.parse_args(argv)
    st = static()
    print(json.dumps(st, indent=1))
    return 0 if st["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
