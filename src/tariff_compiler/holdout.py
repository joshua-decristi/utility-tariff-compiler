"""The dev-holdout lock: which dev utilities are holdout, and whether the lock is on.

The holdout is ``prereg/dev-holdout.json`` (tag ``dev-holdout-v1``, never redrawn). The lock runs from that commit
until the owner ends it, which happens only by writing the end marker ``prereg/dev-holdout-unlocked.json``
(``end_marker``/``write_end_marker``); nothing else turns it off. The marker names the holdout file's sha256 and the
commit that ended the lock (``e3_end_commit``), so a marker for another holdout file, or a malformed one, leaves the lock ON (fail closed).

While the lock is on:
- ``utc inspect`` refuses a record or document tied to a holdout utility (reason code ``holdout_locked``, logged);
- code that reports per-item results (IDs, labels, per-item rows) filters to tune utilities before it prints or
  writes them (``Lock.tune_only`` / ``Lock.report_ids``): holdout items appear as a count only. Totals over holdout
  stay allowed.

A missing or unreadable holdout file raises ``HoldoutUnavailable``: callers never fall back to "no holdout".
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from tariff_compiler import paths
from tariff_compiler.data.blobs import sha256_file

HOLDOUT_FILE = "prereg/dev-holdout.json"
END_MARKER_FILE = "prereg/dev-holdout-unlocked.json"
VERSION = "dev-holdout-v1"
END_REASON = "e3_ended"
HOLDOUT_LOCKED = "holdout_locked"  # the reason code of a refusal

T = TypeVar("T")


class HoldoutUnavailable(RuntimeError):
    """The holdout file is missing or malformed: nothing per-item may be reported or shown."""


@dataclass(frozen=True)
class Lock:
    holdout: frozenset[str]  # eia ids (decimal strings, as split.json keys them)
    locked: bool
    marker_problem: str | None = None  # why an end marker that exists did not unlock (None if none or valid)

    def tune_only(self, items: Iterable[T], eiaid_of: Callable[[T], Any]) -> tuple[list[T], int]:
        """(items safe to report one by one, count withheld). While locked, an item whose utility is holdout, or
        whose utility cannot be determined (``eiaid_of`` returns None), is withheld and only counted."""
        kept: list[T] = []
        withheld = 0
        for it in items:
            u = eiaid_of(it)
            if self.locked and (u is None or str(u) in self.holdout):
                withheld += 1
            else:
                kept.append(it)
        return kept, withheld

    def report_ids(self, labels: Iterable[str], eiaid_of_label: Callable[[str], Any]) -> dict[str, Any]:
        """A per-item ID list for a report: tune IDs listed, holdout IDs counted."""
        kept, withheld = self.tune_only(list(labels), eiaid_of_label)
        return {"tune": kept, "holdout_withheld": withheld}


def _sha(path: Path) -> str:
    return sha256_file(path)


def holdout_utilities(root: Path) -> frozenset[str]:
    p = root / HOLDOUT_FILE
    try:
        d = json.loads(p.read_text())
        utilities = d["holdout_utilities"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise HoldoutUnavailable(f"{HOLDOUT_FILE}: {type(e).__name__}") from None
    if d.get("version") != VERSION or not isinstance(utilities, list) or not utilities:
        raise HoldoutUnavailable(f"{HOLDOUT_FILE}: not a {VERSION} holdout")
    return frozenset(str(u) for u in utilities)


def end_marker(root: Path, e3_end_commit: str, note: str = "") -> dict[str, Any]:
    """The end marker's content, written only by ``write_end_marker`` when the owner ends the lock."""
    return {"version": VERSION, "reason": END_REASON, "holdout_sha256": _sha(root / HOLDOUT_FILE),
            "e3_end_commit": e3_end_commit, "note": note}


def write_end_marker(root: Path, e3_end_commit: str, note: str = "") -> Path:
    """Ends the lock (the owner's decision only). Refuses to overwrite an existing marker."""
    if len(e3_end_commit) < 7 or not all(c in "0123456789abcdef" for c in e3_end_commit):
        raise ValueError("e3_end_commit must be a git commit hash")
    out = root / END_MARKER_FILE
    if out.exists():
        raise FileExistsError(f"{END_MARKER_FILE} already exists")
    out.write_text(json.dumps(end_marker(root, e3_end_commit, note), indent=2) + "\n")
    return out


def _marker_problem(root: Path) -> str | None:
    """None if the end marker is valid for this holdout file; otherwise why not."""
    try:
        m = json.loads((root / END_MARKER_FILE).read_text())
    except (OSError, ValueError):
        return "marker_unreadable"
    if not isinstance(m, dict):
        return "marker_malformed"
    if m.get("version") != VERSION or m.get("reason") != END_REASON:
        return "marker_wrong_version_or_reason"
    if m.get("holdout_sha256") != _sha(root / HOLDOUT_FILE):
        return "marker_for_another_holdout_file"
    c = m.get("e3_end_commit")
    if not isinstance(c, str) or len(c) < 7 or not all(x in "0123456789abcdef" for x in c):
        return "marker_without_commit"
    return None


def load(root: Path | None = None) -> Lock:
    """The lock in force: holdout from the pinned file; on unless a valid end marker exists. ``root`` defaults to the
    project root, read when called."""
    root = paths.ROOT if root is None else root
    holdout = holdout_utilities(root)
    if not (root / END_MARKER_FILE).exists():
        return Lock(holdout, True)
    problem = _marker_problem(root)
    return Lock(holdout, problem is not None, problem)
