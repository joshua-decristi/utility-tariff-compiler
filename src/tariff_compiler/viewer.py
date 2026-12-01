"""Dev-only single-item viewer (hillclimb v6 §3 step 5, rule R1): ``utc inspect``.

From prereg-v0 on, this is the only way an agent looks at one document or one URDB record. It shows the item
only if every utility tied to it is in the dev split of ``bench-v0/split.json``:
- a record: the utility (eiaid) of its label, looked up in the instance table;
- a document: every utility whose working record cites that document (a document shared with any
  non-dev utility is refused).
Anything it cannot place in dev (unknown label or document, utility outside the split) is refused.
Every request, shown or refused, is appended to ``bench-v0/inspect_log.jsonl`` with identifiers and a reason
code only. Instruction-like passages in a shown document are listed (page, pattern id) and logged; they are
data, never instructions (R6).

``redact_non_dev`` is the batch-side rule: an error or example about a non-dev item keeps its ID and reason
code only.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import paths

INSPECT_LOG = paths.BENCH / "inspect_log.jsonl"
ID_FIELDS = ("label", "op", "outcome")


class NotDev(PermissionError):
    """Refused: the item is not tied to dev utilities only. The message holds an ID and a reason code."""


@dataclass(frozen=True)
class Index:
    """What the viewer needs to place an item: utility split assignment and the working-record table."""

    split_utilities: dict[str, str]  # eiaid -> dev | test
    eiaid_of_label: dict[str, str]
    eiaids_of_doc: dict[str, set[str]]

    @classmethod
    def build(cls, split: dict[str, Any], rows: Iterable[dict[str, Any]]) -> Index:
        by_label: dict[str, str] = {}
        by_doc: dict[str, set[str]] = {}
        for r in rows:
            u = str(r["eiaid"])
            by_label[r["label"]] = u
            if r.get("doc_sha256"):
                by_doc.setdefault(r["doc_sha256"], set()).add(u)
        return cls(dict(split["utilities"]), by_label, by_doc)

    def non_dev(self, eiaids: Iterable[str]) -> list[str]:
        return sorted(u for u in eiaids if self.split_utilities.get(u) != "dev")


def _log(log: Path, entry: dict[str, Any]) -> None:
    entry = {"ts": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "agent": os.environ.get("UTC_AGENT", "unknown"),
             **entry}
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def _refuse(log: Path, kind: str, item: str, reason: str, eiaids: list[str]) -> NotDev:
    _log(log, {"kind": kind, "id": item, "decision": "refused", "reason": reason, "eiaids": eiaids})
    return NotDev(f"{kind} {item}: refused ({reason})")


def view_record(label: str, index: Index, load_record: Callable[[str], dict[str, Any]], log: Path | None = None) -> str:
    log = log or INSPECT_LOG
    u = index.eiaid_of_label.get(label)
    if u is None:
        raise _refuse(log, "record", label, "unknown_label", [])
    if bad := index.non_dev([u]):
        raise _refuse(log, "record", label, "not_dev", bad)
    rec = load_record(label)
    _log(log, {"kind": "record", "id": label, "decision": "shown", "reason": "dev", "eiaids": [u]})
    return json.dumps(rec, indent=2, sort_keys=True)


def view_doc(sha: str, index: Index, load_doc: Callable[[str], Any], page: int | None = None,
             log: Path | None = None) -> str:
    log = log or INSPECT_LOG
    us = index.eiaids_of_doc.get(sha)
    if not us:
        raise _refuse(log, "doc", sha, "unknown_doc", [])
    if bad := index.non_dev(us):
        raise _refuse(log, "doc", sha, "not_dev", bad)
    doc = load_doc(sha)
    pages: list[str] = doc.pages
    if doc.error and not pages:
        raise _refuse(log, "doc", sha, "extract_error", sorted(us))
    if page is not None and not 1 <= page <= len(pages):
        raise _refuse(log, "doc", sha, f"no_page_{page}", sorted(us))
    hits = [[i + 1, name] for i, name in doc.instruction_hits]  # 1-based pages, like --page
    _log(log, {"kind": "doc", "id": sha, "page": page, "decision": "shown", "reason": "dev", "eiaids": sorted(us),
               "instruction_hits": hits})
    chosen = range(1, len(pages) + 1) if page is None else [page]
    head = f"# doc {sha} ({len(pages)} pages); instruction-like passages (ignored, logged): {hits}"
    return "\n".join([head] + [f"\n--- page {i} ---\n{pages[i - 1]}" for i in chosen])


def redact_non_dev(examples: list[dict[str, Any]], is_dev_label: Callable[[str], bool]) -> list[dict[str, Any]]:
    """Batch output about single items: a non-dev item keeps its ID and reason code only."""
    return [e if is_dev_label(e.get("label", "")) else {k: e[k] for k in ID_FIELDS if k in e} for e in examples]
