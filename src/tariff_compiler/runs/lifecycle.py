"""The lifecycle of a paid run (hillclimb §2.1-2.2): a plan is run once, in a run directory of its own.

``open_run``, in order, each a ``RunRefused`` before anything is sent or written:
``bench_unpinned``; ``plan_invalid`` (the run's own validator); ``non_dev_instance``; ``uncommitted_changes``
(nothing under src/, prereg/, bench-v0/, pyproject.toml, uv.lock differs from HEAD); the run marker
``<run dir>/run_marker.json``: ``already_run`` if it is completed, ``already_started`` unless resuming,
``resume_mismatch`` if the commit or plan differs, ``nothing_to_resume`` if resuming without one.
A run's own refusals (B2-n's derivation) come between ``open_run`` and ``execute``; a run is
``execute(inputs, open_run(...), build, workers=...)``.

``execute``, in order: ``document_unavailable``; ``paid_calls_disabled`` / ``key_not_found`` (the paid switch and
key, before the marker or any prompt); the run builds its calls from the documents; ``worst_case_over_headroom``:
their summed worst case with the real prompts against min(run slice, the sub-budget's headroom in the ledger); a run
without a slice (the P0.5 spike) is held to the sub-budget's headroom alone and refuses
``worst_case_over_sub_budget_headroom``. Then the ``started`` marker (commit, plan sha256, preflight worst case; a
resume keeps ``started_at`` and counts ``resumes``), every call on a worker pool through the guard and the response
cache, the call records (``records.py``), the marker ``completed`` once every call is, and ``summary.json`` (aggregates
and identifiers only). A run cut short stays ``started`` and resumes on the same commit, replaying finished calls from
the cache at $0.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from tariff_compiler import viewer
from tariff_compiler.llm.client import KeyNotFound, OpenRouterClient, PaidCallsDisabled
from tariff_compiler.runs import records
from tariff_compiler.runs.preflight import RunRefused, bench_unpinned, check_dev, load_documents

MARKER = "run_marker.json"
SUMMARY = "summary.json"

Validator = Callable[[dict[str, Any], Path, str], list[str]]  # (plan, root, split sha256) -> problem codes


class Inputs(Protocol):
    """What a run reads: its plan, the bench it is checked against, the documents, the client, the tree."""

    plan: dict[str, Any]
    split: dict[str, Any]
    index: viewer.Index
    client: OpenRouterClient
    bench_sha256: dict[str, str]  # Bench.sha256 of the files ``split`` and ``index`` were built from
    root: Path

    @property
    def load_pages(self) -> Callable[[str], list[str]]:
        """doc sha256 -> pages, or DocumentUnavailable (called only after check_dev)."""

    @property
    def commit(self) -> Callable[[], tuple[str, bool]]:
        """() -> (HEAD, whether the watched paths differ from it)."""


@dataclass(frozen=True)
class Opened:
    """A run that passed its preflight: where it writes, the commit and plan it runs, the marker a resume continues."""

    out: Path
    commit: str
    plan_sha256: str
    previous: dict[str, Any] | None


@dataclass(frozen=True)
class Calls:
    """The calls of a run, built once its documents have loaded."""

    experiment: str  # the ledger sub-budget every call is charged to
    slice_usd: float | None  # the run's own cap within it; None: the sub-budget's headroom alone
    jobs: Sequence[Any]
    worst_usd: float  # summed worst case of every job, with the real prompts
    send: Callable[[Any], records.Record]  # one job -> its record; runs on a worker thread
    record_name: Callable[[records.Record], str]  # the record's file name under calls/<label>/
    summarize: Callable[[list[records.Record]], dict[str, Any]]  # needs ``complete``
    marker_head: dict[str, Any] = field(default_factory=dict)  # pinned identifiers, after plan_sha256
    marker_tail: dict[str, Any] = field(default_factory=dict)  # the run's own parameters, after the worst case


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def plan_pins(plan: dict[str, Any]) -> dict[str, Any]:
    """The prompt and split sha256 a plan pins, for a marker that records them."""
    return {"prompt_sha256": plan["prompt"]["sha256"], "split_sha256": plan["split_sha256"]}


def _marker(out: Path, commit: str, plan_sha: str, resume: bool) -> dict[str, Any] | None:
    path = out / MARKER
    if path.exists():
        m: dict[str, Any] = json.loads(path.read_text())
        if m.get("status") == "completed":
            raise RunRefused("already_run", {"commit": m.get("commit"), "completed_at": m.get("completed_at")})
        if not resume:
            raise RunRefused("already_started", {"commit": m.get("commit"), "started_at": m.get("started_at")})
        if (m.get("commit"), m.get("plan_sha256")) != (commit, plan_sha):
            raise RunRefused("resume_mismatch", {"marker_commit": m.get("commit"), "commit": commit})
        return m
    if resume:
        raise RunRefused("nothing_to_resume")
    return None


def open_run(inputs: Inputs, out: Path, validate: Validator, *, resume: bool,
             dirty_detail: list[str] | None = None) -> Opened:
    """The preflight refusals, up to the run marker. ``dirty_detail``: what an ``uncommitted_changes`` refusal names."""
    plan = inputs.plan
    if stale := bench_unpinned(inputs.root, inputs.bench_sha256):
        raise RunRefused("bench_unpinned", stale)
    if problems := validate(plan, inputs.root, inputs.split["sha256"]):
        raise RunRefused("plan_invalid", problems)
    if bad := check_dev(plan, inputs.split, inputs.index):
        raise RunRefused("non_dev_instance", bad)
    commit, dirty = inputs.commit()
    if dirty:
        raise RunRefused("uncommitted_changes", dirty_detail)
    plan_sha = sha256_json(plan)
    return Opened(out, commit, plan_sha, _marker(out, commit, plan_sha, resume))


def _transport(client: OpenRouterClient) -> None:
    try:
        client.transport  # noqa: B018 -- the switch and key are checked before the marker or any prompt
    except PaidCallsDisabled:
        raise RunRefused("paid_calls_disabled") from None
    except KeyNotFound:
        raise RunRefused("key_not_found") from None


def _headroom(client: OpenRouterClient, calls: Calls) -> None:
    budget = client.ledger.budgets().get(calls.experiment, 0.0)
    t = client.ledger.totals(calls.experiment)
    headroom = budget - t.committed_usd - t.held_usd
    reason = "worst_case_over_sub_budget_headroom"
    if calls.slice_usd is not None:
        headroom, reason = min(calls.slice_usd, headroom), "worst_case_over_headroom"
    if calls.worst_usd > headroom:
        raise RunRefused(reason, {"worst_case_usd": round(calls.worst_usd, 6), "headroom_usd": round(headroom, 6)})


def _start(opened: Opened, calls: Calls) -> dict[str, Any]:
    opened.out.mkdir(parents=True, exist_ok=True)
    marker = {"status": "started", "commit": opened.commit, "plan_sha256": opened.plan_sha256, **calls.marker_head,
              "started_at": _now(), "resumes": 0, "preflight_worst_case_usd": round(calls.worst_usd, 6),
              **calls.marker_tail}
    if opened.previous is not None:
        marker |= {"started_at": opened.previous["started_at"], "resumes": opened.previous.get("resumes", 0) + 1}
    (opened.out / MARKER).write_text(json.dumps(marker, indent=2) + "\n")
    return marker


def _finish(out: Path, marker: dict[str, Any], recs: list[records.Record], calls: Calls) -> dict[str, Any]:
    records.write(out, recs, calls.record_name)
    summary = calls.summarize(recs)
    marker |= {"status": "completed" if summary["complete"] else "started"} | (
        {"completed_at": _now()} if summary["complete"] else {})
    (out / MARKER).write_text(json.dumps(marker, indent=2) + "\n")
    (out / SUMMARY).write_text(json.dumps(summary | {"commit": marker["commit"], "plan_sha256": marker["plan_sha256"]},
                                          indent=2) + "\n")
    return summary | {"marker": marker}


def execute(inputs: Inputs, opened: Opened, build: Callable[[dict[str, list[str]]], Calls], *,
            workers: int) -> dict[str, Any]:
    """The run after its preflight: ``build`` turns the loaded documents into the run's calls."""
    docs = load_documents(inputs.plan, inputs.load_pages)  # before the switch: a $0 invocation checks every document
    _transport(inputs.client)
    calls = build(docs)
    _headroom(inputs.client, calls)
    marker = _start(opened, calls)
    with ThreadPoolExecutor(max(1, workers)) as ex:
        recs = list(ex.map(calls.send, calls.jobs))
    return _finish(opened.out, marker, recs, calls)

