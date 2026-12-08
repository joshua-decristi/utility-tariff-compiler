"""The lifecycle of a paid run: a plan is run once, in a run directory of its own.

``open_run``, in order, each a ``RunRefused`` before anything is sent or written: ``oracle_not_a_system`` for an
oracle plan (``preflight.is_oracle``) unless its caller says it runs one, and always on the test split; for a plan on
the test split (``preflight.targets_test``) ``test_not_allowed`` (the environment the run is given and the committed
analysis plan, ``preflight.target_refusals``); ``bench_unpinned``; ``plan_invalid`` (the run's own validator);
``non_dev_instance`` (``non_test_instance`` for a test plan); ``uncommitted_changes``
(nothing under ``WATCHED`` differs from HEAD, ``git_commit``); the run marker
``<run dir>/run_marker.json``: ``already_run`` if it is completed, ``already_started`` unless resuming,
``resume_mismatch`` if the commit or plan differs, ``nothing_to_resume`` if resuming without one.
A run's own refusals (B2-n's derivation) come between ``open_run`` and ``execute``; a run is
``execute(inputs, open_run(...), build, workers=...)``.

``execute``, in order: ``document_unavailable``; ``paid_calls_disabled`` / ``key_not_found`` (the paid switch and
key, before the marker or any prompt); the run builds its calls from the documents; ``worst_case_over_headroom``:
their summed worst case with the real prompts against min(run slice, the sub-budget's headroom in the ledger less the
run's reserve, ``room_usd``); a run without a slice (the spike) is held to the sub-budget's headroom alone and refuses
``worst_case_over_sub_budget_headroom``. A run sized from measured cost (``Calls.preflight_usd``) is instead held to
the smaller of its sized $ and its summed worst case, refusing ``sized_cost_over_headroom``: on a resume the worst case
counts only the jobs not replayed from the cache, so a resume needs room only for what it re-sends. Then the
``started`` marker (commit, plan sha256, preflight worst case; a resume keeps ``started_at`` and counts
``resumes``), every call on a worker pool through the guard and the response cache, the call records
(``records.py``), the marker ``completed`` once every call is, and ``summary.json`` (aggregates and identifiers only).
A run cut short stays ``started`` and resumes on the same commit, replaying finished calls from the cache at $0. The
marker's times come from ``execute``'s clock.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Protocol, TypeGuard

from tariff_compiler import paths, viewer
from tariff_compiler.llm.client import KeyNotFound, OpenRouterClient, PaidCallsDisabled
from tariff_compiler.runs import records
from tariff_compiler.runs.preflight import (ORACLE_REFUSED, RunRefused, check_dev, check_test, is_oracle,
                                            load_documents, refuse_test_run, require_pinned, target_refusals,
                                            targets_test)

MARKER = "run_marker.json"
SUMMARY = "summary.json"
WATCHED = ("src", "prereg", "bench-v0", "pyproject.toml", "uv.lock")  # a run's results depend on these, as committed
GIT_TIMEOUT_S = 30

Validator = Callable[[dict[str, Any], Path, str], list[str]]  # (plan, root, split sha256) -> problem codes
Pins = Mapping[str, str | int]  # identifiers and parameters a run adds to its marker
Status = Literal["started", "completed"]


class Inputs(Protocol):
    """What a run reads: its plan, the bench it is checked against, the documents, the client, the tree."""

    # The plan's JSON as read: the marker's plan_sha256 is the hash of exactly this, and the run's own validator and
    # check_dev read it; the lifecycle itself reads only its instances' labels and documents. A run parses the rest.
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
class Resume:
    """What a resumed run carries over from its ``started`` marker."""

    started_at: str
    resumes: int  # resumes before this one
    marker: Mapping[str, Any] = field(default_factory=dict)  # the marker as read, for the run's own parameters


@dataclass(frozen=True)
class Opened:
    """A run that passed its preflight: where it writes, the commit and plan it runs, the marker a resume continues."""

    out: Path
    commit: str
    plan_sha256: str
    previous: Resume | None


@dataclass(frozen=True)
class Summary:
    """A run's ``summary.json`` (aggregates and identifiers only), and whether every call finished, which turns the
    marker ``completed``. ``of`` takes that from the summary's own ``complete``, so the file and the marker agree."""

    complete: bool
    body: Mapping[str, Any]

    @classmethod
    def of(cls, body: Mapping[str, Any]) -> Summary:
        return cls(bool(body["complete"]), body)


@dataclass(frozen=True)
class Calls[J]:
    """The calls of a run, built once its documents have loaded: its jobs (of the run's own type) and their sender."""

    experiment: str  # the ledger sub-budget every call is charged to
    slice_usd: float | None  # the run's own cap within it; None: the sub-budget's headroom alone
    jobs: Sequence[J]
    worst_usd: float  # summed worst case of every job, with the real prompts
    send: Callable[[J], records.Record]  # one job -> its record; runs on a worker thread
    record_name: Callable[[records.Record], str]  # the record's file name under calls/<label>/
    summarize: Callable[[list[records.Record]], Summary]
    marker_head: Pins = field(default_factory=dict)  # pinned identifiers, after plan_sha256
    marker_tail: Pins = field(default_factory=dict)  # the run's own parameters, after the worst case
    reserve_usd: float = 0.0  # kept out of the sub-budget's headroom for a later run: this run may not spend into it
    preflight_usd: float | None = None  # the run's sized $: the preflight checks the smaller of it and worst_usd


@dataclass(frozen=True)
class RunMarker:
    """``<run dir>/run_marker.json`` as this run writes it: ``started`` before the first call, ``completed`` (with
    ``completed_at``) once every call is. ``to_json`` gives its keys in the file's order."""

    commit: str
    plan_sha256: str
    head: Pins
    started_at: str
    resumes: int
    preflight_worst_case_usd: float
    tail: Pins
    status: Status = "started"
    completed_at: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {"status": self.status, "commit": self.commit, "plan_sha256": self.plan_sha256, **self.head,
                "started_at": self.started_at, "resumes": self.resumes,
                "preflight_worst_case_usd": self.preflight_worst_case_usd, **self.tail,
                **({} if self.completed_at is None else {"completed_at": self.completed_at})}


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def git_commit(root: Path | None = None) -> tuple[str, bool]:
    """(HEAD commit, whether anything under ``WATCHED`` differs from it, untracked files included) of the repository
    at ``root`` (the project's, by default): what ``Inputs.commit`` gives a real run. Each git call is cut off after
    ``GIT_TIMEOUT_S`` (a hung credential helper or fsmonitor hook): ``RunRefused("git_unavailable")``."""
    root = paths.ROOT if root is None else root
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True,
                              timeout=GIT_TIMEOUT_S).stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain", "--", *WATCHED], cwd=root, capture_output=True, text=True,
                            check=True, timeout=GIT_TIMEOUT_S).stdout
    except (subprocess.TimeoutExpired, OSError):
        raise RunRefused("git_unavailable") from None
    return head, bool(st.strip())


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def plan_pins(plan: dict[str, Any]) -> dict[str, str]:
    """The prompt and split sha256 a plan pins, for a marker that records them."""
    return {"prompt_sha256": plan["prompt"]["sha256"], "split_sha256": plan["split_sha256"]}


def read_marker(out: Path) -> dict[str, Any] | None:
    """``<run dir>/run_marker.json`` as written, or None if that run never started."""
    path = out / MARKER
    return json.loads(path.read_text()) if path.exists() else None


def completed(marker: Mapping[str, Any] | None) -> TypeGuard[Mapping[str, Any]]:
    """Whether a marker read back says its run completed: the precondition of a run's scoring and of a run that
    builds on it."""
    return marker is not None and marker.get("status") == "completed"


def _marker(out: Path, commit: str, plan_sha: str, resume: bool) -> Resume | None:
    """The refusals the run's marker on disk gives, read where its JSON is read, or what a resume carries over."""
    m = read_marker(out)
    if m is not None:
        if completed(m):
            raise RunRefused("already_run", {"commit": m.get("commit"), "completed_at": m.get("completed_at")})
        if not resume:
            raise RunRefused("already_started", {"commit": m.get("commit"), "started_at": m.get("started_at")})
        if (m.get("commit"), m.get("plan_sha256")) != (commit, plan_sha):
            raise RunRefused("resume_mismatch", {"marker_commit": m.get("commit"), "commit": commit})
        return Resume(m["started_at"], m.get("resumes", 0), m)
    if resume:
        raise RunRefused("nothing_to_resume")
    return None


def open_run(inputs: Inputs, out: Path, validate: Validator, *, resume: bool,
             dirty_detail: list[str] | None = None, env: Mapping[str, str] | None = None,
             oracle: bool = False) -> Opened:
    """The preflight refusals, up to the run marker. First, ``oracle_not_a_system``: an oracle plan is refused unless
    ``oracle`` (only the oracle diagnostic's runner passes it), and on the test split even then. ``dirty_detail``:
    what an ``uncommitted_changes`` refusal names. ``env``: the environment a test-split plan is checked against
    (None: empty, so such a plan is refused)."""
    plan = inputs.plan
    test = targets_test(plan)
    if is_oracle(plan) and (not oracle or test):
        raise RunRefused(ORACLE_REFUSED)
    if test and (reasons := target_refusals(env or {}, inputs.root)):
        raise refuse_test_run(reasons)
    require_pinned(inputs.root, inputs.bench_sha256)
    if problems := validate(plan, inputs.root, inputs.split["sha256"]):
        raise RunRefused("plan_invalid", problems)
    if test:
        if bad := check_test(plan, inputs.split, inputs.index):
            raise RunRefused("non_test_instance", bad)
    elif bad := check_dev(plan, inputs.split, inputs.index):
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


def room_usd(client: OpenRouterClient, experiment: str, slice_usd: float | None, reserve_usd: float = 0.0) -> float:
    """What a run may still spend: the sub-budget's headroom in the ledger less ``reserve_usd``, and at most
    ``slice_usd`` (None: no slice). A run that shrinks itself to fit uses the same number the refusal does."""
    budget = client.ledger.budgets().get(experiment, 0.0)
    t = client.ledger.totals(experiment)
    room = budget - t.committed_usd - t.held_usd - reserve_usd
    return room if slice_usd is None else min(slice_usd, room)


def _headroom[J](client: OpenRouterClient, calls: Calls[J]) -> None:
    room = room_usd(client, calls.experiment, calls.slice_usd, calls.reserve_usd)
    reserve = {"reserve_usd": calls.reserve_usd} if calls.reserve_usd else {}
    if calls.preflight_usd is not None:
        if min(calls.preflight_usd, calls.worst_usd) > room:
            raise RunRefused("sized_cost_over_headroom", {"sized_usd": round(calls.preflight_usd, 6),
                                                          "worst_case_usd": round(calls.worst_usd, 6),
                                                          "headroom_usd": round(room, 6)} | reserve)
        return
    reason = "worst_case_over_sub_budget_headroom" if calls.slice_usd is None else "worst_case_over_headroom"
    if calls.worst_usd > room:
        raise RunRefused(reason, {"worst_case_usd": round(calls.worst_usd, 6),
                                  "headroom_usd": round(room, 6)} | reserve)


def _write_marker(out: Path, marker: RunMarker) -> None:
    (out / MARKER).write_text(json.dumps(marker.to_json(), indent=2) + "\n")


def _start[J](opened: Opened, calls: Calls[J], now: Callable[[], str]) -> RunMarker:
    opened.out.mkdir(parents=True, exist_ok=True)
    prev = opened.previous
    marker = RunMarker(opened.commit, opened.plan_sha256, calls.marker_head,
                       now() if prev is None else prev.started_at, 0 if prev is None else prev.resumes + 1,
                       round(calls.worst_usd, 6), calls.marker_tail)
    _write_marker(opened.out, marker)
    return marker


def _finish[J](out: Path, marker: RunMarker, recs: list[records.Record], calls: Calls[J],
               now: Callable[[], str]) -> dict[str, Any]:
    records.write(out, recs, calls.record_name)
    summary = calls.summarize(recs)
    if summary.complete:
        marker = replace(marker, status="completed", completed_at=now())
    _write_marker(out, marker)
    (out / SUMMARY).write_text(json.dumps({**summary.body, "commit": marker.commit, "plan_sha256": marker.plan_sha256},
                                          indent=2) + "\n")
    return {**summary.body, "marker": marker.to_json()}


def execute[J](inputs: Inputs, opened: Opened, build: Callable[[dict[str, list[str]]], Calls[J]], *,
               workers: int, now: Callable[[], str] | None = None) -> dict[str, Any]:
    """The run after its preflight: ``build`` turns the loaded documents into the run's calls. ``now`` is the clock
    the marker's times are read from (the wall clock, ISO seconds in UTC, by default)."""
    clock = now or _now
    docs = load_documents(inputs.plan, inputs.load_pages)  # before the switch: a $0 invocation checks every document
    _transport(inputs.client)
    calls = build(docs)
    _headroom(inputs.client, calls)
    marker = _start(opened, calls, clock)
    with ThreadPoolExecutor(max(1, workers)) as ex:
        recs = list(ex.map(calls.send, calls.jobs))
    return _finish(opened.out, marker, recs, calls, clock)

