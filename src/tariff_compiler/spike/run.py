"""P0.5 runner: executes ``prereg/p05-plan.json`` exactly once (spec §19.2 P0.5, hillclimb v6 §2.1-2.2).

Order of checks, each a refusal (``SpikeRefused`` with a reason code; IDs only, never content) before anything
is sent:
0. the bytes the split and instance table were read from have the sha256 pinned in ``prereg/hashes.json``
   (``bench_unpinned``), so the dev check below cannot run on an edited file whose own ``sha256`` field is stale;
1. the plan is valid (``validate_plan``): settings the provider accepts for every model, probe reasoning equal to
   the spike's, prompt file present with the pinned sha256, worst case consistent and within the sub-budget;
2. every instance is dev (``check_dev``): its label and utility are dev in ``split.json`` and every utility citing
   its document is dev. This runs before any document is loaded or any prompt is built;
3. the tree is committed (no change under src/, prereg/, bench-v0/, pyproject.toml, uv.lock; git bounded at 30 s);
4. the run marker (``runs/p05/run_marker.json``, holding the commit hash) is absent; a ``completed`` marker always
   refuses; a ``started`` marker (outage, crash) refuses unless ``resume`` and the commit and plan hash match;
5. every plan document loads with text (``document_unavailable``: an extraction error or no text is never sent as an
   empty document);
6. the paid switch and key are available (``client.transport``);
7. the summed worst case of every planned call, with the real prompts, fits the spike sub-budget's headroom.
Then the marker is written and every call goes through the guard (experiment ``spike``) and the cache, so a
resumed run replays finished calls for $0. Each call's record (reply text included) goes to the git-ignored
``runs/p05/calls/``; ``runs/p05/summary.json`` and the marker hold aggregates and identifiers only.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import paths, viewer
from tariff_compiler.bench import plan as plan_mod
from tariff_compiler.data.extract import instruction_hits
from tariff_compiler.llm.client import (
    CallFailed,
    KeyNotFound,
    OpenRouterClient,
    PaidCallsDisabled,
    disables_reasoning,
    estimate_prompt_tokens,
)
from tariff_compiler.llm.ledger import BudgetRefused
from tariff_compiler.llm.models import ModelNotAllowed, price_for
from tariff_compiler.spike import prompt as prompt_mod
from tariff_compiler.spike.parse import parse

EXPERIMENT = "spike"
P05_DIR = paths.ROOT / "runs" / "p05"
MARKER = "run_marker.json"
SUMMARY = "summary.json"
CALLS_DIR = "calls"  # git-ignored: one JSON per call, reply text included
WATCHED = ("src", "prereg", "bench-v0", "pyproject.toml", "uv.lock")
BENCH_FILES = ("bench-v0/split.json", "bench-v0/instances.jsonl")  # keys of prereg/hashes.json "artifacts"
HASHES = "prereg/hashes.json"
GIT_TIMEOUT_S = 30


class SpikeRefused(RuntimeError):
    def __init__(self, reason: str, detail: Any = None) -> None:
        super().__init__(f"spike run refused: {reason}" + (f" {json.dumps(detail, default=str)}" if detail else ""))
        self.reason = reason
        self.detail = detail


class DocumentUnavailable(Exception):
    """A document loader's refusal: ``cause`` is a fixed code (``not_in_manifest``, ``extract_error``, ``no_text``)."""

    def __init__(self, cause: str) -> None:
        super().__init__(cause)
        self.cause = cause


@dataclass
class Bench:
    split: dict[str, Any]
    rows: list[dict[str, Any]]
    index: viewer.Index
    sha256: dict[str, str]  # BENCH_FILES -> sha256 of the bytes ``split`` and ``rows`` were parsed from


def load_bench(root: Path) -> Bench:
    """The split and instance table, each parsed from the very bytes whose sha256 it reports."""
    raw = {f: (root / f).read_bytes() for f in BENCH_FILES}
    sp = json.loads(raw[BENCH_FILES[0]])
    rows = [json.loads(line) for line in raw[BENCH_FILES[1]].decode().splitlines() if line.strip()]
    return Bench(sp, rows, viewer.Index.build(sp, rows), {f: hashlib.sha256(b).hexdigest() for f, b in raw.items()})


def bench_unpinned(root: Path, sha256: dict[str, str]) -> list[str]:
    """BENCH_FILES whose loaded bytes differ from (or are missing in) ``prereg/hashes.json`` artifacts."""
    pinned = json.loads((root / HASHES).read_text()).get("artifacts", {})
    return [f for f in BENCH_FILES if not pinned.get(f) or sha256.get(f) != pinned[f]]


def load_documents(plan: dict[str, Any], load_pages: Callable[[str], list[str]]) -> dict[str, list[str]]:
    """Page texts of every plan document, or ``SpikeRefused("document_unavailable", [{label, cause}])``. Call only
    after ``check_dev`` passed."""
    docs: dict[str, list[str]] = {}
    bad: list[dict[str, str]] = []
    for inst in plan["instances"]:
        sha = inst["doc_sha256"]
        try:
            pages = docs[sha] if sha in docs else load_pages(sha)
        except DocumentUnavailable as e:
            bad.append({"label": inst["label"], "cause": e.cause})
            continue
        if not any(p.strip() for p in pages):
            bad.append({"label": inst["label"], "cause": "no_text"})
            continue
        docs[sha] = pages
    if bad:
        raise SpikeRefused("document_unavailable", bad)
    return docs


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def model_settings(plan: dict[str, Any], model: str) -> dict[str, Any]:
    """The plan's request settings for ``model``. prereg-v0's plan had one top-level ``reasoning`` / ``max_tokens``
    for every model; it is read the same way so that its GLM setting is reported, not skipped."""
    if "models" in plan:
        return plan["models"].get(model) or {}
    return {"reasoning": plan.get("reasoning"), "max_tokens": plan.get("max_tokens")}


def validate_plan(plan: dict[str, Any], root: Path, split_sha256: str) -> list[str]:
    problems: list[str] = []
    if plan.get("experiment") != EXPERIMENT:
        problems.append(f"experiment:{plan.get('experiment')}")
    if plan.get("split_sha256") != split_sha256:
        problems.append("split_sha256_mismatch")
    models = sorted({c["model"] for c in plan.get("calls_per_instance", [])} | {p["model"] for p in plan.get("probes", [])})
    for m in models:
        try:
            price = price_for(m)
        except ModelNotAllowed:
            problems.append(f"model_not_allowed:{m}")
            continue
        s = model_settings(plan, m)
        if not isinstance(s.get("max_tokens"), int) or s["max_tokens"] <= 0:
            problems.append(f"no_max_tokens:{m}")
        if price.reasoning_mandatory and (s.get("reasoning") is None or disables_reasoning(s.get("reasoning"))):
            problems.append(f"reasoning_disabled_on_mandatory:{m}")
    for p in plan.get("probes", []):
        if p.get("reasoning") != model_settings(plan, p["model"]).get("reasoning"):
            problems.append(f"probe_reasoning_differs:{p['model']}")
    pr = plan.get("prompt") or {}
    if not pr.get("path") or not (root / pr["path"]).is_file():
        problems.append("prompt_missing")
    elif prompt_mod.sha256(root / pr["path"]) != pr.get("sha256"):
        problems.append("prompt_sha256_mismatch")
    else:
        tmpl = prompt_mod.load_template(root / pr["path"])
        desc = {"utility": "x" * 80, "eiaid": 999999, "sector": "Commercial", "schedule": "x" * 120}
        if prompt_mod.overhead_tokens(tmpl, 100, desc) > pr.get("overhead_tokens_est", 0):
            problems.append("prompt_overhead_over_estimate")
    wc = plan.get("worst_case_usd") or {}
    if abs(plan_mod.worst_case_usd(plan.get("instances", [])).get("total", 0) - wc.get("total", -1)) > 1e-6:
        problems.append("worst_case_mismatch")
    if wc.get("total", 0) > plan.get("sub_budget_usd", 0):
        problems.append("worst_case_over_sub_budget")
    return problems


def check_dev(plan: dict[str, Any], split: dict[str, Any], index: viewer.Index) -> list[dict[str, str]]:
    """Instances that may not be sent (hillclimb §2.1 rule 6): (label, reason) for each, IDs only."""
    bad = []
    for inst in plan["instances"]:
        label, u, doc = inst["label"], str(inst["eiaid"]), inst["doc_sha256"]
        if split["instances"].get(label) != "dev":
            reason = "label_not_dev"
        elif index.eiaid_of_label.get(label) != u:
            reason = "label_utility_mismatch"
        elif index.non_dev([u]):
            reason = "utility_not_dev"
        elif not index.eiaids_of_doc.get(doc):
            reason = "unknown_doc"
        elif index.non_dev(index.eiaids_of_doc[doc]):
            reason = "doc_cited_by_non_dev_utility"
        else:
            continue
        bad.append({"label": label, "reason": reason})
    return bad


def git_commit(root: Path = paths.ROOT) -> tuple[str, bool]:
    """(HEAD commit, whether anything under ``WATCHED`` differs from it, untracked files included). Each git call is
    cut off after ``GIT_TIMEOUT_S`` (a hung credential helper or fsmonitor hook): ``SpikeRefused("git_unavailable")``."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True,
                              timeout=GIT_TIMEOUT_S).stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain", "--", *WATCHED], cwd=root, capture_output=True, text=True,
                            check=True, timeout=GIT_TIMEOUT_S).stdout
    except (subprocess.TimeoutExpired, OSError):
        raise SpikeRefused("git_unavailable") from None
    return head, bool(st.strip())


@dataclass
class SpikeDeps:
    plan: dict[str, Any]
    split: dict[str, Any]
    index: viewer.Index
    descriptor_of: Callable[[str], dict[str, Any]]  # label -> utility, eiaid, sector, schedule
    load_pages: Callable[[str], list[str]]  # doc sha256 -> page texts or DocumentUnavailable (only after check_dev)
    client: OpenRouterClient
    bench_sha256: dict[str, str]  # Bench.sha256 of the files ``split`` and ``index`` were built from
    commit: Callable[[], tuple[str, bool]] = git_commit
    out_dir: Path = P05_DIR
    root: Path = paths.ROOT


def call_name(call: dict[str, Any]) -> str:
    return f"{call['model'].split('/')[0]}-{call['arm']}-s{call['sample_index']}"


def _finish_reason(raw: dict[str, Any]) -> str | None:
    try:
        return raw["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        return None


def run_spike(deps: SpikeDeps, *, resume: bool = False, workers: int = 4) -> dict[str, Any]:
    plan, out = deps.plan, Path(deps.out_dir)
    if stale := bench_unpinned(deps.root, deps.bench_sha256):
        raise SpikeRefused("bench_unpinned", stale)
    if problems := validate_plan(plan, deps.root, deps.split["sha256"]):
        raise SpikeRefused("plan_invalid", problems)
    if bad := check_dev(plan, deps.split, deps.index):
        raise SpikeRefused("non_dev_instance", bad)
    commit, dirty = deps.commit()
    if dirty:
        raise SpikeRefused("uncommitted_changes", list(WATCHED))
    plan_sha = sha256_json(plan)
    marker_path = out / MARKER
    if marker_path.exists():
        m = json.loads(marker_path.read_text())
        if m.get("status") == "completed":
            raise SpikeRefused("already_run", {"commit": m.get("commit"), "completed_at": m.get("completed_at")})
        if not resume:
            raise SpikeRefused("already_started", {"commit": m.get("commit"), "started_at": m.get("started_at")})
        if (m.get("commit"), m.get("plan_sha256")) != (commit, plan_sha):
            raise SpikeRefused("resume_mismatch", {"marker_commit": m.get("commit"), "commit": commit})
    elif resume:
        raise SpikeRefused("nothing_to_resume")
    docs = load_documents(plan, deps.load_pages)  # before the switch, so a $0 invocation checks every document
    try:
        deps.client.transport  # noqa: B018 -- the switch and key are checked before the marker or any prompt
    except PaidCallsDisabled:
        raise SpikeRefused("paid_calls_disabled") from None
    except KeyNotFound:
        raise SpikeRefused("key_not_found") from None

    template = prompt_mod.load_template(deps.root / plan["prompt"]["path"])
    jobs: list[tuple[dict[str, Any], dict[str, Any], list[dict[str, str]]]] = []
    hits_total = 0
    for inst in plan["instances"]:
        desc = deps.descriptor_of(inst["label"])
        pages = docs[inst["doc_sha256"]]
        hits = [[p + 1, name] for p, name in instruction_hits(pages)]  # data, never obeyed (R6); IDs + pattern only
        hits_total += len(hits)
        deps.client.spans.write("prompt_instruction_hits", experiment=EXPERIMENT, label=inst["label"],
                                doc_sha256=inst["doc_sha256"], hits=hits)
        for call in plan["calls_per_instance"]:
            if call["arm"] == "open_book":
                msgs = prompt_mod.build_messages(template, "open_book", desc, pages)
            else:
                msgs = prompt_mod.build_messages(template, "closed_book", desc)
            jobs.append((inst, call, msgs))

    worst = sum(price_for(c["model"]).worst_case_usd(estimate_prompt_tokens(msgs), model_settings(plan, c["model"])["max_tokens"])
                for _, c, msgs in jobs)
    budget = deps.client.ledger.budgets().get(EXPERIMENT, 0.0)
    t = deps.client.ledger.totals(EXPERIMENT)
    headroom = budget - t.committed_usd - t.held_usd
    if worst > headroom:
        raise SpikeRefused("worst_case_over_sub_budget_headroom", {"worst_case_usd": round(worst, 6), "headroom_usd": round(headroom, 6)})

    out.mkdir(parents=True, exist_ok=True)
    marker = {"status": "started", "commit": commit, "plan_sha256": plan_sha, "prompt_sha256": plan["prompt"]["sha256"],
              "split_sha256": plan["split_sha256"], "started_at": _now(), "resumes": 0, "preflight_worst_case_usd": round(worst, 6)}
    if resume:
        prev = json.loads(marker_path.read_text())
        marker |= {"started_at": prev["started_at"], "resumes": prev.get("resumes", 0) + 1}
    marker_path.write_text(json.dumps(marker, indent=2) + "\n")

    stop = threading.Event()
    calls_dir = out / CALLS_DIR

    def one(job: tuple[dict[str, Any], dict[str, Any], list[dict[str, str]]]) -> dict[str, Any]:
        inst, call, msgs = job
        rec: dict[str, Any] = {"label": inst["label"], "eiaid": inst["eiaid"], "doc_sha256": inst["doc_sha256"],
                               "complexity": inst["complexity"], **{k: call[k] for k in ("model", "arm", "sample_index", "temperature")}}
        if stop.is_set():
            return rec | {"status": "not_sent", "error": "run_stopped"}
        s = model_settings(plan, call["model"])
        try:
            r = deps.client.chat(experiment=EXPERIMENT, model=call["model"], messages=msgs, max_tokens=s["max_tokens"],
                                 temperature=call["temperature"], sample_index=call["sample_index"], reasoning=s["reasoning"])
        except BudgetRefused as e:  # includes PaidWorkStopped: nothing more is sent
            stop.set()
            return rec | {"status": "refused", "error": type(e).__name__}
        except (CallFailed, PaidCallsDisabled, KeyNotFound) as e:
            return rec | {"status": "failed", "error": str(e)[:300]}
        finish = _finish_reason(r.raw)
        usage = r.raw.get("usage") or {}
        rec |= {"status": "ok", "cache_key": r.cache_key, "cached": r.cached, "finish_reason": finish,
                "prompt_tokens": r.prompt_tokens, "prompt_tokens_est": r.prompt_tokens_est,
                "completion_tokens": r.completion_tokens,
                "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                "charged_usd": r.charged_usd, "served_by": r.raw.get("provider"),
                "parse_reason": parse(r.content, finish).reason, "content": r.content}
        return rec

    with ThreadPoolExecutor(max(1, workers)) as ex:
        records = list(ex.map(one, jobs))
    calls_dir.mkdir(parents=True, exist_ok=True)
    for rec in records:
        d = calls_dir / rec["label"]
        d.mkdir(exist_ok=True)
        (d / f"{call_name(rec)}.json").write_text(json.dumps(rec, indent=2) + "\n")

    summary = summarize_run(records, hits_total)
    marker |= {"status": "completed" if summary["complete"] else "started"} | (
        {"completed_at": _now()} if summary["complete"] else {})
    marker_path.write_text(json.dumps(marker, indent=2) + "\n")
    (out / SUMMARY).write_text(json.dumps(summary | {"commit": commit, "plan_sha256": plan_sha}, indent=2) + "\n")
    return summary | {"marker": marker}


def summarize_run(records: list[dict[str, Any]], instruction_hits_total: int = 0, lock: Any = None) -> dict[str, Any]:
    """Aggregates; failed calls are listed by ID for tune utilities only while the dev-holdout lock is on."""
    from tariff_compiler import holdout

    lock = lock or holdout.load()
    failed, withheld = lock.tune_only([r for r in records if r["status"] in ("failed", "refused")], lambda r: r.get("eiaid"))
    by: dict[str, Counter] = {}
    for r in records:
        c = by.setdefault(call_name(r), Counter())
        c[r["status"]] += 1
        if r["status"] == "ok":
            c[f"parse:{r['parse_reason']}"] += 1
            c["finish:" + str(r.get("finish_reason"))] += 1
    tokens: dict[str, dict[str, float]] = {}
    for r in records:
        if r["status"] == "ok":
            t = tokens.setdefault(r["model"], dict.fromkeys(("calls", "cached", "prompt_tokens", "completion_tokens",
                                                             "reasoning_tokens", "charged_usd", "prompt_tokens_over_estimate"), 0))
            t["calls"] += 1
            t["cached"] += int(r["cached"])
            t["prompt_tokens"] += r["prompt_tokens"]
            t["completion_tokens"] += r["completion_tokens"]
            t["reasoning_tokens"] += r.get("reasoning_tokens") or 0
            t["charged_usd"] = round(t["charged_usd"] + r["charged_usd"], 9)
            # Q16: the estimator (bytes/2 + 16 per message) must bound the real prompt tokens on tariff text
            t["prompt_tokens_over_estimate"] += int(not r["cached"] and r["prompt_tokens"] > r["prompt_tokens_est"])
    return {
        "calls": len(records),
        "ok": sum(r["status"] == "ok" for r in records),
        "failed": sum(r["status"] == "failed" for r in records),
        "refused": sum(r["status"] == "refused" for r in records),
        "not_sent": sum(r["status"] == "not_sent" for r in records),
        "complete": all(r["status"] == "ok" for r in records),
        "by_call": {k: dict(sorted(v.items())) for k, v in sorted(by.items())},
        "by_model": dict(sorted(tokens.items())),
        "failed_calls": [{k: r[k] for k in ("label", "model", "arm", "sample_index", "error")} for r in failed],
        "failed_calls_holdout_withheld": withheld,
        "instruction_hits": instruction_hits_total,
    }
