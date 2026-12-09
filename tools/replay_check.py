#!/usr/bin/env python3
"""Replay check: every $0 command that produces a committed result, re-run on a scratch copy.

It drives only the frozen CLI command names (``python -m tariff_compiler.cli <name>``), so a refactor of ``src/``
cannot change the checker. It:

1. builds a scratch root: the tracked files of the working tree, plus copies of the git-ignored inputs the commands
   read (the response cache, ``runs/**/calls/``, every run's scored rows ``runs/*/items.jsonl``, the extracted
   pages, load panels and EIA-861 table); ``data/raw`` is linked read-only in spirit (nothing here fetches). No ``.env``, no ledger: ``UTC_ROOT`` points at the scratch root
   and ``UTC_ALLOW_PAID`` / ``OPENROUTER_API_KEY`` are removed from the environment;
2. runs each command there, so outputs land under the scratch root, never in ``runs/`` or ``docs/``;
3. compares each output, as canonical JSON (or text) after removing the fields in ``tools/volatile_fields.json``, with
   the committed file of the same path; and, for JSON, the bytes as written (indent, key order, escaping, number
   spelling, final newline) with the value of every volatile field replaced by a placeholder (``mask_raw``), so a
   changed writer format is a mismatch even when the canonical content is equal;
4. compares the git-ignored per-item rows that the scoring commands rewrite (``ITEM_OUTPUTS``) byte for byte with the
   ones in the working tree; only the count of differing lines is reported, never a path or value (no single item is
   shown; holdout lock);
5. runs ``utc replay-keys``, which only emits, per run and record, the saved and the re-derived cache keys; this script
   counts them (``count_keys``: a saved key with no derived key is ``not_rederived``, never equal) and requires 0
   ``differ``, 0 ``not_rederived`` and no run refused by the dev check; it re-hashes every response-cache row's stored
   request material with its own copy of the key function (``request_key``) and requires the row's key; and the
   cache's key count and the number of saved keys must equal ``tools/replay_expected.json``.

Output is counts only (file paths of committed results are named on a mismatch; values never). Exit 0 only if every
command succeeded, every comparison matched, and there are 0 cache-key mismatches.

    uv run python tools/replay_check.py [--scratch DIR] [--keep] [--only NAME,...] [--explain]

``--explain`` prints the dotted paths that differ (list indices kept, keys that look like IDs masked), never values.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / "tools"
VOLATILE = TOOLS / "volatile_fields.json"
EXPECTED = TOOLS / "replay_expected.json"

# (frozen CLI name, extra args, committed outputs it rewrites). Order matters: m4-traces reads m4-dev-score's items.
COMMANDS: list[tuple[str, list[str], list[str]]] = [
    ("ir-schema", ["--write"], ["docs/ir/rate-program-v0.schema.json"]),
    ("plan-spike", [], ["prereg/p05-plan.json"]),
    ("plan-dev-run", [], ["prereg/m3-dev-plan.json"]),
    ("plan-m4", [], ["prereg/m4-dev-plan.json"]),
    ("plan-baselines", [], ["prereg/qwen-dev-plan.json", "prereg/long-dev-plan.json"]),
    ("count-books", [], ["bench-v0/books.json"]),
    ("spike-score", [], ["runs/p06/score.json"]),
    ("go-no-go", [], ["docs/phase0-go-no-go.md"]),
    ("roundtrip", [], ["runs/m3/roundtrip.json"]),
    ("dev-score", [], ["runs/m3-dev/score.json", "docs/m3-dev-results.md"]),
    ("m4-derive-n", [], ["runs/m4-dev/derivation.json"]),
    ("m4-dev-score", [], ["runs/m4-dev/score.json", "docs/m4-dev-results.md"]),
    ("error-breakdown", [], ["runs/dev-diagnosis/error-breakdown.json", "runs/dev-diagnosis/verifier-misses.json"]),
    ("dev-baselines", [], ["runs/dev-baselines/summary.json"]),
    ("dev-reports", [], ["docs/dev-error-breakdown.md", "docs/dev-baselines.md"]),
    ("m4-traces", [], ["runs/m4-dev/traces/repair_fixed.html", "runs/m4-dev/traces/correct_abstain.html",
                       "runs/m4-dev/traces/escalation_fake.html"]),
    ("gtp-e5-dry-run", [], ["runs/gtp-e5/dry-run.json"]),
    ("retrieval-recall", [], ["runs/dev-retrieval/recall.json"]),
    ("plan-retrieval", [], ["prereg/retrieval-k3-plan.json", "prereg/retrieval-k5-plan.json",
                            "prereg/retrieval-k10-plan.json"]),
    ("plan-oracle", [], ["prereg/oracle-value-pages-long-glm-plan.json", "prereg/oracle-value-pages-long-deepseek-plan.json",
                         "prereg/oracle-region-long-glm-plan.json", "prereg/oracle-region-long-deepseek-plan.json",
                         "prereg/oracle-value-pages-short-deepseek-plan.json"]),
    ("plan-frontier-probes", [], ["prereg/frontier-probe-plan.json"]),
    ("plan-frontier-representative", [], ["prereg/frontier-rep-bm25-gpt-plan.json", "prereg/frontier-rep-bm25-gemini-plan.json",
                                       "prereg/frontier-rep-oracle-gpt-plan.json", "prereg/frontier-rep-oracle-gemini-plan.json"]),
    ("plan-frontier-subset", [], ["prereg/frontier-bm25-gpt-plan.json", "prereg/frontier-bm25-gemini-plan.json",
                                 "prereg/frontier-oracle-gpt-plan.json"]),
    ("plan-reasoning-probes", [], ["prereg/reasoning-high-probe-plan.json"]),
    ("plan-reasoning-representative", [], ["prereg/reasoning-high-rep-glm-long-plan.json",
                                         "prereg/reasoning-high-rep-deepseek-long-plan.json",
                                         "prereg/reasoning-high-rep-glm-short-plan.json",
                                         "prereg/reasoning-high-rep-deepseek-short-plan.json"]),
    ("plan-reasoning-subset", [], ["prereg/reasoning-high-glm-long-plan.json",
                                 "prereg/reasoning-high-deepseek-long-plan.json",
                                 "prereg/reasoning-high-glm-short-plan.json",
                                 "prereg/reasoning-high-deepseek-short-plan.json"]),
    ("dev-retrieval-report", [], ["docs/dev-retrieval.md"]),
    ("plan-agent-driver", [], ["prereg/agent-driver-plan.json"]),
    ("dev-agent-report", [], ["docs/dev-agent.md"]),
    ("plan-code-mode-smoke", [], ["prereg/code-mode-smoke-plan.json"]),
    ("dev-code-mode-report", [], ["docs/dev-code-mode.md"]),
    ("dev-rehearsal", [], ["runs/dev-rehearsal/summary.json", "docs/dev-rehearsal.md",
                           "docs/dev-rehearsal-cost-quality.svg"]),
    ("dev-scorecard", [], ["runs/dev-scorecard/summary.json", "docs/dev-scorecard.md"]),
    ("dev-oracle-report", [], ["runs/dev-oracle/summary.json", "docs/dev-oracle.md"]),
    ("dev-frontier-report", [], ["runs/dev-frontier/summary.json", "docs/dev-frontier.md"]),
    ("dev-reasoning-report", [], ["runs/dev-reasoning/summary.json", "docs/dev-reasoning.md"]),
    ("dev-long-failures", [], ["runs/dev-long-failures/summary.json", "docs/dev-long-failures.md"]),
    ("plan-scoped-representative", [], ["prereg/scoped-rep-typed-plan.json", "prereg/scoped-rep-fixed-plan.json", "prereg/scoped-rep-model-plan.json", "prereg/scoped-rep-control-plan.json"]),
    ("plan-scoped-subset", [], ["prereg/scoped-typed-short-plan.json", "prereg/scoped-fixed-short-plan.json", "prereg/scoped-model-short-plan.json", "prereg/scoped-control-short-plan.json", "prereg/scoped-typed-long-plan.json", "prereg/scoped-fixed-long-plan.json", "prereg/scoped-model-long-plan.json", "prereg/scoped-control-long-plan.json"]),
    ("plan-scoped-holdout", [], ["prereg/scoped-holdout-plan.json"]),
    ("dev-scoped-report", [], ["runs/dev-scoped/summary.json", "docs/dev-scoped.md"]),
    ("plan-spec-representative", [], ["prereg/energy-spec-rep-plan.json"]),
    ("plan-spec-stage1", [], ["prereg/energy-spec-stage1-plan.json"]),
    ("dev-spec-report", [], ["runs/dev-spec/summary.json", "docs/dev-spec.md"]),
    ("inspect-audit", [], []),  # its appended audit line compared with the last committed one
]
# Not re-run: ``sensitivity``. Each run of the label sensitivity test is an event counted in
# prereg/order-of-events.md, so a gate must not repeat it; its committed outputs are pinned by tests/test_prereg.py
# (bench-v0/sensitivity.json) or read as inputs here (runs/p06/sensitivity-dev.json, so spike-score does not re-run it).
# The plan commands refuse to overwrite a committed plan with different content: their exit code is the check, and the
# compared file is the scratch copy. The removal below makes them write it afresh, so the comparison means something.
REWRITE_FRESH = {"prereg/energy-spec-stage1-plan.json",
                 "prereg/energy-spec-rep-plan.json",
                 "prereg/scoped-holdout-plan.json",
                 "prereg/scoped-typed-short-plan.json", "prereg/scoped-fixed-short-plan.json", "prereg/scoped-model-short-plan.json", "prereg/scoped-control-short-plan.json", "prereg/scoped-typed-long-plan.json", "prereg/scoped-fixed-long-plan.json", "prereg/scoped-model-long-plan.json", "prereg/scoped-control-long-plan.json",
                 "prereg/scoped-rep-typed-plan.json", "prereg/scoped-rep-fixed-plan.json", "prereg/scoped-rep-model-plan.json", "prereg/scoped-rep-control-plan.json",
                 "prereg/reasoning-high-glm-long-plan.json", "prereg/reasoning-high-deepseek-long-plan.json", "prereg/reasoning-high-glm-short-plan.json", "prereg/reasoning-high-deepseek-short-plan.json",
                 "prereg/reasoning-high-rep-glm-long-plan.json", "prereg/reasoning-high-rep-deepseek-long-plan.json", "prereg/reasoning-high-rep-glm-short-plan.json", "prereg/reasoning-high-rep-deepseek-short-plan.json",
                 "prereg/frontier-bm25-gpt-plan.json", "prereg/frontier-bm25-gemini-plan.json",
                 "prereg/frontier-oracle-gpt-plan.json",
                 "prereg/frontier-rep-bm25-gpt-plan.json", "prereg/frontier-rep-bm25-gemini-plan.json",
                 "prereg/frontier-rep-oracle-gpt-plan.json", "prereg/frontier-rep-oracle-gemini-plan.json",
                 "prereg/p05-plan.json", "prereg/m3-dev-plan.json", "prereg/m4-dev-plan.json", "bench-v0/books.json",
                 "docs/ir/rate-program-v0.schema.json", "prereg/qwen-dev-plan.json", "prereg/long-dev-plan.json",
                 "prereg/retrieval-k3-plan.json", "prereg/retrieval-k5-plan.json", "prereg/retrieval-k10-plan.json",
                 "prereg/agent-driver-plan.json", "prereg/code-mode-smoke-plan.json",
                 "prereg/oracle-value-pages-long-glm-plan.json", "prereg/oracle-value-pages-long-deepseek-plan.json",
                 "prereg/oracle-region-long-glm-plan.json", "prereg/oracle-region-long-deepseek-plan.json",
                 "prereg/oracle-value-pages-short-deepseek-plan.json", "prereg/frontier-probe-plan.json",
                 "prereg/reasoning-high-probe-plan.json"}

# git-ignored per-item rows each scoring command rewrites, compared byte for byte with the working tree's copy (counts only)
ITEM_OUTPUTS = {"spike-score": ["runs/p06/items.jsonl"], "dev-score": ["runs/m3-dev/items.jsonl"],
                "m4-dev-score": ["runs/m4-dev/items.jsonl"], "error-breakdown": ["runs/dev-diagnosis/items.jsonl"]}

IGNORED_INPUTS = ["data/cache/responses.sqlite", "data/cache/sandbox.sqlite", "data/work/pages", "data/work/panels",
                  "data/work/eia861_prices.json", "data/spans"]
LINKED_INPUTS = ["data/raw"]
ITEM_ROWS = "runs/*/items.jsonl"


def _tracked(repo: Path) -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=repo, capture_output=True, check=True, timeout=60).stdout
    return [p for p in out.decode().split("\0") if p]


def build_scratch(repo: Path, scratch: Path) -> None:
    for rel in _tracked(repo):
        src = repo / rel
        if not src.is_file():  # deleted in the working tree
            continue
        dst = scratch / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    for calls in sorted(repo.glob("runs/**/calls")):
        if calls.is_dir():
            shutil.copytree(calls, scratch / calls.relative_to(repo), dirs_exist_ok=True)
    for items in sorted(repo.glob(ITEM_ROWS)):  # the scored rows the rehearsal reads (the scorers above rewrite some)
        (scratch / items.relative_to(repo)).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(items, scratch / items.relative_to(repo))
    for rel in IGNORED_INPUTS:
        src = repo / rel
        if src.is_dir():
            shutil.copytree(src, scratch / rel, dirs_exist_ok=True)
        elif src.is_file():
            (scratch / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, scratch / rel)
    for rel in LINKED_INPUTS:
        if (repo / rel).exists():
            (scratch / rel).parent.mkdir(parents=True, exist_ok=True)
            os.symlink(repo / rel, scratch / rel)
    for rel in REWRITE_FRESH:
        (scratch / rel).unlink(missing_ok=True)


def scratch_env(scratch: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("UTC_ALLOW_PAID", "OPENROUTER_API_KEY")}
    return env | {"UTC_ROOT": str(scratch), "PYTHONDONTWRITEBYTECODE": "1"}


def run_cli(scratch: Path, name: str, args: list[str], timeout: float = 1800) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "tariff_compiler.cli", name, *args], cwd=scratch, env=scratch_env(scratch),
                          capture_output=True, text=True, timeout=timeout)


# --- canonical comparison -----------------------------------------------------------------------------------------------

def _match(pattern: list[str], path: list[str]) -> bool:
    return len(pattern) == len(path) and all(p == "*" or p == k for p, k in zip(pattern, path, strict=True))


def drop_volatile(obj: Any, patterns: list[str], path: list[str] | None = None) -> Any:
    """``obj`` without every node whose dotted path matches a pattern (``*`` = any one key or list index)."""
    path = path or []
    pats = [p.split(".") for p in patterns]
    if isinstance(obj, dict):
        return {k: drop_volatile(v, patterns, [*path, str(k)]) for k, v in obj.items()
                if not any(_match(p, [*path, str(k)]) for p in pats)}
    if isinstance(obj, list):
        return [drop_volatile(v, patterns, [*path, str(i)]) for i, v in enumerate(obj)]
    return obj


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=True)


def scrub_text(text: str, patterns: list[str]) -> str:
    for p in patterns:
        text = re.sub(p, "<volatile>", text)
    return text


def rules_for(volatile: dict[str, Any], kind: str, rel: str) -> list[str]:
    return [p for glob, ps in volatile.get(kind, {}).items() if fnmatch.fnmatch(rel, glob) for p in ps]


_ID = re.compile(r"^[0-9a-f]{16,}$|^\d{3,}$")


def diff_paths(a: Any, b: Any, path: str = "") -> list[str]:
    """Dotted paths where ``a`` and ``b`` differ; keys that look like IDs are masked (no per-item names)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            seg = "<id>" if _ID.match(str(k)) else str(k)
            if k not in a or k not in b:
                out.append(f"{path}.{seg}" + (" (only committed)" if k in a else " (only replay)"))
            else:
                out += diff_paths(a[k], b[k], f"{path}.{seg}")
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [p for i, (x, y) in enumerate(zip(a, b, strict=True)) for p in diff_paths(x, y, f"{path}[{i}]")]
    return [] if canonical(a) == canonical(b) else [path or "<root>"]


_WS = " \t\n\r"
_DECODER = json.JSONDecoder()


def mask_raw(text: str, patterns: list[str]) -> str:
    """The JSON ``text`` exactly as written, with the value of every node whose path matches a pattern replaced by
    ``"<volatile>"``. Whitespace, key order, escapes and number spelling are kept, so two writers that produce equal
    content in a different format give different results."""
    pats = [p.split(".") for p in patterns]
    out: list[str] = []
    i = 0

    def ws() -> None:
        nonlocal i
        j = i
        while i < len(text) and text[i] in _WS:
            i += 1
        out.append(text[j:i])

    def value(path: list[str]) -> None:
        nonlocal i
        ws()
        if path and any(_match(p, path) for p in pats):
            _, i = _DECODER.raw_decode(text, i)
            out.append('"<volatile>"')
            return
        c = text[i]
        if c in "{[":
            close = "}" if c == "{" else "]"
            out.append(c)
            i += 1
            ws()
            n = 0
            while text[i] != close:
                if c == "{":
                    key, end = _DECODER.raw_decode(text, i)
                    out.append(text[i:end])
                    i = end
                    ws()
                    out.append(text[i])  # ':'
                    i += 1
                    value([*path, str(key)])
                else:
                    value([*path, str(n)])
                n += 1
                ws()
                if text[i] == ",":
                    out.append(",")
                    i += 1
                    ws()
            out.append(close)
            i += 1
            return
        _, end = _DECODER.raw_decode(text, i)
        out.append(text[i:end])
        i = end

    value([])
    ws()
    out.append(text[i:])
    return "".join(out)


def compare_file(committed: Path, replayed: Path, rel: str, volatile: dict[str, Any]) -> tuple[bool, list[str]]:
    if not replayed.exists():
        return False, ["<not written>"]
    if not committed.exists():
        return False, ["<no committed file>"]
    if rel.endswith(".json"):
        pats = rules_for(volatile, "json", rel)
        ctext, rtext = committed.read_text(), replayed.read_text()
        a = drop_volatile(json.loads(ctext), pats)
        b = drop_volatile(json.loads(rtext), pats)
        if canonical(a) != canonical(b):
            return False, diff_paths(a, b)
        if mask_raw(ctext, pats) != mask_raw(rtext, pats):
            return False, ["<format: bytes as written differ>"]
        return True, []
    pats = rules_for(volatile, "text", rel)
    a, b = scrub_text(committed.read_text(), pats), scrub_text(replayed.read_text(), pats)
    if a == b:
        return True, []
    al, bl = a.splitlines(), b.splitlines()
    return False, [f"line {i + 1}" for i in range(max(len(al), len(bl)))
                   if (al[i] if i < len(al) else None) != (bl[i] if i < len(bl) else None)]


def last_audit(log: Path) -> dict[str, Any] | None:
    lines = [json.loads(x) for x in log.read_text().splitlines() if x.strip()] if log.exists() else []
    audits = [x for x in lines if x.get("kind") == "audit"]
    return audits[-1] if audits else None


def compare_items(reference: Path, replayed: Path) -> int | None:
    """Lines that differ between two per-item row files (None if either is missing). Never their content."""
    if not reference.is_file() or not replayed.is_file():
        return None
    a, b = reference.read_bytes().split(b"\n"), replayed.read_bytes().split(b"\n")
    return sum(1 for i in range(max(len(a), len(b))) if (a[i] if i < len(a) else None) != (b[i] if i < len(b) else None))


# --- cache keys ------------------------------------------------------------------------------------------------------

def request_key(request: Any) -> str:
    """The cache key of a request body, kept here so a change to the key function in ``src/`` is seen."""
    canon = json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canon.encode()).hexdigest()


def count_keys(emitted: dict[str, Any]) -> dict[str, Any]:
    """Totals over ``utc replay-keys`` output: each saved key (attempt ``i`` of a record) is ``equal`` to, ``differ``s
    from, or is ``not_rederived`` by derived key ``i``; runs the dev check refused are counted."""
    keys = ("records", "saved_keys", "equal", "differ", "not_rederived", "refused_non_dev")
    runs: dict[str, dict[str, int]] = {}
    for run, r in emitted.get("runs", {}).items():
        c = dict.fromkeys(keys, 0)
        c["records"] = int(r.get("records", 0))
        c["refused_non_dev"] = int(bool(r.get("refused_non_dev")))
        for pair in r.get("pairs", []):
            saved, derived = pair.get("saved", []), pair.get("derived", [])
            for i, key in enumerate(saved):
                if key is None:
                    continue
                c["saved_keys"] += 1
                if i >= len(derived) or derived[i] is None:
                    c["not_rederived"] += 1
                elif derived[i] == key:
                    c["equal"] += 1
                else:
                    c["differ"] += 1
        runs[run] = c
    totals = {k: sum(c[k] for c in runs.values()) for k in keys}
    return {"runs": runs, "totals": totals, "refused": emitted.get("refused")}


def cache_rows(db: Path) -> dict[str, int]:
    """Rows in the response cache, and rows whose stored request material does not hash to the row's key."""
    if not db.exists():
        return {"keys": 0, "stored_material_rehash_differs": 0}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT key, request FROM responses").fetchall()
    finally:
        con.close()
    return {"keys": len(rows), "stored_material_rehash_differs": sum(request_key(json.loads(r)) != k for k, r in rows)}


def key_mismatches(counted: dict[str, Any], cache: dict[str, int]) -> int | None:
    if counted.get("refused") or not counted["runs"]:
        return None
    t = counted["totals"]
    return t["differ"] + t["not_rederived"] + t["refused_non_dev"] + cache["stored_material_rehash_differs"]


# --- main -----------------------------------------------------------------------------------------------------------------

def check(scratch: Path, only: set[str] | None, explain: bool) -> dict[str, Any]:
    volatile = json.loads(VOLATILE.read_text())
    expected = json.loads(EXPECTED.read_text())
    report: dict[str, Any] = {"commands": 0, "command_failures": 0, "files_compared": 0, "mismatches": 0,
                              "cache_key_mismatches": None, "cache_keys": None, "failed": [], "seconds": {}}
    t_all = time.monotonic()
    build_scratch(REPO, scratch)
    report["seconds"]["build_scratch"] = round(time.monotonic() - t_all, 1)
    for name, args, outputs in COMMANDS:
        if only and name not in only:
            continue
        t0 = time.monotonic()
        p = run_cli(scratch, name, args)
        report["seconds"][name] = round(time.monotonic() - t0, 1)
        report["commands"] += 1
        if p.returncode != 0:
            report["command_failures"] += 1
            report["failed"].append({"command": name, "exit": p.returncode})
            continue
        if name == "inspect-audit":
            report["files_compared"] += 1
            keys = volatile.get("inspect_audit_keys", [])
            committed = last_audit(REPO / "bench-v0" / "inspect_log.jsonl") or {}
            got = last_audit(scratch / "bench-v0" / "inspect_log.jsonl") or {}
            a = {k: committed.get(k) for k in keys}
            b = {k: got.get(k) for k in keys}
            if not got or canonical(a) != canonical(b):
                report["mismatches"] += 1
                report["failed"].append({"command": name, "file": "bench-v0/inspect_log.jsonl (last audit line)",
                                         **({"paths": diff_paths(a, b)} if explain else {})})
            continue
        for rel in outputs:
            report["files_compared"] += 1
            ok, paths = compare_file(REPO / rel, scratch / rel, rel, volatile)
            if not ok:
                report["mismatches"] += 1
                report["failed"].append({"command": name, "file": rel, "differing": len(paths),
                                         **({"paths": paths[:40]} if explain else {})})
        for rel in ITEM_OUTPUTS.get(name, []):
            report["item_files_compared"] = report.get("item_files_compared", 0) + 1
            differing = compare_items(REPO / rel, scratch / rel)
            if differing != 0:
                report["mismatches"] += 1
                report["failed"].append({"command": name, "file": rel, "differing_lines": differing})
    if not only or "replay-keys" in only:
        t0 = time.monotonic()
        p = run_cli(scratch, "replay-keys", [])
        report["seconds"]["replay-keys"] = round(time.monotonic() - t0, 1)
        report["commands"] += 1
        try:
            emitted = json.loads(p.stdout)
        except ValueError:
            emitted = {}
        counted = count_keys(emitted)
        cache = cache_rows(scratch / "data" / "cache" / "responses.sqlite")
        tot = counted["totals"]
        report["cache_key_mismatches"] = key_mismatches(counted, cache)
        report["saved_keys_rederived"] = tot["equal"]
        report["cache_keys"] = cache["keys"]
        report["cache_keys_expected"] = expected["cache_keys"]
        report["saved_keys_expected"] = expected["saved_keys"]
        if p.returncode != 0 or report["cache_key_mismatches"] != 0:
            report["command_failures"] += int(p.returncode != 0)
            report["failed"].append({"command": "replay-keys", "exit": p.returncode})
        if report["cache_keys"] != expected["cache_keys"] or tot["saved_keys"] != expected["saved_keys"]:
            report["failed"].append({"check": "cache_key_count", "found": report["cache_keys"],
                                     "saved_keys": tot["saved_keys"]})
    report["seconds"]["total"] = round(time.monotonic() - t_all, 1)
    report["passed"] = not report["failed"]
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scratch", type=Path, default=None, help="scratch root (default: a new temporary directory)")
    ap.add_argument("--keep", action="store_true", help="keep the scratch root afterwards")
    ap.add_argument("--only", default="", help="comma-separated command names (default: all)")
    ap.add_argument("--explain", action="store_true", help="print differing paths (never values)")
    a = ap.parse_args(argv)
    scratch = a.scratch or Path(tempfile.mkdtemp(prefix="utc-replay-"))
    if a.scratch is not None:
        if scratch.exists() and any(scratch.iterdir()):
            print(json.dumps({"refused": "scratch_not_empty"}))
            return 2
        scratch.mkdir(parents=True, exist_ok=True)
    if scratch.resolve() == REPO.resolve() or REPO.resolve() in scratch.resolve().parents:
        print(json.dumps({"refused": "scratch_inside_repo"}))
        return 2
    try:
        report = check(scratch, {x for x in a.only.split(",") if x} or None, a.explain)
    finally:
        if not a.keep:
            shutil.rmtree(scratch, ignore_errors=True)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
