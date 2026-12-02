#!/usr/bin/env python3
"""Replay check (hillclimb v10 §12.1 B): every $0 command that produces a committed result, re-run on a scratch copy.

It drives only the frozen CLI command names (``python -m tariff_compiler.cli <name>``), so a refactor of ``src/``
cannot change the checker. It:

1. builds a scratch root: the tracked files of the working tree, plus copies of the git-ignored inputs the commands
   read (the response cache, ``runs/**/calls/``, the extracted pages, load panels and EIA-861 table); ``data/raw`` is
   linked read-only in spirit (nothing here fetches). No ``.env``, no ledger: ``UTC_ROOT`` points at the scratch root
   and ``UTC_ALLOW_PAID`` / ``OPENROUTER_API_KEY`` are removed from the environment;
2. runs each command there, so outputs land under the scratch root, never in ``runs/`` or ``docs/``;
3. compares each output, as canonical JSON (or text) after removing the fields in ``tools/volatile_fields.json``, with
   the committed file of the same path;
4. runs ``utc replay-keys``: every saved call's cache key re-derived from its plan and document must equal the saved
   key, and the cache's key count must equal ``tools/replay_expected.json``.

Output is counts only (file paths of committed results are named on a mismatch; values never). Exit 0 only if every
command succeeded, every comparison matched, and there are 0 cache-key mismatches.

    uv run python tools/replay_check.py [--scratch DIR] [--keep] [--only NAME,...] [--explain]

``--explain`` prints the dotted paths that differ (list indices kept, keys that look like IDs masked), never values.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shutil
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
    ("count-books", [], ["bench-v0/books.json"]),
    ("spike-score", [], ["runs/p06/score.json"]),
    ("go-no-go", [], ["docs/phase0-go-no-go.md"]),
    ("roundtrip", [], ["runs/m3/roundtrip.json"]),
    ("dev-score", [], ["runs/m3-dev/score.json", "docs/m3-dev-results.md"]),
    ("m4-derive-n", [], ["runs/m4-dev/derivation.json"]),
    ("m4-dev-score", [], ["runs/m4-dev/score.json", "docs/m4-dev-results.md"]),
    ("m4-traces", [], ["runs/m4-dev/traces/repair_fixed.html", "runs/m4-dev/traces/correct_abstain.html",
                       "runs/m4-dev/traces/escalation_fake.html"]),
    ("gtp-e5-dry-run", [], ["runs/gtp-e5/dry-run.json"]),
    ("inspect-audit", [], []),  # its appended audit line compared with the last committed one
]
# Not re-run: ``sensitivity`` (P0.4). Each run of the label sensitivity test is an event counted in
# prereg/order-of-events.md, so a gate must not repeat it; its committed outputs are pinned by tests/test_prereg.py
# (bench-v0/sensitivity.json) or read as inputs here (runs/p06/sensitivity-dev.json, so spike-score does not re-run it).
# The plan commands refuse to overwrite a committed plan with different content: their exit code is the check, and the
# compared file is the scratch copy. The removal below makes them write it afresh, so the comparison means something.
REWRITE_FRESH = {"prereg/p05-plan.json", "prereg/m3-dev-plan.json", "prereg/m4-dev-plan.json", "bench-v0/books.json",
                 "docs/ir/rate-program-v0.schema.json"}

IGNORED_INPUTS = ["data/cache/responses.sqlite", "data/work/pages", "data/work/panels", "data/work/eia861_prices.json",
                  "data/spans"]
LINKED_INPUTS = ["data/raw"]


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
    """Dotted paths where ``a`` and ``b`` differ; keys that look like IDs are masked (R1: no per-item names)."""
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


def compare_file(committed: Path, replayed: Path, rel: str, volatile: dict[str, Any]) -> tuple[bool, list[str]]:
    if not replayed.exists():
        return False, ["<not written>"]
    if not committed.exists():
        return False, ["<no committed file>"]
    if rel.endswith(".json"):
        pats = rules_for(volatile, "json", rel)
        a = drop_volatile(json.loads(committed.read_text()), pats)
        b = drop_volatile(json.loads(replayed.read_text()), pats)
        return canonical(a) == canonical(b), diff_paths(a, b)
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
    if not only or "replay-keys" in only:
        t0 = time.monotonic()
        p = run_cli(scratch, "replay-keys", [])
        report["seconds"]["replay-keys"] = round(time.monotonic() - t0, 1)
        report["commands"] += 1
        try:
            keys = json.loads(p.stdout)
        except ValueError:
            keys = {}
        tot = keys.get("totals", {})
        report["cache_key_mismatches"] = (tot.get("differ", 0) + tot.get("not_rederived", 0) + tot.get("refused_non_dev", 0)
                                          + keys.get("cache", {}).get("stored_material_rehash_differs", 0)) if keys else None
        report["saved_keys_rederived"] = tot.get("equal")
        report["cache_keys"] = keys.get("cache", {}).get("keys")
        report["cache_keys_expected"] = expected["cache_keys"]
        report["saved_keys_expected"] = expected["saved_keys"]
        if p.returncode != 0 or report["cache_key_mismatches"] != 0:
            report["command_failures"] += int(p.returncode != 0)
            report["failed"].append({"command": "replay-keys", "exit": p.returncode})
        if report["cache_keys"] != expected["cache_keys"] or tot.get("saved_keys") != expected["saved_keys"]:
            report["failed"].append({"check": "cache_key_count", "found": report["cache_keys"],
                                     "saved_keys": tot.get("saved_keys")})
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
