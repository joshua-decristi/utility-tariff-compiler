#!/usr/bin/env python3
"""The contraction gates (hillclimb v10 §12.2): ``gate.py code`` (C1, C2) and ``gate.py tests`` (C3).

Runs every gate of the loop's column and exits non-zero if any fails. Gates are pass or fail, never graded. Output is
counts, module paths and test ids, never per-item data (the replay check prints counts only). Each gate's runtime is
recorded in the report; the total is the gate's runtime.

``code`` (C1; C2 adds ``--sealed-zero``):
  tests_pass_and_skip   every test id that passed at contraction-base still passes; the skipped set is the same
                        (``docs/test-baseline.json``)
  replay                ``tools/replay_check.py``: 0 mismatches, 0 cache-key mismatches, key count as recorded
  protected_tests       the cache-key, golden-file and fake-transport tests pass (part of the suite) and are unedited
                        apart from the rename map (``check_test_diff``)
  prereg                ``tests/test_prereg.py`` passes
  mypy                  ``mypy --strict`` errors in src/ do not rise (``docs/static-baseline.json``); with
                        ``--sealed-zero`` (C2) none in the 15 sealed files
  clean_tree            ``git status`` after the suite equals ``git status`` before it, apart from the inspect log
  ruff                  the count of findings on src/ and tests/ does not rise
  test_diff             ``tools/check_test_diff.py`` (tests changed only by the rename map and declared adapters)
  protected_paths       tools/, the gate settings in pyproject.toml, the baselines, the golden files, the volatile-field
                        list and tests/test_prereg.py are identical to contraction-base; contraction/*.json append-only
  frozen_names          every frozen name imports from the same module; the package __init__ files and paths.py are
                        unchanged; every CLI command name still exists
  mutation              on the modules changed since ``--since`` (default: the base): the share of mutants killed,
                        not counting ruled equivalents, does not fall (``docs/mutation-baseline.json``)
  coverage              uncovered lines and branches per module do not rise (``docs/coverage-baseline.json``)
``tests`` (C3): the same, except: the test-id gate and the replay check are replaced by ``src_frozen`` (src/ identical
  to ``contraction-code-done``) and ``mutants_still_killed`` (every mutant killed at contraction-code-done is still killed
  on every module a changed test covers); ``test_diff`` does not apply.

    uv run python tools/gate.py code [--base contraction-base] [--since REF] [--sealed-zero] [--skip GATE,...]
    uv run python tools/gate.py tests [--base contraction-base] [--code-done contraction-code-done]
    uv run python tools/gate.py record   # C0 only: write docs/test-baseline.json, docs/coverage-baseline.json,
                                         # docs/static-baseline.json from the untouched tree

Before ``contraction-base`` exists (C0), ``--base`` falls back to HEAD and says so.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"
TEST_BASELINE = DOCS / "test-baseline.json"
COVERAGE_BASELINE = DOCS / "coverage-baseline.json"
STATIC_BASELINE = DOCS / "static-baseline.json"
MUTATION_BASELINE = DOCS / "mutation-baseline.json"
RENAME_MAP = REPO / "contraction" / "rename_map.json"
APPEND_ONLY = ["contraction/rename_map.json", "contraction/equivalent-mutants.json"]
INSPECT_LOG = "bench-v0/inspect_log.jsonl"
PROTECTED = ["tools", "docs/test-baseline.json", "docs/coverage-baseline.json", "docs/static-baseline.json",
             "docs/mutation-baseline.json", "tests/golden", "tests/test_prereg.py"]
GATE_SETTINGS = ("mypy", "ruff", "mutmut", "pytest", "coverage")  # [tool.*] sections of pyproject.toml
C0_TESTS = ("tests/test_c0_cache_keys.py", "tests/test_c0_golden.py", "tests/test_c0_e2e.py",
            "tests/test_c0_properties.py", "tests/test_c0_tools.py", "tests/c0_world.py")


def sh(*cmd: str, timeout: float = 3600, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), cwd=REPO, capture_output=True, text=True, timeout=timeout,
                          env=(os.environ | (env or {})))


def ref_exists(ref: str) -> bool:
    return sh("git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").returncode == 0


def git_status() -> list[str]:
    return [ln for ln in sh("git", "status", "--porcelain").stdout.splitlines() if not ln.endswith(INSPECT_LOG)]


# --- measurements -----------------------------------------------------------------------------------------------------

def run_suite(work: Path) -> dict[str, Any]:
    """The default suite once, with test ids and per-module line/branch coverage."""
    junit, cov = work / "junit.xml", work / "coverage.json"
    p = sh(sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={junit}",
           "--cov=src/tariff_compiler", "--cov-branch", f"--cov-report=json:{cov}", "--cov-report=",
           env={"PYTHONDONTWRITEBYTECODE": "1", "COVERAGE_FILE": str(work / ".coverage")})
    passed, skipped, failed = set(), set(), set()
    for case in ET.parse(junit).getroot().iter("testcase"):
        tid = f"{case.get('classname')}::{case.get('name')}"
        if case.find("skipped") is not None:
            skipped.add(tid)
        elif case.find("failure") is not None or case.find("error") is not None:
            failed.add(tid)
        else:
            passed.add(tid)
    files = json.loads(cov.read_text())["files"] if cov.exists() else {}
    coverage = {f: {"missing_lines": d["summary"]["missing_lines"], "missing_branches": d["summary"].get("missing_branches", 0)}
                for f, d in sorted(files.items())}
    return {"exit": p.returncode, "passed": sorted(passed), "skipped": sorted(skipped), "failed": sorted(failed),
            "coverage": coverage}


def mypy_counts() -> dict[str, int]:
    out = sh(sys.executable, "-m", "mypy").stdout
    per: dict[str, int] = {}
    for ln in out.splitlines():
        m = re.match(r"^(src/[^:]+):\d+: error:", ln)
        if m:
            per[m[1]] = per.get(m[1], 0) + 1
    return per


def ruff_count() -> int:
    out = sh(sys.executable, "-m", "ruff", "check", "src", "tests", "--output-format=json").stdout
    return len(json.loads(out or "[]"))


def sealed() -> list[str]:
    return sorted(json.loads((REPO / "prereg" / "hashes.json").read_text())["sources"])


# --- gates ------------------------------------------------------------------------------------------------------------

def g_tests(suite: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    base = json.loads(TEST_BASELINE.read_text())
    lost = sorted(set(base["passed"]) - set(suite["passed"]))
    skip_diff = sorted(set(base["skipped"]) ^ set(suite["skipped"]))
    return not lost and not skip_diff, {"lost": lost, "skipped_changed": skip_diff, "n_passed": len(suite["passed"]),
                                        "n_skipped": len(suite["skipped"]), "failed": suite["failed"]}


def g_suite_green(suite: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    return suite["exit"] == 0 and not suite["failed"], {"failed": suite["failed"]}


def g_prereg(suite: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    mine = [t for t in suite["failed"] if t.startswith("tests.test_prereg")]
    ran = [t for t in suite["passed"] if t.startswith("tests.test_prereg")]
    return not mine and bool(ran), {"failed": mine, "n_passed": len(ran)}


def g_protected_tests(suite: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    mine = [t for t in suite["failed"] if any(t.startswith(c[:-3].replace("/", ".")) for c in C0_TESTS)]
    ran = [t for t in suite["passed"] if any(t.startswith(c[:-3].replace("/", ".")) for c in C0_TESTS)]
    return not mine and bool(ran), {"failed": mine, "n_passed": len(ran)}


def g_replay() -> tuple[bool, dict[str, Any]]:
    p = sh(sys.executable, str(REPO / "tools" / "replay_check.py"))
    try:
        rep = json.loads(p.stdout)
    except ValueError:
        return False, {"exit": p.returncode}
    keep = ("commands", "command_failures", "files_compared", "mismatches", "cache_key_mismatches", "cache_keys",
            "saved_keys_rederived", "failed")
    return p.returncode == 0, {k: rep.get(k) for k in keep}


def g_mypy(sealed_zero: bool) -> tuple[bool, dict[str, Any]]:
    base = json.loads(STATIC_BASELINE.read_text())["mypy_errors"]
    now = mypy_counts()
    total = sum(now.values())
    in_sealed = sum(v for f, v in now.items() if f in sealed())
    ok = total <= base and (not sealed_zero or in_sealed == 0)
    return ok, {"errors": total, "baseline": base, "in_sealed": in_sealed}


def g_ruff() -> tuple[bool, dict[str, Any]]:
    base = json.loads(STATIC_BASELINE.read_text())["ruff_findings"]
    now = ruff_count()
    return now <= base, {"findings": now, "baseline": base}


def g_test_diff(base: str) -> tuple[bool, dict[str, Any]]:
    p = sh(sys.executable, str(REPO / "tools" / "check_test_diff.py"), "--base", base)
    rep = json.loads(p.stdout) if p.stdout.strip() else {}
    return p.returncode == 0, {k: rep.get(k) for k in ("files", "matched", "differ", "missing", "adapter_problems")}


def _settings(text: str) -> dict[str, Any]:
    tool = tomllib.loads(text).get("tool", {})
    return {k: tool.get(k) for k in GATE_SETTINGS}


def g_protected(base: str) -> tuple[bool, dict[str, Any]]:
    changed = [p for p in sh("git", "diff", "--name-only", base, "--", *PROTECTED).stdout.splitlines() if p]
    untracked = [p for p in sh("git", "ls-files", "--others", "--exclude-standard", "--", *PROTECTED).stdout.splitlines()
                 if p]
    old_py = sh("git", "show", f"{base}:pyproject.toml").stdout
    settings_ok = _settings(old_py) == _settings((REPO / "pyproject.toml").read_text())
    shrunk = []
    for rel in APPEND_ONLY:
        old = sh("git", "show", f"{base}:{rel}")
        if old.returncode != 0:
            continue
        now = json.loads((REPO / rel).read_text()) if (REPO / rel).exists() else {}
        before = json.loads(old.stdout)
        for key, val in before.items():
            if isinstance(val, list) and now.get(key, [])[:len(val)] != val:
                shrunk.append(f"{rel}:{key}")
            elif isinstance(val, dict) and any(now.get(key, {}).get(k) != v for k, v in val.items()):
                shrunk.append(f"{rel}:{key}")
    ok = not changed and not untracked and settings_ok and not shrunk
    return ok, {"changed": changed, "untracked": untracked, "gate_settings_unchanged": settings_ok,
                "append_only_violations": shrunk}


def g_frozen(base: str) -> tuple[bool, dict[str, Any]]:
    spec = json.loads((REPO / "tools" / "frozen_names.json").read_text())
    code = "\n".join(f"from {e['module']} import {e['name']}" for e in spec["imports"])
    p = sh(sys.executable, "-c", code)
    changed = [f for f in spec["unchanged_files"]
               if sh("git", "diff", "--quiet", base, "--", f).returncode != 0]
    from_cli = sh(sys.executable, "-m", "tariff_compiler.cli", "--help").stdout
    listed = set(re.findall(r"\{([^}]*)\}", from_cli)[0].split(",")) if "{" in from_cli else set()
    missing = sorted(set(spec["cli_commands"]) - listed)
    return p.returncode == 0 and not changed and not missing, {
        "imports": len(spec["imports"]), "import_error": p.stderr.strip().splitlines()[-1:] if p.returncode else [],
        "changed_files": changed, "missing_cli_commands": missing}


def _path(qual: str) -> str:
    return "src/" + qual.replace(".", "/") + ".py"


def rename_groups(baseline_modules: set[str]) -> dict[str, list[str]]:
    """New module path -> the baseline module paths it is compared with, from the rename map: a module rename pairs the
    two modules; an attribute rename pairs the attribute's new module with its old one."""
    rm = json.loads(RENAME_MAP.read_text()) if RENAME_MAP.exists() else {"renames": []}
    out: dict[str, list[str]] = {}
    for r in rm.get("renames", []):
        old = _path(r["old"]) if _path(r["old"]) in baseline_modules else _path(r["old"].rpartition(".")[0])
        new = _path(r["new"]) if (REPO / _path(r["new"])).exists() else _path(r["new"].rpartition(".")[0])
        if old in baseline_modules and old not in out.setdefault(new, []):
            out[new].append(old)
    return out


def g_mutation(since: str) -> tuple[bool, dict[str, Any]]:
    touched = [p for p in sh("git", "diff", "--name-only", since, "--", "src").stdout.splitlines()
               if p.endswith(".py") and (REPO / p).exists()]
    base = json.loads(MUTATION_BASELINE.read_text())["modules"]
    renamed = rename_groups(set(base))
    pairs = {m: renamed.get(m, [m]) for m in touched}
    pairs = {m: [b for b in olds if b in base] for m, olds in pairs.items()}
    pairs = {m: olds for m, olds in pairs.items() if olds}
    if not pairs:
        return True, {"modules": 0}
    with tempfile.TemporaryDirectory(prefix="utc-gate-mut-") as d:
        out = Path(d) / "now.json"
        p = sh(sys.executable, str(REPO / "tools" / "mutation.py"), "run", "--modules", ",".join(pairs), "--out", str(out))
        if p.returncode != 0:
            return False, {"error": "mutation run failed"}
        now = json.loads(out.read_text())["summary"]
    sys.path.insert(0, str(REPO / "tools"))
    import mutation  # noqa: PLC0415

    eq = mutation.load_equivalent()
    base_summary = mutation.summarize(base, eq)
    fell = []
    for m, olds in pairs.items():
        killed = sum(base[o]["killed"] for o in olds)
        counted = sum(base[o]["total"] - base_summary[o]["equivalent"] for o in olds)
        share = killed / counted if counted else 1.0
        if now[m]["killed_share"] < round(share, 4):
            fell.append(m)
    return not fell, {"modules": len(pairs), "fell": fell}


def g_coverage(suite: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    base = json.loads(COVERAGE_BASELINE.read_text())["modules"]
    now = suite["coverage"]
    groups = rename_groups(set(base))
    rose = []
    for mod in sorted(now):
        olds = groups.get(mod, [mod] if mod in base else [])
        if not olds:  # a new module with no baseline
            continue
        for k in ("missing_lines", "missing_branches"):
            if now[mod][k] > sum(base[o][k] for o in olds if o in base):
                rose.append(f"{mod}:{k}")
    return not rose, {"modules": len(now), "rose": rose}


def g_src_frozen(code_done: str) -> tuple[bool, dict[str, Any]]:
    diff = [p for p in sh("git", "diff", "--name-only", code_done, "--", "src").stdout.splitlines() if p]
    untracked = [p for p in sh("git", "ls-files", "--others", "--exclude-standard", "--", "src").stdout.splitlines() if p]
    return not diff and not untracked, {"changed": diff, "untracked": untracked}


def g_mutants_still_killed(code_done: str) -> tuple[bool, dict[str, Any]]:
    """C3: every mutant killed at contraction-code-done is still killed, on every module a changed test covers."""
    changed_tests = [p for p in sh("git", "diff", "--name-only", code_done, "--", "tests").stdout.splitlines() if p]
    if not changed_tests:
        return True, {"modules": 0}
    rec = DOCS / "mutation-code-done.json"
    if not rec.exists():
        return False, {"error": "docs/mutation-code-done.json missing (recorded at contraction-code-done)"}
    base = json.loads(rec.read_text())["modules"]
    with tempfile.TemporaryDirectory(prefix="utc-gate-mut-") as d:
        out = Path(d) / "now.json"
        p = sh(sys.executable, str(REPO / "tools" / "mutation.py"), "run", "--modules", ",".join(sorted(base)),
               "--out", str(out))
        if p.returncode != 0:
            return False, {"error": "mutation run failed"}
        now = json.loads(out.read_text())["modules"]
    lost = []
    for m, r in base.items():
        cur = {(x["id"], x["function_sha"]): x["killed"] for x in now.get(m, {}).get("mutants", [])}
        lost += [f"{m}:{x['id']}" for x in r["mutants"] if x["killed"] and not cur.get((x["id"], x["function_sha"]))]
    return not lost, {"modules": len(base), "lost": lost[:50], "lost_count": len(lost)}


# --- driver -----------------------------------------------------------------------------------------------------------

def entry(ok: bool, detail: dict[str, Any]) -> dict[str, Any]:
    """A gate's report entry: its details, then the verdict (a detail can never overwrite ``passed``)."""
    return {**detail, "passed": bool(ok)}


def run_gates(loop: str, base: str, since: str, code_done: str, sealed_zero: bool, skip: set[str]) -> dict[str, Any]:
    report: dict[str, Any] = {"loop": loop, "base": base, "gates": {}, "seconds": {}}
    t_all = time.monotonic()

    def gate(name: str, fn: Any, *args: Any) -> None:
        if name in skip:
            report["gates"][name] = {"skipped": True}
            return
        t0 = time.monotonic()
        ok, detail = fn(*args)
        report["seconds"][name] = round(time.monotonic() - t0, 1)
        report["gates"][name] = entry(ok, detail)

    before = git_status()
    with tempfile.TemporaryDirectory(prefix="utc-gate-") as d:
        t0 = time.monotonic()
        suite = run_suite(Path(d))
        report["seconds"]["suite"] = round(time.monotonic() - t0, 1)
    after = git_status()
    report["gates"]["clean_tree"] = {"passed": before == after, "new_changes": sorted(set(after) - set(before))}
    gate("suite_green", g_suite_green, suite)
    if loop == "code":
        gate("tests_pass_and_skip", g_tests, suite)
        gate("replay", g_replay)
        gate("test_diff", g_test_diff, base)
        gate("mutation", g_mutation, since)
    else:
        gate("src_frozen", g_src_frozen, code_done)
        gate("mutants_still_killed", g_mutants_still_killed, code_done)
    gate("protected_tests", g_protected_tests, suite)
    gate("prereg", g_prereg, suite)
    gate("mypy", g_mypy, sealed_zero)
    gate("ruff", g_ruff)
    gate("protected_paths", g_protected, base)
    gate("frozen_names", g_frozen, base)
    gate("coverage", g_coverage, suite)
    report["seconds"]["total"] = round(time.monotonic() - t_all, 1)
    report["failed"] = sorted(n for n, g in report["gates"].items() if g.get("passed") is False)
    report["passed"] = not report["failed"]
    return report


def record() -> dict[str, Any]:
    """C0: the test-id, coverage and static baselines from the untouched tree."""
    with tempfile.TemporaryDirectory(prefix="utc-gate-") as d:
        suite = run_suite(Path(d))
    if suite["exit"] != 0 or suite["failed"]:
        return {"refused": "suite_not_green", "failed": suite["failed"]}
    rec = "C0, on the tree tagged contraction-base (tools/gate.py record)"
    TEST_BASELINE.write_text(json.dumps({"recorded": rec, "passed": suite["passed"], "skipped": suite["skipped"]},
                                        indent=1) + "\n")
    COVERAGE_BASELINE.write_text(json.dumps({"recorded": rec, "measure": "coverage.py line+branch, default suite",
                                             "modules": suite["coverage"]}, indent=1) + "\n")
    my = mypy_counts()
    STATIC_BASELINE.write_text(json.dumps({"recorded": rec, "mypy_errors": sum(my.values()), "mypy_by_file": my,
                                           "ruff_findings": ruff_count()}, indent=1) + "\n")
    return {"passed": len(suite["passed"]), "skipped": len(suite["skipped"]), "mypy_errors": sum(my.values()),
            "ruff_findings": ruff_count(), "modules": len(suite["coverage"])}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("loop", choices=("code", "tests", "record"))
    ap.add_argument("--base", default="contraction-base")
    ap.add_argument("--since", default=None)
    ap.add_argument("--code-done", default="contraction-code-done")
    ap.add_argument("--sealed-zero", action="store_true")
    ap.add_argument("--skip", default="")
    a = ap.parse_args(argv)
    if a.loop == "record":
        print(json.dumps(record(), indent=1))
        return 0
    base = a.base
    note = None
    if not ref_exists(base):
        note = f"{base} does not exist yet: comparing with HEAD"
        base = "HEAD"
    rep = run_gates(a.loop, base, a.since or base, a.code_done, a.sealed_zero, {s for s in a.skip.split(",") if s})
    if note:
        rep["note"] = note
    print(json.dumps(rep, indent=1))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
