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
  clean_tree            ``git status`` after the suite equals ``git status`` before it, apart from the inspect log;
                        and the git-ignored data the suite must never write (the response cache, ledgers, spans,
                        ``data/work``, ``runs/`` incl. calls and items, ``backup/``: sha256 + size; ``data/raw``: size +
                        mtime) is unchanged: a seam whose default was bound to the real cache shows up here
  ruff                  the count of findings on src/ and tests/ does not rise
  test_diff             ``tools/check_test_diff.py`` (tests changed only by the rename map and declared adapters; an
                        adapter's round-trip property test must be among the suite's passed ids)
  protected_paths       tools/, the gate settings in pyproject.toml, the baselines, the golden files, the volatile-field
                        list and tests/test_prereg.py are identical to contraction-base; contraction/*.json append-only;
                        no conftest.py outside tests/ other than those at the base, unchanged. In ``tests`` (C3) also:
                        the C0 tests (``tests/test_c0_*.py``, ``tests/c0_world.py``), ``tests/conftest.py`` and the
                        golden files are identical to contraction-code-done (in C1/C2 ``test_diff`` holds them)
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

Before ``contraction-base`` exists (C0), ``--base`` falls back to HEAD and says so. ``--skip`` is a diagnostic: a skipped
gate is reported as not passed, so the exit code is 1 whenever a gate was skipped (§12.2: a cycle is complete only when
every gate passes).
"""

from __future__ import annotations

import argparse
import hashlib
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

TOOLS = Path(__file__).resolve().parent  # this gate's own scripts (the protected copy), whatever REPO is
REPO = TOOLS.parent  # the tree the gates judge; every path below is resolved against it when a gate runs
TEST_BASELINE = "docs/test-baseline.json"
COVERAGE_BASELINE = "docs/coverage-baseline.json"
STATIC_BASELINE = "docs/static-baseline.json"
MUTATION_BASELINE = "docs/mutation-baseline.json"
MUTATION_CODE_DONE = "docs/mutation-code-done.json"
RENAME_MAP = "contraction/rename_map.json"
FROZEN_NAMES = "tools/frozen_names.json"
CLI_MODULE = "tariff_compiler.cli"
APPEND_ONLY = ["contraction/rename_map.json", "contraction/equivalent-mutants.json"]
INSPECT_LOG = "bench-v0/inspect_log.jsonl"
PROTECTED = ["tools", "docs/test-baseline.json", "docs/coverage-baseline.json", "docs/static-baseline.json",
             "docs/mutation-baseline.json", "tests/golden", "tests/test_prereg.py"]
# §12.8: in C3 the tests added in C0 are not edited (in C1/C2 check_test_diff holds them to the rename map)
PROTECTED_TESTS = ["tests/test_c0_*.py", "tests/c0_world.py", "tests/conftest.py", "tests/golden", "tests/test_prereg.py"]
GATE_SETTINGS = ("mypy", "ruff", "mutmut", "pytest", "coverage")  # [tool.*] sections of pyproject.toml
C0_TEST_PREFIX = "tests.test_c0_"  # junit classname of every tests/test_c0_*.py test
# git-ignored data no test may write (§12.6: a seam default bound to the real cache would read and write it). Hashed
# (sha256 + size), except data/raw (size + mtime: it is large and content-addressed)
IGNORED_HASHED = ["data/cache", "data/spans", "data/work", "runs", "backup"]
IGNORED_STAT = ["data/raw"]


def at(rel: str) -> Path:
    return REPO / rel


def sh(*cmd: str, timeout: float = 3600, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), cwd=REPO, capture_output=True, text=True, timeout=timeout,
                          env=(os.environ | (env or {})))


def src_env() -> dict[str, str]:
    """Imports resolve from the judged tree's ``src/``."""
    return {"PYTHONPATH": os.pathsep.join(x for x in (str(REPO / "src"), os.environ.get("PYTHONPATH", "")) if x)}


def ref_exists(ref: str) -> bool:
    return sh("git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").returncode == 0


def git_status() -> list[str]:
    return [ln for ln in sh("git", "status", "--porcelain").stdout.splitlines() if not ln.endswith(INSPECT_LOG)]


def ignored_fingerprint() -> dict[str, list[Any]]:
    """Relative path -> [size, sha256] (``IGNORED_HASHED``) or [size, mtime_ns] (``IGNORED_STAT``) of every file under
    the git-ignored data roots. Read only; never opened as text, never printed."""
    out: dict[str, list[Any]] = {}
    for roots, hashed in ((IGNORED_HASHED, True), (IGNORED_STAT, False)):
        for rel in roots:
            base = at(rel)
            if not base.is_dir():
                continue
            for p in sorted(base.rglob("*")):
                if p.is_symlink() or not p.is_file():
                    continue
                st = p.stat()
                out[p.relative_to(REPO).as_posix()] = (
                    [st.st_size, hashlib.sha256(p.read_bytes()).hexdigest()] if hashed else [st.st_size, st.st_mtime_ns])
    return out


def fingerprint_changes(before: dict[str, list[Any]], after: dict[str, list[Any]]) -> dict[str, int]:
    """Changed, added or removed files per top data root (counts only: paths under runs/ name instances)."""
    out: dict[str, int] = {}
    for p in sorted(set(before) | set(after)):
        if before.get(p) != after.get(p):
            top = "/".join(p.split("/")[:2]) if p.startswith("data/") else p.split("/")[0]
            out[top] = out.get(top, 0) + 1
    return out


# --- measurements -----------------------------------------------------------------------------------------------------

def run_suite(work: Path) -> dict[str, Any]:
    """The default suite once, with test ids and per-module line/branch coverage."""
    junit, cov = work / "junit.xml", work / "coverage.json"
    p = sh(sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={junit}",
           "--cov=src/tariff_compiler", "--cov-branch", f"--cov-report=json:{cov}", "--cov-report=",
           env={"PYTHONDONTWRITEBYTECODE": "1", "COVERAGE_FILE": str(work / ".coverage"),
                "UTC_WRITE_GOLDEN": "0"})  # golden files are compared, never rewritten, under the gate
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
    return sorted(json.loads(at("prereg/hashes.json").read_text())["sources"])


# --- gates ------------------------------------------------------------------------------------------------------------

def g_tests(suite: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    base = json.loads(at(TEST_BASELINE).read_text())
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
    mine = [t for t in suite["failed"] if t.startswith(C0_TEST_PREFIX)]
    ran = [t for t in suite["passed"] if t.startswith(C0_TEST_PREFIX)]
    return not mine and bool(ran), {"failed": mine, "n_passed": len(ran)}


def g_replay() -> tuple[bool, dict[str, Any]]:
    p = sh(sys.executable, str(TOOLS / "replay_check.py"))
    try:
        rep = json.loads(p.stdout)
    except ValueError:
        return False, {"exit": p.returncode}
    keep = ("commands", "command_failures", "files_compared", "mismatches", "cache_key_mismatches", "cache_keys",
            "saved_keys_rederived", "failed")
    return p.returncode == 0, {k: rep.get(k) for k in keep}


def g_mypy(sealed_zero: bool) -> tuple[bool, dict[str, Any]]:
    base = json.loads(at(STATIC_BASELINE).read_text())["mypy_errors"]
    now = mypy_counts()
    total = sum(now.values())
    in_sealed = sum(v for f, v in now.items() if f in sealed())
    ok = total <= base and (not sealed_zero or in_sealed == 0)
    return ok, {"errors": total, "baseline": base, "in_sealed": in_sealed}


def g_ruff() -> tuple[bool, dict[str, Any]]:
    base = json.loads(at(STATIC_BASELINE).read_text())["ruff_findings"]
    now = ruff_count()
    return now <= base, {"findings": now, "baseline": base}


def g_test_diff(base: str, suite: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """``check_test_diff`` on the judged tree; an adapter's round-trip test must be among this suite's passed ids."""
    with tempfile.TemporaryDirectory(prefix="utc-gate-ids-") as d:
        ids = Path(d) / "passed.json"
        ids.write_text(json.dumps(suite["passed"]))
        p = sh(sys.executable, str(TOOLS / "check_test_diff.py"), "--base", base, "--repo", str(REPO),
               "--map", str(at(RENAME_MAP)), "--passed", str(ids))
    rep = json.loads(p.stdout) if p.stdout.strip() else {}
    return p.returncode == 0, {k: rep.get(k) for k in ("files", "matched", "differ", "missing", "adapter_problems")}


def _settings(text: str) -> dict[str, Any]:
    tool = tomllib.loads(text).get("tool", {})
    return {k: tool.get(k) for k in GATE_SETTINGS}


def _changed_since(ref: str, specs: list[str]) -> tuple[list[str], list[str]]:
    changed = [p for p in sh("git", "diff", "--name-only", ref, "--", *specs).stdout.splitlines() if p]
    untracked = [p for p in sh("git", "ls-files", "--others", "--exclude-standard", "--", *specs).stdout.splitlines()
                 if p]
    return changed, untracked


def extends(old: Any, new: Any) -> bool:
    """``new`` only adds to ``old``: every key of a dict is kept with a value that extends the old one, a list keeps
    its old entries as a prefix, any other value is equal."""
    if isinstance(old, dict):
        return isinstance(new, dict) and all(k in new and extends(v, new[k]) for k, v in old.items())
    if isinstance(old, list):
        return isinstance(new, list) and new[:len(old)] == old
    return bool(old == new and type(old) is type(new))


def _append_only_violations(base: str) -> list[str]:
    shrunk = []
    for rel in APPEND_ONLY:
        old = sh("git", "show", f"{base}:{rel}")
        if old.returncode != 0:
            continue
        now = json.loads(at(rel).read_text()) if at(rel).exists() else {}
        before = json.loads(old.stdout)
        shrunk += [f"{rel}:{key}" for key, val in before.items() if not extends(val, now.get(key))]
    return shrunk


def _conftests_outside_tests(base: str) -> list[str]:
    """conftest.py files outside tests/ that are new or changed since the base (pytest loads them for every test)."""
    listed = sh("git", "ls-files", "--cached", "--others", "--exclude-standard", "--", "*conftest.py").stdout
    now = {p for p in listed.splitlines() if p and not p.startswith("tests/")}
    at_base = {p for p in sh("git", "ls-tree", "-r", "--name-only", base).stdout.splitlines()
               if p.endswith("conftest.py") and not p.startswith("tests/")}
    bad = sorted(now - at_base)
    bad += sorted(p for p in now & at_base if sh("git", "diff", "--quiet", base, "--", p).returncode != 0)
    return bad


def g_protected(base: str, loop: str = "code", code_done: str | None = None) -> tuple[bool, dict[str, Any]]:
    changed, untracked = _changed_since(base, PROTECTED)
    old_py = sh("git", "show", f"{base}:pyproject.toml").stdout
    settings_ok = _settings(old_py) == _settings(at("pyproject.toml").read_text())
    shrunk = _append_only_violations(base)
    conftests = _conftests_outside_tests(base)
    detail: dict[str, Any] = {"changed": changed, "untracked": untracked, "gate_settings_unchanged": settings_ok,
                              "append_only_violations": shrunk, "conftest_outside_tests": conftests}
    ok = not changed and not untracked and settings_ok and not shrunk and not conftests
    if loop == "tests":
        if code_done is None or not ref_exists(code_done):
            return False, detail | {"error": f"{code_done} does not exist"}
        t_changed, t_untracked = _changed_since(code_done, PROTECTED_TESTS)
        detail |= {"c0_tests_changed": t_changed, "c0_tests_untracked": t_untracked}
        ok = ok and not t_changed and not t_untracked
    return ok, detail


def g_frozen(base: str) -> tuple[bool, dict[str, Any]]:
    spec = json.loads(at(FROZEN_NAMES).read_text())
    code = "\n".join(f"from {e['module']} import {e['name']}" for e in spec["imports"])
    p = sh(sys.executable, "-c", code, env=src_env())
    changed = [f for f in spec["unchanged_files"]
               if sh("git", "diff", "--quiet", base, "--", f).returncode != 0]
    from_cli = sh(sys.executable, "-m", spec.get("cli_module", CLI_MODULE), "--help", env=src_env()).stdout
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
    rm = json.loads(at(RENAME_MAP).read_text()) if at(RENAME_MAP).exists() else {"renames": []}
    out: dict[str, list[str]] = {}
    for r in rm.get("renames", []):
        old = _path(r["old"]) if _path(r["old"]) in baseline_modules else _path(r["old"].rpartition(".")[0])
        new = _path(r["new"]) if at(_path(r["new"])).exists() else _path(r["new"].rpartition(".")[0])
        if old in baseline_modules and old not in out.setdefault(new, []):
            out[new].append(old)
    return out


def mutation_run(modules: list[str]) -> dict[str, Any] | None:
    """``tools/mutation.py run`` on ``modules``: its full output document, or None if the run failed."""
    with tempfile.TemporaryDirectory(prefix="utc-gate-mut-") as d:
        out = Path(d) / "now.json"
        p = sh(sys.executable, str(TOOLS / "mutation.py"), "run", "--modules", ",".join(modules), "--out", str(out))
        if p.returncode != 0 or not out.exists():
            return None
        doc: dict[str, Any] = json.loads(out.read_text())
        return doc


def g_mutation(since: str) -> tuple[bool, dict[str, Any]]:
    touched = [p for p in sh("git", "diff", "--name-only", since, "--", "src").stdout.splitlines()
               if p.endswith(".py") and at(p).exists()]
    base = json.loads(at(MUTATION_BASELINE).read_text())["modules"]
    renamed = rename_groups(set(base))
    pairs = {m: renamed.get(m, [m]) for m in touched}
    pairs = {m: [b for b in olds if b in base] for m, olds in pairs.items()}
    pairs = {m: olds for m, olds in pairs.items() if olds}
    if not pairs:
        return True, {"modules": 0}
    doc = mutation_run(list(pairs))
    if doc is None:
        return False, {"error": "mutation run failed"}
    now = doc["summary"]
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    import mutation  # noqa: PLC0415

    eq = mutation.load_equivalent()
    base_summary = mutation.summarize(base, eq)
    fell = []
    for m, olds in pairs.items():
        killed = sum(base[o]["killed"] for o in olds)
        counted = sum(base[o]["total"] - base_summary[o]["equivalent"] for o in olds)
        share = killed / counted if counted else 1.0
        if m not in now or now[m]["killed_share"] < round(share, 4):
            fell.append(m)
    return not fell, {"modules": len(pairs), "fell": fell}


def g_coverage(suite: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    base = json.loads(at(COVERAGE_BASELINE).read_text())["modules"]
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
    rec = at(MUTATION_CODE_DONE)
    if not rec.exists():
        return False, {"error": "docs/mutation-code-done.json missing (recorded at contraction-code-done)"}
    base = json.loads(rec.read_text())["modules"]
    doc = mutation_run(sorted(base))
    if doc is None:
        return False, {"error": "mutation run failed"}
    now = doc["modules"]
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
        if name in skip:  # a gate not run has not passed (§12.2)
            report["gates"][name] = {"skipped": True, "passed": False}
            return
        t0 = time.monotonic()
        ok, detail = fn(*args)
        report["seconds"][name] = round(time.monotonic() - t0, 1)
        report["gates"][name] = entry(ok, detail)

    before, prints = git_status(), ignored_fingerprint()
    with tempfile.TemporaryDirectory(prefix="utc-gate-") as d:
        t0 = time.monotonic()
        suite = run_suite(Path(d))
        report["seconds"]["suite"] = round(time.monotonic() - t0, 1)
    after, prints_after = git_status(), ignored_fingerprint()
    ignored = fingerprint_changes(prints, prints_after)
    report["gates"]["clean_tree"] = entry(before == after and not ignored, {
        "new_changes": sorted(set(after) - set(before)), "ignored_data_changed": ignored})
    gate("suite_green", g_suite_green, suite)
    if loop == "code":
        gate("tests_pass_and_skip", g_tests, suite)
        gate("replay", g_replay)
        gate("test_diff", g_test_diff, base, suite)
        gate("mutation", g_mutation, since)
    else:
        gate("src_frozen", g_src_frozen, code_done)
        gate("mutants_still_killed", g_mutants_still_killed, code_done)
    gate("protected_tests", g_protected_tests, suite)
    gate("prereg", g_prereg, suite)
    gate("mypy", g_mypy, sealed_zero)
    gate("ruff", g_ruff)
    gate("protected_paths", g_protected, base, loop, code_done)
    gate("frozen_names", g_frozen, base)
    gate("coverage", g_coverage, suite)
    report["seconds"]["total"] = round(time.monotonic() - t_all, 1)
    report["failed"] = sorted(n for n, g in report["gates"].items() if g.get("passed") is not True)
    report["skipped"] = sorted(n for n, g in report["gates"].items() if g.get("skipped"))
    report["passed"] = not report["failed"]
    return report


def record() -> dict[str, Any]:
    """C0: the test-id, coverage and static baselines from the untouched tree."""
    with tempfile.TemporaryDirectory(prefix="utc-gate-") as d:
        suite = run_suite(Path(d))
    if suite["exit"] != 0 or suite["failed"]:
        return {"refused": "suite_not_green", "failed": suite["failed"]}
    rec = "C0, on the tree tagged contraction-base (tools/gate.py record)"
    at(TEST_BASELINE).write_text(json.dumps({"recorded": rec, "passed": suite["passed"], "skipped": suite["skipped"]},
                                        indent=1) + "\n")
    at(COVERAGE_BASELINE).write_text(json.dumps({"recorded": rec, "measure": "coverage.py line+branch, default suite",
                                             "modules": suite["coverage"]}, indent=1) + "\n")
    my = mypy_counts()
    at(STATIC_BASELINE).write_text(json.dumps({"recorded": rec, "mypy_errors": sum(my.values()), "mypy_by_file": my,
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
