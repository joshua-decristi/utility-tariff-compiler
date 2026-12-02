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
                        ``--sealed-zero`` (C2) none in the 15 sealed files. Fails if mypy exits other than 0/1 or
                        prints "prevented further checking" (a blocking error hides the others). The count of
                        suppressions (``# type: ignore``, ``# mypy: ignore-errors`` / ``disable-error-code``,
                        ``@no_type_check``) in src/ outside the sealed files does not rise; in the sealed files every
                        ``type: ignore`` must be coded (``[code]``, §12.7)
  clean_tree            ``git status`` after the suite equals ``git status`` before it, apart from the inspect log;
                        and the git-ignored data the suite must never write (the response cache, ledgers, spans,
                        ``data/work``, ``runs/`` incl. calls and items, ``backup/``: sha256 + size; ``data/raw``: size +
                        mtime) is unchanged: a seam whose default was bound to the real cache shows up here
  ruff                  the count of findings on src/ and tests/ does not rise, nor the count of ``# noqa`` comments;
                        fails if ruff exits other than 0/1 or its JSON does not parse
  test_diff             ``tools/check_test_diff.py`` (tests changed only by the rename map and declared adapters; an
                        adapter's round-trip property test must be among the suite's passed ids; every rename moves a
                        ``tariff_compiler`` name that existed at the base and is gone now to one that exists now)
  protected_paths       tools/, the gate settings in pyproject.toml, the baselines, the golden files, the volatile-field
                        list and tests/test_prereg.py are identical to contraction-base; contraction/*.json append-only;
                        no conftest.py outside tests/ other than those at the base, unchanged. In ``tests`` (C3) also:
                        the C0 tests (``tests/test_c0_*.py``, ``tests/c0_world.py``), ``tests/conftest.py`` and the
                        golden files are identical to contraction-code-done (in C1/C2 ``test_diff`` holds them)
  frozen_names          every frozen name imports from the same module; the package __init__ files and paths.py are
                        unchanged; every CLI command name still exists
  mutation              on the modules changed since ``--since`` (default: the base) and the groups they are in
                        (see Pairing): the share of mutants killed,
                        not counting ruled equivalents, does not fall (``docs/mutation-baseline.json``;
                        ``mutation.compare``). Also fails on: an entry of contraction/equivalent-mutants.json with no
                        equivalent ruling in the ledger; a baseline module gone from the tree that no rename or pair
                        entry maps; a new src module with code that the map does not pair; a refused map entry (see
                        Pairing); and ``lost_functions``: a qualname holding a baseline-killed mutant that no current
                        module of its group holds any more (moved into a module outside the baseline, or deleted),
                        unless an accepted rename names it and its new name gained at least the base mutants of
                        every name renamed into it (its base size summed over every baseline module of its group)
  coverage              uncovered lines and branches per module (per group, see Pairing) do not rise
                        (``docs/coverage-baseline.json``); fails on a baseline module gone and unmapped, on a new src
                        module with code that is not paired, and on a module of a group with code that was not measured

Pairing (``contraction/rename_map.json``): a module rename pairs the two modules; an attribute rename pairs the
attribute's new module with its old one; a ``pairs`` entry ``{"new": "src/.../budget.py", "from":
["src/.../ledger.py"]}`` pairs a module that received code with the modules the code came from (each ``from`` must
exist at the base, ``new`` must exist now). An entry pairs only when code moved (review C0-round2-code F1): a ``pairs``
entry, and a module rename into a module that existed at the base, need a name that a source module defined (def, class,
assignment; not an import) at the base, no longer defines, and that ``new`` defines now and did not at the base; an
attribute rename between two modules needs a new name its module did not bind at the base (or a new module). A refused
entry pairs nothing and fails both gates (``pair_problems``). Pairings join modules into connected groups, and a group
is compared whole:
the pooled baseline of every module of the group that is in the baseline (a receiving module that existed at the base
included) against the pooled current numbers of every module of the group that exists now (a source that still exists
included): the killed share for ``mutation`` (every current module of a touched group is run), the sums of uncovered
lines and of uncovered branches for ``coverage``. A current module of a group that has code and that the coverage run
did not measure fails ``coverage`` (``unmeasured``). A module the map does not name is a group of its own.
``tests`` (C3): the same, except: the test-id gate and the replay check are replaced by ``src_frozen`` (src/ identical
  to ``contraction-code-done``) and ``mutants_still_killed`` (every mutant killed at contraction-code-done is still killed
  on every module a changed test covers); ``test_diff`` does not apply.

    uv run python tools/gate.py code [--base contraction-base] [--since REF] [--sealed-zero] [--skip GATE,...]
    uv run python tools/gate.py tests [--base contraction-base] [--code-done contraction-code-done]
    uv run python tools/gate.py record   # C0 only: write docs/test-baseline.json, docs/coverage-baseline.json,
                                         # docs/static-baseline.json from the untouched tree
    uv run python tools/gate.py static   # the mypy and ruff gates alone (what .github/workflows/ci.yml runs)

Before ``contraction-base`` exists (C0), ``--base`` falls back to HEAD and says so. ``--skip`` is a diagnostic: a skipped
gate is reported as not passed, so the exit code is 1 whenever a gate was skipped (§12.2: a cycle is complete only when
every gate passes).
"""

from __future__ import annotations

import argparse
import ast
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
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import check_test_diff  # noqa: E402  (this gate's own copy: the top-level names of a module)
import mutation  # noqa: E402  (this gate's own copy: one comparison for both mutation gates)

TEST_BASELINE = "docs/test-baseline.json"
COVERAGE_BASELINE = "docs/coverage-baseline.json"
STATIC_BASELINE = "docs/static-baseline.json"
MUTATION_BASELINE = "docs/mutation-baseline.json"
MUTATION_CODE_DONE = "docs/mutation-code-done.json"
RENAME_MAP = "contraction/rename_map.json"
C0_EQUIVALENT = "tools/mutation_equivalent.json"
LOOP_EQUIVALENT = "contraction/equivalent-mutants.json"
LEDGER = ".agent/project/contraction-ledger.json"  # tools/scorecard.py state: the mutant rulings
FROZEN_NAMES = "tools/frozen_names.json"
CLI_MODULE = "tariff_compiler.cli"
APPEND_ONLY = ["contraction/rename_map.json", "contraction/equivalent-mutants.json"]
INSPECT_LOG = "bench-v0/inspect_log.jsonl"
PROTECTED = ["tools", "docs/test-baseline.json", "docs/coverage-baseline.json", "docs/static-baseline.json",
             "docs/mutation-baseline.json", "tests/golden", "tests/test_prereg.py",
             "uv.lock",  # the gate tools' versions (mypy, ruff, mutmut, coverage) change the counts they compare
             ".github/workflows/ci.yml"]
# §12.8: in C3 the tests added in C0 are not edited (in C1/C2 check_test_diff holds them to the rename map)
PROTECTED_TESTS = ["tests/test_c0_*.py", "tests/c0_world.py", "tests/conftest.py", "tests/golden", "tests/test_prereg.py"]
GATE_SETTINGS = ("mypy", "ruff", "mutmut", "pytest", "coverage")  # [tool.*] sections of pyproject.toml
# suppressions that would lower a count instead of fixing it (§12.10: coded ignores are counted)
TYPE_SUPPRESSION = re.compile(
    r"#\s*type:\s*ignore|#\s*mypy:\s*(ignore-errors|disable-error-code)|@(typing\.)?no_type_check")
UNCODED_IGNORE = re.compile(r"#\s*type:\s*ignore(?!\[)")
NOQA = re.compile(r"#\s*noqa", re.IGNORECASE)
C0_TEST_PREFIX = "tests.test_c0_"  # junit classname of every tests/test_c0_*.py test
# git-ignored data no test may write (§12.6: a seam default bound to the real cache would read and write it). Hashed
# (sha256 + size), except data/raw (size + mtime: it is large and content-addressed)
IGNORED_HASHED = ["data/cache", "data/spans", "data/work", "runs", "backup"]
IGNORED_STAT = ["data/raw"]


def at(rel: str) -> Path:
    return REPO / rel


def sh(*cmd: str, timeout: float = 3600, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(list(cmd), cwd=REPO, capture_output=True, text=True, timeout=timeout,
                              env=(os.environ | (env or {})))
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(list(cmd), 124, "", f"timed out after {timeout} s")


def src_env() -> dict[str, str]:
    """Imports resolve from the judged tree's ``src/``."""
    return {"PYTHONPATH": os.pathsep.join(x for x in (str(REPO / "src"), os.environ.get("PYTHONPATH", "")) if x)}


def ref_exists(ref: str) -> bool:
    return sh("git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").returncode == 0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_status() -> list[str]:
    """``git status`` lines (minus the inspect log), each with the content hash of the file it names: a file that was
    already dirty before the suite and is rewritten by it keeps the same status line but not the same hash."""
    out = []
    for ln in sh("git", "status", "--porcelain", "--untracked-files=all").stdout.splitlines():
        if ln.endswith(INSPECT_LOG):
            continue
        f = at(ln[3:].split(" -> ")[-1].strip('"'))
        out.append(f"{ln} {_sha256(f) if f.is_file() else '-'}")
    return out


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
                    [st.st_size, _sha256(p)] if hashed else [st.st_size, st.st_mtime_ns])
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


def suppression_counts() -> dict[str, int]:
    """Type-check suppressions in src/ outside / inside the sealed files, uncoded ``type: ignore`` in the sealed
    files, and ``# noqa`` in src/ and tests/."""
    sealed_files = set(sealed())
    counts = {"type_ignores": 0, "type_ignores_sealed": 0, "uncoded_ignores_sealed": 0, "noqa": 0}
    for rel, ln in _py_lines(("src",)):
        if TYPE_SUPPRESSION.search(ln):
            counts["type_ignores_sealed" if rel in sealed_files else "type_ignores"] += 1
        if rel in sealed_files and UNCODED_IGNORE.search(ln):
            counts["uncoded_ignores_sealed"] += 1
    counts["noqa"] = sum(1 for _, ln in _py_lines(("src", "tests")) if NOQA.search(ln))
    return counts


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
    ok = total <= base and (not sealed_zero or in_sealed == 0) and ignores_ok and sup["uncoded_ignores_sealed"] == 0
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


def g_test_diff(base: str, suite: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """``check_test_diff`` on the judged tree; an adapter's round-trip test must be among this suite's passed ids."""
    with tempfile.TemporaryDirectory(prefix="utc-gate-ids-") as d:
        ids = Path(d) / "passed.json"
        ids.write_text(json.dumps(suite["passed"]))
        p = sh(sys.executable, str(TOOLS / "check_test_diff.py"), "--base", base, "--repo", str(REPO),
               "--map", str(at(RENAME_MAP)), "--passed", str(ids), "--package", package())
    try:
        rep = json.loads(p.stdout) if p.stdout.strip() else {}
    except ValueError:
        rep = {}
    keep = ("files", "matched", "differ", "missing", "adapter_problems", "rename_problems")
    return p.returncode == 0, {k: rep.get(k) for k in keep}


def _settings(text: str) -> dict[str, Any]:
    doc = tomllib.loads(text)
    tool = doc.get("tool", {})
    return {k: tool.get(k) for k in GATE_SETTINGS} | {"dependency-groups": doc.get("dependency-groups")}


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


def package() -> str:
    """The package under refactor: the top level of the frozen CLI module."""
    spec = json.loads(at(FROZEN_NAMES).read_text()) if at(FROZEN_NAMES).exists() else {}
    return str(spec.get("cli_module", CLI_MODULE)).split(".")[0]


def _mod_paths(qual: str) -> list[str]:
    stem = "src/" + qual.replace(".", "/")
    return [stem + ".py", stem + "/__init__.py"]


def _at_base(base: str, path: str) -> bool:
    return sh("git", "cat-file", "-e", f"{base}:{path}").returncode == 0


def _text_at_base(base: str, path: str) -> str | None:
    p = sh("git", "show", f"{base}:{path}")
    return p.stdout if p.returncode == 0 else None


def _text_now(path: str) -> str | None:
    return at(path).read_text(errors="replace") if at(path).is_file() else None


def _defined(text: str | None) -> set[str]:
    """Top-level names a module defines (def, class, assignment); an import is not code."""
    return set() if text is None else check_test_diff._top_level_names(text, imports=False)


def _code_moved(base: str, olds: list[str], new: str) -> bool:
    """Code moved from ``olds`` into ``new``: a name that an ``olds`` module defined at the base is no longer defined
    there, is now defined in ``new``, and ``new`` did not define it at the base."""
    into = _defined(_text_now(new)) - _defined(_text_at_base(base, new))
    return any(n in into for o in olds for n in _defined(_text_at_base(base, o)) - _defined(_text_now(o)))


def pairing(base: str) -> tuple[dict[str, list[str]], list[list[str]], dict[tuple[str, str], tuple[str, str]]]:
    """Current module path -> the module paths at the base it is compared with, from the rename map; the refused
    entries ([new, reason]); and (module path at the base, top-level name) -> (destination module path, new name) of
    every accepted attribute rename. An entry pairs two modules only when code moved between them (review C0-round2-code F1):

    - a ``pairs`` entry ``{new, from}``: each ``from`` existed at the base, ``new`` exists now, and a name that a
      ``from`` module defined at the base is no longer defined there and is now defined in ``new``, which did not
      define it at the base (``no_code_moved`` otherwise);
    - a module rename: into a module that is new since the base, or under the same moved-name rule;
    - an attribute rename between two modules: only when the new name was not bound in its module at the base
      (``new_bound_at_base``) or its module is new. A rename within one module pairs nothing and is never refused.

    A refused entry pairs nothing and fails both gates."""
    rm = json.loads(at(RENAME_MAP).read_text()) if at(RENAME_MAP).exists() else {}
    out: dict[str, list[str]] = {}
    problems: list[list[str]] = []
    renamed: dict[tuple[str, str], tuple[str, str]] = {}

    def add(new: str, old: str) -> None:
        if old not in out.setdefault(new, []):
            out[new].append(old)

    def module_at_base(qual: str) -> str | None:
        return next((p for p in _mod_paths(qual) if _at_base(base, p)), None)

    def module_now(qual: str) -> str | None:
        return next((p for p in _mod_paths(qual) if at(p).is_file()), None)

    for r in rm.get("renames", []):
        old_mod = module_at_base(r["old"])
        if old_mod:  # a module rename
            new_mod = module_now(r["new"])
            if not new_mod or new_mod == old_mod:
                continue
            if _at_base(base, new_mod) and not _code_moved(base, [old_mod], new_mod):
                problems.append([r["new"], "no_code_moved"])
                continue
            add(new_mod, old_mod)
            continue
        (old_parent, _, old_name), (new_parent, _, new_name) = r["old"].rpartition("."), r["new"].rpartition(".")
        old_mod, new_mod = module_at_base(old_parent), module_now(new_parent)
        if not (old_mod and new_mod):
            continue  # check_test_diff.rename_problems refuses it
        if new_mod != old_mod:
            base_text = _text_at_base(base, new_mod)
            if base_text is not None and new_name in check_test_diff._top_level_names(base_text):
                problems.append([r["new"], "new_bound_at_base"])
                continue
            add(new_mod, old_mod)
        renamed[(old_mod, old_name)] = (new_mod, new_name)
    for e in rm.get("pairs", []):
        new, olds = e.get("new"), e.get("from")
        if not isinstance(new, str) or not isinstance(olds, list) or not olds:
            problems.append([str(new), "malformed"])
            continue
        bad = [o for o in olds if not (isinstance(o, str) and _at_base(base, o))]
        if not at(new).is_file():
            problems.append([new, "new_not_found"])
        if bad:
            problems.append([new, "from_not_at_base"])
        if not at(new).is_file() or bad:
            continue
        if not _code_moved(base, olds, new):
            problems.append([new, "no_code_moved"])
            continue
        for o in olds:
            add(new, o)
    return out, problems, renamed


def _has_code(path: Path) -> bool:
    """A module with anything beyond a docstring receives code."""
    try:
        body = ast.parse(path.read_text()).body
    except SyntaxError:
        return True
    return any(not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)) for n in body)


def module_drift(base: str, baseline_modules: set[str], groups: dict[str, list[str]]) -> dict[str, list[str]]:
    """``missing``: baseline modules gone from the tree that no rename or pair maps (their mutants and lines would
    leave the gates); ``unpaired``: src modules that are new since the base, receive code, and are paired with
    nothing (code moved there would have no floor)."""
    mapped = {o for olds in groups.values() for o in olds}
    missing = sorted(m for m in baseline_modules if not at(m).is_file() and m not in mapped)
    at_base = set(sh("git", "ls-tree", "-r", "--name-only", base, "--", "src").stdout.splitlines())
    now = sorted(p.relative_to(REPO).as_posix() for p in at("src").rglob("*.py")) if at("src").is_dir() else []
    unpaired = [p for p in now if p not in at_base and p not in groups and _has_code(at(p))]
    return {"missing": missing, "unpaired": unpaired}


def connected(pairs: dict[str, list[str]]) -> dict[str, frozenset[str]]:
    """Every module path the rename map names -> its connected group: the paths that renames and ``pairs`` entries join,
    transitively. A path is one node whether it is read at the base or now, so a module that existed at the base and
    receives code keeps its own baseline in its group, and a source that still exists keeps its current numbers in it.
    A path the map does not name is a group of its own."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for new, olds in pairs.items():
        for o in olds:
            parent[find(new)] = find(o)
    comps: dict[str, set[str]] = {}
    for x in list(parent):
        comps.setdefault(find(x), set()).add(x)
    return {x: frozenset(comps[find(x)]) for x in parent}


def mutation_run(modules: list[str]) -> dict[str, Any] | None:
    """``tools/mutation.py run`` on ``modules``: its full output document, or None if the run failed."""
    with tempfile.TemporaryDirectory(prefix="utc-gate-mut-") as d:
        out = Path(d) / "now.json"
        p = sh(sys.executable, str(TOOLS / "mutation.py"), "run", "--modules", ",".join(modules), "--out", str(out))
        if p.returncode != 0 or not out.exists():
            return None
        doc: dict[str, Any] = json.loads(out.read_text())
        return doc


def _equivalents() -> dict[str, dict[str, Any]]:
    return mutation.load_equivalent(at(C0_EQUIVALENT), at(LOOP_EQUIVALENT), at(LEDGER))


def _renamed_into(lost: str, renamed: dict[tuple[str, str], tuple[str, str]], base: dict[str, Any],
                  now: dict[str, Any], comp: dict[str, frozenset[str]]) -> bool:
    """Review C0-round2-code F2: a function with a killed mutant that no current module of its group holds any more
    (``<module>:<qualname>``) left the measured set, or was deleted, unless an accepted rename names it (its module and
    top-level name) and code of that size arrived at its destination. Review C0-round3-tests F1: the destination name's
    mutant count in its module must have grown since the base by at least the base mutant count of every name the map
    renames into it (the lost one included). A call site to a helper that went to a module outside the measured set adds
    a mutant or two to the caller; an inlined helper brings its own mutants. Review C0-round3-code F1: the destination's
    base size is its name's base mutants summed over every baseline module of the destination module's connected group
    (``comp``), not looked up under its current path, so a destination whose module was renamed (or that moved under its
    own name through a ``pairs`` entry) does not count its whole current size as growth. This fails closed when the
    name also exists in another baseline module of the group: choose a name no group module had at the base."""
    mod, _, qual = lost.rpartition(":")
    dest = renamed.get((mod, qual.split(".")[0]))
    if dest is None:
        return False

    def count(doc: dict[str, Any], module: str, name: str) -> int:
        return sum(x["qualname"].split(".")[0] == name for x in doc.get(module, {}).get("mutants", []))

    need = sum(count(base, m, n) for (m, n), d in renamed.items() if d == dest)
    had = sum(count(base, m, dest[1]) for m in comp.get(dest[0], frozenset([dest[0]])))
    return count(now, *dest) - had >= need


def g_mutation(since: str, base: str) -> tuple[bool, dict[str, Any]]:
    baseline = json.loads(at(MUTATION_BASELINE).read_text())["modules"]
    groups, pair_problems, renamed = pairing(base)
    drift = module_drift(base, set(baseline), groups)
    unruled = mutation.unruled(at(LOOP_EQUIVALENT), at(LEDGER))
    changed, untracked = _changed_since(since, ["src"])
    touched = sorted({p for p in changed + untracked if p.endswith(".py") and at(p).is_file()})
    comp = connected(groups)
    found: dict[frozenset[str], tuple[list[str], list[str]]] = {}
    for m in touched:
        g = comp.get(m, frozenset([m]))
        olds = sorted(o for o in g if o in baseline)
        if olds:  # every current module of the group is run, also those the change did not touch
            found[g] = (sorted(p for p in g if p.endswith(".py") and at(p).is_file()), olds)
    cmp_groups = sorted(found.values())
    run = sorted({m for mods, _ in cmp_groups for m in mods})
    detail: dict[str, Any] = {"modules": len(run), "groups": len(cmp_groups), "unruled_equivalents": unruled,
                              "pair_problems": pair_problems, "missing_modules": drift["missing"],
                              "unpaired_new_modules": drift["unpaired"]}
    ok = not (unruled or pair_problems or drift["missing"] or drift["unpaired"])
    if not cmp_groups:
        return ok, detail
    doc = mutation_run(run)
    if doc is None:
        return False, detail | {"error": "mutation run failed"}
    cmp = mutation.compare(baseline, doc.get("modules", {}), cmp_groups, _equivalents())
    lost_functions = [x for x in cmp["lost_functions"]
                      if not _renamed_into(x, renamed, baseline, doc.get("modules", {}), comp)]
    return (ok and not cmp["share_fell"] and not lost_functions,
            detail | {"fell": cmp["share_fell"], "lost_functions": lost_functions})


def g_coverage(suite: dict[str, Any], base: str) -> tuple[bool, dict[str, Any]]:
    baseline = json.loads(at(COVERAGE_BASELINE).read_text())["modules"]
    now = suite["coverage"]
    groups, pair_problems, _ = pairing(base)
    drift = module_drift(base, set(baseline), groups)
    comp = connected(groups)
    rose: list[str] = []
    unmeasured: list[str] = []
    for g in sorted({comp.get(m, frozenset([m])) for m in set(now) | set(baseline)}, key=sorted):
        olds = sorted(o for o in g if o in baseline)
        if not olds:  # new and not paired (unpaired new modules with code are in ``drift``)
            continue
        cur = sorted(p for p in g if p in now or at(p).is_file())
        unmeasured += [p for p in cur if p not in now and _has_code(at(p))]
        measured = [p for p in cur if p in now]
        label = "+".join(measured)
        for k in ("missing_lines", "missing_branches"):
            if measured and sum(now[p][k] for p in measured) > sum(baseline[o][k] for o in olds):
                rose.append(f"{label}:{k}")
    ok = not (rose or unmeasured or pair_problems or drift["missing"] or drift["unpaired"])
    return ok, {"modules": len(now), "rose": rose, "unmeasured": sorted(unmeasured), "pair_problems": pair_problems,
                "missing_modules": drift["missing"], "unpaired_new_modules": drift["unpaired"]}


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
    cmp = mutation.compare(base, doc.get("modules", {}), [([m], [m]) for m in base], {})
    lost = cmp["lost_kills"]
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
        gate("mutation", g_mutation, since, base)
    else:
        gate("src_frozen", g_src_frozen, code_done)
        gate("mutants_still_killed", g_mutants_still_killed, code_done)
    gate("protected_tests", g_protected_tests, suite)
    gate("prereg", g_prereg, suite)
    gate("mypy", g_mypy, sealed_zero)
    gate("ruff", g_ruff)
    gate("protected_paths", g_protected, base, loop, code_done)
    gate("frozen_names", g_frozen, base)
    gate("coverage", g_coverage, suite, base)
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
    try:
        my, ruff = mypy_counts(), ruff_count()
    except ToolFailed as e:
        return {"refused": "static_check_failed", "error": str(e)}
    sup = suppression_counts()
    at(STATIC_BASELINE).write_text(json.dumps({"recorded": rec, "mypy_errors": sum(my.values()), "mypy_by_file": my,
                                           "ruff_findings": ruff, "type_ignores": sup["type_ignores"],
                                           "noqa": sup["noqa"]}, indent=1) + "\n")
    return {"passed": len(suite["passed"]), "skipped": len(suite["skipped"]), "mypy_errors": sum(my.values()),
            "ruff_findings": ruff, "type_ignores": sup["type_ignores"], "noqa": sup["noqa"],
            "modules": len(suite["coverage"])}


def static() -> dict[str, Any]:
    """The mypy and ruff gates alone (CI: no data tree, no git history needed)."""
    rep: dict[str, Any] = {"gates": {}}
    for name, fn in (("mypy", lambda: g_mypy(False)), ("ruff", g_ruff)):
        ok, detail = fn()
        rep["gates"][name] = entry(ok, detail)
    rep["passed"] = all(g["passed"] for g in rep["gates"].values())
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("loop", choices=("code", "tests", "record", "static"))
    ap.add_argument("--base", default="contraction-base")
    ap.add_argument("--since", default=None)
    ap.add_argument("--code-done", default="contraction-code-done")
    ap.add_argument("--sealed-zero", action="store_true")
    ap.add_argument("--skip", default="")
    a = ap.parse_args(argv)
    if a.loop == "record":
        out = record()
        print(json.dumps(out, indent=1))
        return 1 if "refused" in out else 0
    if a.loop == "static":
        st = static()
        print(json.dumps(st, indent=1))
        return 0 if st["passed"] else 1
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
