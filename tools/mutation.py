#!/usr/bin/env python3
"""Mutation harness (hillclimb v10 §12.1 G): mutmut 3 over every load-bearing module, on a copy of the tree.

The working tree is never modified (apart from the baseline file this script is asked to write). The copy holds the
tracked and untracked-but-not-ignored files of the working tree, without ``tests/test_prereg.py`` (the hash-pin tests
would kill every mutant in a sealed file without testing anything) and without anything git ignores, so no ``.env``,
response cache, ledger or raw document is in it. ``UTC_ROOT`` points at the copy, so the code's data root is the copy's
empty ``data/``; ``UTC_ALLOW_PAID`` and ``OPENROUTER_API_KEY`` are removed from the environment, and the suite's
conftest refuses the network.

A module's run is complete (every mutant mutmut generates for it), never sampled. Each mutant is recorded with the
qualified name of the function or class method that contains it (mutmut's mangled key ``x_func`` /
``xǁClassǁmethod``), its mutmut ordinal inside that function, the 12-character hash of the function's source, and its
status. ``killed`` covers mutmut's killed and timeout outcomes; every other outcome (survived, no tests, suspicious)
counts as not killed. A mutant whose worker failed outside the tests (exit 35, a harness error under load) is re-run by
name, up to three rounds, before it is recorded, so two runs of one tree agree (``agree``); the rounds' sizes are
reported as ``worker_error_retries`` and any left at 35 as ``worker_errors_left``.

Survivors that no test could kill are listed with a reason in ``tools/mutation_equivalent.json`` (C0) or, during the
loops, ``contraction/equivalent-mutants.json``; both are keyed by module path and ``<qualname>#<ordinal>``. §12.2: only
ruled entries of the loop file stop counting. A loop entry is ``{"ruling": "M<k>", "reason": "..."}`` and counts only if
the scorecard ledger (``.agent/project/contraction-ledger.json``, written by ``tools/scorecard.py rule-mutant``) holds
ruling ``M<k>`` for that same module and mutant with the outcome ``equivalent``. Any other loop entry is ``unruled``: it
does not leave the denominator, and the mutation gate fails while it is there.

``compare`` is the one comparison of a current run with a baseline (the gate's ``mutation`` and
``mutants_still_killed`` call it): per module, or per group of modules the rename map connects (every current and every
baseline module of the group pooled, a module that existed at the base included with its own baseline), the killed
share (ruled equivalents not counted) must not fall, and every baseline-killed mutant (qualname#ordinal + function hash)
must still be killed; a mutant missing from the current run counts as lost.

    uv run python tools/mutation.py run [--modules a.py,b.py] [--out docs/mutation-baseline.json] [--max-children N]
    uv run python tools/mutation.py agree --module src/tariff_compiler/llm/cache.py   # run twice, compare
    uv run python tools/mutation.py compare --baseline docs/mutation-baseline.json --current FILE [--modules ...]

Output is counts and qualified names only.
"""

from __future__ import annotations

import argparse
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
C0_EQUIVALENT = REPO / "tools" / "mutation_equivalent.json"  # C0's list: every entry has a class and a reason
LOOP_EQUIVALENT = REPO / "contraction" / "equivalent-mutants.json"  # the loops': an entry counts only when ruled
LEDGER = REPO / ".agent" / "project" / "contraction-ledger.json"  # tools/scorecard.py state (mutant rulings)
EXCLUDED_TESTS = ["tests/test_prereg.py"]

# §12.1 G: the ledger, client guard and cache; the scoring contract and canonicalization; the GT-R filter, lexicon and
# split; the IR and its mutation library; the verifiers; selection and the orchestrator; the three runners and the plan
# validators; compiler/baselines.py and compiler/prompt.py; viewer.py, holdout.py, the log scrubber (obs.py); gtp/.
LOAD_BEARING = [
    "src/tariff_compiler/llm/ledger.py",
    "src/tariff_compiler/llm/client.py",
    "src/tariff_compiler/llm/cache.py",
    "src/tariff_compiler/llm/models.py",
    "src/tariff_compiler/engine/contract.py",
    "src/tariff_compiler/engine/canon.py",
    "src/tariff_compiler/bench/gtr.py",
    "src/tariff_compiler/bench/lexicon.py",
    "src/tariff_compiler/bench/split.py",
    "src/tariff_compiler/ir/model.py",
    "src/tariff_compiler/ir/importer.py",
    "src/tariff_compiler/ir/expand.py",
    "src/tariff_compiler/ir/project.py",
    "src/tariff_compiler/ir/mutate.py",
    "src/tariff_compiler/verify/v1.py",
    "src/tariff_compiler/verify/v2.py",
    "src/tariff_compiler/verify/v5.py",
    "src/tariff_compiler/orchestrator/select.py",
    "src/tariff_compiler/orchestrator/machine.py",
    "src/tariff_compiler/spike/run.py",
    "src/tariff_compiler/devrun/run.py",
    "src/tariff_compiler/devrun/m4run.py",
    "src/tariff_compiler/bench/plan.py",
    "src/tariff_compiler/devrun/plan.py",
    "src/tariff_compiler/devrun/m4plan.py",
    "src/tariff_compiler/devrun/b3.py",
    "src/tariff_compiler/compiler/baselines.py",
    "src/tariff_compiler/compiler/prompt.py",
    "src/tariff_compiler/viewer.py",
    "src/tariff_compiler/holdout.py",
    "src/tariff_compiler/obs.py",
    "src/tariff_compiler/gtp/ops.py",
    "src/tariff_compiler/gtp/e5.py",
]

KILLED = {1, 3, 36, 24, -24, 152, 255}  # mutmut: killed, pytest internal error, timeouts
# mutmut's worker exits 35 ("suspicious") when it fails outside the tests (e.g. a fork or import error under load): a
# harness error, not a verdict on the mutant. Those mutants are re-run by name, up to WORKER_ERROR_RETRIES rounds, so
# two runs of the same tree record the same verdicts; any still at 35 afterwards count as not killed and are reported.
WORKER_ERROR = 35
WORKER_ERROR_RETRIES = 3
_KEY = re.compile(r"^(?P<mod>.+)\.x(?:ǁ(?P<cls>[^ǁ]+)ǁ|_)(?P<fn>.+?)__mutmut_(?P<n>\d+)$")


def _files(repo: Path) -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=repo,
                         capture_output=True, check=True, timeout=60).stdout
    return sorted({p for p in out.decode().split("\0") if p})


def build_copy(repo: Path, dest: Path) -> None:
    """The tree as git sees it (ignored files never copied), minus the excluded tests."""
    for rel in _files(repo):
        src = repo / rel
        if rel in EXCLUDED_TESTS or not src.is_file() or rel.startswith(("data/", "backup/")):
            continue
        dst = dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def harness_env(copy: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("UTC_ALLOW_PAID", "OPENROUTER_API_KEY", "UTC_WRITE_GOLDEN")}
    return env | {"UTC_ROOT": str(copy), "PYTHONDONTWRITEBYTECODE": "1"}  # golden files compared, never rewritten


def parse_key(key: str) -> dict[str, Any]:
    m = _KEY.match(key)
    if m is None:
        raise ValueError(f"unrecognized mutmut key {key!r}")
    qual = f"{m['cls']}.{m['fn']}" if m["cls"] else m["fn"]
    return {"module": m["mod"], "qualname": qual, "ordinal": int(m["n"])}


def collect(copy: Path, modules: list[str]) -> dict[str, Any]:
    """Per module: every mutant with its qualified name, ordinal, function hash and killed flag."""
    out: dict[str, Any] = {}
    for mod in modules:
        meta_path = copy / "mutants" / (mod + ".meta")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"exit_code_by_key": {}}
        hashes = meta.get("hash_by_function_name", {})
        rows = []
        for key, code in sorted(meta["exit_code_by_key"].items()):
            k = parse_key(key)
            mangled = key.rsplit(".", 1)[1].rsplit("__mutmut_", 1)[0]
            rows.append({"id": f"{k['qualname']}#{k['ordinal']}", "qualname": k["qualname"], "ordinal": k["ordinal"],
                         "function_sha": hashes.get(mangled), "exit_code": code, "killed": code in KILLED})
        rows.sort(key=lambda r: (r["qualname"], r["ordinal"]))
        out[mod] = {"total": len(rows), "killed": sum(r["killed"] for r in rows), "mutants": rows}
    return out


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


def _ruled(module: str, mutant: str, entry: Any, rulings: dict[str, Any]) -> bool:
    """A loop entry counts only if it names a ledger ruling on this very module and mutant that found it equivalent."""
    r = rulings.get(entry.get("ruling")) if isinstance(entry, dict) else None
    return isinstance(r, dict) and r.get("module") == module and r.get("mutant") == mutant and \
        r.get("outcome") == "equivalent"


def unruled(loop: Path = LOOP_EQUIVALENT, ledger: Path = LEDGER) -> list[str]:
    """``module:mutant`` of every loop entry with no matching equivalent ruling in the ledger."""
    rulings = _read(ledger).get("mutant_rulings", {})
    return sorted(f"{mod}:{mid}" for mod, entries in _read(loop).get("modules", {}).items()
                  for mid, e in entries.items() if not _ruled(mod, mid, e, rulings))


def load_equivalent(c0: Path = C0_EQUIVALENT, loop: Path = LOOP_EQUIVALENT,
                    ledger: Path = LEDGER) -> dict[str, dict[str, Any]]:
    """Module -> mutant -> reason: every C0 entry, and the loop entries that a ruling backs (unruled ones dropped)."""
    eq: dict[str, dict[str, Any]] = {}
    for mod, entries in _read(c0).get("modules", {}).items():
        eq.setdefault(mod, {}).update(entries)
    rulings = _read(ledger).get("mutant_rulings", {})
    for mod, entries in _read(loop).get("modules", {}).items():
        eq.setdefault(mod, {}).update({m: e for m, e in entries.items() if _ruled(mod, m, e, rulings)})
    return eq


def summarize(result: dict[str, Any], eq: dict[str, dict[str, Any]]) -> dict[str, Any]:
    mods = {}
    for mod, r in result.items():
        e = eq.get(mod, {})
        survivors = [m["id"] for m in r["mutants"] if not m["killed"]]
        unresolved = [s for s in survivors if s not in e]
        counted = r["total"] - sum(1 for s in survivors if s in e)
        mods[mod] = {"total": r["total"], "killed": r["killed"], "equivalent": len(survivors) - len(unresolved),
                     "unresolved_survivors": len(unresolved),
                     "killed_share": round(r["killed"] / counted, 4) if counted else 1.0}
    return mods


def worker_errors(copy: Path, modules: list[str]) -> list[str]:
    """mutmut keys of the mutants whose last run ended in a worker error (exit 35), not a test verdict."""
    keys: list[str] = []
    for mod in modules:
        meta_path = copy / "mutants" / (mod + ".meta")
        if meta_path.exists():
            codes = json.loads(meta_path.read_text())["exit_code_by_key"]
            keys += [k for k, c in codes.items() if c == WORKER_ERROR]
    return sorted(keys)


def _mutmut(copy: Path, args: list[str]) -> None:
    p = subprocess.run([sys.executable, "-m", "mutmut", "run", *args], cwd=copy, env=harness_env(copy),
                       capture_output=True, text=True, timeout=6 * 3600)
    if p.returncode != 0:
        tail = "\n".join((p.stdout + p.stderr).splitlines()[-30:])
        raise RuntimeError(f"mutmut exited {p.returncode}:\n{tail}")


def run(modules: list[str], max_children: int | None,
        keep: Path | None = None) -> tuple[dict[str, Any], float, list[int]]:
    """Per-module results, seconds, and the number of worker-error mutants re-run in each retry round."""
    work = keep or Path(tempfile.mkdtemp(prefix="utc-mutation-"))
    copy = work / "tree"
    try:
        build_copy(REPO, copy)
        _configure(copy, modules)
        opts = [f"--max-children={max_children}"] if max_children else []
        t0 = time.monotonic()
        _mutmut(copy, opts)
        retried = []
        for _ in range(WORKER_ERROR_RETRIES):
            again = worker_errors(copy, modules)
            if not again:
                break
            retried.append(len(again))
            _mutmut(copy, opts + again)
        took = time.monotonic() - t0
        result = collect(copy, modules)
        for mod in modules:
            result[mod]["worker_errors_left"] = sum(m["exit_code"] == WORKER_ERROR for m in result[mod]["mutants"])
        return result, took, retried
    finally:
        if keep is None:
            shutil.rmtree(work, ignore_errors=True)


def _configure(copy: Path, modules: list[str]) -> None:
    """Point the copy's committed ``[tool.mutmut]`` settings at the modules of this run."""
    py = copy / "pyproject.toml"
    text = py.read_text()
    only = "only_mutate = [" + ", ".join(json.dumps(m) for m in modules) + "]"
    text, n = re.subn(r"(?m)^only_mutate = \[.*\]$", only, text)
    if n != 1:
        raise RuntimeError("pyproject.toml [tool.mutmut] must hold exactly one only_mutate line")
    py.write_text(text)


def compare(base: dict[str, Any], cur: dict[str, Any], groups: list[tuple[list[str], list[str]]],
            eq: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The one comparison of a current run with a baseline. ``groups``: (current modules, baseline modules) pairs: a
    module alone is ``([m], [m])``; a group the rename map connects holds every current module and every baseline
    module of it (a module that existed at the base is in both lists). Per group, labelled by its current modules
    joined with ``+``: the pooled baseline share and the pooled current share (ruled equivalents not counted);
    ``share_fell`` lists the groups whose share fell or of which the run left a module out; ``lost_kills`` lists
    ``<baseline module>:<id>`` of every baseline-killed mutant that is not killed now in any current module of its group
    (matched by qualname#ordinal and function hash; missing now = lost); ``lost_functions`` lists
    ``<baseline module>:<qualname>`` of every qualname that holds a baseline-killed mutant and has no mutant in any
    current module of its group (the function left the measured set, or was deleted or renamed). Shares are compared as
    exact fractions."""
    sb = summarize(base, eq)
    report: dict[str, Any] = {"modules": {}, "share_fell": [], "lost_kills": [], "lost_functions": []}
    for mods, olds in sorted(groups):
        label = "+".join(mods)
        olds = [o for o in olds if o in base]
        killed = sum(base[o]["killed"] for o in olds)
        counted = sum(base[o]["total"] - sb[o]["equivalent"] for o in olds)
        share_base = round(killed / counted, 4) if counted else 1.0
        present = [m for m in mods if m in cur]
        now: dict[tuple[str, str], bool] = {}
        for m in present:
            for x in cur[m]["mutants"]:
                now[(x["id"], x["function_sha"])] = now.get((x["id"], x["function_sha"]), False) or x["killed"]
        lost = [f"{o}:{m['id']}" for o in olds for m in base[o]["mutants"]
                if m["killed"] and now.get((m["id"], m["function_sha"])) is not True]
        quals = {x["qualname"] for m in present for x in cur[m]["mutants"]}
        gone = sorted({f"{o}:{m['qualname']}" for o in olds for m in base[o]["mutants"]
                       if m["killed"] and m["qualname"] not in quals})
        share_now = None
        fell = True
        if mods and len(present) == len(mods):
            sn = summarize({m: cur[m] for m in mods}, eq)
            k_now = sum(cur[m]["killed"] for m in mods)
            c_now = sum(cur[m]["total"] - sn[m]["equivalent"] for m in mods)
            share_now = round(k_now / c_now, 4) if c_now else 1.0
            # exact fractions, not the rounded shares (review C0-round2-code N4); an empty side is a share of 1
            if not c_now:
                fell = False
            elif not counted:
                fell = k_now < c_now
            else:
                fell = k_now * counted < killed * c_now
        report["modules"][label] = {"baseline": olds, "share_base": share_base, "share_now": share_now,
                                    "share_fell": fell, "lost_kills": len(lost)}
        report["share_fell"] += [label] if fell else []
        report["lost_kills"] += lost
        report["lost_functions"] += gone
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--modules", default="")
    r.add_argument("--out", type=Path, default=None)
    r.add_argument("--max-children", type=int, default=None)
    r.add_argument("--keep", type=Path, default=None, help="work directory to keep (must not exist or be empty)")
    a1 = sub.add_parser("agree")
    a1.add_argument("--module", required=True)
    a1.add_argument("--max-children", type=int, default=None)
    c = sub.add_parser("compare")
    c.add_argument("--baseline", type=Path, required=True)
    c.add_argument("--current", type=Path, required=True)
    c.add_argument("--modules", default="")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        modules = [m for m in a.modules.split(",") if m] or LOAD_BEARING
        result, took, retried = run(modules, a.max_children, a.keep)
        doc = {"tool": "mutmut", "excluded_tests": EXCLUDED_TESTS, "seconds": round(took, 1),
               "worker_error_retries": retried,
               "summary": summarize(result, load_equivalent()), "modules": result}
        if a.out:
            a.out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        print(json.dumps({"seconds": doc["seconds"], "worker_error_retries": retried, "summary": doc["summary"]},
                         indent=1, sort_keys=True))
        return 0
    if a.cmd == "agree":
        first, t1, _ = run([a.module], a.max_children)
        second, t2, _ = run([a.module], a.max_children)
        k1 = {m["id"]: m["killed"] for m in first[a.module]["mutants"]}
        k2 = {m["id"]: m["killed"] for m in second[a.module]["mutants"]}
        out = {"module": a.module, "mutants": [len(k1), len(k2)], "killed": [sum(k1.values()), sum(k2.values())],
               "disagree": sorted(i for i in set(k1) | set(k2) if k1.get(i) != k2.get(i)),
               "seconds": [round(t1, 1), round(t2, 1)]}
        out["agree"] = not out["disagree"] and len(k1) == len(k2)
        print(json.dumps(out, indent=1))
        return 0 if out["agree"] else 1
    base = json.loads(a.baseline.read_text())["modules"]
    cur = json.loads(a.current.read_text())["modules"]
    mods = [m for m in a.modules.split(",") if m] or sorted(base)
    rep = compare(base, cur, [([m], [m]) for m in mods], load_equivalent())
    rep["unruled_equivalents"] = unruled()
    rep["passed"] = not (rep["share_fell"] or rep["lost_kills"] or rep["unruled_equivalents"])
    rep["lost_kills"] = rep["lost_kills"][:50]
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
