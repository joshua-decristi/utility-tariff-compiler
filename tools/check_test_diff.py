#!/usr/bin/env python3
"""Frozen-test check (hillclimb v10 §12.3): the tests in the tree must equal the tests at ``contraction-base`` with the
committed rename map and the declared adapters applied, and nothing else.

Nobody edits a frozen test by hand: this script rewrites them. For every file under ``tests/`` at the base ref (``*.py``
and ``conftest.py``; golden files and fixtures are compared byte for byte), it applies ``contraction/rename_map.json``
and requires the result to equal the file in the working tree. A test file present at the base and missing now, or a
non-Python file that changed, fails. New files (not at the base) are allowed: new tests go in new files.

``contraction/rename_map.json`` (append-only; the gate checks entries are only added)::

    {"renames": [{"old": "tariff_compiler.devrun.m4score.summarize", "new": "tariff_compiler.runs.score.summarize"},
                 {"old": "tariff_compiler.devrun.m4score", "new": "tariff_compiler.runs.score"}],
     "adapters": [{"call": "tariff_compiler.runs.plan.validate", "arg": 0,
                   "wrap": "tariff_compiler.runs.plan.Plan.from_json",
                   "roundtrip_test": "tests/test_c1_adapters.py::test_plan_round_trip"},
                  {"call": "tariff_compiler.runs.plan.build", "result": "tariff_compiler.runs.plan.Plan.to_json",
                   "roundtrip_test": "tests/test_c1_adapters.py::test_plan_round_trip"}]}

A rename's ``old``/``new`` is a qualified name: a module (``pkg.mod``) or a module attribute (``pkg.mod.name``). Several
old names may map to one new one. The rewrite is syntactic and deterministic, on the test's own bindings:

* ``from M import a [as b]``: ``M.a`` renamed -> ``from N import x [as b]`` (``as a`` kept when the new name differs, so
  call sites are untouched); ``M`` renamed as a module -> ``from N import a``. One statement per target module, in the
  order the names first appear.
* ``import M [as b]`` / ``from P import m [as b]`` where the module is renamed -> the new module, binding kept.
* ``b.attr`` where ``b`` is bound to module ``M`` and ``M.attr`` is renamed to ``N.x``: ``b.x`` when ``N`` is
  ``M``'s new module; otherwise ``import N as _rn_<k>`` is added after the last top-level import and the access
  becomes ``_rn_<k>.x``.
* string attribute names: ``monkeypatch.setattr(b, "attr", ...)``, ``monkeypatch.delattr(b, "attr")``,
  ``getattr(b, "attr"...)``, ``hasattr(b, "attr")`` follow the same rule; ``monkeypatch.setattr("M.attr", ...)``
  strings are renamed as qualified names.
* adapters (not in the C0 tests, ``PROTECTED_NO_ADAPTERS``): every call of ``call`` (through any binding) gets its
  ``arg``-th positional argument wrapped in ``wrap(...)``, or the whole call wrapped in ``result(...)``. Each adapter
  must name a ``roundtrip_test`` that exists in the tree (a property test showing the round trip returns its input).

    uv run python tools/check_test_diff.py [--base contraction-base] [--map contraction/rename_map.json] [--write]

``--write`` writes the generated tests into the tree (that is how a refactor updates them). Output: counts and file
names only. Exit 0 iff every file matches.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
DEFAULT_MAP = REPO / "contraction" / "rename_map.json"
PROTECTED_NO_ADAPTERS = ("tests/test_c0_", "tests/c0_world.py", "tests/golden/", "tests/test_prereg.py")


@dataclass
class RenameMap:
    renames: dict[str, str] = field(default_factory=dict)
    adapters: list[dict[str, Any]] = field(default_factory=list)

    @staticmethod
    def load(path: Path) -> RenameMap:
        if not path.exists():
            return RenameMap()
        raw = json.loads(path.read_text())
        return RenameMap({r["old"]: r["new"] for r in raw.get("renames", [])}, list(raw.get("adapters", [])))

    def module_of(self, qual: str) -> str:
        """The new name of module ``qual`` (itself if not renamed)."""
        return self.renames.get(qual, qual)

    def attr(self, module: str, name: str) -> tuple[str, str]:
        """(new module, new name) of ``module.name``."""
        q = f"{module}.{name}"
        if q in self.renames:
            new = self.renames[q]
            mod, _, nm = new.rpartition(".")
            return mod, nm
        return self.module_of(module), name


class _Rewriter:
    def __init__(self, src: str, rmap: RenameMap, modules: set[str], adapters: bool) -> None:
        self.src, self.rmap, self.modules, self.use_adapters = src, rmap, modules, adapters
        self.lines = src.splitlines(keepends=True)
        self.offsets = [0]
        for ln in self.lines:
            self.offsets.append(self.offsets[-1] + len(ln))
        self.edits: list[tuple[int, int, int, str]] = []  # (start, end, priority: 0 = wraps the others, text)
        self.module_bindings: dict[str, str] = {}  # local name -> old module qualname
        self.name_bindings: dict[str, str] = {}  # local name -> old qualified attribute
        self.extra_imports: dict[str, str] = {}  # new module -> alias
        self.full_path: set[str] = set()  # names bound by ``import a.b`` (accessed by the full dotted path)
        self.tree = ast.parse(src)

    def _pos(self, lineno: int, col: int) -> int:
        return self.offsets[lineno - 1] + len(self.lines[lineno - 1].encode()[:col].decode(errors="ignore"))

    def _span(self, node: ast.AST) -> tuple[int, int]:
        return (self._pos(node.lineno, node.col_offset),  # type: ignore[attr-defined]
                self._pos(node.end_lineno, node.end_col_offset))  # type: ignore[attr-defined]

    def _alias_for(self, module: str) -> str:
        if module not in self.extra_imports:
            self.extra_imports[module] = f"_rn_{len(self.extra_imports)}"
        return self.extra_imports[module]

    def run(self) -> str:
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                self._import_from(node)
            elif isinstance(node, ast.Import):
                self._import(node)
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Attribute):
                self._attribute(node)
            elif isinstance(node, ast.Call):
                self._string_attr_call(node)
        if self.use_adapters:
            for node in ast.walk(self.tree):
                if isinstance(node, ast.Call):
                    self._adapter(node)
        out = self._apply()
        if self.extra_imports:
            out = self._add_imports(out)
        return out

    # imports -------------------------------------------------------------------------------------------------------
    def _import_from(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        groups: dict[str, list[str]] = {}
        changed = False
        for a in node.names:
            bind = a.asname or a.name
            qual = f"{mod}.{a.name}"
            if qual in self.modules:
                self.module_bindings[bind] = qual
                nmod, _, nname = self.rmap.module_of(qual).rpartition(".")
            else:
                self.name_bindings[bind] = qual
                nmod, nname = self.rmap.attr(mod, a.name)
            changed |= (nmod, nname) != (mod, a.name)
            groups.setdefault(nmod, []).append(nname if nname == bind else f"{nname} as {bind}")
        if not changed:
            return
        indent = " " * node.col_offset
        text = ("\n" + indent).join(f"from {m} import {', '.join(names)}" for m, names in groups.items())
        s, e = self._span(node)
        self.edits.append((s, e, 1, text))

    def _import(self, node: ast.Import) -> None:
        parts, changed = [], False
        for a in node.names:
            new = self.rmap.module_of(a.name)
            if a.asname:
                self.module_bindings[a.asname] = a.name
                parts.append(f"{new} as {a.asname}")
            else:
                top = a.name.split(".")[0]
                self.module_bindings[top] = top
                self.full_path.add(top)
                parts.append(new)
            changed |= new != a.name
        if changed:
            s, e = self._span(node)
            self.edits.append((s, e, 1, "import " + ", ".join(parts)))

    # attribute access ----------------------------------------------------------------------------------------------
    def _resolve(self, node: ast.expr) -> tuple[str, bool, str | None] | None:
        """(old qualified name, names a module, text naming the new module) for a binding or a dotted chain on one."""
        if isinstance(node, ast.Name):
            if node.id in self.module_bindings:
                old = self.module_bindings[node.id]
                return old, True, self.rmap.module_of(old) if node.id in self.full_path else node.id
            if node.id in self.name_bindings:
                return self.name_bindings[node.id], False, None
            return None
        if isinstance(node, ast.Attribute):
            r = self._resolve(node.value)
            if r is None or not r[1]:
                return None
            q = f"{r[0]}.{node.attr}"
            if q not in self.modules:
                return q, False, None
            new = self.rmap.module_of(q)
            if r[2] == self.rmap.module_of(r[0]):
                return q, True, new  # reached through a full dotted path (``import a.b``): the new full path
            if new.rpartition(".")[0] == self.rmap.module_of(r[0]):
                return q, True, f"{r[2]}.{new.rpartition('.')[2]}"
            return q, True, self._alias_for(new)
        return None

    def _ref_text(self, module_holder: str, old_module: str, attr: str) -> str:
        """Text for ``old_module.attr`` after the renames, reached through ``module_holder`` (the new module's text)."""
        nmod, nname = self.rmap.attr(old_module, attr)
        holder = module_holder if nmod == self.rmap.module_of(old_module) else self._alias_for(nmod)
        return f"{holder}.{nname}"

    def _attribute(self, node: ast.Attribute) -> None:
        r = self._resolve(node.value)
        if r is None or not r[1] or r[2] is None:
            return
        me = self._resolve(node)
        text = me[2] if me is not None and me[1] and me[2] is not None else self._ref_text(r[2], r[0], node.attr)
        s, e = self._span(node)
        if self.src[s:e] != text:
            self.edits.append((s, e, 1, text))

    def _string_attr_call(self, node: ast.Call) -> None:
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
        if name not in ("setattr", "delattr", "getattr", "hasattr") or not node.args:
            return
        first = node.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str) and "." in first.value:
            mod, _, attr = first.value.rpartition(".")
            nmod, nname = self.rmap.attr(mod, attr)
            if (nmod, nname) != (mod, attr):
                s, e = self._span(first)
                self.edits.append((s, e, 1, json.dumps(f"{nmod}.{nname}")))
            return
        if len(node.args) < 2 or not (isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
            return
        r = self._resolve(first)
        if r is None or not r[1] or r[2] is None:
            return
        holder, _, nname = self._ref_text(r[2], r[0], node.args[1].value).rpartition(".")
        s, e = self._span(first)
        if self.src[s:e] != holder:
            self.edits.append((s, e, 1, holder))
        s, e = self._span(node.args[1])
        if node.args[1].value != nname:
            self.edits.append((s, e, 1, json.dumps(nname)))

    # adapters ------------------------------------------------------------------------------------------------------
    def _callee(self, node: ast.Call) -> str | None:
        r = self._resolve(node.func)
        if r is None or r[1]:
            return None
        mod, _, nm = r[0].rpartition(".")
        nmod, nname = self.rmap.attr(mod, nm)
        return f"{nmod}.{nname}"

    def _wrap_ref(self, qual: str) -> str:
        """``alias.Rest`` for ``pkg.mod.Class.method``: the longest prefix that is a module gets an import alias."""
        parts = qual.split(".")
        i = next((i for i in range(len(parts) - 1, 0, -1) if ".".join(parts[:i]) in self.modules), len(parts) - 1)
        return f"{self._alias_for('.'.join(parts[:i]))}.{'.'.join(parts[i:])}"

    def _adapter(self, node: ast.Call) -> None:
        callee = self._callee(node)
        if callee is None:
            return
        for ad in self.rmap.adapters:
            if ad["call"] != callee:
                continue
            if "arg" in ad and ad["arg"] < len(node.args):
                s, e = self._span(node.args[ad["arg"]])
                self.edits.append((s, e, 0, f"{self._wrap_ref(ad['wrap'])}(\x00BODY\x00)"))
            if "result" in ad:
                s, e = self._span(node)
                self.edits.append((s, e, 0, f"{self._wrap_ref(ad['result'])}(\x00BODY\x00)"))

    # applying ------------------------------------------------------------------------------------------------------
    def _apply(self) -> str:
        return self._render(0, len(self.src), sorted(set(self.edits), key=lambda x: (x[0], -x[1], x[2])))

    def _render(self, start: int, end: int, edits: list[tuple[int, int, int, str]]) -> str:
        """Source ``[start, end)`` with the outermost edits applied; a wrap's ``\x00BODY\x00`` is its span rendered
        with the edits inside it."""
        out, pos, i = [], start, 0
        while i < len(edits):
            s, e, _, text = edits[i]
            inner = []
            j = i + 1
            while j < len(edits) and edits[j][0] < e:
                inner.append(edits[j])
                j += 1
            if "\x00BODY\x00" in text:
                text = text.replace("\x00BODY\x00", self._render(s, e, inner))
            out += [self.src[pos:s], text]
            pos, i = e, j
        out.append(self.src[pos:end])
        return "".join(out)

    def _add_imports(self, text: str) -> str:
        tree = ast.parse(text)
        last = 0
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                last = node.end_lineno or last
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and last == 0:
                continue
            elif last:
                break
        lines = text.splitlines(keepends=True)
        added = "".join(f"import {m} as {a}\n" for m, a in self.extra_imports.items())
        return "".join(lines[:last]) + added + "".join(lines[last:])


def rewrite(src: str, rmap: RenameMap, modules: set[str], *, adapters: bool = True) -> str:
    if not rmap.renames and not (adapters and rmap.adapters):
        return src
    return _Rewriter(src, rmap, modules, adapters).run()


# --- git and the check ----------------------------------------------------------------------------------------------

def _git(*args: str, repo: Path = REPO) -> bytes:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, check=True, timeout=120).stdout


def base_files(base: str, repo: Path = REPO) -> list[str]:
    return [p for p in _git("ls-tree", "-r", "--name-only", base, "--", "tests", repo=repo).decode().splitlines() if p]


def known_modules(rmap: RenameMap, base_mods: set[str], repo: Path = REPO) -> set[str]:
    """Every module qualname under src/ now and at the base, plus the target of every rename whose source is a module
    and the module part of every renamed attribute."""
    mods = set(base_mods)
    src = repo / "src"
    for p in src.rglob("*.py"):
        parts = list(p.relative_to(src).with_suffix("").parts)
        mods.add(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    for old, new in rmap.renames.items():
        mods.add(new if old in base_mods else new.rpartition(".")[0])
    return mods


def check(base: str, map_path: Path, write: bool = False, repo: Path = REPO) -> dict[str, Any]:
    rmap = RenameMap.load(map_path)
    modules = known_modules(rmap, _base_modules(base, repo), repo)
    report: dict[str, Any] = {"base": base, "files": 0, "matched": 0, "differ": [], "missing": [],
                              "adapter_problems": []}
    for ad in rmap.adapters:
        test_file, _, test_name = ad.get("roundtrip_test", "").partition("::")
        tf = repo / test_file
        if not test_name or not tf.exists() or f"def {test_name}(" not in tf.read_text():
            report["adapter_problems"].append(ad.get("call"))
    for rel in base_files(base, repo):
        report["files"] += 1
        old = _git("show", f"{base}:{rel}", repo=repo)
        now = repo / rel
        if rel.endswith(".py"):
            want = rewrite(old.decode(), rmap, modules, adapters=not rel.startswith(PROTECTED_NO_ADAPTERS)).encode()
        else:
            want = old
        if write and rel.endswith(".py"):
            now.write_bytes(want)
        if not now.exists():
            report["missing"].append(rel)
        elif now.read_bytes() != want:
            report["differ"].append(rel)
        else:
            report["matched"] += 1
    report["passed"] = not (report["differ"] or report["missing"] or report["adapter_problems"])
    return report


def _base_modules(base: str, repo: Path) -> set[str]:
    out = set()
    for p in _git("ls-tree", "-r", "--name-only", base, "--", "src", repo=repo).decode().splitlines():
        if p.endswith(".py"):
            parts = p[len("src/"):-3].split("/")
            if parts[-1] == "__init__":
                parts = parts[:-1]
            out.add(".".join(parts))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default="contraction-base")
    ap.add_argument("--map", type=Path, default=DEFAULT_MAP)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    rep = check(a.base, a.map, a.write)
    print(json.dumps(rep, indent=1))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
