#!/usr/bin/env python3
"""Annotations-only proof for the sealed files (hillclimb v10 §12.7, C2).

Parses the old and the new version of each file, removes exactly the allowed items from both, refuses the disallowed
ones, and requires the two remaining trees to be equal (``ast.dump``, so comments and formatting never count).

Allowed (removed before comparing):
* an annotation on a function or method signature (argument, ``*args``, ``**kwargs``, return), added or changed;
* an annotation on an existing assignment **inside a function** that has a value (``x: T = v`` compares as ``x = v``);
* ``from typing import TYPE_CHECKING``;
* ``if TYPE_CHECKING:`` blocks that hold only imports;
* comments, including ``# type: ignore[code]`` (invisible to the AST).

Refused (each named in the output):
* ``class_level_change``: any difference in a class body's own statements, including dataclass and model fields
  (class-level annotations are never removed, so a changed field shows as a difference);
* ``cast_added``: a call to ``cast`` or ``typing.cast`` that the old file does not have as often;
* ``bare_annotation``: a new annotation with no value (``x: T``) inside a function;
* ``type_checking_non_import``: an ``if TYPE_CHECKING:`` block holding anything but imports;
* ``new_import``: any other import that the old file does not have;
* ``trees_differ``: anything else (logic, control flow, values, names).

    uv run python tools/annotations_only.py OLD_REF [FILE ...]   # default: the 15 sealed files of prereg/hashes.json

Compares ``git show OLD_REF:FILE`` with the working tree. Prints one line per file and a verdict; exit 0 iff every file
is annotations-only. Its output goes in the C2 amendment.
"""

from __future__ import annotations

import ast
import copy
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")


def _imports(tree: ast.AST) -> Counter[str]:
    c: Counter[str] = Counter()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            c[ast.dump(n)] += 1
    return c


def _casts(tree: ast.AST) -> int:
    return sum(1 for n in ast.walk(tree) if isinstance(n, ast.Call) and (
        (isinstance(n.func, ast.Name) and n.func.id == "cast") or
        (isinstance(n.func, ast.Attribute) and n.func.attr == "cast")))


class _Strip(ast.NodeTransformer):
    """Removes the allowed items. Records refusals found while stripping."""

    def __init__(self) -> None:
        self.refusals: list[str] = []
        self.depth = 0  # function nesting

    def _strip_args(self, a: ast.arguments) -> None:
        for arg in [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg]:
            if arg is not None:
                arg.annotation = None

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self._strip_args(node.args)
        node.returns = None
        node.type_comment = None
        self.depth += 1
        self.generic_visit(node)
        self.depth -= 1
        return node

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        depth, self.depth = self.depth, 0  # a class body's own statements are class level, even inside a function
        self.generic_visit(node)
        self.depth = depth
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        if self.depth == 0:
            return node  # class or module level: kept, so any change is a difference
        if node.value is None:
            self.refusals.append(f"bare_annotation:{node.lineno}")
            return node
        return ast.copy_location(ast.Assign(targets=[node.target], value=node.value), node)

    def visit_If(self, node: ast.If) -> ast.AST | None:
        if _is_type_checking(node.test):
            if not all(isinstance(s, (ast.Import, ast.ImportFrom)) for s in node.body) or node.orelse:
                self.refusals.append(f"type_checking_non_import:{node.lineno}")
                return node
            return None
        self.generic_visit(node)
        return node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.AST | None:
        if node.module == "typing" and [a.name for a in node.names] == ["TYPE_CHECKING"]:
            return None
        if node.module == "typing" and "TYPE_CHECKING" in [a.name for a in node.names]:
            node.names = [a for a in node.names if a.name != "TYPE_CHECKING"]
        return node


def strip(src: str) -> tuple[ast.Module, list[str]]:
    tree = ast.parse(src)
    s = _Strip()
    out = s.visit(copy.deepcopy(tree))
    ast.fix_missing_locations(out)
    return out, s.refusals


def _class_bodies(tree: ast.AST) -> list[str]:
    return [ast.dump(ast.Module(body=[s for s in n.body if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef,
                                                                                 ast.ClassDef))], type_ignores=[]))
            for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]


def compare(old_src: str, new_src: str) -> list[str]:
    """Refusal codes ([] = annotations only)."""
    old_tree, new_tree = ast.parse(old_src), ast.parse(new_src)
    so, _ = strip(old_src)
    sn, refusals = strip(new_src)
    out = list(refusals)
    if _casts(new_tree) > _casts(old_tree):
        out.append("cast_added")
    if _class_bodies(old_tree) != _class_bodies(new_tree):
        out.append("class_level_change")
    new_imports = _imports(sn) - _imports(so)
    if new_imports:
        out.append("new_import")
    if not out and ast.dump(so) != ast.dump(sn):
        out.append("trees_differ")
    return out


def sealed_files(repo: Path = REPO) -> list[str]:
    return sorted(json.loads((repo / "prereg" / "hashes.json").read_text())["sources"])


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: annotations_only.py OLD_REF [FILE ...]", file=sys.stderr)
        return 2
    ref, files = args[0], args[1:] or sealed_files()
    ok = True
    for f in files:
        old = subprocess.run(["git", "show", f"{ref}:{f}"], cwd=REPO, capture_output=True, check=True,
                             timeout=60).stdout.decode()
        refused = compare(old, (REPO / f).read_text())
        ok &= not refused
        print(f"{f}: {'annotations only' if not refused else 'REFUSED ' + ','.join(refused)}")
    print("verdict:", "annotations only" if ok else "REFUSED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
