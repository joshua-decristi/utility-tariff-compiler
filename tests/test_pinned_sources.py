"""The pinned filter, split and scoring sources may have their comments and docstrings reworded, never their code.

``tests/test_prereg.py`` pins each file's bytes, so any edit there needs an amendment. This test says what kind of
edit it was: each file's syntax tree with docstrings removed (comments never reach the tree, and line numbers are not
compared) must equal the tree of the same file at ``REFERENCE``, the last commit whose pinned code was ratified. A
change to code fails here even when its amendment updated the byte hash.
"""

from __future__ import annotations

import ast
import subprocess

import pytest

from tariff_compiler import paths, prereg

REFERENCE = "contraction-done"  # move only with an amendment that changes pinned code


def code_only(source: str) -> str:
    """``ast.dump`` of ``source`` with every module, class and function docstring removed."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:]
    return ast.dump(tree)


def _at_reference(path: str) -> str:
    out = subprocess.run(["git", "show", f"{REFERENCE}:{path}"], cwd=paths.ROOT, capture_output=True, text=True,
                         timeout=30)
    assert out.returncode == 0, f"cannot read {path} at {REFERENCE}: {out.stderr.strip()}"
    return out.stdout


@pytest.mark.parametrize("path", prereg.SOURCES)
def test_pinned_source_code_is_unchanged_since_the_reference(path):
    now = (paths.ROOT / path).read_text()
    assert code_only(now) == code_only(_at_reference(path)), f"{path}: code changed since {REFERENCE}, not only prose"


ORIGINAL = '''"""Module doc."""
X = 1  # a comment


def f(a):
    """Function doc."""
    return a + X


class C:
    """Class doc."""

    def g(self):
        return "a string that is not a docstring"
'''


@pytest.mark.parametrize("edited", [
    ORIGINAL.replace("Module doc.", "Reworded module doc,\nnow on two lines."),
    ORIGINAL.replace("# a comment", "# another comment"),
    ORIGINAL.replace('"""Function doc."""', '"""Function doc,\n    reworded."""'),
    ORIGINAL.replace('    """Class doc."""\n', ""),
])
def test_prose_edits_leave_the_code_equal(edited):
    assert edited != ORIGINAL
    assert code_only(edited) == code_only(ORIGINAL)


@pytest.mark.parametrize("edited", [
    ORIGINAL.replace("X = 1", "X = 2"),
    ORIGINAL.replace("return a + X", "return a - X"),
    ORIGINAL.replace("a string that is not a docstring", "a reworded string"),
    ORIGINAL.replace('"""Function doc."""\n    return', '"""Function doc."""\n    a = a\n    return'),
])
def test_code_edits_are_seen(edited):
    assert edited != ORIGINAL
    assert code_only(edited) != code_only(ORIGINAL)
