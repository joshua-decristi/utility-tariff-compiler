"""The oracle diagnostic: the answer key's pages are read by its plan writer only, never by the system."""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
PKG = SRC / "tariff_compiler"
ANSWER_KEY = {"tariff_compiler.bench.gtr", "tariff_compiler.retrieval.recall"}
ALLOWED_FILES = {"retrieval/recall.py", "retrieval/commands.py", "retrieval/oracle_plans.py"}


def _imports_answer_key(source: str, module: str) -> bool:
    """Whether a module (dotted name, e.g. ``tariff_compiler.retrieval.plans``) imports the answer key in any form:
    ``import x``, ``from pkg import gtr``, ``from x import name``, absolute or relative. Direct imports only: a module
    that imports something which itself imports the answer key is not counted, as that is no data flow of its own."""
    package = module.rsplit(".", 1)[0]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            if any(a.name in ANSWER_KEY for a in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                target = ".".join(base + ([node.module] if node.module else []))
            else:
                target = node.module or ""
            if target in ANSWER_KEY or any(f"{target}.{a.name}" in ANSWER_KEY for a in node.names):
                return True
    return False


def test_only_the_writer_imports_the_answer_key() -> None:
    # The scanner sees every import form (a scanner that missed one would pass any tree).
    forms = {
        "import tariff_compiler.bench.gtr": True,
        "import tariff_compiler.bench.gtr as g": True,
        "from tariff_compiler.bench import gtr": True,
        "from tariff_compiler.bench import lexicon, gtr": True,
        "from tariff_compiler.bench.gtr import match": True,
        "from tariff_compiler.retrieval import recall": True,
        "from . import recall": True,
        "from .recall import answer_pages": True,
        "from ..bench import gtr": True,
        "from ..bench.gtr import match": True,
        "def f():\n    from tariff_compiler.retrieval.recall import answer_pages": True,
        "from tariff_compiler.bench import lexicon": False,
        "from tariff_compiler.retrieval import query": False,
        "from .query import K_GRID": False,
        "import tariff_compiler.bench": False,
    }
    for source, expected in forms.items():
        assert _imports_answer_key(source, "tariff_compiler.retrieval.plans") is expected, source

    importers = set()
    for path in PKG.rglob("*.py"):
        rel = path.relative_to(PKG).as_posix()
        module = ".".join(path.relative_to(SRC).with_suffix("").parts)  # a package's is ``pkg.__init__``
        if _imports_answer_key(path.read_text(), module):
            importers.add(rel)
    outside = {r for r in importers if not r.startswith("bench/") and r not in ALLOWED_FILES}
    assert outside == set(), f"modules outside the benchmark, the recall measure and the oracle writer: {outside}"
    assert {"bench/build.py", "bench/books.py", "retrieval/recall.py", "retrieval/commands.py"} <= importers
