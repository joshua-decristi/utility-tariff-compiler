"""The oracle diagnostic: the answer key's pages are read by its plan writer only, never by the system."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from test_target_run import ALLOWED, _commit_analysis_plan, _init, _never

from tariff_compiler.agent.run import run_agent_plan
from tariff_compiler.devrun.commands import target_run
from tariff_compiler.devrun.m4score import build_insts
from tariff_compiler.devrun.run import run_b2n, run_dev, run_loop
from tariff_compiler.runs.preflight import RunRefused
from tariff_compiler.spike.run import run_spike
from tariff_compiler.workers.run import run_workers_plan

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


# --- an oracle plan is refused by every runner and by the reference-set inputs ---------------------------------------


class _Deps:
    """A runner's inputs carrying only the plan, the run directory and the environment: a runner that reads anything
    else (a document, the bench, the client, the tree) before refusing fails the test."""

    def __init__(self, plan: dict, out_dir: Path) -> None:
        self.plan, self.out_dir, self.env = plan, out_dir, {}

    def __getattr__(self, name: str):
        raise AssertionError(f"read {name} before refusing an oracle plan")


class _Untouchable:
    def __getattr__(self, name: str):
        raise AssertionError(f"read {name} before refusing an oracle plan")


RUNNERS = [
    pytest.param({}, run_dev, id="run_dev"),
    pytest.param({}, run_loop, id="run_loop"),
    pytest.param({}, run_b2n, id="run_b2n"),
    pytest.param({"agent": {}}, lambda d: run_agent_plan(d, _Untouchable()), id="run_agent_plan"),
    pytest.param({"agent": {}, "sandbox": {}}, lambda d: run_agent_plan(d, _Untouchable()), id="code_mode"),
    pytest.param({"workers": {}}, lambda d: run_workers_plan(d, _Untouchable()), id="run_workers_plan"),
    pytest.param({}, run_spike, id="run_spike"),
]


@pytest.mark.parametrize(("extra", "run"), RUNNERS)
def test_every_runner_refuses_an_oracle_plan_before_reading_or_writing(tmp_path, extra, run):
    out = tmp_path / "out"
    with pytest.raises(RunRefused) as e:
        run(_Deps({"oracle": True, "instances": [], **extra}, out))
    assert e.value.reason == "oracle_not_a_system"
    assert not out.exists()


def test_the_oracle_path_refuses_a_test_split_oracle_plan(tmp_path):
    out = tmp_path / "out"
    with pytest.raises(RunRefused) as e:
        run_dev(_Deps({"oracle": True, "split": "test", "instances": []}, out), oracle=True)
    assert e.value.reason == "oracle_not_a_system"
    assert not out.exists()


def test_the_test_split_run_refuses_an_oracle_plan(tmp_path):
    repo = _init(tmp_path / "repo")
    _commit_analysis_plan(repo)
    plan_path = repo / "oracle-plan.json"
    plan_path.write_text(json.dumps({"split": "test", "oracle": True, "instances": [{"label": "L3"}]}))
    with pytest.raises(RunRefused) as e:
        target_run(ALLOWED, plan_path, root=repo, run=_never)
    assert e.value.reason == "oracle_not_a_system"


def test_the_reference_set_inputs_refuse_an_oracle_plan():
    def never(*a):
        raise AssertionError("an oracle plan's instance was read")

    plan = {"oracle": True, "instances": [{"label": "L1", "eiaid": 1, "doc_sha256": "a" * 64}]}
    with pytest.raises(RunRefused) as e:
        build_insts(plan, {"system": "", "user": ""}, gt_for=never, pages_for=never, panel_for=never,
                    meta_for=never, eia_price_for=never, descriptor_for=never)
    assert e.value.reason == "oracle_not_a_system"
