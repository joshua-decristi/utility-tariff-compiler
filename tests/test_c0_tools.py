"""C0 (hillclimb v10 §12.1 B, G, K): the loops' scripts on synthetic inputs, protected from contraction-base on.

``tools/`` is frozen once the tag exists, so its scripts are tested now: the replay check's volatile-field removal and
comparison, the mutation harness's naming and comparison, ``check_test_diff`` (rename map and adapters on a throwaway
git repository), ``annotations_only`` (allowed and refused edits), and ``scorecard`` (the findings ledger, locks, best
grades and both stop rules). Expected values are the rules of §12.2-§12.7 applied by hand.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"c0_tool_{name}", TOOLS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


replay = _load("replay_check")
mutation = _load("mutation")
ctd = _load("check_test_diff")
ann = _load("annotations_only")
sc = _load("scorecard")


# --- replay check (§12.1 B) -------------------------------------------------------------------------------------------


def test_replay_comparison_ignores_only_the_listed_volatile_fields(tmp_path):
    vol = {
        "json": {"runs/x/score.json": ["run.commit", "cpu.*.seconds"]},
        "text": {"docs/r.md": [r"(?<=commit `)[0-9a-f]+"]},
    }
    a = {"run": {"commit": "aaa", "n": 10}, "cpu": {"w1": {"seconds": 1.5, "jobs": 3}}}
    b = {"run": {"commit": "bbb", "n": 10}, "cpu": {"w1": {"seconds": 9.0, "jobs": 3}}}
    ca, cb = tmp_path / "a.json", tmp_path / "b.json"
    ca.write_text(json.dumps(a))
    cb.write_text(json.dumps(b))
    assert replay.compare_file(ca, cb, "runs/x/score.json", vol) == (True, [])
    # an integer that became a float is a difference (10 vs 10.0), and so is a changed non-volatile value
    cb.write_text(json.dumps(b | {"run": {"commit": "bbb", "n": 10.0}}))
    ok, paths = replay.compare_file(ca, cb, "runs/x/score.json", vol)
    assert not ok and paths == [".run.n"]
    cb.write_text(json.dumps(b | {"cpu": {"w1": {"seconds": 9.0, "jobs": 4}}}))
    assert replay.compare_file(ca, cb, "runs/x/score.json", vol)[1] == [".cpu.w1.jobs"]
    # text rules blank only their matches; per-item keys are masked in the differing paths (R1)
    ta, tb = tmp_path / "a.md", tmp_path / "b.md"
    ta.write_text("commit `abc123` ok\n")
    tb.write_text("commit `def456` ok\n")
    assert replay.compare_file(ta, tb, "docs/r.md", vol) == (True, [])
    assert replay.diff_paths({"0123456789abcdef01": 1}, {"0123456789abcdef01": 2}) == [".<id>"]


def test_replay_check_refuses_a_scratch_root_inside_the_repository():
    assert replay.main(["--scratch", str(replay.REPO / "runs" / "scratch")]) == 2


# --- mutation harness (§12.1 G) -----------------------------------------------------------------------------------------


def test_mutant_keys_carry_the_qualified_name_of_the_containing_function_or_method():
    assert mutation.parse_key("tariff_compiler.llm.cache.x_request_key__mutmut_7") == {
        "module": "tariff_compiler.llm.cache",
        "qualname": "request_key",
        "ordinal": 7,
    }
    assert mutation.parse_key("tariff_compiler.llm.cache.xǁResponseCacheǁput__mutmut_12") == {
        "module": "tariff_compiler.llm.cache",
        "qualname": "ResponseCache.put",
        "ordinal": 12,
    }
    with pytest.raises(ValueError):
        mutation.parse_key("tariff_compiler.llm.cache.request_key")


def _mods(killed: list[bool], sha: str = "h") -> dict:
    return {
        "m.py": {
            "total": len(killed),
            "killed": sum(killed),
            "mutants": [
                {"id": f"f#{i}", "qualname": "f", "ordinal": i, "function_sha": sha, "killed": k}
                for i, k in enumerate(killed, 1)
            ],
        }
    }


def test_mutation_compare_fails_when_the_killed_share_falls_and_counts_lost_kills(monkeypatch):
    monkeypatch.setattr(mutation, "load_equivalent", lambda: {})
    assert mutation.compare(_mods([True, True, False]), _mods([True, True, False]), None)["passed"]
    rep = mutation.compare(_mods([True, True, False]), _mods([True, False, False]), None)
    assert not rep["passed"] and rep["modules"]["m.py"]["lost_kills"] == 1
    # a ruled-equivalent survivor stops counting: 2 of 2 counted is a share of 1.0
    monkeypatch.setattr(mutation, "load_equivalent", lambda: {"m.py": {"f#3": "equivalent: dead branch"}})
    assert mutation.summarize(_mods([True, True, False]), mutation.load_equivalent())["m.py"]["killed_share"] == 1.0


def test_a_mutant_whose_worker_failed_outside_the_tests_is_run_again_before_it_is_recorded(tmp_path, monkeypatch):
    """Exit 35 is mutmut's worker failing outside the tests, not a verdict: it is re-run by name (at most three
    rounds), so two runs of one tree record the same verdicts."""
    mod = "src/pkg/m.py"
    k1, k2, k3 = (f"pkg.m.x_f__mutmut_{i}" for i in (1, 2, 3))
    rounds = [{k1: 35, k2: 1, k3: 35}, {k1: 1, k3: 35}, {k3: 35}, {k3: 35}]
    calls: list[list[str]] = []

    def fake_mutmut(copy, args):
        calls.append(args)
        meta = copy / "mutants" / (mod + ".meta")
        codes = json.loads(meta.read_text())["exit_code_by_key"] if meta.exists() else {}
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(json.dumps({"exit_code_by_key": codes | rounds[len(calls) - 1]}))

    monkeypatch.setattr(mutation, "build_copy", lambda repo, dest: dest.mkdir(parents=True))
    monkeypatch.setattr(mutation, "_configure", lambda copy, modules: None)
    monkeypatch.setattr(mutation, "_mutmut", fake_mutmut)
    result, _took, retried = mutation.run([mod], None, keep=tmp_path / "work")
    assert calls == [[], [k1, k3], [k3], [k3]] and retried == [2, 1, 1]
    assert [(m["id"], m["killed"]) for m in result[mod]["mutants"]] == [("f#1", True), ("f#2", True), ("f#3", False)]
    assert result[mod]["worker_errors_left"] == 1


# --- check_test_diff (§12.3) ----------------------------------------------------------------------------------------

BASE_TEST = '''"""t"""
from pkg.old import alpha, beta as b
from pkg import old as om
import pkg.keep


def test_x(monkeypatch):
    monkeypatch.setattr(om, "alpha", lambda: 1)
    monkeypatch.setattr("pkg.old.beta", None)
    assert alpha() == om.alpha() == b() == om.gamma(om.keep_me(1))
    assert pkg.keep.v(build(2))
'''


def _repo(tmp_path: Path, rename_map: dict) -> Path:
    repo = tmp_path / "repo"
    for rel, text in {
        "src/pkg/__init__.py": "",
        "src/pkg/old.py": "",
        "src/pkg/new.py": "",
        "src/pkg/other.py": "",
        "src/pkg/keep.py": "",
        "tests/test_a.py": BASE_TEST,
        "tests/golden/g.txt": "x\n",
    }.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    (repo / "contraction").mkdir()
    (repo / "contraction" / "rename_map.json").write_text(json.dumps(rename_map))
    for cmd in (
        ["init", "-q"],
        ["add", "-A"],
        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "b"],
        ["tag", "contraction-base"],
    ):
        subprocess.run(["git", *cmd], cwd=repo, check=True, capture_output=True)
    return repo


def test_check_test_diff_rewrites_renames_through_every_binding_and_nothing_else(tmp_path):
    rmap = {
        "renames": [
            {"old": "pkg.old.alpha", "new": "pkg.new.alpha2"},
            {"old": "pkg.old.beta", "new": "pkg.new.beta"},
            {"old": "pkg.old.gamma", "new": "pkg.other.gamma"},
        ]
    }
    repo = _repo(tmp_path, rmap)
    rep = ctd.check("contraction-base", repo / "contraction" / "rename_map.json", write=True, repo=repo)
    want = '''"""t"""
from pkg.new import alpha2 as alpha, beta as b
from pkg import old as om
import pkg.keep
import pkg.new as _rn_0
import pkg.other as _rn_1


def test_x(monkeypatch):
    monkeypatch.setattr(_rn_0, "alpha2", lambda: 1)
    monkeypatch.setattr("pkg.new.beta", None)
    assert alpha() == _rn_0.alpha2() == b() == _rn_1.gamma(om.keep_me(1))
    assert pkg.keep.v(build(2))
'''
    assert (repo / "tests" / "test_a.py").read_text() == want
    assert rep["passed"] and rep["matched"] == 2
    # a hand edit (an assertion changed) is caught, and so is a changed golden file
    (repo / "tests" / "test_a.py").write_text(want.replace("== b()", "!= b()"))
    (repo / "tests" / "golden" / "g.txt").write_text("y\n")
    rep = ctd.check("contraction-base", repo / "contraction" / "rename_map.json", repo=repo)
    assert not rep["passed"] and rep["differ"] == ["tests/golden/g.txt", "tests/test_a.py"]
    # a deleted test file is caught
    (repo / "tests" / "test_a.py").unlink()
    assert ctd.check("contraction-base", repo / "contraction" / "rename_map.json", repo=repo)["missing"] == [
        "tests/test_a.py"
    ]


def test_check_test_diff_applies_declared_adapters_and_requires_their_round_trip_test(tmp_path):
    rmap = {
        "renames": [],
        "adapters": [
            {
                "call": "pkg.keep.v",
                "arg": 0,
                "wrap": "pkg.new.Plan.from_json",
                "roundtrip_test": "tests/test_rt.py::test_rt",
            },
            {"call": "pkg.old.alpha", "result": "pkg.new.Plan.to_json", "roundtrip_test": "tests/test_rt.py::test_rt"},
        ],
    }
    repo = _repo(tmp_path, rmap)
    rep = ctd.check("contraction-base", repo / "contraction" / "rename_map.json", write=True, repo=repo)
    text = (repo / "tests" / "test_a.py").read_text()
    assert "pkg.keep.v(_rn_0.Plan.from_json(build(2)))" in text and "import pkg.new as _rn_0" in text
    assert "_rn_0.Plan.to_json(alpha())" in text and "_rn_0.Plan.to_json(om.alpha())" in text
    assert rep["adapter_problems"] == ["pkg.keep.v", "pkg.old.alpha"] and not rep["passed"]  # no round-trip test yet
    (repo / "tests" / "test_rt.py").write_text("def test_rt():\n    pass\n")
    assert ctd.check("contraction-base", repo / "contraction" / "rename_map.json", repo=repo)["passed"]


def test_check_test_diff_follows_a_module_renamed_under_a_full_dotted_import():
    rmap = ctd.RenameMap({"pkg.keep": "pkg.kept", "pkg.old.alpha": "pkg.old.alpha2"}, [])
    src = "import pkg.keep\nfrom pkg import old\n\n\ndef test_z():\n    pkg.keep.v(old.alpha, pkg.keep)\n"
    assert ctd.rewrite(src, rmap, {"pkg", "pkg.keep", "pkg.kept", "pkg.old"}) == (
        "import pkg.kept\nfrom pkg import old\n\n\ndef test_z():\n    pkg.kept.v(old.alpha2, pkg.kept)\n"
    )


def test_c0_tests_get_renames_but_never_adapters():
    rmap = ctd.RenameMap({}, [{"call": "pkg.keep.v", "arg": 0, "wrap": "pkg.new.Plan.from_json"}])
    src = "import pkg.keep\n\n\ndef test_y():\n    pkg.keep.v(1)\n"
    assert ctd.rewrite(src, rmap, {"pkg", "pkg.keep", "pkg.new"}, adapters=False) == src
    assert "from_json(1)" in ctd.rewrite(src, rmap, {"pkg", "pkg.keep", "pkg.new"}, adapters=True)


# --- annotations_only (§12.7) ---------------------------------------------------------------------------------------

OLD = """from __future__ import annotations

import json


class Rec:
    a: int = 1

    def f(self, x, *args, **kw):
        y = json.dumps(x)
        return y


def g(v):
    total = 0
    for i in v:
        total += i
    return total
"""


@pytest.mark.parametrize(
    ("new", "refused"),
    [
        # allowed: signature annotations, an annotated existing assignment, TYPE_CHECKING imports, comments
        (
            OLD.replace(
                "import json\n",
                "import json\nfrom typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n"
                "    from collections.abc import Iterable\n",
            )
            .replace("def f(self, x, *args, **kw):", "def f(self, x: object, *args: int, **kw: str) -> str:")
            .replace("        y = json.dumps(x)", "        y: str = json.dumps(x)  # type: ignore[arg-type]  # why")
            .replace("def g(v):", "def g(v: Iterable[int]) -> int:"),
            [],
        ),
        (OLD.replace("    a: int = 1", "    a: float = 1"), ["class_level_change"]),
        (OLD.replace("        return y", "        return cast(str, y)"), ["cast_added"]),
        (OLD.replace("    total = 0", "    total: int\n    total = 0"), ["bare_annotation:15"]),
        (OLD.replace("import json\n", "import json\nimport os\n"), ["new_import"]),
        (
            OLD.replace(
                "import json\n", "import json\nfrom typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n    X = 1\n"
            ),
            ["type_checking_non_import:6"],
        ),
        (OLD.replace("total += i", "total -= i"), ["trees_differ"]),
        (OLD.replace("    total = 0", "    total: int = 1"), ["trees_differ"]),
    ],
)
def test_annotations_only_allows_types_and_refuses_everything_else(new, refused):
    assert ann.compare(OLD, new) == refused


# --- scorecard (§12.4-§12.6) ----------------------------------------------------------------------------------------


def rv(name: str, grades: dict, opened: dict | None = None, new: list | None = None) -> dict:
    return {"reviewer": name, "grades": grades, "open_findings": opened or {}, "new_findings": new or []}


def nf(cell: str, kind: str, line: int, file: str = "src/x.py") -> dict:
    return {"cell": cell, "kind": kind, "file": file, "line": line, "what": "w", "fix": "f"}


def test_grades_come_from_open_findings_by_the_rubric_table():
    mk = lambda kinds: [{"status": "open", "kind": k} for k in kinds]  # noqa: E731
    assert [
        sc.grade_from(mk(k))
        for k in ([], ["small"], ["small", "structural"], ["structural"] * 2, ["structural"] * 3, ["structural"] * 4)
    ] == [5, 4, 3, 2, 1, 1]
    assert sc.grade_from([{"status": "out_of_reach", "kind": "structural"}]) == 5


def test_ledger_a_finding_closes_only_when_both_reviewers_of_a_later_cycle_confirm_the_fix():
    st = sc.new_state()
    sc.ingest(
        st,
        1,
        [rv("a", {"devrun/1": 3}, new=[nf("devrun/1", "structural", 10)]), rv("b", {"devrun/1": 5})],
        gate_passed=True,
    )
    assert sc.current_grades(st) == {"devrun/1": 3}  # either reviewer's finding is open; the lower grade counts
    rec = sc.ingest(
        st, 2, [rv("c", {"devrun/1": 5}, {"F1": "fixed"}), rv("d", {"devrun/1": 5}, {"F1": "open"})], gate_passed=True
    )
    assert rec["closed"] == [] and sc.current_grades(st) == {"devrun/1": 3}  # one confirmation is not enough
    rec = sc.ingest(
        st, 3, [rv("e", {"devrun/1": 5}, {"F1": "fixed"}), rv("f", {"devrun/1": 5}, {"F1": "fixed"})], gate_passed=True
    )
    assert rec["closed"] == ["F1"] and sc.current_grades(st) == {"devrun/1": 5} and st["stop"] == "done"
    # the fix is settled: the same finding raised again is rejected
    rec = sc.ingest(
        st,
        4,
        [rv("g", {"devrun/1": 3}, new=[nf("devrun/1", "structural", 10)]), rv("h", {"devrun/1": 5})],
        gate_passed=True,
        changed={"src/x.py": [10]},
    )
    assert rec["rejected_settled"] == ["devrun/1"] and rec["new"] == []


def test_no_finding_no_deduction_and_locks_on_clean_cells_and_from_the_third_grading():
    st = sc.new_state()
    rec = sc.ingest(
        st,
        1,
        [rv("a", {"gtp/1": 4, "gtp/2": 4}, new=[nf("gtp/2", "small", 5)]), rv("b", {"gtp/1": 5})],
        gate_passed=True,
    )
    assert rec["sent_back"] == [["a", "gtp/1"]] and sc.current_grades(st) == {"gtp/1": 5, "gtp/2": 4}
    assert st["cells"]["gtp/1"]["locked_at"] == 1 and st["cells"]["gtp/2"]["locked_at"] is None
    # locked cell: a finding on an unchanged line is rejected, on a changed line it counts
    rec = sc.ingest(
        st,
        2,
        [rv("c", {"gtp/1": 4}, new=[nf("gtp/1", "small", 7)]), rv("d", {"gtp/1": 4}, new=[nf("gtp/1", "small", 8)])],
        gate_passed=True,
        changed={"src/x.py": [8]},
    )
    assert rec["rejected_locked"] == ["gtp/1"] and len(rec["new"]) == 1
    # third grading of the package: every cell of it is locked, even one with an open finding
    sc.ingest(st, 3, [rv("e", {"gtp/1": 4, "gtp/2": 4}), rv("f", {"gtp/1": 4, "gtp/2": 4})], gate_passed=True)
    assert st["cells"]["gtp/2"]["locked_at"] == 3


def test_plateau_is_three_gate_passing_cycles_without_progress_and_reverts_do_not_count():
    st = sc.new_state()
    s = lambda c, n: [nf(c, "structural", i) for i in range(n)]  # noqa: E731
    sc.ingest(st, 1, [rv("a", {"p/1": 1}, new=s("p/1", 3)), rv("b", {"p/1": 1})], gate_passed=True)  # baseline
    assert st["no_progress_run"] == 0
    ids = sorted(st["findings"])
    # cycle 2: one structural finding fixed -> grade 1 -> 2 is a new best: progress
    rec = sc.ingest(
        st, 2, [rv("c", {"p/1": 2}, {ids[0]: "fixed"}), rv("d", {"p/1": 2}, {ids[0]: "fixed"})], gate_passed=True
    )
    assert rec["progress"] and st["cells"]["p/1"]["best"] == 2
    # cycles 3-5 add and fix nothing: three without progress -> plateau; a failing gate in between is not counted
    sc.ingest(st, 3, [rv("e", {"p/1": 2}), rv("f", {"p/1": 2})], gate_passed=True)
    sc.ingest(st, 4, [rv("g", {"p/1": 2}), rv("h", {"p/1": 2})], gate_passed=False)
    sc.ingest(st, 5, [rv("i", {"p/1": 2}), rv("j", {"p/1": 2})], gate_passed=True)
    assert st["no_progress_run"] == 2 and st["stop"] is None
    sc.ingest(st, 6, [rv("k", {"p/1": 2}), rv("l", {"p/1": 2})], gate_passed=True)
    assert st["stop"] == "plateau"
    # a reverted cycle is taken out of the run
    sc.revert(st, 6, [])
    assert st["no_progress_run"] == 2 and st["stop"] is None


def test_a_worse_count_that_comes_back_is_not_progress_and_a_merged_package_starts_from_the_lowest_best():
    st = sc.new_state()
    sc.ingest(st, 1, [rv("a", {"p/1": 3}, new=[nf("p/1", "structural", 1)]), rv("b", {"p/1": 3})], gate_passed=True)
    sc.ingest(
        st,
        2,
        [rv("c", {"p/1": 2}, new=[nf("p/1", "structural", 2)]), rv("d", {"p/1": 2})],
        gate_passed=True,
        changed={"src/x.py": [2]},
    )
    rec = sc.ingest(
        st, 3, [rv("e", {"p/1": 3}, {"F2": "fixed"}), rv("f", {"p/1": 3}, {"F2": "fixed"})], gate_passed=True
    )
    assert not rec["progress"]  # back to grade 3 and one open structural: neither a new best nor a new low
    st["cells"]["q/1"] = {"gradings": 1, "locked_at": None, "best": 4, "history": []}
    sc.ingest(st, 4, [rv("g", {"pq/1": 5}), rv("h", {"pq/1": 5})], gate_passed=True, merge={"pq/1": ["p/1", "q/1"]})
    assert st["cells"]["pq/1"]["best"] == 5 and st["cells"]["pq/1"]["history"][0] == [4, 5]


def test_nothing_left_to_try_when_every_open_finding_is_blocked_or_out_of_reach():
    st = sc.new_state()
    sc.ingest(
        st,
        1,
        [rv("a", {"p/1": 2}, new=[nf("p/1", "structural", 1), nf("p/1", "structural", 2)]), rv("b", {"p/1": 2})],
        gate_passed=True,
    )
    assert sc.revert(st, 2, ["F1"]) == [] and sc.revert(st, 3, ["F1"]) == ["F1"]  # blocked after two reverts
    assert st["stop"] is None  # F2 is still open and not blocked
    sc.rule(st, "F2", "out_of_reach")
    assert st["stop"] == "nothing_left_to_try" and sc.current_grades(st) == {"p/1": 3}  # blocked still counts
    with pytest.raises(ValueError):
        sc.ingest(st, 4, [rv("a", {}), rv("a", {})], gate_passed=True)  # two distinct reviewers


# --- gate (§12.2) -----------------------------------------------------------------------------------------------------

gate = _load("gate")


def test_gate_verdict_is_never_overwritten_by_a_gates_counts(tmp_path, monkeypatch):
    """A lost test id fails ``tests_pass_and_skip`` and appears in the report's ``failed`` list, although the gate's
    detail also reports how many tests passed."""
    base = tmp_path / "test-baseline.json"
    base.write_text(json.dumps({"passed": ["tests.t::a", "tests.t::b"], "skipped": []}))
    monkeypatch.setattr(gate, "TEST_BASELINE", base)
    ok, detail = gate.g_tests({"passed": ["tests.t::a"], "skipped": [], "failed": ["tests.t::b"]})
    entry = gate.entry(ok, detail)
    assert entry["passed"] is False and entry["lost"] == ["tests.t::b"] and entry["n_passed"] == 1
    assert gate.entry(True, {"n_passed": 3})["passed"] is True
