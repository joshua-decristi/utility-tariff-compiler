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


def test_replay_comparison_sees_a_changed_writer_format_with_equal_content(tmp_path):
    """§12.1 D/B: indent, key order, non-ASCII escaping, number spelling and the final newline are the file format; only
    the values of volatile fields may differ."""
    vol = {"json": {"s.json": ["run.commit"]}}
    obj = {"b": {"n": 10, "t": "Société"}, "a": [1.5, None], "run": {"commit": "aaa"}}
    written = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    committed = tmp_path / "c.json"
    committed.write_text(written)
    replay_file = tmp_path / "r.json"
    same = json.dumps(obj | {"run": {"commit": "bbb"}}, indent=2, sort_keys=True) + "\n"
    variants = {
        "indent": json.dumps(obj, indent=1, sort_keys=True) + "\n",
        "key order": json.dumps(obj, indent=2) + "\n",
        "escaping": json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        "number": written.replace("1.5", "1.50"),  # the same float, spelled differently
        "newline": written[:-1],
    }
    replay_file.write_text(same)
    assert replay.compare_file(committed, replay_file, "s.json", vol) == (True, [])
    for name, text in variants.items():
        replay_file.write_text(text)
        assert replay.compare_file(committed, replay_file, "s.json", vol) == (
            False,
            ["<format: bytes as written differ>"],
        ), name
    # per-item rows: differing lines are counted, never shown
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text('{"k": 1}\n{"k": 2}\n')
    b.write_text('{"k": 1}\n{"k":2}\n')
    assert replay.compare_items(a, a) == 0 and replay.compare_items(a, b) == 1
    assert replay.compare_items(a, tmp_path / "missing.jsonl") is None


def test_replay_counts_keys_itself_and_a_missing_derivation_is_never_equal():
    emitted = {
        "runs": {
            "p05": {"records": 3, "refused_non_dev": False,
                    "pairs": [{"saved": ["k1"], "derived": ["k1"]}, {"saved": ["k2"], "derived": ["kX"]},
                              {"saved": ["k3"], "derived": [None]}]},
            "m3-dev": {"records": 1, "refused_non_dev": False,
                       "pairs": [{"saved": [None, "k4", "k5"], "derived": [None, "k4"]}]},
        }
    }
    counted = replay.count_keys(emitted)
    assert counted["totals"] == {"records": 4, "saved_keys": 5, "equal": 2, "differ": 1, "not_rederived": 2,
                                 "refused_non_dev": 0}
    assert replay.key_mismatches(counted, {"keys": 1, "stored_material_rehash_differs": 0}) == 3
    refused = replay.count_keys({"runs": {"p05": {"records": 0, "refused_non_dev": True, "pairs": []}}})
    assert replay.key_mismatches(refused, {"keys": 0, "stored_material_rehash_differs": 0}) == 1
    # nothing emitted (a crash or a refusal) is never a pass
    assert replay.key_mismatches(replay.count_keys({}), {"keys": 0, "stored_material_rehash_differs": 0}) is None
    assert replay.key_mismatches(replay.count_keys({"refused": "bench_unpinned"}), {"keys": 0,
                                 "stored_material_rehash_differs": 0}) is None


def test_replay_rehashes_cache_rows_with_its_own_copy_of_the_key_function(tmp_path):
    """spec §13.1: the key is the sha256 of the request body as canonical JSON (sorted keys, no spaces, UTF-8)."""
    import hashlib
    import sqlite3

    body = {"model": "m", "messages": [{"role": "user", "content": "tarifa única"}], "temperature": 0}
    want = hashlib.sha256(
        '{"messages":[{"content":"tarifa única","role":"user"}],"model":"m","temperature":0}'.encode()
    ).hexdigest()
    assert replay.request_key(body) == want
    db = tmp_path / "responses.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE responses (key TEXT PRIMARY KEY, request TEXT NOT NULL)")
    con.execute("INSERT INTO responses VALUES (?, ?)", (want, json.dumps(body)))
    con.execute("INSERT INTO responses VALUES (?, ?)", ("0" * 64, json.dumps(body | {"temperature": 0.0})))
    con.commit()
    con.close()
    assert replay.cache_rows(db) == {"keys": 2, "stored_material_rehash_differs": 1}
    assert replay.cache_rows(tmp_path / "none.sqlite") == {"keys": 0, "stored_material_rehash_differs": 0}


def test_replay_keys_rederives_from_the_plan_and_document_so_a_changed_prompt_is_seen(tmp_path):
    """``utc replay-keys`` on an invented world: two P0.5 call records whose saved keys came from the pinned prompt, and
    one whose call is not in the plan. Unchanged: 2 equal, 1 not re-derived. After one word of the prompt changes:
    2 differ."""
    from c0_world import PAGES, ROWS, SPLIT, desc, root_with_prompts, write_bench
    from tariff_compiler.bench import plan as spike_plan_mod
    from tariff_compiler.llm.client import CHAT_URL, request_material
    from tariff_compiler.replay_keys import rederive
    from tariff_compiler.spike import prompt as spike_prompt

    root = root_with_prompts(tmp_path)
    write_bench(root, SPLIT, ROWS)
    prompt_path = root / spike_plan_mod.PROMPT_PATH
    plan = spike_plan_mod.build_plan(ROWS[:2], json.loads(json.dumps(SPLIT)),
                                     prompt_sha256=spike_prompt.sha256(prompt_path))
    (root / "prereg" / "p05-plan.json").write_text(json.dumps(plan))
    template = spike_prompt.load_template(prompt_path)
    calls = root / "runs" / "p05" / "calls" / "x"
    calls.mkdir(parents=True)
    first, last = plan["calls_per_instance"][0], plan["calls_per_instance"][-1]
    for i, (row, call) in enumerate(((ROWS[0], first), (ROWS[1], last))):
        pages = [PAGES[row["doc_sha256"]]] if call["arm"] == "open_book" else []
        msgs = spike_prompt.build_messages(template, call["arm"], desc(row), *pages)
        st = plan["models"][call["model"]]
        _, key = request_material(CHAT_URL, call["model"], msgs, max_tokens=st["max_tokens"],
                                  temperature=call["temperature"], sample_index=call["sample_index"],
                                  reasoning=st["reasoning"])
        rec = {"label": row["label"], "status": "ok", "doc_sha256": row["doc_sha256"], "cache_key": key} | {
            k: call[k] for k in ("model", "arm", "sample_index")}
        (calls / f"{i}.json").write_text(json.dumps(rec))
    off_plan = {"label": "L1", "status": "ok", "doc_sha256": "d1", "cache_key": "f" * 64, "model": "m",
                "arm": "open_book", "sample_index": 9}
    (calls / "2.json").write_text(json.dumps(off_plan))

    out = replay.count_keys(rederive(root, load_pages=PAGES.__getitem__))
    assert out["runs"]["p05"] | {} == {"records": 3, "saved_keys": 3, "equal": 2, "differ": 0, "not_rederived": 1,
                                       "refused_non_dev": 0}
    prompt_path.write_text(prompt_path.read_text().replace("JSON", "Json", 1))
    out = replay.count_keys(rederive(root, load_pages=PAGES.__getitem__))
    assert (out["totals"]["equal"], out["totals"]["differ"], out["totals"]["not_rederived"]) == (0, 2, 1)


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


def test_mutation_compare_reports_a_fallen_share_and_every_lost_kill_with_a_missing_mutant_counted_as_lost():
    same = [(["m.py"], ["m.py"])]
    rep = mutation.compare(_mods([True, True, False]), _mods([True, True, False]), same, {})
    assert rep["share_fell"] == [] and rep["lost_kills"] == []
    rep = mutation.compare(_mods([True, True, False]), _mods([True, False, False]), same, {})
    assert rep["share_fell"] == ["m.py"] and rep["lost_kills"] == ["m.py:f#2"]
    # f#2 missing from the current run (its function changed: other hash, or it is gone): lost, though the share holds
    cur = _mods([True, True, False])
    cur["m.py"]["mutants"][1]["function_sha"] = "other"
    rep = mutation.compare(_mods([True, True, False]), cur, same, {})
    assert rep["lost_kills"] == ["m.py:f#2"] and rep["share_fell"] == []
    del cur["m.py"]["mutants"][1]
    assert mutation.compare(_mods([True, True, False]), cur, same, {})["lost_kills"] == ["m.py:f#2"]
    # a module the run left out: its share fell and all its kills are lost
    rep = mutation.compare(_mods([True, False]), {}, same, {})
    assert rep["share_fell"] == ["m.py"] and rep["lost_kills"] == ["m.py:f#1"]
    # a paired module is held to the pooled share of the modules it replaces: 3 of 4 killed -> 0.75
    base = {"a.py": _mods([True, True])["m.py"], "b.py": _mods([True, False])["m.py"]}
    pair = [(["n.py"], ["a.py", "b.py"])]
    assert mutation.compare(base, {"n.py": _mods([True, True, True, False])["m.py"]}, pair, {})["share_fell"] == []
    assert mutation.compare(base, {"n.py": _mods([True, True, False, False])["m.py"]}, pair, {})["share_fell"] == [
        "n.py"]
    # a group with two current modules is held as one: a.py stays (1 of 2 killed now), n.py received code (3 of 4);
    # pooled 4 of 6 < 3 of 4; a.py's killed mutant f#1 counts as kept when n.py kills it
    group = [(["a.py", "n.py"], ["a.py", "b.py"])]
    cur = {"a.py": _mods([True, False])["m.py"], "n.py": _mods([True, True, True, False])["m.py"]}
    rep = mutation.compare(base, cur, group, {})
    assert rep["share_fell"] == ["a.py+n.py"] and rep["modules"]["a.py+n.py"]["share_now"] == round(4 / 6, 4)
    assert rep["lost_kills"] == []
    cur["a.py"] = _mods([True, True])["m.py"]  # 5 of 6 >= 3 of 4
    assert mutation.compare(base, cur, group, {})["share_fell"] == []
    del cur["a.py"]  # the run left a.py out
    assert mutation.compare(base, cur, group, {})["share_fell"] == ["a.py+n.py"]
    # a listed survivor stops counting: 2 of 2 counted is a share of 1.0
    eq = {"m.py": {"f#3": "equivalent: dead branch"}}
    assert mutation.summarize(_mods([True, True, False]), eq)["m.py"]["killed_share"] == 1.0


def test_mutation_compare_cli_and_both_gates_agree_on_a_missing_mutant(tmp_path, monkeypatch, capsys):
    """Review C0-round1 F9: the CLI ``compare`` passed where ``gate.py tests`` failed on the same data."""
    base, cur = _mods([True, True]), _mods([True, True])
    del cur["m.py"]["mutants"][1]
    bp, cp = tmp_path / "base.json", tmp_path / "cur.json"
    bp.write_text(json.dumps({"modules": base}))
    cp.write_text(json.dumps({"modules": cur}))
    monkeypatch.setattr(mutation, "LOOP_EQUIVALENT", tmp_path / "none.json")
    assert mutation.main(["compare", "--baseline", str(bp), "--current", str(cp)]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["lost_kills"] == ["m.py:f#2"] and not out["passed"]
    assert mutation.main(["compare", "--baseline", str(bp), "--current", str(bp)]) == 0
    capsys.readouterr()


def test_only_ruled_loop_equivalents_leave_the_denominator(tmp_path):
    """§12.2: an entry appended to contraction/equivalent-mutants.json counts only with a ledger ruling on that very
    mutant; otherwise it is reported as unruled (the gate fails on it) and the mutant stays in the share."""
    c0, loop, ledger = tmp_path / "c0.json", tmp_path / "loop.json", tmp_path / "ledger.json"
    c0.write_text(json.dumps({"modules": {"m.py": {"f#1": "equivalent: c0 reason"}}}))
    loop.write_text(json.dumps({"modules": {"m.py": {
        "f#2": {"ruling": "M1", "reason": "r"},       # ruled equivalent on this mutant
        "f#3": "equivalent: the implementer says so",  # no ruling at all
        "f#4": {"ruling": "M2", "reason": "r"},       # the ruling is about another mutant
        "f#5": {"ruling": "M3", "reason": "r"},       # ruled not equivalent
        "f#6": {"ruling": "M9", "reason": "r"},       # no such ruling
    }}}))
    st = sc.new_state()
    assert sc.rule_mutant(st, "m.py", "f#2", "equivalent") == "M1"
    assert sc.rule_mutant(st, "m.py", "f#1", "equivalent") == "M2"
    assert sc.rule_mutant(st, "m.py", "f#5", "not_equivalent") == "M3"
    ledger.write_text(json.dumps(st))
    eq = mutation.load_equivalent(c0, loop, ledger)
    assert sorted(eq["m.py"]) == ["f#1", "f#2"]
    assert mutation.unruled(loop, ledger) == ["m.py:f#3", "m.py:f#4", "m.py:f#5", "m.py:f#6"]
    # 6 survivors: f#1 and f#2 listed, the other four stay in the share: 0 of 4
    six = _mods([False] * 6)
    assert mutation.summarize(six, eq)["m.py"] == {"total": 6, "killed": 0, "equivalent": 2,
                                                   "unresolved_survivors": 4, "killed_share": 0.0}
    with pytest.raises(ValueError):
        sc.rule_mutant(st, "m.py", "f#7", "maybe")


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


# the source at the base, and after the move the renames below describe (pkg.old -> pkg.new / pkg.other)
SRC_BASE = {"src/pkg/old.py": "def alpha(): ...\ndef beta(): ...\ndef gamma(x): ...\ndef keep_me(x): ...\n"}
SRC_MOVED = {
    "src/pkg/old.py": "def keep_me(x): ...\n",
    "src/pkg/new.py": "def alpha2(): ...\nbeta = None\n",
    "src/pkg/other.py": "from pkg.old import keep_me\n\n\ndef gamma(x): ...\n",
}


def _repo(tmp_path: Path, rename_map: dict, src: dict | None = None) -> Path:
    repo = tmp_path / "repo"
    files = {
        "src/pkg/__init__.py": "",
        "src/pkg/old.py": "",
        "src/pkg/new.py": "",
        "src/pkg/other.py": "",
        "src/pkg/keep.py": "",
        "tests/test_a.py": BASE_TEST,
        "tests/golden/g.txt": "x\n",
    }
    for rel, text in (files | (src or {})).items():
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
    repo = _repo(tmp_path, rmap, SRC_BASE)
    for rel, text in SRC_MOVED.items():
        (repo / rel).write_text(text)
    rep = ctd.check("contraction-base", repo / "contraction" / "rename_map.json", write=True, repo=repo, package="pkg")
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
    assert rep["passed"] and rep["matched"] == 2 and rep["rename_problems"] == []
    # a hand edit (an assertion changed) is caught, and so is a changed golden file
    (repo / "tests" / "test_a.py").write_text(want.replace("== b()", "!= b()"))
    (repo / "tests" / "golden" / "g.txt").write_text("y\n")
    rep = ctd.check("contraction-base", repo / "contraction" / "rename_map.json", repo=repo, package="pkg")
    assert not rep["passed"] and rep["differ"] == ["tests/golden/g.txt", "tests/test_a.py"]
    # a deleted test file is caught
    (repo / "tests" / "test_a.py").unlink()
    assert ctd.check("contraction-base", repo / "contraction" / "rename_map.json", repo=repo)["missing"] == [
        "tests/test_a.py"
    ]


@pytest.mark.parametrize(
    ("entry", "problem"),
    [
        # a rename may only move package code: never point a test helper or test constant at source code
        ({"old": "c0_world.check_golden", "new": "pkg.new.alpha2"}, "old_outside_package"),
        ({"old": "pkg.old.alpha", "new": "c0_world.check_golden"}, "new_outside_package"),
        ({"old": "pkg.old.nope", "new": "pkg.new.alpha2"}, "old_not_at_base"),
        ({"old": "pkg.old.keep_me", "new": "pkg.new.alpha2"}, "old_still_resolves"),  # a shim, or nothing moved
        ({"old": "pkg.old.beta", "new": "pkg.new.nowhere"}, "new_not_found"),
        ({"old": "pkg.old", "new": "pkg.gone"}, "old_still_resolves"),
    ],
)
def test_check_test_diff_refuses_a_rename_that_does_not_move_package_code(tmp_path, entry, problem):
    """Review C0-round1 F3: ``c0_world.check_golden -> <a src no-op>`` would gut every golden comparison while the
    generated tests still equal the tree. The tests are generated (``write``), so only ``rename_problems`` can fail."""
    repo = _repo(tmp_path, {"renames": [entry]}, SRC_BASE)
    for rel, text in SRC_MOVED.items():
        (repo / rel).write_text(text)
    rep = ctd.check("contraction-base", repo / "contraction" / "rename_map.json", write=True, repo=repo, package="pkg")
    assert rep["differ"] == [] and rep["missing"] == []
    assert rep["rename_problems"] == [[entry["old"], entry["new"], problem]] and not rep["passed"]
    # the default package is tariff_compiler: pkg.* renames are outside it
    rep = ctd.check("contraction-base", repo / "contraction" / "rename_map.json", repo=repo)
    assert rep["rename_problems"][0][2] in ("old_outside_package", "new_outside_package")


ROUND_TRIP = """from hypothesis import given, strategies as st
from pkg.new import Plan


@given(st.dictionaries(st.text(), st.integers()))
def test_rt(d):
    assert Plan.to_json(Plan.from_json(d)) == d
"""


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
    mp = repo / "contraction" / "rename_map.json"
    rep = ctd.check("contraction-base", mp, write=True, repo=repo)
    text = (repo / "tests" / "test_a.py").read_text()
    assert "pkg.keep.v(_rn_0.Plan.from_json(build(2)))" in text and "import pkg.new as _rn_0" in text
    assert "_rn_0.Plan.to_json(alpha())" in text and "_rn_0.Plan.to_json(om.alpha())" in text
    missing = "roundtrip_test_missing"
    assert rep["adapter_problems"] == [["pkg.keep.v", missing], ["pkg.old.alpha", missing]] and not rep["passed"]
    rt, ok_ids = repo / "tests" / "test_rt.py", {"tests.test_rt::test_rt"}
    # a test of that name that is not a property test, or does not use both methods, does not count
    rt.write_text("def test_rt():\n    pass\n")
    assert ctd.check("contraction-base", mp, repo=repo, passed=ok_ids)["adapter_problems"][0][1] == (
        "roundtrip_test_not_a_property_test"
    )
    rt.write_text(ROUND_TRIP.replace("Plan.to_json(Plan.from_json(d))", "Plan.from_json(d)"))
    assert ctd.check("contraction-base", mp, repo=repo, passed=ok_ids)["adapter_problems"][0][1] == (
        "roundtrip_test_does_not_use_both_methods"
    )
    # the right test, but it did not pass in the suite run (or the passed ids are unknown)
    rt.write_text(ROUND_TRIP)
    assert ctd.check("contraction-base", mp, repo=repo, passed=set())["adapter_problems"][0][1] == (
        "roundtrip_test_not_passed"
    )
    assert not ctd.check("contraction-base", mp, repo=repo)["passed"]
    assert ctd.check("contraction-base", mp, repo=repo, passed=ok_ids)["passed"]


@pytest.mark.parametrize(
    ("adapter", "problem"),
    [
        # §12.3: only the from_json / to_json pair of one record class
        ({"call": "pkg.old.alpha", "result": "pkg.compat.old_shape"}, "result_not_to_json"),
        ({"call": "pkg.keep.v", "arg": 0, "wrap": "pkg.compat.coerce"}, "wrap_not_from_json"),
        ({"call": "pkg.keep.v", "arg": 0, "wrap": "pkg.new.Plan.to_json"}, "wrap_not_from_json"),
        ({"call": "pkg.keep.v", "arg": 0, "wrap": "pkg.new.make.from_json"}, "not_a_class_method"),
        ({"call": "pkg.keep.v", "wrap": "pkg.new.Plan.from_json"}, "wrap_needs_integer_arg"),
        (
            {"call": "pkg.keep.v", "arg": 0, "wrap": "pkg.new.Plan.from_json", "result": "pkg.new.Plan.to_json"},
            "needs_exactly_one_of_wrap_or_result",
        ),
        # the round-trip test must be the adapter's own class's pair
        ({"call": "pkg.old.alpha", "result": "pkg.new.Other.to_json"}, "roundtrip_test_does_not_use_both_methods"),
    ],
)
def test_check_test_diff_refuses_any_adapter_but_one_classes_from_json_to_json_pair(tmp_path, adapter, problem):
    repo = _repo(tmp_path, {"renames": [], "adapters": [adapter | {"roundtrip_test": "tests/test_rt.py::test_rt"}]})
    (repo / "tests" / "test_rt.py").write_text(ROUND_TRIP)
    rep = ctd.check("contraction-base", repo / "contraction" / "rename_map.json", repo=repo,
                    passed={"tests.test_rt::test_rt"})
    assert rep["adapter_problems"] == [[adapter["call"], problem]] and not rep["passed"]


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


def test_a_new_finding_raised_in_a_packages_third_grading_is_already_held_to_the_lock():
    """§12.5 "from a package's third grading on": the third grading itself is under the lock (review C0-round1 F7).
    gtp/1 is graded in cycles 1, 2, 3 and gtp/2 in 1 and 3, both with an open finding (so no cell lock)."""
    st = sc.new_state()
    sc.ingest(st, 1, [rv("a", {"gtp/1": 4, "gtp/2": 4}, new=[nf("gtp/1", "small", 6), nf("gtp/2", "small", 5)]),
                      rv("b", {"gtp/1": 4, "gtp/2": 4})], gate_passed=True)
    # second grading of the package: a new finding on an unchanged line of an unlocked cell still counts
    rec = sc.ingest(st, 2, [rv("c", {"gtp/1": 4}, new=[nf("gtp/1", "small", 7)]), rv("d", {"gtp/1": 4})],
                    gate_passed=True)
    assert rec["rejected_locked"] == [] and len(rec["new"]) == 1
    # third grading: on an unchanged line it is rejected, on a changed line it counts
    rec = sc.ingest(st, 3, [rv("e", {"gtp/1": 4, "gtp/2": 3}, new=[nf("gtp/2", "structural", 9)]),
                            rv("f", {"gtp/1": 4, "gtp/2": 4}, new=[nf("gtp/2", "small", 10)])],
                    gate_passed=True, changed={"src/x.py": [10]})
    assert rec["rejected_locked"] == ["gtp/2"] and [st["findings"][f]["line"] for f in rec["new"]] == [10]
    assert st["packages"]["gtp"] == 3 and st["cells"]["gtp/2"]["locked_at"] == 3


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


def test_a_new_low_of_open_structural_findings_is_progress_without_any_new_best_grade():
    """v10 §12.6: a grade-1 cell going from 4 to 3 structural findings keeps grade 1 (no new best) but is progress."""
    st = sc.new_state()
    s = lambda c, n: [nf(c, "structural", i) for i in range(n)]  # noqa: E731
    sc.ingest(st, 1, [rv("a", {"p/1": 1}, new=s("p/1", 4)), rv("b", {"p/1": 1})], gate_passed=True)  # baseline
    sc.ingest(st, 2, [rv("c", {"p/1": 1}), rv("d", {"p/1": 1})], gate_passed=True)
    sc.ingest(st, 3, [rv("e", {"p/1": 1}), rv("f", {"p/1": 1})], gate_passed=True)
    assert st["no_progress_run"] == 2
    rec = sc.ingest(st, 4, [rv("g", {"p/1": 1}, {"F1": "fixed"}), rv("h", {"p/1": 1}, {"F1": "fixed"})],
                    gate_passed=True)
    assert rec["grades"] == {"p/1": 1} and st["cells"]["p/1"]["best"] == 1 and rec["open_structural"] == 3
    assert rec["progress"] and st["no_progress_run"] == 0 and st["stop"] is None


def test_a_merged_package_graded_between_the_old_bests_starts_from_the_lower_one():
    """§12.6: a merged package starts from the lowest best grade of the packages it replaced. Old bests 2 and 4: a
    merged grade of 2 is no new best (best stays 2, no progress); a later 3 is a new best over 2, though below 4."""
    st = sc.new_state()
    two = [nf("p/1", "structural", 1), nf("p/1", "structural", 2)]
    sc.ingest(st, 1, [rv("a", {"p/1": 2, "q/1": 4}, new=[*two, nf("q/1", "small", 3)]), rv("b", {"p/1": 2})],
              gate_passed=True)
    assert (st["cells"]["p/1"]["best"], st["cells"]["q/1"]["best"]) == (2, 4)
    merged = [nf("pq/1", "structural", 11), nf("pq/1", "structural", 12)]
    rec = sc.ingest(st, 2, [rv("c", {"pq/1": 2}, new=merged), rv("d", {"pq/1": 2})], gate_passed=True,
                    merge={"pq/1": ["p/1", "q/1"]}, changed={"src/x.py": [11, 12]})
    assert st["cells"]["pq/1"]["best"] == 2 and rec["grades"]["pq/1"] == 2
    assert not rec["progress"]  # 2 is not above the lower old best, and 4 open structural findings is no new low (2)
    rec = sc.ingest(st, 3, [rv("e", {"pq/1": 3}, {"F4": "fixed"}), rv("f", {"pq/1": 3}, {"F4": "fixed"})],
                    gate_passed=True)
    assert rec["grades"]["pq/1"] == 3 and st["cells"]["pq/1"]["best"] == 3 and rec["progress"]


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


# --- gate on a synthetic repository (§12.2, every gate: one passing and one failing case) ---------------------------

CLI = """import argparse


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers()
    for name in ("alpha", "beta"):
        sub.add_parser(name)
    p.parse_args()


if __name__ == "__main__":
    main()
"""
MOD = "src/c0gpkg/mod.py"
SUITE = {
    "exit": 0,
    "passed": ["tests.test_c0_a::test_a", "tests.test_prereg::test_p"],
    "skipped": [],
    "failed": [],
    "coverage": {MOD: {"missing_lines": 2, "missing_branches": 1}},
}


def _g(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, check=True,
                   capture_output=True)


def _mutants(killed: list[bool]) -> dict:
    return {"total": len(killed), "killed": sum(killed), "mutants": [
        {"id": f"name#{i}", "qualname": "name", "ordinal": i, "function_sha": "h", "killed": k}
        for i, k in enumerate(killed, 1)]}


@pytest.fixture
def grepo(tmp_path, monkeypatch) -> Path:
    """A throwaway repository shaped like this one, tagged contraction-base; the gate module is pointed at it."""
    repo = tmp_path / "grepo"
    files = {
        ".gitignore": "data/cache/\n__pycache__/\n.agent/\n",
        "pyproject.toml": '[project]\nname = "x"\n\n[tool.ruff]\nline-length = 120\n\n[tool.mypy]\nstrict = true\n',
        "src/c0gpkg/__init__.py": "",
        MOD: "def name():\n    return 1  # type: ignore[no-any-return]\n",
        "tests/test_lint.py": "import os  # noqa: F401\n",
        "src/c0gpkg/cli.py": CLI,
        "tools/x.py": "X = 1\n",
        "tools/frozen_names.json": json.dumps({"imports": [{"module": "c0gpkg.mod", "name": "name"}],
                                               "unchanged_files": ["src/c0gpkg/__init__.py"],
                                               "cli_commands": ["alpha", "beta"], "cli_module": "c0gpkg.cli"}),
        "docs/test-baseline.json": json.dumps({"passed": SUITE["passed"], "skipped": []}),
        "docs/coverage-baseline.json": json.dumps({"modules": SUITE["coverage"]}),
        "docs/static-baseline.json": json.dumps({"mypy_errors": 3, "ruff_findings": 5, "type_ignores": 1, "noqa": 1}),
        "docs/mutation-baseline.json": json.dumps({"modules": {MOD: _mutants([True, True, True, False])}}),
        "tests/test_c0_a.py": "def test_a():\n    assert 1 + 1 == 2\n",
        "tests/conftest.py": "",
        "tests/test_prereg.py": "def test_p():\n    pass\n",
        "tests/golden/g.txt": "x\n",
        "contraction/rename_map.json": json.dumps({"renames": [], "pairs": []}),
        "contraction/equivalent-mutants.json": json.dumps({"modules": {}}),
        "prereg/hashes.json": json.dumps({"sources": {"src/c0gpkg/sealed.py": "h"}}),
        "data/cache/responses.sqlite": "the paid replies",
    }
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    _g(repo, "init", "-q")
    _g(repo, "add", "-A")
    _g(repo, "commit", "-qm", "base")
    _g(repo, "tag", "contraction-base")
    monkeypatch.setattr(gate, "REPO", repo)
    return repo


def _edit(repo: Path, rel: str, old: str, new: str) -> str:
    text = (repo / rel).read_text()
    assert old in text
    (repo / rel).write_text(text.replace(old, new))
    return text


def test_gate_protected_paths_fail_on_a_changed_protected_file_setting_or_append_only_entry(grepo):
    base = "contraction-base"
    assert gate.g_protected(base)[0]
    orig = _edit(grepo, "tools/x.py", "X = 1", "X = 2")
    ok, d = gate.g_protected(base)
    assert not ok and d["changed"] == ["tools/x.py"]
    (grepo / "tools/x.py").write_text(orig)
    (grepo / "tools/new.py").write_text("")
    ok, d = gate.g_protected(base)
    assert not ok and d["untracked"] == ["tools/new.py"]
    (grepo / "tools/new.py").unlink()
    orig = _edit(grepo, "pyproject.toml", "line-length = 120", "line-length = 100")
    ok, d = gate.g_protected(base)
    assert not ok and d["gate_settings_unchanged"] is False
    (grepo / "pyproject.toml").write_text(orig)
    # append-only: adding an entry (also inside an existing module) passes; changing or removing one fails
    rm, eq = grepo / "contraction/rename_map.json", grepo / "contraction/equivalent-mutants.json"
    rm.write_text(json.dumps({"renames": [{"old": "c0gpkg.old.f", "new": "c0gpkg.mod.f"}]}))
    eq.write_text(json.dumps({"modules": {MOD: {"name#9": "equivalent: r"}}}))
    _g(grepo, "add", "-A")
    _g(grepo, "commit", "-qm", "entries")
    _g(grepo, "tag", "base2")
    base = "base2"
    rm_orig, eq_orig = rm.read_text(), eq.read_text()
    rm.write_text(json.dumps({"renames": [{"old": "c0gpkg.old.f", "new": "c0gpkg.mod.f"},
                                          {"old": "c0gpkg.old.g", "new": "c0gpkg.mod.g"}]}))
    eq.write_text(json.dumps({"modules": {MOD: {"name#9": "equivalent: r", "name#4": "equivalent: s"}}}))
    assert gate.g_protected(base)[0]
    changed_entry = json.dumps({"renames": [{"old": "c0gpkg.old.f", "new": "c0gpkg.mod.f2"}]})
    for text in (changed_entry, json.dumps({"renames": []})):
        rm.write_text(text)
        ok, d = gate.g_protected(base)
        assert not ok and d["append_only_violations"] == ["contraction/rename_map.json:renames"]
    rm.write_text(rm_orig)
    eq.write_text(json.dumps({"modules": {MOD: {"name#9": "equivalent: changed"}}}))
    ok, d = gate.g_protected(base)
    assert not ok and d["append_only_violations"] == ["contraction/equivalent-mutants.json:modules"]
    eq.write_text(eq_orig)
    # a conftest.py outside tests/ is loaded for every test: none may be added
    for rel in ("conftest.py", "src/conftest.py"):
        (grepo / rel).write_text("")
        ok, d = gate.g_protected(base)
        assert not ok and d["conftest_outside_tests"] == [rel]
        (grepo / rel).unlink()
    assert gate.g_protected(base)[0]


def test_gate_tests_loop_refuses_an_edited_c0_test_which_the_code_loop_leaves_to_check_test_diff(grepo):
    _g(grepo, "tag", "contraction-code-done")
    assert gate.g_protected("contraction-base", "tests", "contraction-code-done")[0]
    _edit(grepo, "tests/test_c0_a.py", "assert 1 + 1 == 2", "assert 1 + 1")  # a loosened assertion
    ok, d = gate.g_protected("contraction-base", "tests", "contraction-code-done")
    assert not ok and d["c0_tests_changed"] == ["tests/test_c0_a.py"]
    assert gate.g_protected("contraction-base", "code")[0]  # in C1 the edit is check_test_diff's to refuse:
    ok, d = gate.g_test_diff("contraction-base", SUITE)
    assert not ok and d["differ"] == ["tests/test_c0_a.py"]
    assert not gate.g_protected("contraction-base", "tests", "no-such-ref")[0]


def test_gate_frozen_names_fail_on_a_moved_import_a_changed_init_or_a_missing_cli_name(grepo):
    assert gate.g_frozen("contraction-base")[0]
    orig = _edit(grepo, MOD, "def name():", "def renamed():")
    ok, d = gate.g_frozen("contraction-base")
    assert not ok and "ImportError" in d["import_error"][0]
    (grepo / MOD).write_text(orig)
    orig = _edit(grepo, "src/c0gpkg/cli.py", '("alpha", "beta")', '("alpha",)')
    ok, d = gate.g_frozen("contraction-base")
    assert not ok and d["missing_cli_commands"] == ["beta"]
    (grepo / "src/c0gpkg/cli.py").write_text(orig)
    (grepo / "src/c0gpkg/__init__.py").write_text("import os\n")
    ok, d = gate.g_frozen("contraction-base")
    assert not ok and d["changed_files"] == ["src/c0gpkg/__init__.py"]


def test_gate_coverage_fails_when_uncovered_lines_or_branches_rise_also_through_a_rename(grepo):
    cov = lambda lines, branches: {"missing_lines": lines, "missing_branches": branches}  # noqa: E731
    b = "contraction-base"
    assert gate.g_coverage({"coverage": {MOD: cov(2, 1)}}, b)[0]
    assert gate.g_coverage({"coverage": {MOD: cov(1, 0)}}, b)[0]
    ok, d = gate.g_coverage({"coverage": {MOD: cov(3, 1)}}, b)
    assert not ok and d["rose"] == [f"{MOD}:missing_lines"]
    assert gate.g_coverage({"coverage": {MOD: cov(2, 2)}}, b)[1]["rose"] == [f"{MOD}:missing_branches"]
    # code moved by the rename map to a new module is compared with the module it came from
    # (mod.py still exists, so it is measured and pooled with mod2.py: review C0-round2-tests F1)
    (grepo / "src/c0gpkg/mod2.py").write_text("def name2():\n    return 1\n")
    rm = grepo / "contraction/rename_map.json"
    rm.write_text(json.dumps({"renames": [{"old": "c0gpkg.mod.name", "new": "c0gpkg.mod2.name2"}]}))
    assert gate.g_coverage({"coverage": {MOD: cov(0, 0), "src/c0gpkg/mod2.py": cov(2, 1)}}, b)[0]
    ok, d = gate.g_coverage({"coverage": {MOD: cov(0, 0), "src/c0gpkg/mod2.py": cov(3, 1)}}, b)
    assert not ok and d["rose"] == [f"{MOD}+src/c0gpkg/mod2.py:missing_lines"]


def test_gate_mutation_fails_when_the_killed_share_of_a_touched_module_falls(grepo, monkeypatch):
    runs: list[list[str]] = []
    b = "contraction-base"

    def stub(killed):
        def run(modules):
            runs.append(modules)
            return None if killed is None else {"modules": {m: _mutants(killed) for m in modules}}
        return run

    monkeypatch.setattr(gate, "mutation_run", stub([True, False]))
    ok, d = gate.g_mutation(b, b)
    assert ok and d["modules"] == 0 and runs == []  # nothing touched
    _edit(grepo, MOD, "return 1", "return 2")
    for killed, passed in (([True, True, True, False], True), ([True] * 4, True), ([True, True, False, False], False),
                           (None, False)):  # baseline: 3 of 4 killed
        monkeypatch.setattr(gate, "mutation_run", stub(killed))
        ok, d = gate.g_mutation(b, b)
        assert ok is passed and runs[-1] == [MOD], killed
    assert d["error"] == "mutation run failed"
    monkeypatch.setattr(gate, "mutation_run", stub([True, True, False, False]))
    assert gate.g_mutation(b, b)[1]["fell"] == [MOD]
    monkeypatch.setattr(gate, "mutation_run", lambda modules: {"modules": {}})  # the run left the module out
    ok, d = gate.g_mutation(b, b)
    assert not ok and d["fell"] == [MOD]


def test_gate_mutation_fails_on_an_appended_equivalent_entry_that_no_ruling_backs(grepo, monkeypatch):
    """Review C0-round1 F2 / §12.2: only ruled entries stop counting. An unruled entry fails the gate and does not
    lower the denominator; with an equivalent ruling on that mutant in the ledger it counts."""
    b = "contraction-base"
    _edit(grepo, MOD, "return 1", "return 2")
    monkeypatch.setattr(gate, "mutation_run", lambda m: {"modules": {MOD: _mutants([True, True, False, False])}})
    ok, d = gate.g_mutation(b, b)
    assert not ok and d["fell"] == [MOD] and d["unruled_equivalents"] == []  # 2 of 4 < 3 of 4
    # an unruled entry fails the gate even when the share holds
    eq = grepo / "contraction/equivalent-mutants.json"
    eq.write_text(json.dumps({"modules": {MOD: {"name#4": "equivalent: the implementer says so"}}}))
    monkeypatch.setattr(gate, "mutation_run", lambda m: {"modules": {MOD: _mutants([True, True, True, False])}})
    ok, d = gate.g_mutation(b, b)
    assert not ok and d["fell"] == [] and d["unruled_equivalents"] == [f"{MOD}:name#4"]
    monkeypatch.setattr(gate, "mutation_run", lambda m: {"modules": {MOD: _mutants([True, True, False, False])}})
    # the refactor's two survivors, appended as equivalent without a ruling: ignored (2 of 4 still), and listed
    eq = grepo / "contraction/equivalent-mutants.json"
    entries = {"name#3": {"ruling": "M1", "reason": "r"}, "name#4": {"ruling": "M2", "reason": "r"}}
    eq.write_text(json.dumps({"modules": {MOD: entries}}))
    ok, d = gate.g_mutation(b, b)
    assert not ok and d["unruled_equivalents"] == [f"{MOD}:name#3", f"{MOD}:name#4"] and d["fell"] == [MOD]
    # once the third reviewer rules both equivalent, they leave both shares: 3 of 3 at the base, 2 of 2 now
    st = sc.new_state()
    assert [sc.rule_mutant(st, MOD, m, "equivalent") for m in ("name#3", "name#4")] == ["M1", "M2"]
    (grepo / ".agent/project").mkdir(parents=True)
    (grepo / gate.LEDGER).write_text(json.dumps(st))
    ok, d = gate.g_mutation(b, b)
    assert ok and d["unruled_equivalents"] == [] and d["fell"] == []



def test_gate_mypy_and_ruff_fail_above_their_baselines_and_c2_requires_zero_in_sealed_files(grepo, monkeypatch):
    monkeypatch.setattr(gate, "sealed", lambda: ["src/c0gpkg/sealed.py"])
    for counts, sealed_zero, passed in (
        ({"src/c0gpkg/mod.py": 3}, False, True),
        ({"src/c0gpkg/mod.py": 4}, False, False),
        ({"src/c0gpkg/sealed.py": 1}, False, True),
        ({"src/c0gpkg/sealed.py": 1}, True, False),
        ({"src/c0gpkg/mod.py": 2}, True, True),
    ):
        monkeypatch.setattr(gate, "mypy_counts", lambda c=counts: c)
        assert gate.g_mypy(sealed_zero)[0] is passed, (counts, sealed_zero)
    for n, passed in ((5, True), (4, True), (6, False)):
        monkeypatch.setattr(gate, "ruff_count", lambda n=n: n)
        assert gate.g_ruff()[0] is passed


def test_gate_tests_loop_src_frozen_and_every_mutant_killed_at_code_done_still_killed(grepo, monkeypatch):
    _g(grepo, "tag", "contraction-code-done")
    assert gate.g_src_frozen("contraction-code-done")[0]
    orig = _edit(grepo, MOD, "return 1", "return 2")
    assert gate.g_src_frozen("contraction-code-done")[1]["changed"] == [MOD]
    (grepo / MOD).write_text(orig)
    (grepo / "src/c0gpkg/extra.py").write_text("")
    ok, d = gate.g_src_frozen("contraction-code-done")
    assert not ok and d["untracked"] == ["src/c0gpkg/extra.py"]
    # mutants: none checked while no test changed; a lost kill on a changed test's run fails
    (grepo / "docs/mutation-code-done.json").write_text(json.dumps({"modules": {MOD: _mutants([True, False])}}))
    monkeypatch.setattr(gate, "mutation_run", lambda m: {"modules": {MOD: _mutants([False, False])}})
    assert gate.g_mutants_still_killed("contraction-code-done") == (True, {"modules": 0})
    _edit(grepo, "tests/test_c0_a.py", "== 2", "== 2  # reorganised")
    ok, d = gate.g_mutants_still_killed("contraction-code-done")
    assert not ok and d["lost"] == [f"{MOD}:name#1"] and d["lost_count"] == 1
    monkeypatch.setattr(gate, "mutation_run", lambda m: {"modules": {MOD: _mutants([True, False])}})
    assert gate.g_mutants_still_killed("contraction-code-done")[0]


def test_gate_record_refuses_a_red_suite_and_writes_no_baseline(grepo, monkeypatch):
    monkeypatch.setattr(gate, "run_suite", lambda work: SUITE | {"exit": 1, "failed": ["tests.test_c0_a::test_a"]})
    before = (grepo / "docs/test-baseline.json").read_bytes()
    assert gate.record() == {"refused": "suite_not_green", "failed": ["tests.test_c0_a::test_a"]}
    assert (grepo / "docs/test-baseline.json").read_bytes() == before


def _stub_gates(monkeypatch, suite_effect=None) -> None:
    def run_suite(work):
        if suite_effect:
            suite_effect()
        return json.loads(json.dumps(SUITE))

    monkeypatch.setattr(gate, "run_suite", run_suite)
    monkeypatch.setattr(gate, "g_replay", lambda: (True, {}))
    monkeypatch.setattr(gate, "mypy_counts", lambda: {})
    monkeypatch.setattr(gate, "ruff_count", lambda: 0)
    monkeypatch.setattr(gate, "mutation_run", lambda m: {"modules": {}, "summary": {}})


def test_gate_passes_only_when_every_gate_ran_and_passed_and_a_skipped_gate_is_a_failure(grepo, monkeypatch, capsys):
    _stub_gates(monkeypatch)
    rep = gate.run_gates("code", "contraction-base", "contraction-base", "contraction-code-done", False, set())
    assert rep["passed"] and rep["failed"] == [] and rep["skipped"] == []
    rep = gate.run_gates("code", "contraction-base", "contraction-base", "contraction-code-done", False, {"replay"})
    assert not rep["passed"] and rep["failed"] == ["replay"] and rep["skipped"] == ["replay"]
    assert gate.main(["code", "--skip", "replay"]) == 1 and gate.main(["code"]) == 0
    capsys.readouterr()


def test_gate_clean_tree_fails_when_the_suite_writes_git_ignored_data(grepo, monkeypatch):
    """§12.6: a seam default bound to the real cache would write data/cache/, which git status cannot see."""
    def write_cache():
        (grepo / "data/cache/responses.sqlite").write_text("the paid replies, overwritten")

    _stub_gates(monkeypatch, write_cache)
    rep = gate.run_gates("code", "contraction-base", "contraction-base", "contraction-code-done", False, set())
    assert rep["failed"] == ["clean_tree"]
    assert rep["gates"]["clean_tree"]["ignored_data_changed"] == {"data/cache": 1}
    assert rep["gates"]["clean_tree"]["new_changes"] == []  # git status alone saw nothing


def test_gate_tests_loop_fails_on_an_edited_c0_test(grepo, monkeypatch):
    _g(grepo, "tag", "contraction-code-done")
    (grepo / "docs/mutation-code-done.json").write_text(json.dumps({"modules": {MOD: _mutants([True])}}))
    _stub_gates(monkeypatch)
    monkeypatch.setattr(gate, "mutation_run", lambda m: {"modules": {MOD: _mutants([True])}})
    args = ("tests", "contraction-base", "contraction-base", "contraction-code-done", False, set())
    assert gate.run_gates(*args)["passed"]
    _edit(grepo, "tests/test_c0_a.py", "assert 1 + 1 == 2", "assert True")
    assert gate.run_gates(*args)["failed"] == ["protected_paths"]


def test_golden_files_are_never_rewritten_under_the_gate_or_the_mutation_harness(tmp_path, monkeypatch):
    """``UTC_WRITE_GOLDEN=1`` (C0 only) rewrites a differing golden file instead of failing; under the gate's suite or
    a mutant it would turn a failure into a pass."""
    monkeypatch.setenv("UTC_WRITE_GOLDEN", "1")
    assert "UTC_WRITE_GOLDEN" not in mutation.harness_env(tmp_path)
    seen: dict[str, str] = {}

    def fake_sh(*cmd, timeout=3600, env=None):
        seen.update(env or {})
        (tmp_path / "junit.xml").write_text("<testsuite/>")
        return subprocess.CompletedProcess(list(cmd), 0, "", "")

    monkeypatch.setattr(gate, "sh", fake_sh)
    gate.run_suite(tmp_path)
    assert seen["UTC_WRITE_GOLDEN"] == "0"


def test_gate_mutation_and_coverage_fail_when_code_leaves_a_baseline_module_for_an_unpaired_one(grepo, monkeypatch):
    """Review C0-round1 F5: logic moved from a baseline module into a new module with no rename entry would leave both
    floors. A baseline module gone and unmapped fails; a new module with code fails until a ``pairs`` entry (or a
    rename) pairs it with the modules its code came from, and is then held to their pooled baseline."""
    b = "contraction-base"
    cov = {"missing_lines": 2, "missing_branches": 1}
    three_of_four = [True, True, True, False]
    monkeypatch.setattr(gate, "mutation_run", lambda m: {"modules": {x: _mutants(three_of_four) for x in m}})
    new = "src/c0gpkg/budget.py"
    # mod.name moves into the new budget.py (a pair is accepted only when a name moved: review C0-round2-code F1)
    (grepo / new).write_text('"""the reserve/commit logic, moved"""\n\n\ndef name():\n    return 1\n')
    ok, d = gate.g_mutation(b, b)
    assert not ok and d["unpaired_new_modules"] == [new] and d["missing_modules"] == []
    ok, d = gate.g_coverage({"coverage": {MOD: cov, new: cov}}, b)
    assert not ok and d["unpaired_new_modules"] == [new]
    # a new module with no code (a docstring only) receives nothing
    (grepo / "src/c0gpkg/empty.py").write_text('"""nothing yet"""\n')
    assert gate.g_mutation(b, b)[1]["unpaired_new_modules"] == [new]
    # the baseline module itself removed: missing, as long as nothing maps it
    (grepo / MOD).unlink()
    ok, d = gate.g_mutation(b, b)
    assert not ok and d["missing_modules"] == [MOD]
    assert gate.g_coverage({"coverage": {new: cov}}, b)[1]["missing_modules"] == [MOD]
    # paired: budget.py is compared with mod.py's baseline (3 of 4), and mod.py is no longer missing
    rm = grepo / "contraction/rename_map.json"
    rm.write_text(json.dumps({"renames": [], "pairs": [{"new": new, "from": [MOD]}]}))
    ok, d = gate.g_mutation(b, b)
    assert ok and d["unpaired_new_modules"] == [] and d["missing_modules"] == [] and d["modules"] == 1
    assert gate.g_coverage({"coverage": {new: cov}}, b)[0]
    ok, d = gate.g_coverage({"coverage": {new: {"missing_lines": 3, "missing_branches": 1}}}, b)
    assert not ok and d["rose"] == [f"{new}:missing_lines"]
    one_of_four = [True, False, False, False]
    monkeypatch.setattr(gate, "mutation_run", lambda m: {"modules": {x: _mutants(one_of_four) for x in m}})
    assert gate.g_mutation(b, b)[1]["fell"] == [new]
    # a pair entry must name modules that existed at the base and one that exists now
    for entry, why in (({"new": new, "from": ["src/c0gpkg/never.py"]}, "from_not_at_base"),
                       ({"new": "src/c0gpkg/nowhere.py", "from": [MOD]}, "new_not_found")):
        rm.write_text(json.dumps({"renames": [], "pairs": [{"new": new, "from": [MOD]}, entry]}))
        ok, d = gate.g_mutation(b, b)
        assert not ok and d["pair_problems"] == [[entry["new"], why]]


def _cov(lines: int, branches: int) -> dict:
    return {"missing_lines": lines, "missing_branches": branches}


def _stub_runs(monkeypatch, per_module: dict[str, list[bool]], runs: list[list[str]]) -> None:
    def run(modules):
        runs.append(modules)
        return {"modules": {m: _mutants(per_module[m]) for m in modules if m in per_module}}
    monkeypatch.setattr(gate, "mutation_run", run)


def test_gate_holds_code_moved_into_a_module_present_at_the_base_to_the_pooled_baseline_of_both(grepo, monkeypatch):
    """Review C0-round2-tests F1(a): ``mod.name`` is renamed into ``mod2.py``, which existed at the base with 4 of 4
    mutants killed and nothing uncovered. The group {mod.py, mod2.py} is held to its pooled baseline: 7 of 8 killed
    (3/4 + 4/4) and 2 lines / 1 branch uncovered (2/1 + 0/0). Comparing mod2.py with mod.py's baseline alone (3 of 4,
    2/1) dropped mod2.py's own baseline: 6 of 8 killed and 4/2 uncovered passed."""
    mod2 = "src/c0gpkg/mod2.py"
    (grepo / mod2).write_text("def name2():\n    return 2\n")
    (grepo / "docs/mutation-baseline.json").write_text(json.dumps(
        {"modules": {MOD: _mutants([True, True, True, False]), mod2: _mutants([True] * 4)}}))
    (grepo / "docs/coverage-baseline.json").write_text(json.dumps({"modules": {MOD: _cov(2, 1), mod2: _cov(0, 0)}}))
    _g(grepo, "add", "-A")
    _g(grepo, "commit", "-qm", "mod2 at the base")
    _g(grepo, "tag", "base-mod2")
    b = "base-mod2"
    (grepo / mod2).write_text("def name2():\n    return 2\n\n\ndef name():\n    return 1\n")
    (grepo / MOD).write_text("def other():\n    return 3\n")  # mod.py keeps other code
    (grepo / "contraction/rename_map.json").write_text(json.dumps(
        {"renames": [{"old": "c0gpkg.mod.name", "new": "c0gpkg.mod2.name"}], "pairs": []}))
    group = f"{MOD}+{mod2}"
    ok, d = gate.g_coverage({"coverage": {MOD: _cov(2, 1), mod2: _cov(2, 1)}}, b)
    assert not ok and d["rose"] == [f"{group}:missing_lines", f"{group}:missing_branches"]
    assert not gate.g_coverage({"coverage": {MOD: _cov(0, 0), mod2: _cov(2, 2)}}, b)[0]  # mod2.py: 0/0 -> 2/2
    assert gate.g_coverage({"coverage": {MOD: _cov(0, 0), mod2: _cov(2, 1)}}, b)[0]  # the uncovered lines moved too
    runs: list[list[str]] = []
    _stub_runs(monkeypatch, {MOD: [True, True, True, False], mod2: [True, True, True, False]}, runs)
    ok, d = gate.g_mutation(b, b)  # 6 of 8 < 7 of 8
    assert not ok and d["fell"] == [group] and runs[-1] == [MOD, mod2]
    _stub_runs(monkeypatch, {MOD: [True, True, True, False], mod2: [True] * 4}, runs)
    assert gate.g_mutation(b, b)[0]  # 7 of 8
    # the group is run and compared whole even when only the receiving module changed
    (grepo / MOD).write_text("def name():\n    return 1  # type: ignore[no-any-return]\n")
    _stub_runs(monkeypatch, {MOD: [True, True, True, False], mod2: [True, True, True, False]}, runs)
    ok, d = gate.g_mutation(b, b)
    assert not ok and d["fell"] == [group] and runs[-1] == [MOD, mod2]


def test_gate_counts_the_allowance_of_a_module_that_code_moved_out_of_once(grepo, monkeypatch):
    """Review C0-round2-tests F1(b): ``mod.name`` moves to the new module budget.py and mod.py stays. mod.py's
    baseline (2 lines / 1 branch uncovered) is the allowance of the group {budget.py, mod.py}; comparing each module
    with it in full let the group's uncovered lines double (2 -> 4). A surviving source with code that the coverage run
    did not measure fails rather than counting as nothing."""
    budget = "src/c0gpkg/budget.py"
    (grepo / budget).write_text("def name():\n    return 1\n")
    (grepo / MOD).write_text("def other():\n    return 3\n")
    (grepo / "contraction/rename_map.json").write_text(json.dumps(
        {"renames": [{"old": "c0gpkg.mod.name", "new": "c0gpkg.budget.name"}], "pairs": []}))
    b = "contraction-base"
    group = f"{budget}+{MOD}"
    ok, d = gate.g_coverage({"coverage": {MOD: _cov(2, 1), budget: _cov(2, 1)}}, b)
    assert not ok and d["rose"] == [f"{group}:missing_lines", f"{group}:missing_branches"]
    assert not gate.g_coverage({"coverage": {MOD: _cov(1, 0), budget: _cov(2, 1)}}, b)[0]  # 3 lines > 2
    assert gate.g_coverage({"coverage": {MOD: _cov(1, 0), budget: _cov(1, 1)}}, b)[0]  # split, same total
    ok, d = gate.g_coverage({"coverage": {budget: _cov(2, 1)}}, b)
    assert not ok and d["unmeasured"] == [MOD] and d["rose"] == []
    runs: list[list[str]] = []
    _stub_runs(monkeypatch, {MOD: [True, True, True, False], budget: [True, False, False, False]}, runs)
    ok, d = gate.g_mutation(b, b)  # 4 of 8 < 3 of 4
    assert not ok and d["fell"] == [group] and runs[-1] == [budget, MOD]
    _stub_runs(monkeypatch, {MOD: [True] * 4, budget: [True, True, False, False]}, runs)
    assert gate.g_mutation(b, b)[0]  # 6 of 8 = 3 of 4
    _stub_runs(monkeypatch, {budget: [True] * 4}, runs)  # the run left mod.py out
    ok, d = gate.g_mutation(b, b)
    assert not ok and d["fell"] == [group]


def _base_with(grepo: Path, tag: str, files: dict[str, str], mutants: dict[str, dict]) -> str:
    """Commit ``files`` and a mutation baseline of ``mutants`` on the fixture repo and tag it ``tag``."""
    for rel, text in files.items():
        (grepo / rel).write_text(text)
    (grepo / "docs/mutation-baseline.json").write_text(json.dumps({"modules": mutants}))
    (grepo / "docs/coverage-baseline.json").write_text(json.dumps({"modules": {m: _cov(1, 0) for m in mutants}}))
    _g(grepo, "add", "-A")
    _g(grepo, "commit", "-qm", tag)
    _g(grepo, "tag", tag)
    return tag


def test_gate_pairs_two_modules_only_when_code_moved_between_them(grepo, monkeypatch):
    """Review C0-round2-code F1: mod.py (3 of 4 killed at the base) falls to 2 of 4 while the unrelated mod2.py (1 of 4)
    rises to 2 of 4. Pooled by a map entry, 4 of 8 = 4 of 8 passed. A ``pairs`` entry (or a module rename into a module
    that existed at the base) joins them only when a name defined in the source at the base is no longer defined there
    and is now defined in ``new``, which did not define it at the base; an import is not code. A rename between two
    modules into a name its module bound at the base does not pair. A refused entry fails both gates and pools
    nothing, so mod.py is compared alone and its share fell."""
    mod2 = "src/c0gpkg/mod2.py"
    mod_at_base = "import os\n\n\ndef name():\n    return 1\n\n\ndef dup():\n    return 5\n"
    mod2_at_base = "def name2():\n    return 2\n\n\ndef dup():\n    return 5\n"
    b = _base_with(grepo, "base-two", {MOD: mod_at_base, mod2: mod2_at_base},
                   {MOD: _mutants([True, True, True, False]), mod2: _mutants([True, False, False, False])})
    _stub_runs(monkeypatch, {MOD: [True, True, False, False], mod2: [True, True, False, False]}, [])
    rm = grepo / "contraction/rename_map.json"
    pair = {"renames": [], "pairs": [{"new": mod2, "from": [MOD]}]}
    moved = (mod_at_base.replace("def name():\n    return 1\n\n\n", ""),
             mod2_at_base + "\n\ndef name():\n    return 1\n")
    for why, (mod_now, mod2_now), rmap, problem in (
            ("unrelated", (mod_at_base.replace("return 1", "return 3"), mod2_at_base), pair, "no_code_moved"),
            ("an import moved", (mod_at_base.replace("import os\n", ""), "import os\n" + mod2_at_base), pair,
             "no_code_moved"),
            ("copied, not moved",
             (mod_at_base.replace("return 1", "return 3"), mod2_at_base + "\n\ndef name():\n    return 1\n"), pair,
             "no_code_moved"),
            ("new defined it at the base", (mod_at_base.replace("def dup():\n    return 5\n", ""), mod2_at_base), pair,
             "no_code_moved"),
            ("rename into a name bound at the base", moved,
             {"renames": [{"old": "c0gpkg.mod.name", "new": "c0gpkg.mod2.name2"}], "pairs": []}, "new_bound_at_base"),
    ):
        (grepo / MOD).write_text(mod_now)
        (grepo / mod2).write_text(mod2_now)
        rm.write_text(json.dumps(rmap))
        ok, d = gate.g_mutation(b, b)
        entry = rmap["pairs"][0]["new"] if rmap["pairs"] else rmap["renames"][0]["new"]
        assert not ok and d["pair_problems"] == [[entry, problem]] and d["fell"] == [MOD], why
        ok, d = gate.g_coverage({"coverage": {MOD: _cov(1, 0), mod2: _cov(1, 0)}}, b)
        assert not ok and d["pair_problems"] == [[entry, problem]], why
    # name moved from mod.py into mod2.py: the pair is accepted and the group is pooled (4 of 8 = 4 of 8)
    (grepo / MOD).write_text(moved[0])
    (grepo / mod2).write_text(moved[1])
    for rmap in (pair, {"renames": [{"old": "c0gpkg.mod.name", "new": "c0gpkg.mod2.name"}], "pairs": []}):
        rm.write_text(json.dumps(rmap))
        ok, d = gate.g_mutation(b, b)
        assert ok and d["pair_problems"] == [] and d["fell"] == [], rmap
    # a module renamed into a module that existed at the base: accepted only when a name moved with it
    (grepo / MOD).unlink()
    rm.write_text(json.dumps({"renames": [{"old": "c0gpkg.mod", "new": "c0gpkg.mod2"}], "pairs": []}))
    assert gate.g_mutation(b, b)[0]
    (grepo / mod2).write_text(mod2_at_base)
    ok, d = gate.g_mutation(b, b)
    assert not ok and d["pair_problems"] == [["c0gpkg.mod2", "no_code_moved"]] and d["missing_modules"] == [MOD]


def _qmods(fns: dict[str, list[bool]]) -> dict:
    ms = [{"id": f"{q}#{i}", "qualname": q, "ordinal": i, "function_sha": "h", "killed": k}
          for q, killed in fns.items() for i, k in enumerate(killed, 1)]
    return {"total": len(ms), "killed": sum(m["killed"] for m in ms), "mutants": ms}


def test_gate_fails_when_a_killed_function_leaves_its_group_for_a_module_outside_the_baseline(grepo, monkeypatch):
    """Review C0-round2-code F2: ``name`` (2 of 2 killed) moves from mod.py into wiring.py, which existed at the base
    and is not in the mutation baseline; nothing in the map names it. mod.py's share rises (``keep``: 1 of 2 -> 2 of 2,
    3 of 4 -> 2 of 2), so only the function check catches the kills that left the measured set. A map entry that pairs
    the destination excuses it when code arrived there: a rename into a new name in wiring.py, or within mod.py into a
    caller that grew (an inlined helper). A rename of another name, or into a caller that did not grow, does not."""
    wiring = "src/c0gpkg/wiring.py"
    mod_at_base = "def name():\n    return 1\n\n\ndef keep():\n    return 0\n"
    b = _base_with(grepo, "base-wiring", {MOD: mod_at_base, wiring: "def wire():\n    return 9\n"},
                   {MOD: _qmods({"name": [True, True], "keep": [True, False]})})
    (grepo / MOD).write_text("def keep():\n    return 0\n")
    (grepo / wiring).write_text("def wire():\n    return 9\n\n\ndef helper():\n    return 1\n")
    docs = {MOD: _qmods({"keep": [True, True]}), wiring: _qmods({"helper": [True, True], "wire": [False]})}
    monkeypatch.setattr(gate, "mutation_run", lambda m: {"modules": {x: docs[x] for x in m if x in docs}})
    rm = grepo / "contraction/rename_map.json"
    inline = {"old": "c0gpkg.mod.name", "new": "c0gpkg.mod.keep"}
    two = [True, True]
    for renames, mod_now, passed in (([], {"keep": two}, False),
                                     # keep's own rename (into keep2, which gained mutants) excuses keep, not name
                                     ([{"old": "c0gpkg.mod.keep", "new": "c0gpkg.mod.keep2"}], {"keep2": two}, False),
                                     ([{"old": "c0gpkg.mod.name", "new": "c0gpkg.wiring.helper"}], {"keep": two}, True),
                                     ([inline], {"keep": two}, False),  # keep has 2 mutants, as at the base
                                     # review C0-round3-tests F1 (probe PA): the call site to wiring.helper added 1
                                     # mutant to keep; name had 2 at the base, so its code did not arrive in keep
                                     ([inline], {"keep": [True] * 3}, False),
                                     ([inline], {"keep": [True] * 4}, True)):  # keep grew by 2: name was inlined
        docs[MOD] = _qmods(mod_now)
        rm.write_text(json.dumps({"renames": renames, "pairs": []}))
        ok, d = gate.g_mutation(b, b)
        assert ok is passed and d["fell"] == [] and d["pair_problems"] == [], renames
        assert d["lost_functions"] == ([] if passed else [f"{MOD}:name"]), renames
    # moved under its own name and paired by a ``pairs`` entry: found in wiring.py, the group's second module
    docs[MOD] = _qmods({"keep": [True, True]})
    (grepo / wiring).write_text("def wire():\n    return 9\n\n\ndef name():\n    return 1\n")
    docs[wiring] = _qmods({"name": [True, True], "wire": [False]})
    rm.write_text(json.dumps({"renames": [], "pairs": [{"new": wiring, "from": [MOD]}]}))
    ok, d = gate.g_mutation(b, b)
    assert ok and d["lost_functions"] == [] and d["fell"] == [] and d["pair_problems"] == []


def test_gate_needs_the_code_of_every_name_renamed_into_a_caller_to_arrive_there(grepo, monkeypatch):
    """Review C0-round3-tests F1: an inline rename excuses a lost function only when its destination grew by at least
    the base mutant count of every name the map renames into it. ``name`` and ``name2`` (2 mutants each at the base) are
    both mapped into ``keep``; only ``name`` was inlined (keep: 2 -> 4), ``name2`` went to wiring.py, outside the
    baseline. 2 of the 4 mutants arrived: both stay lost. When keep grows by 4, both were inlined."""
    wiring = "src/c0gpkg/wiring.py"
    b = _base_with(grepo, "base-two-helpers",
                   {MOD: "def name():\n    return 1\n\n\ndef name2():\n    return 2\n\n\ndef keep():\n    return 0\n",
                    wiring: "def wire():\n    return 9\n"},
                   {MOD: _qmods({"name": [True, True], "name2": [True, True], "keep": [True, False]})})
    (grepo / MOD).write_text("def keep():\n    return 0\n")
    (grepo / wiring).write_text("def wire():\n    return 9\n\n\ndef helper():\n    return 2\n")
    docs = {wiring: _qmods({"helper": [True, True], "wire": [False]})}
    monkeypatch.setattr(gate, "mutation_run", lambda m: {"modules": {x: docs[x] for x in m if x in docs}})
    (grepo / "contraction/rename_map.json").write_text(json.dumps({"renames": [
        {"old": "c0gpkg.mod.name", "new": "c0gpkg.mod.keep"}, {"old": "c0gpkg.mod.name2", "new": "c0gpkg.mod.keep"}],
        "pairs": []}))
    for grown, passed in ((4, False), (6, True)):
        docs[MOD] = _qmods({"keep": [True] * grown})
        ok, d = gate.g_mutation(b, b)
        assert ok is passed and d["fell"] == [] and d["pair_problems"] == [], grown
        assert d["lost_functions"] == ([] if passed else [f"{MOD}:name", f"{MOD}:name2"]), grown


def test_gate_counts_a_renamed_destinations_base_mutants_under_its_old_module(grepo, monkeypatch):
    """Review C0-round3-code F1 (probe P1): mod.py is renamed to modr.py and ``name`` (2 mutants at the base) is mapped
    into ``keep``, which had 4 mutants at the base under mod.py. ``name``'s code went to wiring.py (outside the
    baseline). ``keep`` still has 4 mutants under modr.py: it did not grow, so ``name`` stays lost. Read under its new
    path only, keep's base size would be 0 and all 4 would count as growth. When keep grows to 6, name was inlined."""
    wiring, modr = "src/c0gpkg/wiring.py", "src/c0gpkg/modr.py"
    b = _base_with(grepo, "base-renamed-dest",
                   {MOD: "def name():\n    return 1\n\n\ndef keep():\n    return 0\n",
                    wiring: "def wire():\n    return 9\n"},
                   {MOD: _qmods({"name": [True, False], "keep": [True, True, True, False]})})
    (grepo / MOD).unlink()
    (grepo / modr).write_text("from c0gpkg.wiring import helper\n\n\ndef keep():\n    return helper()\n")
    (grepo / wiring).write_text("def wire():\n    return 9\n\n\ndef helper():\n    return 1\n")
    docs = {wiring: _qmods({"helper": [True, False], "wire": [False]})}
    monkeypatch.setattr(gate, "mutation_run", lambda m: {"modules": {x: docs[x] for x in m if x in docs}})
    (grepo / "contraction/rename_map.json").write_text(json.dumps({"renames": [
        {"old": "c0gpkg.mod", "new": "c0gpkg.modr"}, {"old": "c0gpkg.mod.name", "new": "c0gpkg.modr.keep"}],
        "pairs": []}))
    for grown, passed in ((4, False), (6, True)):
        docs[modr] = _qmods({"keep": [True] * grown})
        ok, d = gate.g_mutation(b, b)
        assert ok is passed and d["fell"] == [] and d["pair_problems"] == [] and d["missing_modules"] == [], grown
        assert d["lost_functions"] == ([] if passed else [f"{MOD}:name"]), grown


def test_gate_sums_the_destinations_base_mutants_over_every_module_of_its_group(grepo, monkeypatch):
    """Review C0-round3-code F1: mod.py and mod2.py each defined ``keep`` (4 mutants) at the base and are both renamed
    into merged.py; ``name`` (2 mutants, mod.py) is mapped into merged.keep. keep's base size is 4 + 4 = 8, so a merged
    keep of 6 did not take in name's code (it is smaller than the two keeps it replaces) and name stays lost; at 10 it
    did. Counting the largest base keep alone (4) would excuse name at 6."""
    wiring, mod2, merged = "src/c0gpkg/wiring.py", "src/c0gpkg/mod2.py", "src/c0gpkg/merged.py"
    b = _base_with(grepo, "base-two-keeps",
                   {MOD: "def name():\n    return 1\n\n\ndef keep():\n    return 0\n",
                    mod2: "def keep():\n    return 2\n", wiring: "def wire():\n    return 9\n"},
                   {MOD: _qmods({"name": [True, False], "keep": [True, True, True, False]}),
                    mod2: _qmods({"keep": [True, True, True, False]})})
    (grepo / MOD).unlink()
    (grepo / mod2).unlink()
    (grepo / merged).write_text("from c0gpkg.wiring import helper\n\n\ndef keep():\n    return helper()\n")
    (grepo / wiring).write_text("def wire():\n    return 9\n\n\ndef helper():\n    return 1\n")
    docs = {wiring: _qmods({"helper": [True, False], "wire": [False]})}
    monkeypatch.setattr(gate, "mutation_run", lambda m: {"modules": {x: docs[x] for x in m if x in docs}})
    (grepo / "contraction/rename_map.json").write_text(json.dumps({"renames": [
        {"old": "c0gpkg.mod", "new": "c0gpkg.merged"}, {"old": "c0gpkg.mod2", "new": "c0gpkg.merged"},
        {"old": "c0gpkg.mod.name", "new": "c0gpkg.merged.keep"}], "pairs": []}))
    for grown, passed in ((6, False), (10, True)):
        docs[merged] = _qmods({"keep": [True] * grown})
        ok, d = gate.g_mutation(b, b)
        assert ok is passed and d["fell"] == [] and d["pair_problems"] == [] and d["missing_modules"] == [], grown
        assert d["lost_functions"] == ([] if passed else [f"{MOD}:name"]), grown


def test_mutation_compare_does_not_round_a_lost_kill_away_in_a_large_group():
    """Review C0-round2-code N4: 20,000 of 40,000 killed at the base, 19,999 of 40,000 now. Rounded to 4 decimals both
    shares are 0.5; compared exactly, the share fell."""
    base = {"m.py": {"total": 40000, "killed": 20000, "mutants": []}}
    cur = {"m.py": {"total": 40000, "killed": 19999, "mutants": []}}
    assert mutation.compare(base, cur, [(["m.py"], ["m.py"])], {})["share_fell"] == ["m.py"]
    cur["m.py"]["killed"] = 20000
    assert mutation.compare(base, cur, [(["m.py"], ["m.py"])], {})["share_fell"] == []


def _proc(code: int, out: str = "", err: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(["x"], code, out, err)


def test_gate_mypy_and_ruff_fail_when_the_checker_did_not_finish_or_a_suppression_was_added(grepo, monkeypatch):
    """Review C0-round1 F4: a blocking mypy error (exit 2, or "prevented further checking") hides every other error, and
    a ruff crash prints nothing: neither may count as fewer findings. Added ``type: ignore`` / ``noqa`` lines would
    lower the counts instead of fixing anything."""
    monkeypatch.setattr(gate, "sealed", lambda: ["src/c0gpkg/sealed.py"])
    one = "src/c0gpkg/mod.py:2: error: Returning Any  [no-any-return]\nFound 1 error in 1 file\n"
    for proc, passed in (
        (_proc(1, one), True),
        (_proc(0, "Success: no issues found\n"), True),
        (_proc(2, "src/c0gpkg/bad.py:2: error: Unexpected EOF\nFound 1 error in 1 file (errors prevented further "
                  "checking)\n"), False),
        (_proc(1, "src/c0gpkg/bad.py: error: Duplicate module named 'bad'\n"
                  "Found 1 error in 1 file (errors prevented further checking)\n"), False),
        (_proc(2, "", "mypy: can't read file 'src'\n"), False),
        (_proc(1, "src/c0gpkg/a.py:3: error: X  [misc]\nFound 1 error in 1 file (errors prevented further checking)\n"),
         False),
        (_proc(1, "", "something crashed\n"), False),  # exit 1 with no error line: not a finished check
    ):
        monkeypatch.setattr(gate, "sh", lambda *a, p=proc, **k: p)
        ok, d = gate.g_mypy(False)
        assert ok is passed, proc.stdout
        assert ("tool_failed" in d) is (not passed)
    for proc, passed in ((_proc(1, json.dumps([{}] * 5)), True), (_proc(0, "[]"), True), (_proc(2, ""), False),
                         (_proc(2, "[]"), False), (_proc(1, ""), False), (_proc(0, ""), False),
                         (_proc(1, "error: not json"), False), (_proc(1, "{}"), False), (_proc(1, json.dumps([{}] * 6)),
                                                                                         False)):
        monkeypatch.setattr(gate, "sh", lambda *a, p=proc, **k: p)
        assert gate.g_ruff()[0] is passed, proc
    # suppressions: the baseline holds 1 type: ignore in src/ and 1 noqa
    monkeypatch.setattr(gate, "mypy_counts", lambda: {})
    monkeypatch.setattr(gate, "ruff_count", lambda: 0)
    assert gate.g_mypy(False)[0] and gate.g_ruff()[0]
    extra = grepo / "src/c0gpkg/extra.py"
    for text in ("x = 1  # type: ignore\n", "# mypy: ignore-errors\n", "# mypy: disable-error-code=arg-type\n",
                 "import typing\n\n\n@typing.no_type_check\ndef f(): ...\n"):
        extra.write_text(text)
        ok, d = gate.g_mypy(False)
        assert not ok and d["type_ignores"] == 2, text
    extra.write_text("x = 1  # noqa: E501\n")
    ok, d = gate.g_ruff()
    assert not ok and d["noqa"] == 2
    extra.unlink()
    # C2 (§12.7): a coded ignore in a sealed file is allowed and counted apart; an uncoded one fails
    (grepo / "src/c0gpkg/sealed.py").write_text("x: int = f()  # type: ignore[no-any-return]  # reason\n")
    ok, d = gate.g_mypy(True)
    assert ok and d["type_ignores_sealed"] == 1 and d["type_ignores"] == 1
    (grepo / "src/c0gpkg/sealed.py").write_text("x: int = f()  # type: ignore\n")
    ok, d = gate.g_mypy(True)
    assert not ok and d["uncoded_ignores_sealed"] == 1


def test_ci_runs_the_gates_static_checks_and_static_fails_like_the_gate(grepo, monkeypatch, capsys):
    ci = (Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml").read_text()
    assert "uv run python tools/gate.py static" in ci and "grep -c" not in ci
    monkeypatch.setattr(gate, "mypy_counts", lambda: {})
    monkeypatch.setattr(gate, "ruff_count", lambda: 0)
    assert gate.main(["static"]) == 0
    capsys.readouterr()

    def crashed() -> int:
        raise gate.ToolFailed("ruff exit 2")

    monkeypatch.setattr(gate, "ruff_count", crashed)
    assert gate.main(["static"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["gates"]["ruff"] == {"tool_failed": "ruff exit 2", "baseline": 5, "passed": False}


def test_gate_mutants_still_killed_counts_a_mutant_missing_from_the_run_as_lost(grepo, monkeypatch):
    """Review C0-round1 F9: the C3 gate and ``mutation.compare`` share one rule."""
    _g(grepo, "tag", "contraction-code-done")
    (grepo / "docs/mutation-code-done.json").write_text(json.dumps({"modules": {MOD: _mutants([True, True])}}))
    _edit(grepo, "tests/test_c0_a.py", "== 2", "== 2  # reorganised")
    monkeypatch.setattr(gate, "mutation_run", lambda m: {"modules": {MOD: _mutants([True])}})
    ok, d = gate.g_mutants_still_killed("contraction-code-done")
    assert not ok and d["lost"] == [f"{MOD}:name#2"]
    monkeypatch.setattr(gate, "mutation_run", lambda m: {"modules": {}})
    assert gate.g_mutants_still_killed("contraction-code-done")[1]["lost_count"] == 2


# --- frozen names (§12.1 J) ----------------------------------------------------------------------------------------

def _runtime_nodes(tree) -> list:
    """Every node except those under ``if TYPE_CHECKING:`` and inside annotations (not run-time uses; §12.7 lets C2
    add them)."""
    import ast

    skip: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            skip |= {id(n) for b in node.body for n in ast.walk(b)}
        anns = [getattr(node, "annotation", None), getattr(node, "returns", None)]
        skip |= {id(n) for a in anns if isinstance(a, ast.expr) for n in ast.walk(a)}
    return [n for n in ast.walk(tree) if id(n) not in skip]


def _frozen_uses(repo: Path, files: list[str]) -> set[tuple[str, str]]:
    """(module, name) of every unsealed ``tariff_compiler`` name the files import at run time, and of every attribute
    they reach through a binding of an unsealed module."""
    import ast

    sealed_files = set(json.loads((repo / "prereg/hashes.json").read_text())["sources"])

    def path_of(q: str) -> str | None:
        stem = "src/" + q.replace(".", "/")
        return next((p for p in (stem + ".py", stem + "/__init__.py") if (repo / p).is_file()), None)

    def unsealed(q: str) -> bool:
        return q.startswith("tariff_compiler") and path_of(q) not in sealed_files

    uses: set[tuple[str, str]] = set()
    for rel in files:
        parts = rel[len("src/"):-3].split("/")[:-1]
        nodes = _runtime_nodes(ast.parse((repo / rel).read_text()))
        binds: dict[str, str] = {}
        for node in nodes:
            if isinstance(node, ast.ImportFrom):
                base = ".".join(parts[: len(parts) - node.level + 1] + [node.module or ""]).strip(".") \
                    if node.level else (node.module or "")
                for a in node.names:
                    q = f"{base}.{a.name}"
                    if unsealed(base) and (path_of(q) is None or unsealed(q)):  # a sealed module is not a name
                        uses.add((base, a.name))
                        binds |= {a.asname or a.name: q} if path_of(q) else {}
            elif isinstance(node, ast.Import):
                binds |= {a.asname: a.name for a in node.names if a.asname and path_of(a.name) and unsealed(a.name)}
        uses |= {(binds[n.value.id], n.attr) for n in nodes
                 if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in binds}
    return uses


def test_frozen_names_hold_every_name_the_sealed_files_and_replay_keys_reach_in_unsealed_modules():
    """Review C0-round1 F6, F8: renaming ``blobs.put`` would break the sealed fetch paths at run time, and a C1 change
    to ``replay_keys.py`` could make the derived keys mirror the saved ones. Every such name is frozen, and
    ``replay_keys.py`` itself may not change."""
    repo = Path(__file__).resolve().parents[1]
    spec = json.loads((repo / "tools/frozen_names.json").read_text())
    frozen = {(e["module"], e["name"]) for e in spec["imports"]}
    sealed_files = sorted(json.loads((repo / "prereg/hashes.json").read_text())["sources"])
    rk = "src/tariff_compiler/replay_keys.py"
    uses = _frozen_uses(repo, [*sealed_files, rk])
    assert {("tariff_compiler.data.blobs", "put"), ("tariff_compiler.paths", "BENCH"),
            ("tariff_compiler.devrun.wiring", "_descriptor")} <= uses  # the collector sees all three kinds
    assert sorted(uses - frozen) == []
    assert rk in spec["unchanged_files"]
