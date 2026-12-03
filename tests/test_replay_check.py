"""The replay check's own logic on synthetic inputs: volatile-field removal and comparison, its count of re-derived
cache keys, its re-hash of the response cache, and its refusal of a scratch root inside the repository. Expected
values are the check's documented rules applied by hand."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"tool_{name}", TOOLS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


replay = _load("replay_check")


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
    # text rules blank only their matches; per-item keys are masked in the differing paths
    ta, tb = tmp_path / "a.md", tmp_path / "b.md"
    ta.write_text("commit `abc123` ok\n")
    tb.write_text("commit `def456` ok\n")
    assert replay.compare_file(ta, tb, "docs/r.md", vol) == (True, [])
    assert replay.diff_paths({"0123456789abcdef01": 1}, {"0123456789abcdef01": 2}) == [".<id>"]


def test_replay_comparison_sees_a_changed_writer_format_with_equal_content(tmp_path):
    """Indent, key order, non-ASCII escaping, number spelling and the final newline are the file format; only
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
    """The key is the sha256 of the request body as canonical JSON (sorted keys, no spaces, UTF-8)."""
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
    """``utc replay-keys`` on an invented world: two spike call records whose saved keys came from the pinned prompt,
    and one whose call is not in the plan. Unchanged: 2 equal, 1 not re-derived. After one word of the prompt changes:
    2 differ."""
    from scripted_world import PAGES, ROWS, SPLIT, desc, root_with_prompts, write_bench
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
