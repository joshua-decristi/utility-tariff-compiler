"""``tools/key_scan.py`` on invented roots: it finds key-shaped strings in every kind of store the project writes
(plain files, SQLite values split across overflow pages, tar members), never opens ``.env`` files, symbolic links or
local notes, and prints counts only. Every key here is invented."""

from __future__ import annotations

import importlib.util
import io
import json
import sqlite3
import subprocess
import sys
import tarfile
from pathlib import Path
from types import ModuleType

TOOLS = Path(__file__).resolve().parents[1] / "tools"
KEY = "sk-or-v1-" + "0a" * 32  # the issued shape, invented
SENTINEL = "sk-or-v1-TESTSENTINEL0123456789abcdef"  # loose shape only


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("key_scan_tool", TOOLS / "key_scan.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ks = _load()


def _db(path: Path, values: list[str]) -> None:
    con = sqlite3.connect(path)
    with con:
        con.execute("CREATE TABLE t (v TEXT)")
        con.executemany("INSERT INTO t VALUES (?)", [(v,) for v in values])
    con.close()


def test_a_sqlite_value_split_across_overflow_pages_is_found_by_the_sql_read(tmp_path):
    """200 keys in one value span several 4 KiB overflow pages; each page starts with a 4-byte pointer, so the raw
    bytes lose the keys cut at a page boundary. The SQL read finds all 200."""
    _db(tmp_path / "c.sqlite", [KEY * 200])
    data = (tmp_path / "c.sqlite").read_bytes()
    raw, sql = ks._new(), ks._new()
    ks._match(raw, data)
    ks._sql(sql, data, None)
    assert raw["issued"] < 200
    assert sql["issued"] == 200 and sql["sqlite_rows"] == 1


def test_scan_counts_by_area_skips_env_links_and_notes_and_prints_no_path_or_match(tmp_path, capsys):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_text(f"x = {SENTINEL!r}\n")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "src/a.py"], cwd=root, check=True)
    (root / "runs" / "r1" / "calls" / "u9").mkdir(parents=True)
    (root / "runs" / "r1" / "calls" / "u9" / "item-secret-name.json").write_text(json.dumps({"k": KEY}))
    (root / "data" / "cache").mkdir(parents=True)
    _db(root / "data" / "cache" / "responses.sqlite", ["[REDACTED] ok", "plain"])
    (root / "data" / "spans").mkdir(parents=True)
    (root / "data" / "spans" / "llm.jsonl").write_text('{"kind": "call"}\n')
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "dump.csv.gz").write_bytes(b"\x1f\x8b not opened")
    (root / ".env").write_text(f"OPENROUTER_API_KEY={KEY}\n")
    (root / "src" / ".env.local").write_text(KEY)
    (root / ".agent").mkdir()
    (root / ".agent" / "notes.md").write_text(KEY)
    outside = tmp_path / "outside.txt"
    outside.write_text(KEY)
    (root / "data" / "spans" / "link.txt").symlink_to(outside)
    (root / "backup").mkdir()
    db_bytes = (root / "data" / "cache" / "responses.sqlite").read_bytes()
    with tarfile.open(root / "backup" / "b.tar", "w") as tf:
        for name, data in [
            ("runs/r1/calls/x.json", KEY.encode()),
            ("data/cache/responses.sqlite", db_bytes),
            ("data/.env", KEY.encode()),
        ]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

    assert ks.main(["--root", str(root)]) == 1
    out = capsys.readouterr().out
    assert KEY not in out and SENTINEL not in out and "item-secret-name" not in out and "u9" not in out
    r = json.loads(out)
    a = r["areas"]
    assert set(a) == {"tracked", "runs", "data/cache", "data/spans", "data/raw", "backup"}
    assert a["tracked"]["issued"] == 0 and a["tracked"]["loose"] == 1
    assert a["runs"]["issued"] == 1 and a["runs"]["files"] == 1
    assert a["data/cache"]["issued"] == 0 and a["data/cache"]["sqlite_rows"] == 2
    assert a["data/cache"]["redacted"] == 2  # once in the raw bytes, once in the SQL read
    assert a["data/spans"] == {**ks._new(), "files": 1, "bytes": 17}  # the link is not followed
    assert a["data/raw"]["archives_not_opened"] == 1
    assert a["backup"]["tar_members"] == 2 and a["backup"]["issued"] == 1 and a["backup"]["sqlite_rows"] == 2
    assert r["env_files_skipped"] == 2 and r["total"]["issued"] == 2


def test_scan_exits_zero_when_no_issued_key_is_found(tmp_path, capsys):
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "x.json").write_text(SENTINEL)
    assert ks.main(["--root", str(tmp_path)]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["total"]["issued"] == 0 and r["areas"]["runs"]["loose"] == 1
