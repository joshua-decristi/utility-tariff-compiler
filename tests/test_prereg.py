"""The prereg-v0 pin is recomputed from the working tree.

A failure here means a pinned artifact, version, parameter or filter/scoring source changed. After the tag that
is an amendment: log it in prereg/AMENDMENTS.md with admitted counts before and after, then update the entry
in prereg/hashes.json. Never update the hash alone.
"""

from __future__ import annotations

import json

import pytest

from tariff_compiler import paths, prereg
from tariff_compiler.llm import models

PIN = json.loads(prereg.HASHES.read_text())
NOW = prereg.compute()
AMEND = "pinned {} changed: log it in prereg/AMENDMENTS.md before updating prereg/hashes.json"


def test_pin_is_marked_delegated_and_amendments_file_exists():
    assert PIN["ratified"] == "delegated"
    assert (paths.ROOT / "prereg" / "AMENDMENTS.md").exists()
    assert "ratified: delegated" in (paths.ROOT / "prereg" / "README.md").read_text()


@pytest.mark.parametrize("path", sorted(PIN["artifacts"]))
def test_pinned_artifact_hash(path):
    assert NOW["artifacts"].get(path) == PIN["artifacts"][path], AMEND.format(path)


@pytest.mark.parametrize("path", sorted(PIN["sources"]))
def test_pinned_filter_and_scoring_source_hash(path):
    assert NOW["sources"].get(path) == PIN["sources"][path], AMEND.format(path)


@pytest.mark.parametrize("path", sorted(PIN["untracked"]))
def test_pinned_spec_and_runbook_hash(path):
    if not (paths.ROOT / path).exists():
        pytest.skip(f"{path} is git-ignored and absent from this checkout")
    assert NOW["untracked"][path] == PIN["untracked"][path], AMEND.format(path)


def test_pinned_versions_and_parameters():
    assert NOW["versions"] == PIN["versions"], AMEND.format("versions/parameters")


def test_pin_covers_every_listed_file_and_both_splits():
    assert set(PIN["artifacts"]) == set(prereg.ARTIFACTS) and set(PIN["sources"]) == set(prereg.SOURCES)
    assert set(PIN["untracked"]) == set(prereg.UNTRACKED)
    split = json.loads((paths.BENCH / "split.json").read_text())
    v0 = json.loads((paths.BENCH / "split-v0.json").read_text())
    assert PIN["split_sha256"] == {"split": split["sha256"], "split_v0": v0["sha256"]}
    assert split["base_sha256"] == v0["sha256"]
    plan = json.loads((paths.ROOT / "prereg" / "p05-plan.json").read_text())
    assert plan["split_sha256"] == split["sha256"] and plan["worst_case_usd"]["total"] <= plan["sub_budget_usd"]


NAMED_DEV = {"6455", "9094", "15473", "16609"}  # seen before the split was frozen: dev whenever it put them in test


def test_committed_split_is_the_overlay_rule_applied_to_the_committed_inputs():
    """split.json must be what the rule gives today, not only match its own pinned hash: a utility added to
    preinspected.json without re-running `utc split-overlay` fails here. Batch-only over the real bench:
    failures report booleans and counts, never an item."""
    from tariff_compiler.bench import build
    from tariff_compiler.bench import split as sp

    keys = ("label", "eiaid", "status", "complexity", "doc_sha256")  # the instance view `utc split-overlay` uses
    inst = [{k: r[k] for k in keys} for r in map(json.loads, build.INSTANCES.read_text().splitlines())
            if r["status"] in ("gtr", "gtr_unknown")]
    v0 = json.loads(sp.SPLIT_V0_PATH.read_text())
    cur = json.loads(sp.SPLIT_PATH.read_text())
    base_reproduced = sp.make_split(inst) == v0
    assert base_reproduced, "make_split(instances.jsonl) does not reproduce split-v0.json"
    moves = sp.load_moves(sp.PREINSPECTED_PATH)
    overlay_matches = sp.apply_overlay(v0, inst, moves)["sha256"] == cur["sha256"]
    assert overlay_matches, "split.json != apply_overlay(split-v0.json, instances.jsonl, preinspected.json): re-run it"
    named_listed = len(NAMED_DEV & set(moves))
    assert named_listed == len(NAMED_DEV), f"{len(NAMED_DEV) - named_listed} named utilities missing from preinspected.json"
    in_test = sum(cur["utilities"].get(u) == "test" for u in set(moves) | NAMED_DEV)
    assert in_test == 0, f"{in_test} inspected or named utilities are still in test"
    dev_to_test = sum(s == "dev" and cur["utilities"].get(u) != "dev" for u, s in v0["utilities"].items())
    assert dev_to_test == 0, f"{dev_to_test} utilities moved dev -> test"


def test_roster_prices_and_routes_match_the_saved_openrouter_listing():
    listing = json.loads((paths.ROOT / "prereg" / "openrouter_prices.json").read_text())["models"]
    assert set(listing) == models.ALLOWED_MODELS == {"z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash",
                                                       "qwen/qwen3.8-flash"}
    for mid, price in models.ROSTER.items():
        (ep,) = [e for e in listing[mid]["endpoints"] if e["tag"] == price.endpoint]
        assert ep["provider_name"] == price.provider_name
        assert float(ep["prompt"]) * 1e6 == pytest.approx(price.usd_per_m_in)
        assert float(ep["completion"]) * 1e6 == pytest.approx(price.usd_per_m_out)
        level = listing[mid]["model_level"]
        assert (float(level["prompt"]), float(level["completion"])) == (float(ep["prompt"]), float(ep["completion"]))


def test_scan_tool_labels_split_v0_from_split_v0_json_and_writes_only_where_told(tmp_path):
    """The pinned scan behind preinspected.json must reproduce its split_v0 column after the overlay (which moved
    test utilities to dev in split.json), and must not write per-utility detail into prereg/. Synthetic repo and
    transcript only."""
    import subprocess
    import sys

    tool = paths.ROOT / "prereg" / "tools" / "scan_transcripts.py"
    repo = tmp_path / "repo"
    (repo / "bench-v0").mkdir(parents=True)
    sha = "ab" * 32
    (repo / "bench-v0" / "instances.jsonl").write_text(json.dumps(
        {"eiaid": 90001, "label": "c" * 24, "utility": "Synthetic Power Cooperative", "doc_sha256": sha}) + "\n")
    (repo / "bench-v0" / "split-v0.json").write_text(json.dumps({"utilities": {"90001": "test"}}))
    (repo / "bench-v0" / "split.json").write_text(json.dumps({"utilities": {"90001": "dev"}}))  # after the overlay
    transcript = tmp_path / "agent-synthetic.jsonl"
    transcript.write_text("\n".join(json.dumps(e) for e in (
        {"message": {"content": [{"type": "tool_use", "id": "t1", "name": "Read",
                                  "input": {"file_path": f"data/raw/blobs/{sha}"}}]}},
        {"message": {"content": [{"type": "tool_result", "tool_use_id": "t1",
                                  "content": "Synthetic Power Cooperative tariff"}]}},
    )) + "\n")
    before = sorted(p.name for p in tool.parent.iterdir())

    out = tmp_path / "scan.json"
    run = subprocess.run([sys.executable, "-I", str(tool), str(repo), "--out", str(out), str(transcript)],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    (row,) = json.loads(out.read_text())["rows"]
    assert (row["eiaid"], row["split_v0"]) == ("90001", "test")

    inside = paths.ROOT / "prereg" / "tools" / "scan_out.json"
    try:
        refused = subprocess.run([sys.executable, "-I", str(tool), str(repo), "--out", str(inside), str(transcript)],
                                 capture_output=True, text=True, timeout=60)
        assert refused.returncode != 0 and not inside.exists()
    finally:
        inside.unlink(missing_ok=True)  # never leave a write into prereg/ behind, even when the check fails
    default = subprocess.run([sys.executable, "-I", str(tool), str(repo), str(transcript)],
                             capture_output=True, text=True, timeout=60)
    assert default.returncode == 0 and (repo / "data" / "work" / "scan_out.json").exists()  # git-ignored dir
    assert sorted(p.name for p in tool.parent.iterdir()) == before
