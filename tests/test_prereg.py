"""The prereg-v0 pin is recomputed from the working tree.

A failure here means a pinned artifact, version, parameter or filter/scoring source changed. After the tag that
is an amendment: log it in prereg/AMENDMENTS.md with admitted counts before and after, then update the entry
in prereg/hashes.json. Never update the hash alone.
"""

from __future__ import annotations

import json
from fractions import Fraction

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


def _is_price(v: object) -> bool:
    """A price field that is absent, zero or "0" is not a price."""
    return v is not None and float(v) != 0  # type: ignore[arg-type]


def endpoint_choice(entry: dict) -> str | None:
    """The endpoint rule on one saved listing entry: the pinned tag, or None when no endpoint qualifies. A
    service-tier variant of a provider's endpoint (a tag ending "/flex" or "/priority") is left out (owner)."""
    def qualifies(e: dict) -> bool:
        return (e["tools"] and e["structured_outputs"] and not e["tag"].endswith(("/flex", "/priority"))
                and (e.get("max_completion_tokens") is None or e["max_completion_tokens"] >= 8192)
                and (e.get("context_length") is None or e["context_length"] >= 65_536)
                and not _is_price(e.get("request"))
                and not (_is_price(e.get("internal_reasoning"))
                         and float(e["internal_reasoning"]) > float(e["completion"])))

    def key(e: dict) -> tuple:
        return (12_000 * Fraction(e["prompt"]) + 3_000 * Fraction(e["completion"]),
                _is_price(e.get("input_cache_write")), e["tag"])

    ok = [e for e in entry["endpoints"] if qualifies(e)]
    return min(ok, key=key)["tag"] if ok else None


FRONTIER_IDS = {"openai/gpt-6.2-sol", "google/gemini-4-neon"}


def test_roster_prices_and_routes_match_the_saved_openrouter_listing():
    saved = json.loads((paths.ROOT / "prereg" / "openrouter_prices.json").read_text())
    listing, frontier_input = saved["models"], saved["frontier_input_per_m"]
    assert set(listing) == models.ALLOWED_MODELS == {"z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash",
                                                       "qwen/qwen3.8-flash", *FRONTIER_IDS}
    assert set(frontier_input) - {"rule"} == FRONTIER_IDS
    ruled = 0
    for mid, price in models.ROSTER.items():
        (ep,) = [e for e in listing[mid]["endpoints"] if e["tag"] == price.endpoint]
        assert ep["provider_name"] == price.provider_name
        prompt = float(ep["prompt"]) * 1e6
        assert price.listed_prompt_per_m == pytest.approx(prompt)
        if mid in FRONTIER_IDS:  # input at the higher of the prompt and cache-write prices
            write = float(ep.get("input_cache_write") or 0) * 1e6
            assert price.usd_per_m_in == pytest.approx(max(prompt, write)), mid
            assert (frontier_input[mid]["endpoint"], frontier_input[mid]["prompt"], frontier_input[mid]["input"]) \
                == (price.endpoint, pytest.approx(prompt), pytest.approx(price.usd_per_m_in))
            assert frontier_input[mid]["input_cache_write"] == pytest.approx(write)
        else:  # the cheap pins keep their prompt price
            assert price.usd_per_m_in == pytest.approx(prompt) and price.usd_per_m_prompt is None, mid
        assert float(ep["completion"]) * 1e6 == pytest.approx(price.usd_per_m_out)
        if "reasoning" in listing[mid]:
            assert price.reasoning_mandatory == bool(listing[mid]["reasoning"].get("mandatory"))
        if mid in ("z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash"):  # pinned before the endpoint rule
            level = listing[mid]["model_level"]
            assert (float(level["prompt"]), float(level["completion"])) == (float(ep["prompt"]),
                                                                             float(ep["completion"]))
        else:
            assert all("tools" in e and "structured_outputs" in e for e in listing[mid]["endpoints"])
            assert price.endpoint == endpoint_choice(listing[mid]), mid
            ruled += 1
    assert ruled == 1 + len(FRONTIER_IDS)


def _ep(tag: str, prompt: str = "0.000002", completion: str = "0.00001", **extra: object) -> dict:
    return {"tag": tag, "prompt": prompt, "completion": completion, "max_completion_tokens": 128000,
            "context_length": 1_000_000, "tools": True, "structured_outputs": True, **extra}


@pytest.mark.parametrize(("endpoints", "chosen"), [
    # "0" per request and an image price are not prices these requests incur
    ([_ep("b", request="0", image="0.001"), _ep("c", prompt="0.000003")], "b"),
    # a non-zero per-request price excludes, even on the cheapest endpoint
    ([_ep("a", request="0.001"), _ep("b", prompt="0.000003")], "b"),
    # internal reasoning above completion excludes; equal to it does not
    ([_ep("a", internal_reasoning="0.00002"), _ep("b", prompt="0.000003")], "b"),
    ([_ep("a", internal_reasoning="0.00001"), _ep("b", prompt="0.000003")], "a"),
    # equal list $: the one without a cache-write price, then the first tag alphabetically
    ([_ep("a", input_cache_write="0.0000025"), _ep("z")], "z"),
    ([_ep("z", input_cache_write="0.0000025"), _ep("m", input_cache_write="0.0000025")], "m"),
    ([_ep("a", input_cache_write="0")], "a"),
    # a 4096-token completion limit, a short context, or no structured outputs excludes; none stated passes
    ([_ep("a", max_completion_tokens=4096), _ep("b", prompt="0.000003")], "b"),
    ([_ep("a", context_length=32_768), _ep("b", prompt="0.000003")], "b"),
    ([_ep("a", structured_outputs=False), _ep("b", prompt="0.000003")], "b"),
    ([_ep("a", max_completion_tokens=None, context_length=None)], "a"),
    # the reference call weighs output: cheaper output wins at a higher input price
    ([_ep("a", prompt="0.000001", completion="0.00002"), _ep("b", prompt="0.000002", completion="0.00001")], "b"),
    ([_ep("a", request="0.001")], None),
    # a service tier of an endpoint is left out, however cheap; a tag merely containing the word is not
    ([_ep("p/flex", prompt="0.000001"), _ep("p/priority", prompt="0.000001"), _ep("q", prompt="0.000003")], "q"),
    ([_ep("flexible", prompt="0.000001"), _ep("q", prompt="0.000003")], "flexible"),
])
def test_endpoint_rule_on_invented_endpoints(endpoints, chosen):
    assert endpoint_choice({"endpoints": endpoints}) == chosen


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
