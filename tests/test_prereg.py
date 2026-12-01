"""The prereg-v0 pin (hillclimb v6 §3 step 3) is recomputed from the working tree.

A failure here means a pinned artifact, version, parameter or filter/scoring source changed. After the tag that
is an amendment (R3): log it in prereg/AMENDMENTS.md with admitted counts before and after, then update the entry
in prereg/hashes.json. Never update the hash alone.
"""

from __future__ import annotations

import json

import pytest

from tariff_compiler import paths, prereg
from tariff_compiler.llm import models

PIN = json.loads(prereg.HASHES.read_text())
NOW = prereg.compute()
AMEND = "pinned {} changed: log it in prereg/AMENDMENTS.md (R3) before updating prereg/hashes.json"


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


def test_roster_prices_and_routes_match_the_saved_openrouter_listing():
    listing = json.loads((paths.ROOT / "prereg" / "openrouter_prices.json").read_text())["models"]
    assert set(listing) == models.ALLOWED_MODELS == {"z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash"}
    for mid, price in models.ROSTER.items():
        (ep,) = [e for e in listing[mid]["endpoints"] if e["tag"] == price.endpoint]
        assert ep["provider_name"] == price.provider_name
        assert float(ep["prompt"]) * 1e6 == pytest.approx(price.usd_per_m_in)
        assert float(ep["completion"]) * 1e6 == pytest.approx(price.usd_per_m_out)
        level = listing[mid]["model_level"]
        assert (float(level["prompt"]), float(level["completion"])) == (float(ep["prompt"]), float(ep["completion"]))
