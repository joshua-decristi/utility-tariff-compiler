"""P0.5 spike plan: stratified dev selection and worst-case cost at the pinned prices (synthetic rows)."""

from __future__ import annotations

import random

import pytest

from tariff_compiler.bench import plan
import tariff_compiler.spike.wiring as _rn_0


def test_allocation_is_largest_remainder_with_one_per_stratum():
    sizes = {"TOU": 40, "demand": 27, "flat": 18, "tiered": 9, "TOU+tiers": 6}
    # quotas 8.0 / 5.4 / 3.6 / 1.8 / 1.2 -> floors 8,5,3,1,1 (18); remainders .8 (tiered) and .6 (flat) get the last 2
    assert plan.allocate(sizes, 20) == {"TOU": 8, "demand": 5, "flat": 4, "tiered": 2, "TOU+tiers": 1}
    assert plan.allocate({"TOU": 98, "flat": 1, "tiered": 1}, 20) == {"TOU": 18, "flat": 1, "tiered": 1}
    assert plan.allocate({"TOU": 3, "flat": 2}, 20) == {"TOU": 3, "flat": 2}  # never more than exist


def _row(label, eiaid, doc, complexity="TOU", tokens=5000, status="gtr"):
    return {"label": label, "eiaid": eiaid, "doc_sha256": doc, "status": status, "complexity": complexity,
            "approx_tokens": tokens}


def test_selection_takes_only_dev_gtr_instances_with_docs_under_the_token_limit():
    rows = [_row(f"L{u}-{i}", u, f"d{u}-{i}", "TOU" if u < 8 else "flat") for u in range(12) for i in range(4)]
    # Each ineligible row is the only member of its stratum: admitting it would add that stratum to the plan.
    rows += [_row("Lbig", 0, "big", "tiered", tokens=20_001), _row("Lunk", 1, "u", "TOU+tiers", status="gtr_unknown"),
             _row("Ltest", 99, "t", "demand", tokens=10)]
    sides = {r["label"]: ("test" if r["eiaid"] == 99 else "dev") for r in rows}
    chosen = plan.select(rows, sides)
    # 32 TOU vs 16 flat eligible: 13.33 / 6.67 -> 13 + 7, nothing else
    assert sorted((c, sum(r["complexity"] == c for r in chosen)) for c in {r["complexity"] for r in chosen}) == [
        ("TOU", 13), ("flat", 7)]
    shuffled = rows[:]
    random.Random(7).shuffle(shuffled)
    assert [r["label"] for r in plan.select(shuffled, sides)] == [r["label"] for r in chosen]


def test_selection_caps_instances_per_utility_and_per_document_then_relaxes_to_fill():
    big = [_row(f"A{i}", 1, f"a{i}") for i in range(30)] + [_row("B0", 2, "b0")]
    picked = plan.select(big, {r["label"]: "dev" for r in big}, n=4)
    assert sorted(r["eiaid"] for r in picked) == [1, 1, 1, 2]  # 3 per utility, so B0 is taken
    one_doc = [_row(f"U{u}", u, "D1") for u in range(30)] + [_row("V", 99, "D2")]
    picked = plan.select(one_doc, {r["label"]: "dev" for r in one_doc}, n=3)
    assert sorted(r["doc_sha256"] for r in picked) == ["D1", "D1", "D2"]  # 2 per document, so D2 is taken
    only_a = big[:30]
    assert len(plan.select(only_a, {r["label"]: "dev" for r in only_a}, n=4)) == 4  # caps relax when nothing else fits


def test_worst_case_uses_pinned_prices_estimator_and_each_models_max_tokens_for_every_call():
    one = [{"label": "L", "eiaid": 1, "doc_sha256": "d", "complexity": "TOU", "approx_tokens": 5000}]
    wc = plan.worst_case_usd(one)
    # prompt estimate 2*5000 + 3000 = 13000; GLM x3 open + 1 closed (3000 in), DeepSeek x1, plus one probe each.
    # Amendment 1: GLM max_tokens 16384 (reasoning effort low) and a 1024-token probe; DeepSeek 4096 and 256.
    glm = 3 * (13000 * 0.0356 + 16384 * 0.0815) + (3000 * 0.0356 + 16384 * 0.0815) + (31 * 0.0356 + 1024 * 0.0815)
    ds = (13000 * 0.051 + 4096 * 0.567) + (31 * 0.051 + 256 * 0.567)
    assert wc["z-ai/glm-5.3-flash"] == pytest.approx(glm / 1e6, abs=1e-6)
    assert wc["deepseek/deepseek-v4.1-flash"] == pytest.approx(ds / 1e6, abs=1e-6)
    assert wc["total"] == pytest.approx((glm + ds) / 1e6, abs=2e-6)


def test_amending_the_plan_may_change_settings_but_never_the_selected_instances(tmp_path):
    """`utc plan-spike --amend` (R3 amendments): batch over the committed bench, identifiers only."""
    import json

    from tariff_compiler import paths, pipeline

    committed = json.loads((paths.ROOT / "prereg" / "p05-plan.json").read_text())
    out = tmp_path / "plan.json"
    out.write_text(json.dumps(committed | {"models": {}}, indent=2) + "\n")  # settings differ
    with pytest.raises(FileExistsError):
        _rn_0.plan_spike(out)
    assert _rn_0.plan_spike(out, amend=True)["sha256_after"] == plan_sha(out)
    assert json.loads(out.read_text()) == committed
    out.write_text(json.dumps(committed | {"instances": committed["instances"][1:]}, indent=2) + "\n")
    with pytest.raises(ValueError, match="never the selected instances"):
        _rn_0.plan_spike(out, amend=True)


def plan_sha(path):
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()
