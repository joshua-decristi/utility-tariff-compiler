"""The $ rules on a list price (llm/models.ListPrice), defined once and used by the roster, the orchestrator's tiers and
reference members, the B2 worst cases and the run slice. Expected values are hand derivations at USD per 1M tokens."""

from __future__ import annotations

import pytest

from tariff_compiler.compiler.baselines import Attempt, SliceExhausted, SliceGuard, list_usd
from tariff_compiler.llm.models import REPLY_EST_PER_TOKEN, price_for
from tariff_compiler.orchestrator.machine import Member, ReferenceSet, Tier

GLM = "z-ai/glm-5.3-flash"  # 0.0356 in, 0.0815 out


def test_usage_is_priced_per_million_tokens_at_the_input_and_output_list_prices():
    assert price_for(GLM).usage_usd(1_000_000, 0) == pytest.approx(0.0356, rel=1e-12)
    assert price_for(GLM).usage_usd(0, 1_000_000) == pytest.approx(0.0815, rel=1e-12)
    assert price_for(GLM).usage_usd(2_000, 500) == pytest.approx((2_000 * 0.0356 + 500 * 0.0815) / 1e6, rel=1e-12)


def test_a_calls_worst_case_is_its_prompt_and_max_tokens_at_the_output_price():
    assert price_for(GLM).worst_case_usd(1_000, 16_384) == pytest.approx((1_000 * 0.0356 + 16_384 * 0.0815) / 1e6,
                                                                       rel=1e-12)


def test_a_compiles_worst_case_adds_each_retry_with_the_previous_reply_and_the_retry_template():
    # retry prompt: 1000 + 2 x 100 + 30 = 1230 estimator tokens; first call + 3 retries, each at 100 tokens out
    assert REPLY_EST_PER_TOKEN == 2
    first, retry = 1_000 * 0.0356 + 100 * 0.0815, 1_230 * 0.0356 + 100 * 0.0815
    assert price_for(GLM).compile_worst_usd(1_000, 100, 30, 3) == pytest.approx((first + 3 * retry) / 1e6, rel=1e-12)
    assert price_for(GLM).compile_worst_usd(1_000, 100, 30, 0) == pytest.approx(first / 1e6, rel=1e-12)


def test_tiers_and_reference_members_carry_the_same_price_rules_as_the_roster():
    tier = Tier("cheap", GLM, "z-ai", lambda messages, k: Attempt(k, "ok"), 0.0356, 0.0815, 16_384)
    member = Member("z-ai", GLM, lambda messages, k: Attempt(k, "ok"), 0.0356, 0.0815, 16_384)
    for priced in (tier, member):
        assert priced.worst_case_usd(1_000, 16_384) == price_for(GLM).worst_case_usd(1_000, 16_384)
        assert priced.compile_worst_usd(1_000, 16_384, 30, 1) == price_for(GLM).compile_worst_usd(1_000, 16_384, 30, 1)


def test_a_reference_sets_worst_case_for_one_member_is_that_members_compile_worst_case():
    first = [{"role": "user", "content": "x" * 40}]  # 40 bytes / 2 + 16 = 36 estimator tokens
    member = Member("z-ai", GLM, lambda messages, k: Attempt(k, "ok"), 0.0356, 0.0815, 16_384)
    refs = ReferenceSet([member], {}, first, None, lambda a, v5: None, retry_overhead=30)
    assert refs.worst(["z-ai"]) == (2, member.compile_worst_usd(36, 16_384, 30, 1))


def test_list_spend_counts_only_calls_that_returned_and_prices_their_reported_usage():
    ok = Attempt(0, "ok", prompt_tokens=2_000, completion_tokens=500)
    assert list_usd(price_for(GLM), ok) == price_for(GLM).usage_usd(2_000, 500)
    assert list_usd(price_for(GLM), Attempt(0, "failed", prompt_tokens=2_000, completion_tokens=500)) == 0.0


def test_the_slice_guard_allows_holds_up_to_its_slice_inclusive_and_refuses_past_it():
    guard = SliceGuard(0.5)
    guard.hold(0.25)
    guard.hold(0.25)  # exactly the slice
    assert guard.held_usd == 0.5
    with pytest.raises(SliceExhausted, match="over the run slice"):
        guard.hold(0.001)
    assert guard.held_usd == 0.5
    edge = SliceGuard(0.5)
    edge.hold(0.5 + 1e-12)  # the guard's tolerance: a worst case at the slice plus 1e-12 still fits
    assert edge.held_usd == 0.5 + 1e-12
