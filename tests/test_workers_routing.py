"""The workers' routes through the existing compile machine, with hand-scripted workers (no model): every branch after
the critic (a repair with its kept findings, no finding kept, no repair left, the $ limit, a review that failed or
was skipped) and the existing guards that then decide; Locate's own ends; and that the critic's overall score never
changes a route, a request or the output.

The verifier is the real one on the invented two-page document of ``tests/agent_world.py`` ($10.00 a month on page 1,
10.0¢ per kWh on page 2): ``GOOD_L1`` is clean, ``NO_FIXED`` (the energy price alone) is clean too, ``BAD_L1`` has a
V2 failure. Every expected route is written from the machine's rules, not read from the code.
"""

from __future__ import annotations

from typing import Any

import pytest

from agent_world import META, PAGES
from scripted_world import BAD_L1, GOOD_L1, ir_reply
from tariff_compiler import paths
from tariff_compiler.compiler import prompt as ir_prompt
from tariff_compiler.compiler.baselines import Attempt
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.llm.models import price_for
from tariff_compiler.orchestrator.machine import Config, Critique, Limits, Located, Orchestrator, Tier
from tariff_compiler.verify.checks import InstanceVerifier, Verification

DS = "deepseek/deepseek-v4.1-flash"
TEMPLATE = ir_prompt.load_template(paths.ROOT / plan_mod.PROMPT_PATH)
FIRST = [{"role": "system", "content": "s"}, {"role": "user", "content": "the located pages"}]
NO_FIXED = ir_reply(10.0, fixed=False)
FINDING = 'review (critic): page 1: "Customer Charge: $10.00 per month": the fixed charge is missing'
USED = Attempt(0, "ok", prompt_tokens=1000, completion_tokens=100)  # a worker run's summed usage
UNIT = 0.01  # every worst case below is a multiple of this


def found(score: int | None = 8) -> Critique:
    return Critique("critic_findings", [FINDING], 1, {"quote_not_on_page": 1}, score, USED)


def clean(score: int | None = 9) -> Critique:
    return Critique("critic_no_findings", [], 0, {}, score, USED)


def dropped(score: int | None = 9) -> Critique:
    return Critique("critic_findings_dropped", [], 0, {"page_not_located": 2}, score, USED)


class Workers:
    """Scripted workers: ``reviews`` in order; worst cases in units of ``UNIT``."""

    model, price, critic_worst_usd = DS, price_for(DS), UNIT

    def __init__(self, reviews: list[Critique], located: Located | None = None) -> None:
        self.reviews, self.reviewed = list(reviews), []
        self.located = located or Located("located", [1, 2], FIRST, USED)

    def locate(self) -> Located:
        return self.located

    def compile_worst_usd(self, messages: list[dict[str, str]]) -> float:
        return UNIT

    def critique(self, attempt: Attempt, verification: Verification) -> Critique:
        self.reviewed.append(attempt.content)
        return self.reviews.pop(0)


class Send:
    def __init__(self, replies: list[str]) -> None:
        self.replies, self.requests = replies, []

    def __call__(self, messages: list[dict[str, str]], k: int) -> Attempt:
        self.requests.append(messages)
        return Attempt(k, "ok", content=self.replies[k], finish_reason="stop", prompt_tokens=1000,
                       completion_tokens=100)


def run(replies: list[str], reviews: list[Critique], *, critic_repairs: int = 1, max_usd: float = 1.0,
        located: Located | None = None) -> tuple[Any, Send, Workers]:
    send, w = Send(replies), Workers(reviews, located)
    p = price_for(DS)
    tier = Tier("cheap", DS, "deepseek", send, p.usd_per_m_in, p.usd_per_m_out, 4096)
    cfg = Config("workers", 0, v4=False, v5=False, tau_v4=None, limits=Limits(100, max_usd, 600.0),
                 critic_repairs=critic_repairs)
    out = Orchestrator(cfg, [tier], TEMPLATE, [], InstanceVerifier(PAGES, META), workers=w).run()
    return out, send, w


def route(out: Any) -> list[tuple[str, str, str]]:
    return [(t["from"], t["to"], t["reason"]) for t in out.transitions]


START = [("Locate", "Compile", "located"), ("Compile", "Critic", "reply")]


def test_a_kept_finding_repairs_with_the_findings_and_the_repaired_output_is_reviewed_and_accepted():
    out, send, w = run([NO_FIXED, GOOD_L1], [found(), clean()])
    assert route(out) == [*START, ("Critic", "Repair", "critic_findings"), ("Repair", "Compile", "critic_feedback"),
                          ("Compile", "Critic", "reply"), ("Critic", "Verify1", "critic_no_findings"),
                          ("Verify1", "Accept", "clean")]
    assert out.best_attempt.content == GOOD_L1 and w.reviewed == [NO_FIXED, GOOD_L1]
    # the repair is the pinned retry section on the located pages' request: the reply, then the kept finding
    assert send.requests[0] == FIRST
    assert send.requests[1] == [*FIRST, {"role": "assistant", "content": NO_FIXED}, {"role": "user", "content": (
        f"Your reply did not pass these checks:\n- {FINDING}\n\nReply with the corrected JSON object only, in the "
        "same format, for the same schedule and document.")}]
    assert [(c["compile"], c["kept"], c["dropped"]) for c in out.critiques] == [(1, 1, 1), (2, 0, 0)]
    assert [t.get("kept") for t in out.transitions if t["from"] == "Critic"] == [1, 0]


def test_a_repair_carries_the_checks_own_problems_before_the_findings():
    out, send, _ = run([BAD_L1, GOOD_L1], [found(), clean()])
    feedback = send.requests[1][-1]["content"]
    assert feedback.index("provenance (V2): value_not_in_quote at /energy/0/tiers/0/prices/0") < feedback.index(FINDING)
    assert (out.decision, out.reason) == ("accept", "clean")


@pytest.mark.parametrize("reply, review, end", [
    (NO_FIXED, dropped(), ("Verify1", "Accept", "clean")),  # every finding dropped: the existing guards accept
    (BAD_L1, dropped(), ("Verify1", "Abstain", "repairs_exhausted")),  # and abstain on a V2 failure (R_max 0)
    (BAD_L1, clean(), ("Verify1", "Abstain", "repairs_exhausted")),
    (GOOD_L1, clean(), ("Verify1", "Accept", "clean")),
    (GOOD_L1, Critique("critic_failed:limit", [], 0, {}, None, USED), ("Verify1", "Accept", "clean")),
])
def test_with_no_kept_finding_the_existing_guards_decide_as_without_a_critic(reply, review, end):
    out, send, _ = run([reply], [review])
    assert route(out) == [*START, ("Critic", "Verify1", review.reason), end]
    assert len(send.requests) == 1 and out.best_attempt.content == reply


def test_no_critic_repair_left_hands_the_kept_findings_to_the_existing_guards():
    out, send, _ = run([NO_FIXED], [found()], critic_repairs=0)
    assert route(out)[2:] == [("Critic", "Verify1", "critic_repairs_exhausted"), ("Verify1", "Accept", "clean")]
    out, send, _ = run([NO_FIXED, BAD_L1], [found(), found()])  # the repaired output is reviewed; no second repair
    assert route(out)[-2:] == [("Critic", "Verify1", "critic_repairs_exhausted"),
                               ("Verify1", "Abstain", "repairs_exhausted")]
    assert len(send.requests) == 2


def test_a_repair_that_would_pass_the_instances_dollar_limit_is_not_made():
    """Spent so far: the locator, the compile and the review at list price; the repair needs its compile and a second
    review (2 units): with the limit just under that, the existing guards decide."""
    spent = 3 * price_for(DS).usage_usd(1000, 100)
    out, send, _ = run([NO_FIXED, GOOD_L1], [found(), clean()], max_usd=spent + 2 * UNIT - 1e-6)
    assert route(out)[2:] == [("Critic", "Verify1", "critic_repair_budget:usd_per_instance"),
                              ("Verify1", "Accept", "clean")]
    assert len(send.requests) == 1
    out, _, _ = run([NO_FIXED, GOOD_L1], [found(), clean()], max_usd=spent + 2 * UNIT + 1e-6)
    assert ("Critic", "Repair", "critic_findings") in route(out)


def test_a_review_over_the_dollar_limit_is_skipped_and_an_unparsed_reply_is_not_reviewed():
    spent = 2 * price_for(DS).usage_usd(1000, 100)  # the locator and the compile
    out, _, w = run([GOOD_L1], [clean()], max_usd=spent + UNIT - 1e-6)
    assert route(out)[2:] == [("Critic", "Verify1", "critic_skipped:budget:usd_per_instance"),
                              ("Verify1", "Accept", "clean")]
    assert w.reviewed == [] and out.critiques == []


@pytest.mark.parametrize("status, error, reason", [("refused", "SliceExhausted", "guard_refused"),
                                                    ("not_sent", "cache_miss", "replay_cache_miss")])
def test_a_locator_run_the_guard_stopped_ends_the_instance_before_any_compile(status, error, reason):
    located = Located("locate_failed:call_refused", [1, 2], FIRST, Attempt(0, status, error=error))
    out, send, _ = run([GOOD_L1], [clean()], located=located)
    assert route(out) == [("Locate", "Abstain", reason)] and send.requests == [] and out.best_guess is None


def test_a_compile_over_the_dollar_limit_is_not_sent_and_locate_reasons_reach_the_record():
    out, send, _ = run([GOOD_L1], [clean()], max_usd=UNIT / 2)
    assert route(out) == [("Locate", "Abstain", "budget:usd_per_instance")] and send.requests == []
    located = Located("locate_failed:limit", [2], FIRST, USED)
    out, _, _ = run([GOOD_L1], [clean()], located=located)
    assert out.transitions[0] | {} == {"step": 0, "tier": "cheap", "from": "Locate", "to": "Compile",
                                       "reason": "locate_failed:limit", "pages": 1}
    assert out.as_dict()["located"] == {"reason": "locate_failed:limit", "pages": [2]}


def test_the_critics_score_never_changes_a_route_a_request_or_the_output():
    seen = []
    for score in (0, 5, 10, None):
        out, send, _ = run([NO_FIXED, GOOD_L1], [found(score), clean(score)])
        seen.append((route(out), send.requests, out.best_attempt.content, out.decision))
        assert [c["score"] for c in out.critiques] == [score, score]
    assert all(s == seen[0] for s in seen)
    for score in (0, 10):  # nor without a kept finding
        out, send, _ = run([BAD_L1], [clean(score)])
        assert route(out)[-1] == ("Verify1", "Abstain", "repairs_exhausted")


def test_without_workers_the_machine_starts_at_compile_and_writes_no_worker_fields():
    send = Send([GOOD_L1])
    p = price_for(DS)
    tier = Tier("cheap", DS, "deepseek", send, p.usd_per_m_in, p.usd_per_m_out, 4096)
    cfg = Config("loop", 1, v4=False, v5=False, tau_v4=None, limits=Limits(4, 1.0, 600.0))
    out = Orchestrator(cfg, [tier], TEMPLATE, FIRST, InstanceVerifier(PAGES, META)).run()
    assert route(out) == [("Compile", "Verify1", "reply"), ("Verify1", "Accept", "clean")]
    assert "located" not in out.as_dict() and "critiques" not in out.as_dict()
