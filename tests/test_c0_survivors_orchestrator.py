"""C0 (hillclimb v10 §12.1 G): checks for orchestrator behaviour the mutation baseline found unchecked: the reference
set's worst case and its candidates, the escalation prompt, the per-instance limits at their boundaries, and the
attempt records. Protected from contraction-base on.

Fake senders and a fake verifier only ($0). Expected values are worked out by hand from spec §8.1 and the module's
docstrings: token estimates are ceil(UTF-8 bytes / 2) + 16 per message, prices are $ per 1M tokens.
"""

from __future__ import annotations

import pytest

from tariff_compiler import paths
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.compiler.baselines import Attempt
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.orchestrator.machine import Config, Limits, Member, Orchestrator, Outcome, ReferenceSet, Tier, escalation_messages
from tariff_compiler.verify.checks import Verification
from tariff_compiler.orchestrator.select import Comparator

GLM, MID = "z-ai/glm-5.3-flash", "openai/gpt-6.1-terra"
TEMPLATE = prompt_mod.load_template(paths.ROOT / plan_mod.PROMPT_PATH)
FIRST = [{"role": "system", "content": "s"}, {"role": "user", "content": "document"}]  # 17 + 20 = 37 tokens


def verify(a: Attempt, v5_on: bool) -> Verification:
    """'clean' passes everything; 'v2' fails V2 twice (a repairable, runnable reply)."""
    v = Verification("ok", program=a.content, canon={"id": a.content})
    if a.content.startswith("v2"):
        v.v2_failures, v.problems = 2, ["provenance (V2): value_not_in_quote at /energy/0/tiers/0/prices/0"]
    return v


class Sender:
    def __init__(self, *replies: Attempt) -> None:
        self.replies, self.sent = list(replies), []

    def __call__(self, messages, k):
        self.sent.append(messages)
        a = self.replies[min(len(self.sent) - 1, len(self.replies) - 1)]
        return Attempt(k, a.status, a.content, "stop", error=a.error, prompt_tokens=1000, completion_tokens=500)


def ok(content: str) -> Attempt:
    return Attempt(0, "ok", content)


def cheap(send) -> Tier:
    return Tier("cheap", GLM, "z-ai", send, 0.0356, 0.0815, 16384)


def mid(send) -> Tier:
    return Tier("mid", MID, "openai", send, 1.0, 5.0, 4096)


def config(r_max=1, max_calls=10, max_usd=1.0, wall=1e9, clock=lambda: 0.0) -> Config:
    return Config("t", r_max, False, False, 0.0, Limits(max_calls, max_usd, wall, clock))


def steps(out: Outcome) -> list[tuple[str, str, str]]:
    return [(t["from"], t["to"], t["reason"]) for t in out.transitions]


def run(cfg: Config, tiers: list[Tier]) -> Outcome:
    return Orchestrator(cfg, tiers, TEMPLATE, FIRST, verify, label="L").run()


# --- reference set ----------------------------------------------------------------------------------------------------

def members():
    return [Member("fa", "a/model", Sender(ok("clean#a")), 0.05, 0.5, 100),
            Member("fb", "b/model", Sender(ok("v2#b")), 0.1, 1.0, 200)]


def test_the_reference_sets_worst_case_counts_each_member_not_yet_compiled_once():
    refs = ReferenceSet(members(), TEMPLATE, FIRST, None, verify, retry_overhead=10, max_retries=2,
                        b2=lambda send: [send(FIRST, 0)])
    # fa: retry prompt 37 + 2 x 100 + 10 = 247; 1 + 2 calls; (37 x 0.05 + 100 x 0.5) + 2 x (247 x 0.05 + 100 x 0.5)
    #     = 51.85 + 124.7 = 176.55 per 1M
    # fb: retry prompt 37 + 400 + 10 = 447; (37 x 0.1 + 200) + 2 x (447 x 0.1 + 200) = 203.7 + 489.4 = 693.1 per 1M
    calls, usd = refs.worst(["fa", "fb", "unknown"])
    assert calls == 6 and usd == pytest.approx(869.65e-6, rel=1e-12)
    assert refs.worst([]) == (0, 0.0)
    refs.compile(["fa"])
    calls, usd = refs.worst(["fa", "fb"])
    assert calls == 3 and usd == pytest.approx(693.1e-6, rel=1e-12)


def test_reference_candidates_carry_their_model_order_and_verification():
    refs = ReferenceSet(members(), TEMPLATE, FIRST, None, verify, retry_overhead=10,
                        b2=lambda send: [send(FIRST, 0)])
    new = refs.compile(["fa", "fb"])
    assert [(f, a.content) for f, a in new] == [("fa", "clean#a"), ("fb", "v2#b")]
    a, b = refs.candidates(["fa", "fb"])
    assert (a.id, a.model, a.family, a.canon, a.v2_failures, a.order, a.reference) == (
        "ref:fa", "a/model", "fa", {"id": "clean#a"}, 0, 1, True)
    assert (b.id, b.model, b.v2_failures, b.order) == ("ref:fb", "b/model", 2, 2)
    assert set(a.payload) == {"attempt", "verification", "attempts"} and a.payload["attempt"].content == "clean#a"
    assert refs.compile(["fa"]) == []  # compiled once per instance


def test_a_reference_member_without_a_reply_is_a_candidate_with_no_program():
    refs = ReferenceSet([Member("fa", "a/model", Sender(Attempt(0, "failed", error="http_503")), 0.05, 0.5, 100)],
                        TEMPLATE, FIRST, None, verify, retry_overhead=10, b2=lambda send: [send(FIRST, 0)])
    refs.compile(["fa"])
    (c,) = refs.candidates(["fa"])
    assert (c.canon, c.v2_failures, c.payload["verification"]) == (None, 0, None)


def test_v4_needs_both_a_reference_set_and_a_comparator():
    refs = ReferenceSet(members(), TEMPLATE, FIRST, None, verify, retry_overhead=10)
    v4_cfg = Config("t", 1, True, False, 0.0, Limits(10, 1.0, 1e9))
    for r, c in ((refs, None), (None, Comparator(lambda a, b: (True, 0.0)))):
        with pytest.raises(ValueError):
            Orchestrator(v4_cfg, [cheap(Sender(ok("clean")))], TEMPLATE, FIRST, verify, references=r, comparator=c)


# --- escalation prompt and worst cases --------------------------------------------------------------------------------

def test_the_escalation_prompt_is_the_first_prompt_plus_one_user_message_listing_the_problems():
    msgs = escalation_messages(FIRST, [])
    assert msgs[:2] == FIRST and len(msgs) == 3 and msgs[2]["role"] == "user"
    assert msgs[2]["content"] == (
        "A first attempt at this conversion did not pass these checks:\n- (none)\n\n"
        "Convert the schedule again from the document, as one JSON object in the format above.")


def test_a_tiers_worst_case_is_the_prompt_estimate_at_the_input_price_plus_max_tokens_at_the_output_price():
    assert cheap(None).worst_usd(FIRST) == pytest.approx((37 * 0.0356 + 16384 * 0.0815) / 1e6, rel=1e-12)


def test_an_outcome_rounds_its_dollars_to_nine_places():
    out = Outcome("abstain", "compile_failed", None, None, [], 0, 0.12345678912, [])
    assert out.as_dict()["usd"] == 0.123456789


# --- limits and records -----------------------------------------------------------------------------------------------

def test_escalation_needs_exactly_one_more_call_within_the_call_limit():
    m = Sender(ok("clean"))
    out = run(config(r_max=0, max_calls=2), [cheap(Sender(ok("v2#a"))), mid(m)])
    assert steps(out)[:2] == [("Compile", "Verify1", "reply"), ("Verify1", "Escalate", "repairs_exhausted")]
    assert len(m.sent) == 1 and out.calls == 2


def test_the_wall_clock_limit_is_reached_only_when_exceeded():
    ticks = iter([0.0, 30.0, 30.0, 30.0, 30.0])
    out = run(config(r_max=1, wall=30.0, clock=lambda: next(ticks, 30.0)), [cheap(Sender(ok("v2#a"), ok("clean")))])
    assert steps(out)[1] == ("Verify1", "Repair", "v2_failures")


def test_a_refusal_without_an_error_code_is_reported_as_unknown_and_attempt_errors_are_cut_to_120():
    out = run(config(), [cheap(Sender(Attempt(0, "refused", error="")))])
    assert steps(out)[0] == ("Compile", "CompileFailed", "refused:unknown")
    out = run(config(), [cheap(Sender(Attempt(0, "failed", error="e" * 300)))])
    assert out.attempts[0]["error"] == "e" * 120


def test_attempt_records_round_dollars_to_nine_places():
    tier = Tier("cheap", GLM, "z-ai", Sender(ok("clean")), 0.0356789, 0.0815, 16384)
    out = run(config(), [tier])
    assert out.attempts[0]["usd"] == round((1000 * 0.0356789 + 500 * 0.0815) / 1e6, 9) == 7.6429e-05  # 76.4289 per 1M
