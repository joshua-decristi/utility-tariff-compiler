"""The compile orchestrator: selection (connected components, largest cluster, tie-breaks), two-family V4, the state
machine's transitions and reason codes, best guess, hard limits, escalation (fake senders only) and the guard's
refusal of the mid model.

Candidates are hand-built: a fake verifier reads a reply token (``clean``, ``v2``, ``v1``, ``v0``, ``v5``) and a
fake comparator reads an equivalence table, so every expected transition comes from the state machine's rules, not
from the code. No PySAM, no network, no key; the guard test uses the real client with a fake transport.
"""

from __future__ import annotations

import json
import math

import pytest

from tariff_compiler import paths
from tariff_compiler.compiler import prompt as prompt_mod
from tariff_compiler.compiler.baselines import Attempt, ClientSender, SliceGuard
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.llm.client import OpenRouterClient
from tariff_compiler.llm.ledger import Ledger
from tariff_compiler.obs import SpanWriter
from tariff_compiler.orchestrator.machine import (
    ESCALATION_NOTE,
    Config,
    Limits,
    Member,
    Orchestrator,
    ReferenceSet,
    Tier,
)
from tariff_compiler.orchestrator.select import (
    WORST,
    Candidate,
    Comparator,
    clusters,
    select,
    v4,
)
from tariff_compiler.orchestrator.trace import load_spans, render_trace
from tariff_compiler.verify.checks import Verification

GLM, DS, QWEN, MID = "z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash", "qwen/qwen3.8-flash", "openai/gpt-6.1-terra"
TEMPLATE = prompt_mod.load_template(paths.ROOT / plan_mod.PROMPT_PATH)
FIRST = [{"role": "system", "content": "s"}, {"role": "user", "content": "document"}]


# --- selection ------------------------------------------------------------------------------------------------------

def table_cmp(pairs: dict[frozenset, float]) -> Comparator:
    """Canons are {"id": x}; ``pairs`` maps an unordered pair of ids to its disagreement ratio (<= 1: equivalent)."""
    def verdict(a, b):
        r = pairs.get(frozenset((a["id"], b["id"])), 50.0)
        return r <= 1.0, r
    return Comparator(verdict)


def cand(cid, model=GLM, family="z-ai", v2=0, order=0, runnable=True, reference=False):
    return Candidate(cid, model, family, {"id": cid} if runnable else None, v2, order, reference)


def test_clusters_are_connected_components_and_chain_and_non_runnable_candidates_join_none():
    a, b, c, d, e = (cand(x, order=i) for i, x in enumerate("abcde"))
    x = cand("x", order=9, runnable=False)
    cmp = table_cmp({frozenset("ab"): 0.5, frozenset("bc"): 1.0, frozenset("de"): 0.2})  # a~b, b~c, a!~c, d~e
    assert [[m.id for m in g] for g in clusters([a, b, c, d, e, x], cmp)] == [["a", "b", "c"], ["d", "e"]]
    s = select([a, b, c, d, e, x], cmp)
    assert (s.selected.id, s.reason, s.clusters) == ("a", "majority", [["a", "b", "c"], ["d", "e"]])


@pytest.mark.parametrize(("cands", "selected", "reason"), [
    # two that disagree always tie (two clusters of one): fewest V2 failures first
    ([cand("glm", v2=2, order=0), cand("ds", DS, "deepseek", v2=1, order=1)], "ds", "tie:v2_failures"),
    # equal V2: the cheapest model (GLM 0.0356+0.0815 < DeepSeek 0.051+0.567 $/M)
    ([cand("ds", DS, "deepseek", v2=1, order=0), cand("glm", v2=1, order=1)], "glm", "tie:cheapest_model"),
    # same model, same V2: candidate order
    ([cand("s1", order=1), cand("s0", order=0)], "s0", "tie:order"),
    # one runnable candidate; the others have no program
    ([cand("s0", runnable=False), cand("s1", order=1), cand("s2", order=2, runnable=False)], "s1", "single"),
    ([cand("s0", runnable=False)], None, "no_runnable_candidate"),
])
def test_selection_tie_breaks(cands, selected, reason):
    s = select(cands, table_cmp({}))
    assert ((s.selected.id if s.selected else None), s.reason) == (selected, reason)


def test_majority_beats_fewer_v2_failures_and_the_winner_is_its_clusters_best_member():
    clean_alone = cand("glm", v2=0, order=0)
    ds = cand("ds", DS, "deepseek", v2=3, order=1)
    qw = cand("qw", QWEN, "qwen", v2=2, order=2)
    s = select([clean_alone, ds, qw], table_cmp({frozenset(("ds", "qw")): 0.9}))
    assert (s.selected.id, s.reason) == ("qw", "majority")  # cluster {ds, qw} wins; qw has fewer V2 failures


def test_v4_in_tolerance_units_against_other_families_only():
    glm, glm2 = cand("glm", order=0), cand("glm2", order=3)
    ds = cand("ds", DS, "deepseek", order=1)
    qw = cand("qw", QWEN, "qwen", order=2)
    bad = cand("bad", DS, "deepseek", order=4, runnable=False)
    cmp = table_cmp({frozenset(("glm", "ds")): 3.7, frozenset(("glm", "qw")): 1.0, frozenset(("glm", "glm2")): 99.0,
                     frozenset(("mid", "ds")): 2.2, frozenset(("mid", "glm")): 6.5, frozenset(("ds", "qw")): 0.4})
    fams = ["z-ai", "deepseek", "qwen"]
    # floor(3.7) = 3; Qwen equivalent = 0; the same-family glm2 (99) is not a comparator
    assert v4(glm, [glm, glm2, ds, qw], cmp, fams) == 3.0
    assert v4(glm, [glm, ds], cmp, fams[:2]) == 3.0  # two-family V4: one comparator
    assert v4(glm, [glm, bad], cmp, fams[:2]) == WORST  # the only comparator is invalid
    # not equivalent but under one tolerance unit still counts 1
    assert Comparator(lambda a, b: (False, 0.4)).d(glm, ds) == 1.0
    # an escalated (non-reference) item: mean over leave-one-family-out groups of the group max
    mid = cand("mid", MID, "openai", order=5)
    assert v4(mid, [glm, ds], cmp, fams[:2]) == pytest.approx((2.0 + 6.0) / 2)


# --- the state machine ----------------------------------------------------------------------------------------------

def fake_verify(a: Attempt, v5_on: bool) -> Verification:
    tok = a.content
    if tok == "v0":
        return Verification("v0_invalid", problems=["schema (V0): /seasons: missing"])
    v = Verification("ok", program=tok, canon={"id": tok.split("#")[-1]})
    if tok.startswith("v1"):
        v.v1, v.problems = {"cell_overlap": 1}, ["invariant (V1): cell_overlap at energy"]
    elif tok.startswith("v2"):
        v.v2_failures, v.problems = 2, ["provenance (V2): value_not_in_quote at /energy/0/tiers/0/prices/0 (value 0.12 $/kWh; cited page 2)"]
    elif tok.startswith("np"):  # V0- and V1-clean, but P cannot pad it: not runnable, so not clean
        v.canon, v.runnable_reason, v.problems = None, "non_padable", ["runnable (P): non_padable"]
    elif tok.startswith("v5"):
        v.v5_status = "flag" if v5_on else "off"
        v.problems = ["plausibility (V5): ..."] if v5_on else []
    return v


class Script:
    """A fake sender: answers ``replies`` in order; 'FAIL' = API error, 'REFUSED' = a guard refusal."""

    def __init__(self, replies):
        self.replies, self.sent = list(replies), []

    def __call__(self, messages, k):
        self.sent.append(messages)
        r = self.replies[min(len(self.sent) - 1, len(self.replies) - 1)]
        if r == "FAIL":
            return Attempt(k, "failed", error="http_503")
        if r == "REFUSED":
            return Attempt(k, "refused", error="SliceExhausted: over the slice")
        if r == "MISS":  # CacheSender: a request the replayed run never made
            return Attempt(k, "not_sent", error="cache_miss")
        if r == "STOPPED":  # ClientSender after an outage set the run's stop event (a paid run, not a replay)
            return Attempt(k, "not_sent", error="run_stopped")
        return Attempt(k, "ok", content=r, finish_reason="stop", prompt_tokens=1000, completion_tokens=500)


def tier(send, name="cheap", model=GLM, family="z-ai", price=(0.0356, 0.0815), mt=16384):
    return Tier(name, model, family, send, price[0], price[1], mt)


def cfg(r_max=2, v4_on=False, v5=False, tau=0.0, max_calls=10, max_usd=1.0, wall=1e9, clock=None):
    return Config("t", r_max, v4_on, v5, tau, Limits(max_calls, max_usd, wall, clock or (lambda: 0.0)))


def path(out):
    return [(t["from"], t["to"], t["reason"]) for t in out.transitions]


def run(config, tiers, refs=None, cmp=None):
    return Orchestrator(config, tiers, TEMPLATE, FIRST, fake_verify, references=refs, comparator=cmp, label="L").run()


def test_clean_first_reply_is_accepted_with_v4_disabled():
    out = run(cfg(), [tier(Script(["clean"]))])
    assert path(out) == [("Compile", "Verify1", "reply"), ("Verify1", "Accept", "clean")]
    assert (out.decision, out.best_guess.payload["attempt"].index, out.calls) == ("accept", 0, 1)
    assert out.usd == pytest.approx((1000 * 0.0356 + 500 * 0.0815) / 1e6)


def test_repair_feeds_back_the_failed_checks_then_accepts():
    s = Script(["v2#a", "v1#b", "clean"])
    out = run(cfg(r_max=2), [tier(s)])
    assert path(out) == [("Compile", "Verify1", "reply"), ("Verify1", "Repair", "v2_failures"),
                         ("Repair", "Compile", "feedback"), ("Compile", "Verify1", "reply"),
                         ("Verify1", "Repair", "hard_fail"), ("Repair", "Compile", "feedback"),
                         ("Compile", "Verify1", "reply"), ("Verify1", "Accept", "clean")]
    # repair k: the first prompt, the previous reply, and its failed checks in the pinned retry section
    assert s.sent[1][:2] == FIRST and s.sent[1][2] == {"role": "assistant", "content": "v2#a"}
    assert "- provenance (V2): value_not_in_quote at /energy/0/tiers/0/prices/0 (value 0.12 $/kWh; cited page 2)" \
        in s.sent[1][3]["content"]
    assert s.sent[2][2]["content"] == "v1#b" and "invariant (V1): cell_overlap" in s.sent[2][3]["content"]
    assert out.best_guess.payload["attempt"].index == 2
    # a V1-clean reply that is not runnable is repaired, not accepted
    assert path(run(cfg(r_max=1), [tier(Script(["np#a", "clean"]))]))[:2] == [
        ("Compile", "Verify1", "reply"), ("Verify1", "Repair", "hard_fail")]


def test_repairs_exhausted_abstains_with_the_latest_compile_as_best_guess():
    out = run(cfg(r_max=1), [tier(Script(["v2#a", "v2#b"]))])
    assert path(out)[-1] == ("Verify1", "Abstain", "repairs_exhausted")
    assert (out.decision, out.best_guess.id, out.calls) == ("abstain", "system:cheap:1", 2)


def test_v0_failure_with_no_repair_left_is_compile_failed_and_the_reply_is_still_the_best_guess():
    out = run(cfg(r_max=0), [tier(Script(["v0"]))])
    assert path(out) == [("Compile", "CompileFailed", "schema_retries_exhausted"), ("CompileFailed", "Abstain", "compile_failed")]
    assert out.best_guess.id == "system:cheap:0" and not out.best_guess.runnable  # scored compile_failed


def test_api_errors():
    out = run(cfg(), [tier(Script(["FAIL"]))])
    assert path(out) == [("Compile", "CompileFailed", "api_error"), ("CompileFailed", "Abstain", "compile_failed")]
    assert out.best_guess is None and out.tier_reached is None  # no candidate: scored incorrect
    # an outage during a repair: the best guess is the latest compile that returned a reply
    out = run(cfg(r_max=2), [tier(Script(["v2#a", "FAIL"]))])
    assert path(out)[-2:] == [("Compile", "CompileFailed", "api_error"), ("CompileFailed", "Abstain", "compile_failed")]
    assert out.best_guess.id == "system:cheap:0" and out.calls == 2


def test_v5_triggers_a_repair_only_when_enabled():
    assert path(run(cfg(v5=False), [tier(Script(["v5#a"]))]))[-1] == ("Verify1", "Accept", "clean")
    assert path(run(cfg(v5=True, r_max=1), [tier(Script(["v5#a", "clean"]))]))[1] == ("Verify1", "Repair", "v5_flag")


def test_hard_limits_and_the_global_guard_end_the_loop():
    # max calls: one call made, a repair would be the second
    assert path(run(cfg(max_calls=1), [tier(Script(["v2#a"]))]))[-1] == ("Verify1", "Abstain", "budget:max_calls")
    # $ per instance: spent (1000 in, 500 out) + the repair's worst case (16384 out at 0.0815) > the limit
    spent = (1000 * 0.0356 + 500 * 0.0815) / 1e6
    assert path(run(cfg(max_usd=spent + 16384 * 0.0815 / 1e6), [tier(Script(["v2#a"]))]))[-1] == \
        ("Verify1", "Abstain", "budget:usd_per_instance")
    # wall clock: the clock says 31 s have passed of 30
    ticks = iter([0.0, 31.0, 31.0])
    assert path(run(cfg(wall=30.0, clock=lambda: next(ticks)), [tier(Script(["v2#a"]))]))[-1] == \
        ("Verify1", "Abstain", "budget:wall_clock")
    # the global guard refuses the first call: nothing more is sent, even with a higher tier
    mid = Script(["clean"])
    out = run(cfg(), [tier(Script(["REFUSED"])), tier(mid, "mid", MID, "openai", (1.0, 5.0), 4096)])
    assert path(out) == [("Compile", "CompileFailed", "refused:SliceExhausted"), ("CompileFailed", "Abstain", "compile_failed")]
    assert mid.sent == [] and out.calls == 0
    # FanOut needs budget too: a clean reply with one call left cannot pay for DeepSeek's B2 (attempt + 1 retry = 2)
    refs = refset(ds_replies=("clean#d",))
    out = run(cfg(v4_on=True, max_calls=2), [tier(Script(["clean#a"]))], refs, table_cmp({}))
    assert path(out) == [("Compile", "Verify1", "reply"), ("Verify1", "Abstain", "budget:max_calls")]
    assert refs.members["deepseek"].send.sent == [] and out.calls == 1
    # Escalate needs budget too: the mid call's worst case (4096 out at $5/M = $0.02048) does not fit $0.01 more
    mid = Script(["clean"])
    out = run(cfg(r_max=0, max_usd=spent + 0.01), [tier(Script(["v2#a"])), tier(mid, "mid", MID, "openai", (1.0, 5.0), 4096)])
    assert path(out) == [("Compile", "Verify1", "reply"), ("Verify1", "Abstain", "repairs_exhausted")]
    assert mid.sent == []


def test_a_replay_cache_miss_abstains_with_its_own_reason_code_not_compile_failed():
    # a repair the replayed run never made: no escalation, the best guess is the latest reply
    mid = Script(["clean"])
    out = run(cfg(r_max=1), [tier(Script(["v2#a", "MISS"])), tier(mid, "mid", MID, "openai", (1.0, 5.0), 4096)])
    assert path(out)[-2:] == [("Compile", "CompileFailed", "not_sent:cache_miss"), ("CompileFailed", "Abstain", "replay_cache_miss")]
    assert (out.decision, out.reason, out.best_guess.id, mid.sent) == ("abstain", "replay_cache_miss", "system:cheap:0", [])
    # a reference member missing from the cache: no Select on a partial reference set
    refs = refset(ds_replies=("MISS",))
    out = run(cfg(v4_on=True), [tier(Script(["clean#a"]))], refs, table_cmp({}))
    assert path(out) == [("Compile", "Verify1", "reply"), ("Verify1", "FanOut", "clean"), ("FanOut", "Abstain", "replay_cache_miss")]
    assert out.selection is None and out.best_guess.id == "system:cheap:0"
    # not every not_sent is a replay miss: a stopped paid run is compile_failed
    out = run(cfg(), [tier(Script(["STOPPED"]))])
    assert path(out) == [("Compile", "CompileFailed", "not_sent:run_stopped"), ("CompileFailed", "Abstain", "compile_failed")]
    # nor is every reference halt: a guard refusal of DeepSeek still goes to Select (partial reference set)
    out = run(cfg(v4_on=True), [tier(Script(["clean#a"]))], refset(ds_replies=("REFUSED",)), table_cmp({}))
    assert ("FanOut", "Select", "references") in path(out)
    assert all(t["reason"] != "replay_cache_miss" for t in out.transitions) and out.reason != "replay_cache_miss"


# --- fan-out, select, tau, escalation ---------------------------------------------------------------------------------

def refset(ds_replies=("ds#d",), glm_replies=("glm#g",), extra=()):
    members = [Member("z-ai", GLM, Script(glm_replies), 0.0356, 0.0815, 16384),
               Member("deepseek", DS, Script(ds_replies), 0.051, 0.567, 4096), *extra]
    # B2 in the fake world: attempt 0, and one retry when the token fails V0
    def b2(send):
        a = send(FIRST, 0)
        return [a, send(FIRST + [{"role": "assistant", "content": a.content}], 1)] if a.content == "v0" else [a]
    return ReferenceSet(members, TEMPLATE, FIRST, None, fake_verify, retry_overhead=100, b2=b2)


def test_full_system_accepts_when_v4_is_within_tau_and_abstains_with_the_selected_candidate_otherwise():
    cmp = table_cmp({frozenset(("a", "d")): 0.8})
    refs = refset(ds_replies=("clean#d",))
    out = run(cfg(v4_on=True, tau=0.0), [tier(Script(["clean#a"]))], refs, cmp)
    assert path(out) == [("Compile", "Verify1", "reply"), ("Verify1", "FanOut", "clean"), ("FanOut", "Select", "references"),
                         ("Select", "Accept", "v4_within_tau")]
    assert out.v4 == 0.0 and out.selection["reason"] == "majority" and out.best_guess.id == "system:cheap:0"
    assert refs.members["z-ai"].send.sent == []  # at the cheap tier the system's own candidate stands for GLM
    # disagreement 3.7 -> 3 units > tau 2, no higher tier: abstain; two candidates tie, the system is cheaper
    cmp = table_cmp({frozenset(("a", "d")): 3.7})
    out = run(cfg(v4_on=True, tau=2.0), [tier(Script(["clean#a"]))], refset(ds_replies=("clean#d",)), cmp)
    assert path(out)[-1] == ("Select", "Abstain", "v4_over_tau") and out.v4 == 3.0
    assert (out.decision, out.best_guess.id, out.selection["reason"]) == ("abstain", "system:cheap:0", "tie:cheapest_model")
    # reference compile counted: 1 system call + DeepSeek's B2 (clean on attempt 0) = 2 calls
    assert out.calls == 2


def test_best_guess_is_the_selected_candidate_when_the_references_outvote_the_system():
    qwen = Member("qwen", QWEN, Script(["clean#q"]), 0.15, 0.47, 4096)
    cmp = table_cmp({frozenset(("d", "q")): 0.5, frozenset(("a", "d")): 4.2, frozenset(("a", "q")): 9.0})
    out = run(cfg(v4_on=True, tau=5.0), [tier(Script(["clean#a"]))], refset(ds_replies=("clean#d",), extra=[qwen]), cmp)
    assert out.selection["reason"] == "majority" and out.selection["clusters"] == [["ref:deepseek", "ref:qwen"], ["system:cheap:0"]]
    # DeepSeek (0.051+0.567) is cheaper than Qwen (0.15+0.47); its V4 vs the other families = max(4, 0) = 4 <= 5
    assert (out.best_guess.id, out.v4, out.decision) == ("ref:deepseek", 4.0, "accept")


def test_escalation_to_mid_with_fake_senders_and_tier_precedence():
    cmp = table_cmp({frozenset(("a", "d")): 3.7, frozenset(("m", "d")): 0.3})
    mid = Script(["v2#m0", "clean#m"])
    refs = refset(ds_replies=("clean#d",), glm_replies=("clean#g",))
    out = run(cfg(v4_on=True, tau=0.0, r_max=1),
              [tier(Script(["v2#a0", "clean#a"])), tier(mid, "mid", MID, "openai", (1.0, 5.0), 4096)], refs, cmp)
    assert path(out) == [
        ("Compile", "Verify1", "reply"), ("Verify1", "Repair", "v2_failures"), ("Repair", "Compile", "feedback"),
        ("Compile", "Verify1", "reply"), ("Verify1", "FanOut", "clean"), ("FanOut", "Select", "references"),
        ("Select", "Escalate", "v4_over_tau"), ("Escalate", "Compile", "next_tier"),
        ("Compile", "Verify1", "reply"), ("Verify1", "Repair", "v2_failures"),  # R_max resets at the new tier
        ("Repair", "Compile", "feedback"), ("Compile", "Verify1", "reply"), ("Verify1", "FanOut", "clean"),
        ("FanOut", "Select", "references"), ("Select", "Accept", "cluster_has_reference")]
    # fresh context + the verifier report: the first prompt and one note, not the cheap tier's reply
    assert mid.sent[0][:2] == FIRST and len(mid.sent[0]) == 3
    assert mid.sent[0][2]["content"] == ESCALATION_NOTE.format(
        problems="- disagreement with the reference set: 3 tolerance units (allowed 0)")
    assert refs.members["z-ai"].send.sent and out.tier_reached == "mid" and out.best_guess.id == "system:mid:1"
    # the escalated output agrees with no reference and no tier is left: abstain with it as the best guess
    cmp = table_cmp({frozenset(("a", "d")): 3.7})
    out = run(cfg(v4_on=True, tau=0.0), [tier(Script(["clean#a"])), tier(Script(["clean#m"]), "mid", MID, "openai",
                                                                         (1.0, 5.0), 4096)], refset(ds_replies=("clean#d",)), cmp)
    assert path(out)[-1] == ("Select", "Abstain", "no_reference_agrees") and out.best_guess.id == "system:mid:0"
    # cheap repairs exhausted -> Escalate; a failed mid compile leaves the cheap tier as the highest reached
    out = run(cfg(r_max=0), [tier(Script(["v2#a"])), tier(Script(["FAIL"]), "mid", MID, "openai", (1.0, 5.0), 4096)])
    assert path(out) == [("Compile", "Verify1", "reply"), ("Verify1", "Escalate", "repairs_exhausted"),
                         ("Escalate", "Compile", "next_tier"), ("Compile", "CompileFailed", "api_error"),
                         ("CompileFailed", "Abstain", "compile_failed")]
    assert (out.tier_reached, out.best_guess.id) == ("cheap", "system:cheap:0")
    # CompileFailed at the cheap tier escalates when a tier is left
    out = run(cfg(), [tier(Script(["FAIL"])), tier(Script(["clean#m"]), "mid", MID, "openai", (1.0, 5.0), 4096)])
    assert path(out)[:2] == [("Compile", "CompileFailed", "api_error"), ("CompileFailed", "Escalate", "compile_failed")]


class Transport:
    def __init__(self):
        self.calls = []

    def post_json(self, url, body, timeout):
        self.calls.append(body)
        return 200, {"choices": [{"message": {"content": "clean#a"}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 100, "completion_tokens": 50}, "provider": "Relace"}


def test_the_guard_refuses_the_mid_model_so_escalation_never_reaches_a_transport(tmp_path):
    t = Transport()
    led = Ledger(tmp_path / "ledger.sqlite")
    client = OpenRouterClient(ledger=led, cache=ResponseCache(tmp_path / "c.sqlite"), spans=SpanWriter(tmp_path / "s.jsonl"),
                              transport=t)
    guard = SliceGuard(1.0)
    cheap = ClientSender(client, "dev_runs", GLM, {"reasoning": {"effort": "low"}, "max_tokens": 16384}, 0.0, 0, guard)
    mid = ClientSender(client, "dev_runs", MID, {"reasoning": None, "max_tokens": 4096}, 0.0, 0, guard)
    cmp = table_cmp({frozenset(("a", "d")): 3.7})
    out = run(cfg(v4_on=True, tau=0.0), [tier(cheap), tier(mid, "mid", MID, "openai", (1.0, 5.0), 4096)],
              refset(ds_replies=("clean#d",)), cmp)
    assert path(out)[-4:] == [("Select", "Escalate", "v4_over_tau"), ("Escalate", "Compile", "next_tier"),
                              ("Compile", "CompileFailed", "refused:ModelNotAllowed"),
                              ("CompileFailed", "Abstain", "compile_failed")]
    assert [b["model"] for b in t.calls] == [GLM]  # mid never reached the transport
    assert set(led.by_model()) == {f"{GLM}|dev_runs"} and guard.held_usd > 0  # nothing reserved for mid
    assert (out.tier_reached, out.best_guess.id) == ("cheap", "system:cheap:0")


def test_spans_load_into_duckdb_and_a_trace_renders_without_reply_text(tmp_path):
    spans = SpanWriter(tmp_path / "spans.jsonl")
    cmp = table_cmp({frozenset(("a", "d")): 3.7})
    out = Orchestrator(cfg(v4_on=True, tau=0.0, r_max=1), [tier(Script(["v2#a", "clean#a"]))], TEMPLATE, FIRST, fake_verify,
                       references=refset(ds_replies=("v0", "v0")), comparator=cmp, emit=spans.write, label="L9").run()
    assert out.v4 == WORST  # the DeepSeek member never passed V0: no valid comparator
    counts = load_spans([tmp_path / "spans.jsonl"], tmp_path / "spans.duckdb")
    assert counts == {"outcome": 1, "select": 1, "transition": len(out.transitions), "verify": 2}
    import duckdb
    con = duckdb.connect(str(tmp_path / "spans.duckdb"))
    got = con.execute("SELECT reason FROM spans WHERE kind = 'transition' ORDER BY step").fetchall()
    assert [r[0] for r in got] == [t["reason"] for t in out.transitions]
    assert con.execute("SELECT v4 FROM spans WHERE kind = 'select'").fetchone()[0] == "worst"
    html = render_trace(out.as_dict(), title="Trace", label="L9", why="test", banner="FAKE TRANSPORT")
    assert "Select" in html and "v4_within_tau" not in html and "FAKE TRANSPORT" in html
    assert "clean#a" not in html and "value_not_in_quote" not in html  # no reply text, no feedback text
    json.dumps(out.as_dict(), allow_nan=False)  # strict JSON
    assert math.isinf(out.v4)
