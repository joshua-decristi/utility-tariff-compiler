"""The three workers on an invented document through a scripted fake model (``tests/workers_world.py``): the rate
sheet the critic reads, the quote check on the critic's findings, the locator's pages and its fallback, and one
instance from Locate to Accept through the existing machine, its record (codes and numbers only) and its $0 replay.
No network, no key, no spend.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from agent_world import tc
from scripted_world import GOOD_L1, client, const
from tariff_compiler import holdout
from tariff_compiler.compiler import prompt as ir_prompt
from tariff_compiler.compiler.baselines import Attempt, SliceGuard
from tariff_compiler.devrun import plan as plan_mod
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.ir.model import RateProgram
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.workers import commands, critic, locator, rate_sheet
from tariff_compiler.workers.instance import CacheTransports, ClientTransports, run_instance
from workers_world import CALL_USD, DESC, DOC, NO_FIXED, VERBATIM, Fake, material, settings

DS = "deepseek/deepseek-v4.1-flash"


@pytest.fixture(scope="module")
def engine():
    with BillEngine(cache_path=None, workers=1) as e:
        yield e


def _transports(tmp_path, model) -> ClientTransports:
    c = client(tmp_path, model)
    c.ledger.set_budget("workers", 1.50)
    return ClientTransports(c, "workers", DS, SliceGuard(1.0))


def _spans(tmp_path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (tmp_path / "spans.jsonl").read_text().splitlines()]


def test_the_rate_sheet_prints_seasons_periods_prices_tiers_and_charges_and_no_json():
    def c(v: float, unit: str, cls: str = "base") -> dict[str, Any]:
        return const(v, unit, 1, "quoted text") | {"charge_class": cls}

    program = RateProgram.model_validate({
        "seasons": [{"name": "summer", "months": [6, 7, 8, 9]},
                    {"name": "winter", "months": [1, 2, 3, 4, 5, 10, 11, 12]}],
        "periods": [{"period": "on_peak", "season": "summer", "daytypes": ["weekday"], "hours": [14, 20]},
                    {"period": "off_peak", "season": "summer", "daytypes": ["weekday"], "hours": [20, 14]},
                    {"period": "off_peak", "season": "summer", "daytypes": ["weekend"], "hours": [0, 24]},
                    {"period": "off_peak", "season": "winter", "daytypes": ["weekend", "weekday"], "hours": [0, 24]}],
        "energy": [{"period": "on_peak", "tiers": [{"max": None, "prices": [c(0.2431, "$/kWh")]}]},
                   {"period": "off_peak", "tiers": [{"max": c(500, "kWh"), "prices": [c(9.87, "¢/kWh")]},
                                                    {"max": c(1000, "kWh"), "prices": [c(10.5, "¢/kWh")]},
                                                    {"max": None, "prices": [c(11.5, "¢/kWh"),
                                                                             c(0.3, "¢/kWh", "rider")]}]}],
        "demand_tou": [{"period": "on_peak", "tiers": [{"max": None, "prices": [c(5.5, "$/kW")]}]}],
        "demand_flat": [{"seasons": ["summer"], "tiers": [{"max": c(50, "kW"), "prices": [c(3.25, "$/kW")]},
                                                          {"max": None, "prices": [c(4, "$/kW")]}]}],
        "fixed_charges": [c(0.55, "$/day")], "minimum_charges": [c(15, "$/month")],
        "assumptions": [{"code": "x", "note": "a note the sheet leaves out"}]})
    assert rate_sheet.render(program) == """Seasons
- summer: Jun, Jul, Aug, Sep
- winter: Jan, Feb, Mar, Apr, May, Oct, Nov, Dec

Periods
- on_peak: summer, weekdays, 14:00 to 20:00
- off_peak: summer, weekdays, 20:00 to 14:00 (past midnight)
- off_peak: summer, weekends, all day
- off_peak: winter, every day, all day

Energy charges
- on_peak: 0.2431 $/kWh
- off_peak:
  - up to 500 kWh: 9.87 ¢/kWh
  - 500 to 1000 kWh: 10.5 ¢/kWh
  - over 1000 kWh: 11.5 ¢/kWh + 0.3 ¢/kWh (rider)

Demand charges by time of day
- on_peak: 5.5 $/kW

Demand charges, not by time of day
- summer:
  - up to 50 kW: 3.25 $/kW
  - over 50 kW: 4 $/kW

Fixed charges
- 0.55 $/day

Minimum charges
- 15 $/month
"""
    assert rate_sheet.render(RateProgram.model_validate(json.loads(NO_FIXED))) == (
        "Seasons\n- year: Jan, Feb, Mar, Apr, May, Jun, Jul, Aug, Sep, Oct, Nov, Dec\n\n"
        "Periods\n- all: year, every day, all day\n\nEnergy charges\n- all: 10 ¢/kWh\n")


def test_the_quote_check_keeps_a_verbatim_quote_on_a_located_page_and_drops_the_rest_by_reason():
    findings = [VERBATIM,
                {"page": 1, "quote": "Customer  Charge:\n$10.00   per month", "problem": "whitespace folded as V2"},
                {"page": 1, "quote": "a customer charge of ten dollars", "problem": "paraphrase"},
                {"page": 2, "quote": "Customer Charge: $10.00 per month", "problem": "the wrong page"},
                {"page": 3, "quote": "Fuel adjustment: 1.2¢ per kWh", "problem": "on a page not located"},
                {"page": 1, "quote": "   ", "problem": "no quote"},
                {"page": "1", "quote": "Customer Charge", "problem": "page is text"},
                {"page": 1, "quote": "Customer Charge: $10.00 per month" + " x" * 200, "problem": "too long"},
                "not an object"]
    kept, dropped = critic.filter_findings(findings, DOC, [1, 2])
    assert [(f.page, f.problem) for f in kept] == [(1, "The fixed charge is missing."), (1, "whitespace folded as V2")]
    assert dropped == {"quote_not_on_page": 2, "page_not_located": 1, "no_quote": 1, "malformed": 2,
                       "quote_too_long": 1}
    assert critic.feedback_line(kept[1]) == ('review (critic): page 1: "Customer Charge: $10.00 per month": '
                                             "whitespace folded as V2")
    # the length cap: a quote of 400 characters is kept, one of 401 dropped
    long_page = ["x" * 401]
    kept, dropped = critic.filter_findings([{"page": 1, "quote": "x" * n, "problem": "p"} for n in (400, 401)],
                                           long_page, [1])
    assert [len(f.quote) for f in kept] == [400] and dropped == {"quote_too_long": 1}


def test_submit_pages_keeps_pages_in_range_without_repeats_up_to_the_cap_in_page_order():
    assert locator.keep_pages([5, 2, 99, 2, 0, True, "3", 1, 4, 3], n_pages=6, max_pages=3) == ([1, 2, 5], 7)


def test_one_instance_goes_locate_compile_critic_repair_and_is_accepted_with_codes_only_in_its_record(
        tmp_path, engine):
    model = Fake()
    t = _transports(tmp_path, model)
    r = run_instance(settings(), material(tmp_path), t, engine.bills, t.client.spans.write)
    o = r.outcome
    assert [(x["from"], x["to"], x["reason"]) for x in o.transitions] == [
        ("Locate", "Compile", "located"), ("Compile", "Critic", "reply"), ("Critic", "Repair", "critic_findings"),
        ("Repair", "Compile", "critic_feedback"), ("Compile", "Critic", "reply"),
        ("Critic", "Verify1", "critic_no_findings"), ("Verify1", "Accept", "clean")]
    assert o.best_attempt is not None and o.best_attempt.content == GOOD_L1
    assert o.located == {"reason": "located", "pages": [1, 2]}
    assert [(c["kept"], c["dropped_by"], c["score"]) for c in o.critiques] == [
        (1, {"malformed": 1, "page_not_located": 1, "quote_not_on_page": 1}, 8), (0, {}, 8)]
    # requests: 4 locator turns, the compile, 2 critic turns, the repair compile, 2 critic turns
    kinds = ["locate" if any(t["function"]["name"] == "submit_pages" for t in b.get("tools") or []) else
             "critic" if b.get("tools") else "compile" for b in model.bodies]
    assert kinds == ["locate"] * 4 + ["compile"] + ["critic"] * 2 + ["compile"] + ["critic"] * 2
    assert [a["kind"] for a in o.as_dict()["attempts"]] == ["locate", "compile", "critic", "compile", "critic"]
    assert o.usd == pytest.approx(10 * CALL_USD)
    # the compile sees only the located pages, as the retrieval arm sends them; the critic sees no program JSON
    compile_body = model.bodies[4]
    assert compile_body["messages"] == ir_prompt.build_messages(settings().compile_prompt, DESC, DOC, [1, 2])
    critic_text = model.bodies[5]["messages"][1]["content"]
    assert "Energy charges\n- all: 10 ¢/kWh" in critic_text and '"provenance"' not in critic_text
    assert "[page 2]\nEnergy Charge" in critic_text and "Rider A" not in critic_text
    assert json.loads(model.bodies[6]["messages"][-1]["content"])["monthly_usd"][0] == pytest.approx(74.4)
    assert "review (critic): page 1" in model.bodies[7]["messages"][-1]["content"]
    # the record and the spans hold ids, codes and numbers: no page, quote, problem or program text
    text = json.dumps(r.record(), ensure_ascii=False) + (tmp_path / "spans.jsonl").read_text()
    assert not any(s in text for s in (*DOC, "Customer Charge", "fixed charge is missing", "10.0¢", "provenance"))
    hits = {s["kind"]: s for s in _spans(tmp_path) if s["kind"].endswith("instruction_hits")}
    assert hits["agent_instruction_hits"]["hits"] == [[4, "ignore_instructions"]]  # the page the locator read
    assert hits["prompt_instruction_hits"]["hits"] == [] and hits["prompt_instruction_hits"]["pages_sent"] == [1, 2]
    assert r.complete


def test_an_instruction_on_a_later_located_page_is_logged_by_its_page_number(tmp_path, engine):
    """The locator submits [2, 4]: page 4's instruction-like passage is logged as page 4, not as the second page."""
    submit = [tc(0, "submit_pages", {"pages": [2, 4]})]
    t = _transports(tmp_path, Fake(locate=[submit]))
    run_instance(settings(), material(tmp_path), t, engine.bills, t.client.spans.write)
    hits = next(s for s in _spans(tmp_path) if s["kind"] == "prompt_instruction_hits")
    assert (hits["hits"], hits["pages_sent"]) == ([[4, "ignore_instructions"]], [2, 4])


def test_a_finished_instance_replays_from_the_cache_at_zero_to_the_same_route(tmp_path, engine):
    t = _transports(tmp_path, Fake())
    first = run_instance(settings(), material(tmp_path), t, engine.bills)
    replay = CacheTransports(ResponseCache(tmp_path / "cache.sqlite"), DS)
    again = run_instance(settings(), material(tmp_path), replay, engine.bills)
    assert again.outcome.as_dict()["transitions"] == first.outcome.as_dict()["transitions"]
    assert again.outcome.best_attempt.content == GOOD_L1 and replay.misses == 0
    empty = CacheTransports(ResponseCache(tmp_path / "empty.sqlite"), DS)
    missed = run_instance(settings(), material(tmp_path), empty, engine.bills)
    assert [(x["from"], x["to"], x["reason"]) for x in missed.outcome.transitions] == [
        ("Locate", "Abstain", "replay_cache_miss")] and empty.misses == 1


def test_a_locator_with_no_valid_answer_falls_back_to_the_retrieval_pages_and_a_short_document_is_not_located(
        tmp_path, engine):
    def run(name: str, model: Fake, pages: list[str] | None = None) -> Any:
        (tmp_path / name).mkdir()
        return run_instance(settings(), material(tmp_path / name, pages), _transports(tmp_path / name, model),
                            engine.bills)

    r = run("text", Fake(locate=["no tool call"]))  # the retrieval arm's top 5 of 4 pages: all of them
    assert r.outcome.located == {"reason": "locate_failed:no_tool_call", "pages": [1, 2, 3, 4]}
    out_of_range = [{"id": "c0", "type": "function",
                     "function": {"name": "submit_pages", "arguments": json.dumps({"pages": [7]})}}]
    assert run("range", Fake(locate=[out_of_range])).outcome.located["reason"] == "locate_failed:no_valid_page"
    short = Fake()
    r = run("short", short, DOC[:2])
    assert r.outcome.located == {"reason": "locate_skipped:short_document", "pages": [1, 2]}
    assert not any("submit_pages" in json.dumps(b.get("tools") or []) for b in short.bodies)


def test_the_critics_score_changes_no_request_route_or_output(tmp_path, engine):
    seen = []
    for i, score in enumerate((0, 10, "high")):
        model = Fake(score=score)
        (tmp_path / str(i)).mkdir()
        r = run_instance(settings(), material(tmp_path / str(i)), _transports(tmp_path / str(i), model), engine.bills)
        bodies = [b for b in model.bodies if "submit_review" not in json.dumps(b.get("tools") or [])]
        seen.append((r.outcome.as_dict()["transitions"], r.outcome.best_attempt.content, bodies))
        assert [c["score"] for c in r.outcome.critiques] == [None if score == "high" else score] * 2
    assert seen[0] == seen[1] == seen[2]


def test_without_a_critic_repair_the_kept_findings_reach_the_existing_guards(tmp_path, engine):
    r = run_instance(settings(critic_repairs=0), material(tmp_path), _transports(tmp_path, Fake()), engine.bills)
    assert [x["reason"] for x in r.outcome.transitions][-2:] == ["critic_repairs_exhausted", "clean"]
    assert r.outcome.best_attempt.content == NO_FIXED


def test_the_rate_sheet_counts_tool_reports_the_first_parsing_tune_output_by_numbers_only():
    """Records in sha256(label) order R3, R1, R2 (computed here): R3 is a holdout utility's, R1's output does not
    parse, so R2's sheet is counted; a test-split label and another model are never read. The output names no
    instance."""
    def rec(label: str, eiaid: int, content: str, model: str = DS) -> dict[str, Any]:
        a = Attempt(0, "ok", content=content, finish_reason="stop")
        return {"label": label, "eiaid": eiaid, "model": model, "sample_index": 0, "attempts": [a.as_dict()]}

    assert sorted(["R1", "R2", "R3"], key=plan_mod.sha_order) == ["R3", "R1", "R2"]
    recs = [rec("R1", 1, "no JSON"), rec("R2", 2, NO_FIXED), rec("R3", 9, GOOD_L1), rec("T1", 3, GOOD_L1),
            rec("R2", 2, GOOD_L1, model="z-ai/glm-5.3-flash")]
    lock = holdout.Lock(frozenset({"9"}), locked=True)
    out = commands.first_tune_sheet(recs, {"R1", "R2", "R3"}, lock, DS)
    assert out == {"model": DS, "lines": 8, "sections": 3, "lines_per_section": [1, 1, 1]}  # no label: counts only
    assert commands.first_tune_sheet(recs[:1] + recs[2:3], {"R1", "R3"}, lock, DS) is None
