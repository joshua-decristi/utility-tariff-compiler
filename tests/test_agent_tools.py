"""The agent's tools on invented documents and programs (``tests/agent_world.py``). Bills are hand-derived: the
invented load is 1 kWh every hour and the invented schedule charges $10.00 a month and 10.0¢ per kWh.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from agent_world import PAGES, make_ws
from scripted_world import BAD_L1, GOOD_L1
from tariff_compiler import paths
from tariff_compiler.agent import prompt, tools
from tariff_compiler.agent.tools import ToolError, Workspace
from tariff_compiler.engine.engine import BillEngine


@pytest.fixture(scope="module")
def engine():
    with BillEngine(cache_path=None, workers=1) as e:
        yield e


@pytest.fixture
def ws(tmp_path, engine):
    return make_ws(tmp_path, engine)


def _out(r: tools.ToolResult) -> dict[str, Any]:
    return json.loads(r.text)


# --- the tools -------------------------------------------------------------------------------------------------------

def test_search_ranks_only_this_documents_pages_and_returns_numbers_not_text(ws):
    r = tools.call(ws, "search", json.dumps({"query": "energy charge kwh"}))
    assert _out(r)["pages"][0]["page"] == 2 and _out(r)["n_pages"] == 3
    assert "Energy" not in r.text and r.codes["pages"][0] == 2
    assert _out(tools.call(ws, "search", {"query": "zzz unknown"}))["pages"] == []  # no page scores above zero


def test_read_page_gives_one_page_behind_its_header_and_out_of_range_is_a_normal_error(ws):
    r = tools.call(ws, "read_page", json.dumps({"page": 2}))
    assert r.text == "[page 2 of 3]\n" + PAGES[1] and r.codes["cut"] is False and r.hits == ()
    assert _out(tools.call(ws, "read_page", {"page": 4})) == {"error": "no_such_page", "n_pages": 3}
    assert tools.call(ws, "read_page", {"page": 3}).hits == ((3, "ignore_instructions"),)


def test_every_result_has_a_size_cap(ws, monkeypatch):
    long = Workspace(["x" * 20_000], None, [], ws.bills)
    r = tools.call(long, "read_page", {"page": 1})
    assert len(r.text) == len(f"[page 1 of 1, its first {tools.PAGE_CHARS} of 20000 characters]\n") + tools.PAGE_CHARS
    assert r.codes["cut"] is True
    monkeypatch.setattr(tools, "PAGE_CHARS", 30_000)  # past the page cap, the result cap still holds
    r = tools.call(long, "read_page", {"page": 1})
    assert r.text.endswith(f"\n[result cut at {tools.RESULT_CHARS} characters]")
    assert len(r.text) == tools.RESULT_CHARS + len(f"\n[result cut at {tools.RESULT_CHARS} characters]")


def test_check_returns_the_label_free_findings_with_no_document_text(ws):
    assert _out(tools.call(ws, "check", {"program": json.loads(GOOD_L1)})) == {
        "clean": True, "parse": "ok", "runnable": True, "problems": []}
    bad = _out(tools.call(ws, "check", {"program": BAD_L1}))  # 0.12 $/kWh cited to the "10.0¢" quote
    assert (bad["clean"], bad["runnable"]) == (False, True)
    assert bad["problems"] == ["provenance (V2): value_not_in_quote at /energy/0/tiers/0/prices/0 "
                               "(value 0.12 $/kWh; cited page 2)"]
    assert _out(tools.call(ws, "check", {"program": "no JSON here"}))["parse"] == "no_json_object"


def test_bill_gives_twelve_monthly_bills_on_a_listed_load(ws):
    out = _out(tools.call(ws, "bill", {"program": json.loads(GOOD_L1), "load_id": "flat"}))
    assert out["monthly_usd"][0] == pytest.approx(10.0 + 744 * 0.10)  # January: 31 days x 24 kWh
    assert out["annual_usd"] == pytest.approx(120.0 + 8760 * 0.10) and out["annual_kwh"] == 8760.0
    assert _out(tools.call(ws, "bill", {"program": GOOD_L1, "load_id": "other"})) == {
        "error": "unknown_load", "loads": ["flat"]}
    assert _out(tools.call(ws, "bill", {"program": "{}", "load_id": "flat"}))["error"] == "not_runnable"


def test_submit_reports_whether_the_program_passes_v0_and_v1(ws):
    r = tools.call(ws, "submit", {"program": json.loads(GOOD_L1)})
    assert (r.codes["valid"], json.loads(r.program)) == (True, json.loads(GOOD_L1))
    neg = json.loads(GOOD_L1)
    neg["energy"][0]["tiers"][0]["prices"][0]["value"] = -10.0
    assert tools.call(ws, "submit", {"program": neg}).codes["valid"] is False  # V1 negative_value
    assert tools.call(ws, "submit", {"program": "[1]"}).codes["valid"] is False  # V0


@pytest.mark.parametrize(("name", "args", "code"), [
    ("fetch_url", "{}", "unknown_tool"), ("read_page", "{page: 2}", "malformed_tool_call"),
    ("read_page", '{"page": "2"}', "malformed_tool_call"), ("check", "{}", "malformed_tool_call"),
    ("bill", json.dumps({"program": GOOD_L1}), "malformed_tool_call"), ("submit", "[]", "malformed_tool_call")])
def test_a_call_the_tools_cannot_run_raises_its_code(ws, name, args, code):
    with pytest.raises(ToolError) as e:
        tools.call(ws, name, args)
    assert e.value.code == code


def test_the_v0_prompt_fills_its_task_from_the_descriptor_and_holds_no_document_text():
    template = prompt.load(paths.ROOT / prompt.path_of(0))
    desc = {"utility": "Invented Light", "eiaid": 1, "sector": "Residential", "schedule": "Schedule R"}
    msgs = prompt.first_messages(template, desc, 3, ["flat", "peaky"], 20)
    assert [m["role"] for m in msgs] == ["system", "user"] and msgs[0]["content"] == template["system"]
    head = "Utility: Invented Light (EIA ID 1)\nSector: Residential\nSchedule: Schedule R"
    assert msgs[1]["content"].startswith(head)
    assert "The document has 3 pages. Loads for bill: flat, peaky." in msgs[1]["content"]
    assert "at most 20 tool calls" in msgs[1]["content"]
    assert all(f"- {n}(" in template["system"] for n in tools.TOOL_NAMES)  # every tool is described


def test_a_prompt_line_copied_from_a_document_is_counted_and_short_or_absent_lines_are_not():
    doc = [["Schedule R. The monthly customer charge is   Ten Dollars and no cents per meter.", "Energy 9.0¢"]]
    text = ("intro\nthe monthly customer charge is ten dollars and no cents per meter.\nEnergy 9.0¢\n"
            "a line of more than forty characters found on no page at all")
    assert prompt.document_text_lines(text, doc) == 1  # whitespace folded, case ignored; "Energy 9.0¢" is too short
    assert prompt.document_text_lines(text, []) == 0
