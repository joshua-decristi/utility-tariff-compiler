"""The critic: one review of a candidate program, on the agent loop (``agent.loop.run_agent``) with two tools of its
own. It is given the located pages (in page order, each behind its number in the whole document), the candidate
printed as a plain rate sheet (``rate_sheet.render``) and the sector's load ids; it may call ``bill(load_id)`` (the
candidate's twelve monthly bills on that load, through the engine; it never sees the program's JSON) and ends with
``submit_review(findings, score)``: findings ``{page, quote, problem}`` and one overall score from 0 to 10.

``filter_findings`` is the quote check, in code: a finding is kept only when its page is one of the located pages and
its quote is on that page after the same whitespace folding V2 uses (``verify.v2.locate``: the quote's
whitespace-separated tokens, in order, separated by any whitespace). Every other finding is dropped and counted by
reason: ``malformed`` (not an object with an integer page and text quote and problem), ``page_not_located``,
``no_quote``, ``quote_too_long`` (over ``QUOTE_CHARS``), ``quote_not_on_page``. A kept finding becomes one repair
feedback line (``feedback_line``); its problem text is the critic's words, cut at ``PROBLEM_CHARS``.

The rate sheet and the pages sent are scanned for instruction-like passages (``instruction_hits``), and so is every
kept finding before it reaches a repair; the caller logs the hits, which are never obeyed.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler.agent import tools
from tariff_compiler.agent.loop import Toolset
from tariff_compiler.agent.tools import Bills, ToolError, ToolResult
from tariff_compiler.data.extract import instruction_hits
from tariff_compiler.engine.contract import Profile
from tariff_compiler.engine.engine import EngineError, Job
from tariff_compiler.llm.template import Descriptor, descriptor_values, fill, load_sections, render_document
from tariff_compiler.verify.v2 import locate

SECTIONS = ("system", "task")
END = "submit_review"
SCORE_RANGE = (0, 10)
PROBLEM_CHARS = 300
QUOTE_CHARS = 400
_SHEET_SLOT, _DOC_SLOT = "\x00SHEET\x00", "\x00DOC\x00"

SCHEMAS: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "bill", "description": "The rate sheet's twelve monthly bills in dollars on one of the listed loads.",
        "parameters": {"type": "object", "properties": {"load_id": {"type": "string"}}, "required": ["load_id"]}}},
    {"type": "function", "function": {
        "name": END, "description": "Submit the findings and the overall score. This ends the task.",
        "parameters": {"type": "object", "properties": {
            "findings": {"type": "array", "items": {"type": "object", "properties": {
                "page": {"type": "integer"}, "quote": {"type": "string"}, "problem": {"type": "string"}},
                "required": ["page", "quote", "problem"]}},
            "score": {"type": "integer"}}, "required": ["findings", "score"]}}},
]


@dataclass(frozen=True)
class Finding:
    page: int
    quote: str
    problem: str


@dataclass(frozen=True)
class Review:
    """What ``submit_review`` held: its findings as given (objects or not) and its score (None unless an integer in
    ``SCORE_RANGE``)."""

    findings: list[Any]
    score: int | None

    @classmethod
    def read(cls, text: str) -> Review:
        d = json.loads(text)
        return cls(list(d["findings"]), d["score"])


@dataclass(frozen=True)
class CriticWorkspace:
    """One review's material: the candidate's canonical program (None when it cannot be billed), the sector's loads
    and the bill engine. The pages are in the first message, not behind a tool."""

    canon: dict[str, Any] | None
    loads: Sequence[Profile]
    bills: Bills


def _score(raw: Any) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return raw if SCORE_RANGE[0] <= raw <= SCORE_RANGE[1] else None


def _bill(ws: CriticWorkspace, args: dict[str, Any]) -> ToolResult:
    load_id = args.get("load_id")
    if not isinstance(load_id, str):
        raise ToolError("malformed_tool_call")
    codes: dict[str, Any] = {"load_id": load_id}
    load = next((p for p in ws.loads if p.id == load_id), None)
    if load is None:
        return ToolResult(json.dumps({"error": "unknown_load", "loads": [p.id for p in ws.loads]}),
                          codes | {"error": "unknown_load"})
    if ws.canon is None:
        return ToolResult(json.dumps({"error": "not_runnable"}), codes | {"error": "not_runnable"})
    try:
        monthly = [round(float(b), 2) for b in ws.bills(ws.canon, [Job(load.path)])[0]]
    except EngineError as e:
        why = f"engine_error:{e.reason}"
        return ToolResult(json.dumps({"error": why}), codes | {"error": why})
    annual = round(sum(monthly), 2)
    return ToolResult(json.dumps({"load_id": load_id, "monthly_usd": monthly, "annual_usd": annual,
                                  "annual_kwh": round(float(load.kwh.sum()), 1)}), codes | {"annual_usd": annual})


def _submit(args: dict[str, Any]) -> ToolResult:
    findings = args.get("findings")
    if not isinstance(findings, list) or "score" not in args:
        raise ToolError("malformed_tool_call")
    score = _score(args["score"])
    text = json.dumps({"findings": findings, "score": score}, ensure_ascii=False, sort_keys=True)
    return ToolResult(json.dumps({"submitted": True}), {"findings": len(findings), "score": score,
                                                        "valid": score is not None}, program=text)


def _call(ws: CriticWorkspace, name: str, arguments: Any) -> ToolResult:
    if name not in ("bill", END):
        raise ToolError("unknown_tool")
    args = tools.parse_arguments(arguments)
    return tools.capped(_bill(ws, args) if name == "bill" else _submit(args))


TOOLS = Toolset(SCHEMAS, _call, END)


def load(path: Path) -> dict[str, str]:
    return load_sections(path, SECTIONS)


def first_messages(template: dict[str, str], descriptor: Descriptor, located: Sequence[tuple[int, str]], sheet: str,
                   task: Mapping[str, Any]) -> list[dict[str, str]]:
    """The review's start: the system section, and the task (``task``: its ``loads`` and ``max_steps``) with the rate
    sheet and the located pages ((number, text) in page order). The sheet and the pages are put in after every
    placeholder is filled, so a ``{{...}}`` inside them stays text."""
    values = descriptor_values(descriptor) | dict(task)
    text = fill(template["task"].replace("{{rate_sheet}}", _SHEET_SLOT).replace("{{document}}", _DOC_SLOT), values)
    text = text.replace(_DOC_SLOT, render_document([t for _, t in located], [n for n, _ in located]))
    return [{"role": "system", "content": template["system"]},
            {"role": "user", "content": text.replace(_SHEET_SLOT, sheet)}]


def sent_hits(located: Sequence[tuple[int, str]], sheet: str) -> list[list[Any]]:
    """Instruction-like passages in what the critic is sent: [page number, pattern] for the pages, ["sheet",
    pattern] for the rate sheet."""
    hits: list[list[Any]] = [[located[i][0], name] for i, name in instruction_hits([t for _, t in located])]
    return hits + [["sheet", name] for _, name in instruction_hits([sheet])]


def filter_findings(findings: Sequence[Any], pages: list[str], located: Sequence[int]
                    ) -> tuple[list[Finding], dict[str, int]]:
    """(the findings kept, the dropped ones counted by reason): kept when the page is located and the quote is on it
    (``verify.v2.locate``)."""
    kept: list[Finding] = []
    dropped: Counter[str] = Counter()
    for f in findings:
        if not isinstance(f, dict) or isinstance(f.get("page"), bool) or not isinstance(f.get("page"), int) \
                or not isinstance(f.get("quote"), str) or not isinstance(f.get("problem"), str):
            dropped["malformed"] += 1
        elif f["page"] not in located or not 1 <= f["page"] <= len(pages):
            dropped["page_not_located"] += 1
        elif not f["quote"].strip():
            dropped["no_quote"] += 1
        elif len(f["quote"]) > QUOTE_CHARS:
            dropped["quote_too_long"] += 1
        elif not locate(f["quote"], pages[f["page"] - 1]):
            dropped["quote_not_on_page"] += 1
        else:
            kept.append(Finding(f["page"], f["quote"], f["problem"]))
    return kept, dict(dropped)


def feedback_line(f: Finding) -> str:
    """A kept finding as a repair feedback line: the page, the quote and the critic's problem (cut)."""
    problem = " ".join(f.problem.split())[:PROBLEM_CHARS]
    quote = " ".join(f.quote.split())
    return f"review (critic): page {f.page}: \"{quote}\": {problem}"
