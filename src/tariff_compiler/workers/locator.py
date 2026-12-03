"""The locator: an agent with the agent's ``search`` and ``read_page`` tools only, over one instance's document, that
ends by calling ``submit_pages`` with a list of page numbers. It runs on the agent loop (``agent.loop.run_agent``)
with its own tools and its own prompt (``prereg/locator-prompt-v<N>.md``, sections ``system`` and ``task``).

``submit_pages`` keeps the numbers that name a page of the document, without repeats, in the order given, at most
``max_pages`` of them, and returns them in page order; the call is ``valid`` when at least one page is kept. The
pages read are scanned for instruction-like passages by ``read_page`` (the loop logs the hits); nothing else of the
document reaches the locator. The locator never sees a label, an answer-key field or another document.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler.agent import tools
from tariff_compiler.agent.loop import Toolset
from tariff_compiler.agent.tools import ToolError, ToolResult, Workspace
from tariff_compiler.llm.template import Descriptor, descriptor_values, fill, load_sections

SECTIONS = ("system", "task")
END = "submit_pages"
_SEARCH_READ = [s for s in tools.TOOL_SCHEMAS if s["function"]["name"] in ("search", "read_page")]
SCHEMAS: list[dict[str, Any]] = [*_SEARCH_READ, {"type": "function", "function": {
    "name": END, "description": "Submit the schedule's pages, most important first. This ends the task.",
    "parameters": {"type": "object", "properties": {"pages": {"type": "array", "items": {"type": "integer"}}},
                   "required": ["pages"]}}}]


@dataclass(frozen=True)
class Pages:
    """What ``submit_pages`` kept: page numbers in page order."""

    pages: list[int]

    @classmethod
    def read(cls, text: str) -> Pages:
        return cls([int(p) for p in json.loads(text)])


def workspace(pages: list[str]) -> Workspace:
    """The locator's workspace: the document's pages and nothing else (no meta, no loads, no engine)."""
    return Workspace(pages, None, [], _no_bills)


def _no_bills(program: dict[str, Any], jobs: Sequence[Any]) -> Any:
    raise ToolError("unknown_tool")


def keep_pages(raw: Any, n_pages: int, max_pages: int) -> tuple[list[int], int]:
    """(the kept page numbers in page order, how many given were dropped)."""
    if not isinstance(raw, list):
        raise ToolError("malformed_tool_call")
    kept: list[int] = []
    for p in raw:
        if isinstance(p, bool) or not isinstance(p, int) or not 1 <= p <= n_pages or p in kept:
            continue
        if len(kept) < max_pages:
            kept.append(p)
    return sorted(kept), len(raw) - len(kept)


def toolset(max_pages: int) -> Toolset:
    """``search``, ``read_page`` and ``submit_pages`` (at most ``max_pages`` pages kept)."""

    def call(ws: Workspace, name: str, arguments: Any) -> ToolResult:
        if name in ("search", "read_page"):
            return tools.call(ws, name, arguments)
        if name != END:
            raise ToolError("unknown_tool")
        args = tools.parse_arguments(arguments)
        if "pages" not in args:
            raise ToolError("malformed_tool_call")
        kept, dropped = keep_pages(args["pages"], len(ws.pages), max_pages)
        return tools.capped(ToolResult(json.dumps({"submitted": True}), {"pages": kept, "dropped": dropped,
                                                                         "valid": bool(kept)},
                                       program=json.dumps(kept)))

    return Toolset(SCHEMAS, call, END)


def load(path: Path) -> dict[str, str]:
    return load_sections(path, SECTIONS)


def first_messages(template: dict[str, str], descriptor: Descriptor, n_pages: int, max_steps: int, max_pages: int
                   ) -> list[dict[str, str]]:
    values = descriptor_values(descriptor) | {"n_pages": n_pages, "max_steps": max_steps, "max_pages": max_pages}
    return [{"role": "system", "content": fill(template["system"], {"max_pages": max_pages})},
            {"role": "user", "content": fill(template["task"], values)}]
