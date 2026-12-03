"""The agent's five tools, as plain host-side functions over one instance's own material (``Workspace``): its
document's pages, its IR meta (from the instance table, never from a model), its sector's panel loads and the bill
engine. A tool gets nothing else, so it can return no label, no answer-key record, no other utility's document and
nothing from the network or the file system.

* ``search(query)``: the BM25 page index (``retrieval.index``) over this document's pages; the best ``SEARCH_K``
  pages with a score above zero, as page numbers and scores (no text).
* ``read_page(page)``: one page's text, its first ``PAGE_CHARS`` characters. The text sent is scanned for
  instruction-like passages (``data.extract.instruction_hits``); the hits travel with the result for the caller to
  log (page number and pattern name), and are never obeyed.
* ``check(program)``: the label-free checks of ``verify.checks.InstanceVerifier`` with V5 off: V0 (schema), V1
  (invariants), runnable (P and canonicalization) and V2 (provenance against these pages). V5 is left out because its
  load is scaled into the answer key's applicability range. Problem lines carry codes, JSON paths, the program's own
  values and page numbers, never document text.
* ``bill(program, load_id)``: the program's twelve monthly bills on one panel load, unscaled, through the existing
  engine subprocess (``engine.BillEngine``).
* ``submit(program)``: ends the run with this program as its output.

Every result is text of at most ``RESULT_CHARS`` characters (a longer one is cut and says so). A call the tools cannot
run (an unknown tool, arguments that are not a JSON object or miss a required field) raises ``ToolError`` with its
reason code; the loop ends the run on it as a hard fail. A recoverable mistake (a page out of range, a program that
does not parse or is not runnable, an unknown load) is a normal result with an ``error`` code.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from tariff_compiler.compiler.baselines import Attempt
from tariff_compiler.compiler.parse import parse_ir
from tariff_compiler.data.extract import instruction_hits
from tariff_compiler.engine.contract import Profile
from tariff_compiler.engine.engine import BillEngine, EngineError, Job
from tariff_compiler.ir.model import Meta
from tariff_compiler.retrieval.index import PageIndex, tokens
from tariff_compiler.verify.checks import InstanceVerifier

SEARCH_K = 5
QUERY_CHARS = 200
PAGE_CHARS = 6000
RESULT_CHARS = 8000
MAX_PROBLEMS = 20
CUT_NOTE = "\n[result cut at {n} characters]"

_PROGRAM = {"type": "object", "description": "the RateProgram IR v0 object described in the instructions"}


def _schema(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": sorted(properties)}}}


TOOL_SCHEMAS: list[dict[str, Any]] = [
    _schema("search", f"Rank this document's pages for a keyword query; returns up to {SEARCH_K} page numbers with "
            "scores, best first.", {"query": {"type": "string"}}),
    _schema("read_page", f"The text of one page of this document (1-based), at most {PAGE_CHARS} characters.",
            {"page": {"type": "integer"}}),
    _schema("check", "Run the checks on a program: schema, invariants, runnable, and that every number's quote is on "
            "its cited page. Returns clean or the problems found.", {"program": _PROGRAM}),
    _schema("bill", "The program's twelve monthly bills in dollars on one of the listed loads.",
            {"program": _PROGRAM, "load_id": {"type": "string"}}),
    _schema("submit", "Submit the final program. This ends the task.", {"program": _PROGRAM}),
]
TOOL_NAMES = tuple(s["function"]["name"] for s in TOOL_SCHEMAS)

Bills = Callable[[dict[str, Any], Sequence[Job]], Any]  # BillEngine.bills: (canonical program, jobs) -> (jobs, 12)


class ToolError(Exception):
    """A tool call that cannot be run: ``unknown_tool`` or ``malformed_tool_call``."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class ToolResult:
    """What one tool call gives the model (``text``) and what a trace keeps (``codes``: ids, codes and numbers)."""

    text: str
    codes: dict[str, Any]
    program: str | None = None  # submit: the program's JSON text
    hits: tuple[tuple[int, str], ...] = ()  # read_page: (page, pattern) of instruction-like passages in the text sent


@dataclass
class Workspace:
    """One instance's material, and nothing else: the pages of its own document, its IR meta, its sector's loads."""

    pages: list[str]
    meta: Meta | None
    loads: Sequence[Profile]
    bills: Bills
    index: PageIndex = field(init=False)

    def __post_init__(self) -> None:
        self.index = PageIndex(self.pages)

    @classmethod
    def of(cls, pages: list[str], meta: Meta | None, loads: Sequence[Profile], engine: BillEngine) -> Workspace:
        return cls(pages, meta, loads, engine.bills)

    @property
    def load_ids(self) -> list[str]:
        return [p.id for p in self.loads]


def _capped(text: str) -> str:
    return text if len(text) <= RESULT_CHARS else text[:RESULT_CHARS] + CUT_NOTE.format(n=RESULT_CHARS)


def _json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def program_text(value: Any) -> str:
    """A ``program`` argument as reply text: an object as its JSON; a string as given (it may hold the JSON)."""
    if isinstance(value, dict):
        return _json(value)
    if isinstance(value, str):
        return value
    raise ToolError("malformed_tool_call")


def program_id(text: str) -> str:
    """A short hash of a program's text, so a trace can tell programs apart without holding them."""
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _search(ws: Workspace, args: dict[str, Any]) -> ToolResult:
    q = args.get("query")
    if not isinstance(q, str):
        raise ToolError("malformed_tool_call")
    terms = tokens(q[:QUERY_CHARS])
    ranked = [(p, round(ws.index.score(p, terms), 3)) for p in ws.index.rank(terms)[:SEARCH_K]]
    found = [{"page": p, "score": s} for p, s in ranked if s > 0]
    return ToolResult(_json({"pages": found, "n_pages": len(ws.pages)}), {"pages": [f["page"] for f in found]})


def _read_page(ws: Workspace, args: dict[str, Any]) -> ToolResult:
    n = args.get("page")
    if isinstance(n, bool) or not isinstance(n, int):
        raise ToolError("malformed_tool_call")
    if not 1 <= n <= len(ws.pages):
        return ToolResult(_json({"error": "no_such_page", "n_pages": len(ws.pages)}),
                          {"page": n, "error": "no_such_page"})
    text = ws.pages[n - 1]
    sent = text[:PAGE_CHARS]
    cut = len(text) > PAGE_CHARS
    head = f"[page {n} of {len(ws.pages)}" + (f", its first {PAGE_CHARS} of {len(text)} characters" if cut else "")
    head += "]\n"
    hits = tuple((n, name) for _, name in instruction_hits([sent]))
    return ToolResult(head + sent, {"page": n, "chars": len(sent), "cut": cut,
                                    "instruction_hits": len(hits)}, hits=hits)


def _verify(ws: Workspace, text: str) -> Any:
    return InstanceVerifier(ws.pages, ws.meta)(Attempt(0, "ok", content=text), False)


def _problems(lines: list[str]) -> list[str]:
    return lines[:MAX_PROBLEMS] + ([f"... and {len(lines) - MAX_PROBLEMS} more"] if len(lines) > MAX_PROBLEMS else [])


def _check(ws: Workspace, args: dict[str, Any]) -> ToolResult:
    text = program_text(_required(args, "program"))
    ver = _verify(ws, text)
    out = {"clean": ver.clean, "parse": ver.parse_reason, "runnable": ver.canon is not None,
           "problems": _problems(ver.problems)}
    codes = {"program": program_id(text), "clean": ver.clean, "parse": ver.parse_reason,
             "runnable": ver.canon is not None, "v1": sum(ver.v1.values()), "v2_failures": ver.v2_failures}
    return ToolResult(_json(out), codes)


def _bill(ws: Workspace, args: dict[str, Any]) -> ToolResult:
    text = program_text(_required(args, "program"))
    load_id = _required(args, "load_id")
    codes: dict[str, Any] = {"program": program_id(text), "load_id": load_id}
    load = next((p for p in ws.loads if p.id == load_id), None)
    if load is None:
        return ToolResult(_json({"error": "unknown_load", "loads": ws.load_ids}), codes | {"error": "unknown_load"})
    ver = _verify(ws, text)
    if ver.canon is None:
        why = ver.parse_reason if not ver.v0_ok else ver.runnable_reason or "v1"
        return ToolResult(_json({"error": "not_runnable", "why": why}), codes | {"error": "not_runnable"})
    try:
        monthly = [round(float(b), 2) for b in ws.bills(ver.canon, [Job(load.path)])[0]]
    except EngineError as e:
        return ToolResult(_json({"error": f"engine_error:{e.reason}"}), codes | {"error": f"engine_error:{e.reason}"})
    annual = round(sum(monthly), 2)
    out = {"load_id": load_id, "monthly_usd": monthly, "annual_usd": annual,
           "annual_kwh": round(float(load.kwh.sum()), 1)}
    return ToolResult(_json(out), codes | {"annual_usd": annual})


def _submit(ws: Workspace, args: dict[str, Any]) -> ToolResult:
    text = program_text(_required(args, "program"))
    parsed = parse_ir(text, None, ws.meta)
    return ToolResult(_json({"submitted": True}), {"program": program_id(text), "valid": parsed.clean,
                                                   "parse": parsed.reason, "v1": len(parsed.v1)}, program=text)


def _required(args: dict[str, Any], key: str) -> Any:
    if key not in args:
        raise ToolError("malformed_tool_call")
    return args[key]


_TOOLS: dict[str, Callable[[Workspace, dict[str, Any]], ToolResult]] = {
    "search": _search, "read_page": _read_page, "check": _check, "bill": _bill, "submit": _submit}


def parse_arguments(raw: Any) -> dict[str, Any]:
    """A tool call's arguments as the model sent them (a JSON object's text, or an object), as an object; raises
    ``ToolError('malformed_tool_call')`` when they are not one."""
    args = raw
    if isinstance(raw, str):
        try:
            args = json.loads(raw) if raw.strip() else {}
        except ValueError:
            raise ToolError("malformed_tool_call") from None
    if not isinstance(args, dict):
        raise ToolError("malformed_tool_call")
    return args


def capped(result: ToolResult) -> ToolResult:
    """``result`` with its text cut at ``RESULT_CHARS`` and its size in its codes."""
    return ToolResult(_capped(result.text), result.codes | {"result_chars": len(_capped(result.text))},
                      result.program, result.hits)


def call(ws: Workspace, name: str, arguments: Any) -> ToolResult:
    """Run one tool call: ``arguments`` as the model sent them (a JSON object's text, or an object)."""
    if name not in _TOOLS:
        raise ToolError("unknown_tool")
    return capped(_TOOLS[name](ws, parse_arguments(arguments)))
