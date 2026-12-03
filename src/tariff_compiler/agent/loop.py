"""The agent loop: call the model with the tools, run each tool call it makes, append the results, repeat until it
calls ``submit`` or a limit ends the run.

Limits (``Limits``, written into a plan before its run): ``max_steps`` tool calls (every tool call counts, ``submit``
included); ``max_usd`` list-price $ per instance (a model call is made only if the $ spent so far plus that call's
worst case, the whole history and the tool schemas at the input price and ``max_tokens`` at the output price, fits;
spent $ comes from the reported usage, cached replies included, so a replay takes the same path as the run); and
``wall_clock_s`` from the first call (checked before each model call).

How a run ends (``AgentOutcome.end``): ``submitted``, or a hard fail with no output, never retried shorter:
``limit:steps``, ``limit:usd``, ``limit:wall_clock``; ``no_tool_call`` (a reply with no tool call), ``truncated`` (a
reply cut at ``max_tokens`` with no tool call); ``malformed_tool_call``, ``unknown_tool``; ``call_failed``,
``call_refused`` or ``call_not_sent`` (a guard refusal, the run stopped, or a replay's cache miss), each with the
first field of its error after a colon.

Every model call and every tool call is a span (``agent_turn``, ``agent_step``) and a trace entry holding ids, codes,
token counts and $ only; ``read_page`` hits of instruction-like passages are logged as ``agent_instruction_hits``
(page number and pattern name). No document text, reply text or program is in a span or a trace.

The model is reached through a ``Chat``: ``ClientChat`` (the client, its guard and cache, and the run's slice) or
``CacheChat`` (the response cache alone: $0, nothing sent; a request the cache does not hold ends the run
``call_not_sent:cache_miss``). Both key a request the same way (``llm.client.request_material``), so a finished run
replays from the cache to the same outcome.

``agent_send`` puts the loop where a compile goes: an ``orchestrator`` tier whose send runs the agent, so its
submitted program enters the existing verify, repair, select and abstain machine unchanged.

The loop is not tied to the agent's five tools: a ``Toolset`` gives the tool schemas sent with every request, the
function that runs a call, and the tool whose call ends the run (``AGENT_TOOLS``, the default: ``submit``). Another
worker passes its own. The loop hands the toolset's schemas to the chat with each request, so the tools a request
offers, its cache key and its worst case all come from that one list (a chat holds no tool list of its own).
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from tariff_compiler.agent import tools as tools_mod
from tariff_compiler.agent.tools import TOOL_SCHEMAS, ToolError
from tariff_compiler.compiler.baselines import CACHE_MISS, Attempt, Send, SliceExhausted, SliceGuard
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.llm.client import (
    CHAT_URL,
    CallFailed,
    KeyNotFound,
    OpenRouterClient,
    PaidCallsDisabled,
    estimate_prompt_tokens,
    reply_finish_reason,
    reply_message,
    request_material,
)
from tariff_compiler.llm.ledger import BudgetRefused
from tariff_compiler.llm.models import ListPrice, price_for

SUBMITTED = "submitted"


@dataclass(frozen=True)
class Toolset:
    """The tools one kind of run may call: the schemas every request carries, the function that runs a call
    (workspace, name, arguments as the model sent them) and the tool whose call ends the run with its result.
    ``ending``, when set, decides instead from each result: the end code (``SUBMITTED`` takes the result's program),
    or '' to go on."""

    schemas: list[dict[str, Any]]
    call: Callable[[Any, str, Any], tools_mod.ToolResult]
    end: str
    ending: Callable[[str, tools_mod.ToolResult], str] | None = None


AGENT_TOOLS = Toolset(TOOL_SCHEMAS, tools_mod.call, "submit")


@dataclass(frozen=True)
class Limits:
    max_steps: int
    max_usd: float
    wall_clock_s: float
    clock: Callable[[], float] = time.monotonic


@dataclass(frozen=True)
class Turn:
    """One model call as the loop sees it."""

    status: str  # ok | failed | refused | not_sent
    raw: dict[str, Any] = field(default_factory=dict)
    cache_key: str | None = None
    cached: bool = False
    charged_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str = ""

    @classmethod
    def ok(cls, raw: dict[str, Any], key: str, cached: bool, charged: float = 0.0) -> Turn:
        usage = raw.get("usage") or {}
        return cls("ok", raw, key, cached, charged, int(usage.get("prompt_tokens") or 0),
                   int(usage.get("completion_tokens") or 0))


class Chat(Protocol):
    """A model behind a call: one request (the whole history) in, one reply out."""

    @property
    def model(self) -> str: ...

    @property
    def max_tokens(self) -> int: ...

    def __call__(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Turn: ...


@dataclass
class ClientChat:
    """The real model: every call through the client (allow-list, cache, ledger reservation) and the run's slice. The
    slice holds a call's worst case while it is in flight and keeps what it was charged (nothing for a cached reply);
    a failed call keeps its worst case held, as the ledger does. A refusal stops every later call of the run."""

    client: OpenRouterClient
    experiment: str
    model: str
    settings: dict[str, Any]  # {"reasoning": ..., "max_tokens": ...} from the plan
    guard: SliceGuard
    stop: threading.Event = field(default_factory=threading.Event)

    @property
    def max_tokens(self) -> int:
        return int(self.settings["max_tokens"])

    def __call__(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Turn:
        if self.stop.is_set():
            return Turn("not_sent", error="run_stopped")
        worst = price_for(self.model).worst_case_usd(estimate_prompt_tokens(messages, tools), self.max_tokens)
        try:
            self.guard.hold(worst)
        except SliceExhausted as e:
            self.stop.set()
            return Turn("refused", error=f"SliceExhausted: {e}")
        try:
            r = self.client.chat(experiment=self.experiment, model=self.model, messages=messages,
                                 max_tokens=self.max_tokens, temperature=0.0, reasoning=self.settings["reasoning"],
                                 tools=tools)
        except BudgetRefused as e:
            self.guard.release(worst)
            self.stop.set()
            return Turn("refused", error=type(e).__name__)
        except (CallFailed, PaidCallsDisabled, KeyNotFound) as e:
            return Turn("failed", error=str(e)[:300])
        self.guard.release(worst - r.charged_usd)
        return Turn.ok(r.raw, r.cache_key, r.cached, r.charged_usd)


@dataclass
class CacheChat:
    """The response cache alone: $0, never a transport or the ledger."""

    cache: ResponseCache
    model: str
    settings: dict[str, Any]
    url: str = CHAT_URL
    misses: int = 0

    @property
    def max_tokens(self) -> int:
        return int(self.settings["max_tokens"])

    def __call__(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Turn:
        _, key = request_material(self.url, self.model, messages, max_tokens=self.max_tokens, temperature=0.0,
                                  sample_index=0, reasoning=self.settings["reasoning"], tools=tools)
        hit = self.cache.get(key)
        if hit is None:
            self.misses += 1
            return Turn("not_sent", cache_key=key, error=CACHE_MISS)
        return Turn.ok(hit, key, True)


@dataclass
class AgentOutcome:
    """One instance's run: how it ended, the submitted program's text (None unless ``submitted``), and its counts."""

    end: str
    program: str | None
    valid: bool  # the submitted program passes V0 and V1
    turns: int
    steps: int
    usd: float  # list price of the reported usage, cached replies included
    charged_usd: float
    prompt_tokens: int
    completion_tokens: int
    cached_turns: int
    tools: dict[str, int]
    trace: list[dict[str, Any]]

    @property
    def hard_fail(self) -> bool:
        return self.end != SUBMITTED or not self.valid

    def as_dict(self) -> dict[str, Any]:
        """IDs, codes and numbers only (no program, reply or document text)."""
        return {"end": self.end, "valid": self.valid, "turns": self.turns, "steps": self.steps,
                "usd": round(self.usd, 9), "charged_usd": round(self.charged_usd, 9),
                "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                "cached_turns": self.cached_turns, "tools": dict(sorted(self.tools.items())), "trace": self.trace}


Emit = Callable[..., None]


def _noop(kind: str, **fields: Any) -> None:
    return None


def _assistant(msg: dict[str, Any], calls: list[dict[str, Any]]) -> dict[str, Any]:
    """The reply as the next request repeats it: its text and its tool calls (id, name, arguments) only."""
    return {"role": "assistant", "content": msg.get("content") or "",
            "tool_calls": [{"id": c.get("id"), "type": "function",
                            "function": {"name": (c.get("function") or {}).get("name"),
                                         "arguments": (c.get("function") or {}).get("arguments")}} for c in calls]}


@dataclass(frozen=True)
class Task:
    """One instance as the loop gets it: its tools' workspace, the prompt's first messages, its label (spans) and
    the tools it may call."""

    ws: Any  # what ``tools.call`` runs on: a ``Workspace`` for the agent's tools
    first: list[dict[str, Any]]
    label: str = ""
    tools: Toolset = AGENT_TOOLS


class _Run:
    """The state of one ``run_agent`` call."""

    def __init__(self, chat: Chat, task: Task, limits: Limits, emit: Emit) -> None:
        self.chat, self.ws, self.limits, self.emit, self.label = chat, task.ws, limits, emit, task.label
        self.toolset = task.tools
        self.price: ListPrice = price_for(chat.model)
        self.messages: list[dict[str, Any]] = list(task.first)
        self.turns = self.steps = self.cached = self.prompt_tokens = self.completion_tokens = 0
        self.usd = self.charged = 0.0
        self.tools: Counter[str] = Counter()
        self.trace: list[dict[str, Any]] = []
        self.t0 = limits.clock()

    def outcome(self, end: str, program: str | None = None, valid: bool = False) -> AgentOutcome:
        self.emit("agent_end", label=self.label, end=end, turns=self.turns, steps=self.steps, usd=round(self.usd, 9))
        return AgentOutcome(end, program, valid, self.turns, self.steps, self.usd, self.charged, self.prompt_tokens,
                            self.completion_tokens, self.cached, dict(self.tools), self.trace)

    def limit(self) -> str:
        """'' if the next model call fits every limit, else its end code."""
        worst = self.price.worst_case_usd(estimate_prompt_tokens(self.messages, self.toolset.schemas),
                                          self.chat.max_tokens)
        if self.usd + worst > self.limits.max_usd + 1e-12:
            return "limit:usd"
        if self.limits.clock() - self.t0 > self.limits.wall_clock_s:
            return "limit:wall_clock"
        return ""

    def turn(self) -> tuple[str, list[dict[str, Any]]]:
        """One model call: ('', its tool calls, appended to the history) or (its end code, [])."""
        est = estimate_prompt_tokens(self.messages, self.toolset.schemas)  # what the guard reserved for
        t = self.chat(list(self.messages), self.toolset.schemas)  # a copy: the history grows, the request must not
        self.turns += 1
        usd = self.price.usage_usd(t.prompt_tokens, t.completion_tokens) if t.status == "ok" else 0.0
        self.usd += usd
        self.charged += t.charged_usd
        self.cached += int(t.cached)
        self.prompt_tokens += t.prompt_tokens
        self.completion_tokens += t.completion_tokens
        msg = reply_message(t.raw)
        calls = msg.get("tool_calls") or []
        entry = {"turn": self.turns, "status": t.status, "cache_key": t.cache_key, "cached": t.cached,
                 "prompt_tokens": t.prompt_tokens, "prompt_tokens_est": est, "completion_tokens": t.completion_tokens,
                 "usd": round(usd, 9),
                 "finish_reason": reply_finish_reason(t.raw),
                 "tool_calls": len(calls) if isinstance(calls, list) else 0}
        self.trace.append(entry)
        self.emit("agent_turn", label=self.label, **entry)
        if t.status != "ok":
            return f"call_{t.status}:{t.error.split(':')[0] or 'unknown'}", []
        if not calls:
            return "truncated" if reply_finish_reason(t.raw) == "length" else "no_tool_call", []
        if not isinstance(calls, list) or any(not isinstance(c, dict) for c in calls):
            return "malformed_tool_call", []
        self.messages.append(_assistant(msg, calls))
        return "", calls

    def step(self, call: dict[str, Any]) -> tuple[str, tools_mod.ToolResult]:
        """Run one tool call; raises ToolError when it cannot run."""
        if not isinstance(call.get("function"), dict) or not call.get("id"):
            raise ToolError("malformed_tool_call")
        name = str(call["function"].get("name"))
        self.steps += 1
        self.tools[name] += 1
        result = self.toolset.call(self.ws, name, call["function"].get("arguments"))
        entry = {"step": self.steps, "turn": self.turns, "tool": name, **result.codes,
                 "result_sha": tools_mod.program_id(result.text)}
        self.trace.append(entry)
        self.emit("agent_step", label=self.label, **entry)
        if result.hits:
            self.emit("agent_instruction_hits", label=self.label, step=self.steps, hits=[list(h) for h in result.hits])
        return name, result

    def run_tools(self, calls: list[dict[str, Any]]) -> AgentOutcome | None:
        """Every tool call of one reply, in order, each result appended; the outcome if one of them ends the run."""
        for call in calls:
            if self.steps >= self.limits.max_steps:
                return self.outcome("limit:steps")
            try:
                name, result = self.step(call)
            except ToolError as e:
                return self.outcome(e.code)
            end = self.toolset.ending(name, result) if self.toolset.ending else \
                (SUBMITTED if name == self.toolset.end else "")
            if end:
                return self.outcome(end, result.program if end == SUBMITTED else None,
                                    bool(result.codes.get("valid")))
            self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": result.text})
        return None


def run_agent(chat: Chat, task: Task, limits: Limits, emit: Emit = _noop) -> AgentOutcome:
    """One instance from its first messages (the prompt's system and task sections) to its end."""
    run = _Run(chat, task, limits, emit)
    while True:
        if why := run.limit():
            return run.outcome(why)
        why, calls = run.turn()
        if why:
            return run.outcome(why)
        if (done := run.run_tools(calls)) is not None:
            return done


def agent_send(run: Callable[[list[dict[str, Any]]], AgentOutcome], first: Sequence[dict[str, Any]]) -> Send:
    """A compile sender that runs the agent: attempt 0 from ``first``; a repair (attempt k > 0) from ``first`` plus
    the machine's feedback message (the last message of its repair request: check ids, paths and values, never
    document text). The attempt holds the submitted program as its reply and the run's summed usage; a run that did
    not submit is a failed attempt whose error is its end code."""

    def send(messages: list[dict[str, str]], k: int) -> Attempt:
        start = list(first) if k == 0 else [*first, {"role": "user", "content": messages[-1]["content"]}]
        o = run(start)
        return Attempt(k, "ok" if o.program is not None else "failed", content=o.program or "",
                    finish_reason="stop" if o.program is not None else None, cached=o.turns == o.cached_turns,
                    charged_usd=o.charged_usd, prompt_tokens=o.prompt_tokens, completion_tokens=o.completion_tokens,
                    error="" if o.program is not None else f"agent:{o.end}")

    return send

