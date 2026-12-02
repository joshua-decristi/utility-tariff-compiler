"""The deterministic compile orchestrator: spec §8.1's state machine, one instance at a time.

States and guards, in the spec's priority order (each transition records a reason code):

* ``Compile`` -> ``CompileFailed`` when the call returned no reply (``api_error``, ``refused:<guard>``,
  ``not_sent:<why>``) or the reply fails V0 and no repair is left (``schema_retries_exhausted``); else -> ``Verify1``
  (``reply``).
* ``CompileFailed`` -> ``Escalate`` (higher tier AND budget OK) | ``Abstain`` (``compile_failed``; in a $0 cache
  replay, ``replay_cache_miss`` when the call was a request the replayed run never made: the replay cannot say what
  the system would have done, so it is not a compile failure).
* ``Verify1`` (V0, V1, runnable, V2, and V5 when the config enables it; "clean" = none of them fails):
  1. not clean AND repairs < R_max AND budget OK -> ``Repair`` (reason = the failing layers, e.g. ``v2_failures``);
  2. clean AND V4 enabled AND budget OK -> ``FanOut``;
  3. clean AND V4 disabled -> ``Accept`` (``clean``);
  4. not clean AND repairs exhausted AND higher tier AND budget OK -> ``Escalate`` (``repairs_exhausted``);
  5. otherwise -> ``Abstain`` (``repairs_exhausted`` / ``budget:<limit>`` / ``guard_refused``).
* ``Repair`` -> ``Compile`` with targeted feedback: the previous reply and its failed checks (check id, JSON path,
  value and cited page for V2; codes and paths for V0/V1; the ratio for V5) in the pinned prompt's retry section.
  A V0/V1-only failure produces exactly B2's retry request, so it replays from the cache.
* ``FanOut`` -> ``Select``: the fixed reference set (B2 config, sample 0, of each reference family) compiled once
  per instance and reused (cache). At the cheap tier the system's own candidate stands for its family; at an
  escalated tier every family's member is a reference. A reference request missing from a replay's cache ->
  ``Abstain`` (``replay_cache_miss``).
* ``Select`` (``select.select``): at the cheap tier, ``Accept`` if the selected candidate's V4 <= tau_v4, else
  ``Escalate`` (higher tier AND budget OK), else ``Abstain`` (``v4_over_tau``). At an escalated tier (tier
  precedence) the escalated output is selected; ``Accept`` if its cluster holds >= 1 reference member, else
  ``Escalate`` / ``Abstain``.
* ``Escalate`` -> ``Compile`` at the next tier with a fresh context and the verifier report; R_max resets per tier.

**Best guess (single definition):** the selected candidate at the highest tier reached (a tier is reached when a
compile there returned a reply), or that tier's latest compile with a reply if Select never ran there. ``Accept``
and ``Abstain`` both output it (full-coverage scoring); no reply anywhere = no candidate (scored compile_failed).

**Hard limits** (``Limits``): calls per instance, list-price $ per instance (the call's worst case must fit before it
is sent; spent $ is computed from reported usage whether the reply was paid or replayed, so a cache replay takes the
same path as the run), wall-clock per instance, and the global guard (a ``refused`` attempt from the ledger, the run
slice or the model allow-list ends all calls for the instance). Escalation to mid is built here and tested with a
fake sender only: the real sender goes through the guard, which refuses every model but GLM and DeepSeek.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict, Unpack

from tariff_compiler.compiler.baselines import (
    CACHE_MISS,
    Attempt,
    Send,
    compile_b2,
    final_attempt,
    list_usd,
)
from tariff_compiler.compiler.parse import parse_ir
from tariff_compiler.compiler.prompt import format_problems, retry_messages
from tariff_compiler.engine.canon import NotScorable
from tariff_compiler.ir.model import Meta, constants
from tariff_compiler.ir.project import ProjectionError, canonical
from tariff_compiler.llm.client import estimate_prompt_tokens
from tariff_compiler.orchestrator.select import Candidate, Comparator, select, v4
from tariff_compiler.orchestrator.trace import jsonable
from tariff_compiler.verify.v1 import codes
from tariff_compiler.verify.v2 import v2

if TYPE_CHECKING:
    from tariff_compiler.ir.model import RateProgram
    from tariff_compiler.verify.v5 import V5Status

REPLAY_CACHE_MISS = "replay_cache_miss"  # reason code: a cache replay needed a request the run never made
REPLY_EST_PER_TOKEN = 2  # a previous reply in a retry prompt: max_tokens at 4 bytes per token (devrun/plan.py)
# Escalation context (spec §8.1 "fresh context + verifier report"). Not part of a pinned prompt: no paid call may use
# it before a prompt section for it is pinned (mid is never called in this run, hillclimb §2.1).
ESCALATION_NOTE = ("A first attempt at this conversion did not pass these checks:\n{problems}\n\n"
                   "Convert the schedule again from the document, as one JSON object in the format above.")

State = Literal["Compile", "CompileFailed", "Verify1", "Repair", "FanOut", "Select", "Escalate", "Accept", "Abstain"]
Decision = Literal["accept", "abstain"]
TierName = Literal["cheap", "mid"]
type V5Setting = Literal["off"] | V5Status  # "off": V5 was not run on the reply


# --- verification ---------------------------------------------------------------------------------------------------

class VerificationSummary(TypedDict):
    """A verification as attempt records and ``verify`` spans carry it (codes and counts only)."""
    parse_reason: str
    runnable: bool
    runnable_reason: str
    v1: dict[str, int]
    v2_failures: int
    v2_codes: dict[str, int]
    v5: V5Setting
    clean: bool


@dataclass
class Verification:
    parse_reason: str  # "ok" or the parser's reason code
    program: RateProgram | None = None
    canon: dict[str, Any] | None = None
    runnable_reason: str = ""  # "" when P + canonicalization accept the program
    v1: dict[str, int] = field(default_factory=dict)
    v2_failures: int = 0
    v2_codes: dict[str, int] = field(default_factory=dict)
    v5_status: V5Setting = "off"
    problems: list[str] = field(default_factory=list)

    @property
    def v0_ok(self) -> bool:
        return self.parse_reason == "ok"

    @property
    def hard_fail(self) -> bool:
        """V0 or V1 failure, or not runnable (spec §8.1 'clean', §10.3 hard-fail rate)."""
        return not self.v0_ok or bool(self.v1) or self.canon is None

    @property
    def v5_flag(self) -> bool:
        return self.v5_status == "flag"

    def failing_layers(self) -> list[str]:
        out = []
        if self.hard_fail:
            out.append("hard_fail")
        if self.v0_ok and self.v2_failures:
            out.append("v2_failures")
        if self.v5_flag:
            out.append("v5_flag")
        return out

    @property
    def clean(self) -> bool:
        return not self.failing_layers()

    def summary(self) -> VerificationSummary:
        return {"parse_reason": self.parse_reason, "runnable": self.canon is not None,
                "runnable_reason": self.runnable_reason, "v1": self.v1, "v2_failures": self.v2_failures,
                "v2_codes": self.v2_codes, "v5": self.v5_status, "clean": self.clean}


Verifier = Callable[[Attempt, bool], Verification]  # (attempt with a reply, V5 enabled) -> Verification


@dataclass
class InstanceVerifier:
    """V0 (parse + schema), V1, runnable (P + canonicalization, no engine), V2 against the document's pages, and V5
    through ``v5_status(canon)`` when enabled. Feedback lines carry check ids, JSON paths, the candidate's own
    values and page numbers, never document text."""
    pages: list[str]
    meta: Meta | None = None
    v5_status: Callable[[dict[str, Any]], V5Status] | None = None

    def __call__(self, attempt: Attempt, v5_on: bool) -> Verification:
        parsed = parse_ir(attempt.content, attempt.finish_reason, self.meta)
        if not parsed.v0_ok:
            return Verification(parsed.reason, problems=parsed.problems())
        program = parsed.program
        assert program is not None
        ver = Verification("ok", program, v1=codes(parsed.v1))
        problems = parsed.problems()  # V1 lines, exactly as B2's retry sends them
        try:
            ver.canon = canonical(program)
        except (ProjectionError, NotScorable) as e:
            ver.runnable_reason = getattr(e, "reason", type(e).__name__)
            if not parsed.v1:
                problems.append(f"runnable (P): {ver.runnable_reason}")
        res = v2(program, self.pages)
        ver.v2_failures, ver.v2_codes = res.failures, dict(sorted(res.codes.items()))
        consts = {path: c for path, _, c in constants(program)}
        for path, code in res.by_path.items():
            if code not in ("ok", "zero_exempt"):
                c = consts[path]
                pages = ",".join(str(s.page) for s in c.provenance.spans) or "none"
                problems.append(f"provenance (V2): {code} at {path} (value {c.value:g} {c.unit}; cited page {pages})")
        if v5_on and self.v5_status is not None and ver.canon is not None:
            ver.v5_status = self.v5_status(ver.canon)
            if ver.v5_flag:
                problems.append("plausibility (V5): bill per kWh outside 0.1-3.0 x the utility's EIA-861 average price")
        ver.problems = problems
        return ver


# --- configuration --------------------------------------------------------------------------------------------------

@dataclass
class Tier:
    name: TierName
    model: str
    family: str
    send: Send
    usd_in: float  # $ per 1M tokens (list price; worst cases and spent $)
    usd_out: float
    max_tokens: int

    def worst_usd(self, messages: list[dict[str, str]]) -> float:
        return (estimate_prompt_tokens(messages) * self.usd_in + self.max_tokens * self.usd_out) / 1e6

    def spent_usd(self, a: Attempt) -> float:
        return list_usd((self.usd_in, self.usd_out), a)


@dataclass
class Limits:
    max_calls: int
    max_usd: float
    wall_clock_s: float
    clock: Callable[[], float] = time.monotonic


@dataclass
class Config:
    name: str
    r_max: int
    v4: bool
    v5: bool
    tau_v4: float | None  # None: V4 never blocks Accept (used to record V4 on dev before tau is chosen)
    limits: Limits


@dataclass
class Member:
    """One reference family's fixed member: B2 config, sample 0."""
    family: str
    model: str
    send: Send
    usd_in: float
    usd_out: float
    max_tokens: int


class Provenance(TypedDict):
    """What a machine candidate came from: its final attempt and that attempt's verification (both None when no
    reply came back); a reference member also keeps every attempt of its B2 compile."""
    attempt: Attempt | None
    verification: Verification | None
    attempts: NotRequired[list[Attempt]]


class ReferenceSet:
    """Compiles each reference family's member once per instance (B2: attempt 0 + at most one V0/V1 retry) and
    reuses it at every tier."""

    def __init__(self, members: Sequence[Member], template: dict[str, str], first: list[dict[str, str]],
                 meta: Meta | None, verify: Verifier, retry_overhead: int, max_retries: int = 1,
                 b2: Callable[[Send], list[Attempt]] | None = None) -> None:
        self.members = {m.family: m for m in members}
        self.template, self.first, self.meta, self.verify = template, first, meta, verify
        self.retry_overhead, self.max_retries = retry_overhead, max_retries
        self.b2 = b2 or (lambda send: compile_b2(send, template, first, meta, max_retries))
        self.done: dict[str, Candidate[Provenance]] = {}

    @property
    def families(self) -> list[str]:
        return list(self.members)

    def todo(self, families: Sequence[str]) -> list[str]:
        return [f for f in families if f in self.members and f not in self.done]

    def worst(self, families: Sequence[str]) -> tuple[int, float]:
        """(calls, $) at most for compiling these members now."""
        calls, usd = 0, 0.0
        est = estimate_prompt_tokens(self.first)
        for f in self.todo(families):
            m = self.members[f]
            retry_est = est + REPLY_EST_PER_TOKEN * m.max_tokens + self.retry_overhead
            calls += 1 + self.max_retries
            usd += (est * m.usd_in + m.max_tokens * m.usd_out) / 1e6
            usd += self.max_retries * (retry_est * m.usd_in + m.max_tokens * m.usd_out) / 1e6
        return calls, usd

    def compile(self, families: Sequence[str]) -> list[tuple[str, Attempt]]:
        """Compile the members not done yet; returns the new attempts as (family, attempt)."""
        new: list[tuple[str, Attempt]] = []
        for f in self.todo(families):
            m = self.members[f]
            atts = self.b2(m.send)
            new += [(f, a) for a in atts]
            a = final_attempt(atts, "B2")
            ver = self.verify(a, False) if a is not None else None
            self.done[f] = Candidate(f"ref:{f}", m.model, f, ver.canon if ver else None,
                                     ver.v2_failures if ver else 0, order=1 + list(self.members).index(f),
                                     reference=True, payload=Provenance(attempt=a, verification=ver, attempts=atts))
        return new

    def candidates(self, families: Sequence[str]) -> list[Candidate[Provenance]]:
        return [self.done[f] for f in families if f in self.done]


# --- records ----------------------------------------------------------------------------------------------------------

class TransitionDetail(TypedDict, total=False):
    """What a transition records beside its reason code: only the keys its guard sets."""
    parse: str  # the parser's reason code (``schema_retries_exhausted``)
    layers: list[str]  # the failing layers (Verify1 -> Abstain)
    repair: int  # repairs used at this tier (Repair -> Compile)
    members: list[str]  # the reference candidates compiled (FanOut -> Select)
    v4: float | str  # V4 at Select; "worst" (strict JSON) when infinite
    tau: float | None
    model: str  # the next tier's model (Escalate -> Compile)


_Step = TypedDict("_Step", {"step": int, "tier": TierName, "from": State, "to": State, "reason": str})


class Transition(_Step, TransitionDetail):
    """One move of the machine, as ``Outcome.transitions``, the ``transition`` spans and the run files hold it."""


class AttemptRecord(TypedDict):
    """One call (compile or reference), as ``Outcome.attempts`` and the run files hold it: IDs, codes and numbers."""
    tier: TierName
    model: str
    kind: str  # "compile" | "reference:<family>"
    index: int
    status: str
    cached: bool
    cache_key: str | None
    usd: float  # list price of the reported usage
    charged_usd: float
    prompt_tokens: int
    completion_tokens: int
    error: str  # first 120 characters
    verification: NotRequired[VerificationSummary]  # a compile that returned a reply


class SelectRecord(TypedDict):
    """What Select decided, as ``Outcome.selection`` and the ``select`` span hold it."""
    tier: TierName
    reason: str  # ``select.select``'s reason code
    clusters: list[list[str]]  # candidate ids per behavioural cluster, winner first
    selected: str  # the chosen candidate's id (tier precedence applied)
    v4: float


@dataclass(frozen=True)
class Halt:
    """Why the guard ended every call for the instance: a ``refused`` or ``not_sent`` attempt and the first field of
    its error. ``code`` is the reason a failed compile records (``refused:<guard>``, ``not_sent:<why>``)."""
    status: str
    why: str

    @classmethod
    def of(cls, a: Attempt) -> Halt:
        return cls(a.status, a.error.split(":")[0] or "unknown")

    @property
    def code(self) -> str:
        return f"{self.status}:{self.why}"


CACHE_MISS_HALT = Halt("not_sent", CACHE_MISS)  # a cache replay needed a request the run never made


@dataclass
class Outcome:
    decision: Decision
    reason: str
    best_guess: Candidate[Provenance] | None
    tier_reached: TierName | None
    transitions: list[Transition]
    calls: int
    usd: float
    attempts: list[AttemptRecord]
    v4: float | None = None
    selection: SelectRecord | None = None
    references: list[Candidate[Provenance]] = field(default_factory=list)

    @property
    def best_attempt(self) -> Attempt | None:
        """The reply behind the best guess (None: no compile returned one)."""
        bg = self.best_guess
        return None if bg is None or bg.payload is None else bg.payload["attempt"]

    def as_dict(self) -> dict[str, Any]:
        """IDs, codes and numbers only (no reply or document text)."""
        bg = self.best_guess
        out: dict[str, Any] = jsonable({
            "decision": self.decision, "reason": self.reason, "tier_reached": self.tier_reached,
            "best_guess": None if bg is None else {"id": bg.id, "model": bg.model, "family": bg.family,
                                                   "runnable": bg.runnable, "v2_failures": bg.v2_failures},
            "v4": self.v4, "selection": self.selection, "calls": self.calls, "usd": round(self.usd, 9),
            "transitions": self.transitions, "attempts": self.attempts})
        return out


Emit = Callable[..., None]


def _noop(kind: str, **fields: Any) -> None:
    return None


def escalation_messages(first: list[dict[str, str]], report: list[str]) -> list[dict[str, str]]:
    return [*first, {"role": "user", "content": ESCALATION_NOTE.format(problems=format_problems(report or ["(none)"]))}]


# --- the machine ----------------------------------------------------------------------------------------------------

# Each state and the states it may move to (the guards that choose among them are in the module docstring).
# ``Accept`` and ``Abstain`` end the run.
TRANSITIONS: dict[State, tuple[State, ...]] = {
    "Compile": ("CompileFailed", "Verify1"),
    "CompileFailed": ("Escalate", "Abstain"),
    "Verify1": ("Repair", "FanOut", "Accept", "Escalate", "Abstain"),
    "Repair": ("Compile",),
    "FanOut": ("Select", "Abstain"),
    "Select": ("Accept", "Escalate", "Abstain"),
    "Escalate": ("Compile",),
    "Accept": (),
    "Abstain": (),
}


@dataclass
class RunState:
    """Everything one ``Orchestrator.run`` carries from state to state, and the run's spend against its limits. The
    orchestrator holds only its configuration and the reference set (compiled once per instance and reused)."""
    messages: list[dict[str, str]]  # the next compile request
    t0: float  # the run's start on ``Limits.clock`` (wall-clock limit)
    ti: int = 0  # the current tier: ``Orchestrator.tiers[ti]``
    repairs: int = 0  # repairs used at this tier (R_max resets per tier)
    k: int = 0  # sample index of the next compile at this tier
    calls: int = 0  # calls that reached a model (status ok or failed)
    usd: float = 0.0  # list-price $ of the reported usage
    halted: Halt | None = None  # set by a refused / not_sent attempt: no further call is made
    transitions: list[Transition] = field(default_factory=list)
    attempts: list[AttemptRecord] = field(default_factory=list)
    latest: dict[int, Candidate[Provenance]] = field(default_factory=dict)  # per tier: its latest compile with a reply
    selected: dict[int, Candidate[Provenance]] = field(default_factory=dict)  # per tier: the candidate Select chose
    last: tuple[Attempt, Verification] | None = None  # this tier's latest reply and its verification
    report: list[str] = field(default_factory=list)  # the verifier report an escalation carries
    v4_value: float | None = None
    selection: SelectRecord | None = None


class Orchestrator:
    def __init__(self, config: Config, tiers: Sequence[Tier], template: dict[str, str], first: list[dict[str, str]],
                 verify: Verifier, *, references: ReferenceSet | None = None, comparator: Comparator | None = None,
                 emit: Emit = _noop, label: str = "") -> None:
        if config.v4 and (references is None or comparator is None):
            raise ValueError("V4 needs a reference set and a comparator")
        self.cfg, self.tiers, self.template, self.first = config, list(tiers), template, first
        self.verify, self.refs, self.cmp, self.emit, self.label = verify, references, comparator, emit, label

    # -- bookkeeping
    def _tier(self, st: RunState) -> Tier:
        return self.tiers[st.ti]

    def _go(self, st: RunState, src: State, dst: State, reason: str, **detail: Unpack[TransitionDetail]) -> State:
        assert dst in TRANSITIONS[src]
        t: Transition = {"step": len(st.transitions), "tier": self._tier(st).name, "from": src, "to": dst,
                         "reason": reason, **detail}
        t = jsonable(t)  # strict JSON: an infinite V4 is recorded as "worst"
        st.transitions.append(t)
        self.emit("transition", label=self.label, config=self.cfg.name, **t)
        return dst

    def _record(self, st: RunState, model: str, kind: str, a: Attempt, usd: float) -> None:
        if a.status in ("ok", "failed"):
            st.calls += 1
        st.usd += usd
        st.attempts.append({"tier": self._tier(st).name, "model": model, "kind": kind, "index": a.index,
                            "status": a.status, "cached": a.cached, "cache_key": a.cache_key, "usd": round(usd, 9),
                            "charged_usd": a.charged_usd,
                            "prompt_tokens": a.prompt_tokens, "completion_tokens": a.completion_tokens,
                            "error": a.error[:120]})
        if a.status in ("refused", "not_sent"):
            st.halted = Halt.of(a)

    def _budget(self, st: RunState, calls: int, usd: float) -> str:
        """'' if the next step (``calls`` calls, worst case ``usd``) fits every limit, else the limit's code."""
        lim = self.cfg.limits
        if st.halted is not None:
            return "guard_refused"
        if st.calls + calls > lim.max_calls:
            return "budget:max_calls"
        if st.usd + usd > lim.max_usd + 1e-12:
            return "budget:usd_per_instance"
        if lim.clock() - st.t0 > lim.wall_clock_s:
            return "budget:wall_clock"
        return ""

    def run(self) -> Outcome:
        handlers: dict[State, Callable[[RunState], State]] = {
            "Compile": self._compile, "CompileFailed": self._compile_failed, "Verify1": self._verify1,
            "Repair": self._repair, "FanOut": self._fan_out, "Select": self._select, "Escalate": self._escalate}
        st = RunState(self.first, self.cfg.limits.clock())
        state: State = "Compile"
        while state in handlers:  # Accept and Abstain have no handler: they end the run
            state = handlers[state](st)
        return self._finish(st, state)

    # -- one handler per state: each moves the run on and returns the next state (through ``_go``)
    def _compile(self, st: RunState) -> State:
        tier = self._tier(st)
        a = tier.send(st.messages, st.k)
        self._record(st, tier.model, "compile", a, tier.spent_usd(a))
        st.k += 1
        if a.status != "ok":
            why = "api_error" if a.status == "failed" else Halt.of(a).code
            st.report = [f"compile failed: {why}"]
            return self._go(st, "Compile", "CompileFailed", why)
        ver = self.verify(a, self.cfg.v5)
        self.emit("verify", label=self.label, config=self.cfg.name, tier=tier.name, attempt=a.index, **ver.summary())
        st.attempts[-1]["verification"] = ver.summary()
        st.last = (a, ver)
        st.latest[st.ti] = Candidate(f"system:{tier.name}:{a.index}", tier.model, tier.family, ver.canon,
                                     ver.v2_failures, order=0, payload=Provenance(attempt=a, verification=ver))
        st.report = list(ver.problems)
        if not ver.v0_ok and st.repairs >= self.cfg.r_max:
            return self._go(st, "Compile", "CompileFailed", "schema_retries_exhausted", parse=ver.parse_reason)
        return self._go(st, "Compile", "Verify1", "reply")

    def _compile_failed(self, st: RunState) -> State:
        if st.halted == CACHE_MISS_HALT:
            return self._go(st, "CompileFailed", "Abstain", REPLAY_CACHE_MISS)
        if self._can_escalate(st):
            return self._go(st, "CompileFailed", "Escalate", "compile_failed")
        return self._go(st, "CompileFailed", "Abstain", "compile_failed")

    def _verify1(self, st: RunState) -> State:
        """The guards in the spec's priority order (module docstring); ``why`` keeps the limit that blocked a step."""
        assert st.last is not None
        tier, cfg = self._tier(st), self.cfg
        a, ver = st.last
        layers = ver.failing_layers()
        why = ""
        repair_msgs = (retry_messages(self.template, self.first, a.content, ver.problems)
                       if layers and ver.problems else None)
        if layers and st.repairs < cfg.r_max and repair_msgs is not None \
                and not (why := self._budget(st, 1, tier.worst_usd(repair_msgs))):
            return self._go(st, "Verify1", "Repair", "+".join(layers))
        if not layers and cfg.v4 and not (why := self._budget(st, *self._fanout_worst(st))):
            return self._go(st, "Verify1", "FanOut", "clean")
        if not layers and not cfg.v4:
            return self._go(st, "Verify1", "Accept", "clean")
        if layers and st.repairs >= cfg.r_max and self._can_escalate(st):
            return self._go(st, "Verify1", "Escalate", "repairs_exhausted")
        if layers and st.repairs >= cfg.r_max:
            why = "repairs_exhausted"
        elif layers and repair_msgs is None:
            why = "no_feedback"
        return self._go(st, "Verify1", "Abstain", why, layers=layers)

    def _repair(self, st: RunState) -> State:
        assert st.last is not None
        st.repairs += 1
        st.messages = retry_messages(self.template, self.first, st.last[0].content, st.last[1].problems)
        return self._go(st, "Repair", "Compile", "feedback", repair=st.repairs)

    def _fan_out(self, st: RunState) -> State:
        assert self.refs is not None
        fams = self._ref_families(st)
        for fam, ra in self.refs.compile(fams):
            m = self.refs.members[fam]
            self._record(st, m.model, f"reference:{fam}", ra, list_usd((m.usd_in, m.usd_out), ra))
        if st.halted == CACHE_MISS_HALT:
            return self._go(st, "FanOut", "Abstain", REPLAY_CACHE_MISS)
        return self._go(st, "FanOut", "Select", "references", members=[c.id for c in self.refs.candidates(fams)])

    def _select(self, st: RunState) -> State:
        assert self.refs is not None and self.cmp is not None
        tier, cfg = self._tier(st), self.cfg
        refs = self.refs.candidates(self._ref_families(st))
        system = st.latest[st.ti]
        sel = select([system, *refs], self.cmp)
        # tier precedence: at an escalated tier the escalated output is selected
        chosen = (sel.selected or system) if st.ti == 0 else system
        st.selected[st.ti] = chosen
        v4_value = v4(chosen, [system, *refs], self.cmp, self.refs.families)
        st.v4_value = v4_value
        st.selection = {"tier": tier.name, "reason": sel.reason, "clusters": sel.clusters, "selected": chosen.id,
                        "v4": v4_value}
        self.emit("select", label=self.label, config=cfg.name, **jsonable(st.selection))
        if st.ti == 0:
            if cfg.tau_v4 is None or v4_value <= cfg.tau_v4:
                return self._go(st, "Select", "Accept", "v4_within_tau", v4=v4_value, tau=cfg.tau_v4)
            st.report = [f"disagreement with the reference set: {v4_value:g} tolerance units "
                         f"(allowed {cfg.tau_v4:g})"]
            why = "v4_over_tau"
        else:
            if any(c.startswith("ref:") for c in sel.cluster_of(chosen.id)):
                return self._go(st, "Select", "Accept", "cluster_has_reference")
            st.report = ["no reference compilation agrees with this output"]
            why = "no_reference_agrees"
        if self._can_escalate(st):
            return self._go(st, "Select", "Escalate", why, v4=v4_value)
        return self._go(st, "Select", "Abstain", why, v4=v4_value)

    def _escalate(self, st: RunState) -> State:
        st.ti += 1
        st.repairs, st.k = 0, 0  # R_max resets per tier
        st.messages = escalation_messages(self.first, st.report)
        st.last = None
        return self._go(st, "Escalate", "Compile", "next_tier", model=self._tier(st).model)

    def _finish(self, st: RunState, state: State) -> Outcome:
        """Accept or Abstain: both output the best guess (module docstring)."""
        reached = max(st.latest) if st.latest else None
        best = None if reached is None else st.selected.get(reached, st.latest[reached])
        out = Outcome("accept" if state == "Accept" else "abstain", st.transitions[-1]["reason"], best,
                      None if reached is None else self.tiers[reached].name, st.transitions, st.calls,
                      st.usd, st.attempts, st.v4_value, st.selection,
                      self.refs.candidates(self.refs.families) if self.refs else [])
        self.emit("outcome", label=self.label, config=self.cfg.name, **{k: v for k, v in out.as_dict().items()
                                                                       if k not in ("transitions", "attempts")})
        return out

    def _can_escalate(self, st: RunState) -> bool:
        """A higher tier exists and its first compile, carrying the current report, fits every limit."""
        if st.ti + 1 >= len(self.tiers):
            return False
        nxt = self.tiers[st.ti + 1]
        return not self._budget(st, 1, nxt.worst_usd(escalation_messages(self.first, st.report)))

    def _ref_families(self, st: RunState) -> list[str]:
        """At the cheap tier the system's own candidate stands for its family; at an escalated tier every family's
        member is a reference."""
        assert self.refs is not None
        fams = self.refs.families
        return [f for f in fams if f != self._tier(st).family] if st.ti == 0 else fams

    def _fanout_worst(self, st: RunState) -> tuple[int, float]:
        assert self.refs is not None
        return self.refs.worst(self._ref_families(st))


__all__ = ["CACHE_MISS_HALT", "ESCALATION_NOTE", "REPLAY_CACHE_MISS", "AttemptRecord", "Config", "Decision", "Halt",
           "InstanceVerifier", "Limits", "Member", "Orchestrator", "Outcome", "Provenance", "ReferenceSet",
           "SelectRecord", "State", "Tier", "TierName", "Transition", "TransitionDetail", "Verification",
           "VerificationSummary", "escalation_messages"]
