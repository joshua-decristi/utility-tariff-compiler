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
from typing import Any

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
from tariff_compiler.orchestrator.select import (
    Candidate,
    Comparator,
    Selection,
    select,
    v4,
)
from tariff_compiler.orchestrator.trace import jsonable
from tariff_compiler.verify.v1 import codes
from tariff_compiler.verify.v2 import v2

REPLAY_CACHE_MISS = "replay_cache_miss"  # reason code: a cache replay needed a request the run never made
REPLY_EST_PER_TOKEN = 2  # a previous reply in a retry prompt: max_tokens at 4 bytes per token (devrun/plan.py)
# Escalation context (spec §8.1 "fresh context + verifier report"). Not part of a pinned prompt: no paid call may use
# it before a prompt section for it is pinned (mid is never called in this run, hillclimb §2.1).
ESCALATION_NOTE = ("A first attempt at this conversion did not pass these checks:\n{problems}\n\n"
                   "Convert the schedule again from the document, as one JSON object in the format above.")


# --- verification ---------------------------------------------------------------------------------------------------

@dataclass
class Verification:
    parse_reason: str  # "ok" or the parser's reason code
    program: Any = None
    canon: dict[str, Any] | None = None
    runnable_reason: str = ""  # "" when P + canonicalization accept the program
    v1: dict[str, int] = field(default_factory=dict)
    v2_failures: int = 0
    v2_codes: dict[str, int] = field(default_factory=dict)
    v5_status: str = "off"  # off | ok | flag | abstain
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

    def summary(self) -> dict[str, Any]:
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
    v5_status: Callable[[dict[str, Any]], str] | None = None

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
    name: str  # cheap | mid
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
        self.done: dict[str, Candidate] = {}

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
                                     reference=True, payload={"attempt": a, "verification": ver, "attempts": atts})
        return new

    def candidates(self, families: Sequence[str]) -> list[Candidate]:
        return [self.done[f] for f in families if f in self.done]


@dataclass
class Outcome:
    decision: str  # accept | abstain
    reason: str
    best_guess: Candidate | None
    tier_reached: str | None
    transitions: list[dict[str, Any]]
    calls: int
    usd: float
    attempts: list[dict[str, Any]]
    v4: float | None = None
    selection: dict[str, Any] | None = None
    references: list[Candidate] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """IDs, codes and numbers only (no reply or document text)."""
        bg = self.best_guess
        return jsonable({"decision": self.decision, "reason": self.reason, "tier_reached": self.tier_reached,
                "best_guess": None if bg is None else {"id": bg.id, "model": bg.model, "family": bg.family,
                                                       "runnable": bg.runnable, "v2_failures": bg.v2_failures},
                "v4": self.v4, "selection": self.selection, "calls": self.calls, "usd": round(self.usd, 9),
                "transitions": self.transitions, "attempts": self.attempts})


Emit = Callable[..., None]


def _noop(kind: str, **fields: Any) -> None:
    return None


def escalation_messages(first: list[dict[str, str]], report: list[str]) -> list[dict[str, str]]:
    return [*first, {"role": "user", "content": ESCALATION_NOTE.format(problems=format_problems(report or ["(none)"]))}]


# --- the machine ----------------------------------------------------------------------------------------------------

class Orchestrator:
    def __init__(self, config: Config, tiers: Sequence[Tier], template: dict[str, str], first: list[dict[str, str]],
                 verify: Verifier, *, references: ReferenceSet | None = None, comparator: Comparator | None = None,
                 emit: Emit = _noop, label: str = "") -> None:
        if config.v4 and (references is None or comparator is None):
            raise ValueError("V4 needs a reference set and a comparator")
        self.cfg, self.tiers, self.template, self.first = config, list(tiers), template, first
        self.verify, self.refs, self.cmp, self.emit, self.label = verify, references, comparator, emit, label
        self.calls, self.usd, self.halted = 0, 0.0, ""
        self.transitions: list[dict[str, Any]] = []
        self.attempts: list[dict[str, Any]] = []

    # -- bookkeeping
    def _go(self, tier: Tier, src: str, dst: str, reason: str, **detail: Any) -> str:
        t = jsonable({"step": len(self.transitions), "tier": tier.name, "from": src, "to": dst, "reason": reason, **detail})
        self.transitions.append(t)
        self.emit("transition", label=self.label, config=self.cfg.name, **t)
        return dst

    def _record(self, tier: str, model: str, kind: str, a: Attempt, usd: float) -> None:
        if a.status in ("ok", "failed"):
            self.calls += 1
        self.usd += usd
        self.attempts.append({"tier": tier, "model": model, "kind": kind, "index": a.index, "status": a.status,
                              "cached": a.cached, "cache_key": a.cache_key, "usd": round(usd, 9),
                              "charged_usd": a.charged_usd,
                              "prompt_tokens": a.prompt_tokens, "completion_tokens": a.completion_tokens,
                              "error": a.error[:120]})
        if a.status in ("refused", "not_sent"):
            self.halted = f"{a.status}:{a.error.split(':')[0] or 'unknown'}"

    def _budget(self, calls: int, usd: float) -> str:
        """'' if the next step (``calls`` calls, worst case ``usd``) fits every limit, else the limit's code."""
        lim = self.cfg.limits
        if self.halted:
            return "guard_refused"
        if self.calls + calls > lim.max_calls:
            return "budget:max_calls"
        if self.usd + usd > lim.max_usd + 1e-12:
            return "budget:usd_per_instance"
        if lim.clock() - self.t0 > lim.wall_clock_s:
            return "budget:wall_clock"
        return ""

    def run(self) -> Outcome:
        cfg = self.cfg
        self.t0 = cfg.limits.clock()
        ti, repairs, k = 0, 0, 0
        tier = self.tiers[0]
        messages = self.first
        latest: dict[int, Candidate] = {}
        selected: dict[int, Candidate] = {}
        last: tuple[Attempt, Verification] | None = None
        report: list[str] = []
        v4_value: float | None = None
        selection: dict[str, Any] | None = None
        state = "Compile"

        def higher_and_budget() -> bool:
            if ti + 1 >= len(self.tiers):
                return False
            nxt = self.tiers[ti + 1]
            return not self._budget(1, nxt.worst_usd(escalation_messages(self.first, report)))

        while True:
            if state == "Compile":
                a = tier.send(messages, k)
                self._record(tier.name, tier.model, "compile", a, tier.spent_usd(a))
                k += 1
                if a.status != "ok":
                    why = "api_error" if a.status == "failed" else f"{a.status}:{a.error.split(':')[0] or 'unknown'}"
                    report = [f"compile failed: {why}"]
                    state = self._go(tier, "Compile", "CompileFailed", why)
                    continue
                ver = self.verify(a, cfg.v5)
                self.emit("verify", label=self.label, config=cfg.name, tier=tier.name, attempt=a.index, **ver.summary())
                self.attempts[-1]["verification"] = ver.summary()
                last = (a, ver)
                latest[ti] = Candidate(f"system:{tier.name}:{a.index}", tier.model, tier.family, ver.canon,
                                       ver.v2_failures, order=0, payload={"attempt": a, "verification": ver})
                report = list(ver.problems)
                if not ver.v0_ok and repairs >= cfg.r_max:
                    state = self._go(tier, "Compile", "CompileFailed", "schema_retries_exhausted", parse=ver.parse_reason)
                else:
                    state = self._go(tier, "Compile", "Verify1", "reply")

            elif state == "CompileFailed":
                if self.halted == f"not_sent:{CACHE_MISS}":
                    state = self._go(tier, state, "Abstain", REPLAY_CACHE_MISS)
                elif higher_and_budget():
                    state = self._go(tier, state, "Escalate", "compile_failed")
                else:
                    state = self._go(tier, state, "Abstain", "compile_failed")

            elif state == "Verify1":
                assert last is not None
                a, ver = last
                layers = ver.failing_layers()
                why = ""
                repair_msgs = retry_messages(self.template, self.first, a.content, ver.problems) if layers and ver.problems else None
                if layers and repairs < cfg.r_max and repair_msgs is not None \
                        and not (why := self._budget(1, tier.worst_usd(repair_msgs))):
                    state = self._go(tier, state, "Repair", "+".join(layers))
                elif not layers and cfg.v4 and not (why := self._budget(*self._fanout_worst(tier))):
                    state = self._go(tier, state, "FanOut", "clean")
                elif not layers and not cfg.v4:
                    state = self._go(tier, state, "Accept", "clean")
                elif layers and repairs >= cfg.r_max and higher_and_budget():
                    state = self._go(tier, state, "Escalate", "repairs_exhausted")
                else:
                    if layers and repairs >= cfg.r_max:
                        why = "repairs_exhausted"
                    elif layers and repair_msgs is None:
                        why = "no_feedback"
                    state = self._go(tier, state, "Abstain", why, layers=layers)

            elif state == "Repair":
                assert last is not None
                repairs += 1
                messages = retry_messages(self.template, self.first, last[0].content, last[1].problems)
                state = self._go(tier, state, "Compile", "feedback", repair=repairs)

            elif state == "FanOut":
                assert self.refs is not None
                fams = self._ref_families(tier)
                for fam, ra in self.refs.compile(fams):
                    m = self.refs.members[fam]
                    self._record(tier.name, m.model, f"reference:{fam}", ra, list_usd((m.usd_in, m.usd_out), ra))
                if self.halted == f"not_sent:{CACHE_MISS}":
                    state = self._go(tier, state, "Abstain", REPLAY_CACHE_MISS)
                    continue
                state = self._go(tier, state, "Select", "references",
                                 members=[c.id for c in self.refs.candidates(fams)])

            elif state == "Select":
                assert self.refs is not None and self.cmp is not None
                refs = self.refs.candidates(self._ref_families(tier))
                system = latest[ti]
                if ti == 0:
                    sel = select([system, *refs], self.cmp)
                    chosen = sel.selected or system
                else:  # tier precedence: the escalated output is selected
                    sel = select([system, *refs], self.cmp)
                    chosen = system
                selected[ti] = chosen
                v4_value = v4(chosen, [system, *refs], self.cmp, self.refs.families)
                selection = {"tier": tier.name, "reason": sel.reason, "clusters": sel.clusters, "selected": chosen.id,
                             "v4": v4_value}
                self.emit("select", label=self.label, config=cfg.name, **jsonable(selection))
                if ti == 0:
                    if cfg.tau_v4 is None or v4_value <= cfg.tau_v4:
                        state = self._go(tier, state, "Accept", "v4_within_tau", v4=v4_value, tau=cfg.tau_v4)
                        continue
                    report = [f"disagreement with the reference set: {v4_value:g} tolerance units (allowed {cfg.tau_v4:g})"]
                    why = "v4_over_tau"
                else:
                    if any(c.startswith("ref:") for c in sel.cluster_of(chosen.id)):
                        state = self._go(tier, state, "Accept", "cluster_has_reference")
                        continue
                    report = ["no reference compilation agrees with this output"]
                    why = "no_reference_agrees"
                if higher_and_budget():
                    state = self._go(tier, state, "Escalate", why, v4=v4_value)
                else:
                    state = self._go(tier, state, "Abstain", why, v4=v4_value)

            elif state == "Escalate":
                ti += 1
                tier = self.tiers[ti]
                repairs, k = 0, 0  # R_max resets per tier
                messages = escalation_messages(self.first, report)
                last = None
                state = self._go(tier, state, "Compile", "next_tier", model=tier.model)

            else:  # Accept | Abstain
                reached = max(latest) if latest else None
                best = None if reached is None else selected.get(reached, latest[reached])
                out = Outcome("accept" if state == "Accept" else "abstain", self.transitions[-1]["reason"], best,
                              None if reached is None else self.tiers[reached].name, self.transitions, self.calls,
                              self.usd, self.attempts, v4_value, selection,
                              self.refs.candidates(self.refs.families) if self.refs else [])
                self.emit("outcome", label=self.label, config=cfg.name, **{k2: v for k2, v in out.as_dict().items()
                                                                          if k2 not in ("transitions", "attempts")})
                return out

    def _ref_families(self, tier: Tier) -> list[str]:
        assert self.refs is not None
        fams = self.refs.families
        return [f for f in fams if f != tier.family] if tier is self.tiers[0] else fams

    def _fanout_worst(self, tier: Tier) -> tuple[int, float]:
        assert self.refs is not None
        return self.refs.worst(self._ref_families(tier))


__all__ = ["REPLAY_CACHE_MISS", "Config", "ESCALATION_NOTE", "InstanceVerifier", "Limits", "Member", "Orchestrator", "Outcome",
           "ReferenceSet", "Selection", "Tier", "Verification", "escalation_messages"]
