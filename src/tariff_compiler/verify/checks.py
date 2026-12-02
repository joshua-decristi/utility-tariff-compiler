"""The $0 checks on one reply, in one place: parse + V0 (schema), V1 (invariants), runnable (P + canonicalization,
no engine) and V2 (provenance against the document's pages). ``check`` runs them; the orchestrator's
``InstanceVerifier`` adds feedback lines and V5, and the scorers add the contract verdict and V5.

``Verification`` is what the orchestrator acts on and records: codes and counts, the problem lines a repair sends, and
the V5 status when it ran. "Clean" (spec §8.1) is no hard fail (V0, V1, not runnable), no V2 failure and no V5 flag.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from tariff_compiler.compiler.parse import ParsedIR, parse_ir
from tariff_compiler.engine.canon import NotScorable
from tariff_compiler.ir.model import Meta, RateProgram, constants
from tariff_compiler.ir.project import ProjectionError, canonical
from tariff_compiler.verify.v1 import codes
from tariff_compiler.verify.v2 import V2Result, v2
from tariff_compiler.verify.v5 import HIGH, LOW

if TYPE_CHECKING:
    from tariff_compiler.compiler.baselines import Attempt
    from tariff_compiler.verify.v5 import V5Status

type V5Setting = Literal["off"] | V5Status  # "off": V5 was not run on the reply


@dataclass(frozen=True)
class Checked:
    """One reply after V0, V1, runnable and V2. ``canon`` is set when the program is runnable, else ``unrunnable``
    holds why; both are None when V0 failed. ``v2`` is None when V0 failed or no pages were given."""
    parsed: ParsedIR
    canon: dict[str, Any] | None = None
    unrunnable: ProjectionError | NotScorable | None = None
    v2: V2Result | None = None


def check(content: str | None, finish_reason: str | None, meta: Meta | None, pages: list[str] | None) -> Checked:
    """The checks every consumer of a reply runs, in this order; ``pages=None`` skips V2."""
    parsed = parse_ir(content, finish_reason, meta)
    if parsed.program is None:
        return Checked(parsed)
    canon, unrunnable = None, None
    try:
        canon = canonical(parsed.program)
    except (ProjectionError, NotScorable) as e:
        unrunnable = e
    return Checked(parsed, canon, unrunnable, None if pages is None else v2(parsed.program, pages))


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


@dataclass
class InstanceVerifier:
    """``check`` on the instance's pages, then V5 through ``v5_status(canon)`` when enabled. Feedback lines carry
    check ids, JSON paths, the candidate's own values and page numbers, never document text."""
    pages: list[str]
    meta: Meta | None = None
    v5_status: Callable[[dict[str, Any]], V5Status] | None = None

    def __call__(self, attempt: Attempt, v5_on: bool) -> Verification:
        checked = check(attempt.content, attempt.finish_reason, self.meta, self.pages)
        parsed, res = checked.parsed, checked.v2
        if parsed.program is None:
            return Verification(parsed.reason, problems=parsed.problems())
        assert res is not None
        ver = Verification("ok", parsed.program, checked.canon, v1=codes(parsed.v1))
        problems = parsed.problems()  # V1 lines, exactly as B2's retry sends them
        if checked.unrunnable is not None:
            ver.runnable_reason = checked.unrunnable.reason
            if not parsed.v1:
                problems.append(f"runnable (P): {ver.runnable_reason}")
        ver.v2_failures, ver.v2_codes = res.failures, dict(sorted(res.codes.items()))
        consts = {path: c for path, _, c in constants(parsed.program)}
        for path, code in res.by_path.items():
            if code not in ("ok", "zero_exempt"):
                c = consts[path]
                pages = ",".join(str(s.page) for s in c.provenance.spans) or "none"
                problems.append(f"provenance (V2): {code} at {path} (value {c.value:g} {c.unit}; cited page {pages})")
        if v5_on and self.v5_status is not None and ver.canon is not None:
            ver.v5_status = self.v5_status(ver.canon)
            if ver.v5_flag:
                problems.append(f"plausibility (V5): bill per kWh outside {LOW}-{HIGH} x the utility's EIA-861 average "
                                "price")
        ver.problems = problems
        return ver
