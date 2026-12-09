"""Decompositions: how one schedule's work is split into sub-tasks, and the check of a planner's split.

A sub-task is a set of kinds (stored in canonical ``KINDS`` order) and the pages it is sent. Sub-tasks run in
dependency order: by the lowest canonical index among their kinds other than ``identity`` (an identity-only sub-task
first), so the sub-task holding ``calendar`` runs before every sub-task that prices periods or seasons. No kind is in
two sub-tasks, so no two keys tie.

Fixed splits: ``typed`` (one sub-task, every kind) and ``fixed`` (identity; calendar; energy; the rest). A planner's
split is read by ``read_plan``; every problem found is reported, in this order: format, schema, ``kind_repeated``,
``page_not_given``, ``no_charge_kind``, ``calendar_missing``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError

from tariff_compiler.compiler.parse import MAX_V0_ERRORS
from tariff_compiler.llm.reply import json_object
from tariff_compiler.llm.template import Descriptor, descriptor_values, fill_with_document
from tariff_compiler.scoped.parts import KINDS

MAX_SUBTASKS = 7
MAX_PAGES = 50
CHARGE_KINDS = ("energy", "demand_tou", "demand_flat", "fixed", "minimum")
NEEDS_CALENDAR = ("energy", "demand_tou", "demand_flat")
FIXED_GROUPS: tuple[tuple[str, ...], ...] = (
    ("identity",), ("calendar",), ("energy",), ("demand_tou", "demand_flat", "fixed", "minimum"))

Kind = Literal["identity", "calendar", "energy", "demand_tou", "demand_flat", "fixed", "minimum"]


@dataclass(frozen=True)
class Subtask:
    """The kinds one call fills (canonical order) and the 1-based page numbers it is sent (sorted, distinct)."""

    kinds: tuple[str, ...]
    pages: tuple[int, ...]

    def __post_init__(self) -> None:
        if unknown := sorted(set(self.kinds) - set(KINDS)):
            raise ValueError(f"unknown kinds: {unknown}")
        object.__setattr__(self, "kinds", tuple(k for k in KINDS if k in self.kinds))
        object.__setattr__(self, "pages", tuple(sorted(set(self.pages))))


def typed(pages: Iterable[int]) -> list[Subtask]:
    return [Subtask(KINDS, tuple(pages))]


def fixed(pages: Iterable[int]) -> list[Subtask]:
    given = tuple(pages)
    return [Subtask(group, given) for group in FIXED_GROUPS]


def _order_key(s: Subtask) -> int:
    return min((KINDS.index(k) for k in s.kinds if k != "identity"), default=0)


def ordered(subtasks: Sequence[Subtask]) -> list[Subtask]:
    """The sub-tasks in dependency order (stable)."""
    return sorted(subtasks, key=_order_key)


def planner_messages(template: Mapping[str, str], descriptor: Descriptor, sent: Mapping[int, str]
                     ) -> list[dict[str, str]]:
    """The planner's request: the given pages (1-based page number -> text, in page order) as the document and their
    numbers as the pages it may route."""
    values = {**descriptor_values(descriptor), "page_numbers": ", ".join(str(n) for n in sent),
              "max_subtasks": MAX_SUBTASKS}
    user = fill_with_document(template["planner"], values, list(sent.values()), list(sent))
    return [{"role": "system", "content": template["system"]}, {"role": "user", "content": user}]


class _Step(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kinds: list[Kind] = Field(min_length=1, max_length=len(KINDS))
    pages: list[StrictInt] = Field(min_length=1, max_length=MAX_PAGES)


class _Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    subtasks: list[_Step] = Field(min_length=1, max_length=MAX_SUBTASKS)


@dataclass
class PlanReading:
    """A planner reply read: ``subtasks`` in dependency order when valid (else None); ``codes`` the problems found
    (``format:<reason>``, ``schema``, or a decomposition code); ``problems`` the lines its retry is shown."""

    subtasks: list[Subtask] | None
    codes: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def _decomposition(codes: list[str]) -> PlanReading:
    return PlanReading(None, codes, [f"decomposition: {c}" for c in codes])


def read_plan(content: str | None, finish_reason: str | None, given: Iterable[int]) -> PlanReading:
    obj = json_object(content, finish_reason)
    if isinstance(obj, str):
        return _decomposition([f"format:{obj}"])
    try:
        plan = _Plan.model_validate(obj)
    except ValidationError as e:
        errs = ["/" + "/".join(str(x) for x in err.get("loc", ())) + f": {err['type']}"
                for err in e.errors(include_input=False, include_url=False)]
        return PlanReading(None, ["schema"], [f"schema (V0): {x}" for x in errs[:MAX_V0_ERRORS]])
    every = [k for step in plan.subtasks for k in step.kinds]
    allowed = set(given)
    codes = [code for code, bad in (
        ("kind_repeated", len(every) != len(set(every))),
        ("page_not_given", any(p not in allowed for step in plan.subtasks for p in step.pages)),
        ("no_charge_kind", not set(every) & set(CHARGE_KINDS)),
        ("calendar_missing", bool(set(every) & set(NEEDS_CALENDAR)) and "calendar" not in every),
    ) if bad]
    if codes:
        return _decomposition(codes)
    return PlanReading(ordered([Subtask(tuple(step.kinds), tuple(step.pages)) for step in plan.subtasks]))
