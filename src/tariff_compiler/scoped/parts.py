"""Typed parts of a ``RateProgram``: what one scoped sub-task fills, how its reply is checked, the context later
sub-tasks are given, and the deterministic assembly of the parts into one program.

A sub-task fills one or more *kinds* from the closed vocabulary ``KINDS``; each kind owns some RateProgram fields
(``FIELDS``; ``identity`` owns ``applicability``, a sentence that is context only and never enters the program). Any
part may also carry ``assumptions`` and ``unsupported``.

Checks of a part, in order (each failure is a problem line in the wording ``compiler.parse.ParsedIR.problems`` uses):

- format: ``llm.reply.json_object``'s codes; a top-level ``meta`` is dropped;
- V0: the sub-task's part model (the IR types, unknown fields refused, so a field of a kind the sub-task does not
  hold is ``v0_invalid``);
- V1 restricted to the part: V1 runs on a probe program built from the earlier sub-tasks' final parts plus this one,
  and only the findings whose path names one of this sub-task's fields are kept;
- the calendar hour check (a sub-task holding ``calendar``): the union of its periods must cover every
  (daytype, month, hour) cell, since every priced period comes from it; overlaps are left to each component's own V1.

The context of a later sub-task is code-built JSON from earlier final parts, with every ``{{`` and ``}}`` broken up
so the model text in it is never read as a placeholder; it and the pages sent are scanned for instruction-like
passages, which are logged and never obeyed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from tariff_compiler.compiler.parse import MAX_V0_ERRORS
from tariff_compiler.data.extract import instruction_hits
from tariff_compiler.ir.expand import expand
from tariff_compiler.ir.model import (
    MAX_COMPONENT_PERIODS,
    MAX_LINES,
    MAX_NOTES,
    MAX_RULES,
    AssumptionFlag,
    Constant,
    FeatureNote,
    FlatDemand,
    PeriodRule,
    PeriodTiers,
    RateProgram,
    Season,
)
from tariff_compiler.llm.reply import FormatReason, json_object
from tariff_compiler.llm.template import Descriptor, PromptError, descriptor_values, fill_with_document, load_sections
from tariff_compiler.verify.v1 import v1

KINDS = ("identity", "calendar", "energy", "demand_tou", "demand_flat", "fixed", "minimum")
FIELDS: dict[str, tuple[str, ...]] = {
    "identity": ("applicability",), "calendar": ("seasons", "periods"), "energy": ("energy",),
    "demand_tou": ("demand_tou",), "demand_flat": ("demand_flat",), "fixed": ("fixed_charges",),
    "minimum": ("minimum_charges",),
}
NOTES = ("assumptions", "unsupported")
SECTIONS = ("system", *KINDS, "task", "planner", "retry")
CONTEXT_EST = 16000  # estimator tokens reserved for a sub-task's context in its worst case
APPLICABILITY_CHARS = 300
# RateProgram's fields in its own order: the order an assembled program writes them
PROGRAM_FIELDS = ("seasons", "periods", "fixed_charges", "minimum_charges", "energy", "demand_tou", "demand_flat",
                  *NOTES)

# each field's type and list cap, as RateProgram holds it
_TYPES: dict[str, tuple[Any, int]] = {
    "seasons": (list[Season], 12), "periods": (list[PeriodRule], MAX_RULES),
    "fixed_charges": (list[Constant], MAX_LINES), "minimum_charges": (list[Constant], MAX_LINES),
    "energy": (list[PeriodTiers], MAX_COMPONENT_PERIODS), "demand_tou": (list[PeriodTiers], MAX_COMPONENT_PERIODS),
    "demand_flat": (list[FlatDemand], 12), "assumptions": (list[AssumptionFlag], MAX_NOTES),
    "unsupported": (list[FeatureNote], MAX_NOTES),
}
_FIELD_HEAD = re.compile(r"^/?([^/@]+)")

Emit = Callable[..., None]


def _noop(kind: str, **fields: Any) -> None:
    pass


def load(path: Path) -> dict[str, str]:
    """The scoped prompt's sections; a kind section must hold no ``{{``, since its text is pasted into a template."""
    sections = load_sections(path, SECTIONS)
    if bad := [k for k in KINDS if "{{" in sections[k]]:
        raise PromptError(f"placeholder inside a kind section: {bad}")
    return sections


def fields_of(kinds: Sequence[str]) -> tuple[str, ...]:
    """The fields a sub-task holding ``kinds`` fills, in canonical kind order (notes not included)."""
    if unknown := sorted(set(kinds) - set(KINDS)):
        raise ValueError(f"unknown kinds: {unknown}")
    return tuple(f for k in KINDS if k in kinds for f in FIELDS[k])


@cache
def part_model(kinds: tuple[str, ...]) -> type[BaseModel]:
    """The schema of a reply to a sub-task holding ``kinds``: its fields and the notes, each optional."""
    defs: dict[str, Any] = {}
    for f in (*fields_of(kinds), *NOTES):
        if f == "applicability":
            defs[f] = (str | None, Field(default=None, max_length=APPLICABILITY_CHARS))
        else:
            typ, cap = _TYPES[f]
            defs[f] = (typ, Field(default_factory=list, max_length=cap))
    model: type[BaseModel] = create_model(
        "Part_" + "_".join(kinds), __config__=ConfigDict(extra="forbid", allow_inf_nan=False), **defs)
    return model


@dataclass
class Part:
    """A parsed reply: ``reason`` is ``ok``, ``v0_invalid`` or a format code; ``values`` (field -> IR value, only the
    fields the reply gave) is set exactly when ``ok``."""

    reason: str
    values: dict[str, Any] | None = None
    v0_errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.reason == "ok"


def parse_part(content: str | None, finish_reason: str | None, kinds: tuple[str, ...]) -> Part:
    obj: dict[str, Any] | FormatReason = json_object(content, finish_reason)
    if isinstance(obj, str):
        return Part(obj)
    obj.pop("meta", None)
    try:
        m = part_model(kinds).model_validate(obj)
    except ValidationError as e:
        errs = ["/" + "/".join(str(x) for x in err.get("loc", ())) + f": {err['type']}"
                for err in e.errors(include_input=False, include_url=False)]
        return Part("v0_invalid", v0_errors=errs[:MAX_V0_ERRORS])
    return Part("ok", {f: getattr(m, f) for f in type(m).model_fields if f in m.model_fields_set})


def probe_program(earlier: Sequence[Mapping[str, Any]], values: Mapping[str, Any]) -> RateProgram:
    """The program the earlier parts and this one make, built without the component check (``model_construct``)."""
    merged: dict[str, Any] = {}
    for part in (*earlier, values):
        merged.update({f: v for f, v in part.items() if f in PROGRAM_FIELDS})
    return RateProgram.model_construct(**merged)


def _field_of(path: str) -> str:
    m = _FIELD_HEAD.match(path)
    return m[1] if m else ""


def _cells(n: int) -> str:
    return f" ({n} cells)" if n > 1 else ""


def part_problems(kinds: tuple[str, ...], part: Part, earlier: Sequence[Mapping[str, Any]]) -> list[str]:
    """What the part fails: one format line, or its V0 errors, or its own V1 findings plus the calendar hour check.
    ``earlier`` are the earlier sub-tasks' final part values."""
    if part.reason == "v0_invalid":
        return [f"schema (V0): {e}" for e in part.v0_errors]
    if part.values is None:
        return [f"format: {part.reason} (reply with one JSON object only)"]
    own = set(fields_of(kinds))
    probe = probe_program(earlier, part.values)
    out = [f"invariant (V1): {f.code} at {f.path}{_cells(f.count)}" for f in v1(probe) if _field_of(f.path) in own]
    if "calendar" in kinds and probe.periods:
        names = list(dict.fromkeys(r.period for r in probe.periods))
        if uncovered := expand(probe, names).uncovered:
            d, m, h = uncovered[0]
            out.append(f"invariant (calendar): cell_uncovered at /periods@{d}/m{m + 1}/h{h}{_cells(len(uncovered))}")
    return out


def _escape(text: str) -> str:
    for pair, broken in (("{{", "{ {"), ("}}", "} }")):
        while pair in text:
            text = text.replace(pair, broken)
    return text


def context_for(kinds: tuple[str, ...], earlier: Sequence[Mapping[str, Any]]) -> str:
    """The context a sub-task holding ``kinds`` is given from earlier final parts: the applicability; the seasons and
    period rules (no provenance) for energy or TOU demand; the seasons for flat demand. ``none`` when empty."""
    got: dict[str, Any] = {}
    for part in earlier:
        got.update(part)
    own = set(fields_of(kinds))
    ctx: dict[str, Any] = {}
    if got.get("applicability") and "applicability" not in own:
        ctx["applicability"] = got["applicability"]
    wants_seasons = bool({"energy", "demand_tou", "demand_flat"} & set(kinds))
    if wants_seasons and "seasons" not in own and got.get("seasons"):
        ctx["seasons"] = [{"name": s.name, "months": s.months} for s in got["seasons"]]
    if {"energy", "demand_tou"} & set(kinds) and "periods" not in own and got.get("periods"):
        ctx["periods"] = [{"period": r.period, "season": r.season, "daytypes": r.daytypes, "hours": r.hours}
                          for r in got["periods"]]
    return _escape(json.dumps(ctx, ensure_ascii=False)) if ctx else "none"


def log_instruction_hits(emit: Emit, label: str, kinds: tuple[str, ...], sent: Mapping[int, str], context: str
                         ) -> None:
    """Instruction-like passages in a sub-task's context and in the pages it is sent, as spans
    (``context_instruction_hits`` when any, ``prompt_instruction_hits`` always): logged, never obeyed."""
    if hits := [name for _, name in instruction_hits([context])]:
        emit("context_instruction_hits", label=label, kinds=list(kinds), hits=hits)
    numbers = list(sent)
    emit("prompt_instruction_hits", label=label, pages_sent=numbers,
         hits=[[numbers[i], name] for i, name in instruction_hits(list(sent.values()))])


def subtask_messages(template: dict[str, str], descriptor: Descriptor, kinds: tuple[str, ...],
                     sent: Mapping[int, str], context: str) -> list[dict[str, str]]:
    """The request of one sub-task: its kinds' sections as the instructions, the context, and only the pages ``sent``
    (1-based page number -> text, in page order), each behind its own number."""
    values = {**descriptor_values(descriptor), "instructions": "\n\n".join(template[k] for k in KINDS if k in kinds),
              "context": context}
    user = fill_with_document(template["task"], values, list(sent.values()), list(sent))
    return [{"role": "system", "content": template["system"]}, {"role": "user", "content": user}]


def assemble(parts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The program the parts (in sub-task order) make: each field a part gave, in RateProgram's order; the notes
    concatenated in sub-task order and capped; ``applicability`` left out."""
    out: dict[str, Any] = {}
    for f in PROGRAM_FIELDS:
        given = [p[f] for p in parts if f in p]
        if not given:
            continue
        if f in NOTES:
            out[f] = [x.model_dump(mode="json") for g in given for x in g][:MAX_NOTES]
        else:
            out[f] = [x.model_dump(mode="json") for x in given[-1]]
    return out


def program_text(d: Mapping[str, Any]) -> str:
    return json.dumps(d, ensure_ascii=False)
