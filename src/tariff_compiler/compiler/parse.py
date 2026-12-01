"""Reply -> ``RateProgram`` (V0) with reason codes, then V1.

Reason codes, in the order they are checked (the first four as in the P0.5 parser, ``spike/parse.py``, whose JSON
extraction is reused):
- ``empty_output``; ``truncated`` (``finish_reason == "length"`` and no complete object); ``no_json_object``;
  ``json_invalid`` (NaN and Infinity are rejected too); ``not_an_object``;
- ``v0_invalid``: the object fails the IR schema (``RateProgram.model_validate``); ``v0_errors`` lists
  ``"<location>: <error type>"`` per error (no input values, so a document's text never travels in feedback);
- ``ok``: V0 passed. ``v1`` then holds the V1 findings (empty = no V1 hard fail).
A ``meta`` object in the reply is dropped: meta comes from the instance descriptor, never from the model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from tariff_compiler.ir.model import Meta, RateProgram
from tariff_compiler.spike.parse import _object_text, _reject_constant
from tariff_compiler.verify.v1 import Finding, v1

MAX_V0_ERRORS = 50


@dataclass
class ParsedIR:
    reason: str  # "ok" or a reason code
    program: RateProgram | None = None
    v0_errors: list[str] = field(default_factory=list)
    v1: list[Finding] = field(default_factory=list)

    @property
    def v0_ok(self) -> bool:
        return self.reason == "ok"

    @property
    def clean(self) -> bool:
        """No V0/V1 hard fail (spec §8.1)."""
        return self.v0_ok and not self.v1

    def problems(self) -> list[str]:
        """What failed, for B2's retry message: codes and locations only."""
        if self.reason == "v0_invalid":
            return [f"schema (V0): {e}" for e in self.v0_errors]
        if self.reason != "ok":
            return [f"format: {self.reason} (reply with one JSON object only)"]
        return [f"invariant (V1): {f.code} at {f.path}" + (f" ({f.count} cells)" if f.count > 1 else "") for f in self.v1]


def _loc(err: dict[str, Any]) -> str:
    return "/" + "/".join(str(x) for x in err.get("loc", ()))


def parse_ir(content: str | None, finish_reason: str | None = None, meta: Meta | None = None) -> ParsedIR:
    if not content or not content.strip():
        return ParsedIR("truncated" if finish_reason == "length" else "empty_output")
    body = _object_text(content)
    if body is None:
        return ParsedIR("truncated" if finish_reason == "length" else "no_json_object")
    try:
        obj = json.loads(body, parse_constant=_reject_constant)
    except ValueError:
        return ParsedIR("truncated" if finish_reason == "length" else "json_invalid")
    if not isinstance(obj, dict):
        return ParsedIR("not_an_object")
    obj.pop("meta", None)
    try:
        program = RateProgram.model_validate(obj)
    except ValidationError as e:
        errs = [f"{_loc(err)}: {err['type']}" for err in e.errors(include_input=False, include_url=False)]
        return ParsedIR("v0_invalid", v0_errors=errs[:MAX_V0_ERRORS])
    if meta is not None:
        program = program.model_copy(update={"meta": meta})
    return ParsedIR("ok", program, v1=v1(program))
