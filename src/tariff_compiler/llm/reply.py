"""The one JSON object a model's reply must hold, or the format reason code it does not. Every parser of a reply
(the spike's program parser, the IR parser) starts here, so the codes and their order are the same for all of them.

Format reason codes, in the order they are checked:
- ``empty_output``: no text at all;
- ``truncated``: the reply stopped at ``max_tokens`` (``finish_reason == "length"``) and is not a complete object;
- ``no_json_object``: no ``{ ... }`` in the reply;
- ``json_invalid``: the candidate text is not valid JSON (NaN and Infinity are rejected too);
- ``not_an_object``: valid JSON but not an object.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

FormatReason = Literal["empty_output", "truncated", "no_json_object", "json_invalid", "not_an_object"]
_FENCE = re.compile(r"^```[a-zA-Z]*\s*\n|\n?```\s*$")


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite constant {name}")


def _object_text(text: str) -> str | None:
    """The whole reply if it is JSON on its own (fences stripped), else the span from its first ``{`` to its last
    ``}``."""
    t = _FENCE.sub("", text.strip()).strip()
    try:
        json.loads(t, parse_constant=_reject_constant)
        return t
    except ValueError:
        pass
    a, b = t.find("{"), t.rfind("}")
    return t[a : b + 1] if a != -1 and b > a else None


def json_object(content: str | None, finish_reason: str | None = None) -> dict[str, Any] | FormatReason:
    """The reply's JSON object, or the first format reason code it fails (a cut-off reply reads ``truncated``)."""
    cut = finish_reason == "length"
    if not content or not content.strip():
        return "truncated" if cut else "empty_output"
    body = _object_text(content)
    if body is None:
        return "truncated" if cut else "no_json_object"
    try:
        obj = json.loads(body, parse_constant=_reject_constant)
    except ValueError:
        return "truncated" if cut else "json_invalid"
    if not isinstance(obj, dict):
        return "not_an_object"
    return obj
