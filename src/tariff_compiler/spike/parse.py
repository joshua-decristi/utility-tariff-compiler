"""Parse a spike reply into a URDB-shaped program plus citations, or a reason code (a schema check in the spirit of V0).

Reason codes, in the order they are checked:
- the format codes of ``llm/reply.py`` (``empty_output``, ``truncated``, ``no_json_object``, ``json_invalid``,
  ``not_an_object``);
- ``bad_field:<name>``: a known field has the wrong type or shape (numbers must be finite and not booleans);
- ``no_components``: no fixed, minimum, energy or demand component at all.
Anything the parser accepts can still be unscorable later (``canon.NotScorable``: malformed matrices, lossy units,
non-padable tiers); the scorer reason-codes that as ``unscorable:<reason>``.

Unknown top-level fields are dropped. ``citations`` that are not objects are dropped and counted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from tariff_compiler.llm.reply import json_object

STRUCTURES = ("energyratestructure", "demandratestructure", "flatdemandstructure")
MATRICES = ("energyweekdayschedule", "energyweekendschedule", "demandweekdayschedule", "demandweekendschedule")
SCALARS = ("fixedchargefirstmeter", "mincharge")
UNITS = ("fixedchargeunits", "minchargeunits")
TIER_KEYS = ("rate", "max")


@dataclass
class Parsed:
    reason: str  # "ok" or a reason code
    program: dict[str, Any] | None = None
    citations: list[dict[str, Any]] = field(default_factory=list)
    dropped_citations: int = 0

    @property
    def ok(self) -> bool:
        return self.reason == "ok"


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _check_structure(name: str, v: Any) -> str | None:
    if not isinstance(v, list) or not v:
        return f"bad_field:{name}"
    for period in v:
        if not isinstance(period, list) or not period:
            return f"bad_field:{name}"
        for tier in period:
            if not isinstance(tier, dict) or not _num(tier.get("rate")):
                return f"bad_field:{name}"
            if "max" in tier and tier["max"] is not None and not _num(tier["max"]):
                return f"bad_field:{name}"
    return None


def parse(content: str | None, finish_reason: str | None = None) -> Parsed:
    obj = json_object(content, finish_reason)
    if isinstance(obj, str):
        return Parsed(obj)

    prog: dict[str, Any] = {}
    for k in SCALARS:
        if k in obj and obj[k] is not None:
            if not _num(obj[k]):
                return Parsed(f"bad_field:{k}")
            prog[k] = obj[k]
    for k in UNITS + ("name",):
        if k in obj and obj[k] is not None:
            if not isinstance(obj[k], str):
                return Parsed(f"bad_field:{k}")
            prog[k] = obj[k]
    for k in STRUCTURES:
        if k in obj and obj[k] is not None:
            if err := _check_structure(k, obj[k]):
                return Parsed(err)
            prog[k] = [[{t: tier[t] for t in TIER_KEYS if t in tier and tier[t] is not None} for tier in p] for p in obj[k]]
    for k in MATRICES:
        if k in obj and obj[k] is not None:
            if not isinstance(obj[k], list):
                return Parsed(f"bad_field:{k}")
            prog[k] = obj[k]  # shape and indexes are checked by canonicalize (unscorable:malformed)
    if "flatdemandmonths" in obj and obj["flatdemandmonths"] is not None:
        if not isinstance(obj["flatdemandmonths"], list):
            return Parsed("bad_field:flatdemandmonths")
        prog["flatdemandmonths"] = obj["flatdemandmonths"]
    if not any(k in prog for k in SCALARS + STRUCTURES):
        return Parsed("no_components")

    raw = obj.get("citations", [])
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        return Parsed("bad_field:citations")
    cits = [c for c in raw if isinstance(c, dict)]
    return Parsed("ok", prog, cits, len(raw) - len(cits))


def scored_numbers(program: dict[str, Any]) -> list[tuple[str, float]]:
    """(JSON Pointer, value) of every number the prompt asks a citation for: each rate and max, the fixed and
    minimum charges."""
    out: list[tuple[str, float]] = [(f"/{k}", float(program[k])) for k in SCALARS if k in program]
    for k in STRUCTURES:
        for p, period in enumerate(program.get(k) or []):
            for t, tier in enumerate(period):
                out += [(f"/{k}/{p}/{t}/{f}", float(tier[f])) for f in TIER_KEYS if f in tier]
    return out
