"""``RateProgram`` IR v0 (ADR-001): the URDB-expressible subset, typed, with provenance on every number.

Shape (JSON field names as the compiler emits them):

* ``seasons``: ``[{name, months: [1..12], provenance}]``;
* ``periods``: period RULES ``[{period, season, daytypes: ["weekday"|"weekend"], hours: [start, end], provenance}]``.
  ``hours`` is the half-open clock interval ``[start, end)``; ``start > end`` wraps past midnight (``[21, 7]`` is
  21:00-07:00) and ``[0, 24]`` is the whole day. A period may have several rules. ``expand.py`` turns the rules into
  the 12x24 weekday/weekend matrices deterministically;
* ``energy`` and ``demand_tou``: ``[{period, tiers}]``, each component's own set of period names (they may share
  names). Each component's periods must cover every (daytype, month, hour) cell exactly once (V1);
* ``demand_flat``: ``[{seasons: [names], tiers}]``, the demand charge that does not depend on the hour; a season in
  no entry has no flat demand charge;
* ``fixed_charges`` / ``minimum_charges``: lists of ``Constant`` (several lines, e.g. a base charge and a rider);
* a tier is ``{max: Constant | null, prices: [Constant]}``: ``max`` is the cumulative upper bound (kWh or kW per
  month), null on the last tier; ``prices`` are summed over ``charge_class == "base"`` by P (only base charges are
  scored);
* every number is a ``Constant(value, unit, charge_class, provenance)``; ``provenance`` is ``{spans: [{page, quote,
  char_start?, char_end?}], op: identity | sum | unit_conversion, source?}``;
* ``assumptions`` (recorded, never adjudicated) and ``unsupported`` (features IR v0 cannot hold).

V0 (the schema check) is ``RateProgram.model_validate``: unknown fields are refused, numbers must be finite JSON numbers
(no strings, booleans, NaN or infinity) and every list has a size cap. Everything semantic (seasons partition the
year, one period per cell, monotone tiers, non-negative values, units that fit their field) is V1
(``verify/v1.py``), so a V0-valid program can still be impossible.
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tariff_compiler import paths
from tariff_compiler.engine.canon import _FIXED_UNITS, _MIN_UNITS

IR_VERSION = "0.1"
SCHEMA_PATH = paths.ROOT / "docs" / "ir" / "rate-program-v0.schema.json"

Unit = Literal["$/kWh", "¢/kWh", "$/kW", "¢/kW", "kWh", "kW",
               "$/month", "$/day", "$/year", "¢/month", "¢/day", "¢/year"]
ChargeClass = Literal["base", "adjustment", "rider", "supply", "unknown"]
Op = Literal["identity", "sum", "unit_conversion"]
DayType = Literal["weekday", "weekend"]
ComponentKind = Literal["energy", "demand"]  # what a tier counts: kWh (energy) or kW (TOU and flat demand)
Name = Annotated[str, Field(min_length=1, max_length=64)]
Number = Annotated[float, Field(strict=True)]  # a JSON number: ints are accepted, strings and booleans are not

# size and cardinality caps (V0)
MAX_QUOTE = 400
MAX_SPANS = 5
MAX_PRICES = 5
MAX_TIERS = 20
MAX_COMPONENT_PERIODS = 48  # URDB working records reach 35
MAX_RULES = 1152  # 12 months x 24 hours x 2 daytypes x 2 components: one rule per cell at most
MAX_LINES = 10
MAX_NOTES = 50


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Span(_Strict):
    page: int = Field(ge=1, le=10_000, strict=True)
    quote: str = Field(max_length=MAX_QUOTE)
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)


class Provenance(_Strict):
    spans: list[Span] = Field(default_factory=list, max_length=MAX_SPANS)
    op: Op = "identity"
    source: str | None = Field(default=None, max_length=200)  # e.g. "urdb:<label>#/energyratestructure/0/1/rate"


class Constant(_Strict):
    value: Number
    unit: Unit
    charge_class: ChargeClass = "base"
    provenance: Provenance = Field(default_factory=Provenance)


class Season(_Strict):
    name: Name
    months: list[Annotated[int, Field(ge=1, le=12, strict=True)]] = Field(min_length=1, max_length=12)
    provenance: Provenance = Field(default_factory=Provenance)


class PeriodRule(_Strict):
    period: Name
    season: Name
    daytypes: list[DayType] = Field(min_length=1, max_length=2)
    hours: list[Annotated[int, Field(ge=0, le=24, strict=True)]] = Field(min_length=2, max_length=2)
    provenance: Provenance = Field(default_factory=Provenance)

    @model_validator(mode="after")
    def _interval(self) -> PeriodRule:
        start, end = self.hours
        if start == 24 or end == 0 or start == end:
            raise ValueError("hours must be [start, end) with 0 <= start <= 23, 1 <= end <= 24 and start != end")
        return self


class Tier(_Strict):
    max: Constant | None = None
    prices: list[Constant] = Field(min_length=1, max_length=MAX_PRICES)


class PeriodTiers(_Strict):
    period: Name
    tiers: list[Tier] = Field(min_length=1, max_length=MAX_TIERS)


class FlatDemand(_Strict):
    seasons: list[Name] = Field(max_length=12)
    tiers: list[Tier] = Field(min_length=1, max_length=MAX_TIERS)


class AssumptionFlag(_Strict):
    code: Name
    note: str = Field(default="", max_length=500)


class FeatureNote(_Strict):
    kind: Name
    quote: str = Field(default="", max_length=MAX_QUOTE)


class Meta(_Strict):
    utility_eia_id: int | None = None
    schedule_code: str = ""
    variant_keys: dict[str, str] = Field(default_factory=dict)
    sector: str | None = None
    doc_sha256: str | None = None


class RateProgram(_Strict):
    ir_version: Literal["0.1"] = IR_VERSION
    meta: Meta | None = None
    seasons: list[Season] = Field(default_factory=list, max_length=12)
    periods: list[PeriodRule] = Field(default_factory=list, max_length=MAX_RULES)
    fixed_charges: list[Constant] = Field(default_factory=list, max_length=MAX_LINES)
    minimum_charges: list[Constant] = Field(default_factory=list, max_length=MAX_LINES)
    energy: list[PeriodTiers] = Field(default_factory=list, max_length=MAX_COMPONENT_PERIODS)
    demand_tou: list[PeriodTiers] = Field(default_factory=list, max_length=MAX_COMPONENT_PERIODS)
    demand_flat: list[FlatDemand] = Field(default_factory=list, max_length=12)
    assumptions: list[AssumptionFlag] = Field(default_factory=list, max_length=MAX_NOTES)
    unsupported: list[FeatureNote] = Field(default_factory=list, max_length=MAX_NOTES)

    @model_validator(mode="after")
    def _has_component(self) -> RateProgram:
        if not (self.fixed_charges or self.minimum_charges or self.energy or self.demand_tou or self.demand_flat):
            raise ValueError("no components: a program needs a fixed, minimum, energy or demand charge")
        return self


# The units a tier may state, by component kind: its prices (dollars first, the unit URDB states) and its max.
PRICE_UNITS: dict[ComponentKind, tuple[Unit, ...]] = {"energy": ("$/kWh", "¢/kWh"), "demand": ("$/kW", "¢/kW")}
MAX_UNIT: dict[ComponentKind, Unit] = {"energy": "kWh", "demand": "kW"}

# The field kind of a number, as ``constants`` gives it: a price (or a fixed or minimum charge), or a tier's max.
FieldKind = Literal["fixed", "minimum", "energy_price", "energy_max", "demand_price", "demand_max", "flat_price",
                    "flat_max"]
PRICE_KINDS: tuple[FieldKind, ...] = ("energy_price", "demand_price", "flat_price", "fixed", "minimum")
MAX_KINDS: tuple[FieldKind, ...] = ("energy_max", "demand_max", "flat_max")
# The units a number of each field kind may state (V1 ``invalid_unit``): a tier's by its component kind, the fixed and
# minimum charges' from the canonicalization lists (engine/canon.py), not a copy.
FIXED_UNITS = tuple(_FIXED_UNITS)
MIN_UNITS = tuple(_MIN_UNITS)
FIELD_UNITS: dict[FieldKind, tuple[str, ...]] = {
    "energy_price": PRICE_UNITS["energy"], "energy_max": (MAX_UNIT["energy"],),
    "demand_price": PRICE_UNITS["demand"], "demand_max": (MAX_UNIT["demand"],),
    "flat_price": PRICE_UNITS["demand"], "flat_max": (MAX_UNIT["demand"],),
    "fixed": FIXED_UNITS, "minimum": MIN_UNITS,
}
# each tiered component's field, with the kinds of its tiers' max and prices
_TIERED: tuple[tuple[str, FieldKind, FieldKind], ...] = (("energy", "energy_max", "energy_price"),
                                                         ("demand_tou", "demand_max", "demand_price"),
                                                         ("demand_flat", "flat_max", "flat_price"))


def constants(program: RateProgram) -> list[tuple[str, FieldKind, Constant]]:
    """(JSON Pointer, field kind, constant) for every number, in document order."""
    out: list[tuple[str, FieldKind, Constant]] = []
    out += [(f"/fixed_charges/{i}", "fixed", c) for i, c in enumerate(program.fixed_charges)]
    out += [(f"/minimum_charges/{i}", "minimum", c) for i, c in enumerate(program.minimum_charges)]
    for key, max_kind, price_kind in _TIERED:
        for p, part in enumerate(getattr(program, key)):
            for t, tier in enumerate(part.tiers):
                if tier.max is not None:
                    out.append((f"/{key}/{p}/tiers/{t}/max", max_kind, tier.max))
                out += [(f"/{key}/{p}/tiers/{t}/prices/{i}", price_kind, c) for i, c in enumerate(tier.prices)]
    return out


def json_schema() -> dict[str, Any]:
    return RateProgram.model_json_schema()


def schema_text() -> str:
    return json.dumps(json_schema(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
