"""The energy specification a model writes for one schedule, and the reply parser.

The spec states the document's own structure by reference, with evidence: seasons (months or printed dates), time-of-use
periods (explicit hours, or "the rest of the day"), tiers as printed, one rate per printed energy price linked to its
conditions by id, and the provisions, references and open questions the program cannot hold. It does not mirror
``RateProgram``: code resolves it to energy cells.

``parse_spec`` gives a reason code: a format code of ``llm/reply.py``, ``v0_invalid`` (the object fails this schema;
``v0_errors`` lists ``"<location>: <error type>"``, never an input value) or ``ok``. A top-level ``meta`` key is
dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, model_validator

from tariff_compiler.compiler.parse import MAX_V0_ERRORS
from tariff_compiler.llm.reply import FormatReason, json_object

Id = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]{1,32}$")]
Ids = list[Id]
Page = Annotated[int, Field(ge=1, strict=True)]
Number = Annotated[float, Field(strict=True)]  # a JSON number: ints are accepted, strings and booleans are not
Month = Annotated[int, Field(ge=1, le=12, strict=True)]
DayType = Literal["weekday", "weekend", "holiday"]
ChargeClass = Literal["base", "rider", "adjustment", "supply", "unknown"]
TierBasis = Literal["month", "day", "per_kw", "other"]


def _not_empty(v: tuple[int, int]) -> tuple[int, int]:
    if v[0] == v[1]:
        raise ValueError("an interval's start and end differ")
    return v


# [start, end) on a 24 h clock, as ``ir.model.PeriodRule`` hours; start > end wraps past midnight; [0, 24] is the day
Start = Annotated[int, Field(ge=0, le=23, strict=True)]
End = Annotated[int, Field(ge=1, le=24, strict=True)]
Interval = Annotated[tuple[Start, End], AfterValidator(_not_empty)]

MAX_LIST_IDS = 100
MONTH_DAYS = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)  # a printed date is accepted if some year has it


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Evidence(_Strict):
    page: Page
    quote: str = Field(max_length=400)


class Schedule(_Strict):
    name: str = Field(max_length=120)
    first_page: Page
    last_page: Page
    evidence: Evidence


class Day(_Strict):
    month: Month
    day: Annotated[int, Field(ge=1, le=31, strict=True)]

    @model_validator(mode="after")
    def _in_month(self) -> Day:
        if self.day > MONTH_DAYS[self.month - 1]:
            raise ValueError("day is past the end of its month")
        return self


class Dates(_Strict):
    start: Day
    end: Day


class Season(_Strict):
    id: Id
    months: list[Month] | None = Field(default=None, min_length=1, max_length=12)
    dates: Dates | None = None
    evidence: Evidence

    @model_validator(mode="after")
    def _one_form(self) -> Season:
        if (self.months is None) == (self.dates is None):
            raise ValueError("a season has exactly one of months or dates")
        return self


class Period(_Strict):
    id: Id
    seasons: Ids = Field(default_factory=list, max_length=12)
    daytypes: list[DayType] = Field(min_length=1, max_length=3)
    hours: list[Interval] | None = Field(default=None, min_length=1, max_length=6)
    rest_of_day: bool = False
    evidence: Evidence

    @model_validator(mode="after")
    def _one_form(self) -> Period:
        if (self.hours is not None) == self.rest_of_day:
            raise ValueError("a period has exactly one of hours or rest_of_day")
        return self


class Tier(_Strict):
    id: Id
    order: Annotated[int, Field(ge=1, strict=True)]
    to_kwh: Number | None = None
    size_kwh: Number | None = None
    seasons: Ids = Field(default_factory=list, max_length=12)
    basis: TierBasis
    evidence: Evidence

    @model_validator(mode="after")
    def _one_bound(self) -> Tier:
        if self.to_kwh is not None and self.size_kwh is not None:
            raise ValueError("a tier has at most one of to_kwh or size_kwh")
        return self


class Rate(_Strict):
    id: Id
    value: Annotated[float, Field(ge=0, strict=True)]
    unit: Literal["$/kWh", "¢/kWh"]
    charge_class: ChargeClass
    seasons: Ids = Field(default_factory=list, max_length=12)
    period: Id | None = None
    tier: Id | None = None
    label: str = Field(default="", max_length=80)
    evidence: Evidence


class Exception_(_Strict):
    id: Id
    text: str = Field(max_length=300)
    rates: Ids = Field(default_factory=list, max_length=MAX_LIST_IDS)
    evidence: Evidence


class CrossReference(_Strict):
    id: Id
    target: str = Field(max_length=120)
    page: Annotated[int, Field(strict=True)] | None = None
    rates: Ids = Field(default_factory=list, max_length=MAX_LIST_IDS)
    evidence: Evidence


class Ambiguity(_Strict):
    id: Id
    question: str = Field(max_length=300)
    readings: list[Annotated[str, Field(max_length=200)]] = Field(min_length=2, max_length=4)
    rates: Ids = Field(default_factory=list, max_length=MAX_LIST_IDS)
    evidence: Evidence | None = None


class EnergySpec(_Strict):
    schedule: Schedule
    seasons: list[Season] = Field(default_factory=list, max_length=12)
    periods: list[Period] = Field(default_factory=list, max_length=48)
    tiers: list[Tier] = Field(default_factory=list, max_length=20)
    rates: list[Rate] = Field(default_factory=list, max_length=100)
    exceptions: list[Exception_] = Field(default_factory=list, max_length=20)
    cross_references: list[CrossReference] = Field(default_factory=list, max_length=20)
    ambiguities: list[Ambiguity] = Field(default_factory=list, max_length=20)


type SpecReason = Literal["ok", "v0_invalid"] | FormatReason


@dataclass(frozen=True)
class SpecReading:
    reason: SpecReason
    spec: EnergySpec | None = None
    v0_errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.reason == "ok"


def _loc(err: Any) -> str:
    return "/" + "/".join(str(x) for x in err.get("loc", ()))


def parse_spec(content: str | None, finish_reason: str | None = None) -> SpecReading:
    obj = json_object(content, finish_reason)
    if isinstance(obj, str):
        return SpecReading(obj)
    obj.pop("meta", None)
    try:
        spec = EnergySpec.model_validate(obj)
    except ValidationError as e:
        errs = [f"{_loc(err)}: {err['type']}" for err in e.errors(include_input=False, include_url=False)]
        return SpecReading("v0_invalid", v0_errors=errs[:MAX_V0_ERRORS])
    return SpecReading("ok", spec)


def base_rates(spec: EnergySpec) -> list[Rate]:
    """The rates that price a cell: those of class ``base``, in list order."""
    return [r for r in spec.rates if r.charge_class == "base"]
