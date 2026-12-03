"""A candidate program printed as a plain rate sheet, for the critic: the program's seasons, its periods by hours, its
prices with their units and tiers, and its fixed and minimum charges, in the program's own order and its own numbers.
No JSON, no quotes, no assumption notes: the critic compares what the program charges with the document, not how the
program cites it.

Deterministic: one program gives one text. Numbers are printed as the program holds them (a whole number without a
decimal point, any other in its shortest exact spelling), so the sheet never rounds a price the document prints in
full. A charge whose class is not ``base`` is marked with its class (only base charges are billed).
"""

from __future__ import annotations

from collections.abc import Sequence

from tariff_compiler.ir.model import Constant, FlatDemand, PeriodRule, PeriodTiers, RateProgram, Tier

MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
DAYTYPES = {("weekday",): "weekdays", ("weekend",): "weekends", ("weekday", "weekend"): "every day"}


def _num(value: float) -> str:
    """A whole number without a decimal point; any other as its shortest exact spelling (never rounded)."""
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def _const(c: Constant) -> str:
    """The value and its unit; a charge that is not a base charge says its class."""
    return f"{_num(c.value)} {c.unit}" + ("" if c.charge_class == "base" else f" ({c.charge_class})")


def _hours(hours: Sequence[int]) -> str:
    start, end = hours
    if (start, end) == (0, 24):
        return "all day"
    text = f"{start:02d}:00 to {end:02d}:00"
    return text + " (past midnight)" if start > end else text


def _rule(r: PeriodRule) -> str:
    days = DAYTYPES.get(tuple(sorted(set(r.daytypes))), ", ".join(r.daytypes))
    return f"- {r.period}: {r.season}, {days}, {_hours(r.hours)}"


def _tiers(tiers: Sequence[Tier], unit: str) -> list[str]:
    """One line per tier: a single untiered price on one line; tiers by their range in ``unit`` (kWh or kW)."""
    if len(tiers) == 1 and tiers[0].max is None:
        return [" + ".join(_const(c) for c in tiers[0].prices)]
    out, low = [], None
    for t in tiers:
        price = " + ".join(_const(c) for c in t.prices)
        if t.max is None:
            span = f"over {low} {unit}" if low is not None else "all usage"
        elif low is None:
            span = f"up to {_num(t.max.value)} {unit}"
        else:
            span = f"{low} to {_num(t.max.value)} {unit}"
        out.append(f"{span}: {price}")
        low = None if t.max is None else _num(t.max.value)
    return out


def _component(title: str, parts: Sequence[PeriodTiers], unit: str) -> list[str]:
    lines = [title]
    for p in parts:
        tiers = _tiers(p.tiers, unit)
        if len(tiers) == 1:
            lines.append(f"- {p.period}: {tiers[0]}")
        else:
            lines += [f"- {p.period}:"] + [f"  - {t}" for t in tiers]
    return lines


def _flat(parts: Sequence[FlatDemand]) -> list[str]:
    lines = ["Demand charges, not by time of day"]
    for p in parts:
        name = ", ".join(p.seasons) if p.seasons else "no season"
        tiers = _tiers(p.tiers, "kW")
        if len(tiers) == 1:
            lines.append(f"- {name}: {tiers[0]}")
        else:
            lines += [f"- {name}:"] + [f"  - {t}" for t in tiers]
    return lines


def render(program: RateProgram) -> str:
    """The program as a rate sheet: one section per part the program has, in a fixed order."""
    sections: list[list[str]] = []
    if program.seasons:
        sections.append(["Seasons"] + [f"- {s.name}: {', '.join(MONTHS[m - 1] for m in s.months)}"
                                       for s in program.seasons])
    if program.periods:
        sections.append(["Periods"] + [_rule(r) for r in program.periods])
    if program.energy:
        sections.append(_component("Energy charges", program.energy, "kWh"))
    if program.demand_tou:
        sections.append(_component("Demand charges by time of day", program.demand_tou, "kW"))
    if program.demand_flat:
        sections.append(_flat(program.demand_flat))
    if program.fixed_charges:
        sections.append(["Fixed charges"] + [f"- {_const(c)}" for c in program.fixed_charges])
    if program.minimum_charges:
        sections.append(["Minimum charges"] + [f"- {_const(c)}" for c in program.minimum_charges])
    return "\n\n".join("\n".join(s) for s in sections) + "\n"


def counts(sheet: str) -> dict[str, object]:
    """A sheet's shape as numbers only: its lines, its sections, and the lines under each section's title in sheet
    order. No title is printed, so the shape carries no words at all."""
    under = [len(block.splitlines()) - 1 for block in sheet.strip("\n").split("\n\n")]
    return {"lines": len(sheet.splitlines()), "sections": len(under), "lines_per_section": under}
