"""``mutate.classify`` rows name the mutant they score: its operator, its name and its class, scorable or not."""

from __future__ import annotations

from tariff_compiler.ir import mutate as mu
from tariff_compiler.ir.model import Constant, PeriodRule, PeriodTiers, RateProgram, Season, Tier


def _program(price: float, unit: str = "$/kWh") -> RateProgram:
    return RateProgram(seasons=[Season(name="all", months=list(range(1, 13)))],
                       periods=[PeriodRule(period="e", season="all", daytypes=["weekday", "weekend"], hours=[0, 24])],
                       energy=[PeriodTiers(period="e", tiers=[Tier(prices=[Constant(value=0.10, unit="$/kWh"),
                                                                           Constant(value=price, unit=unit)])])])


def test_every_row_carries_its_mutants_op_name_and_class() -> None:
    gt = _program(0.0)
    scored = mu.Mutant("scale", "scale:invented", mu.BREAKING, _program(0.10))  # 0.10 -> 0.20 $/kWh: material
    unscorable = mu.Mutant("constant_swap", "constant_swap:invented", mu.PRESERVING, _program(1.0, "¢/kWh"))
    rows = mu.classify(gt, [scored, unscorable])
    assert [(r["op"], r["name"], r["klass"], r["status"]) for r in rows] == [
        ("scale", "scale:invented", mu.BREAKING, "material"),
        ("constant_swap", "constant_swap:invented", mu.PRESERVING, "unscorable:mixed_units"),
    ]
    assert rows[0].get("max_rel_change") == 0.5  # |0.10 - 0.20| / max(0.10, 0.20), the contract's relative change
    assert "max_rel_change" not in rows[1]
