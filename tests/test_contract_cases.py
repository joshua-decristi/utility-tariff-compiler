"""Checks on the pure parts of the pinned scoring contract ``engine/contract.py``, for mutants an earlier suite let
through.

Expected values follow the contract's pinned rules, worked by hand on invented canonical programs:
* materiality: the largest relative price change max|a-b|/max(|a|,|b|) (0 when both prices are 0) over every
  month-hour cell of the energy and demand-TOU surfaces and every month of flat demand, priced at one level inside each
  tier band of either program and one level above the last breakpoint; a part present in one program only is a change
  of 1; material iff that change >= 4% or the fixed or minimum charge moves by >= $0.50 a month;
* applicability scaling: a profile above a listed peak-kW or monthly-kWh maximum is scaled to 90% of it, below a listed
  minimum to 110% of it, in that order (kW max, kW min, kWh max, kWh min), each on the already-scaled profile;
* the breakpoints of a program are its energy tier maxima below INF/10; the sides of an hour boundary h are h-1 and h;
  a missing gap takes the first ladder rung, uncapped; a sector panel is every profile of that sector in the manifest.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from tariff_compiler.engine import contract as ct
from tariff_compiler.engine import panels
from tariff_compiler.engine.canon import INF

ZERO = [[0] * 24 for _ in range(12)]


def prog(energy=None, demand_tou=None, demand_flat=None, fixed=10.0, minimum=0.0) -> dict:
    return {
        "fixed_monthly": fixed,
        "min_monthly": minimum,
        "energy": energy,
        "demand_tou": demand_tou,
        "demand_flat": demand_flat,
    }


def surface(*periods, weekday=ZERO, weekend=ZERO) -> dict:
    return {"tiers": [list(p) for p in periods], "weekday": weekday, "weekend": weekend}


def flat(*periods, months=None) -> dict:
    return {"tiers": [list(p) for p in periods], "months": months or [0] * 12}


@pytest.mark.parametrize(
    ("a", "b", "rel"),
    [
        (prog(), prog(), 0.0),
        (prog(demand_flat=flat([(INF, 5.0)])), prog(), 1.0),  # present in one program only
        (prog(energy=surface([(INF, 0.1)])), prog(), 1.0),
        (prog(energy=surface([(INF, 0.0)])), prog(energy=surface([(INF, 0.0)])), 0.0),  # both prices 0
        (prog(demand_flat=flat([(100, 4.0), (INF, 5.0)])), prog(demand_flat=flat([(100, 4.0), (INF, 5.5)])), 0.5 / 5.5),
        # only December's period differs
        (
            prog(demand_flat=flat([(INF, 5.0)], [(INF, 6.0)], months=[0] * 12)),
            prog(demand_flat=flat([(INF, 5.0)], [(INF, 6.0)], months=[0] * 11 + [1])),
            1 / 6,
        ),
        # the band below the first breakpoint (0.5) is priced too
        (prog(energy=surface([(0.5, 1.0), (INF, 2.0)])), prog(energy=surface([(0.5, 3.0), (INF, 2.0)])), 2 / 3),
        # and the band above the last one, also when it is a finite maximum (the last tier's price continues)
        (prog(energy=surface([(100, 1.0), (INF, 2.0)])), prog(energy=surface([(100, 1.0), (INF, 3.0)])), 1 / 3),
        (
            prog(energy=surface([(100, 1.0), (200, 2.0), (300, 3.0)])),
            prog(energy=surface([(100, 1.0), (200, 2.0), (300, 3.0), (INF, 2.0)])),
            1 / 3,
        ),
        # breakpoints of either program define the bands
        (prog(energy=surface([(100, 1.0), (INF, 2.0)])), prog(energy=surface([(INF, 1.0)])), 0.5),
        (prog(energy=surface([(INF, 1.0)])), prog(energy=surface([(100, 1.0), (INF, 2.0)])), 0.5),
        (prog(demand_tou=surface([(INF, 8.0)])), prog(demand_tou=surface([(INF, 10.0)])), 0.2),
        # an hour of one month in another period
        (
            prog(energy=surface([(INF, 1.0)], [(INF, 2.0)])),
            prog(energy=surface([(INF, 1.0)], [(INF, 2.0)], weekend=[[0] * 23 + [1]] + ZERO[1:])),
            0.5,
        ),
        # flat demand: breakpoints of either program define the bands too
    (prog(demand_flat=flat([(100, 1.0), (INF, 2.0)])), prog(demand_flat=flat([(INF, 1.0)])), 0.5),
    (prog(demand_flat=flat([(INF, 1.0)])), prog(demand_flat=flat([(100, 1.0), (INF, 2.0)])), 0.5),
],
)
def test_is_material_measures_the_largest_relative_price_change(a, b, rel):
    material, got = ct.is_material(a, b)
    assert got == pytest.approx(rel) and material is (rel >= 0.04)


def test_is_material_thresholds_are_inclusive():
    a = prog(demand_flat=flat([(INF, 25.0)]))
    assert ct.is_material(a, prog(demand_flat=flat([(INF, 24.0)]))) == (True, 0.04)  # exactly 4%
    assert ct.is_material(prog(fixed=10.0), prog(fixed=10.5))[0] is True  # exactly $0.50
    assert ct.is_material(prog(minimum=1.0), prog(minimum=1.49))[0] is False


@pytest.mark.parametrize(
    ("record", "scale"),
    [
        ({}, 1.0),
        ({"peakkwcapacitymax": 2.0}, 1.0),  # at the maximum: unchanged
        ({"peakkwcapacitymax": 1.0}, 0.45),  # 0.9 * 1.0 / 2
        ({"peakkwcapacitymax": 1.0, "peakkwcapacitymin": 0.92}, 0.506),  # 0.9 < 0.92 -> 1.1 * 0.92 / 2
        ({"peakkwcapacitymin": 2.0}, 1.0),
        ({"peakkwhusagemax": 1488}, 1.0),  # January: 31 * 24 * 2 = 1488 kWh
        ({"peakkwhusagemax": 744}, 0.45),  # 0.9 * 744 / 1488
        ({"peakkwcapacitymax": 1.0, "peakkwhusagemax": 1000}, 0.45),  # 669.6 kWh after the kW scaling: under
        ({"peakkwhusagemin": 1488}, 1.0),
        ({"peakkwhusagemin": 2976}, 2.2),  # 1.1 * 2976 / 1488
        ({"peakkwcapacitymax": 1.0, "peakkwhusagemin": 800}, 1.1 * 800 / 1488),
    ],
)
def test_applicability_scale_moves_the_profile_into_the_listed_ranges(record, scale):
    assert ct.applicability_scale(np.full(8760, 2.0), record) == pytest.approx(scale)


def test_breakpoints_boundary_sides_and_rung():
    canon = prog(energy=surface([(100.0, 1.0), (INF / 10.5, 2.0), (INF / 10, 3.0), (INF, 4.0)]))
    assert ct.breakpoints(canon) == {100.0, INF / 10.5} and ct.breakpoints(prog()) == set()
    wd = [[0] * 14 + [1] * 10 for _ in range(12)]  # boundaries at 14 and at 0 (the day wraps)
    canon = prog(energy=surface([(INF, 1.0)], [(INF, 2.0)], weekday=wd))
    assert ct.boundary_sides(canon) == {("weekday", 13), ("weekday", 14), ("weekday", 23), ("weekday", 0)}
    assert ct.rung(None) == (5, False)


def test_panel_from_dir_loads_every_profile_of_the_sector(tmp_path, monkeypatch):
    manifest = tmp_path / "panels.json"
    manifest.write_text(
        json.dumps(
            {
                "profiles": [
                    {"id": "r1", "sector": "Residential"},
                    {"id": "c1", "sector": "Commercial"},
                    {"id": "r2", "sector": "Residential"},
                ]
            }
        )
    )
    for i, pid in enumerate(("r1", "c1", "r2")):
        np.save(tmp_path / f"{pid}.npy", np.full(4, float(i)))
    monkeypatch.setattr(panels, "PANEL_MANIFEST", manifest)
    got = ct.panel_from_dir("Residential", tmp_path)
    assert [(p.id, p.path, p.kwh.tolist()) for p in got] == [
        ("r1", str(tmp_path / "r1.npy"), [0.0] * 4),
        ("r2", str(tmp_path / "r2.npy"), [2.0] * 4),
    ]
