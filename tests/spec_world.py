"""An invented three-page document and spec S quoted from it, shared by the energy spec checks and composition."""

from __future__ import annotations

PAGES = [
    "Schedule R Residential Service\n"
    "Summer season: June through September\n"
    "Winter season: October through May\n"
    "On-peak hours 1:00 p.m. to 7:00 p.m. on weekdays\n"
    "Off-peak hours: all other hours\n"
    "Summer on-peak energy 0.12 per kWh\n"
    "Summer off-peak energy 8.5¢ per kWh\n"
    "Winter energy 0.07 per kWh\n"
    "Off-peak credit 8.5¢ per month",
    "First 500 kWh per month\n"
    "All additional energy\n"
    "Evening 9:00 p.m. to midnight",
    "Rider A adjustment 0.004 per kWh\n"
    "Winter: November through February\n"
    "Late energy 0.05 per kWh",
]


def ev(page, quote):
    return {"page": page, "quote": quote}


def rate(rid, value, quote, page=1, **fields):
    return {"id": rid, "value": value, "unit": "$/kWh", "charge_class": "base", "seasons": [], "period": None,
            "tier": None, "evidence": ev(page, quote), **fields}


def spec_s() -> dict:
    """Spec S of the translator's tests, each item quoted from ``PAGES``; it passes every check."""
    return {"schedule": {"name": "Schedule R", "first_page": 1, "last_page": 2,
                         "evidence": ev(1, "Schedule R Residential Service")},
            "seasons": [{"id": "su", "months": [6, 7, 8, 9], "evidence": ev(1, "June through September")},
                        {"id": "wi", "months": [1, 2, 3, 4, 5, 10, 11, 12], "evidence": ev(1, "October through May")}],
            "periods": [{"id": "on", "seasons": ["su"], "daytypes": ["weekday"], "hours": [[13, 19]],
                         "evidence": ev(1, "1:00 p.m. to 7:00 p.m.")},
                        {"id": "off", "seasons": ["su"], "daytypes": ["weekday", "weekend"], "rest_of_day": True,
                         "evidence": ev(1, "Off-peak hours: all other hours")}],
            "rates": [rate("r1", 0.12, "Summer on-peak energy 0.12 per kWh", seasons=["su"], period="on"),
                      rate("r2", 8.5, "Summer off-peak energy 8.5¢ per kWh", unit="¢/kWh", seasons=["su"],
                           period="off"),
                      rate("r3", 0.07, "Winter energy 0.07 per kWh", seasons=["wi"]),
                      rate("r4", 0.004, "Rider A adjustment 0.004 per kWh", page=3, charge_class="rider")]}
