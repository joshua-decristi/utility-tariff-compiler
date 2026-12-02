"""Projection P + unit canonicalization + tier-count padding in URDB-JSON space.

Both sides of every comparison (GT record and candidate) pass through exactly this code.

* Base convention: only ``rate`` is scored; ``adj`` (riders/adjustments) and ``sell`` are dropped.
* Unit canonicalization: per-day -> per-month at 365/12, per-year -> per-month at 1/12 (fixed
  charge only), cents -> dollars. Candidates may express cents via ``fixedchargeunits`` /
  ``minchargeunits`` like ``"¢/month"`` or a tier entry ``"currency": "¢"``.
* Anything else (hours-use or daily kWh tiers, kVA/hp demand, ratchets, coincident demand,
  reactive power, annual minimums) is *lossy*: reported by ``lossy_reasons`` and never scored.
* Padding: tiers are made PySAM-legal without changing any bill: every period gets the same
  tier count (duplicate the last tier), and a period whose tiers all share one price adopts the
  breakpoints of the multi-price periods it shares a month with. If two multi-price periods in
  one month have different breakpoints the record is ``non_padable`` (harmonizing would be a
  semantic choice).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from typing import Any

DAYS_PER_MONTH = 365 / 12
INF = 1e38
_FIXED_UNITS = {"$/month": 1.0, "$/day": DAYS_PER_MONTH, "$/year": 1 / 12,
                "¢/month": 0.01, "¢/day": 0.01 * DAYS_PER_MONTH, "¢/year": 0.01 / 12}
_MIN_UNITS = {"$/month": 1.0, "$/day": DAYS_PER_MONTH, "¢/month": 0.01, "¢/day": 0.01 * DAYS_PER_MONTH}
SCHEDULES = ("energyweekdayschedule", "energyweekendschedule", "demandweekdayschedule", "demandweekendschedule")


class NotScorable(ValueError):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def lossy_reasons(r: dict[str, Any]) -> list[str]:
    """URDB-field lossy detector, used by the benchmark build. The IR importer's drop report must agree with this
    list."""
    out: list[str] = []
    if (r.get("lookbackpercent") or 0) > 0 or (r.get("lookbackrange") or 0) > 0 or any(
        str(r.get(f"lookbackmonth{i}", "")).lower() in ("true", "1") for i in range(12)):
        out.append("ratchet")
    if r.get("coincidentratestructure"):
        out.append("coincident_demand")
    if (r.get("demandreactivepowercharge") or 0) > 0:
        out.append("reactive_power")
    for p in r.get("energyratestructure") or []:
        for t in p:
            if (t.get("unit") or "kWh").lower() != "kwh":
                out.append(f"energy_unit:{t.get('unit')}")
                break
    for key in ("demandratestructure", "flatdemandstructure"):
        for p in r.get(key) or []:
            for t in p:
                if (t.get("unit") or "kW").lower() != "kw":
                    out.append(f"demand_unit:{t.get('unit')}")
                    break
    for key, struct in (("flatdemandunit", "flatdemandstructure"), ("demandrateunit", "demandratestructure")):
        u = r.get(key)
        if r.get(struct) and u and u.lower() != "kw":
            out.append(f"{key}:{u}")
    if (r.get("fixedchargefirstmeter") or 0) and r.get("fixedchargeunits") not in _FIXED_UNITS:
        out.append(f"fixed_unit:{r.get('fixedchargeunits')}")
    if (r.get("mincharge") or 0) and r.get("minchargeunits") not in _MIN_UNITS:
        out.append(f"min_unit:{r.get('minchargeunits')}")
    return sorted(set(out))


def _check_matrix(m: Any, n_periods: int, name: str) -> list[list[int]]:
    if not (isinstance(m, list) and len(m) == 12 and all(isinstance(row, list) and len(row) == 24 for row in m)):
        raise NotScorable("malformed", f"{name} is not 12x24")
    for row in m:
        for v in row:
            if not isinstance(v, int) or not 0 <= v < n_periods:
                raise NotScorable("malformed", f"{name} references period {v} of {n_periods}")
    return [list(row) for row in m]


def _tiers(structure: list[list[dict[str, Any]]], kind: str) -> list[list[tuple[float, float]]]:
    out = []
    for p in structure:
        if not p:
            raise NotScorable("malformed", f"empty {kind} period")
        tiers = []
        for t in p:
            rate = t.get("rate", 0.0) or 0.0
            if t.get("currency") == "¢":
                rate = rate / 100
            mx = t.get("max")
            tiers.append((float(mx) if mx is not None else INF, float(rate)))
        out.append(tiers)
    return out


def canonicalize(r: dict[str, Any]) -> dict[str, Any]:
    """URDB v8 JSON (or a candidate in the same shape) -> canonical, padded, PySAM-legal dict.

    The canonical dict is plain JSON (hashable via ``program_hash``) with keys:
    fixed_monthly, min_monthly, energy {tiers, weekday, weekend} | None, demand_tou | None,
    demand_flat | None.
    """
    lossy = lossy_reasons(r)
    if lossy:
        raise NotScorable("lossy", ",".join(lossy))
    fixed = float(r.get("fixedchargefirstmeter") or 0.0) * _FIXED_UNITS.get(r.get("fixedchargeunits") or "$/month", 1.0)
    mn = float(r.get("mincharge") or 0.0) * _MIN_UNITS.get(r.get("minchargeunits") or "$/month", 1.0)
    out: dict[str, Any] = {"fixed_monthly": fixed, "min_monthly": mn, "energy": None, "demand_tou": None, "demand_flat": None}

    if r.get("energyratestructure"):
        tiers = _tiers(r["energyratestructure"], "energy")
        wd = _check_matrix(r.get("energyweekdayschedule"), len(tiers), "energyweekdayschedule")
        we = _check_matrix(r.get("energyweekendschedule", wd), len(tiers), "energyweekendschedule")
        out["energy"] = {"tiers": _pad(tiers, wd, we, "energy"), "weekday": wd, "weekend": we}
    if r.get("demandratestructure"):
        tiers = _tiers(r["demandratestructure"], "demand")
        wd = _check_matrix(r.get("demandweekdayschedule"), len(tiers), "demandweekdayschedule")
        we = _check_matrix(r.get("demandweekendschedule", wd), len(tiers), "demandweekendschedule")
        out["demand_tou"] = {"tiers": _pad(tiers, wd, we, "demand"), "weekday": wd, "weekend": we}
    if r.get("flatdemandstructure"):
        tiers = _tiers(r["flatdemandstructure"], "flat demand")
        months = r.get("flatdemandmonths") or [0] * 12
        if len(months) != 12 or any(not isinstance(m, int) or not 0 <= m < len(tiers) for m in months):
            raise NotScorable("malformed", "flatdemandmonths")
        out["demand_flat"] = {"tiers": tiers, "months": list(months)}
    return out


def _pad(tiers: list[list[tuple[float, float]]], wd: list[list[int]], we: list[list[int]], kind: str) -> list[list[tuple[float, float]]]:
    n = max(len(t) for t in tiers)
    padded = [t + [t[-1]] * (n - len(t)) for t in tiers]
    uniform = [len({rate for _, rate in t}) == 1 for t in padded]
    maxima = [[mx for mx, _ in t] for t in padded]
    adopt: dict[int, list[float]] = {}
    for m in range(12):
        used = sorted(set(wd[m]) | set(we[m]))
        shared = {tuple(maxima[p]) for p in used if not uniform[p]}
        if len(shared) > 1:
            raise NotScorable("non_padable", f"{kind} tier maxima differ within month {m + 1}")
        if shared:
            target = list(next(iter(shared)))
            for p in used:
                if uniform[p] and maxima[p] != target:
                    if p in adopt and adopt[p] != target:
                        raise NotScorable("non_padable", f"{kind} period {p} shares months with different breakpoints")
                    adopt[p] = target
    for p, target in adopt.items():
        rate = padded[p][0][1]
        padded[p] = [(mx, rate) for mx in target]
    return padded


def hour_boundaries(matrices: Iterable[list[list[int]] | None]) -> set[int]:
    """Hours h (0-23) where some row of some 12x24 schedule changes period: row[h] != row[h - 1].

    The one definition of an hour boundary, shared by the presence check, the TOU mutants and the
    probes. Hour 0 is a boundary when a row's last and first hours differ (the day wraps)."""
    return {h for mat in matrices if mat for row in mat for h in range(24) if row[h] != row[h - 1]}


def program_hash(canon: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(canon, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:24]


def to_pysam_rates(canon: dict[str, Any]) -> dict[str, Any]:
    """Canonical dict -> PySAM ``ElectricityRates`` inputs (1-based periods/tiers, net metering off-path)."""
    d: dict[str, Any] = {
        "en_electricity_rates": 1,
        "ur_metering_option": 0,
        "ur_monthly_fixed_charge": canon["fixed_monthly"],
        "ur_monthly_min_charge": canon["min_monthly"],
        "ur_annual_min_charge": 0.0,
        "ur_enable_billing_demand": 0,
    }
    e = canon["energy"]
    if e:
        d["ur_ec_sched_weekday"] = [[v + 1 for v in row] for row in e["weekday"]]
        d["ur_ec_sched_weekend"] = [[v + 1 for v in row] for row in e["weekend"]]
        d["ur_ec_tou_mat"] = [[p + 1, t + 1, mx, 0, rate, 0.0] for p, tiers in enumerate(e["tiers"]) for t, (mx, rate) in enumerate(tiers)]
    else:
        d["ur_ec_sched_weekday"] = [[1] * 24 for _ in range(12)]
        d["ur_ec_sched_weekend"] = [[1] * 24 for _ in range(12)]
        d["ur_ec_tou_mat"] = [[1, 1, INF, 0, 0.0, 0.0]]
    dt_, df = canon["demand_tou"], canon["demand_flat"]
    d["ur_dc_enable"] = 1 if (dt_ or df) else 0
    if dt_:
        d["ur_dc_sched_weekday"] = [[v + 1 for v in row] for row in dt_["weekday"]]
        d["ur_dc_sched_weekend"] = [[v + 1 for v in row] for row in dt_["weekend"]]
        d["ur_dc_tou_mat"] = [[p + 1, t + 1, mx, rate] for p, tiers in enumerate(dt_["tiers"]) for t, (mx, rate) in enumerate(tiers)]
    else:
        d["ur_dc_sched_weekday"] = [[1] * 24 for _ in range(12)]
        d["ur_dc_sched_weekend"] = [[1] * 24 for _ in range(12)]
        d["ur_dc_tou_mat"] = [[1, 1, INF, 0.0]]
    if df:
        d["ur_dc_flat_mat"] = [[m, t + 1, mx, rate] for m, p in enumerate(df["months"]) for t, (mx, rate) in enumerate(df["tiers"][p])]
    else:
        d["ur_dc_flat_mat"] = [[m, 1, INF, 0.0] for m in range(12)]
    return d
