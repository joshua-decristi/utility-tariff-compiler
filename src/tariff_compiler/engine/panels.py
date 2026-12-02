"""Sector load panels: the load profiles every bill comparison is computed on.

Residential: ResStock 2024 AMY2018 release 2 climate-zone aggregates (CC-BY-4.0) for
single-family detached and multi-family 5+ in a hot (2A) and a cold (5A) zone, each with and
without a deterministic EV-charging overlay (ResStock baseline has no EV end use; the overlay
is synthetic and documented). Commercial: ComStock 2024 AMY2018 release 2 aggregates for small
office, standalone retail, warehouse and quick-service restaurant in 2A and 5A.

Aggregates are converted to one representative building (per dwelling unit for ResStock, a
fixed typical floor area for ComStock) and summed to 8760 hourly kWh. AMY2018 starts on a
Monday, matching SAM's calendar convention.
"""

from __future__ import annotations

import csv
import io
import json

import numpy as np

from tariff_compiler import paths
from tariff_compiler.data import blobs
from tariff_compiler.data.fetch import fetch

S3 = "https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock/2024/"
RES = S3 + "resstock_amy2018_release_2/timeseries_aggregates/by_ashrae_iecc_climate_zone_2004/upgrade=0/ashrae_iecc_climate_zone_2004={cz}/up00-{czl}-{bt}.csv"
COM = S3 + "comstock_amy2018_release_2/timeseries_aggregates/by_ashrae_iecc_climate_zone_2006/upgrade=0/ashrae_iecc_climate_zone_2006={cz}/up00-{czl}-{bt}.csv"
CLIMATES = ("2A", "5A")
RES_TYPES = ("single-family_detached", "multi-family_with_5plus_units")
COM_TYPES = {"smalloffice": 5_000.0, "retailstandalone": 25_000.0, "warehouse": 50_000.0, "quickservicerestaurant": 2_500.0}  # ft2
PANEL_DIR = paths.WORK / "panels"
PANEL_MANIFEST = paths.BENCH / "panels_manifest.json"
HOURS = 8760



def ev_overlay() -> np.ndarray:
    """Uncontrolled evening L2 charging: weekdays 6.6 kWh at 19h + 1.6 kWh at 20h; weekends 4 kWh at 12h."""
    add = np.zeros(HOURS)
    for day in range(365):
        weekday = day % 7 < 5  # day 0 = Monday (2018-01-01)
        if weekday:
            add[day * 24 + 19] += 6.6
            add[day * 24 + 20] += 1.6
        else:
            add[day * 24 + 12] += 4.0
    return add


def _sources() -> list[tuple[str, str, str, float | None]]:
    out = []
    for cz in CLIMATES:
        for bt in RES_TYPES:
            out.append((f"res-{bt.split('_')[0]}-{cz}", "Residential", RES.format(cz=cz, czl=cz.lower(), bt=bt), None))
        for bt, area in COM_TYPES.items():
            out.append((f"com-{bt}-{cz}", "Commercial", COM.format(cz=cz, czl=cz.lower(), bt=bt), area))
    return out


def _hourly_from_csv(data: bytes, floor_area: float | None) -> np.ndarray:
    rows = csv.DictReader(io.StringIO(data.decode()))
    vals = []
    denom = None
    for r in rows:
        if denom is None:
            denom = float(r["units_represented"]) if floor_area is None else float(r["floor_area_represented"]) / floor_area
        vals.append(float(r["out.electricity.total.energy_consumption.kwh"]))
    q = np.asarray(vals) / denom
    if len(q) != HOURS * 4:
        raise ValueError(f"expected {HOURS * 4} quarter-hours, got {len(q)}")
    return q.reshape(HOURS, 4).sum(axis=1)


def build_panels() -> dict:
    """Download (content-addressed), reduce to hourly per-building kWh, write the manifest."""
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"profiles": []}
    for pid, sector, url, area in _sources():
        got = fetch(url, max_bytes=150 * 1024 * 1024, timeout=300, deadline_s=3600)
        if got.status != 200:
            raise RuntimeError(f"{url}: HTTP {got.status}")
        sha = blobs.put(got.body)
        kwh = _hourly_from_csv(got.body, area)
        variants = [(pid, kwh)]
        if sector == "Residential":
            variants.append((pid + "-ev", kwh + ev_overlay()))
        for vid, arr in variants:
            np.save(PANEL_DIR / f"{vid}.npy", arr)
            manifest["profiles"].append({
                "id": vid, "sector": sector, "source_url": url, "source_sha256": sha,
                "annual_kwh": round(float(arr.sum()), 1), "peak_kw": round(float(arr.max()), 2),
                "ev_overlay": vid.endswith("-ev"),
            })
    PANEL_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest

