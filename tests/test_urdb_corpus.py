"""URDB CSV row -> v8 JSON reconstruction and working-corpus selection (at their boundaries)."""

from __future__ import annotations

import json

from tariff_compiler.data.corpus import classify_content, select_working
from tariff_compiler.data.urdb import row_to_urdb_json

MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")


def test_flattened_csv_row_rebuilds_nested_structures():
    sched = [[0] * 24] * 5 + [[1] * 24] * 3 + [[0] * 24] * 4
    row = {
        "label": "abc", "eiaid": "15473", "fixedchargefirstmeter": "10.94", "fixedchargeunits": "$/month",
        "energyratestructure/period0/tier1rate": "0.1554652",  # out of order on purpose
        "energyratestructure/period0/tier0max": "450.0", "energyratestructure/period0/tier0rate": "0.0822519",
        "energyratestructure/period0/tier0adj": "0.05463",
        "energyratestructure/period1/tier0rate": "0.1829479", "energyratestructure/period1/tier0unit": "kWh",
        "energyratestructure/period2/tier0rate": "",
        "energyweekdayschedule": json.dumps(sched), "energyweekendschedule": json.dumps(sched),
        "flatdemandstructure/period0/tier0rate": "4.5", "flatdemandstructure/period1/tier0rate": "9.25",
        **{f"flatDemandMonth_{m}": ("1" if m in ("jun", "jul", "aug") else "0") for m in MONTHS},
        "lookbackmonth0": "", "description": "text",
    }
    r = row_to_urdb_json(row)
    assert r["eiaid"] == 15473 and isinstance(r["eiaid"], int) and r["fixedchargefirstmeter"] == 10.94
    assert r["energyratestructure"] == [
        [{"max": 450.0, "rate": 0.0822519, "adj": 0.05463}, {"rate": 0.1554652}],
        [{"rate": 0.1829479, "unit": "kWh"}],
    ]
    assert r["energyweekdayschedule"] == sched
    assert r["flatdemandstructure"] == [[{"rate": 4.5}], [{"rate": 9.25}]]
    assert r["flatdemandmonths"] == [0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0]
    assert "lookbackmonth0" not in r


def test_working_corpus_selection_reasons():
    rows = [
        {"startdate": "2024-03-01 00:00:00", "sector": "Residential", "source": "https://a/x.pdf"},
        {"startdate": "2023-12-31 00:00:00", "sector": "Residential", "source": "https://a/x.pdf"},
        {"startdate": "2025-01-01 00:00:00", "sector": "Industrial", "source": "https://a/x.pdf"},
        {"startdate": "2025-01-01 00:00:00", "sector": "Commercial", "source": ""},
        {"startdate": "2025-01-01 00:00:00", "sector": "Commercial", "source": "http://a/1.pdf\r\nhttp://a/2.pdf"},
        {"startdate": "2025-01-01 00:00:00", "sector": "Lighting", "source": "https://a/x.pdf"},
    ]
    kept, excluded = select_working(rows)
    assert kept == rows[:1]
    assert excluded == {"industrial": 1, "no_source_url": 1, "multiple_sources": 1, "sector_Lighting": 1}


def test_content_kind_sniffing():
    assert classify_content("application/octet-stream", b"%PDF-1.7 ...") == "pdf"
    assert classify_content("text/html", b"<html>") == "html"
    assert classify_content("", b"<!DOCTYPE html><html>") == "html"
    assert classify_content("application/zip", b"PK\x03\x04") == "other"
