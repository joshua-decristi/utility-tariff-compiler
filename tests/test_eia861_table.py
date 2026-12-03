"""The EIA-861 price table: built from the zip and written to the paths in force when called, keyed in the file as
``<utility>|<sector>``, and looked up by utility number (an int or its digits) and sector."""

from __future__ import annotations

import json
import zipfile

from tariff_compiler.data import eia861

SALES = {
    (101, "Residential"): eia861.SalesTotals(revenue_kusd=1500.0, sales_mwh=12000.0, rows=2, imputed_rows=1),
    (101, "Commercial"): eia861.SalesTotals(revenue_kusd=600.0, sales_mwh=4000.0, rows=1, imputed_rows=0),
    (7, "Residential"): eia861.SalesTotals(revenue_kusd=90.0, sales_mwh=1000.0, rows=3, imputed_rows=2),
}


def _world(tmp_path, monkeypatch):
    zip_path = tmp_path / "raw" / "f.zip"
    zip_path.parent.mkdir()
    with zipfile.ZipFile(zip_path, "w") as f:
        f.writestr(eia861.MEMBER, b"invented")
    monkeypatch.setattr(eia861, "ZIP_PATH", zip_path)
    monkeypatch.setattr(eia861, "TABLE", tmp_path / "work" / "prices.json")
    monkeypatch.setattr(eia861, "parse_zip_subprocess", lambda path, timeout_s: SALES)


def test_the_table_is_built_from_and_written_to_the_paths_in_force_when_called(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch)
    counts = eia861.build_table()
    assert counts["utility_sectors"] == 3
    assert counts["by_sector"] == {"Residential": 2, "Commercial": 1}
    assert (counts["rows"], counts["imputed_rows"]) == (6, 3)
    written = json.loads((tmp_path / "work" / "prices.json").read_text())
    assert written["prices"] == {"101|Residential": 0.125, "101|Commercial": 0.15, "7|Residential": 0.09}
    assert written["source"]["zip_sha256"] == counts["zip_sha256"]


def test_price_table_computes_what_build_table_writes_and_writes_nothing(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch)
    table, counts = eia861.price_table(eia861.ZIP_PATH)
    assert not (tmp_path / "work").exists()
    assert eia861.build_table() == counts
    assert json.loads((tmp_path / "work" / "prices.json").read_text()) == table


def test_a_price_is_looked_up_by_utility_number_and_sector(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch)
    eia861.build_table()
    t = eia861.load_table()
    assert t.price(101, "Residential") == 0.125
    assert t.price("7", "Residential") == 0.09
    assert t.price(7, "Commercial") is None  # no bundled commercial sales
    assert t.price("not a number", "Residential") is None
    assert t.price(None, "Residential") is None
    assert eia861.price_key(101, "Commercial") == "101|Commercial"
