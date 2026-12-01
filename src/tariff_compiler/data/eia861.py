"""EIA-861 average prices for V5 (spec §10.1, docs/p07-research.md §2).

Source: the public EIA-861 2025 final-data zip (``f8612025.zip``), file ``Sales_Ult_Cust_2025.xlsx``, sheet
"States". Average price in $/kWh = Revenues (thousand dollars) / Sales (megawatthours) for the sector.

Interpretation (owner queue Q18, extended in M3): the "total" average price is taken from the **Bundled** rows
(``Service Type == "Bundled"``), summed over every state and part the utility reports, because URDB records carry
no state. Imputed rows (``Data Type == "I"``) are used and counted. A utility or sector with no bundled sales has no
price, and V5 abstains.

The zip goes to ``data/raw/eia861/`` (git-ignored, untrusted: parsed by openpyxl from bytes, never executed); the
derived table goes to the git-ignored ``data/work/eia861_prices.json``. Only the source sha256 and aggregate counts
are committed (in the dev-run plan and results).
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import paths

EIA861_URL = "https://www.eia.gov/electricity/data/eia861/zip/f8612025.zip"
RAW_DIR = paths.RAW / "eia861"
ZIP_PATH = RAW_DIR / "f8612025.zip"
MEMBER = "Sales_Ult_Cust_2025.xlsx"
SHEET = "States"
TABLE = paths.WORK / "eia861_prices.json"
SECTORS = {"Residential": "RESIDENTIAL", "Commercial": "COMMERCIAL"}  # URDB sector -> EIA block (row 1)


class EIAFormatError(ValueError):
    """The workbook does not have the header layout documented in docs/p07-research.md."""


def download(dest: Path = ZIP_PATH) -> dict[str, Any]:
    from tariff_compiler.data.fetch import fetch

    got = fetch(EIA861_URL, max_bytes=100 * 1024 * 1024, timeout=120, deadline_s=600)
    if got.status != 200:
        raise RuntimeError(f"EIA-861 download failed: HTTP {got.status}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(got.body)
    return {"url": EIA861_URL, "fetched_at": got.fetched_at, "sha256": hashlib.sha256(got.body).hexdigest(),
            "bytes": len(got.body)}


def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.replace(",", "").strip())
        except ValueError:
            return None
    return None


def parse_sales(xlsx: bytes) -> dict[tuple[int, str], dict[str, float]]:
    """(utility number, URDB sector) -> bundled revenue (k$), sales (MWh), rows and imputed rows."""
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(xlsx), read_only=True, data_only=True)
    try:
        rows = wb[SHEET].iter_rows(values_only=True)
        top, units, header = next(rows), next(rows), next(rows)
        names = [str(h or "").strip() for h in header]

        def col(prefix: str) -> int:
            for i, n in enumerate(names):
                if n.startswith(prefix):
                    return i
            raise EIAFormatError(f"no column {prefix!r} in header row 3")

        uid, stype, dtype = col("Utility Number"), col("Service Type"), col("Data Type")
        blocks = {}
        for sector, block in SECTORS.items():
            c = next((i for i, v in enumerate(top) if str(v or "").strip().upper() == block), None)
            if c is None or str(units[c] or "").strip() != "Revenues" or str(units[c + 1] or "").strip() != "Sales":
                raise EIAFormatError(f"sector block {block} is not Revenues, Sales")
            blocks[sector] = (c, c + 1)
        out: dict[tuple[int, str], dict[str, float]] = defaultdict(
            lambda: {"revenue_kusd": 0.0, "sales_mwh": 0.0, "rows": 0, "imputed_rows": 0})
        for row in rows:
            u = _num(row[uid]) if uid < len(row) else None
            if u is None or not float(u).is_integer() or str(row[stype] or "").strip() != "Bundled":
                continue
            for sector, (rc, sc) in blocks.items():
                rev, sales = _num(row[rc]), _num(row[sc])
                if rev is None or sales is None or sales <= 0:
                    continue
                t = out[(int(u), sector)]
                t["revenue_kusd"] += rev
                t["sales_mwh"] += sales
                t["rows"] += 1
                t["imputed_rows"] += str(row[dtype] or "").strip().upper() == "I"
        return dict(out)
    finally:
        wb.close()


def build_table(zip_path: Path = ZIP_PATH, out: Path = TABLE) -> dict[str, Any]:
    """Write the price table; return aggregate counts only."""
    raw = zip_path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        xlsx = z.read(MEMBER)
    sales = parse_sales(xlsx)
    prices = {f"{u}|{s}": round(t["revenue_kusd"] / t["sales_mwh"], 6) for (u, s), t in sorted(sales.items())}
    table = {"source": {"url": EIA861_URL, "member": MEMBER, "sheet": SHEET,
                        "zip_sha256": hashlib.sha256(raw).hexdigest()},
             "rule": "bundled rows, summed over states and parts; $/kWh = thousand $ / MWh", "prices": prices}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    return {"zip_sha256": table["source"]["zip_sha256"], "utility_sectors": len(prices),
            "by_sector": {s: sum(1 for k in prices if k.endswith("|" + s)) for s in SECTORS},
            "imputed_rows": int(sum(t["imputed_rows"] for t in sales.values())),
            "rows": int(sum(t["rows"] for t in sales.values()))}


@dataclass(frozen=True)
class PriceTable:
    prices: dict[str, float]
    zip_sha256: str | None = None

    def price(self, eiaid: Any, sector: str) -> float | None:
        try:
            return self.prices.get(f"{int(eiaid)}|{sector}")
        except (TypeError, ValueError):
            return None


def load_table(path: Path = TABLE) -> PriceTable:
    t = json.loads(Path(path).read_text())
    return PriceTable(t["prices"], t["source"]["zip_sha256"])
