"""EIA-861 average prices for V5 (spec §10.1, docs/p07-research.md §2).

Source: the public EIA-861 2025 final-data zip (``f8612025.zip``), file ``Sales_Ult_Cust_2025.xlsx``, sheet
"States". Average price in $/kWh = Revenues (thousand dollars) / Sales (megawatthours) for the sector.

Interpretation (owner queue Q18, extended in M3): the "total" average price is taken from the **Bundled** rows
(``Service Type == "Bundled"``), summed over every state and part the utility reports, because URDB records carry
no state. Imputed rows (``Data Type == "I"``) are used and counted. A utility or sector with no bundled sales has no
price, and V5 abstains.

The zip goes to ``data/raw/eia861/`` (git-ignored); the derived table goes to the git-ignored
``data/work/eia861_prices.json``. Only the source sha256 and aggregate counts are committed (in the dev-run plan and
results).

The zip is network-sourced, so it is handled like a document (hillclimb R6; review M3-round1 F2):

* once a plan pins ``v5_source.eia861_zip_sha256``, a zip with another sha256 is refused before it is written
  (``download``) or parsed (``build_table``): ``zip_sha256_differs_from_plan``;
* the zip is at most ``MAX_ZIP_BYTES``; the member's declared uncompressed size is at most ``MAX_MEMBER_BYTES`` and
  its ratio at most ``MAX_RATIO``, checked from the central directory before a byte is decompressed (zipfile never
  returns more than the declared size; a member that holds more fails its CRC: ``zip_corrupt``); the workbook's
  own parts (an xlsx is a zip) are held to ``MAX_XLSX_BYTES`` in all and ``MAX_RATIO`` each;
* decompression and the openpyxl parse run in a child interpreter with a wall-clock cap (``PARSE_TIMEOUT_S``), an
  output-size cap (RLIMIT_FSIZE on its stdout, checked again here) and, where the OS enforces it, an address-space
  cap. Refusals are ``EIASourceRefused`` with a code; no workbook content is printed.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from tariff_compiler import paths
from tariff_compiler.data.blobs import sha256_bytes

EIA861_URL = "https://www.eia.gov/electricity/data/eia861/zip/f8612025.zip"
RAW_DIR = paths.RAW / "eia861"
ZIP_PATH = RAW_DIR / "f8612025.zip"
MEMBER = "Sales_Ult_Cust_2025.xlsx"
SHEET = "States"
TABLE = paths.WORK / "eia861_prices.json"
SECTORS = {"Residential": "RESIDENTIAL", "Commercial": "COMMERCIAL"}  # URDB sector -> EIA block (row 1)
MAX_ZIP_BYTES = 100 * 1024 * 1024  # the download cap (the 2025 zip is 4.8 MB)
MAX_MEMBER_BYTES = 50 * 1024 * 1024  # the 2025 member is 0.5 MB
MAX_XLSX_BYTES = 200 * 1024 * 1024  # the workbook's parts unpacked, in all (2025: 2.9 MB)
MAX_RATIO = 200  # uncompressed / compressed, per member and per workbook part (2025: 1.02 and at most 10.3)
PARSE_TIMEOUT_S = 300
OUTPUT_CAP = 16 * 1024 * 1024  # bytes of JSON from the child (2025: about 0.2 MB)
MEMORY_CAP = 2 * 1024 * 1024 * 1024  # child address space, where the OS enforces RLIMIT_AS


class EIAFormatError(ValueError):
    """The workbook does not have the header layout documented in docs/p07-research.md."""


class EIASourceRefused(RuntimeError):
    """The zip is not one this module will parse; ``code`` says why (no content)."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class SalesTotals(TypedDict):
    """One (utility, sector)'s bundled totals; the child sends it as this JSON object."""

    revenue_kusd: float
    sales_mwh: float
    rows: int
    imputed_rows: int


Sales = dict[tuple[int, str], SalesTotals]  # (utility number, URDB sector) -> totals


def price_key(utility: int, sector: str) -> str:
    """The price table's key for a utility and sector, as written to ``TABLE``."""
    return f"{utility}|{sector}"


def _parse_price_key(key: str) -> tuple[int, str]:
    utility, _, sector = key.partition("|")
    return int(utility), sector


def download(dest: Path | None = None, expected_sha256: str | None = None) -> dict[str, Any]:
    """Fetch the zip to ``dest`` (default ``ZIP_PATH``); with ``expected_sha256`` (the plan's pin) other bytes are
    refused and ``dest`` is kept."""
    from tariff_compiler.data.fetch import fetch

    dest = ZIP_PATH if dest is None else dest
    got = fetch(EIA861_URL, max_bytes=MAX_ZIP_BYTES, timeout=120, deadline_s=600)
    if got.status != 200:
        raise RuntimeError(f"EIA-861 download failed: HTTP {got.status}")
    sha = sha256_bytes(got.body)
    if expected_sha256 is not None and sha != expected_sha256:
        raise EIASourceRefused("zip_sha256_differs_from_plan")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(got.body)
    return {"url": EIA861_URL, "fetched_at": got.fetched_at, "sha256": sha, "bytes": len(got.body)}


def _check_sizes(z: zipfile.ZipFile, names: list[str], total_cap: int, over: str, ratio: str) -> None:
    """Declared sizes from the central directory only (nothing is decompressed)."""
    total = 0
    for name in names:
        info = z.getinfo(name)
        total += info.file_size
        if total > total_cap:
            raise EIASourceRefused(over)
        if info.file_size > MAX_RATIO * max(info.compress_size, 1):
            raise EIASourceRefused(ratio)


def check_member(z: zipfile.ZipFile) -> None:
    if MEMBER not in z.namelist():
        raise EIASourceRefused("member_missing")
    _check_sizes(z, [MEMBER], MAX_MEMBER_BYTES, "member_over_size_cap", "member_ratio_over_cap")


def parse_zip(zip_path: Path) -> Sales:
    """Size checks, then decompress and parse (run in the child by ``build_table``)."""
    try:
        with zipfile.ZipFile(zip_path) as z:
            check_member(z)
            xlsx = z.read(MEMBER)  # at most the declared size, checked above
        with zipfile.ZipFile(io.BytesIO(xlsx)) as w:
            _check_sizes(w, w.namelist(), MAX_XLSX_BYTES, "xlsx_over_size_cap", "xlsx_ratio_over_cap")
    except zipfile.BadZipFile:
        raise EIASourceRefused("zip_corrupt") from None
    return parse_sales(xlsx)


_CHILD = """
import json, resource, sys
from pathlib import Path
path, cap, mem = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
_, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
lim = cap + 1 if hard == resource.RLIM_INFINITY else min(cap + 1, hard)
resource.setrlimit(resource.RLIMIT_FSIZE, (lim, lim))  # before any untrusted byte is read
try:
    resource.setrlimit(resource.RLIMIT_AS, (mem, resource.getrlimit(resource.RLIMIT_AS)[1]))
except (ValueError, OSError):
    pass  # not enforceable here (macOS); the wall-clock and output caps still hold
from tariff_compiler.data import eia861
try:
    sales = eia861.parse_zip(Path(path))
except eia861.EIASourceRefused as e:
    out = {"refused": e.code}
except eia861.EIAFormatError as e:
    out = {"format_error": str(e)[:200]}
else:
    out = {"sales": [[u, s, t] for (u, s), t in sorted(sales.items())]}
sys.stdout.write(json.dumps(out))
"""


def parse_zip_subprocess(zip_path: Path, timeout_s: float = PARSE_TIMEOUT_S) -> Sales:
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            proc = subprocess.run([sys.executable, "-I", "-B", "-c", _CHILD, str(zip_path), str(OUTPUT_CAP),
                                   str(MEMORY_CAP)], stdout=out, stderr=err, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            raise EIASourceRefused("parse_timeout") from None
        if out.seek(0, os.SEEK_END) > OUTPUT_CAP:
            raise EIASourceRefused("parse_output_over_cap")
        if proc.returncode != 0:
            raise EIASourceRefused("parse_failed")
        out.seek(0)
        got = json.loads(out.read())
    if "refused" in got:
        raise EIASourceRefused(got["refused"])
    if "format_error" in got:
        raise EIAFormatError(got["format_error"])
    return {(int(u), s): SalesTotals(revenue_kusd=t["revenue_kusd"], sales_mwh=t["sales_mwh"], rows=t["rows"],
                                     imputed_rows=t["imputed_rows"]) for u, s, t in got["sales"]}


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


def parse_sales(xlsx: bytes) -> Sales:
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
        out: defaultdict[tuple[int, str], SalesTotals] = defaultdict(
            lambda: SalesTotals(revenue_kusd=0.0, sales_mwh=0.0, rows=0, imputed_rows=0))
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


def price_table(zip_path: Path, expected_sha256: str | None = None,
                timeout_s: float = PARSE_TIMEOUT_S) -> tuple[dict[str, Any], dict[str, Any]]:
    """The price table (the JSON ``build_table`` writes) and its aggregate counts; writes nothing.
    ``expected_sha256``: the plan's pin, if a plan exists."""
    if zip_path.stat().st_size > MAX_ZIP_BYTES:
        raise EIASourceRefused("zip_over_size_cap")
    raw = zip_path.read_bytes()
    sha = sha256_bytes(raw)
    if expected_sha256 is not None and sha != expected_sha256:
        raise EIASourceRefused("zip_sha256_differs_from_plan")
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            check_member(z)  # refused here without starting the child
    except zipfile.BadZipFile:
        raise EIASourceRefused("zip_corrupt") from None
    sales = parse_zip_subprocess(zip_path, timeout_s)
    prices = {price_key(u, s): round(t["revenue_kusd"] / t["sales_mwh"], 6) for (u, s), t in sorted(sales.items())}
    table = {"source": {"url": EIA861_URL, "member": MEMBER, "sheet": SHEET, "zip_sha256": sha},
             "rule": "bundled rows, summed over states and parts; $/kWh = thousand $ / MWh", "prices": prices}
    counts = {"zip_sha256": sha, "utility_sectors": len(prices),
              "by_sector": {s: sum(1 for _, sector in sales if sector == s) for s in SECTORS},
              "imputed_rows": int(sum(t["imputed_rows"] for t in sales.values())),
              "rows": int(sum(t["rows"] for t in sales.values()))}
    return table, counts


def write_table(table: dict[str, Any], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")


def build_table(zip_path: Path | None = None, out: Path | None = None, expected_sha256: str | None = None,
                timeout_s: float = PARSE_TIMEOUT_S) -> dict[str, Any]:
    """Write the price table (default ``ZIP_PATH`` to ``TABLE``); return aggregate counts only."""
    table, counts = price_table(ZIP_PATH if zip_path is None else zip_path, expected_sha256, timeout_s)
    write_table(table, TABLE if out is None else out)
    return counts


@dataclass(frozen=True)
class PriceTable:
    prices: dict[tuple[int, str], float]  # (utility number, URDB sector) -> $/kWh
    zip_sha256: str | None = None

    def price(self, eiaid: int | str | None, sector: str) -> float | None:
        """None when ``eiaid`` is missing or not a utility number, or the table has no price for it."""
        if eiaid is None:
            return None
        try:
            return self.prices.get((int(eiaid), sector))
        except (TypeError, ValueError):
            return None


def load_table(path: Path | None = None) -> PriceTable:
    t = json.loads(Path(TABLE if path is None else path).read_text())
    return PriceTable({_parse_price_key(k): v for k, v in t["prices"].items()}, t["source"]["zip_sha256"])
