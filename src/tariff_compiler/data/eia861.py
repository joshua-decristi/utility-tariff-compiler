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

import hashlib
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
from typing import Any

from tariff_compiler import paths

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


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def download(dest: Path = ZIP_PATH, expected_sha256: str | None = None) -> dict[str, Any]:
    """Fetch the zip; with ``expected_sha256`` (the plan's pin) other bytes are refused and ``dest`` is kept."""
    from tariff_compiler.data.fetch import fetch

    got = fetch(EIA861_URL, max_bytes=MAX_ZIP_BYTES, timeout=120, deadline_s=600)
    if got.status != 200:
        raise RuntimeError(f"EIA-861 download failed: HTTP {got.status}")
    sha = _sha256(got.body)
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


def parse_zip(zip_path: Path) -> dict[tuple[int, str], dict[str, float]]:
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


def parse_zip_subprocess(zip_path: Path, timeout_s: float = PARSE_TIMEOUT_S) -> dict[tuple[int, str], dict[str, float]]:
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
    return {(int(u), s): t for u, s, t in got["sales"]}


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


def build_table(zip_path: Path = ZIP_PATH, out: Path = TABLE, expected_sha256: str | None = None,
                timeout_s: float = PARSE_TIMEOUT_S) -> dict[str, Any]:
    """Write the price table; return aggregate counts only. ``expected_sha256``: the plan's pin, if a plan exists."""
    if zip_path.stat().st_size > MAX_ZIP_BYTES:
        raise EIASourceRefused("zip_over_size_cap")
    raw = zip_path.read_bytes()
    sha = _sha256(raw)
    if expected_sha256 is not None and sha != expected_sha256:
        raise EIASourceRefused("zip_sha256_differs_from_plan")
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            check_member(z)  # refused here without starting the child
    except zipfile.BadZipFile:
        raise EIASourceRefused("zip_corrupt") from None
    sales = parse_zip_subprocess(zip_path, timeout_s)
    prices = {f"{u}|{s}": round(t["revenue_kusd"] / t["sales_mwh"], 6) for (u, s), t in sorted(sales.items())}
    table = {"source": {"url": EIA861_URL, "member": MEMBER, "sheet": SHEET, "zip_sha256": sha},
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
