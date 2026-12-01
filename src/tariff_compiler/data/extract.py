"""Per-page text extraction (spec §6.1, §15): untrusted PDFs are parsed in a subprocess with
wall-clock, page and size caps. HTML is reduced to visible text as a single page.

Token counts are an approximation (UTF-8 bytes / 4; no tokenizer dependency); the 150k cap
is far above the median document, so the approximation only matters for books near the cap.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from tariff_compiler import paths
from tariff_compiler.data import blobs

EXTRACTOR_VERSION = "pypdf-1"
PAGE_CAP = 600
TIMEOUT_S = 120
TOKEN_CAP = 150_000
PAGES_DIR = paths.WORK / "pages"


@dataclass(frozen=True)
class Doc:
    sha256: str
    kind: str
    pages: list[str]
    error: str | None = None

    @property
    def text(self) -> str:
        return "\n\f".join(self.pages)

    @property
    def approx_tokens(self) -> int:
        return math.ceil(len(self.text.encode()) / 4)


class _Text(HTMLParser):
    SKIP = {"script", "style", "noscript", "head"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag in ("br", "p", "div", "tr", "li", "h1", "h2", "h3", "h4", "table"):
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(raw: bytes) -> str:
    p = _Text()
    p.feed(raw.decode("utf-8", errors="replace"))
    text = "".join(p.parts)
    return re.sub(r"[ \t\xa0]+", " ", re.sub(r"\n\s*\n+", "\n\n", text)).strip()


def _pdf_pages_subprocess(path: Path) -> list[str]:
    code = (
        "import json,sys\n"
        "from pypdf import PdfReader\n"
        "r=PdfReader(sys.argv[1])\n"
        f"n=min(len(r.pages),{PAGE_CAP})\n"
        "out=[]\n"
        "for i in range(n):\n"
        "    try: out.append(r.pages[i].extract_text() or '')\n"
        "    except Exception: out.append('')\n"
        "sys.stdout.write(json.dumps(out))\n"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", code, str(path)], capture_output=True, timeout=TIMEOUT_S, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"pdf parse failed: {proc.stderr.strip().splitlines()[-1][:200] if proc.stderr.strip() else proc.returncode}")
    return json.loads(proc.stdout)


def extract(sha: str, kind: str, cache_dir: Path = PAGES_DIR) -> Doc:
    """Extract (cached by sha256 + extractor version)."""
    cached = cache_dir / f"{sha}.{EXTRACTOR_VERSION}.json"
    if cached.exists():
        d = json.loads(cached.read_text())
        return Doc(sha, d["kind"], d["pages"], d.get("error"))
    error = None
    pages: list[str] = []
    try:
        if kind == "pdf":
            pages = _pdf_pages_subprocess(blobs.blob_path(sha))
        elif kind == "html":
            pages = [html_to_text(blobs.get(sha))]
        else:
            error = f"unsupported_kind_{kind}"
    except subprocess.TimeoutExpired:
        error = "parse_timeout"
    except (RuntimeError, ValueError) as e:
        error = str(e)[:200]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps({"kind": kind, "pages": pages, "error": error}))
    return Doc(sha, kind, pages, error)
