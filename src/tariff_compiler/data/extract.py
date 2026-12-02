"""Per-page text extraction: every untrusted document (PDF or HTML) is
parsed in a subprocess with a wall-clock cap, a page cap (PDF) and an output-size cap (RLIMIT_FSIZE on
the child's stdout file, checked again by the parent). HTML is reduced to visible text as a single page.
Text under the caps is byte-identical to the earlier in-process HTML path, so EXTRACTOR_VERSION is unchanged.

Documents are data: ``instruction_hits`` reports instruction-like passages (page, pattern id) so the
prompt builder can log them; the text is never altered or obeyed.

Token counts are an approximation (UTF-8 bytes / 4; no tokenizer dependency); the 150k cap
is far above the median document, so the approximation only matters for books near the cap.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from tariff_compiler import paths
from tariff_compiler.data import blobs

EXTRACTOR_VERSION = "pypdf-1"
PAGE_CAP = 600
TIMEOUT_S = 120
OUTPUT_CAP = 32 * 1024 * 1024  # bytes of JSON from the parser; far above the 150k-token cap (~0.6 MB of text)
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

    @property
    def instruction_hits(self) -> list[tuple[int, str]]:
        return instruction_hits(self.pages)


# Instruction-like passages addressed to a model: documents are data, so these are reported, never obeyed. Linear
# patterns only (no nested quantifiers).
_INSTRUCTION_PATTERNS = (
    ("ignore_instructions", re.compile(r"\bignore\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|earlier)\s+instructions\b", re.I)),
    ("disregard_instructions", re.compile(r"\bdisregard\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|earlier)\b", re.I)),
    ("role_reassignment", re.compile(r"\byou\s+are\s+now\b", re.I)),
    ("system_prompt", re.compile(r"\bsystem\s+prompt\b", re.I)),
)


def instruction_hits(pages: list[str]) -> list[tuple[int, str]]:
    """(page index, pattern id) for each instruction-like pattern found on each page."""
    return [(i, name) for i, page in enumerate(pages) for name, rx in _INSTRUCTION_PATTERNS if rx.search(page)]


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


_CHILD = f"""
import json, resource, sys
kind, path, cap = sys.argv[1], sys.argv[2], int(sys.argv[3])
_, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
lim = cap + 1 if hard == resource.RLIM_INFINITY else min(cap + 1, hard)
resource.setrlimit(resource.RLIMIT_FSIZE, (lim, lim))  # before any untrusted byte is read
if kind == "pdf":
    from pypdf import PdfReader
    r = PdfReader(path)
    out = []
    for i in range(min(len(r.pages), {PAGE_CAP})):
        try: out.append(r.pages[i].extract_text() or "")
        except Exception: out.append("")
else:
    from tariff_compiler.data.extract import html_to_text
    with open(path, "rb") as f:
        out = [html_to_text(f.read())]
sys.stdout.write(json.dumps(out))
"""


def _parse_subprocess(kind: str, path: Path) -> list[str]:
    """Parse in a child interpreter: wall clock ``TIMEOUT_S`` (killed on expiry), stdout capped at ``OUTPUT_CAP``."""
    cap = OUTPUT_CAP
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.run([sys.executable, "-I", "-B", "-c", _CHILD, kind, str(path), str(cap)],
                              stdout=out, stderr=err, timeout=TIMEOUT_S)
        if out.seek(0, os.SEEK_END) > cap:
            raise RuntimeError(f"{kind} parse failed: output_over_cap")
        if proc.returncode != 0:
            err.seek(max(0, err.seek(0, os.SEEK_END) - 4096))
            tail = err.read().decode(errors="replace").strip().splitlines()
            raise RuntimeError(f"{kind} parse failed: {tail[-1][:200] if tail else proc.returncode}")
        out.seek(0)
        return json.loads(out.read())


def extract(sha: str, kind: str, cache_dir: Path = PAGES_DIR, blob_root: Path | None = None) -> Doc:
    """Extract (cached by sha256 + extractor version)."""
    cached = cache_dir / f"{sha}.{EXTRACTOR_VERSION}.json"
    if cached.exists():
        d = json.loads(cached.read_text())
        return Doc(sha, d["kind"], d["pages"], d.get("error"))
    error = None
    pages: list[str] = []
    try:
        if kind in ("pdf", "html"):
            pages = _parse_subprocess(kind, blobs.blob_path(sha, blob_root))
        else:
            error = f"unsupported_kind_{kind}"
    except subprocess.TimeoutExpired:
        error = "parse_timeout"
    except (RuntimeError, ValueError) as e:
        error = str(e)[:200]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps({"kind": kind, "pages": pages, "error": error}))
    return Doc(sha, kind, pages, error)
