"""The P0.5 prompt (``prereg/p05-prompt.md``): one system section and two user templates, open-book (the whole
document, page-marked) and closed-book (no document, spec §12 contamination control). The file's sha256 is pinned
in ``prereg/p05-plan.json``; the runner refuses a plan whose recorded hash differs from the file.

Placeholders are ``{{name}}`` so JSON braces in the instructions need no escaping. The document is data (R6): it
is pasted between ``<document>`` tags, never interpreted, and its instruction-like passages are logged by the
runner before the call.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from tariff_compiler.llm.client import estimate_prompt_tokens

SECTIONS = ("system", "open_book", "closed_book")
_MARK = re.compile(r"^<<<(\w+)>>>\n", re.M)
DESCRIPTOR_FIELDS = ("utility", "eiaid", "sector", "schedule")


class PromptError(ValueError):
    """The prompt file is malformed or a placeholder is left unfilled."""


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_template(path: Path) -> dict[str, str]:
    text = Path(path).read_text()
    parts = _MARK.split(text)
    if parts[0].strip():
        raise PromptError("text before the first section marker")
    sections = dict(zip(parts[1::2], (p.strip("\n") for p in parts[2::2]), strict=True))
    if tuple(sections) != SECTIONS:
        raise PromptError(f"sections {tuple(sections)} != {SECTIONS}")
    return sections


def render_document(pages: list[str]) -> str:
    """Whole document, every page behind a 1-based ``[page N]`` marker (spec §5: no located pages)."""
    return "\n\n".join(f"[page {i}]\n{text}" for i, text in enumerate(pages, 1))


def _fill(template: str, values: dict[str, Any]) -> str:
    out = template
    for k, v in values.items():
        out = out.replace("{{" + k + "}}", str(v))
    if left := re.findall(r"\{\{(\w+)\}\}", out):
        raise PromptError(f"unfilled placeholders: {sorted(set(left))}")
    return out


def build_messages(template: dict[str, str], arm: str, descriptor: dict[str, Any],
                   pages: list[str] | None = None) -> list[dict[str, str]]:
    values = {k: descriptor[k] for k in DESCRIPTOR_FIELDS}
    if arm == "open_book":
        if pages is None:
            raise PromptError("open_book needs the document pages")
        # the document is filled last, so a "{{...}}" inside it is left as data rather than read as a placeholder
        user = _fill(template["open_book"].replace("{{document}}", "\x00DOC\x00"), values | {"n_pages": len(pages)})
        user = user.replace("\x00DOC\x00", render_document(pages))
    elif arm == "closed_book":
        if pages is not None:
            raise PromptError("closed_book never carries a document")
        user = _fill(template["closed_book"], values)
    else:
        raise PromptError(f"unknown arm {arm!r}")
    return [{"role": "system", "content": template["system"]}, {"role": "user", "content": user}]


def overhead_tokens(template: dict[str, str], n_pages: int, descriptor: dict[str, Any]) -> int:
    """Estimator tokens of an open-book prompt minus its page texts: instructions, descriptor and page markers."""
    msgs = build_messages(template, "open_book", descriptor, [""] * n_pages)
    return estimate_prompt_tokens(msgs)
