"""Prompt template files (``prereg/*-prompt.md``): named sections behind ``<<<name>>>`` marker lines, ``{{name}}``
placeholders, and the instance document rendered page by page. Every prompt the project sends is filled here.

Placeholders are ``{{name}}`` so JSON braces in a prompt's instructions need no escaping. The document is data, never
instructions: it is pasted where ``{{document}}`` stands, after every other placeholder is filled, so a ``{{...}}``
inside it is left as text rather than read as a placeholder.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypedDict

SECTION_MARK = re.compile(r"^<<<(\w+)>>>\n", re.M)
_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
_DOCUMENT = "{{document}}"
_DOCUMENT_SLOT = "\x00DOC\x00"  # stands in for the document while the placeholders are filled


class Descriptor(TypedDict):
    """The instance descriptor a prompt shows the model."""

    utility: str
    eiaid: int
    sector: str
    schedule: str


DESCRIPTOR_FIELDS = tuple(Descriptor.__annotations__)  # ("utility", "eiaid", "sector", "schedule")


class PromptError(ValueError):
    """The prompt file is malformed or a placeholder is left unfilled."""


def load_sections(path: Path, expected: tuple[str, ...]) -> dict[str, str]:
    """The file's sections by name; it must hold exactly ``expected``, in that order, and nothing before the first."""
    parts = SECTION_MARK.split(Path(path).read_text())
    if parts[0].strip():
        raise PromptError("text before the first section marker")
    sections = dict(zip(parts[1::2], (p.strip("\n") for p in parts[2::2]), strict=True))
    if tuple(sections) != expected:
        raise PromptError(f"sections {tuple(sections)} != {expected}")
    return sections


def descriptor_values(descriptor: Descriptor) -> dict[str, Any]:
    fields: Mapping[str, object] = descriptor
    return {k: fields[k] for k in DESCRIPTOR_FIELDS}


def render_document(pages: list[str], numbers: list[int] | None = None) -> str:
    """Every page given behind a ``[page N]`` marker: the whole document numbered 1..n, or (``numbers``) some of its
    pages, each behind its 1-based number in the whole document so a citation names the page it was copied from."""
    nums = range(1, len(pages) + 1) if numbers is None else numbers
    return "\n\n".join(f"[page {i}]\n{text}" for i, text in zip(nums, pages, strict=True))


def fill(template: str, values: Mapping[str, Any]) -> str:
    out = template
    for k, v in values.items():
        out = out.replace("{{" + k + "}}", str(v))
    if left := _PLACEHOLDER.findall(out):
        raise PromptError(f"unfilled placeholders: {sorted(set(left))}")
    return out


def fill_with_document(template: str, values: Mapping[str, Any], pages: list[str], numbers: list[int] | None = None
                       ) -> str:
    """``template`` with ``values`` and ``n_pages`` (the pages sent) filled, then ``{{document}}`` replaced by the
    rendered pages (``render_document``)."""
    text = fill(template.replace(_DOCUMENT, _DOCUMENT_SLOT), {**values, "n_pages": len(pages)})
    return text.replace(_DOCUMENT_SLOT, render_document(pages, numbers))
