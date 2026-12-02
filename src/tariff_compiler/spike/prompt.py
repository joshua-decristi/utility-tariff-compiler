"""The spike prompt (``prereg/p05-prompt.md``): one system section and two user templates, open-book (the whole
document, page-marked) and closed-book (no document: it measures what the model recalls without one). The file's sha256
is pinned in ``prereg/p05-plan.json``; the runner refuses a plan whose recorded hash differs from the file.

The file format, placeholders and document rendering are ``llm/template.py``'s. The document is data, never
instructions: it is pasted between ``<document>`` tags, never interpreted, and its instruction-like passages are logged
by the runner before the call.
"""

from __future__ import annotations

from pathlib import Path

from tariff_compiler.data.blobs import sha256_file
from tariff_compiler.llm.client import estimate_prompt_tokens
from tariff_compiler.llm.template import (
    Descriptor,
    PromptError,
    descriptor_values,
    fill,
    fill_with_document,
    load_sections,
)

SECTIONS = ("system", "open_book", "closed_book")
sha256 = sha256_file  # the hash a plan pins for its prompt file


def load_template(path: Path) -> dict[str, str]:
    return load_sections(path, SECTIONS)


def build_messages(template: dict[str, str], arm: str, descriptor: Descriptor,
                   pages: list[str] | None = None) -> list[dict[str, str]]:
    values = descriptor_values(descriptor)
    if arm == "open_book":
        if pages is None:
            raise PromptError("open_book needs the document pages")
        user = fill_with_document(template["open_book"], values, pages)
    elif arm == "closed_book":
        if pages is not None:
            raise PromptError("closed_book never carries a document")
        user = fill(template["closed_book"], values)
    else:
        raise PromptError(f"unknown arm {arm!r}")
    return [{"role": "system", "content": template["system"]}, {"role": "user", "content": user}]


def overhead_tokens(template: dict[str, str], n_pages: int, descriptor: Descriptor) -> int:
    """Estimator tokens of an open-book prompt minus its page texts: instructions, descriptor and page markers."""
    msgs = build_messages(template, "open_book", descriptor, [""] * n_pages)
    return estimate_prompt_tokens(msgs)
