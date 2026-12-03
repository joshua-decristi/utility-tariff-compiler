"""The agent's instructions: a versioned prompt file under ``prereg/`` (``agent-prompt-v<N>.md``, v0 first, at most
``MAX_REVISION`` revisions), with a ``system`` section and a ``task`` section (the descriptor, the page count, the
load ids and the step limit; never document text, which the model gets only through ``read_page``).

``document_text_lines``: the prompt lines of at least ``MIN_SHARED_CHARS`` characters (whitespace folded, case
ignored) found word for word on a page of a given document, so a revision can be refused before it is planned if it
copies text from a bench document.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path

from tariff_compiler.llm.template import Descriptor, descriptor_values, fill, load_sections

SECTIONS = ("system", "task")
MAX_REVISION = 2
MIN_SHARED_CHARS = 40
_SPACE = re.compile(r"\s+")


def path_of(version: int) -> str:
    """The prompt file of ``version``, relative to the project root."""
    return f"prereg/agent-prompt-v{version}.md"


def load(path: Path) -> dict[str, str]:
    return load_sections(path, SECTIONS)


def first_messages(template: dict[str, str], descriptor: Descriptor, n_pages: int, load_ids: Sequence[str],
                   max_steps: int) -> list[dict[str, str]]:
    """The conversation's start: the system section and the filled task section."""
    values = descriptor_values(descriptor) | {"n_pages": n_pages, "loads": ", ".join(load_ids),
                                              "max_steps": max_steps}
    return [{"role": "system", "content": template["system"]},
            {"role": "user", "content": fill(template["task"], values)}]


def _fold(text: str) -> str:
    return _SPACE.sub(" ", text).strip().lower()


def document_text_lines(prompt_text: str, documents: Iterable[list[str]]) -> int:
    """How many prompt lines of at least ``MIN_SHARED_CHARS`` characters appear word for word on a page of
    ``documents`` (a count only: the matching text is never returned)."""
    lines = {f for line in prompt_text.splitlines() if len(f := _fold(line)) >= MIN_SHARED_CHARS}
    found: set[str] = set()
    for pages in documents:
        for page in pages:
            folded = _fold(page)
            found |= {line for line in lines - found if line in folded}
    return len(found)
