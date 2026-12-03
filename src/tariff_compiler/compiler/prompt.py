"""The IR prompt (``prereg/m3-ir-prompt.md``): a system section, the open-book user template (the whole document,
page-marked) and the retry template B2 sends after a V0/V1 failure. Its sha256 is pinned in the dev-run
plan; the runner refuses a plan whose recorded hash differs from the file.

The file format, placeholders and document rendering are ``llm/template.py``'s (the document is filled last, so a
``{{...}}`` inside it stays data).
"""

from __future__ import annotations

from pathlib import Path

from tariff_compiler.data.blobs import sha256_file as sha256  # the hash a plan pins for its prompt file
from tariff_compiler.llm.client import estimate_prompt_tokens
from tariff_compiler.llm.template import (
    Descriptor,
    PromptError,
    descriptor_values,
    fill,
    fill_with_document,
    load_sections,
)

SECTIONS = ("system", "open_book", "retry")
MAX_PROBLEMS = 20
MAX_PROBLEM_CHARS = 2000

__all__ = ["SECTIONS", "PromptError", "build_messages", "format_problems", "load_template", "overhead_tokens",
           "retry_messages", "retry_overhead_tokens", "sha256"]


def load_template(path: Path) -> dict[str, str]:
    return load_sections(path, SECTIONS)


def build_messages(template: dict[str, str], descriptor: Descriptor, pages: list[str], numbers: list[int] | None = None
                   ) -> list[dict[str, str]]:
    """The first prompt: the whole document, or (``numbers``, 1-based and in page order) only those of its pages,
    each behind its own number."""
    values = descriptor_values(descriptor)
    if numbers is not None:
        pages = [pages[n - 1] for n in numbers]
    user = fill_with_document(template["open_book"], values, pages, numbers)
    return [{"role": "system", "content": template["system"]}, {"role": "user", "content": user}]


def format_problems(problems: list[str]) -> str:
    lines = [f"- {p}" for p in problems[:MAX_PROBLEMS]]
    if len(problems) > MAX_PROBLEMS:
        lines.append(f"- ... and {len(problems) - MAX_PROBLEMS} more")
    return "\n".join(lines)[:MAX_PROBLEM_CHARS]


def retry_messages(template: dict[str, str], first: list[dict[str, str]], reply: str, problems: list[str]) -> list[dict[str, str]]:
    """The first prompt, the previous reply, and the checks it failed (codes and paths only)."""
    if not problems:
        raise PromptError("a retry needs at least one failed check")
    return [*first, {"role": "assistant", "content": reply},
            {"role": "user", "content": fill(template["retry"], {"problems": format_problems(problems)})}]


def overhead_tokens(template: dict[str, str], n_pages: int, descriptor: Descriptor) -> int:
    """Estimator tokens of a first prompt minus its page texts."""
    return estimate_prompt_tokens(build_messages(template, descriptor, [""] * n_pages))


def retry_overhead_tokens(template: dict[str, str]) -> int:
    """Estimator tokens a retry adds besides the previous reply: two messages and the filled retry template."""
    worst = fill(template["retry"], {"problems": "x" * MAX_PROBLEM_CHARS})
    return estimate_prompt_tokens([{"role": "assistant", "content": ""}, {"role": "user", "content": worst}])
