"""The IR prompt (``prereg/m3-ir-prompt.md``): a system section, the open-book user template (the whole document,
page-marked, spec §5) and the retry template B2 sends after a V0/V1 failure. Its sha256 is pinned in the dev-run
plan; the runner refuses a plan whose recorded hash differs from the file.

Rendering reuses the P0.5 prompt code (``spike/prompt.py``: section markers, ``{{name}}`` placeholders, the
``[page N]`` document rendering, the document filled last so a ``{{...}}`` inside it stays data).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tariff_compiler.llm.client import estimate_prompt_tokens
from tariff_compiler.spike.prompt import _MARK, DESCRIPTOR_FIELDS, PromptError, _fill, render_document, sha256

SECTIONS = ("system", "open_book", "retry")
MAX_PROBLEMS = 20
MAX_PROBLEM_CHARS = 2000

__all__ = ["SECTIONS", "PromptError", "build_messages", "format_problems", "load_template", "overhead_tokens",
           "retry_messages", "retry_overhead_tokens", "sha256"]


def load_template(path: Path) -> dict[str, str]:
    parts = _MARK.split(Path(path).read_text())
    if parts[0].strip():
        raise PromptError("text before the first section marker")
    sections = dict(zip(parts[1::2], (p.strip("\n") for p in parts[2::2]), strict=True))
    if tuple(sections) != SECTIONS:
        raise PromptError(f"sections {tuple(sections)} != {SECTIONS}")
    return sections


def build_messages(template: dict[str, str], descriptor: dict[str, Any], pages: list[str]) -> list[dict[str, str]]:
    values = {k: descriptor[k] for k in DESCRIPTOR_FIELDS} | {"n_pages": len(pages)}
    user = _fill(template["open_book"].replace("{{document}}", "\x00DOC\x00"), values).replace("\x00DOC\x00", render_document(pages))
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
            {"role": "user", "content": _fill(template["retry"], {"problems": format_problems(problems)})}]


def overhead_tokens(template: dict[str, str], n_pages: int, descriptor: dict[str, Any]) -> int:
    """Estimator tokens of a first prompt minus its page texts."""
    return estimate_prompt_tokens(build_messages(template, descriptor, [""] * n_pages))


def retry_overhead_tokens(template: dict[str, str]) -> int:
    """Estimator tokens a retry adds besides the previous reply: two messages and the filled retry template."""
    worst = _fill(template["retry"], {"problems": "x" * MAX_PROBLEM_CHARS})
    return estimate_prompt_tokens([{"role": "assistant", "content": ""}, {"role": "user", "content": worst}])
