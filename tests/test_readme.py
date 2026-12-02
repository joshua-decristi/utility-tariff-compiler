"""The README quotes results and names commands; neither may be typed by hand.

Its results table must equal, cell for cell, the chosen columns of the committed results file it names, so a number
in it can only come from that file. Its ``utc`` commands must be subcommands the CLI actually has.
"""

from __future__ import annotations

import re

import pytest

from tariff_compiler import cli, paths

README = paths.ROOT / "README.md"
SOURCE = "docs/m4-dev-results.md"
COLUMNS = ["Config", "n", "Correct @ full coverage", "Hard-fail", "$ / instance"]
BEGIN = f"<!-- results: columns of {SOURCE}, checked by tests/test_readme.py -->"
END = "<!-- end results -->"


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _source_table() -> str:
    lines = (paths.ROOT / SOURCE).read_text().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("| Config | n |"))
    header = _cells(lines[start])
    idx = [header.index(c) for c in COLUMNS]
    rows = []
    for ln in lines[start + 2:]:
        if not ln.startswith("|"):
            break
        cells = _cells(ln)
        rows.append([cells[i] for i in idx])
    out = ["| " + " | ".join(COLUMNS) + " |", "|" + " --- |" * len(COLUMNS)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _split_readme() -> tuple[str, str]:
    text = README.read_text()
    assert text.count(BEGIN) == 1 and text.count(END) == 1, "README needs exactly one marked results block"
    head, rest = text.split(BEGIN)
    block, tail = rest.split(END)
    return block.strip(), head + tail


def test_readme_results_table_is_the_committed_results_file_column_for_column():
    block, _ = _split_readme()
    assert block == _source_table(), f"README results differ from {SOURCE}; copy the columns {COLUMNS} again"


def test_readme_has_no_result_number_outside_the_quoted_block():
    # The shapes a typed result takes: a rate (63.5%), a count over a total (47/74) and a spend ($0.19). Plain
    # integers are not refused, since versions, counts of files and "$0" (nothing spent) are not results.
    _, rest = _split_readme()
    assert not re.findall(r"\d+(?:\.\d+)?%|\b\d+/\d+\b|\$\d+\.\d", rest)


def _named_commands(text: str) -> set[str]:
    """Every command name the README gives, taken without asking the CLI which names exist.

    Two places name commands: each ``uv run utc X`` line, and the prose after the code block in the Commands section,
    where every backticked token is a command (written ``X`` or ``utc X``) unless it is a path or an environment
    setting. Filtering by the CLI's own list here would make the subset check below unable to fail.
    """
    named = set(re.findall(r"uv run utc ([a-z0-9-]+)", text))
    section = text.split("## Commands", 1)[1].split("\n## ", 1)[0]
    prose = section.split("```")[-1]
    for token in re.findall(r"`([^`]+)`", prose):
        if "/" in token or "=" in token:
            continue
        named.add(token.removeprefix("utc "))
    return named - {"--help"}


def test_the_command_reader_reports_names_the_cli_lacks():
    text = (
        "uv run utc ledger\nuv run utc nosuch   # x\n## Commands\n```bash\nuv run utc ledger\n```\n"
        "Rebuild with (`utc snapshotx`, `probez`). Set `UTC_ALLOW_PAID=1`; see `docs/adr/`.\n## License\n"
    )
    assert _named_commands(text) == {"ledger", "nosuch", "snapshotx", "probez"}


def test_every_utc_command_in_the_readme_exists(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    choices = set(re.search(r"\{([^}]*)\}", capsys.readouterr().out).group(1).split(","))
    named = _named_commands(README.read_text())
    assert named and named <= choices, sorted(named - choices)
