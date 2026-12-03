"""The README quotes results and names commands; neither may be typed by hand.

Its arms table must equal, cell for cell, the arms of the committed rehearsal summary it names, so a number in it can
only come from that file, and an arm whose run fell short of its plan is labelled partial there; no result-shaped number may appear anywhere else in it. The headline and "what didn't work"
are the owner's and hold only their placeholder. Its ``utc`` commands must be subcommands the CLI actually has.
"""

from __future__ import annotations

import json
import re

import pytest

from tariff_compiler import cli, paths
from tariff_compiler.runs.stats import exact_pct

README = paths.ROOT / "README.md"
SOURCE = "runs/dev-rehearsal/summary.json"
BEGIN = f"<!-- arms: from {SOURCE}, checked by tests/test_readme.py -->"
END = "<!-- end arms -->"
POPULATION = {"short": "up to 20k tokens", "long": "over 20k tokens", "all": "every dev instance"}
PLACEHOLDER = "_Left empty on purpose: the owner writes this section._"


def _n(a: dict) -> str:
    """An arm's n; a run that scored fewer tune instances than its committed plan named says so."""
    assert a["partial"] == (a["n"] < a["planned"]), a["name"]
    return f"{a['n']} of {a['planned']} planned, partial" if a["partial"] else str(a["n"])


def _source_table() -> str:
    arms = json.loads((paths.ROOT / SOURCE).read_text())["arms"]
    out = ["| Arm | Architecture | Documents | n | Correct @ full coverage (dev) | $ / instance (dev) |",
           "| --- | --- | --- | --- | --- | --- |"]
    out += [f"| {a['name']} | {a['architecture']} | {POPULATION[a['population']]} | {_n(a)} | "
            f"{exact_pct(a['correct_at_full_coverage'])} | ${a['usd_per_instance']:.6f} |" for a in arms.values()]
    return "\n".join(out)


def _split_readme() -> tuple[str, str]:
    text = README.read_text()
    assert text.count(BEGIN) == 1 and text.count(END) == 1, "README needs exactly one marked arms block"
    head, rest = text.split(BEGIN)
    block, tail = rest.split(END)
    return block.strip(), head + tail


def test_readme_arms_table_is_the_committed_rehearsal_summary_row_for_row():
    block, _ = _split_readme()
    assert block == _source_table(), f"README arms differ from {SOURCE}; copy them again"


def test_readme_has_no_result_number_outside_the_quoted_block():
    # The shapes a typed result takes: a rate (63.5%), a count over a total (47/74) and a spend ($0.19). Plain
    # integers are not refused, since versions, counts of files and "$0" (nothing spent) are not results.
    _, rest = _split_readme()
    assert not re.findall(r"\d+(?:\.\d+)?%|\b\d+/\d+\b|\$\d+\.\d", rest)


def test_the_owners_sections_hold_only_their_placeholder_and_the_chart_is_the_committed_one():
    text = README.read_text()
    for heading in ("## Headline", "## What didn't work"):
        body = text.split(heading + "\n", 1)[1].split("\n## ", 1)[0].strip()
        assert body == PLACEHOLDER, heading
    charts = re.findall(r"!\[[^]]*\]\(([^)]+)\)", text)
    assert charts == ["docs/dev-rehearsal-cost-quality.svg"] and (paths.ROOT / charts[0]).is_file()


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
