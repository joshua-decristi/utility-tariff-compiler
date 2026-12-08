"""``docs/dev-scorecard.md`` from the scorecard summary alone: every number and reason on the page is read from it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tariff_compiler.runs.stats import exact_pct

INTRO = ("Every number here is dev: tune instances with Wilson 95% intervals on the instance count (not clustered by "
         "utility); the dev holdout as counts only. Written by `uv run utc dev-scorecard` from the committed runs at "
         "$0; nothing is re-scored. $ is list price from the reported usage, cached calls counted.")
GROUP_TITLES = {"short": "Up to 20k tokens", "long": "Over 20k tokens", "all": "All"}
# (column, measure key) of a group table after Arm and n; right_to_wrong and incorrect_accepted_of_all ride beside
# correction and incorrect accepted
TUNE_COLUMNS = (("First-attempt accuracy", "first_accuracy"), ("Final accuracy", "final_accuracy"),
                ("Error detection", "error_detection"), ("False flags", "false_flag"),
                ("Correction (right→wrong)", "correction"), ("Incorrect accepted (of all)", "incorrect_accepted"),
                ("Runnable", "runnable"), ("Accepted", "accepted"), ("$ / compilation", "usd_per_instance"),
                ("$ / correct", "usd_per_correct"))
HOLDOUT_COLUMNS = (("First correct", "first_accuracy"), ("Final correct", "final_accuracy"),
                   ("Wrong first flagged", "error_detection"), ("Right first flagged", "false_flag"),
                   ("Corrected", "correction"), ("Incorrect accepted", "incorrect_accepted"),
                   ("Runnable", "runnable"), ("Accepted", "accepted"))


def _line(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(cols: list[str]) -> list[str]:
    return [_line(cols), _line(["---"] * len(cols))]


def arm_name(a: Mapping[str, Any], groups: Mapping[str, str]) -> str:
    """The arm's name and the documents it ran on (two arms can share a name across populations)."""
    return f"{a['name']} ({groups[a['population']]})"


def _left(m: Mapping[str, Any]) -> str:
    return f" · {m['left_out']} left out" if m.get("left_out") else ""


def _tune_value(c: Mapping[str, Any], key: str) -> str:
    m = c[key]
    if "absent" in m:
        return "—"
    if "usd" in m:
        return f"${m['usd']:.6f}"
    text = exact_pct(m)
    if key == "correction" and isinstance(c["right_to_wrong"], int):
        text += f" · r→w {c['right_to_wrong']}"
    if key == "incorrect_accepted" and "absent" not in (of_all := c["incorrect_accepted_of_all"]):
        text += f" · {of_all['k']} of {of_all['n']}"
    return text + _left(m)


def _holdout_value(c: Mapping[str, Any], key: str) -> str:
    m = c[key]
    return "—" if "absent" in m else f"{m['k']}/{m['n']}" + _left(m)


def _reasons(rows: list[tuple[str, Mapping[str, Any]]], keys: list[str], names: Mapping[str, str]) -> list[str]:
    """One bullet per distinct reason for a dash or a left-out count, in first-seen order (arms, then measures)."""
    seen: dict[str, dict[str, list[str]]] = {}
    for arm, c in rows:
        for key in keys:
            m = c[key]
            if not isinstance(m, dict):
                continue
            for reason in [m["absent"]] if "absent" in m else m.get("left_out_because", []):
                measures = seen.setdefault(reason, {}).setdefault(arm, [])
                if names[key] not in measures:
                    measures.append(names[key])
    if not seen:
        return []
    return ["", "Dashes and left-out instances:", "",
            *(f"- {reason}: " + "; ".join(f"{arm} ({', '.join(ms)})" for arm, ms in by_arm.items())
              for reason, by_arm in seen.items())]


def render(s: Mapping[str, Any]) -> str:
    groups, arms = s["groups"], s["arms"]
    names = {m["key"]: m["name"] for m in s["measures"]}
    keys = [m["key"] for m in s["measures"]]
    lines = ["# Dev scorecard", "", INTRO, "", "## Measures", ""]
    lines += [f"- **{m['name']}**: {m['definition']}." for m in s["measures"]]
    lines += ["", "## Definitions", "", *_table(["Arm", "First output", "Final output", "Flagged", "Accepted"])]
    for a in arms.values():
        d = a["definitions"]
        lines.append(_line([arm_name(a, groups), d["first_output"], d["final_output"],
                            d["flagged"] if d["flagged"] is not None else f"— ({d['no_check']})",
                            d["accepted"] if d["accepted"] is not None else f"— ({d['no_abstain']})"]))
    for g, title in GROUP_TITLES.items():
        lines += ["", f"## {title} (dev, tune)", "", *_table(["Arm", "n", *(col for col, _ in TUNE_COLUMNS)])]
        rows = [(arm_name(a, groups), a["tune"][g]) for a in arms.values()]
        lines += [_line([name, str(c["n"]), *(_tune_value(c, key) for _, key in TUNE_COLUMNS)]) for name, c in rows]
        lines += _reasons(rows, keys, names)
    lines += ["", "## Holdout (dev, counts only)", "",
              *_table(["Arm", "Source", "n", *(col for col, _ in HOLDOUT_COLUMNS)])]
    rows = [(arm_name(a, groups), a["holdout"]) for a in arms.values()]
    for a, (name, c) in zip(arms.values(), rows, strict=True):
        lines.append(_line([name, f"`{a.get('holdout_run', a['source'])}`", str(c["n"]),
                            *(_holdout_value(c, key) for _, key in HOLDOUT_COLUMNS)]))
    lines += _reasons(rows, [k for k in keys if not k.startswith("usd")], names)
    return "\n".join(lines) + "\n"
