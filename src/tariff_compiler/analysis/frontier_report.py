"""The frontier models' report ($0, from the committed plans, probe records and runs): two frontier models on the
unchanged retry baseline (B2) under the existing retrieval (BM25 k = 5) and the oracle diagnostic's value pages (uses
the answer key; not a system), beside GLM and DeepSeek on the same instances.

Every row of a condition is on its shared instances: the labels every frontier model that ran in that condition
scored and sent in its subset run. A small model's row covers them only where its committed runs do; a length group
its runs leave out reads "—" for that group and for all instances. A frontier model's other scored instances are
counted and shown apart. Every file read here may be absent (then "not run"). No instance label reaches the summary
or the page.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple

from tariff_compiler.analysis import arms, scorecard
from tariff_compiler.analysis.oracle_report import Paired, Row, pair, rows_of, unsent
from tariff_compiler.analysis.scorecard_page import TUNE_COLUMNS, reasons, tune_value
from tariff_compiler.bench.plan import DEEPSEEK, GLM
from tariff_compiler.devrun import frontier_plans as fp
from tariff_compiler.llm import models
from tariff_compiler.retrieval import oracle
from tariff_compiler.runs import lifecycle, records
from tariff_compiler.runs.preflight import ORACLE_LABEL, RunRefused

SMALL = (GLM, DEEPSEEK)
NAMES = {**fp.NAMES, GLM: "GLM", DEEPSEEK: "DeepSeek"}
SMALL_SETTINGS = {GLM: "reasoning effort low, max_tokens 16384, temperature 0",
                  DEEPSEEK: "reasoning off, max_tokens 4096, temperature 0"}
CONDITIONS = ("bm25_k5", "value_pages")
CONDITION_TITLES = {"bm25_k5": "Existing retrieval (BM25 k = 5)",
                    "value_pages": f"Oracle (value pages) — {ORACLE_LABEL}"}
GROUPS = ("short", "long", "all")
GROUP_TITLES = {"short": "Up to 20k tokens", "long": "Over 20k tokens", "all": "All"}
BM25_RUN = "runs/retrieval-default"
# The small models' committed runs, per condition and length group (B2 rows); a group with no run reads "—".
SMALL_RUNS: dict[str, dict[str, dict[str, str]]] = {
    "bm25_k5": {m: {"short": BM25_RUN, "long": BM25_RUN} for m in SMALL},
    "value_pages": {m: {g: oracle.run_dir(name) for name, c, g, mm in oracle.STEPS if c == "value_pages" and mm == m}
                    for m in SMALL},
}
NO_GROUP_RUN = "the oracle diagnostic ran short documents with DeepSeek only"
NOT_RUN = "not run"
NOT_ON_ROSTER = "not on the roster"
NO_SHARED = "no shared instance"
NOT_SENT_NOTE = "jobs not sent (run stopped or refused); left out"
NOT_HELD_NOTE = "shared instances its runs do not hold; left out"
CLAIM_POINTS = 30
EXTRA_COLUMN = "Calls stopped at max_tokens"


class Source(NamedTuple):
    """A row's model and its runs by length group (a frontier model's subset run covers both)."""

    name: str
    model: str
    runs: Mapping[str, str]
    oracle: bool
    frontier: bool


# --- reading ----------------------------------------------------------------------------------------------------------

def _json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.is_file() else None


def _scored(root: Path, run: str) -> bool:
    return (root / run / "score.json").is_file()


def _status(root: Path, run: str) -> str:
    marker = lifecycle.read_marker(root / run)
    if marker is None:
        return NOT_RUN
    return "completed" if lifecycle.completed(marker) else "started (partial)"


def _model_of(plan: Mapping[str, Any]) -> str:
    return str(plan["calls_per_instance"][0]["model"])


def _row_name(base: str, condition: str, settings: Mapping[str, Any] | None) -> str:
    if base in SMALL:
        name = f"{NAMES[base]}, B2 — {SMALL_SETTINGS[base]}"
    elif settings is None:
        name = f"{NAMES[base]}, B2"
    else:
        name = f"{NAMES[base]}, B2 — {settings['reasoning_label']}, {settings['temperature_label']}"
    return name + (f" — {ORACLE_LABEL}" if condition == "value_pages" else "")


class Cell(NamedTuple):
    """A frontier model's subset run in one condition: its plan (None: not written) and scored B2 rows."""

    base: str
    condition: str
    plan: dict[str, Any] | None
    source: Source
    rows: dict[str, Row]

    @property
    def sent(self) -> set[str]:
        """L(m, c): the labels scored and sent."""
        return {x for x, r in self.rows.items() if r.sent}


def _cell(root: Path, base: str, condition: str) -> Cell:
    plan = _json(root / fp.plan_file(fp.subset_name(condition, base)))
    if plan is None:
        return Cell(base, condition, None, Source(_row_name(base, condition, None), base, {}, False, True), {})
    model, run = _model_of(plan), plan["run_dir"]
    settings = plan["frontier"]["settings"].get(model)
    src = Source(_row_name(base, condition, settings), model, {"short": run, "long": run},
                 condition == "value_pages", True)
    return Cell(base, condition, plan, src, rows_of(root, run, model) if _scored(root, run) else {})


def shared(cells: Sequence[Cell]) -> set[str]:
    """P_c: the intersection of L(m, c) over the frontier models that ran (empty when none ran)."""
    ran = [c.sent for c in cells if c.sent]
    return set.intersection(*ran) if ran else set()


# --- rows -------------------------------------------------------------------------------------------------------------

class Rows:
    """Builds rows over label sets, reading each run once."""

    def __init__(self, root: Path, populations: Mapping[str, set[str]]) -> None:
        self.root, self.populations = root, populations
        self._cards: dict[tuple[str, str], dict[str, scorecard.Card]] = {}

    def cards(self, run: str, model: str) -> dict[str, scorecard.Card]:
        key = (run, model)
        if key not in self._cards:
            extras = scorecard.single_call_extra(run, model)(self.root)
            self._cards[key] = {o.label: scorecard.card(o, scorecard.B2, extras.get(o.label))
                                for o in arms.single_call(run, "B2", model)(self.root)}
        return self._cards[key]

    def split(self, labels: set[str], group: str) -> set[str]:
        return set(labels) if group == "all" else labels & self.populations[group]

    def row(self, src: Source, labels: set[str], group: str) -> dict[str, Any]:
        out: dict[str, Any] = {"name": src.name, "model": src.model, "group": group, "oracle": src.oracle}
        if src.oracle:
            out["label"] = ORACLE_LABEL
        needed = ("short", "long") if group == "all" else (group,)
        if any(g not in src.runs for g in needed):
            return out | {"status": "—", "absent": NO_GROUP_RUN}
        if not labels:
            return out | {"status": NO_SHARED}
        runs = list(dict.fromkeys(src.runs[g] for g in needed))
        if not all(_scored(self.root, r) for r in runs):
            return out | {"status": NOT_RUN}
        mine = {g: self.split(labels, g) for g in needed}
        cards: dict[str, scorecard.Card] = {}
        left: set[str] = set()
        for g in needed:
            run = src.runs[g]
            left |= unsent(self.root, run, src.model) & mine[g]
            by = self.cards(run, src.model)
            cards |= {x: by[x] for x in mine[g] if x in by}
        every = set().union(*mine.values())
        kept = [cards[x] for x in sorted(every) if x in cards and x not in left]
        held = {c.label for c in kept}
        return out | {"status": "scored", "not_sent": len(left), "not_held": len(every - left - cards.keys()),
                      "cell": scorecard.cell(kept, scorecard.B2, counts_only=False),
                      "stopped_at_max_tokens": _length_stops(self.root, runs, src.model, held)}

    def pairs_rows(self, src: Source) -> dict[str, Row] | None:
        """The source's scored B2 rows over both groups, or None when its runs leave out a group or are not scored."""
        if any(g not in src.runs for g in ("short", "long")):
            return None
        runs = list(dict.fromkeys(src.runs.values()))
        if not all(_scored(self.root, r) for r in runs):
            return None
        out: dict[str, Row] = {}
        for g in ("short", "long"):
            out |= {x: r for x, r in rows_of(self.root, src.runs[g], src.model).items()
                    if x in self.populations[g]}
        return out


def _length_stops(root: Path, runs: Sequence[str], model: str, labels: set[str]) -> int:
    """Attempts of the labels' sample-0 jobs that stopped at max_tokens (finish reason length)."""
    return sum(a.get("finish_reason") == "length"
               for run in runs for rec in records.load(root / run)
               if rec["model"] == model and rec.get("sample_index", 0) == 0 and rec["label"] in labels
               for a in rec["attempts"])


# --- the paired sentences ---------------------------------------------------------------------------------------------

def sentence(a_name: str, b_name: str, p: Paired) -> str:
    """The report rule's sentence for one pair (``a`` against ``b``), in exact arithmetic."""
    if p.n == 0:
        return "no paired instance"
    d = Fraction(100 * (p.a - p.b), p.n)
    if abs(d) >= CLAIM_POINTS:
        hi, lo, x, y = (a_name, b_name, p.a, p.b) if d > 0 else (b_name, a_name, p.b, p.a)
        return (f"{hi} is better than {lo} here: {x} against {y} correct of {p.n} paired dev instances, "
                f"{float(abs(d)):.1f} points (exploratory, no test).")
    return (f"{a_name} and {b_name}: {p.a} and {p.b} correct of {p.n}, {float(d):+.1f} points; under 30 points, "
            "no claim either way.")


def _pair_entry(a: Source, b: Source, ra: Mapping[str, Row] | None, rb: Mapping[str, Row] | None,
                labels: set[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"a": NAMES[fp.base_of(a.model)], "b": NAMES[fp.base_of(b.model)]}
    if ra is None or rb is None:
        why = NO_GROUP_RUN if any(len(s.runs) < 2 for s in (a, b) if not s.frontier) else NOT_RUN
        return out | {"absent": why}
    both = sorted(x for x in labels if x in ra and x in rb and ra[x].sent and rb[x].sent)
    p = pair(ra, rb, both)
    d = round(float(Fraction(100 * (p.a - p.b), p.n)), 4) if p.n else None
    return out | {"n": p.n, "a_correct": p.a, "b_correct": p.b, "a_only": p.a_only, "b_only": p.b_only,
                  "difference_points": d, "sentence": sentence(out["a"], out["b"], p)}


# --- sections other than the rows -------------------------------------------------------------------------------------

def _settings(root: Path, probe_plan: Mapping[str, Any] | None, cells: Sequence[Cell]) -> dict[str, Any]:
    probes = fp.read_probes(root, probe_plan) if probe_plan is not None else {}
    try:
        choices: dict[str, fp.Choice] = fp.choose_models(probe_plan, probes) if probe_plan is not None else {}
        refused = None
    except RunRefused as e:
        choices, refused = {}, e.reason
    out: dict[str, Any] = {"refused": refused, "models": {}}
    for m in fp.MODELS:
        price = models.ROSTER.get(m)  # None until the model joins the roster
        c = choices.get(m)
        subset = next((cl.plan for cl in cells if cl.base == m and cl.plan is not None), None)
        if subset is not None:
            sid = _model_of(subset)
            labels = subset["frontier"]["settings"][sid]
        elif c is not None and c.variant is not None:
            sid, labels = c.model_id, c.labels
        else:
            sid, labels = None, None
        entries = [e for e in (probe_plan or {}).get("probes", []) if fp.base_of(e["model"]) == m]
        out["models"][m] = {
            "name": NAMES[m], "model_run": sid, "batch": sid is not None and sid != m,
            "on_roster": price is not None, "endpoint": None if price is None else price.endpoint,
            "provider": None if price is None else price.provider_name,
            "usd_per_m_in": None if price is None else price.usd_per_m_in,
            "usd_per_m_out": None if price is None else price.usd_per_m_out,
            "reasoning_label": None if labels is None else labels["reasoning_label"],
            "temperature_label": fp.temperature_label(fp.TEMPERATURE[m]),
            "excluded": [] if c is None else list(c.excluded),
            "probes": [_probe(e, probes.get(e["out"])) for e in entries]}
    return out


def _probe(entry: Mapping[str, Any], rec: Mapping[str, Any] | None) -> dict[str, Any]:
    out = {"model": entry["model"], "variant": entry["variant"]}
    if rec is None:
        return out | {"status": NOT_RUN}
    return out | {"status": "made", "ok": bool(rec.get("ok")), "served_by": rec.get("served_by"),
                  "latency_s": rec.get("latency_s"), "reasoning_tokens": rec.get("reasoning_tokens"),
                  "charged_usd": rec.get("charged_usd"), "problems": list(rec.get("problems") or [])}


def _representative(root: Path) -> list[dict[str, Any]]:
    out = []
    for name in fp.REPRESENTATIVE_NAMES:
        plan = _json(root / fp.plan_file(name))
        base = fp.GEMINI if name.endswith(fp.SHORT[fp.GEMINI]) else fp.SOL
        condition = fp.CONDITIONS[name.split("-")[2]]
        entry: dict[str, Any] = {"name": name, "model": NAMES[base], "condition": condition}
        if plan is None:
            out.append(entry | {"status": NOT_RUN})
            continue
        run, model = plan["run_dir"], _model_of(plan)
        entry["status"] = _status(root, run)
        rows = rows_of(root, run, model) if _scored(root, run) else None
        recs = {r["label"]: r for r in records.load(root / run) if r["model"] == model}
        groups = {}
        for g, rep in plan["frontier"]["representative"].items():
            atts = (recs.get(rep["label"]) or {}).get("attempts", [])
            oks = [a for a in atts if a.get("status") == "ok"]
            price = models.price_for(model)
            groups[g] = {
                "calls": sum(a.get("status") in ("ok", "failed") for a in atts),
                "stop": sum(a.get("finish_reason") == "stop" for a in atts),
                "length": sum(a.get("finish_reason") == "length" for a in atts),
                "charged_usd": round(sum(float(a.get("charged_usd") or 0.0) for a in atts), 6),
                "list_usd": round(sum(price.usage_usd(a.get("prompt_tokens") or 0, a.get("completion_tokens") or 0)
                                      for a in oks), 6),
                "final_correct": None if rows is None or rep["label"] not in rows else int(rows[rep["label"]].correct)}
        out.append(entry | {"groups": groups})
    return out


def _sizing(cells: Sequence[Cell]) -> dict[str, Any] | None:
    plan = next((c.plan for c in cells if c.plan is not None and "sizing" in c.plan), None)
    if plan is None:
        return None
    s = plan["sizing"]
    keep = ("available_usd", "probe_spend_usd", "representative_spend_usd", "margin", "cells",
            "excluded_after_representative", "cap_refused_jobs", "output_cap_rule", "batch_switched", "sets", "chosen",
            "anecdotal", "sequence")
    return {k: s[k] for k in keep if k in s}


def _runs(root: Path) -> list[dict[str, Any]]:
    out = []
    for name in (*fp.REPRESENTATIVE_NAMES, *fp.SUBSET_NAMES):
        plan = _json(root / fp.plan_file(name))
        if plan is None:
            out.append({"name": name, "plan": fp.plan_file(name), "written": False, "status": NOT_RUN})
            continue
        marker = lifecycle.read_marker(root / plan["run_dir"]) or {}
        summary = _json(root / plan["run_dir"] / "summary.json")
        charged = None if summary is None else round(sum(float(m.get("charged_usd") or 0.0)
                                                         for m in summary.get("by_model", {}).values()), 6)
        out.append({"name": name, "plan": fp.plan_file(name), "written": True,
                    "status": _status(root, plan["run_dir"]), "scored": _scored(root, plan["run_dir"]),
                    "cached_jobs": marker.get("cached_jobs"), "worst_case_usd": plan["worst_case_usd"]["total"],
                    "sized_usd": (plan.get("sizing") or {}).get("sized_usd"), "charged_usd": charged})
    return out


# --- the summary ------------------------------------------------------------------------------------------------------

def _populations(root: Path) -> dict[str, set[str]]:
    out = {}
    for g, rel in (("short", fp.SHORT_POP), ("long", fp.LONG_POP)):
        plan = _json(root / rel)
        out[g] = set() if plan is None else {i["label"] for i in plan["instances"]}
    return out


def _small_source(m: str, condition: str) -> Source:
    return Source(_row_name(m, condition, None), m, SMALL_RUNS[condition][m], condition == "value_pages", False)


def _condition(rows: Rows, cells: Sequence[Cell], condition: str) -> dict[str, Any]:
    P = shared(cells)
    smalls = [_small_source(m, condition) for m in SMALL]
    tables = {g: [rows.row(c.source, rows.split(P, g), g) if c.sent else
                  {"name": c.source.name, "model": c.source.model, "group": g, "oracle": c.source.oracle,
                   "status": NOT_RUN} for c in cells] + [rows.row(s, rows.split(P, g), g) for s in smalls]
              for g in GROUPS}
    outside, own = {}, {}
    for c in cells:
        if not c.sent:
            continue
        extra = c.sent - P
        outside[c.base] = {"k": len(extra), "correct": sum(c.rows[x].correct for x in extra)}
        if extra:
            own[c.base] = [rows.row(s, c.sent, "all") for s in (c.source, *smalls)]
    pair_rows = {c.source.model: c.rows if c.sent else None for c in cells}
    pair_rows |= {s.model: rows.pairs_rows(s) for s in smalls}
    pairs = [_pair_entry(c.source, s, pair_rows[c.source.model], pair_rows[s.model], P)
             for c in cells for s in smalls]
    if len(cells) == 2:
        a, b = cells
        pairs.append(_pair_entry(a.source, b.source, pair_rows[a.source.model], pair_rows[b.source.model], P))
    return {"title": CONDITION_TITLES[condition], "shared_n": len(P), "ran": [c.base for c in cells if c.sent],
            "outside": {b: o["k"] for b, o in outside.items()}, "outside_correct": {b: o["correct"]
                                                                                   for b, o in outside.items()},
            "groups": tables, "own_instances": own, "pairs": pairs}


def summarize(root: Path) -> dict[str, Any]:
    probe_plan = _json(root / fp.PROBE_PLAN)
    cells = {c: [_cell(root, m, c) for m in fp.MODELS] for c in CONDITIONS}
    rows = Rows(root, _populations(root))
    all_cells = [cl for cs in cells.values() for cl in cs]
    return {
        "label": "dev", "oracle_label": ORACLE_LABEL, "report_rule": fp.REPORT_RULE,
        "measures": [{"key": k, "name": nm, "definition": d} for k, nm, d in scorecard.MEASURES],
        "settings": _settings(root, probe_plan, all_cells),
        "representative": _representative(root),
        "sizing": _sizing(all_cells),
        "conditions": {c: _condition(rows, cs, c) for c, cs in cells.items()},
        "existing_retrieval_ran": [c.base for c in cells["bm25_k5"] if c.rows],
        "runs": _runs(root),
    }


# --- the page ---------------------------------------------------------------------------------------------------------

INTRO = ("Dev tune instances only. Exploratory: the same tune instances informed earlier choices, and there is no "
         "multiplicity correction. Counts with Wilson 95% intervals on the instance count; no test. Small models' "
         f"settings: GLM {SMALL_SETTINGS[GLM]}; DeepSeek {SMALL_SETTINGS[DEEPSEEK]}. Written by "
         "`uv run utc dev-frontier-report` from the committed plans, probe records and runs at $0.")


def _line(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(cols: Sequence[str]) -> list[str]:
    return [_line(cols), _line(["---"] * len(cols))]


def _usd(x: Any, fmt: str = ".6f") -> str:
    return "—" if x is None else f"${x:{fmt}}"


def _val(x: Any) -> str:
    return "—" if x is None else str(x)


def _settings_page(s: Mapping[str, Any]) -> list[str]:
    lines = _table(["Model", "Id run", "Endpoint", "Provider", "$/M in", "$/M out", "Reasoning", "Temperature",
                    "Excluded"])
    probes = _table(["Model id", "Variant", "Status", "Ok", "Served by", "Latency s", "Reasoning tokens", "Charged $"])
    for m in s["models"].values():
        run = NOT_RUN if m["model_run"] is None else f"`{m['model_run']}` ({':batch' if m['batch'] else 'standard'})"
        where = [f"`{m['endpoint']}`", m["provider"], f"{m['usd_per_m_in']:g}", f"{m['usd_per_m_out']:g}"] \
            if m["on_roster"] else [NOT_ON_ROSTER] * 4
        lines.append(_line([m["name"], run, *where, _val(m["reasoning_label"]), m["temperature_label"],
                            ", ".join(m["excluded"]) or "—"]))
        for p in m["probes"]:
            made = p["status"] != NOT_RUN
            probes.append(_line([f"`{p['model']}`", p["variant"], p["status"],
                                 ("yes" if p["ok"] else "no") if made else "—", _val(p.get("served_by")),
                                 _val(p.get("latency_s")), _val(p.get("reasoning_tokens")),
                                 _usd(p.get("charged_usd"))]))
    note = [] if s["refused"] is None else ["", f"The settings rule is not applied yet: {s['refused']}."]
    return [*lines, *note, "", "Probes:", "", *probes]


def _representative_page(reps: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = _table(["Plan", "Model", "Condition", "Group", "Status", "Calls", "Stop", "Length", "Charged $",
                    "List $", "Final correct"])
    for r in reps:
        head = [f"`{r['name']}`", r["model"], r["condition"]]
        if "groups" not in r:
            lines.append(_line([*head, "—", r["status"], *["—"] * 6]))
            continue
        for g, x in r["groups"].items():
            lines.append(_line([*head, g, r["status"], str(x["calls"]), str(x["stop"]), str(x["length"]),
                                _usd(x["charged_usd"]), _usd(x["list_usd"]),
                                "—" if x["final_correct"] is None else f"{x['final_correct']}/1"]))
    return lines


def _sizing_page(s: Mapping[str, Any] | None) -> list[str]:
    if s is None:
        return [f"{NOT_RUN.capitalize()}: no subset plan is written."]
    lines = [f"- Available: {_usd(s['available_usd'])} (probes {_usd(s['probe_spend_usd'])}, representative "
             f"{_usd(s['representative_spend_usd'])}); margin {s['margin']}.",
             f"- Output-cap rule: {json.dumps(s['output_cap_rule'])}; batch switch: {json.dumps(s['batch_switched'])}.",
             f"- Left out after the representative runs: {json.dumps(s['excluded_after_representative'])}; jobs with a "
             f"call refused by its own cap: {s['cap_refused_jobs']}.",
             f"- Anecdotal: {'yes' if s['anecdotal'] else 'no'}.", "", *_table(["Model", "Condition", "Short job $",
                                                                                "Long job $", "Chosen N"])]
    for m, by in s["cells"].items():
        for c, v in by.items():
            lines.append(_line([NAMES[m], c, _usd(v["short_usd"]), _usd(v["long_usd"]),
                                _val(s["chosen"].get(m, {}).get(c))]))
    lines += ["", *_table(["Set (cells dropped)", "N"])]
    lines += [_line(["; ".join(f"{NAMES[m]} {c}" for m, c in st["drops"]) or "every cell", str(st["n"])])
              for st in s["sets"]]
    lines += ["", "Sequence: " + ", ".join(f"`{q['name']}` ({_usd(q['sized_usd'])})" for q in s["sequence"]) + "."]
    return lines


def _rows_table(rows: Sequence[Mapping[str, Any]], names: Mapping[str, str], keys: list[str]) -> list[str]:
    lines = _table(["Row", "n", *(col for col, _ in TUNE_COLUMNS), EXTRA_COLUMN])
    width = 1 + len(TUNE_COLUMNS) + 1
    notes: list[str] = []
    for r in rows:
        if "cell" not in r:
            lines.append(_line([r["name"], r["status"], *["—"] * (width - 1)]))
            if "absent" in r:
                notes.append(f"- {r['name']}: {r['absent']}")
            continue
        c = r["cell"]
        lines.append(_line([r["name"], str(c["n"]), *(tune_value(c, key) for _, key in TUNE_COLUMNS),
                            str(r["stopped_at_max_tokens"])]))
        if r["not_sent"]:
            notes.append(f"- {r['name']}: {r['not_sent']} {NOT_SENT_NOTE}")
        if r["not_held"]:
            notes.append(f"- {r['name']}: {r['not_held']} {NOT_HELD_NOTE}")
    lines += reasons([(r["name"], r["cell"]) for r in rows if "cell" in r], keys, names)
    if notes:
        lines += ["", "Rows with no number, and instances left out:", "", *notes]
    return lines


def _condition_page(c: Mapping[str, Any], names: Mapping[str, str], keys: list[str]) -> list[str]:
    lines = [f"Shared instances: {c['shared_n']}."]
    for g in GROUPS:
        lines += ["", f"### {GROUP_TITLES[g]}", "", *_rows_table(c["groups"][g], names, keys)]
    for base, k in c["outside"].items():
        lines += ["", f"Outside the shared instances: {NAMES[base]} scored {k} more "
                      f"({c['outside_correct'][base]} correct)."]
    for base, rows in c["own_instances"].items():
        lines += ["", f"#### {NAMES[base]}'s own instances (not the shared set; not compared with the other frontier "
                      "model)", "", *_rows_table(rows, names, keys)]
    return lines


def _headline(conds: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines: list[str] = []
    for c in conds.values():
        lines += [f"**{c['title']}**: {c['shared_n']} shared instances.", "",
                  *_table(["Row", "Final correct", "$ / correct"])]
        for r in c["groups"]["all"]:
            cell = r.get("cell")
            lines.append(_line([r["name"], *([tune_value(cell, "final_accuracy"), tune_value(cell, "usd_per_correct")]
                                             if cell is not None else [r["status"], "—"])]))
        lines.append("")
    return lines[:-1]


def _pairs_page(conds: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines: list[str] = []
    for c in conds.values():
        lines += [f"**{c['title']}**", "", *_table(["A", "B", "n", "A correct", "B correct", "A only", "B only",
                                                    "Difference (points)"])]
        said = []
        for p in c["pairs"]:
            if "absent" in p:
                lines.append(_line([p["a"], p["b"], p["absent"], *["—"] * 5]))
                continue
            d = p["difference_points"]
            lines.append(_line([p["a"], p["b"], str(p["n"]), str(p["a_correct"]), str(p["b_correct"]),
                                str(p["a_only"]), str(p["b_only"]), "—" if d is None else f"{d:+.1f}"]))
            said.append(f"- {p['sentence']}")
        lines += ["", *said, ""] if said else [""]
    return lines[:-1]


def _runs_page(runs: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = _table(["Plan", "Status", "Scored", "Cached jobs", "Worst case $", "Sized $", "Charged $"])
    for r in runs:
        if not r["written"]:
            lines.append(_line([f"`{r['plan']}`", f"{NOT_RUN} (no plan)", *["—"] * 5]))
            continue
        lines.append(_line([f"`{r['plan']}`", r["status"], "yes" if r["scored"] else "no", _val(r["cached_jobs"]),
                            _usd(r["worst_case_usd"]), _usd(r["sized_usd"]), _usd(r["charged_usd"])]))
    return lines


def render(s: Mapping[str, Any]) -> str:
    names = {m["key"]: m["name"] for m in s["measures"]}
    keys = [m["key"] for m in s["measures"]]
    conds = s["conditions"]
    lines = ["# Frontier models on the unchanged harness (dev)", "", INTRO, "", f"**Report rule.** {s['report_rule']}",
             "", "## Settings", "", *_settings_page(s["settings"]),
             "", "## Representative tariffs", "", *_representative_page(s["representative"]),
             "", "## Subset sizing", "", *_sizing_page(s["sizing"])]
    for c in CONDITIONS:
        lines += ["", f"## {conds[c]['title']}", "", *_condition_page(conds[c], names, keys)]
    lines += ["", "## Headline (all instances)", "", *_headline(conds),
              "", "## Paired", "", *_pairs_page(conds),
              "", "## Runs", "", *_runs_page(s["runs"])]
    return "\n".join(lines) + "\n"


__all__ = ["Cell", "Rows", "Source", "render", "sentence", "shared", "summarize"]
