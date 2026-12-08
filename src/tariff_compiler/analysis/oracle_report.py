"""The oracle diagnostic's report ($0, from the committed runs and plan files): the retry baseline (B2) given the
answer key's pages, beside BM25 k = 5 and the whole document, on the oracle plans' populations; the pre-stated
decision rule evaluated; BM25's recall of the answer key's pages on long documents, copied from the recall file.

Every oracle row uses the answer key and is not a system (``preflight.ORACLE_LABEL``). The populations are the oracle
plans' instances (long: step 1's, short: step 5's), so no holdout instance enters a row. The per-instance page lists
are never read here: an oracle row's pages sent come from its plan's totals. No instance label reaches the summary.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple

from tariff_compiler.analysis import arms, scorecard
from tariff_compiler.analysis.scorecard_page import TUNE_COLUMNS, reasons, tune_value
from tariff_compiler.analysis.stats import mcnemar_exact
from tariff_compiler.bench.plan import DEEPSEEK, GLM
from tariff_compiler.retrieval import oracle, query
from tariff_compiler.runs import lifecycle, records
from tariff_compiler.runs.preflight import ORACLE_LABEL
from tariff_compiler.runs.stats import exact_pct

MODELS = (GLM, DEEPSEEK)
MODEL_NAMES = {GLM: "GLM", DEEPSEEK: "DeepSeek"}
CONDITION_NAMES = {"value_pages": "value pages", "region": "region"}
BM25_RUN, WHOLE_LONG_RUN, WHOLE_SHORT_RUN = "runs/retrieval-default", "runs/long-dev", "runs/m3-dev"
BM25_PLAN = "prereg/retrieval-default-plan.json"
RECALL = "runs/dev-retrieval/recall.json"
NOT_SENT = ("not_sent", "refused")  # a first attempt with one of these statuses: nothing was sent
NOT_RUN = "not run"
WHOLE_DS_LONG_ABSENT = "dropped by the long-document plan's shrink rule; never run"
NOT_RUN_YET, NONE_ELIGIBLE = "the oracle runs have not run", "no condition has both models scored"
THRESHOLD_POINTS = 10


class Row(NamedTuple):
    """One instance's B2 job of one run and model: final output correct; first attempt sent."""

    correct: bool
    sent: bool


class Paired(NamedTuple):
    """Two rows over the same instances: n instances, a and b correct, a_only and b_only the discordant counts."""

    n: int
    a: int
    b: int
    a_only: int
    b_only: int


class Source(NamedTuple):
    """A report row. ``step``: the oracle step's name (an oracle row); ``arm``: the scorecard arm of a base row;
    neither: a row with no run (``absent`` says why). ``run``: the run whose B2 rows and call records it reads."""

    name: str
    model: str
    condition: str  # value_pages | region | bm25_k5 | whole_document
    run: str
    step: str | None = None
    arm: str | None = None
    absent: str = ""


def _oracle_source(step: str, condition: str, model: str) -> Source:
    return Source(f"{CONDITION_NAMES[condition].capitalize()}, B2 {MODEL_NAMES[model]} — {ORACLE_LABEL}", model,
                  condition, oracle.run_dir(step), step=step)


_STEPS = {name: (condition, group, model) for name, condition, group, model in oracle.STEPS}
LONG_STEP, SHORT_STEP = oracle.STEPS[0][0], oracle.STEPS[4][0]  # their plans name the long and short populations
LONG_ROWS = (
    *(_oracle_source(name, c, m) for name, c, g, m in oracle.STEPS if g == "long"),
    Source("BM25 k = 5, B2 GLM", GLM, "bm25_k5", BM25_RUN, arm="retrieval-glm-all"),
    Source("BM25 k = 5, B2 DeepSeek", DEEPSEEK, "bm25_k5", BM25_RUN, arm="retrieval-deepseek-all"),
    Source("Whole document, B2 GLM", GLM, "whole_document", WHOLE_LONG_RUN, arm="b2-glm-long"),
    Source("Whole document, B2 DeepSeek", DEEPSEEK, "whole_document", WHOLE_LONG_RUN, absent=WHOLE_DS_LONG_ABSENT),
)
SHORT_ROWS = (
    *(_oracle_source(name, c, m) for name, c, g, m in oracle.STEPS if g == "short"),
    Source("BM25 k = 5, B2 DeepSeek", DEEPSEEK, "bm25_k5", BM25_RUN, arm="retrieval-deepseek-all"),
    Source("Whole document, B2 DeepSeek", DEEPSEEK, "whole_document", WHOLE_SHORT_RUN, arm="b2-deepseek-short"),
)


# --- per-instance rows of a run ---------------------------------------------------------------------------------------

def _b2(root: Path, run: str, model: str) -> list[dict[str, Any]]:
    return [r for r in arms.items(root, run) if r.get("baseline") == "B2" and r.get("model") == model]


def _sent(row: Mapping[str, Any]) -> bool:
    status = row.get("attempt_status") or []
    return bool(status) and status[0] not in NOT_SENT


def unsent(root: Path, run: str, model: str) -> set[str]:
    """Labels of the run's B2 jobs of ``model`` whose first attempt was not sent or was refused (a stopped run, a
    refusal): nothing was sent, so they are left out of a row."""
    return {r["label"] for r in _b2(root, run, model) if not _sent(r)}


def rows_of(root: Path, run: str, model: str) -> dict[str, Row]:
    """The run's scored B2 rows of ``model``, by label."""
    return {r["label"]: Row(r["status"] == "correct", _sent(r))
            for r in _b2(root, run, model) if r["status"] in arms.SCORED}


# --- the decision rule ------------------------------------------------------------------------------------------------

def pair(a: Mapping[str, Row], b: Mapping[str, Row], labels: list[str]) -> Paired:
    """Row maps ``a`` and ``b`` compared on ``labels`` (each scored in both)."""
    return Paired(len(labels), sum(a[x].correct for x in labels), sum(b[x].correct for x in labels),
                  sum(a[x].correct and not b[x].correct for x in labels),
                  sum(b[x].correct and not a[x].correct for x in labels))


def condition_pairs(oracle_rows: Mapping[str, Mapping[str, Row]], bm25: Mapping[str, Mapping[str, Row]],
                    population: set[str]) -> tuple[dict[str, Paired | None], int]:
    """One condition against BM25 k = 5, per model, on the paired instances: the population's labels scored in
    every row (the condition's runs that were scored, and BM25 on both models) and sent in all of them. A model whose
    oracle run has no row gets None. Also returns how many were left out because some row's job was not sent."""
    maps = [m for m in (*(oracle_rows.get(x) or {} for x in MODELS), *(bm25.get(x) or {} for x in MODELS)) if m]
    scored = sorted(x for x in population if all(x in m for m in maps))
    paired = [x for x in scored if all(m[x].sent for m in maps)]
    out = {m: pair(oracle_rows[m], bm25[m], paired) if oracle_rows.get(m) else None for m in MODELS}
    return out, len(scored) - len(paired)


def paired_whole(region_glm: Mapping[str, Row], whole_glm: Mapping[str, Row], population: set[str]) -> Paired | None:
    """Region GLM (a) against GLM's whole document (b) on the population's instances scored and sent in both."""
    if not region_glm or not whole_glm:
        return None
    labels = sorted(x for x in population if x in region_glm and x in whole_glm
                    and region_glm[x].sent and whole_glm[x].sent)
    return pair(region_glm, whole_glm, labels)


def eligible(by_model: Mapping[str, Paired | None]) -> bool:
    """Both models' oracle runs scored, on at least one paired instance (a difference needs one)."""
    return all((p := by_model.get(m)) is not None and p.n > 0 for m in MODELS)


def _points(p: Paired) -> Fraction:
    return Fraction(100 * (p.a - p.b), p.n)


def decide(vs_bm25: Mapping[str, Mapping[str, Paired | None]], region_vs_whole_glm: Paired | None, *,
           partial: bool) -> dict[str, Any]:
    """The pre-stated rule (``oracle.DECISION_RULE``) on paired counts, in exact arithmetic: ``vs_bm25`` maps each
    condition to its models' pairs (oracle a, BM25 b); ``region_vs_whole_glm`` is region GLM (a) against GLM's whole
    document (b). Outputs are rounded floats."""
    conditions: dict[str, Any] = {}
    means: dict[str, Fraction] = {}
    for cond in oracle.CONDITIONS:
        by = vs_bm25.get(cond) or {}
        by_model = {}
        for m in MODELS:
            if (p := by.get(m)) is not None:
                by_model[m] = {"oracle_correct": p.a, "bm25_correct": p.b,
                               "difference_points": round(float(_points(p)), 4) if p.n else None,
                               "oracle_only": p.a_only, "bm25_only": p.b_only,
                               "mcnemar_one_sided_p": round(mcnemar_exact(p.a_only, p.b_only, "greater"), 6)}
        points = [_points(p) for m in MODELS if (p := by.get(m)) is not None and p.n > 0]
        ok = eligible(by)
        if ok:
            means[cond] = sum(points, Fraction(0)) / len(MODELS)
        n = next((p.n for p in by.values() if p is not None), None)
        conditions[cond] = {"eligible": ok, "paired_n": n, "by_model": by_model,
                            "mean_difference_points": round(float(means[cond]), 4) if ok else None,
                            "both_positive": ok and all(x > 0 for x in points)}
    whole = None if region_vs_whole_glm is None else {
        "n": region_vs_whole_glm.n, "region_correct": region_vs_whole_glm.a,
        "whole_correct": region_vs_whole_glm.b, "beats": region_vs_whole_glm.a > region_vs_whole_glm.b}
    out: dict[str, Any] = {"conditions": conditions, "partial": partial, "region_vs_whole_glm": whole,
                           "better": None, "yes": None, "context_not_the_limit": None}
    if not means:
        reason = NONE_ELIGIBLE if any(p is not None for by in vs_bm25.values() for p in by.values()) else NOT_RUN_YET
        return out | {"evaluated": False, "reason": reason,
                      "sentence": f"The decision rule was not evaluated: {reason}."}
    better = max(means, key=lambda c: (means[c], c == "value_pages"))  # a tie goes to value pages
    yes = means[better] >= THRESHOLD_POINTS and conditions[better]["both_positive"]
    if yes:
        sentence = (f"Context limits accuracy: on the long tune instances (dev), the {CONDITION_NAMES[better]} oracle "
                    f"beats BM25 k = 5 by {float(means[better]):.1f} points averaged over GLM and DeepSeek, both "
                    f"differences positive{'; partial run' if partial else ''}.")
        limit = None
    else:
        sentence = f"The answer key's pages do not lift accuracy over BM25{' (partial run)' if partial else ''}."
        if whole is None:
            limit = None
            sentence += " The region oracle was not compared with GLM's whole document."
        else:
            limit = not whole["beats"]
            sentence += " Context is not the limit." if limit else ""
    return out | {"evaluated": True, "better": better, "yes": yes, "context_not_the_limit": limit,
                  "sentence": sentence}


# --- the summary ------------------------------------------------------------------------------------------------------

def _plans(root: Path) -> dict[str, dict[str, Any]]:
    return {name: json.loads((root / oracle.plan_file(name)).read_text()) for name, *_ in oracle.STEPS}


def _status(marker: Mapping[str, Any] | None) -> str:
    if marker is None:
        return NOT_RUN
    return "completed" if lifecycle.completed(marker) else "started (partial)"


def _scored(root: Path, step: str) -> bool:
    return (root / oracle.run_dir(step) / "score.json").is_file()


def _input_tokens(root: Path, run: str, model: str, labels: set[str]) -> float:
    """Mean over ``labels`` of the provider-reported prompt tokens of the job's ok attempts (sample 0)."""
    per = {rec["label"]: sum(a.get("prompt_tokens") or 0 for a in rec["attempts"] if a.get("status") == "ok")
           for rec in records.load(root / run)
           if rec["model"] == model and rec.get("sample_index", 0) == 0 and rec["label"] in labels}
    if missing := len(labels - per.keys()):
        raise ValueError(f"{run}: {missing} scored jobs of {model} have no call record")
    return round(sum(per.values()) / len(per), 1)


def _pages_sent(root: Path, src: Source, plans: Mapping[str, Mapping[str, Any]], population: set[str],
                pop_plan: Mapping[str, Any]) -> float:
    if src.step is not None:
        plan = plans[src.step]
        return round(int(plan["pages_sent_total"]) / len(plan["instances"]), 2)
    if src.condition == "bm25_k5":
        lists = [len(i["pages_sent"]) for i in json.loads((root / BM25_PLAN).read_text())["instances"]
                 if i["label"] in population]
    else:
        lists = [int(i["n_pages"]) for i in pop_plan["instances"]]
    return round(sum(lists) / len(lists), 2)


def _row(root: Path, src: Source, plans: Mapping[str, Mapping[str, Any]], population: set[str],
         pop_plan: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"name": src.name, "model": src.model, "condition": src.condition, "source": src.run,
                           "oracle": src.step is not None}
    if src.step is not None:
        out |= {"label": ORACLE_LABEL, "step": src.step}
    if src.absent:
        return out | {"status": NOT_RUN, "absent": src.absent}
    if src.step is not None:
        if not _scored(root, src.step):
            return out | {"status": NOT_RUN}
        out["status"] = _status(lifecycle.read_marker(root / src.run))
        outcomes = arms.single_call(src.run, "B2", src.model)(root)
        kind, extras = scorecard.B2, scorecard.single_call_extra(src.run, src.model)(root)
    else:
        assert src.arm is not None
        out["status"] = "completed"
        outcomes = arms.BY_KEY[src.arm].load(root)
        kind, reader = scorecard.ARM_KINDS[src.arm]
        extras = reader(root)
    left = unsent(root, src.run, src.model) & population
    cards = [scorecard.card(o, kind, extras.get(o.label)) for o in outcomes
             if o.label in population and o.label not in left]
    labels = {c.label for c in cards}
    return out | {"not_sent": len(left), "cell": scorecard.cell(cards, kind, counts_only=False),
                  "input_tokens_per_instance": _input_tokens(root, src.run, src.model, labels) if labels else None,
                  "pages_sent_per_instance": _pages_sent(root, src, plans, population, pop_plan)}


def recall_long(root: Path) -> dict[str, Any]:
    """The committed recall file's long group at k = 3, 5, 10, and its definition of the answer key's pages."""
    data = json.loads((root / RECALL).read_text())
    fields = ("instances", "all_pages", "any_page", "page_recall")
    table = {str(k): {f: data["table"]["long"][str(k)][f] for f in fields} for k in query.K_GRID}
    return {"source": RECALL, "answer_key_pages": data["answer_key_pages"], "by_k": table}


def _rule_runs(decision_pairs: Mapping[str, Mapping[str, Paired | None]], compared_whole: bool) -> list[str]:
    """The oracle steps whose rows enter the rule: both runs of each eligible condition, and region GLM when it is
    compared with the whole document."""
    names = [name for name, (c, g, _m) in _STEPS.items() if g == "long" and eligible(decision_pairs[c])]
    if compared_whole:
        names += [name for name, (c, g, m) in _STEPS.items() if (c, g, m) == ("region", "long", GLM)]
    return list(dict.fromkeys(names))


def summarize(root: Path) -> dict[str, Any]:
    plans = _plans(root)
    long_plan, short_plan = plans[LONG_STEP], plans[SHORT_STEP]
    L = {i["label"] for i in long_plan["instances"]}
    S = {i["label"] for i in short_plan["instances"]}
    markers = {name: lifecycle.read_marker(root / oracle.run_dir(name)) for name in plans}

    def oracle_rows(condition: str, model: str) -> dict[str, Row]:
        name = next(n for n, (c, g, m) in _STEPS.items() if (c, g, m) == (condition, "long", model))
        return rows_of(root, oracle.run_dir(name), model) if _scored(root, name) else {}

    bm25 = {m: rows_of(root, BM25_RUN, m) for m in MODELS}
    pairs, left_out = {}, {}
    for cond in oracle.CONDITIONS:
        pairs[cond], left_out[cond] = condition_pairs({m: oracle_rows(cond, m) for m in MODELS}, bm25, L)
    whole = paired_whole(oracle_rows("region", GLM), rows_of(root, WHOLE_LONG_RUN, GLM), L)
    partial = any(_status(markers[name]) != "completed" for name in _rule_runs(pairs, whole is not None))
    decision = decide(pairs, whole, partial=partial)
    for cond in oracle.CONDITIONS:
        decision["conditions"][cond]["left_out_not_sent"] = left_out[cond]
    steps = [{"step": plans[name]["step"], "name": name, "plan": oracle.plan_file(name),
              "run_dir": oracle.run_dir(name), "model": model, "condition": condition, "group": group,
              "status": _status(markers[name]), "scored": _scored(root, name),
              "commit": (markers[name] or {}).get("commit"), "cached_jobs": (markers[name] or {}).get("cached_jobs"),
              "worst_case_usd": plans[name]["worst_case_usd"]["total"],
              "per_instance_cap_usd": plans[name]["per_instance_cap_usd"]}
             for name, (condition, group, model) in _STEPS.items()]
    return {
        "label": "dev", "oracle_label": ORACLE_LABEL,
        "measures": [{"key": k, "name": nm, "definition": d} for k, nm, d in scorecard.MEASURES],
        "population": long_plan["population"],
        "rules": {"decision_rule": long_plan["decision_rule"],
                  "decision_definitions": long_plan["decision_definitions"]},
        "steps": steps,
        "long": [_row(root, s, plans, L, long_plan) for s in LONG_ROWS],
        "short": [_row(root, s, plans, S, short_plan) for s in SHORT_ROWS],
        "recall_long": recall_long(root),
        "decision": decision,
    }


# --- the page ---------------------------------------------------------------------------------------------------------

INTRO = ("Every oracle row here uses the answer key and is not a system: oracle (uses the answer key; not a system). "
         "Dev tune instances only, with Wilson 95% intervals on the instance count. Exploratory: the same tune "
         "instances informed earlier choices, and there is no multiplicity correction. GLM runs at reasoning effort "
         "low with max_tokens 16384, DeepSeek with reasoning off and max_tokens 4096. Analysis-plan arm 5 stays BM25 "
         "k = 5 unless the owner amends it. Written by `uv run utc dev-oracle-report` from the committed runs and plan "
         "files at $0.")
EXTRA_COLUMNS = ("Input tokens / instance", "Pages sent / instance")
POPULATION_FIELDS = (("Dev instances checked", "dev_checked"), ("In the length group", "in_group"),
                     ("Holdout utilities left out", "holdout_left_out"),
                     ("No answer page, left out", "no_answer_pages"),
                     ("Instances (n)", "n"), ("Documents", "docs"), ("Utilities", "utilities"),
                     ("Value pages", "value_pages_total"), ("Region pages", "region_pages_total"),
                     ("Ambiguous region (union fallback)", "region_ambiguous"))


def _line(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(cols: list[str]) -> list[str]:
    return [_line(cols), _line(["---"] * len(cols))]


def _rows_table(rows: list[dict[str, Any]], names: Mapping[str, str], keys: list[str]) -> list[str]:
    lines = _table(["Row", "n", *(col for col, _ in TUNE_COLUMNS), *EXTRA_COLUMNS])
    width = 1 + len(TUNE_COLUMNS) + len(EXTRA_COLUMNS)
    notes: list[str] = []
    for r in rows:
        if "cell" not in r:
            fill = "—" if "absent" in r else NOT_RUN
            lines.append(_line([r["name"], *[fill] * width]))
            if "absent" in r:
                notes.append(f"- {r['name']}: {r['absent']}")
            continue
        c = r["cell"]
        tokens = r["input_tokens_per_instance"]
        lines.append(_line([r["name"], str(c["n"]), *(tune_value(c, key) for _, key in TUNE_COLUMNS),
                            "—" if tokens is None else f"{tokens:.1f}", f"{r['pages_sent_per_instance']:.2f}"]))
        if r["not_sent"]:
            notes.append(f"- {r['name']}: {r['not_sent']} jobs not sent (run stopped or refused); left out")
    lines += reasons([(r["name"], r["cell"]) for r in rows if "cell" in r], keys, names)
    if notes:
        lines += ["", "Rows with no run, and jobs left out:", "", *notes]
    return lines


def _population(pop: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines = [f"- Long: {pop['long']['rule']}.", f"- Short: {pop['short']['rule']}.", "",
             *_table(["", "Long (over 20k tokens)", "Short (up to 20k tokens)"])]
    lines += [_line([name, str(pop["long"][key]), str(pop["short"][key])]) for name, key in POPULATION_FIELDS]
    return lines


def _recall(rec: Mapping[str, Any], n_long: int) -> list[str]:
    lines = [f"Source: `{rec['source']}` (BM25 at k = 3, 5, 10). Answer-key pages: {rec['answer_key_pages']}.", "",
             *_table(["k", "Instances", "All pages", "Any page", "Page recall"])]
    for k, row in rec["by_k"].items():
        lines.append(_line([k, str(row["instances"]), exact_pct(row["all_pages"]), exact_pct(row["any_page"]),
                            exact_pct(row["page_recall"])]))
    m = rec["by_k"][str(query.K_GRID[0])]["instances"]
    lines += ["", f"These are the same {n_long} instances as the long population." if m == n_long else
              f"The recall table's long group ({m} instances) is not the long population ({n_long})."]
    return lines


def _num(x: float | None, fmt: str = ".1f") -> str:
    return "—" if x is None else format(x, fmt)


def _decision(s: Mapping[str, Any]) -> list[str]:
    d = s["decision"]
    lines = ["**Rule.** " + s["rules"]["decision_rule"], "", "**Definitions.** " + s["rules"]["decision_definitions"],
             "", *_table(["Condition", "Model", "Paired n", "Oracle correct", "BM25 k = 5 correct",
                          "Difference (points)", "Oracle only", "BM25 only",
                          "McNemar one-sided p (reported, not gating)"])]
    for cond, c in d["conditions"].items():
        for m in MODELS:
            b = c["by_model"].get(m)
            lines.append(_line([CONDITION_NAMES[cond], MODEL_NAMES[m], _num(c["paired_n"], "d"),
                                *(["not run"] * 6 if b is None else
                                  [str(b["oracle_correct"]), str(b["bm25_correct"]),
                                   _num(b["difference_points"]), str(b["oracle_only"]), str(b["bm25_only"]),
                                   f"{b['mcnemar_one_sided_p']:.4f}"])]))
    lines.append("")
    for cond, c in d["conditions"].items():
        verdict = (f"mean difference {c['mean_difference_points']:.1f} points; both differences positive: "
                   f"{'yes' if c['both_positive'] else 'no'}" if c["eligible"]
                   else "not eligible (both models' runs not scored)")
        lines.append(f"- {CONDITION_NAMES[cond].capitalize()}: {verdict}"
                     + f"; {c['left_out_not_sent']} instances left out (a job not sent).")
    if d["evaluated"]:
        lines.append(f"- Better condition: {CONDITION_NAMES[d['better']]}.")
    return [*lines, "", f"**Verdict.** {d['sentence']}"]


def _whole(d: Mapping[str, Any]) -> list[str]:
    w = d["region_vs_whole_glm"]
    if w is None:
        return ["Not compared: region GLM or GLM's whole-document row has no scored run."]
    return [f"On {w['n']} instances scored and sent in both: region GLM {w['region_correct']} correct, whole document "
            f"GLM {w['whole_correct']} correct; the region oracle {'beats' if w['beats'] else 'fails to beat'} GLM's "
            "whole document."]


def _runs(steps: list[Mapping[str, Any]]) -> list[str]:
    lines = _table(["Step", "Plan", "Model", "Condition", "Group", "Status", "Scored", "Cached jobs",
                    "Worst case $", "Per-instance cap $"])
    for st in steps:
        lines.append(_line([str(st["step"]), f"`{st['plan']}`", MODEL_NAMES[st["model"]],
                            CONDITION_NAMES[st["condition"]], st["group"], st["status"],
                            "yes" if st["scored"] else "no", _num(st["cached_jobs"], "d"),
                            f"{st['worst_case_usd']:.6f}", f"{st['per_instance_cap_usd']:.4f}"]))
    return lines


def render(s: Mapping[str, Any]) -> str:
    names = {m["key"]: m["name"] for m in s["measures"]}
    keys = [m["key"] for m in s["measures"]]
    n_long = s["population"]["long"]["n"]
    lines = ["# Oracle retrieval diagnostic (dev)", "", INTRO,
             "", "## Population", "", *_population(s["population"]),
             "", "## Long documents", "", *_rows_table(s["long"], names, keys),
             "", "## Retrieval recall (BM25, long documents)", "", *_recall(s["recall_long"], n_long),
             "", "## Short documents (DeepSeek; reported, not in the decision rule)", "",
             *_rows_table(s["short"], names, keys),
             "", "## Decision rule", "", *_decision(s),
             "", "## Region oracle against GLM's whole document", "", *_whole(s["decision"]),
             "", "## Runs", "", *_runs(s["steps"])]
    return "\n".join(lines) + "\n"


__all__ = ["Paired", "Row", "condition_pairs", "decide", "eligible", "pair", "paired_whole", "recall_long",
           "render", "rows_of", "summarize", "unsent"]
