"""Why long documents fail ($0, dev tune): which long instances every arm misses, by answer-key region, reason code
and program component.

Population: the long oracle plan's instances (dev tune GT-R over 20k tokens with at least one answer page). An
instance is ambiguous when the answer-key filter fell back to the union of its regions.

Arms: one model × condition × setting per row. A re-scored arm is the retry baseline (B2) of one or more committed
runs; its row for an instance is the first source (in priority order) that scored it and sent its first attempt.
Sources whose sent rows differ in correctness are counted as disagreements; an instance scored but never sent is left
out and counted. A status-only arm (the agent, the workers, Code Mode) contributes its committed status only: its
outputs come from other scorers, so it has no reason codes.

Solve matrix: per instance, the arms with a row and the arms correct. Categories: none (no arm correct), one, several
(two or more, not all) and all. Never-solved = none.

Errors: the wrong final outputs of the re-scored arms, one per arm and instance, re-derived from the cached replies
with the scorer's own loop and checked against the committed statuses. Each has a primary reason code (the
breakdown's partition) and a component category: no_program (nothing runnable), the one component that differs,
several, or no_difference (the contract failed but the program diff is within materiality). A sibling match means
the output equals another bench instance's program from the same document (a lower bound).

The reading rules (``READING_RULES``) were fixed before the report first ran; ``read`` applies them in exact integer
arithmetic. Rates are Wilson 95% on output or instance counts, not clustered. No instance label reaches the summary or
the page.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from tariff_compiler import holdout
from tariff_compiler.analysis import arms
from tariff_compiler.analysis.oracle_report import Row, pair, unsent
from tariff_compiler.analysis.stats import mcnemar_exact
from tariff_compiler.bench.plan import DEEPSEEK, GLM
from tariff_compiler.devrun import frontier_plans as fp
from tariff_compiler.diagnosis.reasons import CODES, COMPONENTS, PRIMARY_ORDER
from tariff_compiler.retrieval import oracle
from tariff_compiler.runs import lifecycle
from tariff_compiler.runs.preflight import ORACLE_LABEL, RunRefused
from tariff_compiler.runs.stats import exact_pct, rate

NAMES = {GLM: "GLM", DEEPSEEK: "DeepSeek", **fp.NAMES}
CONDITION_TITLES = {"whole_document": "whole document", "bm25_k3": "BM25 k = 3", "bm25_k5": "BM25 k = 5",
                    "bm25_k10": "BM25 k = 10", "value_pages": "value pages", "region": "region"}
SMALL_TEMPERATURE = fp.temperature_label(0.0)  # GLM and DeepSeek runs send temperature 0.0


class B2Arm(NamedTuple):
    key: str
    model: str
    condition: str
    sources: tuple[str, ...]  # run directories, priority order
    oracle: bool


B2_ARMS: tuple[B2Arm, ...] = (
    B2Arm("glm-whole-low", GLM, "whole_document", ("runs/long-dev",), False),
    B2Arm("glm-whole-high", GLM, "whole_document",
          ("runs/reasoning-high-glm-long", "runs/reasoning-high-rep-glm-long"), False),
    B2Arm("glm-bm25-k3-low", GLM, "bm25_k3", ("runs/retrieval-k3",), False),
    B2Arm("glm-bm25-k5-low", GLM, "bm25_k5", ("runs/retrieval-default", "runs/retrieval-k5"), False),
    B2Arm("glm-bm25-k10-low", GLM, "bm25_k10", ("runs/retrieval-k10",), False),
    B2Arm("deepseek-bm25-k5-off", DEEPSEEK, "bm25_k5", ("runs/retrieval-default",), False),
    B2Arm("deepseek-bm25-k5-high", DEEPSEEK, "bm25_k5",
          ("runs/reasoning-high-deepseek-long", "runs/reasoning-high-rep-deepseek-long"), False),
    B2Arm("sol-bm25-k5-low", fp.SOL, "bm25_k5", ("runs/frontier-bm25-gpt", "runs/frontier-rep-bm25-gpt"), False),
    B2Arm("gemini-bm25-k5-low", fp.GEMINI, "bm25_k5",
          ("runs/frontier-bm25-gemini", "runs/frontier-rep-bm25-gemini"), False),
    B2Arm("glm-value-pages-low", GLM, "value_pages", ("runs/oracle-value-pages-long-glm",), True),
    B2Arm("deepseek-value-pages-off", DEEPSEEK, "value_pages", ("runs/oracle-value-pages-long-deepseek",), True),
    B2Arm("glm-region-low", GLM, "region", ("runs/oracle-region-long-glm",), True),
    B2Arm("deepseek-region-off", DEEPSEEK, "region", ("runs/oracle-region-long-deepseek",), True),
    B2Arm("sol-value-pages-low", fp.SOL, "value_pages", ("runs/frontier-oracle-gpt", "runs/frontier-rep-oracle-gpt"),
          True),
    B2Arm("gemini-value-pages-low", fp.GEMINI, "value_pages", ("runs/frontier-rep-oracle-gemini",), True),
)
STATUS_ARMS = ("agent-v0-all", "agent-v1-all", "workers-all", "code-mode-all")
CODES_ABSENT = ("its outputs come from the agent, workers or Code Mode scorers and are not re-scored here; it counts "
                "in the solve matrix only")
SHORT_PAIR: tuple[tuple[str, tuple[str, ...]], ...] = (  # (model, sources in priority order): A, then B
    (GLM, ("runs/reasoning-high-glm-short", "runs/reasoning-high-rep-glm-short")),
    (DEEPSEEK, ("runs/reasoning-high-deepseek-short", "runs/reasoning-high-rep-deepseek-short")),
)
EXCLUDED: tuple[tuple[str, str], ...] = (
    ("B1 rows of every run", "B1 is B2's attempt 0"),
    ("runs/agent-driver", "a selection run, not an arm"),
    ("runs/code-mode-smoke", "a 5-instance smoke run of the Code Mode tune run's setting"),
    ("runs/agent-holdout, runs/workers-holdout, runs/code-mode-holdout", "holdout runs: short documents only"),
    ("runs/m3-dev, runs/m4-dev, runs/qwen-dev, runs/oracle-value-pages-short-deepseek", "short documents only"),
    ("runs/reasoning-high-*-short", "short documents only; they feed the cheap-model pair alone"),
    ("runs/frontier-probes, runs/reasoning-high-probes", "probes: no bench instance"),
    ("Whole document over 20k tokens, DeepSeek and Qwen", "dropped by the long-document plan's shrink rule; never run"),
    ("Qwen at reasoning effort high on long documents", "never run"),
    ("Gemini 4 Neon value-pages subset", "dropped by the frontier shrink order; only its representative run exists"),
)
READING_RULES = (
    "1. Never-solved: a long instance that no arm on this page solved. Errors: the wrong final outputs of the "
    "re-scored arms on never-solved instances, pooled, one per arm and instance. A reason code accounts for an error "
    "when it is the error's primary code; a component accounts for an error when it is the only component that "
    "differs; the sibling schedule accounts for an error when the output matches another instance's program from the "
    "same document.",
    "2. (a) If at least 70% of never-solved instances have an ambiguous answer-key region (the GT-R filter's union "
    "fallback), the long answer key should be audited before the scoped workers target long documents.",
    "3. (b) Otherwise, if one reason code, one component or the sibling schedule accounts for at least 50% of the "
    "errors, it is named as the scoped workers' first target on long documents.",
    "4. (c) Otherwise the failures are spread, and the three that account for the most errors are named.",
    "5. Ties go to the sibling schedule, then reason codes from most to least specific (the breakdown's primary "
    "order), then components in program order (energy, time-of-use demand, flat demand, fixed, minimum). If no "
    "instance is never-solved, no rule applies.",
)
SIBLING = "sibling_schedule"
CANDIDATES = (SIBLING, *PRIMARY_ORDER, *COMPONENTS)  # the tie order
CATEGORIES = ("none", "one", "several", "all")
COMPONENT_CATEGORIES = (*COMPONENTS, "several", "no_difference", "no_program")
REGIONS = ("ambiguous", "clear")
WRONG = ("incorrect", "compile_failed")


class Stored(NamedTuple):
    """One source's committed row for an instance: its status and whether its first attempt was sent."""

    status: str
    sent: bool


class Output(NamedTuple):
    """A wrong final output of a re-scored arm, re-derived from the cached reply."""

    status: str  # incorrect | compile_failed
    reason: str | None
    primary: str
    codes: tuple[str, ...]
    components: tuple[str, ...]
    sibling_match: bool | None


@dataclass
class Merged:
    rows: dict[str, Stored]
    supplied: dict[str, set[str]]  # run -> the labels whose row it supplies
    disagreements: int
    unsent: set[str]  # scored somewhere, sent nowhere: left out


@dataclass
class Facts:
    population: dict[str, bool]  # label -> ambiguous
    population_info: dict[str, Any]
    arms: list[dict[str, Any]]
    outputs: dict[tuple[str, str], Output]  # (arm key, label) -> wrong output of a re-scored arm
    short_pair: dict[str, Any]
    runs: list[dict[str, Any]] = field(default_factory=list)


# --- merge and consistency --------------------------------------------------------------------------------------------

def merge(population: Collection[str], by_source: Sequence[tuple[str, Mapping[str, Stored]]]) -> Merged:
    """One row per instance: the first source that scored it and sent its first attempt."""
    rows: dict[str, Stored] = {}
    supplied: dict[str, set[str]] = {run: set() for run, _ in by_source}
    disagreements, left = 0, set()
    for label in sorted(population):
        held = [(run, m[label]) for run, m in by_source if label in m]
        sent = [(run, st) for run, st in held if st.sent]
        if sent:
            run, st = sent[0]
            rows[label] = st
            supplied[run].add(label)
            disagreements += len({s.status == "correct" for _, s in sent}) > 1
        elif held:
            left.add(label)
    return Merged(rows, supplied, disagreements, left)


def differing_runs(stored: Mapping[tuple[str, str, str], str], rescored: Mapping[tuple[str, str, str], str]
                   ) -> list[str]:
    """Runs with a committed status that the re-scoring does not reproduce, or a re-scored row with no committed
    counterpart. Keys are (run, model, label)."""
    bad = {k[0] for k, status in stored.items() if rescored.get(k) != status}
    bad |= {k[0] for k in rescored if k not in stored}
    return sorted(bad)


# --- reading rules ----------------------------------------------------------------------------------------------------

def category(o: Output) -> str:
    """The component partition of a wrong output."""
    if o.status == "compile_failed":
        return "no_program"
    if not o.components:
        return "no_difference"
    return o.components[0] if len(o.components) == 1 else "several"


def _accounts(candidate: str, o: Output) -> bool:
    if candidate == SIBLING:
        return o.sibling_match is True
    if candidate in PRIMARY_ORDER:
        return o.primary == candidate
    return o.status != "compile_failed" and o.components == (candidate,)


def _describe(candidate: str) -> str:
    if candidate == SIBLING:
        return "the sibling schedule"
    if candidate in PRIMARY_ORDER:
        return f"reason code `{candidate}`"
    return f"component `{candidate}`"


def read(never_n: int, never_ambiguous: int, errors: Sequence[Output]) -> dict[str, Any]:
    """The reading rules on the never-solved instances and their errors."""
    if never_n == 0:
        return {"rule": "none", "named": [], "share": None,
                "sentence": "No long instance is never-solved: no reading rule applies."}
    if 10 * never_ambiguous >= 7 * never_n:
        r = rate(never_ambiguous, never_n)
        return {"rule": "audit", "named": [], "share": r,
                "sentence": f"Rule (a): {exact_pct(r)} of the never-solved instances have an ambiguous answer-key "
                            "region; the long answer key should be audited before the scoped workers target long "
                            "documents."}
    e = len(errors)
    if e == 0:
        return {"rule": "no_errors", "named": [], "share": None,
                "sentence": "Rule (a) does not apply, and the re-scored arms have no wrong output on the never-solved "
                            "instances: no target is named."}
    counts = {c: sum(_accounts(c, o) for o in errors) for c in CANDIDATES}
    ranked = sorted(CANDIDATES, key=lambda c: (-counts[c], CANDIDATES.index(c)))
    best = ranked[0]
    if 2 * counts[best] >= e:
        r = rate(counts[best], e)
        return {"rule": "target", "named": [best], "share": r,
                "sentence": f"Rule (b): {_describe(best)} accounts for {exact_pct(r)} of the errors on never-solved "
                            "instances; it is the scoped workers' first target on long documents."}
    named = [c for c in ranked[:3] if counts[c] > 0]
    listed = "; ".join(f"{_describe(c)} {counts[c]}/{e}" for c in named)
    return {"rule": "spread", "named": named, "share": rate(counts[best], e),
            "sentence": f"Rule (c): the failures are spread; the three that account for the most errors are {listed}."}


# --- cheap-model pair -------------------------------------------------------------------------------------------------

def short_pair(a: Merged, b: Merged, eiaid_of: Callable[[str], Any], lock: holdout.Lock, *,
               partial: bool = False) -> dict[str, Any]:
    """A against B on the instances both merged rows hold, holdout utilities withheld; reported, decides nothing."""
    labels, withheld = lock.tune_only(sorted(a.rows.keys() & b.rows.keys()), eiaid_of)
    both = (a.rows.keys() | a.unsent) & (b.rows.keys() | b.unsent)
    not_sent = len(both & (a.unsent | b.unsent))

    def as_rows(m: Merged) -> dict[str, Row]:
        return {x: Row(st.status == "correct", st.sent) for x, st in m.rows.items()}

    p = pair(as_rows(a), as_rows(b), labels)
    return {"n": p.n, "a_correct": p.a, "b_correct": p.b, "a_only": p.a_only, "b_only": p.b_only,
            "mcnemar_two_sided_p": round(mcnemar_exact(p.a_only, p.b_only), 6), "holdout_withheld": withheld,
            "not_sent": not_sent, "partial": partial}


# --- summary ----------------------------------------------------------------------------------------------------------

def _counts(keys: Iterable[str], order: Sequence[str]) -> dict[str, int]:
    seen = list(keys)
    return {k: n for k in order if (n := seen.count(k))}


def _rates(keys: Iterable[str], order: Sequence[str], n: int) -> dict[str, Any]:
    return {k: rate(c, n) for k, c in _counts(keys, order).items()}


def _cut(reason: str | None) -> str:
    return ":".join((reason or "").split(":")[:2])


def _solve(arm_rows: Sequence[Mapping[str, bool]], label: str) -> tuple[int, int]:
    have = [r[label] for r in arm_rows if label in r]
    return len(have), sum(have)


def _category(s: int, c: int) -> str:
    if c == 0:
        return "none"
    if c == s:
        return "all"
    return "one" if c == 1 else "several"


def unsolved(labels: Iterable[str], arm_rows: Sequence[Mapping[str, bool]]) -> list[str]:
    """The labels some arm scored and no arm got correct, in the order given."""
    return [x for x in labels if (s := _solve(arm_rows, x))[0] > 0 and s[1] == 0]


def solved_by_all(labels: Iterable[str], arm_rows: Sequence[Mapping[str, bool]]) -> set[str]:
    """The labels some arm scored and every arm that scored solved."""
    return {x for x in labels if (s := _solve(arm_rows, x))[0] > 0 and s[1] == s[0]}


def energy_only_labels(rescored: Mapping[str, Mapping[str, Any]]) -> set[str]:
    """The labels whose re-scored output is incorrect in the energy component alone (a program that failed to compile
    has no other component to keep, so it is not among them)."""
    return {x for x, r in rescored.items() if r["status"] == "incorrect" and tuple(r.get("components") or ()) == (
        "energy",)}


def _error_block(errors: Sequence[Output]) -> dict[str, Any]:
    n = len(errors)
    return {"outputs": n, "primary": _rates((o.primary for o in errors), PRIMARY_ORDER, n),
            "codes_any": _counts((c for o in errors for c in o.codes), CODES),
            "components": _rates((category(o) for o in errors), COMPONENT_CATEGORIES, n),
            "sibling_match": rate(sum(o.sibling_match is True for o in errors), n)}


def _arm(a: Mapping[str, Any], population: Mapping[str, bool], outputs: Mapping[tuple[str, str], Output]
         ) -> dict[str, Any]:
    rows: Mapping[str, bool] = a["rows"]
    out = {k: a[k] for k in ("key", "name", "model", "condition", "setting", "oracle", "rescored", "sources")}
    out |= {"n": len(rows), "correct": rate(sum(rows.values()), len(rows)),
            "by_region": {reg: rate(sum(v for x, v in rows.items() if population[x] == (reg == "ambiguous")),
                                    sum(population[x] == (reg == "ambiguous") for x in rows)) for reg in REGIONS},
            "not_sent": a["not_sent"], "disagreements": a["disagreements"]}
    if not a["rescored"]:
        return out | {"codes_absent": CODES_ABSENT}
    wrong = [outputs[a["key"], x] for x in sorted(rows) if not rows[x]]
    runnable = [o for o in wrong if o.status != "compile_failed"]
    reasons = sorted({_cut(o.reason) for o in wrong if o.status == "compile_failed"})
    return out | {"wrong": len(wrong), "primary": _counts((o.primary for o in wrong), PRIMARY_ORDER),
                  "components": _counts((category(o) for o in wrong), COMPONENT_CATEGORIES),
                  "sibling_match": {"k": sum(o.sibling_match is True for o in runnable), "n": len(runnable)},
                  "compile_failed_reasons": _counts((_cut(o.reason) for o in wrong if o.status == "compile_failed"),
                                                    reasons)}


def summarize(facts: Facts) -> dict[str, Any]:
    pop = facts.population
    labels = sorted(pop)
    amb = [x for x in labels if pop[x]]
    arm_rows = [a["rows"] for a in facts.arms]
    solve = {x: _solve(arm_rows, x) for x in labels}
    scored = [x for x in labels if solve[x][0] > 0]
    cat = {x: _category(*solve[x]) for x in scored}
    never = unsolved(labels, arm_rows)
    hist: dict[int, int] = {}
    for x in scored:
        hist[solve[x][1]] = hist.get(solve[x][1], 0) + 1
    by_reg = {"all": labels, "ambiguous": amb, "clear": [x for x in labels if not pop[x]]}
    categories = {c: {g: rate(sum(cat.get(x) == c for x in xs), len(xs)) for g, xs in by_reg.items()}
                  for c in CATEGORIES}
    errors = [(x, o) for (_k, x), o in sorted(facts.outputs.items())]
    never_amb = sum(pop[x] for x in never)
    never_errors = [o for x, o in errors if x in set(never)]
    never_block = _error_block(never_errors)
    by_instance = {x: [o for y, o in errors if y == x] for x in never}
    info = facts.population_info
    return {
        "label": "dev", "oracle_label": ORACLE_LABEL,
        "population": {"source": info.get("source"), "n": len(labels), "ambiguous": len(amb),
                       "clear": len(labels) - len(amb), "docs": info.get("docs"), "utilities": info.get("utilities"),
                       "holdout_withheld": info.get("holdout_withheld", 0)},
        "arms": [_arm(a, pop, facts.outputs) for a in facts.arms],
        "matrix": {"histogram": {str(c): hist[c] for c in sorted(hist)}, "categories": categories,
                   "arms_per_instance": {"min": min((solve[x][0] for x in labels), default=0),
                                         "max": max((solve[x][0] for x in labels), default=0)},
                   "not_scored": len(labels) - len(scored)},
        "errors_by_region": {reg: _error_block([o for x, o in errors if pop[x] == (reg == "ambiguous")])
                             for reg in REGIONS},
        "never_solved": {
            "n": len(never), "ambiguous": rate(never_amb, len(never)), "base_rate": rate(len(amb), len(labels)),
            "outputs": never_block["outputs"], "primary": never_block["primary"],
            "instances_with_code": _counts((c for x in never for c in {c for o in by_instance[x] for c in o.codes}),
                                           CODES),
            "components": never_block["components"],
            "instances_with_component": _counts(
                (k for x in never for k in {category(o) for o in by_instance[x]}), COMPONENT_CATEGORIES),
            "sibling_match": never_block["sibling_match"]},
        "reading": read(len(never), never_amb, never_errors),
        "rules": list(READING_RULES),
        "short_pair": facts.short_pair,
        "runs": facts.runs,
        "excluded": [{"run": r, "reason": why} for r, why in EXCLUDED],
    }


# --- the page ---------------------------------------------------------------------------------------------------------

INTRO = ("Dev tune instances only; exploratory: the same instances informed earlier choices, and there is no "
         "multiplicity correction. Rates carry Wilson 95% intervals on instance counts, or on output counts where "
         "errors are pooled (not clustered by instance). Oracle rows use the answer key and are not a system: "
         f"{ORACLE_LABEL}. Reason codes and program components are re-derived from the cached replies with the "
         "scorer's own loop and checked against the committed statuses. A sibling match (the output equals another "
         "bench instance's program from the same document, within the diff's materiality, no bill run) is a lower "
         "bound. Written by `uv run utc dev-long-failures` from the committed runs at $0.")


def _line(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(cols: Sequence[str]) -> list[str]:
    return [_line(cols), _line(["---"] * len(cols))]


def _kv(d: Mapping[str, int]) -> str:
    return "; ".join(f"{k} {v}" for k, v in d.items()) or "—"


def _kr(d: Mapping[str, Mapping[str, Any]]) -> str:
    return "; ".join(f"{k} {exact_pct(r)}" for k, r in d.items()) or "—"


def _population(p: Mapping[str, Any]) -> list[str]:
    return [f"Source: `{p['source']}`. Instances {p['n']} ({p['ambiguous']} ambiguous answer-key region, {p['clear']} "
            f"clear), {p['docs']} documents, {p['utilities']} utilities; holdout instances withheld: "
            f"{p['holdout_withheld']}."]


def _arms(arms_: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = _table(["Arm", "n", "Correct", "Ambiguous", "Clear", "Not sent", "Disagreements"])
    for a in arms_:
        lines.append(_line([a["name"], str(a["n"]), exact_pct(a["correct"]), exact_pct(a["by_region"]["ambiguous"]),
                            exact_pct(a["by_region"]["clear"]), str(a["not_sent"]), str(a["disagreements"])]))
    lines += ["", "Sources (priority order):", ""]
    lines += [f"- {a['name']}: {', '.join(f'`{s}`' for s in a['sources'])}" for a in arms_]
    return lines


def _matrix(m: Mapping[str, Any]) -> list[str]:
    lines = [f"Arms with a row per instance: {m['arms_per_instance']['min']} to {m['arms_per_instance']['max']}; "
             f"instances no arm scored: {m['not_scored']}.", "", *_table(["Arms correct", "Instances"])]
    lines += [_line([c, str(k)]) for c, k in m["histogram"].items()]
    lines += ["", *_table(["Category", "All", "Ambiguous", "Clear"])]
    lines += [_line([c, *(exact_pct(r[g]) for g in ("all", *REGIONS))]) for c, r in m["categories"].items()]
    return lines


def _errors_by_arm(arms_: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = _table(["Arm", "Wrong", "Primary code", "Component", "Sibling match", "Compile-failed reasons"])
    for a in arms_:
        if not a["rescored"]:
            lines.append(_line([a["name"], *["—"] * 5]))
            continue
        sib = a["sibling_match"]
        lines.append(_line([a["name"], str(a["wrong"]), _kv(a["primary"]), _kv(a["components"]),
                            f"{sib['k']}/{sib['n']}", _kv(a["compile_failed_reasons"])]))
    if absent := [a for a in arms_ if not a["rescored"]]:
        lines += ["", *(f"- {a['name']}: — ({a['codes_absent']})" for a in absent)]
    return lines


def _regions(e: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines = _table(["Region", "Outputs", "Primary code", "Any code", "Component", "Sibling match"])
    for reg in REGIONS:
        b = e[reg]
        lines.append(_line([reg, str(b["outputs"]), _kr(b["primary"]), _kv(b["codes_any"]), _kr(b["components"]),
                            exact_pct(b["sibling_match"])]))
    return lines


def _never(v: Mapping[str, Any]) -> list[str]:
    return [f"- Never-solved instances: {v['n']}; with an ambiguous region: {exact_pct(v['ambiguous'])} (base rate "
            f"over the population: {exact_pct(v['base_rate'])}).",
            f"- Errors on them: {v['outputs']}.",
            f"- Primary code: {_kr(v['primary'])}.",
            f"- Instances with each code (any, not only primary): {_kv(v['instances_with_code'])}.",
            f"- Component: {_kr(v['components'])}.",
            f"- Instances with each component category: {_kv(v['instances_with_component'])}.",
            f"- Sibling match: {exact_pct(v['sibling_match'])}."]


def _pair(p: Mapping[str, Any]) -> list[str]:
    a, b = (NAMES[m] for m, _ in SHORT_PAIR)
    return ["Reported, decides nothing. Both at reasoning effort high, B2, short documents, on the instances both "
            "scored and sent.", "",
            *_table(["n", f"{a} correct", f"{b} correct", f"{a} only", f"{b} only", "McNemar two-sided p",
                     "Holdout withheld", "Not sent", "Partial"]),
            _line([str(p["n"]), str(p["a_correct"]), str(p["b_correct"]), str(p["a_only"]), str(p["b_only"]),
                   f"{p['mcnemar_two_sided_p']:.4f}", str(p["holdout_withheld"]), str(p["not_sent"]),
                   "yes" if p["partial"] else "no"])]


def _runs(runs: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = _table(["Run", "Model", "Status", "Rows used"])
    return lines + [_line([f"`{r['run']}`", NAMES.get(r["model"], r["model"]), r["status"], str(r["rows_used"])])
                    for r in runs]


def render(s: Mapping[str, Any]) -> str:
    lines = ["# Why long documents fail (dev)", "", INTRO,
             "", "## Reading rules (stated before the report was run)", "", *s["rules"],
             "", "## Population", "", *_population(s["population"]),
             "", "## Arms", "", *_arms(s["arms"]),
             "", "## Which instances any arm solves", "", *_matrix(s["matrix"]),
             "", "## Errors by arm", "", *_errors_by_arm(s["arms"]),
             "", "## Errors by answer-key region", "", *_regions(s["errors_by_region"]),
             "", "## Never-solved instances", "", *_never(s["never_solved"]),
             "", "## Reading", "", f"**{s['reading']['sentence']}**",
             "", "## Cheap models at reasoning effort high on short documents", "", *_pair(s["short_pair"]),
             "", "## Runs", "", *_runs(s["runs"]),
             "", "## Runs left out", "", *(f"- {e['run']}: {e['reason']}" for e in s["excluded"])]
    return "\n".join(lines) + "\n"


# --- loading from the committed runs ----------------------------------------------------------------------------------

Rescore = Callable[[Mapping[str, Any], Sequence[tuple[str, str, Collection[str]]]],
                   Mapping[tuple[str, str, str], Mapping[str, Any]]]
Regions = Callable[[Collection[str]], Mapping[str, bool]]


def _plan(root: Path, run: str) -> dict[str, Any]:
    plan: dict[str, Any] = json.loads((root / "prereg" / f"{Path(run).name}-plan.json").read_text())
    return plan


def _temperature(plan: Mapping[str, Any], model: str) -> str:
    if model in fp.MODELS:
        return str(plan["frontier"]["settings"][model]["temperature_label"])
    return SMALL_TEMPERATURE


def _setting(plan: Mapping[str, Any], model: str) -> str:
    m = plan["models"][model]
    reasoning = m.get("reasoning") or {}
    effort = "reasoning off" if reasoning.get("enabled") is False else f"reasoning effort {reasoning['effort']}"
    return f"{effort}, max_tokens {m['max_tokens']}, {_temperature(plan, model)}"


def _status(root: Path, run: str) -> str:
    return "completed" if lifecycle.completed(lifecycle.read_marker(root / run)) else "started (partial)"


def stored(root: Path, run: str, model: str, population: Collection[str]) -> dict[str, Stored]:
    """The run's scored B2 rows of ``model`` in the population: status, and whether the first attempt was sent."""
    left = unsent(root, run, model)
    return {r["label"]: Stored(r["status"], r["label"] not in left) for r in arms.items(root, run)
            if r.get("baseline") == "B2" and r.get("model") == model and r["status"] in arms.SCORED
            and r["label"] in population}


def _check_sources(root: Path) -> dict[str, list[dict[str, Any]]]:
    plans = {a.key: [_plan(root, run) for run in a.sources] for a in B2_ARMS}
    for a in B2_ARMS:
        if missing := [run for run in a.sources if not (root / run / "score.json").is_file()]:
            raise RunRefused("source_not_scored", missing)
        first = plans[a.key][0]
        if any(p["models"][a.model] != first["models"][a.model]
               or _temperature(p, a.model) != _temperature(first, a.model) for p in plans[a.key]):
            raise RunRefused("arm_settings_differ", a.key)
    return plans


def _outputs(a: B2Arm, m: Merged, rescored: Mapping[tuple[str, str, str], Mapping[str, Any]]
             ) -> dict[tuple[str, str], Output]:
    return {(a.key, x): Output(r["status"], r.get("reason"), r["primary"], tuple(r["codes"]), tuple(r["components"]),
                               r["sibling_match"])
            for run in a.sources for x in m.supplied[run] if (r := rescored[run, a.model, x])["status"] in WRONG}


def _b2_facts(root: Path, a: B2Arm, plan: Mapping[str, Any], m: Merged, runs: list[dict[str, Any]]) -> dict[str, Any]:
    for run in a.sources:
        runs.append({"run": run, "model": a.model, "status": _status(root, run), "rows_used": len(m.supplied[run])})
    setting = _setting(plan, a.model)
    name = f"{NAMES[a.model]}, {CONDITION_TITLES[a.condition]}, B2 — {setting}"
    return {"key": a.key, "name": name + (f" — {ORACLE_LABEL}" if a.oracle else ""), "model": a.model,
            "condition": a.condition, "setting": setting, "oracle": a.oracle, "rescored": True,
            "sources": list(a.sources), "rows": {x: st.status == "correct" for x, st in m.rows.items()},
            "not_sent": len(m.unsent), "disagreements": m.disagreements}


def _status_facts(root: Path, key: str, rows: Mapping[str, str], runs: list[dict[str, Any]]) -> dict[str, Any]:
    arm = arms.BY_KEY[key]
    setting = _setting(json.loads((root / arm.plans[0]).read_text()), arm.model)
    runs.append({"run": arm.source, "model": arm.model, "status": _status(root, arm.source), "rows_used": len(rows)})
    return {"key": key, "name": f"{arm.name} — {setting}", "model": arm.model, "condition": arm.architecture,
            "setting": setting, "oracle": False, "rescored": False, "sources": [arm.source],
            "rows": {x: s == "correct" for x, s in rows.items()}, "not_sent": 0, "disagreements": 0}


def _pair_facts(root: Path, runs: list[dict[str, Any]]) -> dict[str, Any]:
    merged: list[Merged] = []
    eiaid: dict[str, Any] = {}
    for model, srcs in SHORT_PAIR:
        src_plans = [_plan(root, run) for run in srcs]
        labels = {i["label"] for p in src_plans for i in p["instances"]}
        eiaid |= {i["label"]: i.get("eiaid") for p in src_plans for i in p["instances"]}
        m = merge(labels, [(run, stored(root, run, model, labels)) for run in srcs])
        merged.append(m)
        runs += [{"run": run, "model": model, "status": _status(root, run), "rows_used": len(m.supplied[run])}
                 for run in srcs]
    partial = any(_status(root, srcs[0]) != "completed" for _, srcs in SHORT_PAIR)
    return short_pair(merged[0], merged[1], eiaid.get, holdout.load(root), partial=partial)


@dataclass
class _Sources:
    """The checked population and the merged rows of every arm, before region flags and re-scoring."""

    pop_file: str
    pop_plan: dict[str, Any]
    eiaid: dict[str, Any]
    withheld: int
    population: set[str]
    plans: dict[str, list[dict[str, Any]]]
    merged: dict[str, Merged]
    status_rows: dict[str, dict[str, str]]

    def arm_rows(self) -> list[dict[str, bool]]:
        """One row per arm, in report order (re-scored arms, then status-only arms): label -> correct."""
        return [*({x: st.status == "correct" for x, st in self.merged[a.key].rows.items()} for a in B2_ARMS),
                *({x: s == "correct" for x, s in self.status_rows[k].items()} for k in STATUS_ARMS)]


def _sources(root: Path) -> _Sources:
    pop_file = oracle.plan_file(oracle.STEPS[0][0])
    pop_plan: dict[str, Any] = json.loads((root / pop_file).read_text())
    if len(pop_plan["instances"]) != pop_plan["population"]["long"]["n"]:
        raise RunRefused("population_differs_from_plan", len(pop_plan["instances"]))
    eiaid = {i["label"]: i.get("eiaid") for i in pop_plan["instances"]}
    kept, withheld = holdout.load(root).tune_only(sorted(eiaid), eiaid.__getitem__)
    population = set(kept)
    plans = _check_sources(root)
    merged = {a.key: merge(population, [(run, stored(root, run, a.model, population)) for run in a.sources])
              for a in B2_ARMS}
    status_rows = {k: {o.label: o.status for o in arms.BY_KEY[k].load(root) if o.label in population}
                   for k in STATUS_ARMS}
    return _Sources(pop_file, pop_plan, eiaid, withheld, population, plans, merged, status_rows)


def solve_rows(root: Path) -> tuple[set[str], list[dict[str, bool]]]:
    """The checked long population and every arm's committed rows (label -> correct), as the report reads them."""
    src = _sources(root)
    return src.population, src.arm_rows()


def never_solved(root: Path) -> set[str]:
    """The long instances some arm scored and no arm solved, from the committed runs ($0, no re-scoring)."""
    population, rows = solve_rows(root)
    return set(unsolved(sorted(population), rows))


def always_solved(root: Path) -> set[str]:
    """The long instances some arm scored and every arm that scored solved ($0, no re-scoring)."""
    return solved_by_all(*solve_rows(root))


ENERGY_SPEC_BASE = "glm-whole-high"  # the arm whose energy the energy-spec arm replaces: GLM effort high B2, whole doc


def energy_only(root: Path, rescore: Rescore) -> set[str]:
    """The never-solved instances where GLM effort high B2's committed output is wrong in the energy component alone:
    its outputs there re-scored from the response cache by ``rescore``. Refuses ``differs_from_committed_score`` when
    a re-scored status is not the committed one."""
    src = _sources(root)
    ns = set(unsolved(sorted(src.population), src.arm_rows()))
    arm = next(a for a in B2_ARMS if a.key == ENERGY_SPEC_BASE)
    m = src.merged[arm.key]
    wanted = [(run, arm.model, sorted(m.supplied[run] & ns)) for run in arm.sources if m.supplied[run] & ns]
    rescored = rescore(src.pop_plan, wanted)
    stored = {(run, arm.model, x): m.rows[x].status for run, _, xs in wanted for x in xs}
    if bad := differing_runs(stored, {k: str(v["status"]) for k, v in rescored.items()}):
        raise RunRefused("differs_from_committed_score", bad)
    return energy_only_labels({k[2]: v for k, v in rescored.items()})


def load(root: Path, rescore: Rescore, regions: Regions) -> Facts:
    """Every fact the summary needs, from the committed plans and runs; ``rescore`` re-derives the wrong outputs from
    the response cache and ``regions`` gives each instance's answer-key region flag (both injected by the command).
    Refuses before re-scoring when the population, a source or the region flags differ from the committed plans."""
    src = _sources(root)
    population, merged, pop_plan, eiaid = src.population, src.merged, src.pop_plan, src.eiaid
    flags = dict(regions(sorted(population)))
    if flags.keys() != population or sum(flags.values()) != pop_plan["population"]["long"]["region_ambiguous"]:
        raise RunRefused("region_flags_differ_from_plan", sum(flags.values()))
    rescored = rescore(pop_plan, [(run, a.model, merged[a.key].supplied[run]) for a in B2_ARMS for run in a.sources
                                  if merged[a.key].supplied[run]])
    stored = {(run, a.model, x): merged[a.key].rows[x].status
              for a in B2_ARMS for run in a.sources for x in merged[a.key].supplied[run]}
    if bad := differing_runs(stored, {k: str(v["status"]) for k, v in rescored.items()}):
        raise RunRefused("differs_from_committed_score", bad)
    outputs = {k: o for a in B2_ARMS for k, o in _outputs(a, merged[a.key], rescored).items()}
    runs: list[dict[str, Any]] = []
    arm_facts = [_b2_facts(root, a, src.plans[a.key][0], merged[a.key], runs) for a in B2_ARMS]
    arm_facts += [_status_facts(root, k, src.status_rows[k], runs) for k in STATUS_ARMS]
    pair_out = _pair_facts(root, runs)
    docs = {i["doc_sha256"] for i in pop_plan["instances"] if i["label"] in population}
    info = {"source": src.pop_file, "docs": len(docs), "utilities": len({eiaid[x] for x in population}),
            "holdout_withheld": src.withheld}
    return Facts({x: bool(flags[x]) for x in population}, info, arm_facts, outputs, pair_out, runs)

__all__ = ["B2_ARMS", "EXCLUDED", "READING_RULES", "SHORT_PAIR", "STATUS_ARMS", "Facts", "Merged", "Output", "Stored",
           "always_solved", "differing_runs", "energy_only", "energy_only_labels", "load", "merge", "never_solved",
           "read", "render", "short_pair", "solve_rows", "solved_by_all", "stored", "summarize", "unsolved"]
