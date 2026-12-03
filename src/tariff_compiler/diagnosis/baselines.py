"""The retry baseline (B2) of each model on dev, by document length, with cross-model agreement (V4) computed with
two families and with three, and both verifier scores built on each.

Per instance, each model's B2 output (sample 0) is taken from the baselines scorer's own scoring loop
(``devrun.score.scores``), so it is scored exactly as ``utc dev-score`` scores it: status against GT, hard fail, V2
failures, V5 flag, and its canonical program; an instance with no GT program is not scored. Cross-model agreement
is the spec's V4, in integer tolerance units (``orchestrator.select.v4``):

* **two-family**: GLM and DeepSeek only, each compared with the other (defined where both have an output on the
  instance; Qwen has none);
* **three-family**: GLM, DeepSeek and Qwen, each reference-family output compared with the other two families'
  outputs, V4 = the larger disagreement; a member with no runnable program is left out, and with no valid comparator
  V4 is the worst value. Defined where all three families have an output on the instance.

The two verifier scores, each with either V4: ``S = (hard_fail, V2 failures, V4, V5 flag)`` and the V2-ablated
``S' = (hard_fail, V4, V5 flag)``, lower is better. A score "flags" an output when any component is above its best
value. Per (length group, model): accuracy at full coverage, the share of wrong outputs each score flags and of
right outputs it flags by mistake (Wilson 95% on output counts, dev, not clustered by utility), and the AUROC over
runnable outputs. Groups: ``short`` (documents up to 20k tokens), ``long`` (over), ``all`` (both, only for a model
run on both). A cell with no run behind it is ``not_run``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from tariff_compiler.bench.plan import DEEPSEEK, GLM
from tariff_compiler.devrun.plan import QWEN
from tariff_compiler.devrun.score import GtUnavailable, Scored
from tariff_compiler.engine.contract import ProbeContext
from tariff_compiler.orchestrator.select import Candidate, Comparator, v4
from tariff_compiler.runs import stats

FAMILY = {GLM: "z-ai", DEEPSEEK: "deepseek", QWEN: "qwen"}
MODELS = (GLM, DEEPSEEK, QWEN)
TWO = (GLM, DEEPSEEK)
GROUPS = ("short", "long", "all")
SCORES = ("v4_two", "v4_three", "S_two", "S_three", "S_prime_two", "S_prime_three")
WRONG = ("incorrect", "compile_failed")


@dataclass(frozen=True)
class Output:
    """One model's B2 output on one instance, as scored against GT."""

    label: str
    model: str
    status: str  # correct / incorrect / compile_failed
    hard_fail: bool
    v2_failures: int
    v5_flag: bool
    canon: dict[str, Any] | None  # the runnable canonical program, else None


def agreement(outputs: Mapping[str, Output], cmp: Comparator) -> dict[str, dict[str, float | None]]:
    """Per model with an output on the instance: two-family and three-family V4 (None where undefined)."""
    cands = {m: Candidate(f"ref:{FAMILY[m]}", m, FAMILY[m], o.canon, o.v2_failures, order=MODELS.index(m),
                          reference=True) for m, o in outputs.items()}
    out: dict[str, dict[str, float | None]] = {}
    for m, c in cands.items():
        two = v4(c, [cands[x] for x in TWO], cmp, [FAMILY[x] for x in TWO]) \
            if m in TWO and all(x in cands for x in TWO) else None
        three = v4(c, list(cands.values()), cmp, [FAMILY[x] for x in MODELS]) \
            if all(x in cands for x in MODELS) else None
        out[m] = {"v4_two": two, "v4_three": three}
    return out


def rows(instance_outputs: Iterable[Mapping[str, Output]], group_of: Callable[[str], str], cmp_of: Callable[[str], Comparator]
         ) -> list[dict[str, Any]]:
    """One row per (instance, model): status, the two V4s and the four scores built on them (None where undefined)."""
    out = []
    for outputs in instance_outputs:
        if not outputs:
            continue
        label = next(iter(outputs.values())).label
        agree = agreement(outputs, cmp_of(label))
        for m, o in outputs.items():
            r: dict[str, Any] = {"label": label, "model": m, "group": group_of(label), "status": o.status,
                                 "hard_fail": o.hard_fail, **agree[m]}
            hf, v5 = int(o.hard_fail), int(o.v5_flag)
            for k in ("two", "three"):
                d = agree[m][f"v4_{k}"]
                r[f"S_{k}"] = None if d is None else (hf, o.v2_failures, d, v5)
                r[f"S_prime_{k}"] = None if d is None else (hf, d, v5)
            out.append(r)
    return out


def collect(runs: Iterable[tuple[str, Iterable[Scored | GtUnavailable]]], cmp_for: Callable[[ProbeContext], Comparator]
            ) -> tuple[list[dict[str, Any]], dict[str, set[str]]]:
    """``runs``: (length group, one run's B2 scores of its sample-0 calls). The rows (``rows``), V4 compared on each
    instance's own probe context, and per group the models run on it."""
    outputs: dict[str, dict[str, Output]] = {}
    probes: dict[str, ProbeContext] = {}
    group_of: dict[str, str] = {}
    ran: dict[str, set[str]] = {"short": set(), "long": set()}
    for group, scored in runs:
        for s in scored:
            label = s.inst.label
            ran[group].add(s.model)
            group_of[label] = group
            if isinstance(s, GtUnavailable):
                continue
            probes.setdefault(label, s.probes)
            sc = s.score
            outputs.setdefault(label, {})[s.model] = Output(label, s.model, sc.status, sc.hard_fail, sc.v2_failures,
                                                            sc.v5_flag, sc.canon)
    return rows(outputs.values(), group_of.__getitem__, lambda lab: cmp_for(probes[lab])), ran


def differs_from_committed(all_rows: list[dict[str, Any]], committed: Mapping[str, Any]) -> list[str]:
    """The two-family models whose short-group correct count is not the committed baselines score's B2 count
    (``committed``: that score's ``table``)."""
    return sorted(m for m in TWO if sum(r["model"] == m and r["group"] == "short" and r["status"] == "correct"
                                        for r in all_rows) != committed[f"B2|{m}"]["correct_at_full_coverage"]["k"])


def _fires(score: Any) -> bool:
    return any(x > 0 for x in score) if isinstance(score, tuple) else score > 0


def _metrics(rs: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    if not rs or any(r[key] is None for r in rs):
        return None
    wrong = [r for r in rs if r["status"] in WRONG]
    right = [r for r in rs if r["status"] == "correct"]
    run = [r for r in rs if r["status"] in ("correct", "incorrect")]
    a = stats.auroc([r[key] for r in run], [r["status"] == "incorrect" for r in run])
    return {"flags_wrong": stats.rate(sum(_fires(r[key]) for r in wrong), len(wrong)),
            "flags_right": stats.rate(sum(_fires(r[key]) for r in right), len(right)),
            "auroc": None if a is None else round(a, 4), "auroc_items": len(run),
            "auroc_errors": sum(r["status"] == "incorrect" for r in run)}


def summarize(all_rows: list[dict[str, Any]], ran: Mapping[str, set[str]]) -> dict[str, Any]:
    """``ran``: per group, the models whose run on that group exists. Per (group, model): ``not_run`` or the metrics."""
    table: dict[str, dict[str, Any]] = {}
    for g in GROUPS:
        table[g] = {}
        for m in MODELS:
            done = (m in ran.get("short", set()) and m in ran.get("long", set())) if g == "all" else m in ran.get(g, set())
            rs = [r for r in all_rows if r["model"] == m and (g == "all" or r["group"] == g)]
            if not done or not rs:
                table[g][m] = {"not_run": True}
                continue
            table[g][m] = {"n": len(rs), "correct_at_full_coverage": stats.rate(sum(r["status"] == "correct" for r in rs), len(rs)),
                           "hard_fail": stats.rate(sum(bool(r["hard_fail"]) for r in rs), len(rs)),
                           **{k: _metrics(rs, k) for k in SCORES}}
    return {"label": "dev", "table": table,
            "note": "Dev only, descriptive. Rates are Wilson 95% on output counts, not clustered by utility. B2 = the "
                    "retry baseline (one call, one V0/V1 retry), sample 0, temperature 0. A score flags an output when "
                    "any component is above its best value. AUROC over runnable outputs (errors/items) is a ranking "
                    "statistic over pairs, so it carries no Wilson interval."}
