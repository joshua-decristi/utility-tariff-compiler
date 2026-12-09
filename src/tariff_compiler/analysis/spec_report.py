"""The energy-spec arm's report ($0, from the committed plans and runs): the arm (GLM effort high B2's output with its
energy from one energy-specification extraction on the whole document, translated by code) against GLM effort high
B2 on the whole document and model-defined scopes, on the same long dev tune instances.

P, the paired instances: the arm's stage-plan instances scored and sent in the arm (a job with a call cut by the run's
stop is left out and counted), in GLM effort high B2 (its subset run, then its representative run,
``long_failures.merge``) and in model-defined scopes (when that run is there). The representative plan is not a stage
plan: its job enters money and runs only. Before a stage plan is scored P is empty and nothing replaces it: the
planned stage-1 counts are shown, labelled planned.

The feasibility block reads the answer key (its canonical energy for every population instance), the documents and
GLM effort high B2's final outputs from the response cache; categories are recomputed (``energy_spec.plans``) and a
stage plan whose recorded counts differ is refused. No instance label, document hash or quote reaches the summary or
the page: documents appear by number only.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tariff_compiler.analysis import arms, long_failures, scorecard
from tariff_compiler.analysis.reasoning_report import Facts, Reader, facts
from tariff_compiler.analysis.scoped_report import SCOPED, Comparator, ScopedRun, comparator, scoped_card, scoped_run
from tariff_compiler.analysis.scorecard_page import TUNE_COLUMNS, reasons, tune_value
from tariff_compiler.analysis.stats import mcnemar_exact
from tariff_compiler.data.blobs import sha256_file
from tariff_compiler.devrun import reasoning_plans as rp
from tariff_compiler.diagnosis.reasons import differing_components
from tariff_compiler.energy_spec import facts as fx
from tariff_compiler.energy_spec import plans
from tariff_compiler.energy_spec.score import check_categories
from tariff_compiler.ir.expand import DAYTYPES
from tariff_compiler.runs import lifecycle, records
from tariff_compiler.runs.preflight import RunRefused
from tariff_compiler.runs.stats import exact_pct, rate
from tariff_compiler.scoped import job as scoped_job

SCORED = arms.SCORED
COMPLETED, PARTIAL = "completed", "started (partial)"
NOT_WRITTEN, NOT_RUN, NOT_SCORED = "not written", "not run", "run, not scored"
C_NOT_RUN, NO_PAIRED = "C not run", "no paired instance"
STAGES = ("stage1", "stage2")
A, B, C, FB = "a", "b", "c", "fb"
ROW_NAMES = {A: "A: GLM effort high B2, whole document (primary)",
             B: "B: Model-defined scopes (segmented; the existing workers' pages)",
             C: "C: Energy spec, whole document", FB: "C/fb: Energy spec, B2 energy kept when untranslated"}
NS = ("never_solved_energy", "never_solved_other")
SPLITS = {"all": None, "never_solved": NS, "always_solved": ("always_solved",), "other": ("other",)}
EXTRA_COLUMNS = ("Own $ / instance", "Billed $ / correct", "Calls stopped at max_tokens", "Reasoning tokens / instance")
PASSING = ("ok", "zero_exempt")
TRANSLATION_COUNTS = ("mid_month_rule", "holiday_dropped", "duplicate_rate")
SUB_FLAGS = ("outside_round_trip", "translator_refused")
LABEL_FLAGS = ("possible_label_issue", "key_value_off_schedule_pages")
RESOLVER_MIN = 3

SPEC = scorecard.Kind(
    "Energy spec", "the retry baseline's final output with its energy from the spec's attempt 0",
    "the retry baseline's final output with its energy from the latest spec that passed its schema",
    "the spec's attempt 0 failed its format, schema, reference, evidence or translation checks, or got no reply",
    None, False, no_abstain="the energy-spec arm does not abstain: every composed output is scored")

TESTS_THE_ARM = (
    "C differs from A in four ways at once: an extra call, an energy-only task, evidence and translation checks fed "
    "into the retry, and the specification format with code translation. C against A therefore tests the arm, not "
    "the representation; first against final spec separates only the retry. The nearest energy-only control with "
    "typed output (the scoped energy part) read retrieved pages, not the whole document, so it does not separate the "
    "format either; the control that would is an energy-only typed-part call on the whole document (queued when "
    "expansion clause (a) fires).")
TRANSLATION_LIMIT = (
    "Facts come from the resolved spec, so a translator fault on a construct the round trip does not exercise (dated "
    "seasons, rest_of_day, size_kwh, cents, holidays) shows as extraction, missing provision or association, not "
    "translation; the outside-round-trip flag marks those outputs.")
CONTROL_LINE = (
    "Queued for the owner before any sentence credits the representation: an energy-only typed-part call on the whole "
    "document (the scoped prompt's calendar and energy kinds, its energy composed into A's program as C's is), on the "
    "stage-1 instances; on attempt 0 only the format and the code translation then differ.")


# --- reading ----------------------------------------------------------------------------------------------------------

def _json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.is_file() else None


def plan_status(root: Path, plan: Mapping[str, Any] | None) -> str:
    """Not written, not run (no marker), run but not scored, completed or partial."""
    if plan is None:
        return NOT_WRITTEN
    marker = lifecycle.read_marker(root / plan["run_dir"])
    if marker is None:
        return NOT_RUN
    if not (root / plan["run_dir"] / "score.json").is_file():
        return NOT_SCORED
    return COMPLETED if lifecycle.completed(marker) else PARTIAL


@dataclass
class Stage:
    """One energy-spec plan: its status, its scored rows and its job records, by label."""

    kind: str
    plan: dict[str, Any] | None
    status: str
    rows: dict[str, dict[str, Any]] = field(default_factory=dict)
    recs: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def scored(self) -> bool:
        return self.status in (COMPLETED, PARTIAL)


def stage(root: Path, kind: str) -> Stage:
    plan = _json(root / plans.plan_file(plans.NAMES[kind]))
    status = plan_status(root, plan)
    if plan is None or status == NOT_RUN:
        return Stage(kind, plan, status)
    recs = {r["label"]: r for r in records.load(root / plan["run_dir"])}
    if status == NOT_SCORED:
        return Stage(kind, plan, status, recs=recs)
    rows = {r["label"]: r for r in arms.items(root, plan["run_dir"]) if r["status"] in SCORED}
    return Stage(kind, plan, status, rows, recs)


# --- the answer key's side: feasibility -------------------------------------------------------------------------------

@dataclass(frozen=True)
class KeyInputs:
    """Per population label: the answer key's canonical program (None when it does not project), the document's
    pages, and GLM effort high B2's final output as a canonical program (None when it has none or it does not
    project)."""

    keys: Mapping[str, dict[str, Any] | None]
    pages: Mapping[str, list[str]]
    b2: Mapping[str, dict[str, Any] | None]


def load_key_inputs(root: Path, population_plan: Mapping[str, Any]) -> KeyInputs:
    """The project's answer key, documents and B2 outputs (the latter replayed from the response cache)."""
    from pydantic import ValidationError

    from tariff_compiler import paths
    from tariff_compiler.compiler.parse import parse_ir
    from tariff_compiler.data import urdb
    from tariff_compiler.energy_spec.score import b2_final
    from tariff_compiler.engine.canon import NotScorable
    from tariff_compiler.ir.importer import ImportFailed
    from tariff_compiler.ir.project import ProjectionError, canonical
    from tariff_compiler.ir.roundtrip import ir_leg
    from tariff_compiler.llm.cache import ResponseCache
    from tariff_compiler.spike import wiring as spike_wiring

    doc_of = {i["label"]: i["doc_sha256"] for i in population_plan["instances"]}
    keys: dict[str, dict[str, Any] | None] = dict.fromkeys(doc_of)
    for r in urdb.iter_snapshot_rows():
        if r.get("label") in doc_of:
            try:
                keys[r["label"]] = ir_leg(urdb.row_to_urdb_json(r))
            except (ImportFailed, ProjectionError, NotScorable):
                keys[r["label"]] = None
    loader = spike_wiring.pages_loader()
    docs = {sha: loader(sha) for sha in set(doc_of.values())}
    b2: dict[str, dict[str, Any] | None] = {}
    for x, base in b2_final(root, ResponseCache(paths.RESPONSE_CACHE_DB)).items():
        parsed = None if base.final is None else parse_ir(base.final.content, base.final.finish_reason)
        try:
            b2[x] = None if parsed is None or parsed.program is None else canonical(parsed.program)
        except (ProjectionError, NotScorable, ValidationError):
            b2[x] = None
    return KeyInputs(keys, {x: docs[d] for x, d in doc_of.items()}, b2)


def _structure(energy: Mapping[str, Any]) -> dict[str, bool | int]:
    cells = fx.price_cells(energy)
    tou = any(len({cells[d, m, h] for h in range(24)}) > 1 for d in DAYTYPES for m in range(12))
    return {"tou": tou, "weekend_differs": any(cells["weekday", m, h] != cells["weekend", m, h]
                                               for m in range(12) for h in range(24)),
            "monthly_patterns": len({tuple(cells[d, m, h] for d in DAYTYPES for h in range(24)) for m in range(12)}),
            "multi_price_tiers": any(len(t) > 1 for t in cells.values())}


def _sum(pairs: Iterable[tuple[int, int]]) -> dict[str, Any]:
    ps = list(pairs)
    return rate(sum(k for k, _ in ps), sum(n for _, n in ps))


def feasibility(k: KeyInputs, cats: Mapping[str, str], docs: Mapping[str, int], comp: Comparator) -> dict[str, Any]:
    """The answer key's energy as facts on every population instance, the round trip, how much of it GLM effort high
    B2 already has (its value recall, and its fact recall on the planned stage 1 for the scale of the expansion rule's
    recall clause), and the arm's ceiling: where B2's output is correct or wrong in energy alone (C replaces only
    energy). Refuses ``ceiling_differs`` when that ceiling on the never-solved instances is not the recomputed
    energy-only set."""
    labels = sorted(cats)
    energies: dict[str, Mapping[str, Any]] = {x: e for x in labels if (e := (k.keys.get(x) or {}).get("energy"))}
    projected = list(energies)
    key_facts = {x: fx.facts(fx.price_cells(energies[x])) for x in projected}
    structure = [_structure(energies[x]) for x in projected]
    printed = sum(fx.printed(r, k.pages[x]) for x in projected for r, _ in key_facts[x])
    ns = [x for x in labels if cats[x] in NS]
    recall = {x: fx.value_recall(fx.price_cells(energies[x]), fx.cell_values(fx.price_cells(
        (k.b2.get(x) or {}).get("energy")))) for x in projected}
    rows = comp.merged.rows if comp.merged is not None else {}

    def energy_only(x: str) -> bool:
        b2, key = k.b2.get(x), k.keys.get(x)
        return x in rows and rows[x].status == "incorrect" and b2 is not None and key is not None \
            and differing_components(key, b2) == ("energy",)

    e = sorted(x for x in labels if cats[x] == "never_solved_energy")
    if (mine := sorted(x for x in ns if energy_only(x))) != e:
        raise RunRefused("ceiling_differs", {"recomputed": len(e), "from_outputs": len(mine)})
    keys = [key for x in projected if (key := k.keys.get(x)) is not None]
    planned = plans.stage1_labels(cats, docs)

    def fact_recall(xs: Iterable[str]) -> dict[str, Any]:
        scores = [fx.match(key_facts[x], fx.facts(fx.price_cells((k.b2.get(x) or {}).get("energy"))))
                  for x in xs if x in key_facts]
        return rate(sum(f.matched_key for f in scores), sum(f.key_facts for f in scores))
    return {
        "population_n": len(labels), "projected": rate(len(projected), len(labels)),
        "facts": sum(len(f) for f in key_facts.values()),
        "facts_per_instance": {str(n): c for n, c in sorted(Counter(len(f) for f in key_facts.values()).items())},
        "structure": {"flat": sum(not s["tou"] for s in structure), "tou": sum(bool(s["tou"]) for s in structure),
                      "weekend_differs": sum(bool(s["weekend_differs"]) for s in structure),
                      "monthly_patterns": {str(n): c for n, c in sorted(Counter(
                          int(s["monthly_patterns"]) for s in structure).items())},
                      "multi_price_tiers": sum(bool(s["multi_price_tiers"]) for s in structure)},
        "other_components": {"fixed": sum(bool(c.get("fixed_monthly")) for c in keys),
                             "demand_flat": sum(c.get("demand_flat") is not None for c in keys),
                             "demand_tou": sum(c.get("demand_tou") is not None for c in keys)},
        "printed": rate(printed, sum(len(f) for f in key_facts.values())),
        "round_trip": rate(sum(fx.round_trip(energies[x]) for x in projected), len(labels)),
        "b2_value_recall": {"never_solved": _sum(recall[x] for x in projected if x in ns),
                            "rest": _sum(recall[x] for x in projected if x not in ns)},
        "b2_fact_recall_planned_stage1": {"all": fact_recall(planned),
                                          "never_solved": fact_recall(x for x in planned if x in ns),
                                          "always_solved": fact_recall(x for x in planned
                                                                       if cats[x] == "always_solved")},
        "ceiling": {"never_solved": rate(len(e), len(ns)),
                    "by_document": {str(d): n for d, n in sorted(Counter(docs[x] for x in e).items())},
                    "population": rate(sum(x in rows and (rows[x].status == "correct" or energy_only(x))
                                           for x in labels), len(labels))}}


# --- the rules on stage 1 ---------------------------------------------------------------------------------------------

def _key_facts(r: Mapping[str, Any]) -> int:
    return int(r["facts_b2"]["key_facts"])


def pooled(rs: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    """Pooled fact recall and precision of ``key`` (``facts_<x>``): every row's key facts count, a row without that
    spec matching none of them."""
    held = [r[key] for r in rs if r.get(key) is not None]
    return {"recall": rate(sum(f["matched_key"] for f in held), sum(_key_facts(r) for r in rs)),
            "precision": rate(sum(f["matched_cand"] for f in held), sum(f["cand_facts"] for f in held))}


def expansion_of(status: str, rows: Sequence[Mapping[str, Any]], ns: Collection[str], always: Collection[str]
                 ) -> dict[str, Any]:
    """The expansion rule on stage 1's scored rows: (a) correct on at least 2 never-solved instances in at least 2
    documents and wrong on no always-solved one, or (b) the final spec's pooled fact recall at least 80%; evaluated
    only when the stage-1 run completed."""
    if status != COMPLETED:
        clause = {PARTIAL: "stage 1 did not complete", NOT_SCORED: "not evaluated (stage 1 not scored)"}.get(
            status, "not evaluated (stage 1 not run)")
        return {"stage1_status": status, "ns_correct": None, "ns_by_document": {}, "ns_documents": None,
                "as_wrong": None, "recall_k": None, "recall_n": None, "expand": False, "clause": clause,
                "control_queued": False}
    solved = [r for r in rows if r["label"] in ns and r["status"] == "correct"]
    by_doc = Counter(int(r["document"]) for r in solved)
    as_wrong = sum(r["label"] in always and r["status"] != "correct" for r in rows)
    recall = pooled(rows, "facts_final_spec")["recall"]
    a = len(solved) >= 2 and len(by_doc) >= 2 and as_wrong == 0
    b = recall["n"] > 0 and 5 * recall["k"] >= 4 * recall["n"]
    clause = "a and b" if a and b else "a" if a else "b" if b else "rule not met"
    return {"stage1_status": status, "ns_correct": len(solved),
            "ns_by_document": {str(d): n for d, n in sorted(by_doc.items())}, "ns_documents": len(by_doc),
            "as_wrong": as_wrong, "recall_k": recall["k"], "recall_n": recall["n"], "expand": a or b,
            "clause": clause, "control_queued": a}


def expansion(root: Path) -> dict[str, Any]:
    """The expansion rule on the committed stage-1 run, never-solved and always-solved from the committed runs (no
    re-scoring)."""
    s = stage(root, "stage1")
    if s.status != COMPLETED:
        return expansion_of(s.status, [], (), ())
    return expansion_of(s.status, list(s.rows.values()), long_failures.never_solved(root),
                        long_failures.always_solved(root))


def resolver(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The resolver trigger on stage 1: at least 3 final specs holding an untranslatable item; final specs refused by
    the translator or the composition are counted beside it, never in it."""
    holding = sum(int(r.get("untranslatable") or 0) > 0 for r in rows)
    refused = sum(r.get("spec_final") is not None and (bool(r["spec_final"]["refusals"])
                                                        or r.get("compose_refused") is not None) for r in rows)
    return {"n": len(rows), "holding_untranslatable": holding, "refused": refused, "fired": holding >= RESOLVER_MIN}


# --- the paired rows --------------------------------------------------------------------------------------------------

@dataclass
class Paired:
    """P and what each row says on it."""

    labels: list[str]
    cats: Mapping[str, str]
    docs: Mapping[str, int]
    c: dict[str, dict[str, Any]]  # the arm's scored rows on P
    comp: Comparator
    b: ScopedRun
    c_recs: dict[str, dict[str, Any]]


def _correct(p: Paired, row: str, x: str) -> bool:
    if row == A:
        return p.comp.correct(x)
    if row == B:
        return bool(p.b.rows[x]["status"] == "correct")
    return bool((p.c[x]["status"] if row == C else p.c[x]["fb_status"]) == "correct")


def _energy_correct(p: Paired, row: str, x: str) -> bool:
    if row == B:
        r = p.b.rows[x]
        return r["status"] == "correct" or (r["status"] == "incorrect" and "energy" not in r["components"])
    return bool(p.c[x]["energy_correct"][{A: "b2", C: "spec", FB: "fb"}[row]])


def _usage(rd: Reader, p: Paired, row: str, labels: Sequence[str]) -> tuple[Facts | None, float]:
    """The row's call facts on ``labels`` (B2's calls included for the arm's rows, whose $ counts them) and its total
    list $ (cost rule)."""
    price = rp.price_of(plans.MODEL)
    if row == A:
        return facts(rd, price, [p.comp.recs[x] for x in labels]), sum(p.comp.cards[x].usd for x in labels)
    if row == B:
        if not p.b.ran:
            return None, 0.0
        return (facts(rd, price, [{"attempts": scoped_job.saved_attempts(p.b.recs[x])} for x in labels]),
                sum(p.b.rows[x]["own_usd"] + p.b.rows[x]["locator_usd"] for x in labels))
    recs = [*(p.c_recs[x] for x in labels if x in p.c_recs), *(p.comp.recs[x] for x in labels)]
    return facts(rd, price, recs), sum(p.c[x]["own_usd"] + p.c[x]["b2_usd"] for x in labels)


def _per(total: float, n: int) -> float | None:
    return round(total / n, 9) if n else None


def _scorecard(rd: Reader, p: Paired) -> list[dict[str, Any]]:
    price = rp.price_of(plans.MODEL)
    out: list[dict[str, Any]] = []
    for row, kind in ((A, scorecard.B2), (B, SCOPED), (C, SPEC)):
        if row == B and not p.b.ran:
            out.append({"name": ROW_NAMES[B], "status": p.b.status})
            continue
        if row == A:
            cards = [p.comp.cards[x] for x in p.labels]
            own = facts(rd, price, [p.comp.recs[x] for x in p.labels])
        elif row == B:
            cards = [scoped_card(p.b.rows[x]) for x in p.labels]
            own = facts(rd, price, [{"attempts": scoped_job.saved_attempts(p.b.recs[x])} for x in p.labels])
        else:
            cards = [scorecard.Card(x, p.c[x].get("eiaid"), "long", p.c[x]["status"] == "correct",
                                    p.c[x]["status"] in ("correct", "incorrect"),
                                    round(p.c[x]["own_usd"] + p.c[x]["b2_usd"], 9),
                                    p.c[x]["first_status"] == "correct", bool(p.c[x]["flagged"]), None)
                     for x in p.labels]
            own = facts(rd, price, [p.c_recs[x] for x in p.labels if x in p.c_recs])
        all_calls, _ = _usage(rd, p, row, p.labels)
        assert all_calls is not None
        correct = sum(c.correct for c in cards)
        own_usd = sum(p.comp.cards[x].usd if row == A else p.b.rows[x]["own_usd"] if row == B
                      else p.c[x]["own_usd"] for x in p.labels)
        out.append({"name": ROW_NAMES[row], "status": "scored", "cell": scorecard.cell(cards, kind, False),
                    "own_usd_per_instance": _per(own_usd, len(cards)),
                    "billed_usd_per_correct": None if all_calls.billed_missing or not correct
                    else round(all_calls.billed / correct, 7), "billed_missing": all_calls.billed_missing,
                    "stopped_at_max_tokens": own.length,
                    "reasoning_tokens_per_instance": _per(own.reasoning, len(cards))})
    return out


def _split(p: Paired, name: str) -> list[str]:
    want = SPLITS[name]
    return [x for x in p.labels if want is None or p.cats[x] in want]


def _accuracy(rd: Reader, p: Paired) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for name in SPLITS:
        labels = _split(p, name)
        rows = []
        for row in (A, B, C, FB):
            if row == B and not p.b.ran:
                rows.append({"name": ROW_NAMES[B], "status": p.b.status})
                continue
            n = len(labels)
            correct = sum(_correct(p, row, x) for x in labels)
            f, usd = _usage(rd, p, row, labels)
            completion = (sum(int(p.c[x].get("completion_tokens") or 0) for x in labels) if row in (C, FB)
                          else f.completion if f is not None else 0)
            entry: dict[str, Any] = {"name": ROW_NAMES[row], "status": "scored", "n": n,
                                     "correct": rate(correct, n),
                                     "energy_correct": rate(sum(_energy_correct(p, row, x) for x in labels), n),
                                     "output_tokens_per_instance": _per(completion, n),
                                     "usd_per_instance": _per(usd, n), "usd_per_correct": _per(usd, correct)}
            if row != A:
                reg = sum(_correct(p, A, x) and not _correct(p, row, x) for x in labels)
                gain = sum(_correct(p, row, x) and not _correct(p, A, x) for x in labels)
                entry |= {"regressions": reg, "gains": gain, "mcnemar_one_sided_p": mcnemar_exact(gain, reg, "greater")}
            rows.append(entry)
        out[name] = rows
    return out


def _spec_facts(p: Paired) -> dict[str, Any]:
    def block(rs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        def values(key: str) -> dict[str, Any]:
            return rate(sum(r[key][0] for r in rs if r.get(key) is not None),
                        sum(r["value_recall_b2"][1] for r in rs))
        return {"n": len(rs), "first_spec": pooled(rs, "facts_first_spec"),
                "final_spec": pooled(rs, "facts_final_spec"),
                "b2_recall": pooled(rs, "facts_b2")["recall"], "arm_recall": pooled(rs, "facts_arm")["recall"],
                "value_recall": {"spec": values("value_recall_spec"), "b2": values("value_recall_b2"),
                                 "arm": values("value_recall_arm")}}
    rows = [p.c[x] for x in p.labels]
    by_doc = sorted({p.docs[x] for x in p.labels})
    return {"all": block(rows), "by_document": {str(d): block([p.c[x] for x in p.labels if p.docs[x] == d])
                                                for d in by_doc}}


def _location(p: Paired) -> dict[str, Any]:
    located = [p.c[x]["location"] for x in p.labels if "location" in p.c[x]]
    classes: dict[str, Any] = {}
    for cls in fx.CLASSES:
        held = [loc for loc in located if loc["class"] == cls]
        classes[cls] = {"n": len(held), **{f: {"with": sum(f in loc["flags"] for loc in held),
                                               "without": sum(f not in loc["flags"] for loc in held)}
                                           for f in SUB_FLAGS}}

    def subs(cls: str) -> dict[str, int]:
        return dict(sorted(Counter(str(loc["sub_kind"]) for loc in located if loc["class"] == cls).items()))
    return {"wrong": len(located), "classes": classes, "composition_sub_kinds": subs("composition_execution"),
            "association_sub_kinds": subs("association"),
            "label_flags": {f: sum(f in loc["flags"] for loc in located) for f in LABEL_FLAGS}}


def _check_rates(rs: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    specs = [r[key] for r in rs if r.get(key) is not None]
    by_kind: dict[str, dict[str, Any]] = {}
    for kind in ("schedule", *(k for k in ("seasons", "periods", "tiers", "rates", "exceptions", "cross_references",
                                           "ambiguities"))):
        n = len(specs) if kind == "schedule" else sum(s["items"][kind] for s in specs)
        codes: Counter[str] = Counter()
        for s in specs:
            codes.update(s["codes"].get(kind, {}))
        if n:
            by_kind[kind] = {"items": n, "codes": {c: rate(v, n) for c, v in sorted(codes.items())}}
    return {"specs": len(specs), "by_kind": by_kind, "passes": rate(sum(bool(s["passes"]) for s in specs), len(rs))}


def _failed_codes(r: Mapping[str, Any]) -> set[str]:
    s = r.get("spec_final")
    return set() if s is None else {c for kind in s["codes"].values() for c in kind if c not in PASSING}


def _checks(p: Paired) -> dict[str, Any]:
    rows = [p.c[x] for x in p.labels]
    wrong = [r for r in rows if r["status"] != "correct"]
    right = [r for r in rows if r["status"] == "correct"]

    def final_flag(r: Mapping[str, Any]) -> bool:
        return r.get("spec_final") is None or not r["spec_final"]["passes"]
    signals = {name: {"first": rate(sum(bool(r["flagged"]) for r in rs), len(rs)),
                      "final": rate(sum(final_flag(r) for r in rs), len(rs))}
               for name, rs in (("wrong", wrong), ("correct", right))}
    codes = sorted({c for r in rows for c in _failed_codes(r)})
    return {"first": _check_rates(rows, "spec_first"), "final": _check_rates(rows, "spec_final"),
            "signals": signals, "by_code": {c: {"wrong": rate(sum(c in _failed_codes(r) for r in wrong), len(wrong)),
                                                "correct": rate(sum(c in _failed_codes(r) for r in right), len(right))}
                                            for c in codes}}


def _translation(p: Paired) -> dict[str, Any]:
    finals = [p.c[x]["spec_final"] for x in p.labels if p.c[x].get("spec_final") is not None]
    rows = [p.c[x] for x in p.labels]
    return {"specs": len(finals),
            "refusals": dict(sorted(Counter(code for s in finals for code in s["refusals"]).items())),
            "counts": {k: sum(int(s["counts"].get(k, 0)) for s in finals) for k in TRANSLATION_COUNTS},
            "prices_summed": sum(int(r.get("prices_summed") or 0) for r in rows),
            "too_many_periods": sum(r.get("compose_refused") == "too_many_periods" for r in rows),
            "untranslatable": sum(int(r.get("untranslatable") or 0) for r in rows),
            "specs_untranslatable": sum(int(r.get("untranslatable") or 0) > 0 for r in rows)}


# --- stages, money, runs, settings ------------------------------------------------------------------------------------

def _doc_counts(labels: Iterable[str], cats: Mapping[str, str], docs: Mapping[str, int]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for x in sorted(labels, key=lambda y: (docs[y], plans.CATEGORIES.index(cats[y]))):
        out.setdefault(str(docs[x]), dict.fromkeys(plans.CATEGORIES, 0))[cats[x]] += 1
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def _stages(stages: Mapping[str, Stage], cats: Mapping[str, str], docs: Mapping[str, int], P: Sequence[str]
            ) -> list[dict[str, Any]]:
    out = []
    for kind in STAGES:
        s = stages[kind]
        if s.plan is None and kind == "stage2":
            continue
        labels = [i["label"] for i in s.plan["instances"]] if s.plan is not None else plans.stage1_labels(cats, docs)
        out.append({"stage": kind, "source": s.status if s.scored else "planned, C not run",
                    "n": len(labels), "counts": plans.category_counts(cats, labels),
                    "by_document": _doc_counts(labels, cats, docs), "paired_n": sum(x in set(P) for x in labels)})
    return out


def _money(rd: Reader, root: Path, stages: Mapping[str, Stage]) -> dict[str, Any]:
    spend = []
    for kind in plans.KINDS:
        s = stages[kind]
        if s.plan is None or s.status == NOT_RUN:
            continue
        f = facts(rd, rp.price_of(plans.MODEL), list(s.recs.values()), live_only=True)
        spend.append({"name": plans.NAMES[kind], "list_usd": f.list_usd, "charged_usd": f.charged,
                      "billed_usd": None if f.billed_missing else f.billed, "billed_missing": f.billed_missing})
    keep = ("rep_usd", "representative_spend_usd", "stage1_spend_usd", "available_usd", "sized_usd", "n", "mean_usd")
    sizing = {}
    for kind in STAGES:
        if "sizing" in (plan := stages[kind].plan or {}):
            sizing[kind] = {k: v for k, v in plan["sizing"].items() if k in keep}
    return {"spend": spend, "sizing": sizing, "sub_budget_usd": plans.SUB_BUDGET_USD}


def _runs(root: Path, stages: Mapping[str, Stage]) -> list[dict[str, Any]]:
    out = []
    for kind in plans.KINDS:
        s = stages[kind]
        entry: dict[str, Any] = {"name": plans.NAMES[kind], "plan": plans.plan_file(plans.NAMES[kind]),
                                 "status": s.status, "rows": len(s.rows) if s.scored else None}
        score = None if s.plan is None else _json(root / s.plan["run_dir"] / "score.json")
        if score is not None:
            entry |= {k: score.get(k) for k in ("replay_mismatches", "cache_misses", "cut_by_stop")}
        out.append(entry)
    return out


def _settings(root: Path) -> dict[str, Any]:
    price = rp.price_of(plans.MODEL)
    prompt = root / plans.PROMPT
    return {"model": plans.MODEL, "endpoint": price.endpoint, "provider": price.provider_name,
            "usd_per_m_in": price.usd_per_m_in, "usd_per_m_out": price.usd_per_m_out,
            "effort": plans.SETTINGS["reasoning"]["effort"], "max_tokens": plans.SETTINGS["max_tokens"],
            "temperature": plans.TEMPERATURE,
            "prompt": {"path": plans.PROMPT, "sha256": sha256_file(prompt) if prompt.is_file() else None},
            "rules": dict(plans.RULES)}


# --- the summary ------------------------------------------------------------------------------------------------------

def _paired(stages: Mapping[str, Stage], comp: Comparator, b: ScopedRun) -> tuple[list[str], dict[str, Any], int]:
    c = {x: r for kind in STAGES for x, r in stages[kind].rows.items()}
    cut = sum(bool(r["cut_by_stop"]) for r in c.values())
    P = sorted(x for x, r in c.items() if r["sent"] and x in comp.sent and (not b.ran or x in b.sent))
    a_rows = comp.merged.rows if comp.merged is not None else {}
    if bad := sum(c[x]["b2_status"] != a_rows[x].status for x in P):
        raise RunRefused("b2_status_differs", bad)
    return P, c, cut


def summarize(root: Path, rescore: plans.Rescore | None = None, *,
              categories: Callable[[Path], dict[str, str]] | None = None,
              key_inputs: Callable[[Path, Mapping[str, Any]], KeyInputs] = load_key_inputs) -> dict[str, Any]:
    """``rescore`` re-derives GLM effort high B2's never-solved outputs for the categories (default: the long-document
    diagnosis' own); ``categories`` and ``key_inputs`` replace the recomputed categories and the answer-key side."""
    if categories is None:
        if rescore is None:
            from tariff_compiler.devrun.commands import long_failure_outputs
            rescore = long_failure_outputs
        resc = rescore

        def categories(r: Path) -> dict[str, str]:
            return plans.categories(r, resc)
    cats = categories(root)
    population_plan = _json(root / plans.COMPARATOR)
    docs = plans.doc_numbers(list(cats), {i["label"]: i for i in population_plan["instances"]})
    stages = {kind: stage(root, kind) for kind in plans.KINDS}
    for kind in STAGES:
        if (plan := stages[kind].plan) is not None:
            check_categories(plan, cats)
    rd = Reader(root, {})
    comp = comparator(root, rd, "long")
    b = scoped_run(root, "model", "long")
    P, c, cut = _paired(stages, comp, b)
    p = Paired(P, cats, docs, c, comp, b, {x: r for kind in STAGES for x, r in stages[kind].recs.items()})
    ran = any(stages[k].scored for k in STAGES)
    empty = None if P else C_NOT_RUN if not ran else NO_PAIRED
    s1 = stages["stage1"]
    s1_rows = list(s1.rows.values())
    exp = expansion_of(s1.status, s1_rows, {x for x, v in cats.items() if v in NS},
                       {x for x, v in cats.items() if v == "always_solved"})
    return {
        "label": "dev", "rules": dict(plans.RULES), "tests_the_arm": TESTS_THE_ARM,
        "measures": [{"key": k, "name": nm, "definition": d} for k, nm, d in scorecard.MEASURES],
        "spec_definitions": {"first_output": SPEC.first_output, "final_output": SPEC.final_output,
                             "flagged": SPEC.flagged},
        "settings": _settings(root),
        "feasibility": feasibility(key_inputs(root, population_plan), cats, docs, comp),
        "stages": _stages(stages, cats, docs, P), "paired_n": len(P), "cut_by_stop": cut, "empty": empty,
        "scorecard": None if empty else _scorecard(rd, p),
        "accuracy": None if empty else _accuracy(rd, p),
        "spec_facts": None if empty else _spec_facts(p),
        "location": None if empty else _location(p),
        "checks": None if empty else _checks(p),
        "translation": None if empty else _translation(p),
        "resolver": resolver(s1_rows) if s1.scored else None,
        "expansion": exp,
        "money": _money(rd, root, stages),
        "runs": _runs(root, stages),
    }


# --- the page ---------------------------------------------------------------------------------------------------------

INTRO = ("Dev tune instances only (long documents). Exploratory: the same tune instances informed earlier choices, "
         "stage 1 is selected on outcome, and there is no multiplicity correction. Counts with Wilson 95% intervals; "
         "the one-sided exact McNemar test is reported and decides nothing. List $ is the reported tokens at the "
         "plans' price table; billed $ is what the provider recorded in each reply. Written by "
         "`uv run utc dev-spec-report` from the committed plans and runs at $0.")


def _line(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(cols: Sequence[str]) -> list[str]:
    return [_line(cols), _line(["---"] * len(cols))]


def _usd(x: Any) -> str:
    return "—" if x is None else f"${x:.6f}"


def _val(x: Any) -> str:
    return "—" if x is None else str(x)


def _kv(d: Mapping[str, Any] | None) -> str:
    return "—" if not d else ", ".join(f"{k} {v}" for k, v in d.items())


def _kn(r: Mapping[str, Any]) -> str:
    return f"{r['k']}/{r['n']}"


def _rate(r: Mapping[str, Any]) -> str:
    return exact_pct(r) if r["n"] else _kn(r)


def _settings_page(s: Mapping[str, Any]) -> list[str]:
    return [f"- Model `{s['model']}` on `{s['endpoint']}` ({s['provider']}), ${s['usd_per_m_in']:g} in and "
            f"${s['usd_per_m_out']:g} out per 1M tokens; reasoning effort {s['effort']}, max_tokens "
            f"{s['max_tokens']}, temperature {s['temperature']:g}.",
            f"- Spec prompt `{s['prompt']['path']}` sha256 `{_val(s['prompt']['sha256'])}`.", "", "Rules:", "",
            *(f"- **{k}.** {v}" for k, v in s["rules"].items())]


def _feasibility_page(f: Mapping[str, Any]) -> list[str]:
    st, oc, ce = f["structure"], f["other_components"], f["ceiling"]
    return [f"- The answer key's energy projects to facts on {_kn(f['projected'])} population instances; "
            f"{f['facts']} facts; facts per instance: {_kv(f['facts_per_instance'])}.",
            f"- Energy by hour: flat {st['flat']}, time-of-use {st['tou']}; weekend differs from weekday "
            f"{st['weekend_differs']}; distinct monthly patterns: {_kv(st['monthly_patterns'])}; multi-price tiers "
            f"{st['multi_price_tiers']}. Other components: fixed {oc['fixed']}, flat demand {oc['demand_flat']}, "
            f"time-of-use demand {oc['demand_tou']}.",
            f"- Key energy values printed in their document (as printed, or ¢↔$): {_rate(f['printed'])}.",
            f"- Round trip (answer key to spec by code, translated and composed back): {_rate(f['round_trip'])}.",
            f"- A's value recall: never-solved {_rate(f['b2_value_recall']['never_solved'])}; the rest "
            f"{_rate(f['b2_value_recall']['rest'])}. A's fact recall on the planned stage 1 (the scale of the "
            f"expansion rule's recall clause): {_kn(f['b2_fact_recall_planned_stage1']['all'])} (never-solved "
            f"{_kn(f['b2_fact_recall_planned_stage1']['never_solved'])}, always-solved "
            f"{_kn(f['b2_fact_recall_planned_stage1']['always_solved'])}).",
            f"- C's ceiling (A's output wrong in energy alone): never-solved {_rate(ce['never_solved'])}, by document "
            f"{_kv(ce['by_document'])}; every population instance (A correct, or wrong in energy alone) "
            f"{_rate(ce['population'])}."]


def _stages_page(s: Mapping[str, Any]) -> list[str]:
    lines = [f"P (paired instances): {s['paired_n']}; jobs cut by the run's stop: {s['cut_by_stop']}.", "",
             *_table(["Stage", "Source", "Document", "Never-solved, energy only", "Never-solved, other",
                      "Always-solved", "Other", "Paired"])]
    for st in s["stages"]:
        for d, counts in st["by_document"].items():
            lines.append(_line([st["stage"], st["source"], d, *(str(counts[c]) for c in plans.CATEGORIES), "—"]))
        lines.append(_line([st["stage"], st["source"], "all", *(str(st["counts"][c]) for c in plans.CATEGORIES),
                            str(st["paired_n"])]))
    return lines


def _none(s: Mapping[str, Any]) -> list[str]:
    return [f"— ({s['empty']})"]


def _scorecard_page(s: Mapping[str, Any]) -> list[str]:
    if s["scorecard"] is None:
        return _none(s)
    names = {m["key"]: m["name"] for m in s["measures"]}
    keys = [m["key"] for m in s["measures"]]
    lines = _table(["Row", "n", *(col for col, _ in TUNE_COLUMNS), *EXTRA_COLUMNS])
    width = 1 + len(TUNE_COLUMNS) + len(EXTRA_COLUMNS)
    for r in s["scorecard"]:
        if "cell" not in r:
            lines.append(_line([r["name"], r["status"], *["—"] * (width - 1)]))
            continue
        billed = f"— ({r['billed_missing']} without a billed cost)" if r["billed_missing"] else \
            _usd(r["billed_usd_per_correct"])
        c = r["cell"]
        lines.append(_line([r["name"], str(c["n"]), *(tune_value(c, k) for _, k in TUNE_COLUMNS),
                            _usd(r["own_usd_per_instance"]), billed, str(r["stopped_at_max_tokens"]),
                            _val(r["reasoning_tokens_per_instance"])]))
    d = s["spec_definitions"]
    return [f"C: first output is {d['first_output']}; final output is {d['final_output']}; flagged when "
            f"{d['flagged']}. C's $ includes A's calls on the instance (C needs A's output).", "",
            *lines, *reasons([(r["name"], r["cell"]) for r in s["scorecard"] if "cell" in r], keys, names)]


def _accuracy_page(s: Mapping[str, Any]) -> list[str]:
    if s["accuracy"] is None:
        return _none(s)
    lines: list[str] = []
    for split, rows in s["accuracy"].items():
        lines += ["", f"### {split.replace('_', ' ').capitalize()}", "",
                  *_table(["Row", "n", "Correct", "Energy correct", "Regressions", "Gains", "McNemar one-sided p",
                           "Output tokens / instance", "$ / compilation", "$ / correct"])]
        for r in rows:
            if r["status"] != "scored":
                lines.append(_line([r["name"], r["status"], *["—"] * 8]))
                continue
            p = r.get("mcnemar_one_sided_p")
            lines.append(_line([r["name"], str(r["n"]), _rate(r["correct"]), _rate(r["energy_correct"]),
                                _val(r.get("regressions")), _val(r.get("gains")), "—" if p is None else f"{p:.4f}",
                                _val(r["output_tokens_per_instance"]), _usd(r["usd_per_instance"]),
                                _usd(r["usd_per_correct"])]))
    return lines[1:]


def _facts_line(name: str, b: Mapping[str, Any]) -> str:
    v = b["value_recall"]
    return _line([name, str(b["n"]), _rate(b["first_spec"]["recall"]), _rate(b["first_spec"]["precision"]),
                  _rate(b["final_spec"]["recall"]), _rate(b["final_spec"]["precision"]), _rate(b["b2_recall"]),
                  _rate(b["arm_recall"]), _rate(v["spec"]), _rate(v["b2"]), _rate(v["arm"])])


def _spec_facts_page(s: Mapping[str, Any]) -> list[str]:
    f = s["spec_facts"]
    if f is None:
        return _none(s)
    return [*_table(["Document", "n", "First spec recall", "First spec precision", "Final spec recall",
                     "Final spec precision", "A fact recall", "C fact recall", "Spec value recall", "A value recall",
                     "C value recall"]),
            _facts_line("all", f["all"]), *(_facts_line(d, b) for d, b in f["by_document"].items())]


def _location_page(s: Mapping[str, Any]) -> list[str]:
    loc = s["location"]
    if loc is None:
        return _none(s)
    lines = [f"Wrong C final outputs: {loc['wrong']}. {TRANSLATION_LIMIT}", "",
             *_table(["Class", "n", "Outside round trip (with / without)", "Translator refused (with / without)"])]
    for cls, c in loc["classes"].items():
        lines.append(_line([cls, str(c["n"]), *(f"{c[f]['with']} / {c[f]['without']}" for f in SUB_FLAGS)]))
    lf = loc["label_flags"]
    return [*lines, "", f"- Composition sub-kinds: {_kv(loc['composition_sub_kinds'])}.",
            f"- Association sub-kinds: {_kv(loc['association_sub_kinds'])}.",
            f"- Possible label issue: {lf['possible_label_issue']}; of them, key value off the schedule pages: "
            f"{lf['key_value_off_schedule_pages']}."]


def _check_rates_page(name: str, c: Mapping[str, Any]) -> list[str]:
    lines = [f"{name}: {c['specs']} specs; passes every check {_rate(c['passes'])}."]
    for kind, b in c["by_kind"].items():
        lines.append(f"- {kind} ({b['items']} items): " + (", ".join(f"{code} {_rate(r)}" for code, r in
                                                                     b["codes"].items()) or "—"))
    return lines


def _checks_page(s: Mapping[str, Any]) -> list[str]:
    c = s["checks"]
    if c is None:
        return _none(s)
    sig = c["signals"]
    lines = [*_check_rates_page("Attempt 0", c["first"]), "", *_check_rates_page("Final", c["final"]), "",
             f"As signals: of wrong C outputs, flagged on attempt 0 {_rate(sig['wrong']['first'])}, final spec "
             f"failing a check or missing {_rate(sig['wrong']['final'])}; of correct ones, "
             f"{_rate(sig['correct']['first'])} and {_rate(sig['correct']['final'])}.", ""]
    if c["by_code"]:
        lines += [*_table(["Code (final spec)", "Among wrong", "Among correct"]),
                  *(_line([code, _rate(v["wrong"]), _rate(v["correct"])]) for code, v in c["by_code"].items())]
    return lines


def _translation_page(s: Mapping[str, Any]) -> list[str]:
    lines = []
    t = s["translation"]
    if t is None:
        lines += _none(s)
    else:
        lines += [f"- Final specs {t['specs']}; translator refusals: {_kv(t['refusals'])}.",
                  f"- Counts: {_kv(t['counts'])}; prices summed {t['prices_summed']}; too many periods "
                  f"{t['too_many_periods']}; untranslatable items {t['untranslatable']} in {t['specs_untranslatable']} "
                  "final specs."]
    r = s["resolver"]
    lines.append("- Resolver trigger: not evaluated (stage 1 not run)." if r is None else
                 f"- Resolver trigger (stage 1): {r['holding_untranslatable']} of {r['n']} final specs hold an "
                 f"untranslatable item (fires at {RESOLVER_MIN}): {'fired' if r['fired'] else 'not fired'}; final "
                 f"specs refused by the translator or the composition, not in the trigger: {r['refused']}.")
    return lines


def expansion_lines(e: Mapping[str, Any]) -> list[str]:
    if e["ns_correct"] is None:
        return [f"- Expansion: {e['clause']}."]
    lines = [f"- Expansion: {'expand' if e['expand'] else 'no'} ({e['clause']}). Never-solved correct "
             f"{e['ns_correct']} in {e['ns_documents']} documents (by document: {_kv(e['ns_by_document'])}); "
             f"always-solved wrong {e['as_wrong']}; final spec pooled fact recall {e['recall_k']}/{e['recall_n']}."]
    if e["control_queued"]:
        lines.append(f"- {CONTROL_LINE}")
    return lines


def _money_page(m: Mapping[str, Any]) -> list[str]:
    lines = [f"Sub-budget ${m['sub_budget_usd']:.2f}."]
    for kind, sz in m["sizing"].items():
        lines.append(f"- {kind} sizing: " + ", ".join(f"{k} {_usd(v) if 'usd' in k else v}" for k, v in sz.items()))
    lines += ["", *_table(["Run", "List $", "Ledger charge $", "Provider billed $"])]
    lines += [_line([f"`{x['name']}`", _usd(x["list_usd"]), _usd(x["charged_usd"]),
                     f"— ({x['billed_missing']} without a billed cost)" if x["billed_missing"]
                     else _usd(x["billed_usd"])]) for x in m["spend"]]
    if not m["spend"]:
        lines.append(_line(["none run", "—", "—", "—"]))
    return lines


def _runs_page(runs: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = _table(["Plan", "Status", "Rows", "Replay mismatches", "Cache misses", "Cut by the run's stop"])
    for r in runs:
        lines.append(_line([f"`{r['plan']}`", r["status"], _val(r.get("rows")), _val(r.get("replay_mismatches")),
                            _val(r.get("cache_misses")), _val(r.get("cut_by_stop"))]))
    return lines


def render(s: Mapping[str, Any]) -> str:
    lines = ["# Energy-charge specification on GLM at reasoning effort high (dev)", "", INTRO, "",
             "## 1. Settings and rules", "", s["tests_the_arm"], "", *_settings_page(s["settings"]),
             "", "## 2. Feasibility", "", *_feasibility_page(s["feasibility"]),
             "", "## 3. Stages", "", *_stages_page(s),
             "", "## 4. Scorecard", "", *_scorecard_page(s),
             "", "## 5. Accuracy", "", *_accuracy_page(s),
             "", "## 6. Spec facts", "", *_spec_facts_page(s),
             "", "## 7. Failure location", "", *_location_page(s),
             "", "## 8. Checks", "", *_checks_page(s),
             "", "## 9. Translation", "", *_translation_page(s),
             "", "## 10. Expansion, money and runs", "", *expansion_lines(s["expansion"]), "",
             *_money_page(s["money"]), "", *_runs_page(s["runs"])]
    return "\n".join(lines) + "\n"


__all__ = ["SPEC", "KeyInputs", "Stage", "expansion", "expansion_lines", "expansion_of", "feasibility",
           "load_key_inputs", "pooled", "render", "resolver", "stage", "summarize"]
