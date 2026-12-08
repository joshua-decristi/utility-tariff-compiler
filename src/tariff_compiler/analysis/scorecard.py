"""The dev scorecard: every arm's first-attempt and final accuracy, error detection, false flags, correction,
incorrect outputs accepted as valid, coverage and $, by document length, from the runs already scored ($0).

An arm's final status, group, utility and list $ per instance come from its loader in ``arms``; what the scorecard
adds per instance (was the first output correct, did the arm's own checks flag it, did the arm accept its output)
comes from a reader of fields the scorers already wrote (``Extra``). Each arm has a ``Kind``: what its first and final
outputs are, what counts as flagged and as accepted, and which measures it has no notion of. A measure an arm has no
notion of is absent with its reason, never 0; an instance whose fact is unknown is left out of the measures that need
that fact and counted, with its reason.

Tune instances get Wilson 95% intervals; the dev holdout is counts only. No instance label reaches the summary.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NamedTuple

from tariff_compiler import holdout
from tariff_compiler.analysis import arms, rehearsal
from tariff_compiler.analysis.arms import ARMS, HOLDOUT_RUNS, QWEN, SCORED, Outcome
from tariff_compiler.bench.plan import DEEPSEEK, GLM
from tariff_compiler.orchestrator.machine import REPLAY_CACHE_MISS
from tariff_compiler.runs import records
from tariff_compiler.runs.stats import rate

M3, M4 = "runs/m3-dev", "runs/m4-dev"  # the baselines run, and the loop runs' scoring
FACTS = ("first_output", "flagged", "accepted")


class Extra(NamedTuple):
    """What a reader adds to an arm's outcome, per label."""

    first_correct: bool | None  # None: the first output was not scored (left out, counted)
    flagged: bool | None  # None: not known for this instance (left out, counted)
    accepted: bool | None  # None: not known for this instance (left out, counted)


@dataclass(frozen=True)
class Card:
    """One instance of one arm."""

    label: str
    eiaid: int | None
    group: str  # short | long
    correct: bool  # the final output is correct
    runnable: bool  # the final output is a runnable program (scored correct or incorrect)
    usd: float
    first_correct: bool | None
    flagged: bool | None
    accepted: bool | None


@dataclass(frozen=True)
class Kind:
    """An arm's definitions, listed on the page. ``flagged`` None: the arm runs no check; ``accepted`` None: it never
    abstains. ``no_*``: why a measure does not exist for the arm ("" when it does). ``left_out``: per fact that can be
    unknown for the arm (first_output, flagged, accepted), why."""

    name: str
    first_output: str
    final_output: str
    flagged: str | None
    accepted: str | None
    first_is_final: bool
    no_check: str = ""
    no_correction: str = ""
    no_abstain: str = ""
    left_out: Mapping[str, str] = field(default_factory=dict)


Reader = Callable[[Path], dict[str, Extra]]

B1 = Kind("B1", "the one call's reply", "the same reply", None, None, True,
          no_check="B1 runs no check on its output", no_correction="B1 has no correction step",
          no_abstain="B1 does not abstain: every output is returned")
B2 = Kind("B2", "attempt 0: the same run's B1 reply for this instance and model", "the latest attempt with a reply",
          "attempt 0 returned no reply, or its reply failed the parse, V0 or V1 (the condition that starts B2's one "
          "retry)", None, False, no_abstain="B2 does not abstain: every output is returned",
          left_out={"first_output": "no stored B1 row for this instance and model, so attempt 0 was not scored",
                    "flagged": "no stored B2 row for this instance and model"})
_MACHINE_LEFT_OUT = {
    "first_output": "the first compile is not the baselines run's GLM attempt 0 (cache keys differ), so it was not "
                    "scored, or no stored row",
    "flagged": "the first compile passed its checks and the replay then needed a call the run never made, so the "
               "later check is unknown, or no stored row",
    "accepted": "the replay needed a call the run never made, or no stored row"}
_MACHINE_FLAG = ("the first compile returned no reply or did not pass its checks, or the run abstained without a "
                 "repair")
LOOP = Kind("Repair loop", "the first compile's reply, scored as the baselines run's GLM attempt 0 when it is the same "
            "call", "the best guess at the chosen R_max, accepted or abstained on", _MACHINE_FLAG,
            "the run accepted its output", False, left_out=_MACHINE_LEFT_OUT)
FULL = replace(LOOP, name="Full system (dev proxy)", final_output="the best guess of the proxy replay",
               flagged=_MACHINE_FLAG + " (the checks include V5, whose load is scaled from the answer key: not a "
                                       "label-free check; this arm is a dev proxy; the abstain clause covers V4 "
                                       "over tau)")
B2N = Kind("Self-consistency", "sample 0's attempt 0: the baselines run's GLM B1 reply",
           "the sample chosen by behavioural-majority selection among 3",
           "sample 0's attempt 0 failed B2's retry check, or sample 0 is not in the winning behavioural cluster", None,
           False, no_abstain="self-consistency does not abstain: the selected output is always returned",
           left_out={"first_output": "no stored B1 GLM row for this instance, so sample 0's attempt 0 was not scored",
                     "flagged": "no stored baselines-run B2 GLM row for this instance"})
AGENT = Kind("Agent", "the submitted program", "the same submission",
             "the run ended without a submission, or the submitted program failed the run's own V0 and V1 check",
             None, True, no_correction="the run ends at its first submission: nothing after it corrects it",
             no_abstain="the agent does not abstain: every submission is scored",
             left_out={"flagged": "no stored row with the run's end and check"})
CODE_MODE = replace(AGENT, name="Code Mode", first_output="the program submitted from the sandbox")
WORKERS = Kind("Workers", "attempt 0 of the compile worker's first compile",
               "the best guess after at most one critic repair, accepted or abstained on",
               "the critic's repair was made, the critic kept a finding on the first compile, the run abstained (a "
               "first compile that fails V0, V1, runnable or V2 abstains), or the compile worker retried attempt 0 "
               "(it failed V0 or V1)", "the run accepted its output", False,
               left_out={"first_output": "the compile worker retried attempt 0 after a V1 finding; only the retried "
                                         "output was scored, or no stored record",
                         "flagged": "no stored record of the compile worker's calls",
                         "accepted": "no stored row"})


# --- readers ----------------------------------------------------------------------------------------------------------

def _scored(rows: list[dict[str, Any]], **match: str) -> list[dict[str, Any]]:
    return [r for r in rows if r["status"] in SCORED and all(r.get(k) == v for k, v in match.items())]


def _retry_flag(b2_row: Mapping[str, Any]) -> bool:
    """B2's retry condition on attempt 0: no reply, or a reply that failed the parse, V0 or V1."""
    return bool(b2_row["attempts"] > 1 or b2_row["attempt_status"][0] != "ok")


def _b2_flags(root: Path, run: str, model: str) -> dict[str, bool]:
    return {r["label"]: _retry_flag(r) for r in _scored(arms.items(root, run), baseline="B2", model=model)}


def _m4_b1(root: Path, model: str) -> dict[str, bool]:
    """label -> was the m4 scoring's B1 row of ``model`` correct."""
    return {r["label"]: r["status"] == "correct"
            for item in arms.items(root, M4) for r in _scored(item["rows"], config=f"B1|{model}")}


def _join(first: Mapping[str, bool], flags: Mapping[str, bool]) -> dict[str, Extra]:
    return {lab: Extra(first.get(lab), flags.get(lab), None) for lab in dict.fromkeys([*first, *flags])}


def single_call_extra(run: str, model: str) -> Reader:
    """A single-call run's B2 arm: attempt 0 is the same run's B1 row; the flag is B2's retry."""
    def read(root: Path) -> dict[str, Extra]:
        b1 = {r["label"]: r["status"] == "correct" for r in _scored(arms.items(root, run), baseline="B1", model=model)}
        return _join(b1, _b2_flags(root, run, model))
    return read


def m4_b2_extra(model: str) -> Reader:
    """The loop runs' B2 rows: attempt 0 is their B1 row; the flag is the retry of the baselines-run job they replay."""
    def read(root: Path) -> dict[str, Extra]:
        return _join(_m4_b1(root, model), _b2_flags(root, M3, model))
    return read


def merged(*readers: Reader) -> Reader:
    """Readers over disjoint labels, as one."""
    def read(root: Path) -> dict[str, Extra]:
        out: dict[str, Extra] = {}
        for r in readers:
            part = r(root)
            if both := out.keys() & part.keys():
                raise ValueError(f"{len(both)} labels read twice")
            out.update(part)
        return out
    return read


def machine_extra(config: str, outcome_key: str) -> Reader:
    """The repair loop (``loop``, ``loop_outcome``) or the full system (``full_system``, ``full_outcome``)."""
    def read(root: Path) -> dict[str, Extra]:
        ref = {rec["label"]: rec["attempts"][0].get("cache_key") for rec in records.load(root / M3)
               if rec["model"] == GLM and rec["sample_index"] == 0 and rec["attempts"]}
        b1 = _m4_b1(root, GLM)
        out: dict[str, Extra] = {}
        for item in arms.items(root, M4):
            rows = _scored(item["rows"], config=config)
            if not rows:
                continue
            row, o = rows[0], item[outcome_key]
            miss = bool(row.get(REPLAY_CACHE_MISS))
            accepted = None if miss else o["decision"] == "accept"
            first = next((a for a in o["attempts"] if a["kind"] == "compile"), None)
            if first is None:  # no output at all
                out[item["label"]] = Extra(False, True, accepted)
                continue
            key, label = first.get("cache_key"), item["label"]
            same = key is not None and key == ref.get(label)
            v = first.get("verification")
            flagged: bool | None
            if v is not None and not v["clean"]:
                flagged = True
            elif miss:
                flagged = None
            else:
                flagged = v is None or (o["decision"] == "abstain"
                                        and not any(t["to"] == "Repair" for t in o["transitions"]))
            out[label] = Extra(b1.get(label) if same else None, flagged, accepted)
        return out
    return read


def b2n_extra() -> Reader:
    """Self-consistency: sample 0's attempt 0 is the loop runs' B1 GLM row; flagged by B2's retry check on it, or by
    sample 0 falling outside the winning cluster."""
    def read(root: Path) -> dict[str, Extra]:
        b1, retry = _m4_b1(root, GLM), _b2_flags(root, M3, GLM)
        out: dict[str, Extra] = {}
        for item in arms.items(root, M4):
            for r in _scored(item["rows"], config="B2-n"):
                clusters = r.get("b2n_clusters") or []
                outside = not clusters or "s0" not in clusters[0]
                lab = r["label"]
                out[lab] = Extra(b1.get(lab), True if outside else retry.get(lab), None)
        return out
    return read


def agent_extra(run: str) -> Reader:
    """An agent or Code Mode run: flagged when it ended without a submission or the submission failed its check."""
    def read(root: Path) -> dict[str, Extra]:
        return {r["label"]: Extra(None, r["end"] != "submitted" or not r["valid"], None)
                for r in _scored(arms.items(root, run))}
    return read


def workers_extra(run: str) -> Reader:
    """A workers run: attempt 0 of the compile worker's first compile, from the run's rows and call records."""
    def read(root: Path) -> dict[str, Extra]:
        recs = {rec["label"]: rec for rec in records.load(root / run)}
        out: dict[str, Extra] = {}
        for r in _scored(arms.items(root, run)):
            row_flag = bool(r["repaired"]) or r["decision"] == "abstain" or \
                any(c["compile"] == 1 and c["kept"] > 0 for c in r["critiques"])
            rec = recs.get(r["label"])
            first: bool | None
            flagged: bool | None
            if rec is None:
                first, flagged = None, True if row_flag else None
            else:
                calls = rec["compile_calls"]
                retried = len(calls) >= 2 and calls[1]["index"] == 1  # each compile's calls restart at index 0
                if not calls:
                    first = False
                elif retried and (calls[0]["status"] != "ok" or calls[0]["parse_reason"] != "ok"):
                    first = False  # no reply or a V0 failure: scored compile_failed
                elif retried:
                    first = None  # a V1-only retry: attempt 0 was never scored
                else:
                    first = (r["status_before_repair"] if r["repaired"] else r["status"]) == "correct"
                flagged = row_flag or retried
            out[r["label"]] = Extra(first, flagged, r["decision"] == "accept")
        return out
    return read


def _none(root: Path) -> dict[str, Extra]:
    return {}


def _single(arm_key: str) -> Reader:
    a = arms.BY_KEY[arm_key]
    return single_call_extra(a.source, a.model)


ARM_KINDS: dict[str, tuple[Kind, Reader]] = {
    "b1-glm-short": (B1, _none), "b1-deepseek-short": (B1, _none), "b1-qwen-short": (B1, _none),
    "b2-glm-short": (B2, m4_b2_extra(GLM)), "b2-deepseek-short": (B2, m4_b2_extra(DEEPSEEK)),
    "b2-qwen-short": (B2, single_call_extra("runs/qwen-dev", QWEN)),
    "loop-glm-short": (LOOP, machine_extra("loop", "loop_outcome")),
    "b2n-glm-short": (B2N, b2n_extra()),
    "full-system-short": (FULL, machine_extra("full_system", "full_outcome")),
    "b1-glm-long": (B1, _none),
    "b2-glm-long": (B2, single_call_extra("runs/long-dev", GLM)),
    "retrieval-k3-glm-long": (B2, _single("retrieval-k3-glm-long")),
    "retrieval-k5-glm-long": (B2, _single("retrieval-k5-glm-long")),
    "retrieval-k10-glm-long": (B2, _single("retrieval-k10-glm-long")),
    "b2-glm-all": (B2, merged(m4_b2_extra(GLM), single_call_extra("runs/long-dev", GLM))),
    "retrieval-glm-all": (B2, _single("retrieval-glm-all")),
    "retrieval-deepseek-all": (B2, _single("retrieval-deepseek-all")),
    "agent-v0-all": (AGENT, agent_extra("runs/agent-tune-v0")),
    "agent-v1-all": (AGENT, agent_extra("runs/agent-tune-v1")),
    "workers-all": (WORKERS, workers_extra("runs/workers-tune")),
    "code-mode-all": (CODE_MODE, agent_extra("runs/code-mode-tune")),
}
HOLDOUT_READERS: dict[str, Reader] = {
    "runs/agent-holdout": agent_extra("runs/agent-holdout"),
    "runs/workers-holdout": workers_extra("runs/workers-holdout"),
    "runs/code-mode-holdout": agent_extra("runs/code-mode-holdout"),
}


def card(o: Outcome, kind: Kind, extra: Extra | None) -> Card:
    """``extra`` None: the reader has no entry for the label, so every fact it would give is unknown."""
    e = extra or Extra(None, None, None)
    return Card(o.label, o.eiaid, o.group, o.correct, o.status in ("correct", "incorrect"), o.usd,
                o.correct if kind.first_is_final else e.first_correct,
                None if kind.flagged is None else e.flagged,
                None if kind.accepted is None else e.accepted)


# --- measures ---------------------------------------------------------------------------------------------------------

MEASURES: tuple[tuple[str, str, str], ...] = (
    ("first_accuracy", "First-attempt accuracy",
     "correct at full coverage of the arm's first complete output, before any retry or repair"),
    ("final_accuracy", "Final accuracy", "correct at full coverage of the final output after the arm's own correction"),
    ("error_detection", "Error detection", "of first outputs that are wrong, the share the arm's own checks flagged"),
    ("false_flag", "False flags", "of first outputs that are correct, the share flagged"),
    ("correction", "Correction", "of first outputs that are wrong, the share whose final output is correct"),
    ("right_to_wrong", "Right to wrong", "the count of first outputs that are correct whose final output is wrong"),
    ("incorrect_accepted", "Incorrect accepted as valid",
     "of the outputs the arm accepted (did not abstain on), the share that are wrong"),
    ("incorrect_accepted_of_all", "Incorrect accepted, of all",
     "the count of accepted outputs that are wrong, over every instance"),
    ("runnable", "Coverage: runnable program", "the share of instances whose final output is a runnable program"),
    ("accepted", "Coverage: accepted", "the share of instances the arm accepted (1 - abstention)"),
    ("usd_per_instance", "$ per compilation", "mean list $ per instance, cached calls counted"),
    ("usd_per_correct", "$ per correct", "total list $ over the correct instances"),
)
# the facts each measure's denominator needs, in the order their reasons are listed
NEEDS: dict[str, tuple[str, ...]] = {
    "first_accuracy": ("first_output",), "correction": ("first_output",), "right_to_wrong": ("first_output",),
    "error_detection": ("first_output", "flagged"), "false_flag": ("first_output", "flagged"),
    "incorrect_accepted": ("accepted",), "incorrect_accepted_of_all": ("accepted",), "accepted": ("accepted",),
}
NO_CHECK, NO_CORRECTION, NO_ABSTAIN = ("error_detection", "false_flag"), ("correction", "right_to_wrong"), \
    ("incorrect_accepted", "incorrect_accepted_of_all", "accepted")
EMPTY = "no instance in this group"


def _unknown(c: Card, fact: str) -> bool:
    return {"first_output": c.first_correct, "flagged": c.flagged, "accepted": c.accepted}[fact] is None


def cell(cards: Sequence[Card], kind: Kind, counts_only: bool, empty: str = EMPTY) -> dict[str, Any]:
    """Every measure over one arm's cards of one group and population. ``empty``: why there is no instance, when
    there is none. Holdout (``counts_only``): k, n and left-out counts only, no rate, interval or $."""
    n = len(cards)
    F = [c for c in cards if c.first_correct is not None]
    D = [c for c in F if c.flagged is not None]
    A = [c for c in cards if c.accepted is not None]
    out: dict[str, Any] = {"n": n, "left_out": {
        "first_output": n - len(F),
        "flagged": 0 if kind.flagged is None else sum(c.flagged is None for c in cards),
        "accepted": 0 if kind.accepted is None else sum(c.accepted is None for c in cards)}}
    if n == 0:
        return out | {key: {"absent": empty} for key, _, _ in MEASURES if not (counts_only and key.startswith("usd"))}
    because = {key: [kind.left_out[f] for f in facts if f in kind.left_out and any(_unknown(c, f) for c in cards)]
               for key, facts in NEEDS.items()}
    basis_of = {"first_accuracy": F, "correction": F, "error_detection": D, "false_flag": D,
                "incorrect_accepted": A, "incorrect_accepted_of_all": A, "accepted": A}

    def measure(key: str, k: int, d: int, zero: str = "", count: bool = counts_only) -> dict[str, Any]:
        """k of d, d counted within the cards whose facts the measure needs are known; ``count``: no rate."""
        basis = basis_of.get(key, cards)
        if not basis:  # every instance left out
            return {"absent": "; ".join(because[key])}
        if d == 0:
            return {"absent": zero}
        r: dict[str, Any] = {"k": k, "n": d} if count else dict(rate(k, d))
        r["left_out"] = left = n - len(basis)
        return r | ({"left_out_because": because[key]} if left else {})

    first_wrong = [c for c in F if not c.first_correct]
    accepted = [c for c in A if c.accepted]
    correct, usd = sum(c.correct for c in cards), sum(c.usd for c in cards)
    m: dict[str, Any] = {
        "first_accuracy": measure("first_accuracy", sum(bool(c.first_correct) for c in F), len(F)),
        "final_accuracy": measure("final_accuracy", correct, n),
        "error_detection": measure("error_detection", sum(bool(c.flagged) for c in D if not c.first_correct),
                                   sum(not c.first_correct for c in D), "no wrong first output"),
        "false_flag": measure("false_flag", sum(bool(c.flagged) for c in D if c.first_correct),
                              sum(bool(c.first_correct) for c in D), "no correct first output"),
        "correction": measure("correction", sum(c.correct for c in first_wrong), len(first_wrong),
                              "no wrong first output"),
        "right_to_wrong": sum(not c.correct for c in F if c.first_correct) if F else
        {"absent": "; ".join(because["right_to_wrong"])},
        "incorrect_accepted": measure("incorrect_accepted", sum(not c.correct for c in accepted), len(accepted),
                                      "no accepted output"),
        "incorrect_accepted_of_all": measure("incorrect_accepted_of_all", sum(not c.correct for c in accepted), n,
                                             count=True),
        "runnable": measure("runnable", sum(c.runnable for c in cards), n),
        "accepted": measure("accepted", len(accepted), len(A)),
    }
    if not counts_only:
        m["usd_per_instance"] = {"usd": round(usd / n, 7), "left_out": 0}
        m["usd_per_correct"] = {"usd": round(usd / correct, 7), "left_out": 0} if correct else \
            {"absent": "no correct output"}
    for keys, reason in ((NO_CHECK, kind.no_check), (NO_CORRECTION, kind.no_correction),
                         (NO_ABSTAIN, kind.no_abstain)):
        if reason:
            m |= {key: {"absent": reason} for key in keys}
    return out | m


# --- summary ----------------------------------------------------------------------------------------------------------

def _split(cards: list[Card], lock: holdout.Lock) -> tuple[list[Card], list[Card]]:
    """(tune, holdout): the rehearsal's rule on cards; a card whose utility is unknown is held out."""
    tune, _ = lock.tune_only(cards, lambda c: c.eiaid)
    kept = {id(c) for c in tune}
    return tune, [c for c in cards if id(c) not in kept]


GROUPS = {"short": "up to 20k tokens", "long": "over 20k tokens", "all": "every dev instance"}
ONLY = {"short": "the arm ran on documents up to 20k tokens only",
        "long": "the arm ran on documents over 20k tokens only"}


def _definitions(kind: Kind) -> dict[str, Any]:
    return {"first_output": kind.first_output, "final_output": kind.final_output, "flagged": kind.flagged,
            "accepted": kind.accepted, "no_check": kind.no_check, "no_correction": kind.no_correction,
            "no_abstain": kind.no_abstain, "left_out": dict(kind.left_out)}


def summarize(cards: Mapping[str, list[Card]], holdout_cards: Mapping[str, list[Card]],
              lock: holdout.Lock) -> dict[str, Any]:
    """The scorecard of every arm (``cards`` keyed like ``ARMS``) and the holdout-only runs (``holdout_cards`` keyed
    by run); an arm with a holdout-only run takes its holdout from that run."""
    holdout_run = {key: run for key, run, _ in HOLDOUT_RUNS}
    out: dict[str, Any] = {}
    for arm in ARMS:
        kind = ARM_KINDS[arm.key][0]
        tune, held = _split(cards[arm.key], lock)
        if run := holdout_run.get(arm.key):
            held = _split(holdout_cards[run], lock)[1]
        groups = {g: cell([c for c in tune if g == "all" or c.group == g], kind, False,
                          ONLY.get(arm.population, EMPTY) if g not in ("all", arm.population) else EMPTY)
                  for g in GROUPS}
        out[arm.key] = {"name": arm.name, "architecture": arm.architecture, "model": arm.model,
                        "population": arm.population, "source": arm.source, "kind": kind.name,
                        "definitions": _definitions(kind), "tune": groups, "holdout": cell(held, kind, True)}
        if run:
            out[arm.key]["holdout_run"] = run
    return {"population": "dev tune instances (holdout as counts only)", "groups": dict(GROUPS),
            "measures": [{"key": k, "name": nm, "definition": d} for k, nm, d in MEASURES], "arms": out}


def load(root: Path) -> tuple[dict[str, list[Card]], dict[str, list[Card]]]:
    """(cards by arm key, in ``ARMS`` order; cards by holdout-only run), from the committed runs under ``root``."""
    outcomes, held, _ = rehearsal.load_all(root)
    by_arm: dict[str, list[Card]] = {}
    for a in ARMS:
        kind, reader = ARM_KINDS[a.key]
        extras = reader(root)
        by_arm[a.key] = [card(o, kind, extras.get(o.label)) for o in outcomes[a.key]]
    by_run: dict[str, list[Card]] = {}
    for key, run, _ in HOLDOUT_RUNS:
        kind, extras = ARM_KINDS[key][0], HOLDOUT_READERS[run](root)
        by_run[run] = [card(o, kind, extras.get(o.label)) for o in held[run]]
    return by_arm, by_run


__all__ = ["ARM_KINDS", "HOLDOUT_READERS", "MEASURES", "Card", "Extra", "Kind", "Reader", "agent_extra", "b2n_extra",
           "card", "cell", "load", "machine_extra", "m4_b2_extra", "single_call_extra", "summarize", "workers_extra"]
