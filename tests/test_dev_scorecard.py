"""The dev scorecard on invented runs: each measure worked by hand, a measure an arm has no notion of shown as a dash
with its reason, unknown facts left out and counted with theirs, the holdout kept to counts, and each reader taking
the first output, the flag and the acceptance from the right stored fields."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tariff_compiler import holdout
from tariff_compiler.analysis import arms, scorecard, scorecard_page
from tariff_compiler.analysis.arms import Outcome
from tariff_compiler.analysis.scorecard import AGENT, B1, LOOP, Card, Extra, card, cell
from tariff_compiler.bench.plan import DEEPSEEK, GLM

LOCK = holdout.Lock(frozenset({"99"}), True)

Row = tuple[bool | None, str, bool | None, bool | None, float]  # first correct, final status, flagged, accepted, $
RIGHT: Row = (True, "correct", False, True, 0.01)
WRONG: Row = (False, "incorrect", True, True, 0.01)
# eight invented instances, numbered 1-8 below
TABLE: list[Row] = [
    (True, "correct", False, True, 0.01),
    (True, "correct", True, True, 0.01),
    (True, "incorrect", True, True, 0.02),
    (False, "correct", True, True, 0.02),
    (False, "incorrect", True, False, 0.03),
    (False, "incorrect", False, True, 0.01),
    (False, "compile_failed", True, False, 0.00),
    (True, "correct", False, True, 0.01),
]


def _card(i: int, row: Row, eiaid: int | None = 1, group: str = "short") -> Card:
    first, status, flagged, accepted, usd = row
    return Card(f"L{i}", eiaid, group, status == "correct", status in ("correct", "incorrect"), usd, first, flagged,
                accepted)


def _cards(**unknown: int) -> list[Card]:
    """The eight cards of ``TABLE``; ``unknown`` names a fact made None on one card (1-based instance number)."""
    out = []
    for i, (first, status, flagged, accepted, usd) in enumerate(TABLE, 1):
        out.append(_card(i, (None if unknown.get("first") == i else first, status,
                             None if unknown.get("flagged") == i else flagged,
                             None if unknown.get("accepted") == i else accepted, usd)))
    return out


def _kn(m: dict[str, Any]) -> tuple[int, int]:
    return m["k"], m["n"]


def test_each_measure_by_hand_on_eight_invented_instances() -> None:
    c = cell(_cards(), LOOP, False)
    assert c["n"] == 8
    assert _kn(c["first_accuracy"]) == (4, 8) and c["first_accuracy"]["wilson95"] == [0.2152, 0.7848]
    assert _kn(c["final_accuracy"]) == (4, 8)
    assert _kn(c["error_detection"]) == (3, 4) and c["error_detection"]["wilson95"] == [0.3006, 0.9544]
    assert _kn(c["false_flag"]) == (2, 4)
    assert _kn(c["correction"]) == (1, 4) and c["right_to_wrong"] == 1
    assert _kn(c["incorrect_accepted"]) == (2, 6)
    assert c["incorrect_accepted_of_all"] == {"k": 2, "n": 8, "left_out": 0}
    assert _kn(c["runnable"]) == (7, 8) and _kn(c["accepted"]) == (6, 8)
    assert c["usd_per_instance"]["usd"] == pytest.approx(0.01375)
    assert c["usd_per_correct"]["usd"] == pytest.approx(0.0275)
    assert c["left_out"] == {"first_output": 0, "flagged": 0, "accepted": 0}
    for key, _, _ in scorecard.MEASURES:
        if key != "right_to_wrong":
            assert c[key]["left_out"] == 0 and "left_out_because" not in c[key], key


def _outcomes() -> list[Outcome]:
    return [Outcome(f"L{i}", 1, "short", status, status == "compile_failed", (0.0, 0.0, 0.0), usd)
            for i, (_, status, _, _, usd) in enumerate(TABLE, 1)]


EXTRAS = [Extra(i in (1, 2, 3), i in (2, 3, 4, 5, 7), TABLE[i - 1][3]) for i in range(1, 9)]


def test_a_measure_an_arm_has_no_notion_of_is_a_dash_with_its_reason_never_zero() -> None:
    def cards(kind: scorecard.Kind) -> list[Card]:
        return [card(o, kind, e) for o, e in zip(_outcomes(), EXTRAS, strict=True)]

    b1 = cards(B1)
    assert all(c.flagged is None and c.accepted is None for c in b1)
    c = cell(b1, B1, False)
    assert _kn(c["first_accuracy"]) == _kn(c["final_accuracy"]) == (4, 8) and _kn(c["runnable"]) == (7, 8)
    assert c["error_detection"] == c["false_flag"] == {"absent": B1.no_check}
    assert c["correction"] == c["right_to_wrong"] == {"absent": B1.no_correction}
    assert c["incorrect_accepted"] == c["incorrect_accepted_of_all"] == c["accepted"] == {"absent": B1.no_abstain}

    agent = cards(AGENT)
    assert all(c.accepted is None for c in agent)
    c = cell(agent, AGENT, False)
    assert _kn(c["first_accuracy"]) == _kn(c["final_accuracy"]) == (4, 8)
    assert _kn(c["error_detection"]) == (3, 4) and _kn(c["false_flag"]) == (2, 4)
    assert c["correction"] == {"absent": AGENT.no_correction} and c["accepted"] == {"absent": AGENT.no_abstain}

    assert _kn(cell(cards(LOOP), LOOP, False)["first_accuracy"]) == (3, 8)

    all_right = cell([_card(1, RIGHT), _card(2, (True, "incorrect", True, True, 0.01))],
                     LOOP, False)
    assert all_right["error_detection"] == all_right["correction"] == {"absent": "no wrong first output"}
    none_right = cell([_card(1, WRONG)], LOOP, False)
    assert none_right["usd_per_correct"] == {"absent": "no correct output"}


def test_unknown_facts_are_left_out_and_counted() -> None:
    c = cell(_cards(first=6, flagged=2, accepted=5), LOOP, False)
    assert _kn(c["first_accuracy"]) == (4, 7)
    assert _kn(c["error_detection"]) == (3, 3) and _kn(c["false_flag"]) == (1, 3)
    assert _kn(c["correction"]) == (1, 3) and c["right_to_wrong"] == 1
    assert _kn(c["accepted"]) == (6, 7) and _kn(c["incorrect_accepted"]) == (2, 6)
    assert _kn(c["incorrect_accepted_of_all"]) == (2, 8)
    assert _kn(c["final_accuracy"]) == (4, 8) and _kn(c["runnable"]) == (7, 8)
    assert c["usd_per_instance"]["usd"] == pytest.approx(0.01375)
    assert c["left_out"] == {"first_output": 1, "flagged": 1, "accepted": 1}
    want = {"first_accuracy": 1, "correction": 1, "error_detection": 2, "false_flag": 2, "incorrect_accepted": 1,
            "incorrect_accepted_of_all": 1, "accepted": 1, "final_accuracy": 0, "runnable": 0,
            "usd_per_instance": 0, "usd_per_correct": 0}
    assert {k: c[k]["left_out"] for k in want} == want
    first, flag, acc = (LOOP.left_out[f] for f in ("first_output", "flagged", "accepted"))
    because = {"first_accuracy": [first], "correction": [first], "error_detection": [first, flag],
               "false_flag": [first, flag], "incorrect_accepted": [acc], "incorrect_accepted_of_all": [acc],
               "accepted": [acc]}
    assert {k: c[k]["left_out_because"] for k in because} == because
    assert not any("left_out_because" in c[k] for k in ("final_accuracy", "runnable", "usd_per_instance",
                                                          "usd_per_correct"))

    only_first = cell(_cards(first=6), LOOP, False)  # a flag known everywhere is not given as a reason
    assert only_first["error_detection"]["left_out_because"] == [first]

    unknown = cell([_card(i, (None, s, f, a, u)) for i, (_, s, f, a, u) in enumerate(TABLE, 1)], LOOP, False)
    assert unknown["first_accuracy"] == {"absent": first}


def _population_group(population: str) -> str:
    return "long" if population == "long" else "short"


def _every_arm() -> tuple[dict[str, list[Card]], dict[str, list[Card]]]:
    """Per arm: 4 wrong tune cards, 2 right held-out ones and 1 right of an unknown utility; per holdout run: 2 right
    and 1 wrong held-out cards and 1 wrong tune card."""
    cards: dict[str, list[Card]] = {}
    for a in arms.ARMS:
        g = _population_group(a.population)
        cards[a.key] = [_card(i, WRONG, 1, g) for i in range(4)] + [_card(i, RIGHT, 99, g) for i in range(4, 6)] + \
                       [_card(6, RIGHT, None, g)]
    held = {run: [_card(10, RIGHT, 99), _card(11, RIGHT, 99), _card(12, WRONG, 99), _card(13, WRONG, 1)]
            for _, run, _ in arms.HOLDOUT_RUNS}
    return cards, held


def test_holdout_is_counts_only_and_never_enters_a_tune_cell() -> None:
    s = scorecard.summarize(*_every_arm(), LOCK)
    assert list(s["arms"]) == [a.key for a in arms.ARMS]
    runs = {key: run for key, run, _ in arms.HOLDOUT_RUNS}
    for key, a in s["arms"].items():
        assert a["tune"]["all"]["n"] == 4 and _kn(a["tune"]["all"]["final_accuracy"]) == (0, 4), key
        final = a["holdout"]["final_accuracy"]
        if key in runs:
            assert final == {"k": 2, "n": 3, "left_out": 0} and a["holdout_run"] == runs[key], key
        else:
            assert final == {"k": 3, "n": 3, "left_out": 0} and "holdout_run" not in a, key
        for m in a["holdout"].values():
            if isinstance(m, dict):
                assert not {"rate", "wilson95"} & m.keys(), key
        assert not any(k.startswith("usd") for k in a["holdout"]), key
    assert {"agent-v1-all", "workers-all", "code-mode-all"} == set(runs)
    text = json.dumps(s)
    assert not any(f'"L{i}"' in text for i in range(14))


def test_groups_split_by_document_size_and_a_one_group_arm_says_why() -> None:
    cards = {a.key: [] for a in arms.ARMS} | {
        "b1-glm-short": [_card(i, (True, "correct", None, None, 0.01), 1, "short") for i in range(3)],
        "b1-glm-long": [_card(i, (True, "correct", None, None, 0.01), 1, "long") for i in range(2)]}
    s = scorecard.summarize(cards, {run: [] for _, run, _ in arms.HOLDOUT_RUNS}, LOCK)
    short, long = s["arms"]["b1-glm-short"]["tune"], s["arms"]["b1-glm-long"]["tune"]
    assert short["short"]["n"] == 3 and short["all"]["n"] == 3 and short["long"]["n"] == 0
    assert short["long"]["final_accuracy"] == {"absent": "the arm ran on documents up to 20k tokens only"}
    assert long["long"]["n"] == 2 and long["all"]["n"] == 2 and long["short"]["n"] == 0
    assert long["short"]["final_accuracy"] == {"absent": "the arm ran on documents over 20k tokens only"}
    assert s["arms"]["agent-v1-all"]["tune"]["short"]["final_accuracy"] == {"absent": "no instance in this group"}


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _record(root: Path, run: str, label: str, name: str, rec: dict[str, Any]) -> None:
    d = root / run / "calls" / label
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps({"label": label, **rec}))


# (label, model, B1 status, B2 attempts, B2 attempt_status): GLM rows first, then DeepSeek decoys
SINGLE = [("L1", GLM, "incorrect", 2, ["ok", "ok"]), ("L2", GLM, "correct", 1, ["ok"]),
          ("L3", GLM, "compile_failed", 1, ["failed"]),
          ("L1", DEEPSEEK, "correct", 1, ["ok"]), ("L2", DEEPSEEK, "incorrect", 2, ["ok", "ok"])]


def _b2_row(lab: str, model: str, attempts: int, status: list[str]) -> dict[str, Any]:
    return {"label": lab, "model": model, "baseline": "B2", "status": "correct", "attempts": attempts,
            "attempt_status": status}


def test_b2_first_output_is_its_b1_row_and_the_flag_is_its_retry(tmp_path: Path) -> None:
    rows = []
    for lab, model, b1, n, st in SINGLE:
        rows += [{"label": lab, "model": model, "baseline": "B1", "status": b1, "attempts": 1,
                  "attempt_status": st[:1]}, _b2_row(lab, model, n, st)]
    _jsonl(tmp_path / "runs/x/items.jsonl", rows)
    glm = {"L1": Extra(False, True, None), "L2": Extra(True, False, None), "L3": Extra(False, True, None)}
    ds = {"L1": Extra(True, False, None), "L2": Extra(False, True, None)}
    assert scorecard.single_call_extra("runs/x", GLM)(tmp_path) == glm
    assert scorecard.single_call_extra("runs/x", DEEPSEEK)(tmp_path) == ds

    m4 = {lab: [] for lab, *_ in SINGLE}
    for lab, model, b1, _, _ in SINGLE:
        m4[lab].append({"label": lab, "config": f"B1|{model}", "status": b1})
    _jsonl(tmp_path / "runs/m4-dev/items.jsonl", [{"label": lab, "rows": rs} for lab, rs in m4.items()])
    _jsonl(tmp_path / "runs/m3-dev/items.jsonl", [_b2_row(lab, model, n, st) for lab, model, _, n, st in SINGLE])
    assert scorecard.m4_b2_extra(GLM)(tmp_path) == glm
    assert scorecard.m4_b2_extra(DEEPSEEK)(tmp_path) == ds
    with pytest.raises(ValueError, match="read twice"):  # the merged short and long runs must not share a label
        scorecard.merged(scorecard.m4_b2_extra(GLM), scorecard.single_call_extra("runs/x", GLM))(tmp_path)


def _outcome(key: str, clean: bool | None, decision: str, to: list[str]) -> dict[str, Any]:
    first: dict[str, Any] = {"kind": "compile", "cache_key": key}
    if clean is not None:
        first["verification"] = {"clean": clean}
    return {"decision": decision, "transitions": [{"to": t} for t in to],
            "attempts": [{"kind": "reference:x", "cache_key": "kr"}, first]}


def test_the_loop_first_output_is_b1_only_when_the_cache_keys_match(tmp_path: Path) -> None:
    for lab, name, model, sample, key in [
            ("L1", "a-ds", DEEPSEEK, 0, "k8"), ("L1", "b-glm-s1", GLM, 1, "k7"), ("L1", "c-glm", GLM, 0, "k1"),
            ("L2", "a-glm", GLM, 0, "k2"), ("L2", "b-glm-s1", GLM, 1, "k9"), ("L2", "c-ds", DEEPSEEK, 0, "k9"),
            ("L3", "glm", GLM, 0, "k3"), ("L4", "glm", GLM, 0, "k4"), ("L5", "glm", GLM, 0, "k5"),
            ("L7", "glm", GLM, 0, "k17"), ("L8", "glm", GLM, 0, "k18")]:
        _record(tmp_path, "runs/m3-dev", lab, name, {"model": model, "sample_index": sample,
                                                       "attempts": [{"index": 0, "cache_key": key}]})
    # label: B1|GLM status, loop outcome, replay cache miss, full-system outcome
    cases = {
        "L1": ("incorrect", _outcome("k1", False, "accept", ["Compile", "Repair", "Accept"]), False,
               _outcome("k1", True, "accept", ["Accept"])),
        "L2": ("correct", _outcome("k9", True, "accept", ["Accept"]), False, None),
        "L3": ("correct", _outcome("k3", True, "abstain", ["Abstain"]), False, None),
        "L4": ("correct", _outcome("k4", False, "abstain", ["Abstain"]), True, None),
        "L5": ("correct", _outcome("k5", True, "abstain", ["Abstain"]), True, None),
        "L6": ("correct", {"decision": "accept", "transitions": [{"to": "Accept"}],
                           "attempts": [{"kind": "reference:x", "cache_key": "kr"}]}, False, None),
        "L7": ("correct", _outcome("k17", None, "accept", ["Accept"]), False, None),
        "L8": ("correct", _outcome("k18", True, "abstain", ["Repair", "Abstain"]), False, None),
    }
    items = []
    for lab, (b1, loop, miss, full) in cases.items():
        rows = [{"label": lab, "config": f"B1|{GLM}", "status": b1},
                {"label": lab, "config": "loop", "status": "correct", "decision": loop["decision"],
                 "replay_cache_miss": miss},
                {"label": lab, "config": "full_system", "status": "correct", "replay_cache_miss": miss}]
        items.append({"label": lab, "rows": rows, "loop_outcome": loop, "full_outcome": full or loop})
    _jsonl(tmp_path / "runs/m4-dev/items.jsonl", items)
    assert scorecard.machine_extra("loop", "loop_outcome")(tmp_path) == {
        "L1": Extra(False, True, True), "L2": Extra(None, False, True), "L3": Extra(True, True, False),
        "L4": Extra(True, True, None), "L5": Extra(True, None, None), "L6": Extra(False, True, True),
        "L7": Extra(True, True, True), "L8": Extra(True, False, False)}
    assert scorecard.machine_extra("full_system", "full_outcome")(tmp_path)["L1"] == Extra(False, False, True)


def test_self_consistency_flags_sample_0_outside_the_winning_cluster(tmp_path: Path) -> None:
    # label: clusters, the baselines-run GLM B2 attempts and their statuses
    cases = {"L1": ([["s1", "s2"], ["s0"]], 1, ["ok"]), "L2": ([["s0", "s1"]], 1, ["ok"]),
             "L3": ([], 1, ["ok"]), "L4": ([["s0"]], 2, ["ok", "ok"])}
    _jsonl(tmp_path / "runs/m4-dev/items.jsonl", [
        {"label": lab, "rows": [{"label": lab, "config": f"B1|{GLM}", "status": "correct"},
                                {"label": lab, "config": "B2-n", "status": "correct", "b2n_clusters": cl}]}
        for lab, (cl, _, _) in cases.items()])
    _jsonl(tmp_path / "runs/m3-dev/items.jsonl", [_b2_row(lab, GLM, n, st) for lab, (_, n, st) in cases.items()])
    got = scorecard.b2n_extra()(tmp_path)
    assert {lab: e.flagged for lab, e in got.items()} == {"L1": True, "L2": False, "L3": True, "L4": True}
    assert all(e.first_correct is True for e in got.values())


def test_workers_first_output_is_attempt_0_unless_the_compile_worker_retried_it(tmp_path: Path) -> None:
    def call(index: int, parse: str = "ok") -> dict[str, Any]:
        return {"index": index, "status": "ok", "parse_reason": parse}

    # label: compile calls, repaired, status before repair, final status, critique kept on compile 1, decision
    cases = {
        "W1": ([call(0), call(0)], True, "incorrect", "correct", None, "accept"),
        "W2": ([call(0)], False, None, "correct", 0, "accept"),
        "W3": ([call(0, "json"), call(1), call(0)], True, "compile_failed", "correct", None, "accept"),
        "W4": ([call(0), call(1)], False, None, "correct", 0, "accept"),
        "W5": ([], False, None, "compile_failed", None, "abstain"),
        "W6": ([call(0)], False, None, "correct", 2, "accept"),
        "W7": (None, True, "incorrect", "correct", None, "accept"),  # no stored record
        "W8": (None, False, None, "correct", 0, "accept"),
    }
    rows = []
    for lab, (calls, repaired, before, status, kept, decision) in cases.items():
        if calls is not None:
            _record(tmp_path, "runs/w", lab, "workers", {"compile_calls": calls})
        rows.append({"label": lab, "status": status, "repaired": repaired, "status_before_repair": before,
                     "decision": decision,
                     "critiques": [] if kept is None else [{"compile": 1, "kept": kept}]})
    _jsonl(tmp_path / "runs/w/items.jsonl", rows)
    assert scorecard.workers_extra("runs/w")(tmp_path) == {
        "W1": Extra(False, True, True), "W2": Extra(True, False, True), "W3": Extra(False, True, True),
        "W4": Extra(None, True, True), "W5": Extra(False, True, False), "W6": Extra(True, True, True),
        "W7": Extra(None, True, True), "W8": Extra(None, None, True)}


def test_agent_flag_is_a_failed_submission_and_unscored_rows_are_skipped(tmp_path: Path) -> None:
    _jsonl(tmp_path / "runs/x/items.jsonl", [
        {"label": "L1", "status": "correct", "end": "submitted", "valid": True, "hard_fail": False},
        {"label": "L2", "status": "incorrect", "end": "submitted", "valid": False, "hard_fail": False},
        {"label": "L3", "status": "compile_failed", "end": "limit:steps", "valid": False, "hard_fail": True},
        {"label": "L4", "status": "not_run"},
        {"label": "L5", "status": "incorrect", "end": "limit:steps", "valid": True, "hard_fail": False},
        {"label": "L6", "status": "incorrect", "end": "submitted", "valid": True, "hard_fail": False}])
    assert scorecard.agent_extra("runs/x")(tmp_path) == {
        "L1": Extra(None, False, None), "L2": Extra(None, True, None), "L3": Extra(None, True, None),
        "L5": Extra(None, True, None), "L6": Extra(None, False, None)}


def test_every_arm_and_holdout_run_has_a_definition() -> None:
    assert set(scorecard.ARM_KINDS) == {a.key for a in arms.ARMS}
    assert set(scorecard.HOLDOUT_READERS) == {run for _, run, _ in arms.HOLDOUT_RUNS}
    for kind, _ in scorecard.ARM_KINDS.values():
        assert kind.flagged is not None or kind.no_check, kind.name
        assert kind.accepted is not None or kind.no_abstain, kind.name
        facts = {f for f, can_be_unknown in (("first_output", not kind.first_is_final),
                                              ("flagged", kind.flagged is not None),
                                              ("accepted", kind.accepted is not None)) if can_be_unknown}
        assert set(kind.left_out) == facts, kind.name
        assert all(isinstance(r, str) and r for r in kind.left_out.values()), kind.name


def _arm_json(path: str) -> dict[str, Any]:
    arms_: dict[str, Any] = json.loads((Path(__file__).parents[1] / path).read_text())["arms"]
    return arms_


def test_the_committed_scorecard_agrees_with_the_committed_rehearsal() -> None:
    sc, rh = _arm_json("runs/dev-scorecard/summary.json"), _arm_json("runs/dev-rehearsal/summary.json")
    assert list(sc) == list(rh) == [a.key for a in arms.ARMS]
    for key, r in rh.items():
        tune, held = sc[key]["tune"]["all"], sc[key]["holdout"]
        assert _kn(tune["final_accuracy"]) == _kn(r["correct_at_full_coverage"]), key
        assert tune["usd_per_instance"]["usd"] == r["usd_per_instance"], key
        assert held["n"] == r["holdout"]["n"], key
        if held["n"]:
            assert held["final_accuracy"]["k"] == r["holdout"]["correct"], key
    for b2, b1 in (("b2-glm-short", "b1-glm-short"), ("b2-deepseek-short", "b1-deepseek-short"),
                   ("b2-qwen-short", "b1-qwen-short"), ("b2-glm-long", "b1-glm-long")):
        assert _kn(sc[b2]["tune"]["all"]["first_accuracy"]) == _kn(sc[b1]["tune"]["all"]["final_accuracy"]), b2


def _section(page: str, title: str) -> list[str]:
    lines = page.split("\n")
    start = lines.index(title)
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return lines[start:end]


def test_page_lists_definitions_and_out_writes_under_the_given_directory(monkeypatch: pytest.MonkeyPatch,
                                                                         tmp_path: Path) -> None:
    from tariff_compiler import cli, paths
    from tariff_compiler.analysis import commands

    s = scorecard.summarize(*_every_arm(), LOCK)
    loop = s["arms"]["loop-glm-short"]
    # the cell of the left-out test, with per-fact counts that disagree with its measures: the page must read each
    # measure's own count
    loop["tune"]["all"] = cell(_cards(first=6, flagged=2, accepted=5), LOOP, False) | \
        {"left_out": {"first_output": 0, "flagged": 0, "accepted": 0}}
    page = scorecard_page.render(s)
    assert "Every number here is dev" in page
    assert "H0" not in page and "plan.md" not in page
    definitions = "\n".join(_section(page, "## Definitions"))
    assert all(a.name in definitions for a in arms.ARMS)
    full = next(r for r in _section(page, "## Definitions") if r.startswith("| Full system, dev proxy"))
    assert "answer key" in full
    assert f"- {B1.no_check}: " in page

    every = _section(page, "## All (dev, tune)")
    cols = [c.strip() for c in every[2].strip("|").split(" | ")]
    row = next(r for r in every if r.startswith("| Repair loop GLM"))
    cells = dict(zip(cols, (c.strip() for c in row.strip("|").split(" | ")), strict=True))
    assert cells["First-attempt accuracy"].endswith("· 1 left out")
    assert cells["Error detection"].endswith("· 2 left out")
    flag_line = next(r for r in every if r.startswith(f"- {LOOP.left_out['flagged']}: "))
    assert "Repair loop GLM" in flag_line and "Error detection" in flag_line

    repo, out = tmp_path / "repo", tmp_path / "out"
    files = (commands.SCORECARD_SUMMARY, commands.SCORECARD_PAGE)
    for p in files:
        (repo / p).parent.mkdir(parents=True, exist_ok=True)
        (repo / p).write_text("committed copy")
    monkeypatch.setattr(paths, "ROOT", repo)
    monkeypatch.setattr(scorecard, "load", lambda root: _every_arm())
    monkeypatch.setattr(commands.holdout, "load", lambda root: LOCK)
    cli.main(["dev-scorecard", "--out", str(out)])
    for p in files:
        assert (repo / p).read_text() == "committed copy"
    assert json.loads((out / commands.SCORECARD_SUMMARY).read_text()) == scorecard.summarize(*_every_arm(), LOCK)
    assert (out / commands.SCORECARD_PAGE).read_text().startswith("# Dev scorecard")
