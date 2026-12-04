"""The dev rehearsal on invented outcomes: the holdout stays out of every rate and test, pairs use only shared
instances, per-instance $ comes from the right calls, the verifier score's AUROC, corpus floor and Holm input are
worked by hand, and every page and chart carries the rehearsal mark."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from tariff_compiler import holdout
from tariff_compiler.analysis import arms, chart, rehearsal, report
from tariff_compiler.analysis.arms import Outcome
from tariff_compiler.bench.plan import GLM

LOCK = holdout.Lock(frozenset({"99"}), True)
TUNE = [(f"T{i}", 1 + i // 3) for i in range(12)]  # 12 tune instances in utilities 1..4
HELD = [("H0", 99), ("H1", 99)]  # two holdout instances
PLANNED = [u for _, u in TUNE + HELD]  # every arm's committed plan names TUNE and HELD (by utility)


def _o(label: str, eiaid: int, correct: bool, score: tuple[float, ...] = (0.0, 0.0, 0.0), usd: float = 0.001
       ) -> Outcome:
    return Outcome(label, eiaid, "short", "correct" if correct else "incorrect", False, score, usd,
                   s_v4=(0.0, score[1], 0.0, 0.0), s_prime=(0.0, 0.0, 0.0))


def _summary(pattern: dict[str, list[bool]]) -> dict:
    """Every arm on TUNE + HELD; ``pattern`` gives an arm's tune correctness (default: all wrong). Holdout outputs
    are all correct, so letting one into a rate or a test would show."""
    outcomes = {}
    for a in arms.ARMS:
        tune = pattern.get(a.key, [False] * len(TUNE))
        outcomes[a.key] = [_o(lab, u, ok) for (lab, u), ok in zip(TUNE, tune, strict=True)] + \
                          [_o(lab, u, True) for lab, u in HELD]
    held = {run: [_o(lab, u, True) for lab, u in HELD] for _, run, _ in arms.HOLDOUT_RUNS}
    return rehearsal.summarize(outcomes, held, LOCK, {a.key: PLANNED for a in arms.ARMS})


def test_holdout_is_counted_and_never_enters_a_rate_or_a_test():
    s = _summary({"b2-glm-short": [True] * 6 + [False] * 6})
    a = s["arms"]["b2-glm-short"]
    assert (a["n"], a["correct_at_full_coverage"]["k"], a["utilities"]) == (12, 6, 4)
    assert a["holdout"] == {"n": 2, "correct": 2}
    assert s["arms"]["workers-all"]["holdout"] == {"n": 2, "correct": 2, "run": "runs/workers-holdout"}
    assert all(p["n"] == 12 for p in s["pairs"])
    assert (a["risk_coverage"][-1]["n"], a["risk_coverage"][-1]["k"]) == (12, 6)  # the curve ends on tune alone
    assert all(p["accuracy"]["n"] <= 12 for p in a["selective"].values())
    assert s["verifier"]["items"] == 3 * 12  # three configurations, tune instances only
    text = json.dumps(s)
    assert '"H0"' not in text and '"T0"' not in text  # no instance label reaches the summary


def test_the_repair_loop_pair_is_one_sided_on_its_discordant_instances_by_hand():
    # loop right on T0..T5, B2-n right on T4..T7: only the loop on T0..T3 (4), only B2-n on T6, T7 (2)
    loop = [True] * 6 + [False] * 6
    b2n = [False] * 4 + [True] * 4 + [False] * 4
    s = _summary({"loop-glm-short": loop, "b2n-glm-short": b2n})
    h1 = next(p for p in s["pairs"] if (p["a"], p["b"]) == rehearsal.H1)
    assert (h1["only_a"], h1["only_b"], h1["alternative"]) == (4, 2, "greater")
    assert h1["difference"] == pytest.approx(2 / 12, abs=1e-4)  # stored to four decimals
    assert h1["mcnemar_p"] == pytest.approx(22 / 64, abs=1e-4)  # P(X >= 4), X ~ Bin(6, 1/2) = (15 + 6 + 1) / 64
    # utility sums: u1 (T0-T2) +3, u2 (T3-T5) +1, u3 (T6-T8) -2, u4 0; T >= 2 in 6 of 16 sign patterns
    assert h1["cluster_permutation_p"] == pytest.approx(6 / 16)
    assert s["holm"]["p"]["H1"] == h1["mcnemar_p"]


def test_a_pair_uses_only_the_instances_both_arms_scored():
    outcomes = {a.key: [_o(lab, u, True) for lab, u in TUNE] for a in arms.ARMS}
    outcomes["agent-v1-all"] = outcomes["agent-v1-all"][:5]  # the agent scored 5 of the 12
    held = {run: [] for _, run, _ in arms.HOLDOUT_RUNS}
    s = rehearsal.summarize(outcomes, held, LOCK, {a.key: PLANNED for a in arms.ARMS})
    assert {p["n"] for p in s["pairs"] if "agent-v1-all" in (p["a"], p["b"])} == {5}


def test_an_arm_that_scored_fewer_tune_instances_than_its_plan_named_is_marked_partial_everywhere():
    outcomes = {a.key: [_o(lab, u, True) for lab, u in TUNE + HELD] for a in arms.ARMS}
    outcomes["agent-v1-all"] = outcomes["agent-v1-all"][:5] + outcomes["agent-v1-all"][-2:]  # 5 of 12 tune, all held
    planned = {a.key: PLANNED for a in arms.ARMS}
    planned["agent-v0-all"] = PLANNED + [4]  # its plan named a 13th tune instance it never scored
    s = rehearsal.summarize(outcomes, {run: [] for _, run, _ in arms.HOLDOUT_RUNS}, LOCK, planned)
    a = s["arms"]
    assert (a["agent-v1-all"]["n"], a["agent-v1-all"]["planned"], a["agent-v1-all"]["partial"]) == (5, 12, True)
    assert (a["agent-v0-all"]["n"], a["agent-v0-all"]["planned"], a["agent-v0-all"]["partial"]) == (12, 13, True)
    assert (a["workers-all"]["n"], a["workers-all"]["planned"], a["workers-all"]["partial"]) == (12, 12, False)
    page, svg = report.render(s), chart.render(s, rehearsal.MARK)
    for text in (page, svg):
        assert "Agent DeepSeek, prompt v1" in text and "5 of 12 planned, partial" in text
        assert "12 of 13 planned, partial" in text and text.count("planned, partial") == 2


def test_every_page_and_the_chart_carry_the_mark():
    s = _summary({})
    page, svg = report.render(s), chart.render(s, rehearsal.MARK)
    assert page.startswith(f"# {rehearsal.MARK}") and page.count(rehearsal.MARK) >= 3
    root = ET.fromstring(svg)  # well-formed
    assert rehearsal.MARK in "".join(root.itertext())
    assert report.CHART in page


def test_the_code_mode_pairs_are_the_committed_comparisons():
    # the comparisons were fixed in the smoke plan before any Code Mode number existed; the rehearsal may only copy them
    from tariff_compiler import paths
    committed = json.loads((paths.ROOT / "prereg/code-mode-smoke-plan.json").read_text())["rules"]["comparisons"]
    ours = [[p.a, p.b, p.alternative, p.question] for p in rehearsal.PAIRS if "code-mode-all" in (p.a, p.b)]
    assert committed and ours == committed


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_single_call_cost_is_b1s_first_call_or_every_b2_attempt_and_the_group_comes_from_document_size(tmp_path):
    _write(tmp_path / arms.GROUP_PLAN, json.dumps({"instances": [{"label": "L1", "approx_tokens": 25000},
                                                                  {"label": "L2", "approx_tokens": 100}]}))
    rows = [{"label": "L1", "eiaid": 1, "baseline": b, "model": GLM, "status": "correct", "hard_fail": False,
             "S": [0, 2, 1]} for b in ("B1", "B2")] + \
           [{"label": "L2", "eiaid": 2, "baseline": "B2", "model": GLM, "status": "gt_unavailable", "hard_fail": False}]
    _write(tmp_path / "runs/x/items.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    rec = {"label": "L1", "model": GLM, "attempts": [
        {"index": 0, "status": "ok", "prompt_tokens": 1_000_000, "completion_tokens": 0},
        {"index": 1, "status": "ok", "prompt_tokens": 0, "completion_tokens": 1_000_000},
        {"index": 2, "status": "failed", "prompt_tokens": 9_000_000, "completion_tokens": 0}]}
    _write(tmp_path / "runs/x/calls/L1/0.json", json.dumps(rec))
    b1 = arms.single_call("runs/x", "B1", GLM)(tmp_path)
    b2 = arms.single_call("runs/x", "B2", GLM)(tmp_path)
    # GLM's pinned list price: $0.0356 per 1M input tokens, $0.0815 per 1M output tokens
    assert [o.usd for o in b1] == [pytest.approx(0.0356)]
    assert [o.usd for o in b2] == [pytest.approx(0.0356 + 0.0815)]  # the failed attempt costs nothing
    assert (b2[0].group, b2[0].score) == ("long", (0.0, 2.0, 1.0))  # gt_unavailable left out


def test_a_scored_single_call_row_without_its_call_record_is_an_error_not_a_free_call(tmp_path):
    _write(tmp_path / arms.GROUP_PLAN, json.dumps({"instances": [{"label": "L1", "approx_tokens": 100}]}))
    row = {"label": "L1", "eiaid": 1, "baseline": "B2", "model": GLM, "status": "correct", "hard_fail": False, "S": []}
    _write(tmp_path / "runs/x/items.jsonl", json.dumps(row) + "\n")
    (tmp_path / "runs/x/calls").mkdir()
    with pytest.raises(ValueError, match="1 scored B2 rows"):
        arms.single_call("runs/x", "B2", GLM)(tmp_path)


def test_an_arm_with_no_tune_instance_renders_dashes_and_holm_keeps_both_hypotheses():
    outcomes = {a.key: [_o(lab, u, True) for lab, u in TUNE] for a in arms.ARMS}
    outcomes["b2n-glm-short"] = [_o(lab, u, False) for lab, u in TUNE]  # the loop alone right on all 12
    outcomes["b1-qwen-short"] = [_o(lab, u, True) for lab, u in HELD]  # holdout only: nothing on tune
    s = rehearsal.summarize(outcomes, {run: [] for _, run, _ in arms.HOLDOUT_RUNS}, LOCK,
                            {a.key: PLANNED for a in arms.ARMS})
    assert s["arms"]["b1-qwen-short"]["usd_per_instance"] is None
    page, svg = report.render(s), chart.render(s, rehearsal.MARK)  # neither crashes
    assert "| B1 Qwen (single call, whole document) | up to 20k tokens | 0 of 12 planned, partial |" in page
    assert "B1 Qwen" not in svg
    # the verifier corpus has no error, so no AUROC and no H4 p-value; H1 (McNemar 12 to 0, one-sided: 1/4096) is
    # still adjusted as one of two hypotheses, H4 counting as p = 1: 2/4096, not 1/4096
    assert s["holm"]["p"]["H4"] is None and s["holm"]["p"]["H1"] == pytest.approx(1 / 4096, abs=1e-4)
    assert s["holm"]["adjusted"] == {"H1": pytest.approx(2 / 4096, abs=1e-4), "H4": 1.0}


def test_loop_rows_drop_v4_from_the_shared_score_and_read_worst_as_infinite(tmp_path):
    row = {"label": "L1", "eiaid": 1, "config": "loop", "status": "incorrect", "hard_fail": False, "usd": 0.002,
           "S": [0, 1, "worst", 1], "S_prime": [0, "worst", 1]}
    _write(tmp_path / "runs/m4-dev/items.jsonl", json.dumps({"label": "L1", "rows": [row]}) + "\n")
    (o,) = arms.loop_runs("loop")(tmp_path)
    assert o.score == (0.0, 1.0, 1.0) and o.s_v4 == (0.0, 1.0, float("inf"), 1.0)


def _v(label: str, eiaid: int, status: str, s_v4: tuple[float, ...], s_prime: tuple[float, ...]) -> Outcome:
    return Outcome(label, eiaid, "short", status, False, (0.0, 0.0, 0.0), 0.001, s_v4=s_v4, s_prime=s_prime)


def test_the_verifier_floors_are_the_pinned_ones():
    # H4: AUROC > 0.65; confirmatory only with >= 60 distinct errors across >= 30 instances in >= 15 utilities
    assert rehearsal.AUROC_FLOOR == 0.65
    assert rehearsal.CORPUS_FLOOR == {"errors": 60, "instances": 30, "utilities": 15}


def test_verifier_auroc_of_s_and_s_prime_by_hand(monkeypatch):
    monkeypatch.setattr(rehearsal, "N_BOOT", 50)
    corpus = [_v("L0", 1, "correct", (0, 0, 0, 0), (0, 1, 0)),  # A
              _v("L2", 2, "correct", (0, 1, 0, 0), (0, 0, 0)),  # B
              _v("L1", 1, "incorrect", (0, 2, 0, 0), (0, 0, 0)),  # C
              _v("L1", 2, "incorrect", (0, 0, 1, 0), (0, 0, 1)),  # D
              _v("L3", 3, "compile_failed", (1, 0, 0, 0), (1, 0, 0))]  # not runnable: left out
    v = rehearsal.verifier_summary(corpus)
    # S orders A < D < B < C; errors C, D against correct A, B: C>A, C>B, D>A, D<B -> 3 of 4
    assert v["S"]["auroc"] == pytest.approx(0.75)
    # S' orders B = C < D < A: C<A, C=B (1/2), D<A, D>B -> 1.5 of 4
    assert v["S_prime"]["auroc"] == pytest.approx(0.375)
    # two errors on one instance (L1) in two utilities; four runnable outputs
    assert (v["items"], v["errors"], v["error_instances"], v["error_utilities"]) == (4, 2, 1, 2)
    assert v["meets_floor"] is False and v["deduplicated"] is False


def _errors(n: int, instances: int, utilities: int) -> list[Outcome]:
    """``n`` errors spread over ``instances`` labels and ``utilities`` utilities, plus one correct output."""
    rows = [_v(f"L{j % instances}", (j % instances) % utilities, "incorrect", (0, 1, 0, 0), (0, 1, 0))
            for j in range(n)]
    return rows + [_v("C", 0, "correct", (0, 0, 0, 0), (0, 0, 0))]


@pytest.mark.parametrize(("shape", "meets"), [((60, 30, 15), True), ((59, 30, 15), False), ((60, 29, 15), False),
                                              ((60, 30, 14), False)])
def test_the_corpus_floor_is_met_at_60_errors_30_instances_15_utilities_and_not_one_short(monkeypatch, shape, meets):
    monkeypatch.setattr(rehearsal, "N_BOOT", 5)
    v = rehearsal.verifier_summary(_errors(*shape))
    assert (v["errors"], v["error_instances"], v["error_utilities"]) == shape
    assert v["meets_floor"] is meets


def test_holm_takes_the_verifier_p_value_from_s_not_s_prime():
    # S separates errors (V2 failure) from correct outputs perfectly; S' ties them all
    outcomes = {}
    for a in arms.ARMS:
        outcomes[a.key] = [_v(lab, u, "correct" if i % 2 else "incorrect", (0, 0 if i % 2 else 1, 0, 0), (0, 0, 0))
                           for i, (lab, u) in enumerate(TUNE)]
    s = rehearsal.summarize(outcomes, {run: [] for _, run, _ in arms.HOLDOUT_RUNS}, LOCK,
                            {a.key: PLANNED for a in arms.ARMS})
    v = s["verifier"]
    assert (v["S"]["auroc"], v["S_prime"]["auroc"]) == (1.0, 0.5)
    assert v["S"]["p_above_floor"] < 0.01 < v["S_prime"]["p_above_floor"]
    assert s["holm"]["p"]["H4"] == v["S"]["p_above_floor"]


def test_out_writes_the_three_files_under_the_given_directory_and_leaves_the_project_copies(monkeypatch, tmp_path,
                                                                                            capsys):
    from tariff_compiler import cli, paths
    from tariff_compiler.analysis import commands

    repo, out = tmp_path / "repo", tmp_path / "out"
    files = (commands.SUMMARY, commands.PAGE, commands.CHART)
    for p in files:
        _write(repo / p, "committed copy")
    s = _summary({})
    monkeypatch.setattr(paths, "ROOT", repo)
    monkeypatch.setattr(rehearsal, "load_all", lambda root: ({a.key: [] for a in arms.ARMS}, {}, {}))
    monkeypatch.setattr(commands.holdout, "load", lambda root: LOCK)
    monkeypatch.setattr(rehearsal, "summarize", lambda *a: s)
    cli.main(["dev-rehearsal", "--out", str(out)])
    for p in files:
        assert (repo / p).read_text() == "committed copy"
        assert rehearsal.MARK in (out / p).read_text()
    assert json.loads(capsys.readouterr().out)["written"] == [str(out / p) for p in files]
