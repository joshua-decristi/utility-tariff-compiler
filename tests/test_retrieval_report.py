"""The retrieval report: each arm's rows by document length (what `utc dev-score --plan` adds to a retrieval run's
score), the whole-document rows from the committed baselines files, and `docs/dev-retrieval.md` with "not run yet"
rows. Invented inputs only; expected values worked by hand (prices: GLM 0.0356 / 0.0815, DeepSeek 0.051 / 0.567 $
per 1M tokens).
"""

from __future__ import annotations

import json

import pytest

from tariff_compiler import cli, paths
from tariff_compiler.devrun import score as score_mod
from tariff_compiler.retrieval import recall, report

GLM, DS = "z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash"
PLAN = {"instances": [{"label": "A", "approx_tokens": 900}, {"label": "B", "approx_tokens": 30_000},
                      {"label": "C", "approx_tokens": 20_001}],
        "calls_per_instance": [{"model": GLM}, {"model": DS}], "retrieval": {"k": 5}}


def _item(label, model, status, hard, baseline="B2"):
    return {"label": label, "model": model, "baseline": baseline, "status": status, "hard_fail": hard}


ITEMS = [_item("A", GLM, "correct", False), _item("A", GLM, "incorrect", True, "B1"),  # B1 rows are not read
         _item("A", DS, "incorrect", True), _item("B", GLM, "correct", False),
         _item("B", DS, "compile_failed", True), _item("C", GLM, "incorrect", False),
         {"label": "C", "model": DS, "baseline": "B2", "status": "gt_unavailable"}]


def _rec(label, model, attempts):
    return {"label": label, "model": model, "sample_index": 0,
            "attempts": [{"index": i, "status": s, "prompt_tokens": p, "completion_tokens": c}
                         for i, (s, p, c) in enumerate(attempts)]}


RECORDS = [_rec("A", GLM, [("ok", 1000, 100)]), _rec("A", DS, [("ok", 800, 50), ("ok", 900, 60)]),
           _rec("B", GLM, [("ok", 3000, 200)]), _rec("B", DS, [("failed", 0, 0)]),
           _rec("C", GLM, [("ok", 5000, 300), ("failed", 0, 0)]), _rec("C", DS, [("ok", 7000, 70)])]


def test_an_arm_is_summarised_by_document_length_from_its_b2_rows_and_reported_tokens():
    s = score_mod.by_length(PLAN, ITEMS, RECORDS)
    glm_long, glm_all, ds_long, ds_all = s["long"][GLM], s["all"][GLM], s["long"][DS], s["all"][DS]
    assert (s["short"][GLM]["n"], glm_long["n"], glm_all["n"]) == (1, 2, 3)
    assert (glm_long["correct_at_full_coverage"]["k"], glm_all["correct_at_full_coverage"]["k"]) == (1, 2)
    assert glm_all["hard_fail"]["k"] == 0
    # GLM long: B (3000 in, 200 out) and C (5000, 300; its failed retry has no usage) -> per instance 4000 and 250
    assert (glm_long["prompt_tokens_per_instance"], glm_long["completion_tokens_per_instance"]) == (4000.0, 250.0)
    assert glm_long["usd_per_instance"] == pytest.approx((8000 * 0.0356 + 500 * 0.0815) / 1e6 / 2, abs=1e-6)
    # DeepSeek: C has no answer-key program and is left out everywhere; B failed (no tokens), a hard fail
    assert (ds_long["n"], ds_long["hard_fail"]["k"], ds_long["prompt_tokens_per_instance"]) == (1, 1, 0.0)
    assert (ds_all["n"], ds_all["correct_at_full_coverage"]["k"]) == (2, 0)
    assert ds_all["prompt_tokens_per_instance"] == 850.0
    assert s["short"][DS]["usd_per_instance"] == pytest.approx((1700 * 0.051 + 110 * 0.567) / 1e6, abs=1e-6)
    assert glm_all["correct_at_full_coverage"]["wilson95"] == [0.2077, 0.9385]  # 2/3, Wilson 95% by hand


BASELINES = {"table": {
    "short": {GLM: {"n": 2, "correct_at_full_coverage": {"k": 1, "n": 2}, "hard_fail": {"k": 0, "n": 2}},
              DS: {"n": 2, "correct_at_full_coverage": {"k": 2, "n": 2}, "hard_fail": {"k": 0, "n": 2}}},
    "long": {GLM: {"n": 1, "correct_at_full_coverage": {"k": 0, "n": 1}, "hard_fail": {"k": 1, "n": 1}},
             DS: {"not_run": True}},
    "all": {GLM: {"n": 3, "correct_at_full_coverage": {"k": 1, "n": 3}, "hard_fail": {"k": 1, "n": 3}},
            DS: {"not_run": True}}},
    "sources": {"long-dev": {"group": "long", "dropped_models": [DS]}, "m3-dev": {"group": "short",
                                                                                "dropped_models": []}}}
RUN_SUMMARIES = {"m3-dev": {"by_model": {GLM: {"prompt_tokens": 4000, "completion_tokens": 600},
                                         DS: {"prompt_tokens": 3000, "completion_tokens": 400}}},
                 "long-dev": {"by_model": {GLM: {"prompt_tokens": 50_000, "completion_tokens": 900}}}}


def test_whole_document_rows_come_from_the_baselines_summary_and_the_two_run_summaries():
    w = report.whole_document(BASELINES, RUN_SUMMARIES)
    assert w["short"][GLM]["prompt_tokens_per_instance"] == 2000.0
    assert w["long"][GLM]["prompt_tokens_per_instance"] == 50_000.0
    assert w["all"][GLM]["prompt_tokens_per_instance"] == pytest.approx(54_000 / 3, abs=0.1)
    assert w["all"][GLM]["usd_per_instance"] == pytest.approx((54_000 * 0.0356 + 1500 * 0.0815) / 1e6 / 3, abs=1e-6)
    assert (w["long"][GLM]["correct_at_full_coverage"]["k"], w["long"][GLM]["hard_fail"]["k"]) == (0, 1)
    # the long plan's shrink rule dropped DeepSeek: that is no pending run, and the row says so
    assert w["long"][DS] == {"not_run": True, "dropped": True} and w["all"][DS] == {"not_run": True, "dropped": True}
    assert report.whole_document(BASELINES, {"m3-dev": RUN_SUMMARIES["m3-dev"], "long-dev": None})["long"][GLM] == {
        "not_run": True}
    no_drop = BASELINES | {"sources": {"long-dev": {"group": "long", "dropped_models": []}}}
    assert report.whole_document(no_drop, RUN_SUMMARIES)["long"][DS] == {"not_run": True}


def _recall_file():
    found = [recall.Found("short", False, 2, {3: 2, 5: 2, 10: 2}),
             recall.Found("long", True, 4, {3: 1, 5: 2, 10: 3})]
    return recall.summarize(found) | {"answer_key_pages": "invented"}


def test_the_report_renders_not_run_yet_rows_before_any_paid_run():
    whole = report.whole_document(BASELINES, RUN_SUMMARIES)
    text = report.render(_recall_file(), {3: None, 5: None, 10: None}, None, whole,
                         {"n": 7, "holdout_left_out": 2})
    assert "GLM's retry baseline on the 7 dev instances over 20k tokens (tune only: 2 holdout left out)" in text
    assert "| over 20k tokens | 10 | 1 | 75.0% (3/4; " in text  # page recall, with its Wilson interval
    # the holdout instance (page recall 3 of 4 at k = 10) is shown as counts only, without a rate or interval
    assert "| holdout (counts only, in the rows above) | 10 | 1 | 3/4 | 0/1 | 1/1 |" in text
    assert "under the 90% floor" in text and "embedding search is listed for the owner" in text
    assert "| whole document | GLM | 1 | 0.0% (0/1; " in text
    for k in (3, 5, 10):
        assert f"| top {k} pages | GLM | not run yet |" in text
    assert "Default k: not run yet" in text
    assert text.count("| top k pages | GLM | not run yet |") == 3
    assert "| over 20k tokens | whole document | DeepSeek | dropped by the plan's shrink rule |" in text
    assert "| all | whole document | DeepSeek | dropped by the plan's shrink rule |" in text
    assert text.splitlines()[2].startswith("Dev only.") and "Wilson" in text


def test_rates_are_shown_from_their_counts_not_rerounded_from_the_stored_four_decimals():
    """73/74 = 98.6486% shows as 98.6%, not 98.7% (its stored 0.9865 rounded again). Wilson 95% by hand: 73/74 is
    92.73–99.76%; 91/91 has lower bound (1 + z²/182 - z·sqrt(z²/33124)) / (1 + z²/91) = 0.95950, so 95.9%, not the
    96.0% its stored 0.9595 rounds to again."""
    found = [recall.Found("short", False, 74, {3: 73, 5: 73, 10: 73}),
             recall.Found("long", False, 91, {3: 91, 5: 91, 10: 91})]
    text = report.render(recall.summarize(found) | {"answer_key_pages": "invented"}, {3: None, 5: None, 10: None},
                         None, report.whole_document(BASELINES, RUN_SUMMARIES), None)
    assert "| up to 20k tokens | 10 | 1 | 98.6% (73/74; 92.7–99.8%) |" in text
    assert "| over 20k tokens | 10 | 1 | 100.0% (91/91; 95.9–100.0%) |" in text


def test_the_report_command_reads_the_committed_files_and_fills_a_scored_arm(tmp_path, monkeypatch):
    from tariff_compiler.retrieval import commands

    root = tmp_path
    for rel, obj in (("runs/dev-retrieval/recall.json", _recall_file()),
                     ("runs/dev-baselines/summary.json", BASELINES),
                     ("runs/m3-dev/summary.json", RUN_SUMMARIES["m3-dev"]),
                     ("runs/long-dev/summary.json", RUN_SUMMARIES["long-dev"]),
                     ("runs/retrieval-k5/score.json", {"by_length": score_mod.by_length(PLAN, ITEMS, RECORDS)})):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(json.dumps(obj))
    (root / "docs").mkdir()
    monkeypatch.setattr(paths, "ROOT", root)
    out = commands.retrieval_report()
    text = (root / "docs" / "dev-retrieval.md").read_text()
    assert out == {"k_runs_scored": [5], "default_k": None, "default_scored": False}
    # --out renders the same page elsewhere, leaving the committed report as it was
    (root / "docs" / "dev-retrieval.md").unlink()
    cli.main(["dev-retrieval-report", "--out", str(tmp_path / "elsewhere.md")])
    assert (tmp_path / "elsewhere.md").read_text() == text and not (root / "docs" / "dev-retrieval.md").exists()
    assert "| top 5 pages | GLM | 2 | 50.0% (1/2; " in text and "| top 3 pages | GLM | not run yet |" in text



def _cells(text, prefix):
    """The cells after ``prefix`` on the one line of ``text`` that starts with it."""
    [line] = [x for x in text.splitlines() if x.startswith(prefix)]
    return [c.strip() for c in line[len(prefix):].strip(" |").split("|")]


def test_the_report_fills_the_default_k_rows_per_model_and_names_the_fallback_when_only_it_ran(tmp_path, monkeypatch):
    """The default plan (k = 10) and its fallback (k = 5) are written; first the default run is scored (GLM and
    DeepSeek), then scored again with DeepSeek dropped by --shrink, then, in its place, only the fallback run (GLM
    alone, with A now wrong). Values by hand from ITEMS and RECORDS: A is short; B and C are long; DeepSeek's C has no
    answer-key program and is left out. A model the shrink rule dropped, or one the fallback plan does not call, is
    no pending run and says so."""
    from tariff_compiler.retrieval import commands, plans

    root = tmp_path
    fallback_items = [_item("A", GLM, "incorrect", True) if (i["label"], i["model"], i["baseline"]) == ("A", GLM, "B2")
                      else i for i in ITEMS]
    glm_only = PLAN | {"calls_per_instance": [{"model": GLM}]}
    for rel, obj in (("runs/dev-retrieval/recall.json", _recall_file()),
                     ("runs/dev-baselines/summary.json", BASELINES),
                     ("runs/m3-dev/summary.json", RUN_SUMMARIES["m3-dev"]),
                     ("runs/long-dev/summary.json", RUN_SUMMARIES["long-dev"]),
                     (plans.DEFAULT_PLAN[0], {"retrieval": {"k": 10}, "calls_per_instance": PLAN["calls_per_instance"]}),
                     (plans.FALLBACK_PLAN[0], {"retrieval": {"k": 5}, "calls_per_instance": [{"model": GLM}]}),
                     (f"{plans.DEFAULT_PLAN[1]}/score.json", {"by_length": score_mod.by_length(PLAN, ITEMS, RECORDS)})):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(json.dumps(obj))
    (root / "docs").mkdir()
    monkeypatch.setattr(paths, "ROOT", root)
    assert commands.retrieval_report() == {"k_runs_scored": [], "default_k": 10, "default_scored": True}
    text = (root / "docs" / "dev-retrieval.md").read_text()
    assert "Default k = 10 (plan `prereg/retrieval-default-plan.json`)." in text
    # (group, model): n, correct, hard fails, input tokens per instance, $ per instance
    #   GLM short: A correct, 1000 in / 100 out; long: B correct, C incorrect, (3000 + 5000) / 2 in, 500 out;
    #   DeepSeek short: A incorrect and a hard fail, 800 + 900 in, 110 out; long: B failed (no usage), a hard fail
    want = {("up to 20k tokens", "GLM"): (1, "100.0% (1/1;", "0.0% (0/1;", "1,000",
                                          (1000 * 0.0356 + 100 * 0.0815) / 1e6),
            ("over 20k tokens", "GLM"): (2, "50.0% (1/2;", "0.0% (0/2;", "4,000", (8000 * 0.0356 + 500 * 0.0815) / 2e6),
            ("all", "GLM"): (3, "66.7% (2/3;", "0.0% (0/3;", "3,000", (9000 * 0.0356 + 600 * 0.0815) / 3e6),
            ("up to 20k tokens", "DeepSeek"): (1, "0.0% (0/1;", "100.0% (1/1;", "1,700",
                                               (1700 * 0.051 + 110 * 0.567) / 1e6),
            ("over 20k tokens", "DeepSeek"): (1, "0.0% (0/1;", "100.0% (1/1;", "0", 0.0),
            ("all", "DeepSeek"): (2, "0.0% (0/2;", "100.0% (2/2;", "850", (1700 * 0.051 + 110 * 0.567) / 2e6)}
    for (group, model), (n, correct, hard, tokens, usd) in want.items():
        cells = _cells(text, f"| {group} | top k pages | {model} |")
        assert (cells[0], cells[1].startswith(correct), cells[2].startswith(hard), cells[3]) == (str(n), True, True,
                                                                                                tokens)
        assert float(cells[4].lstrip("$")) == pytest.approx(usd, abs=5e-6)
    # the default run again, with --shrink having dropped DeepSeek (its score's run lists it; its rows are GLM's only)
    (root / plans.DEFAULT_PLAN[1] / "score.json").write_text(json.dumps(
        {"by_length": score_mod.by_length(glm_only, ITEMS, RECORDS), "run": {"dropped_models": [DS]}}))
    commands.retrieval_report()
    text = (root / "docs" / "dev-retrieval.md").read_text()
    assert _cells(text, "| all | top k pages | GLM |")[1].startswith("66.7% (2/3;")
    for group in ("up to 20k tokens", "over 20k tokens", "all"):
        assert _cells(text, f"| {group} | top k pages | DeepSeek |")[0] == "dropped by the plan's shrink rule"
    (root / plans.DEFAULT_PLAN[1] / "score.json").unlink()
    (root / plans.FALLBACK_PLAN[1]).mkdir(parents=True)
    (root / plans.FALLBACK_PLAN[1] / "score.json").write_text(
        json.dumps({"by_length": score_mod.by_length(glm_only, fallback_items, RECORDS)}))
    assert commands.retrieval_report() == {"k_runs_scored": [], "default_k": 5, "default_scored": True}
    text = (root / "docs" / "dev-retrieval.md").read_text()
    assert "Default k = 5 (plan `prereg/retrieval-default-fallback-plan.json`)." in text
    assert _cells(text, "| up to 20k tokens | top k pages | GLM |")[:3] == ["1", "0.0% (0/1; 0.0–79.3%)",
                                                                           "100.0% (1/1; 20.7–100.0%)"]
    assert _cells(text, "| all | top k pages | GLM |")[1].startswith("33.3% (1/3;")
    for group in ("up to 20k tokens", "over 20k tokens", "all"):  # the fallback plan calls GLM alone
        assert _cells(text, f"| {group} | top k pages | DeepSeek |")[0] == "dropped by the plan's shrink rule"

def test_dev_score_of_a_further_plan_uses_its_own_validator_and_adds_the_length_rows(tmp_path, monkeypatch):
    """`utc dev-score --plan` on a further plan's run, with the scorer's inputs stubbed: a retrieval plan is checked
    by the retrieval validator, a further baseline plan by its own, and each score gains ``by_length``."""
    from types import SimpleNamespace

    import tariff_compiler.devrun.commands as commands
    from tariff_compiler.devrun import plan as plan_mod
    from tariff_compiler.retrieval.plans import validate_retrieval_plan

    rows = [it | {"eiaid": 1, "reason": "ok", "attempts": 1, "v0_ok": False} for it in ITEMS]
    seen = []
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(commands, "_scoring", lambda plan, pins, validate: seen.append(validate) or SimpleNamespace(
        gt={}, docs={}, panels={}, rows=SimpleNamespace(meta=None), table=SimpleNamespace(price=None)))
    monkeypatch.setattr(commands.wiring, "load_records", lambda run_dir, cache: (RECORDS, {"from_cache": 0}))
    monkeypatch.setattr(commands.score_mod, "score_dev", lambda plan, records, **_: rows)

    class _Engine:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(commands, "BillEngine", _Engine)
    for name, extra, validator in (("retrieval-k5", {"retrieval": {"k": 5}}, validate_retrieval_plan),
                                   ("long-dev", {}, plan_mod.validate_baseline_plan)):
        plan = {k: v for k, v in PLAN.items() if k != "retrieval"} | extra | {"run_dir": f"runs/{name}"}
        (tmp_path / "runs" / name).mkdir(parents=True)
        (tmp_path / "runs" / name / "run_marker.json").write_text(json.dumps({"status": "completed", "commit": "c"}))
        plan_path = tmp_path / f"{name}.json"
        plan_path.write_text(json.dumps(plan))
        s = commands.dev_score(plan_path=plan_path)
        assert seen[-1] is validator
        assert s["by_length"] == json.loads(json.dumps(score_mod.by_length(plan, ITEMS, RECORDS)))
        assert json.loads((tmp_path / "runs" / name / "score.json").read_text())["by_length"]["all"][GLM]["n"] == 3
