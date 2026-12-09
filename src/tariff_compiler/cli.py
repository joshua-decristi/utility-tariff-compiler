"""Command line entry point: ``uv run utc <command>``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

Command = Callable[[argparse.Namespace], None]


def _refusable(fn: Command) -> Command:  # a refusal prints its reason code and exits 2
    def wrapped(args: argparse.Namespace) -> None:
        from tariff_compiler.runs.preflight import RunRefused

        try:
            fn(args)
        except RunRefused as e:
            print(json.dumps({"refused": e.reason, "detail": e.detail} | ({"requires": e.requires} if e.requires else {}),
                             default=str), file=sys.stderr)
            sys.exit(2)
    return wrapped


def _run_summary(out: Mapping[str, Any]) -> None:
    print(json.dumps({k: v for k, v in out.items() if k != "failed_calls"}
                     | ({"failed_calls": len(out["failed_calls"])} if "failed_calls" in out else {}), indent=2))
    if not out["complete"]:
        sys.exit(1)


def cmd_snapshot(args: argparse.Namespace) -> None:
    from tariff_compiler.data.urdb import download_snapshot

    print(json.dumps(download_snapshot(), indent=2))


def cmd_fetch_docs(args: argparse.Namespace) -> None:
    from tariff_compiler.data.corpus import fetch_corpus, select_working
    from tariff_compiler.data.urdb import iter_snapshot_rows

    kept, excluded = select_working(iter_snapshot_rows())
    urls = sorted({r["source"] for r in kept})
    if args.limit:
        urls = urls[: args.limit]
    print(f"working records={len(kept)} urls={len(urls)} excluded={dict(excluded)}", flush=True)
    n = fetch_corpus(urls, workers=args.workers, retry_failed=args.retry_failed)
    print(f"fetched {n} new urls")


def cmd_build_bench(args: argparse.Namespace) -> None:
    from tariff_compiler.pipeline import build_bench

    print(json.dumps(build_bench(freeze_split=args.freeze_split), indent=2))


def cmd_split_overlay(args: argparse.Namespace) -> None:
    from tariff_compiler.pipeline import overlay_split

    print(json.dumps(overlay_split(), indent=2))


def cmd_inspect(args: argparse.Namespace) -> None:
    from tariff_compiler.pipeline import inspect
    from tariff_compiler.viewer import NotDev

    try:
        if args.kind == "output":
            from tariff_compiler.pipeline import inspect_output

            if not args.label or not args.config:
                print("inspect output needs <run> <label> --config <config>", file=sys.stderr)
                sys.exit(2)
            print(inspect_output(args.id, args.label, args.config))
        else:
            print(inspect(args.kind, args.id, page=args.page))
    except NotDev as e:
        print(str(e), file=sys.stderr)
        sys.exit(2)


def cmd_inspect_audit(args: argparse.Namespace) -> None:
    from tariff_compiler.pipeline import inspect_audit

    out = inspect_audit()
    print(json.dumps(out, indent=2))
    if not out["passed"]:
        sys.exit(1)


def cmd_plan_spike(args: argparse.Namespace) -> None:
    from tariff_compiler.spike.wiring import plan_spike

    print(json.dumps(plan_spike(amend=args.amend), indent=2))


@_refusable
def cmd_spike_run(args: argparse.Namespace) -> None:
    from tariff_compiler.spike.wiring import spike_run

    _run_summary(spike_run(resume=args.resume, workers=args.workers))


@_refusable
def cmd_spike_score(args: argparse.Namespace) -> None:
    from tariff_compiler.spike.wiring import SCORE, spike_score

    spike_score(allow_incomplete=args.allow_incomplete)
    print(SCORE.read_text())


def cmd_go_no_go(args: argparse.Namespace) -> None:
    from tariff_compiler.spike.wiring import go_no_go

    print(json.dumps(go_no_go(), indent=2))


def cmd_count_books(args: argparse.Namespace) -> None:
    from tariff_compiler.pipeline import count_books

    print(json.dumps(count_books(), indent=2))


def cmd_sensitivity(args: argparse.Namespace) -> None:
    from tariff_compiler.pipeline import SENSITIVITY, sensitivity

    s = sensitivity(args.split, args.limit, budget_hours=args.budget_hours, out=args.out or SENSITIVITY)
    print(json.dumps({k: s[k] for k in ("records", "material_mutants", "material_incorrect_rate", "immaterial_excluded",
                                        "identity_encodings", "identity_correct_rate", "passed", "runtime", "compute_gate")}, indent=2))
    if not (s["passed"] and s["compute_gate"]["fits_one_night"]):
        sys.exit(1)


def cmd_ledger(args: argparse.Namespace) -> None:
    from tariff_compiler import paths
    from tariff_compiler.llm.ledger import BudgetRefused, Ledger

    led = Ledger(paths.LEDGER_DB)
    try:
        if args.action == "set-budget":
            led.set_budget(args.experiment, args.usd)
        elif args.action == "set-soft-cap":
            led.set_soft_cap(args.usd)
    except BudgetRefused as e:  # nothing was changed
        print(json.dumps({"refused": str(e)}), file=sys.stderr)
        sys.exit(2)
    if args.action == "reconcile":
        led.reconcile_errored(args.reservation_id, args.usd, args.note)
    elif args.action == "clear-stop":
        led.clear_stop(args.note)
    t = led.totals()
    # the full path, so the operator can see which ledger (live or a temp copy) a write went to
    out = {"ledger": str(paths.LEDGER_DB.absolute()), "soft_cap_usd": t.soft_cap_usd,
           "committed_usd": round(t.committed_usd, 6), "held_usd": round(t.held_usd, 6),
           "headroom_usd": round(t.headroom_usd, 6), "sub_budgets": {
               e: {"cap_usd": cap, "committed_usd": round(led.totals(e).committed_usd, 6), "held_usd": round(led.totals(e).held_usd, 6)}
               for e, cap in led.budgets().items()},
           "by_model": led.by_model(), "paid_stop": led.stop_reason(), "open_reservations": led.open_reservations(),
           "legacy_opencode": _legacy_ledger(paths.LEGACY_OPENCODE_LEDGER_DB)}
    print(json.dumps(out, indent=2))


def _legacy_ledger(path: Path) -> dict[str, object] | None:
    """The earlier OpenCode ledger (before the move to OpenRouter), kept as it was and reported separately
    (read-only)."""
    import sqlite3

    if not path.exists():
        return None
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        n, charged = con.execute("SELECT COUNT(*), COALESCE(SUM(charged_usd), 0) FROM calls").fetchone()
    finally:
        con.close()
    return {"path": path.name, "calls": n, "charged_usd": charged}


def _probe_not_sent(problems: list[str]) -> bool:
    """The probe was refused before anything was sent: no record, so a rerun is not refused."""
    return any(p in ("paid_calls_disabled", "paid_work_stopped", "budget_refused") or p.startswith("key_not_found")
               for p in problems)


def cmd_probe(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.reasoning_plans import plan_prices
    from tariff_compiler.llm import client
    from tariff_compiler.llm.probe import probe
    from tariff_compiler.runs.preflight import RunRefused
    from tariff_compiler.spike.wiring import SPIKE_PLAN

    plan = SPIKE_PLAN if args.plan is None else Path(args.plan)
    plan_json = json.loads(plan.read_text())
    try:
        prices = plan_prices(plan_json)  # a plan's own route and prices, only when they are its rule's
    except RunRefused as e:
        print(json.dumps({"refused": e.reason, "detail": e.detail}), file=sys.stderr)
        sys.exit(2)
    settings = [p for p in plan_json.get("probes", [])
                if p["model"] == args.model and p.get("variant", "primary") == args.variant]
    if not settings:
        print(json.dumps({"model": args.model, "ok": False, "problems": ["not_in_plan_probes"]}))
        sys.exit(1)
    record = None if args.out is None else Path(args.out)
    if record is not None and record.exists():  # a probe record is written once
        print(json.dumps({"refused": "out_exists"}), file=sys.stderr)
        sys.exit(2)
    out = probe(client.default_client(prices=prices), args.model, reasoning=settings[0]["reasoning"],
                max_tokens=settings[0]["max_tokens"], experiment=args.experiment,
                temperature=settings[0].get("temperature", 0.0))
    text = json.dumps(out, indent=2)
    print(text)
    if record is not None and not _probe_not_sent(out["problems"]):
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(text + "\n")
    if not out["ok"]:
        sys.exit(1)


def cmd_ir_schema(args: argparse.Namespace) -> None:
    from tariff_compiler.ir import model

    if args.write:
        model.SCHEMA_PATH.parent.mkdir(parents=True, exist_ok=True)
        model.SCHEMA_PATH.write_text(model.schema_text())
    print(model.schema_text(), end="")


@_refusable
def cmd_roundtrip(args: argparse.Namespace) -> None:
    from tariff_compiler.pipeline import roundtrip_check

    out = roundtrip_check()
    print(json.dumps({k: {x: v for x, v in out[k].items() if x not in ("unexplained", "disagree")} | {
        "unexplained": len(out[k].get("unexplained", [])), "disagree": len(out[k].get("disagree", []))}
        for k in ("dev_gtr", "working_records", "drop_report")}, indent=2))
    failed = out["dev_gtr"]["unexplained"] or out["working_records"]["unexplained"] or out["drop_report"]["disagree"] \
        or out["dev_gtr"]["records"] != out["dev_gtr"]["expected"]
    if failed:
        sys.exit(1)


def cmd_eia861(args: argparse.Namespace) -> None:
    from tariff_compiler.data.eia861 import EIASourceRefused
    from tariff_compiler.pipeline import eia861_table

    try:
        print(json.dumps(eia861_table(download=args.download), indent=2))
    except EIASourceRefused as e:
        print(json.dumps({"refused": e.code}), file=sys.stderr)
        sys.exit(2)


@_refusable
def cmd_plan_dev_run(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import plan_dev_run

    print(json.dumps(plan_dev_run(), indent=2))


@_refusable
def cmd_dev_run(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import dev_run

    _run_summary(dev_run(resume=args.resume, workers=args.workers, plan_path=None if args.plan is None else Path(args.plan),
                         shrink=args.shrink))


@_refusable
def cmd_dev_score(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import DEV_RESULTS, baseline_outputs, dev_score

    if args.plan is None:
        dev_score(allow_incomplete=args.allow_incomplete)
        print(DEV_RESULTS.read_text())
        return
    dev_score(allow_incomplete=args.allow_incomplete, plan_path=Path(args.plan))
    print(baseline_outputs(json.loads(Path(args.plan).read_text())).results.read_text())


@_refusable
def cmd_plan_agent(args: argparse.Namespace) -> None:
    from tariff_compiler.agent import commands

    step = {"plan-agent-driver": commands.plan_agent_driver, "plan-agent-tune": commands.plan_agent_tune,
            "plan-agent-holdout": commands.plan_agent_holdout, "plan-agent-baseline": commands.plan_agent_baseline,
            "plan-code-mode-smoke": commands.plan_code_mode_smoke, "plan-code-mode-tune": commands.plan_code_mode_tune,
            "plan-code-mode-holdout": commands.plan_code_mode_holdout}
    out = commands.plan_agent_revision(args.version) if args.step == "plan-agent-revision" else step[args.step]()
    print(json.dumps(out, indent=2, default=str))


def cmd_dev_agent_report(args: argparse.Namespace) -> None:
    from tariff_compiler.agent.commands import agent_report

    print(json.dumps(agent_report(out=args.out), indent=2))


def cmd_dev_code_mode_report(args: argparse.Namespace) -> None:
    from tariff_compiler.agent.commands import code_mode_report

    print(json.dumps(code_mode_report(out=args.out), indent=2))


@_refusable
def cmd_plan_workers(args: argparse.Namespace) -> None:
    from tariff_compiler.workers import commands

    step = commands.plan_workers_tune if args.step == "plan-workers-tune" else commands.plan_workers_holdout
    print(json.dumps(step(out=args.out), indent=2, default=str))


@_refusable
def cmd_plan_scoped_representative(args: argparse.Namespace) -> None:
    from tariff_compiler.scoped.commands import plan_representative

    print(json.dumps(plan_representative(out_root=args.out), indent=2, default=str))


@_refusable
def cmd_plan_scoped_subset(args: argparse.Namespace) -> None:
    from tariff_compiler.scoped.commands import plan_subset

    print(json.dumps(plan_subset(out_root=args.out), indent=2, default=str))


@_refusable
def cmd_plan_scoped_holdout(args: argparse.Namespace) -> None:
    from tariff_compiler.scoped.commands import plan_holdout

    print(json.dumps(plan_holdout(out_root=args.out), indent=2, default=str))


@_refusable
def cmd_plan_spec_representative(args: argparse.Namespace) -> None:
    from tariff_compiler.energy_spec.commands import plan_representative

    print(json.dumps(plan_representative(out_root=args.out), indent=2, default=str))


@_refusable
def cmd_plan_spec_stage1(args: argparse.Namespace) -> None:
    from tariff_compiler.energy_spec.commands import plan_stage1

    print(json.dumps(plan_stage1(out_root=args.out), indent=2, default=str))


@_refusable
def cmd_plan_spec_stage2(args: argparse.Namespace) -> None:
    from tariff_compiler.energy_spec.commands import plan_stage2

    print(json.dumps(plan_stage2(out_root=args.out), indent=2, default=str))


def cmd_dev_workers_report(args: argparse.Namespace) -> None:
    from tariff_compiler.workers.commands import workers_report

    print(json.dumps(workers_report(out=args.out), indent=2))


@_refusable
def cmd_rate_sheet_counts(args: argparse.Namespace) -> None:
    from tariff_compiler.workers.commands import rate_sheet_counts

    print(json.dumps(rate_sheet_counts(args.run, args.model), indent=2))


@_refusable
def cmd_retrieval_recall(args: argparse.Namespace) -> None:
    from tariff_compiler.retrieval.commands import retrieval_recall

    s = retrieval_recall(out=args.out)
    print(json.dumps({k: s[k] for k in ("table", "holdout_totals", "population", "under_floor_at_largest_k",
                                        "owner_note")}, indent=2))


@_refusable
def cmd_plan_retrieval(args: argparse.Namespace) -> None:
    from tariff_compiler.retrieval.commands import plan_retrieval

    print(json.dumps(plan_retrieval(), indent=2))


@_refusable
def cmd_plan_retrieval_default(args: argparse.Namespace) -> None:
    from tariff_compiler.retrieval.commands import plan_retrieval_default

    print(json.dumps(plan_retrieval_default(), indent=2))


@_refusable
def cmd_plan_oracle(args: argparse.Namespace) -> None:
    from tariff_compiler.retrieval.commands import plan_oracle

    print(json.dumps(plan_oracle(), indent=2))


def cmd_dev_retrieval_report(args: argparse.Namespace) -> None:
    from tariff_compiler.retrieval.commands import retrieval_report

    print(json.dumps(retrieval_report(out=args.out), indent=2))


@_refusable
def cmd_plan_baselines(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import plan_baselines

    print(json.dumps(plan_baselines(fallback=args.qwen_fallback), indent=2))


@_refusable
def cmd_plan_frontier_probes(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import plan_frontier_probes

    print(json.dumps(plan_frontier_probes(), indent=2))


@_refusable
def cmd_plan_reasoning_probes(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import plan_reasoning_probes

    print(json.dumps(plan_reasoning_probes(), indent=2))


@_refusable
def cmd_plan_reasoning_representative(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import plan_reasoning_representative

    print(json.dumps(plan_reasoning_representative(), indent=2))


@_refusable
def cmd_plan_reasoning_subset(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import plan_reasoning_subset

    print(json.dumps(plan_reasoning_subset(), indent=2))


@_refusable
def cmd_plan_frontier_representative(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import plan_frontier_representative

    print(json.dumps(plan_frontier_representative(), indent=2))


@_refusable
def cmd_plan_frontier_subset(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import plan_frontier_subset

    print(json.dumps(plan_frontier_subset(), indent=2))


def cmd_plan_m4(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import plan_m4

    print(json.dumps(plan_m4(), indent=2))


@_refusable
def cmd_m4_loop_run(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import loop_run

    _run_summary(loop_run(resume=args.resume, workers=args.workers))


@_refusable
def cmd_m4_b2n_run(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import b2n_run

    _run_summary(b2n_run(resume=args.resume, workers=args.workers))


@_refusable
def cmd_m4_derive_n(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import derive_n

    der = derive_n()
    print(json.dumps({k: der[k] for k in ("r_max", "correct_by_r", "loop_mean_usd_by_r", "loop_mean_usd",
                                          "b2_glm_mean_usd", "n", "n_max", "b2n_runnable", "cache_misses",
                                          "replay_differs_from_run", "replay_differs_from_run_holdout_withheld")},
                     indent=2, default=str))
    if not der["b2n_runnable"] or der["replay_differs_from_run"] or der["replay_differs_from_run_holdout_withheld"]:
        sys.exit(1)


@_refusable
def cmd_m4_dev_score(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import RESULTS, m4_score

    m4_score()
    print(RESULTS.read_text())


@_refusable
def cmd_m4_traces(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import TRACES, m4_traces

    print(json.dumps(m4_traces() | {"dir": str(TRACES)}, indent=2))


@_refusable
def cmd_gtp_e5_dry_run(args: argparse.Namespace) -> None:
    from tariff_compiler.gtp.e5 import dry_run

    print(json.dumps(dry_run(), indent=2, sort_keys=True))


@_refusable
def cmd_error_breakdown(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import BREAKDOWN, error_breakdown

    out = error_breakdown()
    print(json.dumps({"result": str(BREAKDOWN.relative_to(BREAKDOWN.parents[2])), "outputs_scored": out["outputs_scored"],
                      "wrong": out["wrong"], "by_primary": {c: r["k"] for c, r in out["by_primary"].items()},
                      "tune_items": len(out["items"]), "holdout_withheld": out["holdout_withheld"],
                      "model_read_queue": len(out["model_read_queue"])}, indent=2))


@_refusable
def cmd_dev_baselines(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import dev_baselines

    out = dev_baselines()
    print(json.dumps({"sources": out["sources"], "cells": {g: {m: ("not run" if r.get("not_run") else r["n"])
                                                                for m, r in t.items()} for g, t in out["table"].items()}},
                     indent=2))


def cmd_dev_reports(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import dev_reports

    print(json.dumps(dev_reports(), indent=2))


def cmd_dev_rehearsal(args: argparse.Namespace) -> None:
    from tariff_compiler.analysis.commands import dev_rehearsal

    print(json.dumps(dev_rehearsal(out=args.out), indent=2))


def cmd_dev_scorecard(args: argparse.Namespace) -> None:
    from tariff_compiler.analysis.commands import dev_scorecard

    print(json.dumps(dev_scorecard(out=args.out), indent=2))


def cmd_dev_oracle_report(args: argparse.Namespace) -> None:
    from tariff_compiler.analysis.commands import dev_oracle_report

    print(json.dumps(dev_oracle_report(out=args.out), indent=2))


def cmd_dev_frontier_report(args: argparse.Namespace) -> None:
    from tariff_compiler.analysis.commands import dev_frontier_report

    print(json.dumps(dev_frontier_report(out=args.out), indent=2))


def cmd_dev_reasoning_report(args: argparse.Namespace) -> None:
    from tariff_compiler.analysis.commands import dev_reasoning_report

    print(json.dumps(dev_reasoning_report(out=args.out), indent=2))


@_refusable
def cmd_dev_scoped_report(args: argparse.Namespace) -> None:
    from tariff_compiler.analysis.commands import dev_scoped_report

    print(json.dumps(dev_scoped_report(out=args.out), indent=2))


@_refusable
def cmd_dev_spec_report(args: argparse.Namespace) -> None:
    from tariff_compiler.analysis.commands import dev_spec_report

    print(json.dumps(dev_spec_report(out=args.out), indent=2))


@_refusable
def cmd_dev_long_failures(args: argparse.Namespace) -> None:
    from tariff_compiler.analysis.commands import dev_long_failures

    print(json.dumps(dev_long_failures(out=args.out), indent=2))


@_refusable
def cmd_target_run(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import target_run

    _run_summary(target_run(dict(os.environ), args.plan, resume=args.resume, workers=args.workers, shrink=args.shrink,
                            loop_part=args.loop_part))


@_refusable
def cmd_sandbox_check(args: argparse.Namespace) -> None:
    from tariff_compiler import paths
    from tariff_compiler.sandbox.probes import sandbox_check

    out = sandbox_check(args.out or paths.ROOT / "runs/code-mode-sandbox/check.json")
    print(json.dumps({k: out[k] for k in ("passed", "total", "failed", "median_start_ms")}, indent=2))
    if out["passed"] != out["total"]:
        sys.exit(1)


def cmd_replay_keys(args: argparse.Namespace) -> None:
    from tariff_compiler.replay_keys import rederive

    out = rederive()
    print(json.dumps(out, sort_keys=True))  # saved and derived keys only; tools/replay_check.py counts and judges
    if "refused" in out:
        sys.exit(1)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="utc")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("snapshot", help="download and freeze the URDB snapshot (once)").set_defaults(fn=cmd_snapshot)
    f = sub.add_parser("fetch-docs", help="fetch cited source documents (resumable)")
    f.add_argument("--limit", type=int, default=0)
    f.add_argument("--workers", type=int, default=6)
    f.add_argument("--retry-failed", action="store_true", help="re-fetch URLs that have no stored blob")
    f.set_defaults(fn=cmd_fetch_docs)
    b = sub.add_parser("build-bench", help="build the benchmark: GT-R filter, exclusions, yield, split")
    b.add_argument("--freeze-split", action="store_true", help="write bench-v0/split.json (refuses to change a frozen split)")
    b.set_defaults(fn=cmd_build_bench)
    sub.add_parser("split-overlay", help="move preinspected test utilities to dev: split-v0.json -> split.json").set_defaults(
        fn=cmd_split_overlay)
    ps = sub.add_parser("plan-spike", help="write prereg/p05-plan.json (the spike: 20 stratified dev instances)")
    ps.add_argument("--amend", action="store_true", help="rewrite settings for an amendment logged in prereg/AMENDMENTS.md")
    ps.set_defaults(fn=cmd_plan_spike)
    sr = sub.add_parser("spike-run", help="run the spike plan prereg/p05-plan.json once (needs UTC_ALLOW_PAID=1; "
                        "exit 2 = refused)")
    sr.add_argument("--resume", action="store_true", help="finish a started run (same commit and plan); done calls replay at $0")
    sr.add_argument("--workers", type=int, default=4)
    sr.set_defaults(fn=cmd_spike_run)
    ss = sub.add_parser("spike-score", help="score the spike from the cache ($0); writes runs/p06/score.json")
    ss.add_argument("--allow-incomplete", action="store_true", help="score a run whose marker is not completed")
    ss.set_defaults(fn=cmd_spike_score)
    sub.add_parser("go-no-go", help="write docs/phase0-go-no-go.md from the committed artifacts").set_defaults(fn=cmd_go_no_go)
    sub.add_parser("count-books", help="count tariff books and GT-L candidates").set_defaults(fn=cmd_count_books)
    s = sub.add_parser("sensitivity", help="label sensitivity test + compute gate (exit 1 on fail)")
    s.add_argument("--split", default="dev")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--budget-hours", type=float, default=8.0, help="compute-gate wall-clock budget (one night)")
    s.add_argument("--out", type=Path, default=None, help="summary path (default: the committed bench-v0/sensitivity.json)")
    s.set_defaults(fn=cmd_sensitivity)
    led = sub.add_parser("ledger", help="show spend ledger; set sub-budgets or the stored soft cap (never above the "
                         "in-code cap); reconcile errored calls")
    led.add_argument("action", nargs="?", default="show",
                     choices=["show", "set-budget", "set-soft-cap", "reconcile", "clear-stop"])
    led.add_argument("--experiment")
    led.add_argument("--reservation-id")
    led.add_argument("--usd", type=float)
    led.add_argument("--note", default="")
    led.set_defaults(fn=cmd_ledger)
    ins = sub.add_parser("inspect", help="show ONE dev document, URDB record or saved model output (refuses non-dev "
                         "and holdout; logged)")
    ins.add_argument("kind", choices=["doc", "record", "output"])
    ins.add_argument("id", help="document sha256, URDB label, or (output) the run, e.g. m3-dev or m4-dev")
    ins.add_argument("label", nargs="?", default=None, help="output only: the instance label")
    ins.add_argument("--config", default=None, help="output only: the configuration, e.g. 'B2|z-ai/glm-5.3-flash' or "
                     "'loop' (as `utc error-breakdown` lists them)")
    ins.add_argument("--page", type=int, default=None, help="1-based page (doc only)")
    ins.set_defaults(fn=cmd_inspect)
    sub.add_parser("inspect-audit", help="sweep every non-dev item through the inspect refusal path (counts only)"
                   ).set_defaults(fn=cmd_inspect_audit)
    pr = sub.add_parser("probe", help="one small paid call verifying route, usage and cost with the plan's probe settings "
                        "(needs UTC_ALLOW_PAID=1)")
    pr.add_argument("--model", required=True)
    pr.add_argument("--experiment", default="spike")
    pr.add_argument("--plan", default=None, help="the plan file whose `probes` hold the settings (default: the spike "
                    "plan prereg/p05-plan.json)")
    pr.add_argument("--variant", default="primary", help="which of the plan's probe settings for the model: "
                    "`primary`, or `fallback` once a plan's pre-stated rule applies it")
    pr.add_argument("--out", default=None, help="also write the probe's JSON here (refused if the file exists; nothing "
                    "is written for a probe that was not sent). The plan's probe entry may carry `temperature` "
                    "(null: none sent; absent: 0.0)")
    pr.set_defaults(fn=cmd_probe)
    ir = sub.add_parser("ir-schema", help="print the RateProgram IR v0 JSON Schema (--write: docs/ir/rate-program-v0.schema.json)")
    ir.add_argument("--write", action="store_true")
    ir.set_defaults(fn=cmd_ir_schema)
    sub.add_parser("roundtrip", help="importer round trip (dev GT-R bills; all working records canonical) and "
                   "drop-report agreement; writes runs/m3/roundtrip.json (exit 1 on any unexplained failure)"
                   ).set_defaults(fn=cmd_roundtrip)
    ea = sub.add_parser("eia861", help="build the V5 EIA-861 price table (data/work/eia861_prices.json); counts only")
    ea.add_argument("--download", action="store_true", help="re-download the public EIA-861 2025 zip")
    ea.set_defaults(fn=cmd_eia861)
    sub.add_parser("plan-dev-run", help="write prereg/m3-dev-plan.json (B1/B2, both models, dev GT-R <= 20k tokens)"
                   ).set_defaults(fn=cmd_plan_dev_run)
    dr = sub.add_parser("dev-run", help="run the single-call baselines plan prereg/m3-dev-plan.json once (needs "
                        "UTC_ALLOW_PAID=1; exit 2 = refused)")
    dr.add_argument("--resume", action="store_true", help="finish a started run (same commit and plan); done calls replay at $0")
    dr.add_argument("--workers", type=int, default=4)
    dr.add_argument("--plan", default=None, help="a further baseline, retrieval, agent or workers "
                    "plan (prereg/qwen-dev-plan.json, prereg/long-dev-plan.json, prereg/retrieval-*-plan.json, "
                    "prereg/agent-*-plan.json, prereg/workers-*-plan.json, prereg/oracle-*-plan.json) instead of the baselines plan; it runs "
                    "into its own run_dir")
    dr.add_argument("--shrink", action="store_true", help="with --plan: drop the plan's shrink_order models, in order, "
                    "or (shrink_order long_documents) its long-document instances, largest worst case first, until "
                    "the worst case fits (the plan's pre-stated rule); a workers plan drops its critic repair first")
    dr.set_defaults(fn=cmd_dev_run)
    ds = sub.add_parser("dev-score", help="score the single-call baselines run from the cache ($0); writes "
                        "runs/m3-dev/score.json and docs/m3-dev-results.md")
    ds.add_argument("--allow-incomplete", action="store_true", help="score a run whose marker is not completed")
    ds.add_argument("--plan", default=None, help="score a further baseline or retrieval plan's run instead (writes "
                    "score.json, results.md and the git-ignored items.jsonl in its run_dir)")
    ds.set_defaults(fn=cmd_dev_score)
    pb = sub.add_parser("plan-baselines", help="write the further baseline plans: Qwen on the short dev instances "
                        "(prereg/qwen-dev-plan.json) and all three models on the dev instances over 20k tokens "
                        "(prereg/long-dev-plan.json); totals only")
    pb.add_argument("--qwen-fallback", action="store_true", help="write the '-fallback' variants with Qwen's "
                    "pre-stated fallback settings (only after its probe with the primary settings was refused)")
    pb.set_defaults(fn=cmd_plan_baselines)
    sub.add_parser("plan-frontier-probes", help="($0) write prereg/frontier-probe-plan.json: the frontier models' "
                   "pre-stated rules and settings, and one probe entry per model id and settings variant with the "
                   "record path for `utc probe --out`").set_defaults(fn=cmd_plan_frontier_probes)
    sub.add_parser("plan-reasoning-probes", help="($0) write prereg/reasoning-high-probe-plan.json: the "
                   "reasoning-effort comparison's pre-stated rules, listing, route and price table and settings, and "
                   "one probe entry per eligible cheap model and effort variant with the record path for "
                   "`utc probe --out`").set_defaults(fn=cmd_plan_reasoning_probes)
    sub.add_parser("plan-reasoning-representative", help="($0) write the reasoning-effort representative-tariff "
                   "plans prereg/reasoning-high-rep-<glm|deepseek|qwen>-<short|long>-plan.json: each cheap model that "
                   "passed its probe, at the effort its probe records give, max_tokens 32768, on its length group's "
                   "instance closest to the median size, in its committed condition"
                   ).set_defaults(fn=cmd_plan_reasoning_representative)
    sub.add_parser("plan-reasoning-subset", help="($0) write the reasoning-effort subset plans "
                   "prereg/reasoning-high-<glm|deepseek|qwen>-<short|long>-plan.json: the representative runs' "
                   "measured cost sizes N, long documents first, each plan holds the first N instances of its length "
                   "group's population and its sized $; totals only").set_defaults(fn=cmd_plan_reasoning_subset)
    sub.add_parser("plan-frontier-representative", help="($0) write the representative-tariff plans "
                   "prereg/frontier-rep-<bm25|oracle>-<gpt|gemini>-plan.json: each frontier model that passed its "
                   "probe, at the settings its probe records give, on the short and the long instance closest to "
                   "their population's median size; the value-pages plans are the oracle diagnostic (uses the answer "
                   "key; not a system)").set_defaults(fn=cmd_plan_frontier_representative)
    sub.add_parser("plan-frontier-subset", help="($0) write the subset plans prereg/frontier-<bm25|oracle>-<gpt|gemini>"
                   "-plan.json: the representative runs' measured cost sizes N, the shrink order chooses the cells, "
                   "each plan holds the first N instances of the populations and its sized $; totals only"
                   ).set_defaults(fn=cmd_plan_frontier_subset)
    sub.add_parser("plan-m4", help="write prereg/m4-dev-plan.json (repair loop + B2-n on GLM, worst cases, R_max/n/tau "
                   "rules)").set_defaults(fn=cmd_plan_m4)
    for name, fn, what in (("m4-loop-run", cmd_m4_loop_run, "the repair loop (GLM, V0-V2 feedback)"),
                           ("m4-b2n-run", cmd_m4_b2n_run, "B2-n on GLM (n from `utc m4-derive-n`)")):
        r = sub.add_parser(name, help=f"run {what} from prereg/m4-dev-plan.json once (needs UTC_ALLOW_PAID=1; exit 2 = "
                           "refused)")
        r.add_argument("--resume", action="store_true", help="finish a started run (same commit and plan); done calls replay at $0")
        r.add_argument("--workers", type=int, default=4)
        r.set_defaults(fn=fn)
    sub.add_parser("m4-derive-n", help="($0) R_max and B2-n's n by the plan's rules; writes runs/m4-dev/derivation.json "
                   "(exit 1 if n is over the plan's maximum)").set_defaults(fn=cmd_m4_derive_n)
    sub.add_parser("m4-dev-score", help="($0) score loop, B2-n and the full system from the cache; writes "
                   "runs/m4-dev/score.json and docs/m4-dev-results.md").set_defaults(fn=cmd_m4_dev_score)
    sub.add_parser("m4-traces", help="($0) static HTML traces (repair that fixed an error, correct abstain, fake "
                   "escalation) in runs/m4-dev/traces/; tune utilities only while the dev-holdout lock is on"
                   ).set_defaults(fn=cmd_m4_traces)
    sub.add_parser("gtp-e5-dry-run", help="($0) build the GT-P perturbed-document set (baselines plan documents, value "
                   "op + rotated format op per instance) and print totals by op and validator outcome; blobs and the item "
                   "manifest stay git-ignored").set_defaults(fn=cmd_gtp_e5_dry_run)
    sub.add_parser("error-breakdown", help="($0) reason codes, verifier layers, model and config of every wrong final "
                   "output of the existing dev runs, and why V2 and V4 missed the ones they missed; writes "
                   "runs/dev-diagnosis/error-breakdown.json and verifier-misses.json (IDs, codes, counts; tune items "
                   "listed, holdout counted) and the git-ignored saved-output index `utc inspect output` reads"
                   ).set_defaults(fn=cmd_error_breakdown)
    sub.add_parser("dev-baselines", help="($0) every model's retry baseline on dev by document length (up to / over "
                   "20k tokens, all), with two- and three-family cross-model agreement and both verifier scores; writes "
                   "runs/dev-baselines/summary.json (aggregates; runs not yet made are 'not run')"
                   ).set_defaults(fn=cmd_dev_baselines)
    sub.add_parser("dev-reports", help="($0) docs/dev-error-breakdown.md and docs/dev-baselines.md from the committed "
                   "result files, merging runs/dev-diagnosis/model-read-causes.json (labelled model-read) if present"
                   ).set_defaults(fn=cmd_dev_reports)
    s = sub.add_parser("retrieval-recall", help="($0) recall of the answer key's schedule pages in the top k = 3, 5, "
                       "10 pages of the BM25 page index, on every dev GT-R instance; writes "
                       "runs/dev-retrieval/recall.json (totals by document length; holdout as totals only)")
    s.add_argument("--out", type=Path, default=None,
                   help="write the totals here instead (default: the committed runs/dev-retrieval/recall.json)")
    s.set_defaults(fn=cmd_retrieval_recall)
    sub.add_parser("plan-retrieval", help="($0) write the retrieval plans prereg/retrieval-k{3,5,10}-plan.json: GLM's "
                   "retry baseline on the top k pages, long tune dev instances (run each with `utc dev-run --plan`)"
                   ).set_defaults(fn=cmd_plan_retrieval)
    sub.add_parser("plan-retrieval-default", help="($0, after the three k runs are scored) pick the default k by the "
                   "plans' rule and write prereg/retrieval-default-plan.json (every dev instance, GLM and DeepSeek; "
                   "the fallback plan too when the default k is 10)").set_defaults(fn=cmd_plan_retrieval_default)
    sub.add_parser("plan-oracle", help="($0) write the oracle diagnostic's five plan files prereg/oracle-*-plan.json "
                   "and their git-ignored page lists under data/work/oracle-pages/ (the answer key's pages; not a "
                   "system)").set_defaults(fn=cmd_plan_oracle)
    s = sub.add_parser("dev-retrieval-report", help="($0) docs/dev-retrieval.md from the committed recall file, the "
                       "retrieval runs' scores and the whole-document baselines ('not run yet' where a run is missing)")
    s.add_argument("--out", type=Path, default=None,
                   help="write the page here instead (default: the committed docs/dev-retrieval.md)")
    s.set_defaults(fn=cmd_dev_retrieval_report)
    agent_plans = {
        "plan-agent-driver": "($0) write prereg/agent-driver-plan.json: prompt v0 on the first 10 tune dev instances "
                             "with each of GLM, DeepSeek and Qwen (refused if the prompt holds document text)",
        "plan-agent-tune": "($0, after the driver-choice run is scored) pick the driver by the plan's rule and write "
                           "prereg/agent-tune-v0-plan.json: the driver on every tune dev instance",
        "plan-agent-revision": "($0, after the previous version's tune run is scored) write the tune plan of a new "
                               "prompt file prereg/agent-prompt-v<N>.md (refused if it holds document text)",
        "plan-agent-holdout": "($0, after the tune runs) pick the final prompt by the plan's rule and write "
                              "prereg/agent-holdout-plan.json (the holdout, once; totals only)",
        "plan-agent-baseline": "($0, once the holdout run has completed) decide the equal-spend baseline by the "
                               "plan's rule; writes runs/agent-equal-spend/decision.json and, if it says run, "
                               "prereg/agent-equal-spend-plan.json",
        "plan-code-mode-smoke": "($0) write prereg/code-mode-smoke-plan.json: the agent's driver with run_python on "
                                "the first 5 tune dev instances (refused if the prompt holds document text)",
        "plan-code-mode-tune": "($0, after a clean smoke run) write prereg/code-mode-tune-plan.json: run_python on "
                               "every tune dev instance (refused if the prompt changed since the smoke plan)",
        "plan-code-mode-holdout": "($0, after the tune run is scored) write prereg/code-mode-holdout-plan.json: the "
                                  "holdout, once; totals only",
    }
    for name, text in agent_plans.items():
        a = sub.add_parser(name, help=text)
        if name == "plan-agent-revision":
            a.add_argument("--version", type=int, required=True, help="the revision: 1 or 2")
        a.set_defaults(fn=cmd_plan_agent, step=name)
    s = sub.add_parser("dev-agent-report", help="($0) docs/dev-agent.md from the committed agent plans, scores and "
                       "equal-spend decision ('not run yet' where a run is missing)")
    s.add_argument("--out", type=Path, default=None, help="write the page here instead (default: docs/dev-agent.md)")
    s.set_defaults(fn=cmd_dev_agent_report)
    s = sub.add_parser("dev-code-mode-report", help="($0) docs/dev-code-mode.md from the committed Code Mode plans, "
                       "run summaries and scores, the agent's tune scores and the sandbox check ('not run yet' where "
                       "a run is missing)")
    s.add_argument("--out", type=Path, default=None, help="write the page here instead (default: docs/dev-code-mode.md)")
    s.set_defaults(fn=cmd_dev_code_mode_report)
    workers_plans = {
        "plan-workers-tune": "($0) write prereg/workers-tune-plan.json: locator, compiler (B2) and critic on every "
                             "tune dev instance (refused if a worker prompt holds document text); prints its worst "
                             "case, ceiling, holdout reserve and the validator's problems",
        "plan-workers-holdout": "($0, once the tune run has completed) write prereg/workers-holdout-plan.json: the "
                                "tune run's settings on the dev holdout, run once (totals only)",
    }
    for name, text in workers_plans.items():
        a = sub.add_parser(name, help=text)
        a.add_argument("--out", type=Path, default=None, help="write the plan here instead (default: prereg/)")
        a.set_defaults(fn=cmd_plan_workers, step=name)
    s = sub.add_parser("plan-scoped-representative", help="($0) write the scoped arms' representative plans "
                       "prereg/scoped-rep-<typed|fixed|model|control>-plan.json: GLM at reasoning effort high on the "
                       "long and the short representative, each on the pages the existing workers' compiler was given "
                       "(refused if the scoped prompt holds document text); prints worst cases, caps and slices")
    s.add_argument("--out", type=Path, default=None, help="write the plans under this directory instead of the "
                   "project root (same relative paths)")
    s.set_defaults(fn=cmd_plan_scoped_representative)
    s = sub.add_parser("plan-scoped-subset", help="($0, once the representative runs are in) write the scoped arms' "
                       "subset plans prereg/scoped-<arm>-<short|long>-plan.json the sizing rule keeps: each cell sized "
                       "from its representative job's measured $, long cells dropped first, then the short N, with the "
                       "holdout reserve held back; prints the sizing totals, sized $ and slices")
    s.add_argument("--out", type=Path, default=None, help="write the plans under this directory instead of the "
                   "project root (same relative paths)")
    s.set_defaults(fn=cmd_plan_scoped_subset)
    s = sub.add_parser("plan-scoped-holdout", help="($0, once every subset run with a run marker is scored) write "
                       "prereg/scoped-holdout-plan.json: the best new scoped arm, chosen from completed subset runs "
                       "only, run once on the dev holdout instances at the holdout reserve (counts only); prints the "
                       "choice, the runs left out, its worst case and slice")
    s.add_argument("--out", type=Path, default=None, help="write the plan under this directory instead of the "
                   "project root (same relative path)")
    s.set_defaults(fn=cmd_plan_scoped_holdout)
    s = sub.add_parser("plan-spec-representative", help="($0) write prereg/energy-spec-rep-plan.json: one energy "
                       "specification job (GLM at reasoning effort high, whole document) on the effort-high "
                       "comparison's long representative (refused if the spec prompt holds document text); prints its "
                       "worst case, cap, slice and the validator's problems")
    s.add_argument("--out", type=Path, default=None, help="write the plan under this directory instead of the "
                   "project root (same relative path)")
    s.set_defaults(fn=cmd_plan_spec_representative)
    s = sub.add_parser("plan-spec-stage1", help="($0, once the representative run is in) write "
                       "prereg/energy-spec-stage1-plan.json: 8 never-solved and 4 always-solved long tune instances, "
                       "sized from the representative's measured $; prints category and document counts, the sizing "
                       "totals, worst case, cap and slice")
    s.add_argument("--out", type=Path, default=None, help="write the plan under this directory instead of the "
                   "project root (same relative path)")
    s.set_defaults(fn=cmd_plan_spec_stage1)
    s = sub.add_parser("plan-spec-stage2", help="($0, only when the expansion rule on the scored stage-1 run says "
                       "expand) write prereg/energy-spec-stage2-plan.json: the long tune instances not in stage 1, "
                       "sha256(label) order, cut to the largest N that the measured $ of the earlier runs affords "
                       "(at least 10); prints category and document counts, the sizing totals, worst case, cap and "
                       "slice")
    s.add_argument("--out", type=Path, default=None, help="write the plan under this directory instead of the "
                   "project root (same relative path)")
    s.set_defaults(fn=cmd_plan_spec_stage2)
    s = sub.add_parser("dev-workers-report", help="($0) docs/dev-workers.md from the committed workers plans and "
                       "scores ('not run yet' where a run is missing)")
    s.add_argument("--out", type=Path, default=None, help="write the page here instead (default: docs/dev-workers.md)")
    s.set_defaults(fn=cmd_dev_workers_report)
    s = sub.add_parser("rate-sheet-counts", help="($0) the rate sheet the critic would read for the first dev tune "
                       "instance's committed single-call output of a run, as counts of lines and sections only")
    s.add_argument("--run", default="runs/m3-dev", help="a single-call run directory (default: runs/m3-dev)")
    s.add_argument("--model", default="deepseek/deepseek-v4.1-flash")
    s.set_defaults(fn=cmd_rate_sheet_counts)
    s = sub.add_parser("dev-rehearsal", help="($0) the analysis rehearsed on dev tune instances: every arm's "
                       "accuracy, cost and risk-coverage curve, the paired tests and the utility-clustered bootstrap; "
                       "writes runs/dev-rehearsal/summary.json, docs/dev-rehearsal.md and its chart")
    s.add_argument("--out", type=Path, default=None, help="write the three files under this directory instead of the "
                   "project root (same relative paths); the committed copies are left as they are")
    s.set_defaults(fn=cmd_dev_rehearsal)
    s = sub.add_parser("dev-scorecard", help="($0) every arm's first-attempt and final accuracy, error detection, "
                       "false flags, correction, incorrect accepted, coverage and cost by length group, from the "
                       "committed runs; writes runs/dev-scorecard/summary.json and docs/dev-scorecard.md")
    s.add_argument("--out", type=Path, default=None, help="write the two files under this directory instead of the "
                   "project root (same relative paths); the committed copies are left as they are")
    s.set_defaults(fn=cmd_dev_scorecard)
    s = sub.add_parser("dev-oracle-report", help="($0) the oracle diagnostic (the answer key's pages; not a system) "
                       "beside BM25 k = 5 and the whole document, its decision rule and BM25's recall, from the "
                       "committed plans and runs; writes runs/dev-oracle/summary.json and docs/dev-oracle.md")
    s.add_argument("--out", type=Path, default=None, help="write the two files under this directory instead of the "
                   "project root (same relative paths); the committed copies are left as they are")
    s.set_defaults(fn=cmd_dev_oracle_report)
    s = sub.add_parser("dev-frontier-report", help="($0) the frontier models on the retry baseline under BM25 k = 5 "
                       "and the oracle's value pages (the answer key's pages; not a system), beside GLM and DeepSeek "
                       "on the same instances, from the committed plans, probe records and runs; writes "
                       "runs/dev-frontier/summary.json and docs/dev-frontier.md")
    s.add_argument("--out", type=Path, default=None, help="write the two files under this directory instead of the "
                   "project root (same relative paths); the committed copies are left as they are")
    s.set_defaults(fn=cmd_dev_frontier_report)
    s = sub.add_parser("dev-reasoning-report", help="($0) GLM, DeepSeek and Qwen on the retry baseline at reasoning "
                       "effort high against each model's committed setting on the same instances, from the committed "
                       "plans, probe records and runs; writes runs/dev-reasoning/summary.json and "
                       "docs/dev-reasoning.md")
    s.add_argument("--out", type=Path, default=None, help="write the two files under this directory instead of the "
                   "project root (same relative paths); the committed copies are left as they are")
    s.set_defaults(fn=cmd_dev_reasoning_report)
    s = sub.add_parser("dev-long-failures", help="($0) why the long dev tune instances fail: which instances every arm "
                       "misses, by answer-key region, reason code and program component, from the committed runs "
                       "re-scored from the cache; writes runs/dev-long-failures/summary.json and "
                       "docs/dev-long-failures.md")
    s.add_argument("--out", type=Path, default=None, help="write the two files under this directory instead of the "
                   "project root (same relative paths); the committed copies are left as they are")
    s.set_defaults(fn=cmd_dev_long_failures)
    s = sub.add_parser("dev-scoped-report", help="($0) the scoped arms (typed parts, fixed scopes, model-defined "
                       "scopes) and the control on GLM at reasoning effort high against GLM effort high B2 on the "
                       "whole document, paired on the same instances, with errors by component, the best new arm "
                       "and the best arm, from the committed plans and runs; writes runs/dev-scoped/summary.json and "
                       "docs/dev-scoped.md")
    s.add_argument("--out", type=Path, default=None, help="write the two files under this directory instead of the "
                   "project root (same relative paths); the committed copies are left as they are")
    s.set_defaults(fn=cmd_dev_scoped_report)
    s = sub.add_parser("dev-spec-report", help="($0) the energy-spec arm against GLM effort high B2 on the whole "
                       "document and model-defined scopes on the same long instances: feasibility, stages, scorecard, "
                       "accuracy, spec facts, failure location, checks, translation, the expansion rule and money, "
                       "from the committed plans and runs; writes runs/dev-spec/summary.json and docs/dev-spec.md")
    s.add_argument("--out", type=Path, default=None, help="write the two files under this directory instead of the "
                   "project root (same relative paths); the committed copies are left as they are")
    s.set_defaults(fn=cmd_dev_spec_report)
    s = sub.add_parser("target-run", help="run a test-split plan once through its runner; refuses (exit 2) unless "
                       "UTC_ALLOW_TEST=1 and prereg/analysis-plan.md is committed, then refuses any plan or instance "
                       "not on the test split and every check a dev run has (needs UTC_ALLOW_PAID=1 to send)")
    # not required by argparse: the refusal must come first and name each missing condition
    s.add_argument("--plan", type=Path, default=None, help="a plan with \"split\": \"test\" of a kind dev-run "
                   "takes, or a loop plan; read only after both conditions hold")
    s.add_argument("--resume", action="store_true", help="finish a started run (same commit and plan)")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--shrink", action="store_true", help="apply the plan's own shrink order, as dev-run does")
    s.add_argument("--loop-part", default="loop", choices=("loop", "b2n"), help="for a loop plan: which of its two "
                   "runs (loop first)")
    s.set_defaults(fn=cmd_target_run)
    s = sub.add_parser("sandbox-check", help="($0) the Docker sandbox's isolation probes: preflight (refused, exit 2, "
                       "when Docker or the pinned image is missing), then the orphan sweep, then every probe; writes "
                       "runs/code-mode-sandbox/check.json (codes and numbers only); exit 1 if any probe fails")
    s.add_argument("--out", type=Path, default=None, help="write the result here instead")
    s.set_defaults(fn=cmd_sandbox_check)
    sub.add_parser("replay-keys", help="($0) re-derive the cache key of every saved call from its plan and document "
                   "and print the saved and derived keys per record (no IDs or text); tools/replay_check.py counts "
                   "and judges them (exit 1 only on a refusal)").set_defaults(fn=cmd_replay_keys)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
