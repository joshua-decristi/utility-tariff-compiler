"""Command line entry point: ``uv run utc <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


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
    from tariff_compiler.pipeline import plan_spike

    print(json.dumps(plan_spike(amend=args.amend), indent=2))


def cmd_spike_run(args: argparse.Namespace) -> None:
    from tariff_compiler.runs.preflight import RunRefused
    from tariff_compiler.spike.wiring import spike_run

    try:
        out = spike_run(resume=args.resume, workers=args.workers)
    except RunRefused as e:
        print(json.dumps({"refused": e.reason, "detail": e.detail}, default=str), file=sys.stderr)
        sys.exit(2)
    print(json.dumps({k: v for k, v in out.items() if k != "failed_calls"} | {"failed_calls": len(out["failed_calls"])}, indent=2))
    if not out["complete"]:
        sys.exit(1)


def cmd_spike_score(args: argparse.Namespace) -> None:
    from tariff_compiler.runs.preflight import RunRefused
    from tariff_compiler.spike.wiring import SCORE, spike_score

    try:
        spike_score(allow_incomplete=args.allow_incomplete)
    except RunRefused as e:
        print(json.dumps({"refused": e.reason, "detail": e.detail}, default=str), file=sys.stderr)
        sys.exit(2)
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
    from tariff_compiler.llm.ledger import Ledger

    led = Ledger(paths.LEDGER_DB)
    if args.action == "set-budget":
        led.set_budget(args.experiment, args.usd)
    elif args.action == "reconcile":
        led.reconcile_errored(args.reservation_id, args.usd, args.note)
    elif args.action == "clear-stop":
        led.clear_stop(args.note)
    t = led.totals()
    out = {"ledger": str(paths.LEDGER_DB.relative_to(paths.ROOT)), "soft_cap_usd": t.soft_cap_usd,
           "committed_usd": round(t.committed_usd, 6), "held_usd": round(t.held_usd, 6),
           "headroom_usd": round(t.headroom_usd, 6), "sub_budgets": {
               e: {"cap_usd": cap, "committed_usd": round(led.totals(e).committed_usd, 6), "held_usd": round(led.totals(e).held_usd, 6)}
               for e, cap in led.budgets().items()},
           "by_model": led.by_model(), "paid_stop": led.stop_reason(), "open_reservations": led.open_reservations(),
           "legacy_opencode": _legacy_ledger(paths.LEGACY_OPENCODE_LEDGER_DB)}
    print(json.dumps(out, indent=2))


def _legacy_ledger(path: Path) -> dict[str, object] | None:
    """M1's OpenCode ledger, kept as it was and reported separately (read-only)."""
    import sqlite3

    if not path.exists():
        return None
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        n, charged = con.execute("SELECT COUNT(*), COALESCE(SUM(charged_usd), 0) FROM calls").fetchone()
    finally:
        con.close()
    return {"path": path.name, "calls": n, "charged_usd": charged}


def cmd_probe(args: argparse.Namespace) -> None:
    from tariff_compiler.llm import client
    from tariff_compiler.llm.probe import probe
    from tariff_compiler.pipeline import SPIKE_PLAN

    settings = [p for p in json.loads(SPIKE_PLAN.read_text())["probes"] if p["model"] == args.model]
    if not settings:
        print(json.dumps({"model": args.model, "ok": False, "problems": ["not_in_plan_probes"]}))
        sys.exit(1)
    out = probe(client.default_client(), args.model, reasoning=settings[0]["reasoning"],
                max_tokens=settings[0]["max_tokens"], experiment=args.experiment)
    print(json.dumps(out, indent=2))
    if not out["ok"]:
        sys.exit(1)


def _refusable(fn):  # a refusal prints its reason code and exits 2
    def wrapped(args: argparse.Namespace) -> None:
        from tariff_compiler.runs.preflight import RunRefused

        try:
            fn(args)
        except RunRefused as e:
            print(json.dumps({"refused": e.reason, "detail": e.detail}, default=str), file=sys.stderr)
            sys.exit(2)
    return wrapped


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

    out = dev_run(resume=args.resume, workers=args.workers)
    print(json.dumps({k: v for k, v in out.items() if k != "failed_calls"} | {"failed_calls": len(out["failed_calls"])}, indent=2))
    if not out["complete"]:
        sys.exit(1)


@_refusable
def cmd_dev_score(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import DEV_RESULTS, dev_score

    dev_score(allow_incomplete=args.allow_incomplete)
    print(DEV_RESULTS.read_text())


def cmd_plan_m4(args: argparse.Namespace) -> None:
    from tariff_compiler.devrun.commands import plan_m4

    print(json.dumps(plan_m4(), indent=2))


def _run_summary(out: dict) -> None:
    print(json.dumps({k: v for k, v in out.items() if k != "failed_calls"}
                     | ({"failed_calls": len(out["failed_calls"])} if "failed_calls" in out else {}), indent=2))
    if not out["complete"]:
        sys.exit(1)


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
    b = sub.add_parser("build-bench", help="P0.2: GT-R filter, exclusions, yield, split")
    b.add_argument("--freeze-split", action="store_true", help="write bench-v0/split.json (refuses to change a frozen split)")
    b.set_defaults(fn=cmd_build_bench)
    sub.add_parser("split-overlay", help="move preinspected test utilities to dev: split-v0.json -> split.json").set_defaults(
        fn=cmd_split_overlay)
    ps = sub.add_parser("plan-spike", help="write prereg/p05-plan.json (P0.5: 20 stratified dev instances)")
    ps.add_argument("--amend", action="store_true", help="rewrite settings for an amendment logged in prereg/AMENDMENTS.md")
    ps.set_defaults(fn=cmd_plan_spike)
    sr = sub.add_parser("spike-run", help="P0.5: run prereg/p05-plan.json once (needs UTC_ALLOW_PAID=1; exit 2 = refused)")
    sr.add_argument("--resume", action="store_true", help="finish a started run (same commit and plan); done calls replay at $0")
    sr.add_argument("--workers", type=int, default=4)
    sr.set_defaults(fn=cmd_spike_run)
    ss = sub.add_parser("spike-score", help="P0.6: score the spike from the cache ($0); writes runs/p06/score.json")
    ss.add_argument("--allow-incomplete", action="store_true", help="score a run whose marker is not completed")
    ss.set_defaults(fn=cmd_spike_score)
    sub.add_parser("go-no-go", help="write docs/phase0-go-no-go.md from the committed artifacts").set_defaults(fn=cmd_go_no_go)
    sub.add_parser("count-books", help="P0.3: count tariff books and GT-L candidates").set_defaults(fn=cmd_count_books)
    s = sub.add_parser("sensitivity", help="P0.4: label sensitivity test + compute gate (exit 1 on fail)")
    s.add_argument("--split", default="dev")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--budget-hours", type=float, default=8.0, help="compute-gate wall-clock budget (one night)")
    s.add_argument("--out", type=Path, default=None, help="summary path (default: the committed bench-v0/sensitivity.json)")
    s.set_defaults(fn=cmd_sensitivity)
    led = sub.add_parser("ledger", help="show spend ledger; set sub-budgets; reconcile errored calls")
    led.add_argument("action", nargs="?", default="show", choices=["show", "set-budget", "reconcile", "clear-stop"])
    led.add_argument("--experiment")
    led.add_argument("--reservation-id")
    led.add_argument("--usd", type=float)
    led.add_argument("--note", default="")
    led.set_defaults(fn=cmd_ledger)
    ins = sub.add_parser("inspect", help="show ONE dev document or URDB record (refuses non-dev; logged)")
    ins.add_argument("kind", choices=["doc", "record"])
    ins.add_argument("id", help="document sha256 or URDB label")
    ins.add_argument("--page", type=int, default=None, help="1-based page (doc only)")
    ins.set_defaults(fn=cmd_inspect)
    sub.add_parser("inspect-audit", help="sweep every non-dev item through the inspect refusal path (counts only)"
                   ).set_defaults(fn=cmd_inspect_audit)
    pr = sub.add_parser("probe", help="one small paid call verifying route, usage and cost with the plan's probe settings "
                        "(needs UTC_ALLOW_PAID=1)")
    pr.add_argument("--model", required=True)
    pr.add_argument("--experiment", default="spike")
    pr.set_defaults(fn=cmd_probe)
    ir = sub.add_parser("ir-schema", help="print the RateProgram IR v0 JSON Schema (--write: docs/ir/rate-program-v0.schema.json)")
    ir.add_argument("--write", action="store_true")
    ir.set_defaults(fn=cmd_ir_schema)
    sub.add_parser("roundtrip", help="M3: importer round trip (dev GT-R bills; all working records canonical) and "
                   "drop-report agreement; writes runs/m3/roundtrip.json (exit 1 on any unexplained failure)"
                   ).set_defaults(fn=cmd_roundtrip)
    ea = sub.add_parser("eia861", help="build the V5 EIA-861 price table (data/work/eia861_prices.json); counts only")
    ea.add_argument("--download", action="store_true", help="re-download the public EIA-861 2025 zip")
    ea.set_defaults(fn=cmd_eia861)
    sub.add_parser("plan-dev-run", help="write prereg/m3-dev-plan.json (B1/B2, both models, dev GT-R <= 20k tokens)"
                   ).set_defaults(fn=cmd_plan_dev_run)
    dr = sub.add_parser("dev-run", help="M3: run prereg/m3-dev-plan.json once (needs UTC_ALLOW_PAID=1; exit 2 = refused)")
    dr.add_argument("--resume", action="store_true", help="finish a started run (same commit and plan); done calls replay at $0")
    dr.add_argument("--workers", type=int, default=4)
    dr.set_defaults(fn=cmd_dev_run)
    ds = sub.add_parser("dev-score", help="M3: score the dev run from the cache ($0); writes runs/m3-dev/score.json and "
                        "docs/m3-dev-results.md")
    ds.add_argument("--allow-incomplete", action="store_true", help="score a run whose marker is not completed")
    ds.set_defaults(fn=cmd_dev_score)
    sub.add_parser("plan-m4", help="write prereg/m4-dev-plan.json (repair loop + B2-n on GLM, worst cases, R_max/n/tau "
                   "rules)").set_defaults(fn=cmd_plan_m4)
    for name, fn, what in (("m4-loop-run", cmd_m4_loop_run, "the repair loop (H1 config, GLM)"),
                           ("m4-b2n-run", cmd_m4_b2n_run, "B2-n on GLM (n from `utc m4-derive-n`)")):
        r = sub.add_parser(name, help=f"M4: run {what} from prereg/m4-dev-plan.json once (needs UTC_ALLOW_PAID=1; exit 2 = "
                           "refused)")
        r.add_argument("--resume", action="store_true", help="finish a started run (same commit and plan); done calls replay at $0")
        r.add_argument("--workers", type=int, default=4)
        r.set_defaults(fn=fn)
    sub.add_parser("m4-derive-n", help="M4 ($0): R_max and B2-n's n by the plan's rules; writes runs/m4-dev/derivation.json "
                   "(exit 1 if n is over the plan's maximum)").set_defaults(fn=cmd_m4_derive_n)
    sub.add_parser("m4-dev-score", help="M4 ($0): score loop, B2-n and the full system from the cache; writes "
                   "runs/m4-dev/score.json and docs/m4-dev-results.md").set_defaults(fn=cmd_m4_dev_score)
    sub.add_parser("m4-traces", help="M4 ($0): static HTML traces (repair that fixed an error, correct abstain, fake "
                   "escalation) in runs/m4-dev/traces/; tune utilities only while the dev-holdout lock is on"
                   ).set_defaults(fn=cmd_m4_traces)
    sub.add_parser("gtp-e5-dry-run", help="M5 ($0): build the E5 GT-P set (M3 plan documents, value op + rotated format "
                   "op per instance) and print totals by op and validator outcome; blobs and the item manifest stay "
                   "git-ignored").set_defaults(fn=cmd_gtp_e5_dry_run)
    sub.add_parser("replay-keys", help="C0 ($0): re-derive the cache key of every saved call from its plan and document "
                   "and print the saved and derived keys per record (no IDs or text); tools/replay_check.py counts "
                   "and judges them (exit 1 only on a refusal)").set_defaults(fn=cmd_replay_keys)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
