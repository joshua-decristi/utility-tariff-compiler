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

    print(json.dumps(plan_spike(), indent=2))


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

    out = probe(client.default_client(), args.model, experiment=args.experiment)
    print(json.dumps(out, indent=2))
    if not out["ok"]:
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
    sub.add_parser("plan-spike", help="write prereg/p05-plan.json (P0.5: 20 stratified dev instances)").set_defaults(
        fn=cmd_plan_spike)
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
    pr = sub.add_parser("probe", help="one small paid call verifying route, usage and cost (needs UTC_ALLOW_PAID=1)")
    pr.add_argument("--model", required=True)
    pr.add_argument("--experiment", default="spike")
    pr.set_defaults(fn=cmd_probe)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
