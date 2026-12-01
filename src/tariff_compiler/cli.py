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
    t = led.totals()
    print(json.dumps({"soft_cap_usd": t.soft_cap_usd, "committed_usd": round(t.committed_usd, 6), "held_usd": round(t.held_usd, 6),
                      "headroom_usd": round(t.headroom_usd, 6), "open_reservations": led.open_reservations()}, indent=2))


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
    sub.add_parser("count-books", help="P0.3: count tariff books and GT-L candidates").set_defaults(fn=cmd_count_books)
    s = sub.add_parser("sensitivity", help="P0.4: label sensitivity test + compute gate (exit 1 on fail)")
    s.add_argument("--split", default="dev")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--budget-hours", type=float, default=8.0, help="compute-gate wall-clock budget (one night)")
    s.add_argument("--out", type=Path, default=None, help="summary path (default: the committed bench-v0/sensitivity.json)")
    s.set_defaults(fn=cmd_sensitivity)
    led = sub.add_parser("ledger", help="show spend ledger; set sub-budgets; reconcile errored calls")
    led.add_argument("action", nargs="?", default="show", choices=["show", "set-budget", "reconcile"])
    led.add_argument("--experiment")
    led.add_argument("--reservation-id")
    led.add_argument("--usd", type=float)
    led.add_argument("--note", default="")
    led.set_defaults(fn=cmd_ledger)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
