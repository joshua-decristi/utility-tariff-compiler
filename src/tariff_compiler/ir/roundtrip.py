"""Round-trip test and drop-report agreement (the importer and the lossy detector must agree).

Two legs from one URDB record, both through the one scoring path:
  raw leg: record -> ``canonicalize`` (unit canonicalization + padding) -> PySAM
  IR leg:  record -> ``import_record`` -> IR -> P (``project.to_urdb``) -> ``canonicalize`` -> PySAM
Both legs share canonicalization, so a difference is the importer's or P's.

Outcome codes per record (``roundtrip``):
- ``identical``: the two canonical programs are equal (so every bill is equal), and, when an engine is given,
  the bills computed separately for each leg agree on every panel profile and probe (``bills_differ`` otherwise);
- ``bills_identical``: the canonical programs differ but every bill agrees (re-encoding);
- ``lossy``: the drop report is not empty (excluded from primary results and counted);
- ``raw_unscorable:<reason>``: the raw leg itself cannot be scored (malformed, non_padable): not an importer failure;
- unexplained failures: ``import_failed:<reason>``, ``import_empty``, ``projection_failed:<reason>``,
  ``ir_unscorable:<reason>``, ``canonical_differs`` (no engine to decide), ``bills_differ``, ``engine_error:<reason>``.

``drop_agreement`` compares the importer's drop report with ``canon.lossy_reasons`` on one record.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from tariff_compiler.engine.canon import NotScorable, canonicalize, lossy_reasons
from tariff_compiler.engine.contract import ProbeContext, build_probes
from tariff_compiler.engine.engine import BillEngine, EngineError, Job
from tariff_compiler.ir.importer import ImportFailed, import_record
from tariff_compiler.ir.project import ProjectionError, canonical

OK = ("identical", "bills_identical")
EXPLAINED = (*OK, "lossy")
BILL_TOL_USD = 1e-6


def panel_jobs(ctx: ProbeContext) -> list[Job]:
    """One job per panel profile, at its applicability scale in every month: the bills a record must run."""
    return [Job(p.path, (s,) * 12) for p, s in zip(ctx.panel, ctx.scale, strict=True)]


def ir_leg(record: dict[str, Any]) -> dict[str, Any]:
    """The GT side of the round trip: importer -> IR -> P -> canonicalize. Raises ``ImportFailed``, ``ProjectionError``
    or ``NotScorable``; a lossy record raises ``NotScorable("lossy")`` (its drop report is not empty)."""
    imp = import_record(record)
    if imp.dropped:
        raise NotScorable("lossy", ",".join(imp.dropped))
    if imp.program is None:
        raise ImportFailed("empty")
    return canonical(imp.program)


def roundtrip(record: dict[str, Any], engine: BillEngine | None = None, ctx: ProbeContext | None = None) -> str:
    try:
        raw = canonicalize(record)
    except NotScorable as e:
        return "lossy" if e.reason == "lossy" else f"raw_unscorable:{e.reason}"
    try:
        imp = import_record(record)
    except ImportFailed as e:
        return f"import_failed:{e.reason}"
    if imp.dropped:
        return "lossy"  # the raw leg canonicalized, so this is also a drop-report disagreement
    if imp.program is None:
        return "import_empty"
    try:
        leg = canonical(imp.program)
    except ProjectionError as e:
        return f"projection_failed:{e.reason}"
    except NotScorable as e:
        return f"ir_unscorable:{e.reason}"
    same = leg == raw
    if engine is None or ctx is None:
        return "identical" if same else "canonical_differs"
    probes, _ = build_probes(ctx, [raw, leg], [raw])
    jobs = panel_jobs(ctx) + [j for p in probes for j in (p.plus, p.minus)]
    try:
        a, b = engine.bills(raw, jobs), engine.bills(leg, jobs)
    except EngineError as e:
        return f"engine_error:{e.reason}"
    if float(np.abs(a - b).max()) > BILL_TOL_USD:
        return "bills_differ"
    return "identical" if same else "bills_identical"


def drop_agreement(record: dict[str, Any]) -> tuple[bool, list[str], list[str]]:
    """(agree, importer drop report, benchmark-build lossy detector) for one record; a malformed record still has a
    report."""
    try:
        dropped = import_record(record).dropped
    except ImportFailed as e:
        dropped = e.dropped
    detector = lossy_reasons(record)
    return dropped == detector, dropped, detector
