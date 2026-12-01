"""P0.2 benchmark builder: every working record -> one reason-coded row (GT-R, GT-R-unknown, or
excluded), plus yield and complexity mix. Deterministic; no model decides anything here.

Exclusion reasons are assigned in this order (the first that applies wins):
fetch_failed, parse_failed, no_text, token_cap, lossy, malformed, non_padable, collision,
alignment, structural_misalignment, not_runnable.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from tariff_compiler import paths
from tariff_compiler.bench import gtr
from tariff_compiler.bench import lexicon as lx
from tariff_compiler.data.extract import TOKEN_CAP, Doc
from tariff_compiler.engine.canon import NotScorable, canonicalize, program_hash

INSTANCES = paths.BENCH / "instances.jsonl"
YIELD = paths.BENCH / "yield.json"


def schedule_code(name: str) -> str:
    """Deterministic descriptor token: the whitespace/case-normalized URDB ``name``."""
    return re.sub(r"\s+", " ", name or "").strip().lower()


def descriptor(r: dict[str, Any]) -> tuple[Any, ...]:
    return (r.get("eiaid"), r.get("sector"), schedule_code(r.get("name", "")), r.get("phasewiring") or "", r.get("voltagecategory") or "")


def complexity(canon: dict[str, Any]) -> str:
    if canon["demand_tou"] or canon["demand_flat"]:
        if any(rate for part in (canon["demand_tou"], canon["demand_flat"]) if part for t in part["tiers"] for _, rate in t):
            return "demand"
    e = canon["energy"]
    if not e:
        return "flat"
    used = {p for mat in (e["weekday"], e["weekend"]) for row in mat for p in row}
    tiered = any(len({rate for _, rate in e["tiers"][p]}) > 1 for p in used)
    tou = len({tuple(e["tiers"][p]) for p in used}) > 1
    return {(False, False): "flat", (True, False): "TOU", (False, True): "tiered", (True, True): "TOU+tiers"}[(tou, tiered)]


@dataclass
class Row:
    label: str
    url: str
    doc_sha256: str | None
    eiaid: Any
    utility: str
    sector: str
    name: str
    status: str  # gtr | gtr_unknown | excluded
    reason: str = ""
    detail: list[str] = field(default_factory=list)
    complexity: str = ""
    program_hash: str = ""
    strict_ok: bool = False
    region_ambiguous: bool = False
    gtr_plus: bool = False
    presence: str = ""
    n_pages: int = 0
    approx_tokens: int = 0


def evaluate(r: dict[str, Any], doc: Doc | None, fetch_row: dict[str, Any] | None) -> Row:
    """Decide one record against its document (collisions and runnability are checked later)."""
    row = Row(label=r["label"], url=r.get("source", ""), doc_sha256=(fetch_row or {}).get("sha256"), eiaid=r.get("eiaid"),
              utility=r.get("utility", ""), sector=r.get("sector", ""), name=r.get("name", ""), status="excluded")
    if not row.doc_sha256 or doc is None:
        row.reason, row.detail = "fetch_failed", [str((fetch_row or {}).get("error", "not_fetched"))]
        return row
    if doc.error:
        row.reason, row.detail = "parse_failed", [doc.error]
        return row
    row.n_pages, row.approx_tokens = len(doc.pages), doc.approx_tokens
    if sum(len(p.strip()) for p in doc.pages) < 200:
        row.reason = "no_text"
        return row
    if doc.approx_tokens > TOKEN_CAP:
        row.reason = "token_cap"
        return row
    try:
        canon = canonicalize(r)
    except NotScorable as e:
        row.reason, row.detail = e.reason, [str(e)]
        return row
    row.complexity, row.program_hash = complexity(canon), program_hash(canon)
    m = gtr.match(r, doc.pages)
    row.strict_ok, row.region_ambiguous, row.gtr_plus = m.strict_ok, m.region_ambiguous, m.gtr_plus
    if not m.ok:
        row.reason, row.detail = "alignment", m.failures
        return row
    status, notes = gtr.presence(r, doc.pages, m.region)
    row.presence, row.detail = status, notes
    if status == "absent":
        row.reason = "structural_misalignment"
        return row
    row.status = "gtr" if status == "present" else "gtr_unknown"
    return row


_STATUS_RANK = {"gtr": 0, "gtr_unknown": 1, "excluded": 2}


def apply_collisions(rows: list[Row], records: dict[str, dict[str, Any]]) -> None:
    """Same doc + same descriptor: identical programs collapse to one instance (the best status, then the
    lowest label, is kept); different programs all exclude."""
    groups: dict[tuple[Any, ...], list[Row]] = defaultdict(list)
    for row in rows:
        if row.doc_sha256:
            groups[(row.doc_sha256, *descriptor(records[row.label]))].append(row)
    for members in groups.values():
        if len(members) < 2:
            continue
        hashes = {m.program_hash or f"unscorable:{m.label}" for m in members}
        if len(hashes) > 1:
            for m in members:
                if m.status != "excluded" or m.reason in ("alignment", "structural_misalignment"):
                    m.status, m.reason, m.detail = "excluded", "collision", [f"{len(members)} records, {len(hashes)} programs"]
        else:
            keep = min(members, key=lambda m: (_STATUS_RANK[m.status], m.label))
            for m in members:
                if m is not keep and m.status != "excluded":
                    m.status, m.reason, m.detail = "excluded", "duplicate", [f"same program as {keep.label}"]


def yields(rows: list[Row]) -> dict[str, Any]:
    def summary(sel: list[Row]) -> dict[str, Any]:
        return {"instances": len(sel), "docs": len({r.doc_sha256 for r in sel}), "utilities": len({r.eiaid for r in sel}),
                "complexity": dict(Counter(r.complexity for r in sel).most_common())}

    gt = [r for r in rows if r.status == "gtr"]
    unk = [r for r in rows if r.status == "gtr_unknown"]
    strict = [r for r in gt if r.strict_ok]
    checked = [r for r in rows if r.presence]  # passed alignment, so presence was checked (before collisions)
    known = [r for r in checked if r.presence in ("present", "absent")]
    plus = [r for r in rows if r.status == "excluded" and r.reason == "alignment" and r.gtr_plus]
    return {
        "filter_version": lx.FILTER_VERSION,
        "records": len(rows),
        "gtr_role_based": summary(gt),
        "gtr_strict_sensitivity": summary(strict),
        "gtr_unknown": summary(unk),
        "gtr_plus_upper_bound_additional": summary(plus),
        "presence_checked": len(checked),
        "presence_rate_known": round(sum(r.presence == "present" for r in known) / len(known), 4) if known else None,
        "presence_unknown_rate": round(sum(r.presence == "unknown" for r in checked) / len(checked), 4) if checked else None,
        "region_ambiguous_in_gtr": sum(r.region_ambiguous for r in gt),
        "exclusions": dict(Counter(r.reason for r in rows if r.status == "excluded").most_common()),
    }


def build(records: list[dict[str, Any]], fetch_rows: dict[str, dict[str, Any]], load_doc, workers: int = 8,
          runnable=None) -> tuple[list[Row], dict[str, Any]]:
    """``load_doc(sha, kind) -> Doc``; ``runnable(canon_record) -> str | None`` (error) is optional."""
    by_label = {r["label"]: r for r in records}
    docs: dict[str, Doc] = {}
    shas = {(f["sha256"], f.get("kind", "other")) for f in fetch_rows.values() if f.get("sha256")}
    with ThreadPoolExecutor(workers) as ex:
        for (sha, _), d in zip(shas, ex.map(lambda sk: load_doc(*sk), shas), strict=True):
            docs[sha] = d
    rows = []
    for r in records:
        fr = fetch_rows.get(r.get("source", ""))
        rows.append(evaluate(r, docs.get((fr or {}).get("sha256", "")), fr))
    apply_collisions(rows, by_label)
    if runnable:
        for row in rows:
            if row.status != "excluded":
                err = runnable(by_label[row.label])
                if err:
                    row.status, row.reason, row.detail = "excluded", "not_runnable", [err]
    return rows, yields(rows)


def write(rows: list[Row], summary: dict[str, Any], instances: Path = INSTANCES, yield_path: Path = YIELD) -> None:
    instances.parent.mkdir(parents=True, exist_ok=True)
    with open(instances, "w") as f:
        for r in sorted(rows, key=lambda r: r.label):
            f.write(json.dumps(asdict(r), sort_keys=True) + "\n")
    yield_path.write_text(json.dumps(summary, indent=2) + "\n")
