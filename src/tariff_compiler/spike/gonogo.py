"""Phase 0 go/no-go table (spec §19.2, hillclimb v6 §6), regenerated from committed artifacts by ``utc go-no-go``.

Every §19.2 row gets a value, a Wilson 95% interval where the value is a proportion, the column it falls in
(Go / Pivot / Stop) and a status: **measured**, **proxy** (hillclimb §2.3: two model families, not three) or
**not measured** (the artifact does not exist yet). Yield is reported in documents, split into live-fetched and
Wayback-recovered, because the owner has not decided whether Wayback documents count.

Decision rule while unattended (hillclimb §6): continue unless a row is in its Stop column. The decision is the
owner's. Inputs are aggregates only: the yield/sensitivity artifacts, counts computed in batch from the instance
table and docs manifest, and ``runs/p06/score.json``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from tariff_compiler.bench.plan import DEEPSEEK, GLM
from tariff_compiler.spike import stats

MEASURED, PROXY, NOT_MEASURED = "measured", "proxy", "not measured"


def bench_counts(instances: Iterable[dict[str, Any]], docs_manifest: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Batch counts (R1: numbers only): GT-R documents by fetch source, GT-R+ documents, presence counts."""
    source_of: dict[str, set[str]] = {}
    for row in docs_manifest:
        if row.get("sha256"):
            source_of.setdefault(row["sha256"], set()).add(row.get("source") or "live")
    gtr_docs, plus_docs = set(), set()
    presence: dict[str, int] = {"present": 0, "absent": 0, "unknown": 0}
    for r in instances:
        if r.get("presence") in presence:
            presence[r["presence"]] += 1
        if r["status"] == "gtr" and r.get("doc_sha256"):
            gtr_docs.add(r["doc_sha256"])
        if r["status"] == "excluded" and r.get("reason") == "alignment" and r.get("gtr_plus") and r.get("doc_sha256"):
            plus_docs.add(r["doc_sha256"])

    def split(docs: set[str]) -> dict[str, int]:
        live = sum(1 for d in docs if "live" in source_of.get(d, {"live"}))
        return {"docs": len(docs), "live": live, "wayback": len(docs) - live}

    return {"gtr": split(gtr_docs), "gtr_with_plus": split(gtr_docs | plus_docs), "presence": presence}


def _col_yield(docs: int, with_plus: int) -> str:
    if docs >= 120:
        return "Go"
    if docs >= 60 or with_plus >= 60:
        return "Pivot"
    return "Stop"


def _ci(r: dict[str, Any] | None) -> str:
    if not r or r.get("wilson95") is None:
        return "n/a"
    lo, hi = r["wilson95"]
    return f"{100 * lo:.1f}–{100 * hi:.1f}%"


def _pct(r: dict[str, Any] | None) -> str:
    return "n/a" if not r or r.get("rate") is None else f"{100 * r['rate']:.1f}% ({r['k']}/{r['n']})"


def rows(*, yield_json: dict[str, Any], counts: dict[str, Any], sens_v0: dict[str, Any] | None,
         sens_dev: dict[str, Any] | None, score: dict[str, Any] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    g, gp = counts["gtr"], counts["gtr_with_plus"]
    out.append({"signal": "GT-R yield, all documents (role-based, after exclusions)",
                "value": f"{g['docs']} docs ({g['live']} live, {g['wayback']} Wayback); with GT-R+ {gp['docs']}; "
                         f"{yield_json['gtr_role_based']['instances']} instances, mix {yield_json['gtr_role_based']['complexity']}",
                "ci": "n/a (count)", "column": _col_yield(g["docs"], gp["docs"]), "status": MEASURED})
    out.append({"signal": "GT-R yield, live-fetched documents only (if Wayback does not count)",
                "value": f"{g['live']} docs; with GT-R+ {gp['live']}", "ci": "n/a (count)",
                "column": _col_yield(g["live"], gp["live"]), "status": MEASURED})

    gate = (sens_v0 or {}).get("compute_gate") or {}
    if gate:
        out.append({"signal": "Compute gate (Target scoring fits ~1 night)",
                    "value": f"{gate.get('projected_wall_hours')} wall-h / {gate.get('projected_cpu_hours')} CPU-h projected "
                             f"(budget {gate.get('budget_hours')} h)" + _spike_cpu(score),
                    "ci": "n/a", "column": "Go" if gate.get("fits_one_night") else "Pivot", "status": MEASURED})
    else:
        out.append({"signal": "Compute gate", "value": "no sensitivity artifact", "ci": "n/a", "column": "—",
                    "status": NOT_MEASURED})

    pr = counts["presence"]
    known = pr["present"] + pr["absent"]
    pres = stats.rate(pr["present"], known)
    unk = stats.rate(pr["unknown"], known + pr["unknown"])
    p = pres["rate"] or 0.0
    out.append({"signal": "Presence (known cases; unknown rate reported)",
                "value": f"{_pct(pres)}; unknown {_pct(unk)}", "ci": _ci(pres),
                "column": "Go" if p >= 0.85 else "Pivot" if p >= 0.70 else "Stop", "status": MEASURED})

    if score is None:
        for sig in ("Headroom (cheap correct@full-coverage)", "Verifier signal (V2 or V4 vs errors)", "Closed-book recall"):
            out.append({"signal": sig, "value": "spike not scored yet", "ci": "n/a", "column": "—", "status": NOT_MEASURED})
    else:
        cc = score["correct_at_full_coverage"]
        g0, d0 = cc.get(f"{GLM}|open_book|s0"), cc.get(f"{DEEPSEEK}|open_book|s0")
        best = max((r for r in (g0, d0) if r and r.get("rate") is not None), key=lambda r: r["rate"], default=None)
        b = best["rate"] if best else None
        out.append({"signal": "Headroom (cheap correct@full-coverage; spike single-shot prompt, sample 0)",
                    "value": f"GLM {_pct(g0)}; DeepSeek {_pct(d0)}; row uses the higher", "ci": _ci(best),
                    "column": "—" if b is None else "Go" if b <= 0.85 else "Pivot",
                    "status": MEASURED if b is not None else NOT_MEASURED})
        v2, v4, px = score["v2"], score["v4_two_family"], score["v4_same_model_proxy"]
        signal = v2["above_chance"] or v4["above_chance"]
        measurable = v2["auroc"] is not None or v4["auroc"] is not None
        out.append({"signal": "Verifier signal (V2 or V4 vs errors)",
                    "value": f"V2 AUROC {v2['auroc']} ({v2['items']} replies, {v2['errors']} errors); two-family V4 AUROC "
                             f"{v4['auroc']} ({v4['items']} replies); same-model proxy V4 AUROC {px['auroc']} (not used "
                             f"for the row); V5 not built",
                    "ci": f"V2 flagged error rate {_ci(v2['error_rate_flagged'])} vs unflagged {_ci(v2['error_rate_not_flagged'])}",
                    # Stop needs "no signal from V2, V4 or V5": V5 is not measured, so the row cannot reach Stop.
                    "column": "—" if not measurable else "Go" if signal else "Pivot (Stop needs V5, not measured)",
                    "status": PROXY if measurable else NOT_MEASURED})
        cb = score["closed_book_recall"]
        r = cb.get("rate")
        partial = cb.get("parsed_not_canonicalizable")
        out.append({"signal": "Closed-book recall (GLM, scored constants in the right field)",
                    "value": _pct(cb) + (f"; {partial} of {cb['replies']} replies did not canonicalize and were scored on "
                                         f"fixed/minimum charges only" if partial else ""),
                    "ci": _ci(cb), "column": "—" if r is None else "Go" if r < 0.20 else "Pivot" if r <= 0.50 else "Stop",
                    "status": MEASURED if r is not None else NOT_MEASURED})

    for name, s in (("split-v0 dev (pinned bench-v0/sensitivity.json)", sens_v0), ("overlaid dev (split.json, one re-run)", sens_dev)):
        if s is None:
            out.append({"signal": f"Label sensitivity test, {name}", "value": "not run", "ci": "n/a", "column": "—",
                        "status": NOT_MEASURED})
            continue
        mat = stats.rate(s["material_labeled_incorrect"], s["material_mutants"])
        out.append({"signal": f"Label sensitivity test, {name}",
                    "value": f"{s['records']} records; material mutants incorrect {_pct(mat)} (≥95%); identity correct "
                             f"{100 * (s['identity_correct_rate'] or 0):.1f}% of {s['identity_encodings']} (100%)",
                    "ci": _ci(mat), "column": "Go" if s["passed"] else "Stop", "status": MEASURED})
    return out


def _spike_cpu(score: dict[str, Any] | None) -> str:
    g = (score or {}).get("cpu_projection") or {}
    if g.get("projected_wall_hours") is None:
        return ""
    return f"; from spike scoring: {g['projected_wall_hours']} wall-h"


def render(table: list[dict[str, Any]], *, sources: dict[str, str | None], score: dict[str, Any] | None) -> str:
    stops = [r["signal"] for r in table if r["column"] == "Stop"]
    pivots = [r["signal"] for r in table if str(r["column"]).startswith("Pivot")]
    lines = [
        "# Phase 0 go/no-go (spec §19.2, dev only)",
        "",
        "Generated by `uv run utc go-no-go` from the artifacts listed at the end; do not edit by hand.",
        "Intervals are Wilson 95% on item counts, not clustered by utility (spike n is small).",
        "Status: **measured** as the spec intends; **proxy** = hillclimb §2.3 (two model families, GLM and DeepSeek; "
        "V4 has one cross-family comparator); **not measured** = the artifact does not exist yet.",
        "",
        "| Signal | Value | Wilson 95% CI | Column (Go / Pivot / Stop) | Status |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in table:
        lines.append(f"| {r['signal']} | {r['value']} | {r['ci']} | {r['column']} | {r['status']} |")
    lines += ["", "## Default while unattended (hillclimb §6)", "",
              "Continue unless a row is in its Stop column. The decision is the owner's.", "",
              f"- Rows in Stop: {', '.join(stops) if stops else 'none'}",
              f"- Rows in Pivot (recorded; work continues on everything the pivot does not change): "
              f"{', '.join(pivots) if pivots else 'none'}"]
    if score is not None:
        lines += ["", "## Other P0.6 measurements", "",
                  f"- convention_mismatch: {_pct(score['convention_mismatch']['of_incorrect_runnable'])} of incorrect "
                  f"runnable open-book replies; {_pct(score['convention_mismatch']['of_open_book_replies'])} of all "
                  "open-book replies",
                  f"- Bill-immaterial errors scored correct: {score['bill_immaterial_correct']}",
                  f"- Reply reason codes: {score['reasons']}",
                  f"- H1 MDE (McNemar, n = {score['power']['test_gtr_instances']} GT-R test instances): "
                  f"{ {k: v for k, v in score['power']['h1_mde_mcnemar'].items() if k != 'note'} }",
                  f"- H4 floor (≥60 errors / ≥30 instances / ≥15 utilities in (a)+(b)): projected from dev "
                  f"{score['power']['h4_floor']['projected_distinct_errors']} errors, "
                  f"{score['power']['h4_floor']['projected_error_instances']} instances, "
                  f"{score['power']['h4_floor']['projected_error_utilities']} utilities; feasible on GT-R (a) alone: "
                  f"{score['power']['h4_floor']['feasible_on_gtr_a_alone']}"]
    lines += ["", "## Sources (sha256)", ""] + [f"- `{k}`: {v or 'absent'}" for k, v in sources.items()]
    return "\n".join(lines) + "\n"
