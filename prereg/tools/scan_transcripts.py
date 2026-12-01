"""Find split utilities whose per-item data appeared in an agent tool call (identifiers only).

Prints: eiaid, utility name, split-v0 side (from bench-v0/split-v0.json, the frozen split, not the overlaid
split.json), and counts by evidence kind and transcript. Never prints transcript content, document text or
record values.

Usage: python -I scan_transcripts.py REPO [--out PATH] TRANSCRIPT...
The per-utility detail goes to PATH (default REPO/data/work/scan_out.json, git-ignored). A PATH inside
prereg/ is refused, so the pinned directory is never written.

A tool call counts as a per-item read when either
  (a) its input names a per-item path (raw blobs, extracted pages, instances table, URDB dump,
      docs manifest, split file, sensitivity rows, fixtures, discovery samples), or
  (b) its result carries record values or document text signals (URDB rate field names,
      `missing:<role>=<value>` details, tariff wording such as "per kWh" next to a $ amount).
Identifiers searched in the call's input + result: URDB labels (24 hex), doc sha256 (full or a
>=12-char prefix), `eiaid` with a number, and utility names (case-insensitive, names >= 8 chars).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

PER_ITEM_PATH = re.compile(
    r"data/raw|data/work/pages|blobs/|instances\.jsonl|urdb_snapshot|docs_manifest|split\.json|"
    r"sensitivity_rows|tests/fixtures|discovery-sample|build-bench\.json|mc_fail|mc_s\.json|mc_sens"
)
RECORD_SIGNAL = re.compile(
    r"energyratestructure|fixedchargefirstmeter|demandratestructure|flatdemandstructure|energyweekdayschedule|"
    r"missing:(customer|energy|demand|minimum|small)\w*=|\"rate\":\s*[0-9.]"
)
DOC_SIGNAL = re.compile(r"(?i)(per kwh|/kwh|customer charge|basic (service )?charge|demand charge)[^\n]{0,80}\$?\d|\$\s?\d+\.\d+[^\n]{0,40}(per kwh|/kwh|per kw|per month)")
EIAID_CTX = re.compile(r"eiaid[\"'\s:=]+(\d{2,6})")
HEX24 = re.compile(r"\b[0-9a-f]{24}\b")
HEX_SHA = re.compile(r"\b[0-9a-f]{12,64}\b")


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for c in content:
            if isinstance(c, dict):
                if c.get("type") == "text":
                    out.append(c.get("text", ""))
                elif "content" in c:
                    out.append(text_of(c["content"]))
            else:
                out.append(str(c))
        return "\n".join(out)
    return json.dumps(content) if content is not None else ""


def parse_args(argv: list[str] | None = None) -> tuple[Path, Path, list[Path]]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("repo", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="detail output (default REPO/data/work/scan_out.json)")
    ap.add_argument("transcripts", type=Path, nargs="+")
    a = ap.parse_args(argv)
    out = (a.out or a.repo / "data" / "work" / "scan_out.json").resolve()
    pinned = (Path(__file__).resolve().parent.parent, (a.repo / "prereg").resolve())
    if any(out.is_relative_to(d) for d in pinned):
        ap.error("--out must be outside prereg/ (the pinned directory)")
    return a.repo, out, a.transcripts


def main(argv: list[str] | None = None) -> None:
    REPO, out_path, TRANSCRIPTS = parse_args(argv)
    split = json.loads((REPO / "bench-v0/split-v0.json").read_text())["utilities"]
    rows = [json.loads(line) for line in (REPO / "bench-v0/instances.jsonl").read_text().splitlines()]
    labels: dict[str, str] = {}
    shas: dict[str, set[str]] = defaultdict(set)
    names: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        u = str(r["eiaid"])
        labels[r["label"]] = u
        if r.get("doc_sha256"):
            shas[r["doc_sha256"]].add(u)
        if r.get("utility"):
            names[u].add(r["utility"])
    name_pats = {
        u: [re.compile(re.escape(n), re.I) for n in ns if len(n) >= 8] for u, ns in names.items()
    }
    sha_by_prefix = {s[:12]: us for s, us in shas.items()}

    hits: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    detail: dict[str, set] = defaultdict(set)
    where: dict[str, set[str]] = defaultdict(set)
    per_item_calls = 0
    total_calls = 0
    for tp in TRANSCRIPTS:
        uses: dict[str, tuple[str, str]] = {}
        results: list[tuple[str, str]] = []
        for line in tp.read_text(errors="replace").splitlines():
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            msg = ev.get("message") or {}
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for c in content:
                if not isinstance(c, dict):
                    continue
                if c.get("type") == "tool_use":
                    uses[c.get("id")] = (c.get("name", ""), json.dumps(c.get("input", {})))
                elif c.get("type") == "tool_result":
                    results.append((c.get("tool_use_id"), text_of(c.get("content"))))
        for tid, res in results:
            name, inp = uses.get(tid, ("?", ""))
            total_calls += 1
            kinds = set()
            if PER_ITEM_PATH.search(inp):
                kinds.add("per_item_path")
            if RECORD_SIGNAL.search(res):
                kinds.add("record_values")
            if DOC_SIGNAL.search(res):
                kinds.add("doc_text")
            if not kinds:
                continue
            per_item_calls += 1
            blob = inp + "\n" + res
            found_how: dict[str, set[str]] = defaultdict(set)
            for m in HEX24.findall(blob):
                if m in labels:
                    found_how[labels[m]].add("label")
            for m in HEX_SHA.findall(blob):
                for u in sha_by_prefix.get(m[:12], ()):
                    found_how[u].add("sha")
            for m in EIAID_CTX.findall(blob):
                if m in names:
                    found_how[m].add("eiaid")
            for u, pats in name_pats.items():
                if any(p.search(blob) for p in pats):
                    found_how[u].add("name")
            found = set(found_how)
            for u, how in found_how.items():
                detail[u].add((tp.stem[-6:], name, "|".join(sorted(kinds)), "|".join(sorted(how)), ",".join(sorted(set(PER_ITEM_PATH.findall(inp))))))
            for u in found:
                for k in kinds:
                    hits[u][k] += 1
                hits[u]["calls"] += 1
                where[u].add(tp.parent.name + "/" + tp.stem)
    print(f"transcripts={len(TRANSCRIPTS)} tool_results={total_calls} per_item_calls={per_item_calls}")
    out = []
    for u in sorted(hits, key=lambda x: (split.get(x, "none"), -hits[x]["calls"])):
        nm = sorted(names[u])[0] if names[u] else "?"
        out.append({"eiaid": u, "utility": nm, "split_v0": split.get(u, "none"), **dict(hits[u]), "transcripts": len(where[u]), "detail": sorted(detail[u])})
        print(json.dumps({k: v for k, v in out[-1].items() if k != "detail"}))
        for d in sorted(detail[u]):
            print("    ", d)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"rows": out, "where": {u: sorted(v) for u, v in where.items()}}, indent=1))


if __name__ == "__main__":
    main()
