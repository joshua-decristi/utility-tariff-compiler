"""Observability for the orchestrator: JSON-safe span values, JSONL spans -> DuckDB, static HTML traces.

Spans are what ``Orchestrator`` emits (``transition``, ``verify``, ``select``, ``outcome``) plus the client's
``llm_call`` / ``llm_error`` / ``llm_refused``. ``load_spans`` reads any number of JSONL files into one DuckDB table
``spans`` (columns united by name) and returns counts per kind.

An HTML trace shows one instance's path: the transitions with their reason codes, every call (tier, model, status,
cache hit, list $), each verification summary, the selection and V4, and the scored verdict when one is given. It
carries IDs, codes and numbers only: no document text and no reply text.
"""

from __future__ import annotations

import html
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def jsonable(x: Any) -> Any:
    """Non-finite floats (V4 'worst') become the string ``"worst"``, so spans and records are strict JSON."""
    if isinstance(x, float) and not math.isfinite(x):
        return "worst"
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


def load_spans(jsonl: list[Path], db: Path) -> dict[str, int]:
    import duckdb

    files = [str(p) for p in jsonl if Path(p).exists() and Path(p).stat().st_size > 0]
    if not files:
        return {}
    con = duckdb.connect(str(db))
    try:
        con.execute("CREATE OR REPLACE TABLE spans AS SELECT * FROM read_json_auto(?, format='newline_delimited', "
                    "union_by_name=true, sample_size=-1)", [files])
        return {k: int(n) for k, n in con.execute("SELECT kind, count(*) FROM spans GROUP BY kind ORDER BY kind").fetchall()}
    finally:
        con.close()


_CSS = """
:root{--bg:#fff;--fg:#1d1d1f;--muted:#6b6b70;--line:#d9d9de;--accent:#0a58ca;--warn:#9a3412;--ok:#166534}
@media (prefers-color-scheme: dark){:root{--bg:#141416;--fg:#ececf0;--muted:#a0a0a8;--line:#34343a;--accent:#7ab0ff;
--warn:#fdba74;--ok:#86efac}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;margin:0 auto;max-width:1100px;padding:16px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:22px 0 6px}.muted{color:var(--muted)}
.banner{border:1px solid var(--warn);color:var(--warn);padding:8px 10px;border-radius:6px;margin:10px 0}
.path{font-family:ui-monospace,monospace;overflow-wrap:anywhere}table{border-collapse:collapse;width:100%;margin:4px 0}
.wrap{overflow-x:auto}th,td{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600}code{font-family:ui-monospace,monospace;font-size:12px}
.accept{color:var(--ok);font-weight:600}.abstain{color:var(--warn);font-weight:600}
"""


def _e(x: Any) -> str:
    return html.escape(str(jsonable(x)))


def _table(head: list[str], rows: list[list[Any]]) -> str:
    th = "".join(f"<th>{_e(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="wrap"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def render_trace(outcome: Mapping[str, Any], *, title: str, label: str, why: str, banner: str = "",
                 verdict: dict[str, Any] | None = None) -> str:
    o = jsonable(outcome)
    steps = o.get("transitions", [])
    path = " → ".join([steps[0]["from"]] + [f'{t["to"]} <span class="muted">({_e(t["reason"])})</span>' for t in steps]) \
        if steps else ""
    trans = [[_e(t["step"]), _e(t["tier"]), _e(t["from"]), _e(t["to"]), f"<code>{_e(t['reason'])}</code>",
              f"<code>{_e({k: v for k, v in t.items() if k not in ('step', 'tier', 'from', 'to', 'reason')})}</code>"]
             for t in steps]
    calls = []
    for a in o.get("attempts", []):
        v = a.get("verification") or {}
        calls.append([_e(a["tier"]), _e(a["model"]), _e(a["kind"]), _e(a["index"]), _e(a["status"]),
                      _e("cache" if a.get("cached") else "sent"), _e(f'{a.get("usd", 0):.6f}'),
                      f"<code>{_e(v) if v else '—'}</code>"])
    bg = o.get("best_guess")
    usd = float(o.get("usd") or 0.0)
    parts = [
        "<!doctype html><html lang=en><head><meta charset=utf-8>",
        '<meta name=viewport content="width=device-width,initial-scale=1">',
        f"<title>{_e(title)}</title><style>{_CSS}</style></head><body>",
        f"<h1>{_e(title)}</h1><div class=muted>instance <code>{_e(label)}</code> · {_e(why)}</div>",
        f'<div class="banner">{_e(banner)}</div>' if banner else "",
        f'<h2>Decision</h2><p><span class="{_e(o["decision"])}">{_e(o["decision"])}</span> '
        f'(<code>{_e(o["reason"])}</code>), tier reached <code>{_e(o.get("tier_reached"))}</code>, best guess '
        f'<code>{_e(bg["id"] if bg else None)}</code>; {_e(o.get("calls"))} calls, list ${usd:.6f}</p>',
        f'<p class="path">{path}</p>',
        "<h2>Transitions</h2>", _table(["#", "tier", "from", "to", "reason", "detail"], trans),
        "<h2>Calls and verification</h2>",
        _table(["tier", "model", "kind", "attempt", "status", "source", "list $", "verification"], calls),
    ]
    if o.get("selection"):
        parts += ["<h2>Selection and V4</h2>", f"<p><code>{_e(o['selection'])}</code></p>"]
    if verdict is not None:
        parts += ["<h2>Scored against GT (scoring contract)</h2>", f"<p><code>{_e(verdict)}</code></p>"]
    parts.append("<p class=muted>IDs, reason codes and numbers only: no document or reply text.</p></body></html>")
    return "\n".join(p for p in parts if p)
