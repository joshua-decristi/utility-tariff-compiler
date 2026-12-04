"""The cost-quality chart as a static SVG, written by code from the rehearsal summary (no plotting dependency).

One panel per population (short documents, long documents, every dev instance), since arms run on different
instances are not comparable on one axis. In each: mean list-price $ per instance (log scale) across, correct at full
coverage down the side with its Wilson 95% interval as a whisker, one dot per arm coloured by architecture and
numbered; the numbers are keyed under the panel, with each arm's n (and its planned count when it is
partial). An arm with no scored tune instance has no cost or rate and is not drawn. Every chart carries the
rehearsal mark in its title.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from html import escape
from typing import Any

from tariff_compiler.analysis.arms import AGENT, CODE_MODE, LOOP, RETRIEVAL, WHOLE, WORKERS
from tariff_compiler.analysis.report import n_cell

# categorical slots in a fixed order (light, dark), one per architecture
COLOURS = {WHOLE: ("#2a78d6", "#3987e5"), LOOP: ("#eb6834", "#d95926"), RETRIEVAL: ("#1baf7a", "#199e70"),
           AGENT: ("#eda100", "#c98500"), WORKERS: ("#e87ba4", "#d55181"), CODE_MODE: ("#8a63d2", "#7a52c7")}
PANELS = (("short", "Documents up to 20k tokens"), ("long", "Documents over 20k tokens"),
          ("all", "Every dev instance"))
W, PW, PH, TOP, LEFT, STEP = 1060, 280, 300, 70, 56, 350
KEY_LINE = 15
LEGEND_CHAR = 7  # a generous width of one 12 px sans-serif character, so legend entries never overlap


def _ticks(lo: float, hi: float) -> list[float]:
    first, last = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
    return [10.0 ** e for e in range(first, max(last, first + 1) + 1)]


def _money(x: float) -> str:
    return f"${x:.{max(0, -math.floor(math.log10(x)))}f}"


def render(summary: Mapping[str, Any], mark: str) -> str:
    arms = summary["arms"]
    costs = [a["usd_per_instance"] for a in arms.values() if a["usd_per_instance"]]
    ticks = _ticks(min(costs), max(costs))
    lx, hx = math.log10(ticks[0]), math.log10(ticks[-1])
    keyed = {p: [k for k, a in arms.items() if a["population"] == p and a["usd_per_instance"]] for p, _ in PANELS}
    height = TOP + PH + 50 + KEY_LINE * max(len(v) for v in keyed.values()) + 20 + 26 * 2
    css = "\n".join(f".a{i} {{ fill: {c[0]}; stroke: {c[0]}; }}" for i, c in enumerate(COLOURS.values()))
    dark = "\n".join(f".a{i} {{ fill: {c[1]}; stroke: {c[1]}; }}" for i, c in enumerate(COLOURS.values()))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}" '
           f'font-family="system-ui, -apple-system, Segoe UI, sans-serif" role="img" aria-label="{escape(mark)}">',
           f"<style>\n.bg {{ fill: #fcfcfb; }} .t1 {{ fill: #0b0b0b; }} .t2 {{ fill: #52514e; }} "
           f".grid {{ stroke: #e4e3df; }} .axis {{ stroke: #8a8984; }}\n{css}\n"
           f"@media (prefers-color-scheme: dark) {{\n.bg {{ fill: #1a1a19; }} .t1 {{ fill: #f0efec; }} "
           f".t2 {{ fill: #c3c2b7; }} .grid {{ stroke: #383835; }} .axis {{ stroke: #77766f; }}\n{dark}\n}}\n"
           "</style>",
           f'<rect class="bg" width="{W}" height="{height}"/>',
           f'<text class="t1" x="16" y="28" font-size="17" font-weight="600">{escape(mark)}: cost against correct '
           "at full coverage (dev tune instances)</text>",
           '<text class="t2" x="16" y="48" font-size="12">Mean list-price $ per instance, log scale. Whiskers: '
           "Wilson 95% interval on the instance count. Arms in different panels ran on different instances.</text>"]
    number = 0
    for col, (pop, title) in enumerate(PANELS):
        x0 = LEFT + col * STEP
        out.append(f'<text class="t1" x="{x0}" y="{TOP - 6}" font-size="13" font-weight="600">{escape(title)}</text>')
        for pct in range(0, 101, 20):
            y = TOP + PH - PH * pct / 100
            out.append(f'<line class="grid" x1="{x0}" x2="{x0 + PW}" y1="{y:.1f}" y2="{y:.1f}"/>')
            out.append(f'<text class="t2" x="{x0 - 6}" y="{y + 4:.1f}" font-size="11" text-anchor="end">{pct}%</text>')
        for t in ticks:
            x = x0 + PW * (math.log10(t) - lx) / (hx - lx)
            out.append(f'<line class="axis" x1="{x:.1f}" x2="{x:.1f}" y1="{TOP + PH}" y2="{TOP + PH + 4}"/>')
            out.append(f'<text class="t2" x="{x:.1f}" y="{TOP + PH + 17}" font-size="11" '
                       f'text-anchor="middle">{_money(t)}</text>')
        out.append(f'<line class="axis" x1="{x0}" x2="{x0 + PW}" y1="{TOP + PH}" y2="{TOP + PH}"/>')
        for i, key in enumerate(keyed[pop]):
            number += 1
            a = arms[key]
            cls = f"a{list(COLOURS).index(a['architecture'])}"
            r = a["correct_at_full_coverage"]
            x = x0 + PW * (math.log10(a["usd_per_instance"]) - lx) / (hx - lx)
            y, (lo, hi) = TOP + PH * (1 - r["rate"]), r["wilson95"]
            out.append(f'<g><title>{escape(a["name"])}: {100 * r["rate"]:.1f}% ({r["k"]}/{r["n"]}), '
                       f'${a["usd_per_instance"]:.6f} per instance</title>'
                       f'<line class="{cls}" x1="{x:.1f}" x2="{x:.1f}" y1="{TOP + PH * (1 - hi):.1f}" '
                       f'y2="{TOP + PH * (1 - lo):.1f}" stroke-width="2" stroke-opacity="0.45"/>'
                       f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="5" stroke="none"/>'
                       f'<text class="t1" x="{x + 7:.1f}" y="{y + (-5 if i % 2 == 0 else 13):.1f}" '
                       f'font-size="10">{number}</text></g>')  # alternate above and below: fewer collisions
            out.append(f'<text class="t2" x="{x0}" y="{TOP + PH + 40 + KEY_LINE * i}" font-size="11">'
                       f'{number}. {escape(a["name"])} (n {escape(n_cell(a))})</text>')
    ly = height - 40
    x = 16
    for i, arch in enumerate(COLOURS):
        out.append(f'<circle class="a{i}" cx="{x + 5}" cy="{ly}" r="5" stroke="none"/>'
                   f'<text class="t1" x="{x + 15}" y="{ly + 4}" font-size="12">{escape(arch)}</text>')
        x += 15 + LEGEND_CHAR * len(arch) + 24  # six fixed-width slots would run past the right edge
    out.append(f'<text class="t2" x="16" y="{height - 12}" font-size="11">{escape(mark)}. Source: '
               "runs/dev-rehearsal/summary.json (utc dev-rehearsal).</text>")
    return "\n".join([*out, "</svg>"]) + "\n"
