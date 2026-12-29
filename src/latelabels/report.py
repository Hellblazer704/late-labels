"""Text, JSON and a single self-contained HTML page. The page loads nothing from outside."""

from __future__ import annotations

import datetime as dt
import html
import json
import math
from typing import Any

import pandas as pd

from .estimate import Result, Row, describe

TITLES = {
    "rate": "Rate: share of events that end up with a label",
    "precision": "Precision: share of flagged events that end up with a label",
    "recall": "Recall: share of labelled events that were flagged",
}


def _day(seconds: int, period: int) -> str:
    t = dt.datetime.fromtimestamp(seconds, dt.timezone.utc)
    return t.strftime("%Y-%m-%d" if period % 86400 == 0 else "%Y-%m-%d %H:%M")


def _pct(x: float) -> str:
    if not math.isfinite(x):
        return "-"
    digits = 1 if x >= 0.1 else 2 if x >= 0.001 else 3
    return f"{100 * x:.{digits}f}%"


def _span(r: Row) -> str:
    if r.mature:
        return "final"
    return f"{_pct(r.low)} to {_pct(r.high)}" if math.isfinite(r.low) else "no range"


def _clean(x: float) -> float | None:
    return x if math.isfinite(x) else None


def text(result: Result, periods: int | None = None) -> str:
    _, period = result.settings.seconds()
    keep = periods or result.settings.spans()[0] + 2
    pct = f"{round(100 * result.settings.coverage)}% range"
    lines = [f"As of {_day(result.as_of, period)} UTC; {describe(result.settings)}"]
    for metric in ("rate", "precision", "recall"):
        rows = result.get(metric)[:keep]
        if not rows:
            continue
        lines += ["", metric.upper()]
        lines.append(f"{'period from':<17}{'so far':>9}{'will be':>9}  {pct:<17}{'arrived':>8}")
        for r in rows:
            span = _span(r)
            lines.append(
                f"{_day(r.start, period):<17}{_pct(r.raw):>9}{_pct(r.estimate):>9}  {span:<17}"
                f"{100 * r.arrived:>7.0f}%"
            )
    lines += [""] * bool(result.warnings) + [f"Warning: {w}" for w in result.warnings]
    return "\n".join(lines)


def as_dict(result: Result) -> dict[str, Any]:
    _, period = result.settings.seconds()
    return {
        "as_of": _day(result.as_of, period),
        "horizon": str(result.settings.horizon),
        "period": str(result.settings.period),
        "threshold": result.settings.threshold,
        "coverage": result.settings.coverage,
        "warnings": result.warnings,
        "periods": [
            {
                "metric": r.metric,
                "start": _day(r.start, period),
                "end": _day(r.end, period),
                "events": r.events,
                "labels_so_far": r.labels,
                "so_far": _clean(r.raw),
                "estimate": _clean(r.estimate),
                "low": _clean(r.low),
                "high": _clean(r.high),
                "arrived": r.arrived,
                "final": r.mature,
            }
            for r in result.rows
        ],
    }


def prometheus(results: dict[str, Result]) -> str:
    """Newest period of each metric, in the Prometheus text format."""
    out = []
    names = {
        "late_labels_estimate": ("Estimated final value", lambda r: r.estimate),
        "late_labels_low": ("Low end of the range", lambda r: r.low),
        "late_labels_high": ("High end of the range", lambda r: r.high),
        "late_labels_so_far": ("Value from the labels that have arrived", lambda r: r.raw),
        "late_labels_arrived": ("Estimated share of labels that have arrived", lambda r: r.arrived),
    }
    for name, (help_text, value) in names.items():
        out += [f"# HELP {name} {help_text}", f"# TYPE {name} gauge"]
        for segment, result in results.items():
            safe = segment.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
            for r in result.rows:
                if r.mature or not math.isfinite(value(r)):
                    continue
                labels = f'metric="{r.metric}",segment="{safe}",periods_ago="{r.index}"'
                out.append(f"{name}{{{labels}}} {value(r):.6g}")
    out += ["# HELP late_labels_warnings Warnings raised", "# TYPE late_labels_warnings gauge"]
    for segment, result in results.items():
        safe = segment.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        out.append(f'late_labels_warnings{{segment="{safe}"}} {len(result.warnings)}')
    return "\n".join(out) + "\n"


def trust(table: pd.DataFrame, within: float = 0.1) -> dict[str, int | None]:
    """How many periods old before the estimate, and the raw number, are close enough.

    Close enough: 9 in 10 past cases missed the final figure by no more than `within` of it.
    """
    out: dict[str, int | None] = {}
    for method in ("level", "raw"):
        t = table[(table.method == method) & (table.metric == "rate") & (table.final > 0)]
        near = ((t.estimate - t.final).abs() <= within * t.final).groupby(t["index"]).mean()
        far = [int(k) for k in near.index if near[k] < 0.9]
        out[method] = (max(far) + 1 if far else 0) if len(near) else None
    return out


_CSS = """
:root{color-scheme:light;--bg:#fff;--ink:#191919;--soft:#666;--line:#e3e3e3;--est:#257de0;
--raw:#f47230}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--ink:#efefef;--soft:#9c9c9c;
--line:#333;--est:#338ced;--raw:#e76624}}
body{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;margin:0 auto;
max-width:900px;padding:24px 16px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:36px 0 4px}p{color:var(--soft);margin:0}
svg{width:100%;height:auto;display:block;margin-top:8px;touch-action:pan-y}
svg text{fill:var(--soft);font-size:12px}
.key{display:flex;flex-wrap:wrap;gap:16px;color:var(--soft);font-size:13px;margin-top:8px}
.key i{display:inline-block;width:18px;border-top:2px solid;vertical-align:middle;margin-right:6px}
.warn{border-left:3px solid #d28e05;padding:8px 12px;margin-top:12px;color:var(--ink)}
.tip{min-height:1.5em;font-size:13px;color:var(--ink);margin-top:4px;
font-variant-numeric:tabular-nums}
.wide{overflow-x:auto}table{border-collapse:collapse;font-size:13px;margin-top:8px;width:100%}
td,th{text-align:right;padding:4px 10px 4px 0;border-bottom:1px solid var(--line);
white-space:nowrap;font-variant-numeric:tabular-nums}td:first-child,th:first-child{text-align:left}
summary{cursor:pointer;color:var(--soft);margin-top:8px}
"""

_JS = """
document.querySelectorAll('svg[data-rows]').forEach(svg=>{
 const rows=JSON.parse(svg.dataset.rows),tip=svg.nextElementSibling,line=svg.querySelector('.hair');
 let at=rows.length-1;
 const show=i=>{at=Math.max(0,Math.min(rows.length-1,i));const r=rows[at];
  line.setAttribute('x1',r.x);line.setAttribute('x2',r.x);line.style.display='';
  tip.textContent=r.text};
 svg.addEventListener('pointermove',e=>{const b=svg.getBoundingClientRect();
  const x=(e.clientX-b.left)*860/b.width;let best=0;
  rows.forEach((r,i)=>{if(Math.abs(r.x-x)<Math.abs(rows[best].x-x))best=i});show(best)});
 svg.addEventListener('keydown',e=>{if(e.key==='ArrowLeft'){show(at-1);e.preventDefault()}
  if(e.key==='ArrowRight'){show(at+1);e.preventDefault()}});
 svg.addEventListener('focus',()=>show(at));
});
"""


def _ticks(top: float) -> list[float]:
    step = 10 ** math.floor(math.log10(top))
    for k in (0.1, 0.2, 0.25, 0.5, 1.0):
        if top / (step * k) <= 5:
            step *= k
            break
    return [i * step for i in range(int(top / step + 1e-9) + 1)]


def _chart(rows: list[Row], period: int, coverage: float) -> str:
    rows = [r for r in reversed(rows) if math.isfinite(r.estimate)]
    if not rows:
        return "<p>No figures for this metric.</p>"
    width, height, left, right, up, down = 860, 260, 52, 84, 12, 28
    highest = [r.high if math.isfinite(r.high) else r.estimate for r in rows]
    top = 1.08 * max(*highest, *(r.raw for r in rows if math.isfinite(r.raw)), 1e-6)
    top = min(top, 1.0) if top > 1 else top

    def x(i: int) -> float:
        return left + (width - left - right) * (i / max(1, len(rows) - 1))

    def y(v: float) -> float:
        return up + (height - up - down) * (1 - min(v, top) / top)

    def path(points: list[tuple[float, float]]) -> str:
        return "M" + "L".join(f"{a:.1f},{b:.1f}" for a, b in points)

    ranged = all(math.isfinite(r.low) for r in rows)
    band = [(x(i), y(r.high)) for i, r in enumerate(rows)] if ranged else []
    band += [(x(i), y(r.low)) for i, r in reversed(list(enumerate(rows)))] if ranged else []
    est = [(x(i), y(r.estimate)) for i, r in enumerate(rows)]
    raw = [(x(i), y(r.raw)) for i, r in enumerate(rows) if math.isfinite(r.raw)]
    parts = []
    for t in _ticks(top):
        parts.append(
            f'<line x1="{left}" x2="{width - right}" y1="{y(t):.1f}" y2="{y(t):.1f}" '
            f'stroke="var(--line)"/><text x="{left - 8}" y="{y(t) + 4:.1f}" '
            f'text-anchor="end">{100 * t:g}%</text>'
        )
    for i in {0, len(rows) // 2, len(rows) - 1}:
        parts.append(
            f'<text x="{x(i):.1f}" y="{height - 6}" text-anchor="middle">'
            f"{_day(rows[i].start, period)}</text>"
        )
    parts.append('<line class="hair" y1="12" y2="232" stroke="var(--soft)" style="display:none"/>')
    if ranged:
        parts.append(f'<path d="{path(band)}Z" fill="var(--est)" opacity=".18"/>')
    if raw:
        parts.append(f'<path d="{path(raw)}" fill="none" stroke="var(--raw)" stroke-width="2"/>')
    parts.append(f'<path d="{path(est)}" fill="none" stroke="var(--est)" stroke-width="2"/>')
    if raw and abs(raw[-1][1] - est[-1][1]) > 14:
        parts.append(f'<text x="{raw[-1][0] + 8:.1f}" y="{raw[-1][1] + 4:.1f}">so far</text>')
        parts.append(f'<text x="{est[-1][0] + 8:.1f}" y="{est[-1][1] + 4:.1f}">will be</text>')
    data = []
    for i, r in enumerate(rows):
        span = _span(r)
        data.append(
            {
                "x": round(x(i), 1),
                "text": f"{_day(r.start, period)}: {_pct(r.estimate)} ({span}), "
                f"{_pct(r.raw)} so far, "
                f"{100 * r.arrived:.0f}% of labels in",
            }
        )
    key = (
        '<div class="key"><span><i style="border-color:var(--raw)"></i>so far</span>'
        '<span><i style="border-color:var(--est)"></i>estimate of the final figure'
        + (f", with its {round(100 * coverage)}% range" if ranged else " (no range)")
        + "</span></div>"
    )
    return (
        f'{key}<svg viewBox="0 0 {width} {height}" tabindex="0" role="img" '
        f'aria-label="Labels so far against the estimated final figure, by period" '
        f'data-rows="{html.escape(json.dumps(data))}">{"".join(parts)}</svg><div class="tip"></div>'
    )


def _table(rows: list[Row], period: int) -> str:
    body = "".join(
        f"<tr><td>{_day(r.start, period)}</td><td>{r.events:,}</td><td>{_pct(r.raw)}</td>"
        f"<td>{_pct(r.estimate)}</td>"
        f"<td>{_span(r)}</td>"
        f"<td>{100 * r.arrived:.0f}%</td></tr>"
        for r in rows
    )
    return (
        "<details><summary>All figures</summary><div class=wide><table><tr><th>Period from</th>"
        "<th>Events</th><th>So far</th><th>Will be</th><th>Range</th><th>Labels in</th></tr>"
        f"{body}</table></div></details>"
    )


def page(results: dict[str, Result], title: str = "Late labels") -> str:
    first = next(iter(results.values()))
    _, period = first.settings.seconds()
    keep = 2 * first.settings.spans()[0] + 2
    out = [
        f"<h1>{html.escape(title)}</h1><p>As of {_day(first.as_of, period)} UTC. "
        f"{html.escape(describe(first.settings).capitalize())}.</p>"
    ]
    for name, result in results.items():
        if len(results) > 1:
            out.append(f"<h1 style='margin-top:40px'>{html.escape(name)}</h1>")
        out += [f'<div class="warn">{html.escape(w)}</div>' for w in result.warnings]
        for metric, heading in TITLES.items():
            rows = result.get(metric)[:keep]
            if rows:
                chart = _chart(rows, period, result.settings.coverage)
                out.append(f"<h2>{heading}</h2>{chart}{_table(rows, period)}")
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{html.escape(title)}</title><style>{_CSS}</style><body>{''.join(out)}"
        f"<script>{_JS}</script></body></html>"
    )
