"""progress.html: the strength of every generation, in one self-contained page."""

from __future__ import annotations

import html
import json
import math
import time
from pathlib import Path

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{engine} training progress</title>
<style>
:root {{ --bg:#fbfaf7; --fg:#1d1c1a; --muted:#6b675f; --line:#e4e0d8; --accent:#b4382c; --band:rgba(180,56,44,.13); --grid:#ece8e0; --anchor:#2f6f8f; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#161514; --fg:#ece8e1; --muted:#9a958c; --line:#2e2c29; --accent:#e0685a; --band:rgba(224,104,90,.16); --grid:#262422; --anchor:#6fb2d3; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }}
main {{ max-width:1040px; margin:0 auto; padding:28px 16px 48px; }}
h1 {{ font-size:22px; margin:0 0 4px; font-weight:650; }}
.sub {{ color:var(--muted); margin:0 0 22px; }}
.tiles {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin-bottom:22px; }}
.tile {{ border:1px solid var(--line); border-radius:10px; padding:10px 14px; }}
.tile b {{ display:block; font-size:22px; font-weight:650; font-variant-numeric:tabular-nums; }}
.tile span {{ color:var(--muted); font-size:13px; }}
svg {{ width:100%; height:auto; display:block; }}
.chart {{ border:1px solid var(--line); border-radius:10px; padding:12px 8px 4px; margin-bottom:22px; }}
.chart h2 {{ font-size:15px; margin:0 8px 6px; font-weight:600; }}
table {{ width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; font-size:14px; }}
th, td {{ text-align:right; padding:6px 8px; border-bottom:1px solid var(--line); white-space:nowrap; }}
th:first-child, td:first-child {{ text-align:left; }}
th {{ color:var(--muted); font-weight:500; }}
.wrap {{ overflow-x:auto; }}
.note {{ color:var(--muted); font-size:13px; margin-top:14px; }}
.cap {{ color:var(--muted); font-size:12.5px; margin:2px 8px 6px; }}
</style>
</head>
<body><main>
<h1>{engine}: training progress</h1>
<p class="sub">Run <b>{run}</b> · updated {updated} · pure self-play from a zero network</p>
<div class="tiles">{tiles}</div>
<div class="chart"><h2>Elo by generation (generation 0 = 0)</h2>{chart}<p class="cap">Line: the trend, drawn afresh after each change in how training runs (dashed). Dots: each generation's rating from all its matches; neighbours scatter by about ±30, as a 400-game match pins a difference to ±34.</p></div>
{anchor_chart}
<div class="wrap"><table>
<thead><tr><th>Generation</th><th>Elo</th><th>±95%</th><th>vs previous</th><th>Games</th><th>Positions</th><th>Self-play games/s</th><th>Validation loss</th><th>Engine ↔ trainer</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<p class="note">Each generation plays its predecessor on paired layouts (every layout twice, colors swapped) at fixed nodes, and older generations now and then, and all results are fitted together. These ratings compare networks searching with today's engine, and drift upward against outside opponents; the charts against fixed outside engines show neither effect.</p>
</main></body></html>
"""


def _segment(x, cuts):
    """Which stretch between changes generation x is in."""
    return sum(1 for c in cuts if x >= c)


def _trend(points, cuts, bandwidth):
    """The trend through `points` (x, y, error): a local linear fit with a Gaussian kernel, inside
    each stretch between changes, so that a change in how training runs stays a step instead of
    being smeared over the generations around it. Early in a run, where ratings climb fastest,
    the kernel narrows so that the climb is not flattened."""
    out = []
    for x, _, _ in points:
        seg = _segment(x, cuts)
        h = max(0.6, min(bandwidth, 0.25 * x)) if seg == 0 else bandwidth
        sw = swd = swy = swdd = swdy = 0.0
        for xi, yi, _ in points:
            if _segment(xi, cuts) != seg:
                continue
            d = xi - x
            w = math.exp(-0.5 * (d / h) ** 2)
            if w < 1e-6:
                continue
            sw, swd, swy, swdd, swdy = sw + w, swd + w * d, swy + w * yi, swdd + w * d * d, swdy + w * d * yi
        det = sw * swdd - swd * swd
        out.append((x, (swy * swdd - swd * swdy) / det if det > 1e-9 * sw * sw else swy / sw))
    return out


def _chart(points, events=(), bandwidth=4.0, color="var(--accent)", error_bars=False, width=1000, height=330,
           ghost=(), ghost_events=()):
    """Ratings as faint points, their trend as a line, and changes in how training runs as dashed
    lines. `points` is a list of (generation, Elo, standard error); `events` of (generation,
    label), each marking the first generation the change applies to. `ghost` holds another
    run's points, drawn as a faint trend over the same generations, broken at `ghost_events`."""
    if not points:
        return "<p class='note'>No ratings yet.</p>"
    points = sorted(points)
    pad_l, pad_r, pad_t, pad_b = 56, 16, 30, 34
    xs = [p[0] for p in points]
    x0 = min(xs)
    x1 = max(xs) if max(xs) > x0 else x0 + 1
    events = [(g, label) for g, label in events if x0 < g <= x1]
    cuts = [g for g, _ in events]
    trend = _trend(points, cuts, bandwidth)
    ghost = sorted(ghost)
    ghost_cuts = [g for g, _ in ghost_events]
    ghost_trend = [t for t in _trend(ghost, ghost_cuts, bandwidth) if x0 <= t[0] <= x1] if ghost else []
    ys = [p[1] for p in points] + [t[1] for t in trend] + [t[1] for t in ghost_trend]
    ys += [g[1] for g in ghost if x0 <= g[0] <= x1]
    if error_bars:
        ys += [p[1] + s * 1.96 * p[2] for p in points if not math.isnan(p[2]) for s in (-1, 1)]
    lo, hi = min(ys), max(ys)
    if hi - lo < 50:
        mid = (hi + lo) / 2
        lo, hi = mid - 25, mid + 25
    span = hi - lo
    lo -= span * 0.05
    hi += span * 0.05

    def sx(x):
        return pad_l + (x - x0) / (x1 - x0) * (width - pad_l - pad_r)

    def sy(y):
        return pad_t + (hi - y) / (hi - lo) * (height - pad_t - pad_b)

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Elo by generation">']
    step = _nice_step((hi - lo) / 5)
    y = (lo // step + 1) * step
    while y < hi:
        parts.append(f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{sy(y):.1f}" y2="{sy(y):.1f}" stroke="var(--grid)"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{sy(y) + 4:.1f}" text-anchor="end" font-size="12" fill="var(--muted)">{y:.0f}</text>')
        y += step
    xstep = max(1, int(_nice_step((x1 - x0) / 10)))
    x = (int(x0) // xstep) * xstep
    while x <= x1:
        if x >= x0:
            parts.append(f'<text x="{sx(x):.1f}" y="{height - 12}" text-anchor="middle" font-size="12" fill="var(--muted)">{x}</text>')
        x += xstep
    # Changes: a dashed line just before the first generation each applies to, labelled at the
    # top, alternating heights where labels would run into each other.
    last_x, row = -1e9, 0
    for g, label in events:
        ex = sx(g - 0.5)
        row = row + 1 if ex - last_x < 150 else 0
        last_x = ex
        parts.append(f'<line x1="{ex:.1f}" x2="{ex:.1f}" y1="{pad_t - 4}" y2="{height - pad_b}" stroke="var(--muted)" stroke-dasharray="3 4" stroke-width="1"/>')
        parts.append(f'<text x="{ex + 4:.1f}" y="{12 + 13 * (row % 2)}" font-size="11.5" fill="var(--muted)">{html.escape(label)}</text>')
    for seg in range(len(ghost_cuts) + 1):
        line = [t for t in ghost_trend if _segment(t[0], ghost_cuts) == seg]
        if len(line) > 1:
            coords = " ".join(f"{sx(t[0]):.1f},{sy(t[1]):.1f}" for t in line)
            parts.append(f'<polyline points="{coords}" fill="none" stroke="var(--muted)" stroke-opacity=".55" stroke-width="2" stroke-dasharray="6 4" stroke-linejoin="round"/>')
    for g in ghost:
        if x0 <= g[0] <= x1:
            parts.append(f'<circle cx="{sx(g[0]):.1f}" cy="{sy(g[1]):.1f}" r="2.6" fill="var(--muted)" fill-opacity=".45"><title>the other run, generation {g[0]}: {g[1]:.0f}</title></circle>')
    for p in points:
        cx, cy = sx(p[0]), sy(p[1])
        tip = f"generation {p[0]}: {p[1]:.0f}" + (f" ± {1.96 * p[2]:.0f}" if p[2] == p[2] else "")
        if error_bars and p[2] == p[2]:
            parts.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{sy(p[1] - 1.96 * p[2]):.1f}" y2="{sy(p[1] + 1.96 * p[2]):.1f}" stroke="{color}" stroke-opacity=".3" stroke-width="2"/>')
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{3.4 if error_bars else 2.6}" fill="{color}" fill-opacity="{.75 if error_bars else .3}"><title>{tip}</title></circle>')
    for seg in range(len(cuts) + 1):
        line = [t for t in trend if _segment(t[0], cuts) == seg]
        if len(line) > 1:
            coords = " ".join(f"{sx(t[0]):.1f},{sy(t[1]):.1f}" for t in line)
            parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/>')
    parts.append("</svg>")
    return "".join(parts)


def _nice_step(raw):
    if raw <= 0:
        return 1
    exp = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if raw <= m * exp:
            return m * exp
    return 10 * exp


def write(run_dir: Path, engine: str, state: dict, ratings: dict, anchors: list, compare: dict | None = None):
    """Writes progress.html for a run of `engine`. `compare` may hold another run's name ("run")
    and its "anchors" and "events", whose charts against the same outside engines are drawn
    faintly behind this run's."""
    gens = state.get("generations", {})
    points = []
    rows = []
    for g in sorted(gens, key=int):
        info = gens[g]
        name = f"gen-{int(g):04d}"
        elo, err = ratings.get(name, (float("nan"), float("nan")))
        if elo == elo:
            points.append((int(g), elo, err))
        vs = info.get("match")
        vs_text = ""
        if vs:
            n = vs["wins"] + vs["draws"] + vs["losses"]
            vs_text = f'{vs["wins"]}-{vs["draws"]}-{vs["losses"]} ({100 * (vs["wins"] + 0.5 * vs["draws"]) / max(1, n):.1f}%)'
        # Jieqifish's validation loss is its result's, JieqiZero's its value's; the engine's
        # disagreement with the trainer, in Jieqifish's logits or in JieqiZero's policy.
        validation = info.get("validation") or {}
        val = validation.get("result_loss", validation.get("value"))
        verify = info.get("verify") or {}
        ver = verify.get("mean_logit_error", verify.get("policy_mean_error"))
        rows.append(
            "<tr>"
            f"<td>{int(g)}</td>"
            f"<td>{'' if elo != elo else f'{elo:.0f}'}</td>"
            f"<td>{'' if err != err else f'{1.96 * err:.0f}'}</td>"
            f"<td>{html.escape(vs_text)}</td>"
            f"<td>{info.get('games', 0):,}</td>"
            f"<td>{info.get('positions', 0):,}</td>"
            f"<td>{info.get('games_per_second', 0):.1f}</td>"
            f"<td>{'' if val is None else f'{val:.4f}'}</td>"
            f"<td>{'' if ver is None else f'{ver:.3g}'}</td>"
            "</tr>"
        )
    total_games = sum(int(info.get("games", 0)) for info in gens.values())
    total_positions = sum(int(info.get("positions", 0)) for info in gens.values())
    latest = max(points, key=lambda p: p[0]) if points else None
    hours = state.get("seconds", 0) / 3600
    tiles = [
        ("Generation", str(state.get("generation", 0))),
        ("Elo of the latest", f"{latest[1]:.0f}" if latest else "–"),
        ("Self-play games", f"{total_games:,}"),
        ("Training positions", f"{total_positions:,}"),
        ("Hours of training", f"{hours:.1f}"),
    ]
    tile_html = "".join(f'<div class="tile"><b>{html.escape(v)}</b><span>{html.escape(k)}</span></div>' for k, v in tiles)
    # One chart per outside engine, the one played last first.
    anchor_html = ""
    opponents = []
    for a in reversed(anchors):
        if a.get("opponent") not in opponents:
            opponents.append(a.get("opponent"))
    events = [(e["generation"], e["label"]) for e in state.get("events", [])]
    compare = compare or {}
    for opponent in opponents:
        apoints = sorted((a["generation"], a["elo"], a["error"]) for a in anchors if a.get("opponent") == opponent)
        ghost = [(a["generation"], a["elo"], a["error"]) for a in compare.get("anchors", []) if a.get("opponent") == opponent]
        ghost_events = [(e["generation"], e["label"]) for e in compare.get("events", [])]
        caption = "Dots with bars: each match and its 95% interval; line: the trend."
        # The other run is drawn only over this run's generations.
        shown = [g for g in ghost if apoints and apoints[0][0] <= g[0] <= apoints[-1][0]]
        if len(shown) > 1:
            caption += f" Faint dashed line: run {html.escape(str(compare.get('run')))} against the same engine at the same generations."
        anchor_html += (
            f'<div class="chart"><h2>Against {html.escape(str(opponent))} (Elo difference)</h2>'
            + _chart(apoints, events, bandwidth=10, color="var(--anchor)", error_bars=True,
                     ghost=ghost, ghost_events=ghost_events)
            + f'<p class="cap">{caption}</p></div>'
        )
    page = PAGE.format(
        engine=html.escape(engine),
        run=html.escape(state.get("run", "")),
        updated=time.strftime("%Y-%m-%d %H:%M"),
        tiles=tile_html,
        chart=_chart(points, events, bandwidth=4),
        anchor_chart=anchor_html,
        rows="".join(reversed(rows)),
    )
    target = run_dir / "progress.html"
    tmp = target.with_suffix(".html.tmp")
    tmp.write_text(page, encoding="utf-8")
    tmp.replace(target)
    (run_dir / "ratings.json").write_text(json.dumps(ratings, indent=1), encoding="utf-8")
