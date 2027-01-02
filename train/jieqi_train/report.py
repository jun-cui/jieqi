"""progress.html: the strength of every generation, in one self-contained page; and chart.svg, its
first chart as a picture, for a README."""

from __future__ import annotations

import html
import math
import time
from pathlib import Path

import numpy as np

from .files import replacing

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
<div class="chart"><h2>Elo by generation (generation 0 = 0)</h2>{chart}<p class="cap">Line: the trend, drawn afresh after each change in how training runs (dashed). Dots: each generation's rating from all its matches; neighbors scatter by about ±30, as a 400-game match pins a difference to ±34.</p></div>
{anchor_chart}
<div class="wrap"><table>
<thead><tr><th>Generation</th><th>Elo</th><th>±95%</th><th>vs previous</th><th>Games</th><th>Positions</th><th>Self-play games/s</th><th>Validation loss</th><th>Engine ↔ trainer</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<p class="note">Each generation plays its predecessor on paired layouts (every layout twice, colors swapped) at fixed nodes, and older generations now and then, and all results are fitted together. These ratings compare networks searching with today's engine, and drift upward against outside opponents; the charts against fixed outside engines show neither effect.</p>
</main></body></html>
"""

PICTURE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="system-ui,-apple-system,'Segoe UI',sans-serif">
<style>
svg {{ --muted:#6b675f; --accent:#b4382c; --grid:#e4e0d8; }}
@media (prefers-color-scheme: dark) {{ svg {{ --muted:#9a958c; --accent:#e0685a; --grid:#33302d; }} }}
</style>
{chart}
</svg>
"""

# A chart's size, and the room around its curves; above them there is more if it takes more than
# two rows of labels.
WIDTH, HEIGHT = 1000, 330
LEFT, RIGHT, TOP, BOTTOM = 56, 16, 30, 34
LABEL_SIZE, LABEL_ROW = 11.5, 13
MUTED = "var(--muted)"


def _stretch(g: float, cuts: list) -> int:
    """Which stretch between changes generation g is in."""
    return sum(g >= cut for cut in cuts)


def _trend(points: list, cuts: list, bandwidth: float) -> list:
    """The trend through `points` (generation, Elo, error): a local linear fit with a Gaussian
    kernel, inside each stretch between changes, so that a change in how training runs stays a
    step instead of being smeared over the generations around it. Early in a run, where ratings
    climb fastest, the kernel narrows so that the climb is not flattened."""
    if not points:
        return []
    generation, elo, _ = np.array(points, dtype=float).T
    stretch = np.array([_stretch(g, cuts) for g in generation])
    trend = []
    for g, here in zip(generation, stretch):
        width = bandwidth if here else max(0.6, min(bandwidth, 0.25 * g))
        away, y = generation[stretch == here] - g, elo[stretch == here]
        weight = np.exp(-0.5 * (away / width) ** 2)
        total, first, second = weight.sum(), (weight * away).sum(), (weight * away**2).sum()
        level, slope = (weight * y).sum(), (weight * away * y).sum()
        spread = total * second - first**2
        fits_line = spread > 1e-9 * total**2
        trend.append((g, (level * second - first * slope) / spread if fits_line else level / total))
    return trend


def _nice_step(least: float) -> float:
    """The smallest of 1, 2, 5, 10, 20, 50, … (or 0.1, 0.2, …) that is at least `least`."""
    power = 10 ** math.floor(math.log10(least))
    return power * next((m for m in (1, 2, 5) if least <= m * power), 10)


def _tag(name: str, content: str = "", **attributes) -> str:
    """An SVG element. An underscore in an attribute's name stands for a hyphen, and fractions are
    rounded to tenths."""
    values = {key: f"{value:.1f}" if isinstance(value, float) else value for key, value in attributes.items()}
    written = " ".join(f'{key.replace("_", "-")}="{value}"' for key, value in values.items())
    return f"<{name} {written}>{content}</{name}>" if content else f"<{name} {written}/>"


def _place_labels(labels: list) -> list:
    """Where the labels of the dashed lines go, given as (x of the line, text) from left to right:
    for each its row, counted from the top, its x and its anchor. A label begins at its line or,
    where the chart has no room for that, ends there, in the first row where it runs into no other."""
    rows, places = [], []
    for line, text in labels:
        width = 0.5 * LABEL_SIZE * len(text)
        fits = line + 4 + width < WIDTH or line < WIDTH / 2
        start = line + 4 if fits else line - 4 - width
        end = start + width
        row = next((i for i, row in enumerate(rows) if all(end + 8 < a or b + 8 < start for a, b in row)), len(rows))
        if row == len(rows):
            rows.append([])
        rows[row].append((start, end))
        places.append((row, start, "start") if fits else (row, end, "end"))
    return places


def _chart(points: list, events: list, bandwidth: float, color="var(--accent)", bars=False,
           ghost=(), ghost_events=()) -> str:
    """Ratings as faint dots, with their 95% intervals if `bars` is set, their trend as a line, and
    changes in how training runs as dashed lines. `points` is a list of (generation, Elo, standard
    error) in order; `events` of (generation, label), each marking the first generation the change
    applies to. `ghost` holds another run's points, drawn faintly over the same generations, with
    their trend broken at `ghost_events`."""
    if not points:
        return "<p class='note'>No ratings yet.</p>"
    x0, x1 = points[0][0], max(points[-1][0], points[0][0] + 1)

    def shown(items: list) -> list:
        return [item for item in items if x0 <= item[0] <= x1]

    events = [(g, label) for g, label in events if x0 < g <= x1]
    cuts, ghost_cuts = [g for g, _ in events], [g for g, _ in ghost_events]
    trend, ghost_trend = _trend(points, cuts, bandwidth), shown(_trend(ghost, ghost_cuts, bandwidth))
    ghost = shown(ghost)
    intervals = [(g, elo - 1.96 * error, elo + 1.96 * error) for g, elo, error in points] if bars else []
    heights = [item[1] for item in (*points, *trend, *ghost, *ghost_trend)]
    heights += [end for _, *ends in intervals for end in ends]
    # At least 50 Elo high, and a little more than what there is to show.
    middle, half = (max(heights) + min(heights)) / 2, max(50, max(heights) - min(heights)) / 2 * 1.1
    lo, hi = middle - half, middle + half
    parts = []

    def x(g: float) -> float:
        return LEFT + (g - x0) / (x1 - x0) * (WIDTH - LEFT - RIGHT)

    # Each change has a dashed line just before the first generation it applies to.
    labels = [(x(g - 0.5), label) for g, label in events]
    places = _place_labels(labels)
    top = max(TOP, 4 + LABEL_ROW * (1 + max((row for row, *_ in places), default=0)))

    def y(elo: float) -> float:
        return top + (hi - elo) / (hi - lo) * (HEIGHT - top - BOTTOM)

    def curves(trend: list, cuts: list, **style):
        """A trend as one line in each stretch between changes."""
        for stretch in range(len(cuts) + 1):
            line = [f"{x(g):.1f},{y(elo):.1f}" for g, elo in trend if _stretch(g, cuts) == stretch]
            if len(line) > 1:
                parts.append(_tag("polyline", points=" ".join(line), fill="none", stroke_linejoin="round", **style))

    def dot(g: int, elo: float, tip: str, **style):
        parts.append(_tag("circle", f"<title>{tip}</title>", cx=x(g), cy=y(elo), **style))

    step = _nice_step((hi - lo) / 5)
    for i in range(math.floor(lo / step) + 1, math.ceil(hi / step)):
        at = y(i * step)
        parts.append(_tag("line", x1=LEFT, x2=WIDTH - RIGHT, y1=at, y2=at, stroke="var(--grid)"))
        parts.append(_tag("text", f"{i * step:.0f}", x=LEFT - 8, y=at + 4, text_anchor="end", font_size=12,
                          fill=MUTED))
    step = max(1, int(_nice_step((x1 - x0) / 10)))
    for g in range(math.ceil(x0 / step) * step, x1 + 1, step):
        parts.append(_tag("text", str(g), x=x(g), y=HEIGHT - 12, text_anchor="middle", font_size=12, fill=MUTED))
    for (line, label), (row, at, anchor) in zip(labels, places):
        parts.append(_tag("line", x1=line, x2=line, y1=top - 4, y2=HEIGHT - BOTTOM, stroke=MUTED,
                          stroke_dasharray="3 4"))
        parts.append(_tag("text", html.escape(label), x=at, y=12 + LABEL_ROW * row, text_anchor=anchor,
                          font_size=LABEL_SIZE, fill=MUTED))
    curves(ghost_trend, ghost_cuts, stroke=MUTED, stroke_opacity=".55", stroke_width=2, stroke_dasharray="6 4")
    for g, elo, _ in ghost:
        dot(g, elo, f"the other run, generation {g}: {elo:.0f}", r=2.6, fill=MUTED, fill_opacity=".45")
    for g, low, high in intervals:
        parts.append(_tag("line", x1=x(g), x2=x(g), y1=y(low), y2=y(high), stroke=color, stroke_opacity=".3",
                          stroke_width=2))
    for g, elo, error in points:
        tip = f"generation {g}: {elo:.0f} ± {1.96 * error:.0f}"
        dot(g, elo, tip, r=3.4 if bars else 2.6, fill=color, fill_opacity=".75" if bars else ".3")
    curves(trend, cuts, stroke=color, stroke_width=2.6, stroke_linecap="round")
    return f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="Elo by generation">{"".join(parts)}</svg>'


def _rated(anchors: list, opponent: str) -> list:
    """The results against an outside engine, as points of a chart."""
    return sorted((a["generation"], a["elo"], a["error"]) for a in anchors if a["opponent"] == opponent)


def _marked(state: dict) -> list:
    """The changes a run marks on its charts."""
    return [(event["generation"], event["label"]) for event in state["events"]]


def _outside_charts(state: dict, other: dict | None) -> str:
    """One chart for each outside engine, the one played last first, with run `other`'s results
    against the same engine behind this run's."""
    charts = []
    for opponent in dict.fromkeys(a["opponent"] for a in reversed(state["anchors"])):
        points = _rated(state["anchors"], opponent)
        ghost = _rated(other["anchors"], opponent) if other else []
        caption = "Dots with bars: each match and its 95% interval; line: the trend."
        # The other run is drawn only over this run's generations.
        if sum(points[0][0] <= g <= points[-1][0] for g, _, _ in ghost) > 1:
            caption += (
                f" Faint dashed line: run {html.escape(other['run'])} against the same engine at the same generations."
            )
        chart = _chart(points, _marked(state), bandwidth=10, color="var(--anchor)", bars=True,
                       ghost=ghost, ghost_events=_marked(other) if other else ())
        charts.append(
            f'<div class="chart"><h2>Against {html.escape(opponent)} (Elo difference)</h2>'
            f'{chart}<p class="cap">{caption}</p></div>'
        )
    return "".join(charts)


def _row(g: int, info: dict, rating: tuple | None) -> str:
    """A generation's line in the table."""
    match, result = info.get("match"), ""
    if match:
        wins, draws, losses = match["wins"], match["draws"], match["losses"]
        score = 100 * (wins + 0.5 * draws) / (wins + draws + losses)
        result = f"{wins}-{draws}-{losses} ({score:.1f}%)"
    loss = info.get("validation", {}).get("result_loss")
    apart = info.get("verify", {}).get("mean_logit_error")
    cells = (
        g,
        f"{rating[0]:.0f}" if rating else "",
        f"{1.96 * rating[1]:.0f}" if rating else "",
        result,
        f"{info.get('games', 0):,}",
        f"{info.get('positions', 0):,}",
        f"{info.get('games_per_second', 0):.1f}",
        "" if loss is None else f"{loss:.4f}",
        "" if apart is None else f"{apart:.3g}",
    )
    return f"<tr>{''.join(f'<td>{cell}</td>' for cell in cells)}</tr>"


def write(path: Path, engine: str, state: dict, ratings: dict, other: dict | None = None):
    """Writes a run's page, and its chart.svg beside it: the `state` of a run of `engine`, and its
    `ratings`, the Elo and the standard error of each player. `other` is the state of another run,
    whose results against the same outside engines are drawn faintly behind this run's."""
    generations = {int(g): info for g, info in state["generations"].items()}
    rated = {g: ratings[f"gen-{g:04d}"] for g in sorted(generations) if f"gen-{g:04d}" in ratings}
    points = [(g, elo, error) for g, (elo, error) in rated.items()]
    tiles = {
        "Generation": state["generation"],
        "Elo of the latest": f"{points[-1][1]:.0f}" if points else "–",
        "Self-play games": f"{sum(info.get('games', 0) for info in generations.values()):,}",
        "Training positions": f"{sum(info.get('positions', 0) for info in generations.values()):,}",
        "Hours of training": f"{state['seconds'] / 3600:.1f}",
    }
    chart = _chart(points, _marked(state), bandwidth=4)
    page = PAGE.format(
        engine=html.escape(engine),
        run=html.escape(state["run"]),
        updated=time.strftime("%Y-%m-%d %H:%M"),
        tiles="".join(f'<div class="tile"><b>{value}</b><span>{name}</span></div>' for name, value in tiles.items()),
        chart=chart,
        anchor_chart=_outside_charts(state, other),
        rows="".join(_row(g, generations[g], rated.get(g)) for g in sorted(generations, reverse=True)),
    )
    with replacing(path) as new:
        new.write_text(page, encoding="utf-8")
    if points:
        with replacing(path.with_name("chart.svg")) as new:
            new.write_text(PICTURE.format(width=WIDTH, height=HEIGHT, chart=chart), encoding="utf-8")
