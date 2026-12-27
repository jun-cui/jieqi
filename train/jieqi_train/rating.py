"""Elo ratings of the generations from their match results (Bradley-Terry, draws as half points)."""

from __future__ import annotations

import math

import numpy as np

K = math.log(10) / 400


def fit(matches: list[dict], anchor: str, ridge: float = 1e-6) -> dict[str, tuple[float, float]]:
    """Ratings and standard errors of every player in `matches`, a list of dicts with keys `a`,
    `b`, `wins`, `draws`, `losses` (from `a`'s side). `anchor` is fixed at 0. The `ridge`, next to
    nothing, keeps the ratings of players that no match connects to it where they are."""
    players = sorted({m["a"] for m in matches} | {m["b"] for m in matches} | {anchor})
    if players == [anchor]:
        return {anchor: (0.0, 0.0)}
    index = {p: i for i, p in enumerate(players)}
    n = len(players)
    r = np.zeros(n)
    free = [i for i in range(n) if players[i] != anchor]
    # Newton's method on the log-likelihood, which has one maximum.
    for _ in range(100):
        grad = np.zeros(n)
        hess = np.zeros((n, n))
        for m in matches:
            i, j = index[m["a"]], index[m["b"]]
            games = m["wins"] + m["draws"] + m["losses"]
            score = m["wins"] + 0.5 * m["draws"]
            p = 1.0 / (1.0 + math.exp(-K * (r[i] - r[j])))
            g = K * (score - games * p)
            h = K * K * games * p * (1 - p)
            grad[i] += g
            grad[j] -= g
            hess[i, i] -= h
            hess[j, j] -= h
            hess[i, j] += h
            hess[j, i] += h
        curvature = ridge * np.eye(len(free)) - hess[np.ix_(free, free)]
        step = np.clip(np.linalg.solve(curvature, grad[free]), -400, 400)
        r[free] += step
        if np.max(np.abs(step)) < 1e-6:
            break
    errors = np.zeros(n)
    errors[free] = np.sqrt(np.diag(np.linalg.inv(curvature)))
    return {p: (float(r[index[p]]), float(errors[index[p]])) for p in players}


def elo_of(score: float) -> float:
    """The Elo difference at which a player is expected to score `score` (0 < score < 1)."""
    return -400 * math.log10(1 / score - 1)


def match_elo(wins: int, draws: int, losses: int):
    """The Elo difference a single match shows, with a 95% interval half-width."""
    n = wins + draws + losses
    if n == 0:
        return 0.0, float("inf")
    s = (wins + 0.5 * draws) / n
    s = min(max(s, 0.5 / n), 1 - 0.5 / n)
    var = (wins * (1 - s) ** 2 + draws * (0.5 - s) ** 2 + losses * s**2) / n
    se = math.sqrt(var / n)
    lo = min(max(s - 1.96 * se, 1e-6), 1 - 1e-6)
    hi = min(max(s + 1.96 * se, 1e-6), 1 - 1e-6)
    return elo_of(s), (elo_of(hi) - elo_of(lo)) / 2
