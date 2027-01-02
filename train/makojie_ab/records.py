"""Training records as the engine writes them (`.jqd`): 64 bytes a position, one after another.
engine/makojie-ab/src/data.rs says what they hold; the names below are where."""

from __future__ import annotations

from pathlib import Path

import numpy as np

RECORD_SIZE = 64

# The bytes of a record.
OCCUPIED = slice(0, 12)
PIECES = slice(12, 28)
POOLS = slice(28, 44)
FLAGS = 44
LIMIT = 45
PLY = slice(46, 48)
SCORE = slice(48, 50)
RESULT = 50
DEPTH = 51
BEST_MOVE = slice(52, 54)
LENGTH = slice(54, 56)
LUCK = slice(56, 58)

# Flags: Black is to move, and what keeps a position out of training, as the loader does it: the
# side to move under jiang, a best move that captures, a proven score.
BLACK = 1
NOISY = 2 | 4 | 8
# The position comes from inside a search.
SAMPLE = 128
# One point of luck.
LUCK_UNIT = 10_000
# A result is for the side to move: 0 for a loss, 1 for a draw, 2 for a win, or not known.
UNKNOWN = 255


def read_records(path: Path) -> np.ndarray:
    """A file's records, one row each; a partial one at the end is left out."""
    data = np.fromfile(path, dtype=np.uint8)
    return data[: len(data) - len(data) % RECORD_SIZE].reshape(-1, RECORD_SIZE)


def is_quiet(records: np.ndarray) -> np.ndarray:
    """Which records train a network: the others hang on the next move or are proven."""
    return (records[:, FLAGS] & NOISY) == 0


def quiet(records: np.ndarray) -> np.ndarray:
    """The records that train a network."""
    return records[is_quiet(records)]


def is_sample(records: np.ndarray) -> np.ndarray:
    """Which records come from inside a search, not from a game."""
    return (records[:, FLAGS] & SAMPLE) != 0


def signed16(records: np.ndarray, field: slice) -> np.ndarray:
    """The signed 16-bit numbers in a field of two bytes."""
    return records[:, field].copy().view("<i2")[:, 0].astype(float)


def unsigned16(records: np.ndarray, field: slice) -> np.ndarray:
    """The unsigned 16-bit numbers in a field of two bytes."""
    return records[:, field].copy().view("<u2")[:, 0].astype(int)


def is_last(records: np.ndarray) -> np.ndarray:
    """Which records are the last of a game."""
    return ~is_sample(records) & (unsigned16(records, PLY) + 1 == unsigned16(records, LENGTH))


def futures(records: np.ndarray, judged: np.ndarray, trust: float) -> np.ndarray:
    """How the games of a file went on from each of their positions, as an expected score of its
    mover. `judged` has an opinion of each position, or no number. From a position, the share
    1 - `trust` goes to the opinion of the next one and the rest to how the game went on from
    there, or all of it if there is no such opinion, and at the end stands the result; the luck of
    a reveal between the two is taken out."""
    out = np.full(len(records), np.nan, dtype=np.float32)
    at = np.flatnonzero(~is_sample(records) & (records[:, RESULT] != UNKNOWN))
    games = records[at]
    # Everything as Red sees it; the luck is that of all reveals from a position on.
    side = np.where((games[:, FLAGS] & BLACK) != 0, -1.0, 1.0)
    judged = 0.5 + side * (judged[at] - 0.5)
    luck = side * signed16(games, LUCK) / LUCK_UNIT
    future = 0.5 + side * (games[:, RESULT] / 2 - 0.5) - luck
    # Backwards from the ends of the games, which stay as they are, a ply at a time in all of them.
    # (A game cut short by a session that was killed ends where the plies break off.)
    ends = np.flatnonzero(is_last(games) | np.append(np.diff(unsigned16(games, PLY)) != 1, True))
    left = ends[np.searchsorted(ends, np.arange(len(games)))] - np.arange(len(games))
    order = np.argsort(left, kind="stable")
    for here in np.split(order, np.flatnonzero(np.diff(left[order])) + 1)[1:]:
        after = here + 1
        mixed = (1 - trust) * judged[after] + trust * future[after]
        future[here] = np.where(np.isnan(judged[after]), future[after], mixed) - (luck[here] - luck[after])
    out[at] = 0.5 + side * (future - 0.5)
    return out


def with_futures(records: np.ndarray, futures: np.ndarray) -> np.ndarray:
    """The records with how their games went on in the place of the results: what is taken off a
    result, the luck, becomes all that makes the difference."""
    records, known = records.copy(), ~np.isnan(futures)
    off = np.round((records[known, RESULT] / 2 - futures[known]) * LUCK_UNIT)
    records[known, LUCK] = off.astype("<i2")[:, None].view(np.uint8)
    return records


def count_records(path: Path) -> int:
    """How many records a file holds."""
    return path.stat().st_size // RECORD_SIZE


def count_games(path: Path) -> int:
    """How many games a file holds, none if there is no such file."""
    return int(np.count_nonzero(is_last(read_records(path)))) if path.exists() else 0


def game_results(path: Path) -> dict:
    """How many of a file's games Red won, were drawn and Black won."""
    records = read_records(path)
    last = records[is_last(records)]
    result, black = last[:, RESULT], (last[:, FLAGS] & BLACK) != 0
    red = np.where(black, 2 - result, result)
    return {
        "red_wins": int(np.count_nonzero(red == 2)),
        "draws": int(np.count_nonzero(red == 1)),
        "black_wins": int(np.count_nonzero(red == 0)),
    }
