"""Training records as the engine writes them (`.jqd`): 64 bytes a position, one after another.
engine/taida/src/data.rs says what they hold; the names below are where."""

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
LUCK = slice(56, 58)

# Flags: Black is to move, and what keeps a position out of training, as the loader does it: the
# side to move under jiang, a best move that captures, a proven score.
BLACK = 1
NOISY = 2 | 4 | 8
# A result is for the side to move: 0 for a loss, 1 for a draw, 2 for a win, or not known.
UNKNOWN = 255


def read_records(path: Path) -> np.ndarray:
    """A file's records, one row each; a partial one at the end is left out."""
    data = np.fromfile(path, dtype=np.uint8)
    return data[: len(data) - len(data) % RECORD_SIZE].reshape(-1, RECORD_SIZE)


def quiet(records: np.ndarray) -> np.ndarray:
    """The records that train a network: the others hang on the next move or are proven."""
    return records[(records[:, FLAGS] & NOISY) == 0]


def count_records(path: Path) -> int:
    """How many records a file holds."""
    return path.stat().st_size // RECORD_SIZE


def first_records(path: Path) -> np.ndarray:
    """The first record of every game in a file: that of ply 0."""
    records = read_records(path)
    return records[(records[:, PLY] == 0).all(1)]


def count_games(path: Path) -> int:
    """How many games a file holds, none if there is no such file."""
    return len(first_records(path)) if path.exists() else 0


def game_results(path: Path) -> dict:
    """How many of a file's games Red won, were drawn and Black won."""
    first = first_records(path)
    known = first[first[:, RESULT] != UNKNOWN]
    result, black = known[:, RESULT], (known[:, FLAGS] & BLACK) != 0
    red = np.where(black, 2 - result, result)
    return {
        "red_wins": int(np.count_nonzero(red == 2)),
        "draws": int(np.count_nonzero(red == 1)),
        "black_wins": int(np.count_nonzero(red == 0)),
    }
