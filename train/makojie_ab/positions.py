"""Records decoded into what the teacher sees, on whatever device they are: positions as the side to
move sees them, what is to be learned from them, and how their pieces bear on each other."""

from __future__ import annotations

from functools import cache
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from . import records as r

SCORE_PER_LOGIT = 400.0

ROWS, COLUMNS, POINTS = 10, 9, 90
# A piece's code is its type, plus this if it is the opponent's.
OTHERS = 8
GENERAL, ADVISOR, ELEPHANT, HORSE, CHARIOT, CANNON, SOLDIER, DARK = range(8)
# What a dark piece on each point moves as: the Xiangqi piece that starts there.
BACK_ROW = (CHARIOT, HORSE, ELEPHANT, ADVISOR, GENERAL, ADVISOR, ELEPHANT, HORSE, CHARIOT)
CANNONS, SOLDIERS = (1, 7), (0, 2, 4, 6, 8)

# How a pair of pieces is described to attention, besides the offset: on no common line, or on one
# with 0, 1, 2 or more pieces between them (5), times whether each attacks the other (4).
OFFSETS = (2 * ROWS - 1) * (2 * COLUMNS - 1)
BEARINGS = 5 * 4


class Position(NamedTuple):
    """Positions as the side to move sees them, the board turned so that its own pieces start on
    the lowest rows. Tokens are padded to the most pieces any position of the batch has."""

    code: torch.Tensor  # each piece's type, plus OTHERS for the opponent's
    row: torch.Tensor
    column: torch.Tensor
    present: torch.Tensor  # which tokens are pieces, not padding
    occupied: torch.Tensor  # 1 on every occupied point, by row and column
    pools: torch.Tensor  # how many of each type but the General the two pools hold, own first
    pieces: torch.Tensor
    own_dark: torch.Tensor
    other_dark: torch.Tensor
    limit: torch.Tensor


class Targets(NamedTuple):
    """What a teacher learns from positions."""

    value: torch.Tensor  # the search's expected score
    result: torch.Tensor  # less the luck of the later reveals, which leaves its average alone
    has_result: torch.Tensor
    mover: torch.Tensor  # the best move's piece, as a token
    destination: torch.Tensor  # its point, as the side to move sees the board
    has_move: torch.Tensor


def little_endian(data: torch.Tensor) -> torch.Tensor:
    """The unsigned numbers whose bytes are the last dimension of `data`."""
    return sum(data[..., i].long() << (8 * i) for i in range(data.shape[-1]))


def signed16(data: torch.Tensor) -> torch.Tensor:
    """The signed 16-bit numbers whose two bytes are the last dimension of `data`."""
    value = little_endian(data)
    return torch.where(value > 32767, value - 65536, value).float()


def searched_value(records: torch.Tensor) -> torch.Tensor:
    """The expected score each record's search came to."""
    return torch.sigmoid(signed16(records[:, r.SCORE]) / SCORE_PER_LOGIT)


def occupied_points(records: torch.Tensor) -> torch.Tensor:
    """1 for every occupied point of every record, in point order."""
    bits = torch.arange(8, device=records.device, dtype=torch.uint8)
    return ((records[:, r.OCCUPIED, None] >> bits) & 1).flatten(1)[:, :POINTS]


def by_pieces(records: torch.Tensor) -> torch.Tensor:
    """The order of the records by their number of pieces, so that few tokens are padding when
    they are then cut into parts."""
    return torch.argsort(occupied_points(records).sum(1))


def seen_with(records: torch.Tensor, knowledge: torch.Tensor) -> torch.Tensor:
    """The records with their pools changed so that the side to move knows what `knowledge` says
    (0 what it knows, 1 what its opponent does, 2 what a spectator does)."""
    pools = records[:, r.POOLS].view(-1, 4, 4)
    pools = torch.where((knowledge == 1)[:, None, None], pools[:, [1, 0, 3, 2]], pools)
    pools = torch.where((knowledge == 2)[:, None, None], pools[:, [0, 0, 2, 2]], pools)
    seen = records.clone()
    seen[:, r.POOLS] = pools.flatten(1)
    return seen


def decode(records: torch.Tensor, mirror: torch.Tensor | None = None) -> Position:
    """The positions of records, as their sides to move know them. `mirror` says which to turn
    left to right."""
    n, device = len(records), records.device
    black = (records[:, r.FLAGS] & r.BLACK).bool()
    occupied = occupied_points(records)
    pieces = occupied.sum(1, dtype=torch.long)
    most = int(pieces.max())
    # The occupied points in order, and the nibble of each: the type, and 8 for a Black piece.
    points = torch.argsort(occupied, dim=1, descending=True, stable=True)[:, :most]
    pairs = records[:, r.PIECES]
    nibbles = torch.stack([pairs & 15, pairs >> 4], 2).flatten(1)[:, :most].long()
    present = torch.arange(most, device=device)[None] < pieces[:, None]
    code = nibbles ^ (black.long() * OTHERS)[:, None]
    row, column = points // COLUMNS, points % COLUMNS
    row = torch.where(black[:, None], ROWS - 1 - row, row)
    board = occupied.view(n, ROWS, COLUMNS)
    board = torch.where(black[:, None, None], board.flip(1), board)
    if mirror is not None:
        column = torch.where(mirror[:, None], COLUMNS - 1 - column, column)
        board = torch.where(mirror[:, None, None], board.flip(2), board)

    # Four pools are stored: Red's as Red and as Black knows it, Black's as Black and as Red does.
    stored = little_endian(records[:, r.POOLS].view(n, 4, 4))
    pools = torch.where(black[:, None], stored[:, [2, 1]], stored[:, [0, 3]])
    counts = torch.stack([(pools >> (4 * kind)) & 15 for kind in range(ADVISOR, DARK)], 2).flatten(1)

    dark = (code & 7 == DARK) & present
    return Position(
        code, row, column, present, board, counts, pieces,
        own_dark=(dark & (code < OTHERS)).sum(1),
        other_dark=(dark & (code >= OTHERS)).sum(1),
        limit=(records[:, r.LIMIT].long() // 10).clamp(max=12),
    )


def targets(records: torch.Tensor, position: Position, mirror: torch.Tensor) -> Targets:
    """What records say about their positions, decoded with the same `mirror`."""
    black = (records[:, r.FLAGS] & r.BLACK).bool()

    def seen(point):
        """A point as the side to move sees the board."""
        row, column = point // COLUMNS, point % COLUMNS
        row = torch.where(black, ROWS - 1 - row, row)
        return row, torch.where(mirror, COLUMNS - 1 - column, column)

    move = little_endian(records[:, r.BEST_MOVE])
    (row, column), (to_row, to_column) = seen(move & 127), seen(move >> 7 & 127)
    moves = (position.row == row[:, None]) & (position.column == column[:, None]) & position.present
    has_result = records[:, r.RESULT] != r.UNKNOWN
    result = records[:, r.RESULT].float() / 2 - signed16(records[:, r.LUCK]) / r.LUCK_UNIT
    return Targets(
        value=searched_value(records),
        result=torch.where(has_result, result, 0.5),
        has_result=has_result,
        mover=moves.long().argmax(1),
        destination=to_row * COLUMNS + to_column,
        has_move=moves.any(1) & (move != 0),
    )


class Geometry(NamedTuple):
    """What two points are to each other, whatever stands on them, by `from * POINTS + to`; and
    for every point, `start`, what a dark piece on it moves as."""

    offset: torch.Tensor
    line: torch.Tensor  # 1 if both are on one row, 2 on one column, else 0
    # The point that has to be empty for a Horse's or an Elephant's step, or POINTS for others.
    blocker: torch.Tensor
    # Bit c: a piece of code c attacks one from the other. Chariots and Cannons are not in it.
    steps: torch.Tensor
    start: torch.Tensor


@cache
def geometry(device: torch.device) -> Geometry:
    row, column = np.divmod(np.arange(POINTS), COLUMNS)
    from_row, from_column = row[:, None], column[:, None]
    down, across = row - from_row, column - from_column
    far, wide = np.abs(down), np.abs(across)
    line = np.where(far + wide == 0, 0, np.where(far == 0, 1, np.where(wide == 0, 2, 0)))
    beside_row = from_row + np.where(far == 2, np.sign(down), 0)
    beside_column = from_column + np.where(wide == 2, np.sign(across), 0)
    jump = (np.minimum(far, wide) >= 1) & (np.maximum(far, wide) == 2)
    blocker = np.where(jump, beside_row * COLUMNS + beside_column, POINTS)
    sideways = (far == 0) & (wide == 1)
    stepping = {
        GENERAL: far + wide == 1,
        ADVISOR: far * wide == 1,
        ELEPHANT: (far == 2) & (wide == 2),
        HORSE: far * wide == 2,
    }
    steps = sum(at << kind | at << (kind + OTHERS) for kind, at in stepping.items())
    steps |= ((down == 1) & (wide == 0) | sideways & (from_row >= 5)) << SOLDIER
    steps |= ((down == -1) & (wide == 0) | sideways & (from_row <= 4)) << (SOLDIER + OTHERS)

    start = np.zeros((ROWS, COLUMNS), dtype=np.int64)
    start[[0, ROWS - 1]] = BACK_ROW
    start[np.ix_((2, 7), CANNONS)] = CANNON
    start[np.ix_((3, 6), SOLDIERS)] = SOLDIER
    offset = (down + ROWS - 1) * (2 * COLUMNS - 1) + across + COLUMNS - 1
    pairs = [torch.from_numpy(x.astype(np.int32).reshape(-1)).to(device) for x in (offset, line, blocker, steps)]
    return Geometry(*pairs, start=torch.from_numpy(start.reshape(-1)).to(device))


def relations(p: Position) -> tuple[torch.Tensor, torch.Tensor]:
    """For every pair of tokens, the offset from the first to the second and how they bear on
    each other, as indices; the token of the pools and counters, the first, has its own."""
    n, tokens = p.row.shape
    known = geometry(p.row.device)
    point = p.row * COLUMNS + p.column
    pair = (point[:, :, None] * POINTS + point[:, None]).view(-1)
    offset, line, blocker, steps = (table[pair].view(n, tokens, tokens) for table in known[:4])

    # How many pieces two on one line are apart: along a row their tokens follow each other, as
    # tokens come in the order of the points; along a column, by a running count.
    slot = torch.arange(tokens, dtype=torch.int32, device=point.device)
    above = p.occupied.cumsum(1, dtype=torch.int32).view(n, POINTS).gather(1, point)
    apart = torch.where(line == 1, slot[None] - slot[:, None], above[:, None] - above[:, :, None]).abs()
    line = torch.where(line == 0, 0, apart.clamp(max=4))

    kind = p.code & 7
    role = torch.where(kind == DARK, known.start[point], kind)
    code = (role + (p.code & OTHERS)).int()
    free = F.pad(p.occupied.view(n, POINTS), (0, 1)).gather(1, blocker.view(n, -1).long()).view_as(line) == 0
    attacks = (
        (steps >> code[:, :, None] & 1).bool() & free
        | (role == CHARIOT)[:, :, None] & (line == 1)
        | (role == CANNON)[:, :, None] & (line == 2)
    ).int()
    bearing = line * 4 + attacks * 2 + attacks.transpose(1, 2)
    return F.pad(offset, (1, 0, 1, 0), value=OFFSETS), F.pad(bearing, (1, 0, 1, 0), value=BEARINGS)
