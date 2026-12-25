"""The teacher: a transformer that learns from the run's self-play games much more than the
engine's own network can, which has to be small enough to be evaluated millions of times a
second, and that then writes the lessons (`write_lessons`) which that network is trained on.

Its tokens are the pieces on the board, and one more for the pools and the counters. For every
pair of pieces, attention is told the offset from one to the other and how they bear on each
other: whether they stand on one line and with how many pieces between them, and whether each
attacks the other. From every position of a game it learns the search's score, the game's result
and the search's best move; the last is only there for what it teaches the layers they share.

The first of a run learns in two rounds. A search's score says a lot about its position, but it
repeats what the network that searched believes: that a small edge wins an endgame, say. The
result has no such habits, but it is one coin toss for a whole game. After the first round, the
teacher's opinion of the result less its opinion of the score is what such searches get wrong on
average in such a position. In the second round, a new teacher that starts as a copy of the first
learns the result from every search's score, corrected by that much.

Every later teacher starts as a copy of the last one, and learns for one more round from the games
played since that one began to teach. The networks that searched there had learned its opinions,
so there are no older habits to correct: a search now sees further than its teacher does, and
the target is its score, with a little of the last teacher's opinion, which is steadier.

A lesson is the teacher's opinion of a position's result. The first teacher also learned to guess
what the recorded searches say, so where one of them found something beyond that guess, half of it
is added. A later teacher's guesses are of better searches than most of the recorded ones, whose
habits would come back in with what they found, so its lessons are its plain opinions.

Records (engine/taida/src/data.rs) are decoded on the GPU, where all of them stay while it
trains, so that the CPU is free to play games.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .loader import RECORD_SIZE

SCORE_PER_LOGIT = 400.0
# A lesson's score stays far from those of proven kills.
MOST = 8000
# The share of a search's score in what a later teacher learns from it.
SEARCH_SHARE = 0.8
# Flags of a record (its byte 44) that keep it out of training, as the loader does: the side to
# move under jiang, a best move that captures, a proven score.
NOISY = 2 | 4 | 8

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
# The counters' embedding: pieces on the board (0 to 32), the two sides' dark pieces (0 to 15
# each), and the count toward the natural move limit in tens (0 to 12).
PIECES_AT, OWN_DARK_AT, OTHER_DARK_AT, LIMIT_AT, COUNTERS = 0, 33, 49, 65, 78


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


def occupied_points(records: torch.Tensor) -> torch.Tensor:
    """1 for every occupied point of every record, in point order."""
    bits = torch.arange(8, device=records.device, dtype=torch.uint8)
    return ((records[:, :12, None] >> bits) & 1).flatten(1)[:, :POINTS]


def by_pieces(records: torch.Tensor) -> torch.Tensor:
    """The order of the records by their number of pieces, so that few tokens are padding when
    they are then cut into parts."""
    return torch.argsort(occupied_points(records).sum(1))


def decode(records: torch.Tensor, knowledge: torch.Tensor | None = None, mirror: torch.Tensor | None = None) -> Position:
    """The positions of records. `knowledge` says whose pools to see each with (0 the side to
    move's, 1 the opponent's, 2 a spectator's) and `mirror` which to turn left to right."""
    n, device = len(records), records.device
    black = (records[:, 44] & 1).bool()
    occupied = occupied_points(records)
    pieces = occupied.sum(1, dtype=torch.long)
    most = int(pieces.max())
    # The occupied points in order, and the nibble of each: the type, and 8 for a Black piece.
    points = torch.argsort(occupied, dim=1, descending=True, stable=True)[:, :most]
    nibbles = torch.stack([records[:, 12:28] & 15, records[:, 12:28] >> 4], 2).flatten(1)[:, :most].long()
    present = torch.arange(most, device=device)[None] < pieces[:, None]
    code = nibbles ^ (black.long() * OTHERS)[:, None]
    row, column = points // COLUMNS, points % COLUMNS
    row = torch.where(black[:, None], ROWS - 1 - row, row)
    board = occupied.view(n, ROWS, COLUMNS)
    board = torch.where(black[:, None, None], board.flip(1), board)
    if mirror is not None:
        column = torch.where(mirror[:, None], COLUMNS - 1 - column, column)
        board = torch.where(mirror[:, None, None], board.flip(2), board)

    # Of the four stored pools (Red's as Red and as Black knows it, Black's as Black and as Red
    # knows it), the two that each view sees: Red's, then Black's.
    stored = little_endian(records[:, 28:44].view(n, 4, 4))
    red_view, black_view, spectator = stored[:, [0, 3]], stored[:, [1, 2]], stored[:, [0, 2]]
    pools = torch.where(black[:, None], black_view, red_view)
    if knowledge is not None:
        others = torch.where(black[:, None], red_view, black_view)
        pools = torch.where((knowledge == 1)[:, None], others, pools)
        pools = torch.where((knowledge == 2)[:, None], spectator, pools)
    pools = torch.where(black[:, None], pools.flip(1), pools)
    counts = torch.stack([(pools >> (4 * kind)) & 15 for kind in range(ADVISOR, DARK)], 2).flatten(1)

    dark = (code & 7 == DARK) & present
    return Position(
        code, row, column, present, board, counts, pieces,
        own_dark=(dark & (code < OTHERS)).sum(1),
        other_dark=(dark & (code >= OTHERS)).sum(1),
        limit=(records[:, 45].long() // 10).clamp(max=12),
    )


def targets(records: torch.Tensor, position: Position, mirror: torch.Tensor) -> Targets:
    """What records say about their positions, decoded with the same `mirror`."""
    black = (records[:, 44] & 1).bool()

    def seen(point):
        """A point as the side to move sees the board."""
        row, column = point // COLUMNS, point % COLUMNS
        row = torch.where(black, ROWS - 1 - row, row)
        return row, torch.where(mirror, COLUMNS - 1 - column, column)

    move = little_endian(records[:, 52:54])
    (row, column), (to_row, to_column) = seen(move & 127), seen(move >> 7 & 127)
    moves = (position.row == row[:, None]) & (position.column == column[:, None]) & position.present
    has_result = records[:, 50] <= 2
    result = records[:, 50].float() / 2 - signed16(records[:, 56:58]) / 10000
    return Targets(
        value=torch.sigmoid(signed16(records[:, 48:50]) / SCORE_PER_LOGIT),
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


@lru_cache(maxsize=None)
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
    rank = p.occupied.cumsum(1, dtype=torch.int32).view(n, POINTS).gather(1, point)
    apart = torch.where(line == 1, slot[None] - slot[:, None], rank[:, None] - rank[:, :, None]).abs()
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


def norm(x: torch.Tensor) -> torch.Tensor:
    """Each row (the last dimension) of `x` with its mean taken off and scaled to unit variance."""
    if torch.is_grad_enabled():
        return F.layer_norm(x, x.shape[-1:])
    # The same thing, and up to four times faster on a GPU as long as nothing goes backward.
    return F.group_norm(x.reshape(-1, 1, x.shape[-1]), 1).view(x.shape)


class Layer(nn.Module):
    """Attention among a position's tokens, then a small network on each of them, both added to
    their input."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.attend = nn.Linear(width, 3 * width, bias=False)
        self.gather = nn.Linear(width, width, bias=False)
        self.widen = nn.Linear(width, 2 * width, bias=False)
        self.narrow = nn.Linear(2 * width, width, bias=False)
        self.sharpness = nn.Parameter(torch.full((heads, 1, 1), 2.0))
        self.relation_scale = nn.Parameter(torch.ones(heads, 1, 1))
        for linear in (self.attend, self.widen):
            nn.init.normal_(linear.weight, std=width**-0.5)
        for linear in (self.gather, self.narrow):
            nn.init.zeros_(linear.weight)

    def forward(self, x: torch.Tensor, relation: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        """`relation` is what each head adds for every pair of tokens, `padding` marks the tokens
        nobody attends to."""

        def linear(layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, layer.weight.to(x.dtype))

        n, tokens, width = x.shape
        size = width // self.heads
        qkv = linear(self.attend, norm(x)).view(n, tokens, 3, self.heads, size)
        q, k = norm(qkv[:, :, :2]).permute(2, 0, 3, 1, 4)
        v = qkv[:, :, 2].transpose(1, 2)
        # Written out because PyTorch's fused attention is several times slower on this GPU.
        scale = (self.sharpness / size).to(x.dtype)
        affinity = (q * scale) @ k.transpose(2, 3) + (relation * self.relation_scale).to(x.dtype)
        mixed = torch.softmax(affinity.masked_fill(padding, -1e4), -1) @ v
        x = x + linear(self.gather, mixed.transpose(1, 2).reshape(n, tokens, width))
        return x + linear(self.narrow, F.relu(linear(self.widen, norm(x))).square())


class Teacher(nn.Module):
    """The transformer. Its opinions are logits of the expected score of the side to move: what a
    search would say of the position, and how the game would end."""

    def __init__(self, width: int = 384, layers: int = 6, heads: int = 6):
        super().__init__()
        self.shape = {"width": width, "layers": layers, "heads": heads}
        self.piece = nn.Embedding(2 * OTHERS * POINTS, width)
        self.kind = nn.Embedding(2 * OTHERS, width)
        self.point = nn.Embedding(POINTS, width)
        self.pool = nn.Embedding(12 * 6, width)
        self.counter = nn.Embedding(COUNTERS, width)
        for table in (self.piece, self.kind, self.point, self.pool, self.counter):
            nn.init.normal_(table.weight, std=0.3)
        self.offset = nn.Parameter(torch.zeros(OFFSETS + 1, heads))
        self.bearing = nn.Parameter(torch.zeros(BEARINGS + 1, heads))
        self.layers = nn.ModuleList(Layer(width, heads) for _ in range(layers))
        self.summary = nn.Linear(2 * width, width)
        self.opinions = nn.Linear(width, 2)
        self.mover = nn.Linear(width, 1)
        self.destination = nn.Linear(width, POINTS)
        for head in (self.opinions, self.mover, self.destination):
            nn.init.zeros_(head.weight)
        nn.init.zeros_(self.opinions.bias)
        self.register_buffer("pool_at", torch.arange(12) * 6, persistent=False)

    def tokens(self, p: Position) -> torch.Tensor:
        """The last layer's tokens, the one of the pools and counters first."""
        point = p.row * COLUMNS + p.column
        pieces = self.piece(p.code * POINTS + point) + self.kind(p.code) + self.point(point)
        counters = torch.stack(
            [PIECES_AT + p.pieces, OWN_DARK_AT + p.own_dark, OTHER_DARK_AT + p.other_dark, LIMIT_AT + p.limit], 1
        )
        rest = self.pool(p.pools.clamp(max=5) + self.pool_at).sum(1) + self.counter(counters).sum(1)
        x = torch.cat([rest[:, None], pieces], 1).to(torch.bfloat16)
        offset, bearing = relations(p)
        relation = (F.embedding(offset, self.offset) + F.embedding(bearing, self.bearing)).permute(0, 3, 1, 2)
        padding = ~F.pad(p.present, (1, 0), value=True)[:, None, None]
        for layer in self.layers:
            x = layer(x, relation, padding)
        return norm(x).float()

    def judge(self, p: Position, x: torch.Tensor) -> torch.Tensor:
        """The two opinions, from the last layer's tokens."""
        mean = (x[:, 1:] * p.present[:, :, None]).sum(1) / p.pieces[:, None]
        return self.opinions(F.relu(self.summary(torch.cat([x[:, 0], mean], 1)))) * 4

    def forward(self, p: Position) -> torch.Tensor:
        return self.judge(p, self.tokens(p))

    def loss(self, p: Position, t: Targets, result_weight: float, move_weight: float) -> torch.Tensor:
        """How far the opinions, and the best move's guess, are from a batch's targets."""
        x = self.tokens(p)
        opinions = self.judge(p, x)
        value = F.binary_cross_entropy_with_logits(opinions[:, 0], t.value)
        result = F.binary_cross_entropy_with_logits(opinions[:, 1], t.result, reduction="none")
        pieces = x[:, 1:]
        mover = self.mover(pieces)[..., 0].masked_fill(~p.present | (p.code >= OTHERS), -1e4)
        destination = self.destination(pieces[torch.arange(len(x), device=x.device), t.mover])
        move = F.cross_entropy(mover, t.mover, reduction="none")
        move = move + F.cross_entropy(destination, t.destination, reduction="none")
        return value + result_weight * (result * t.has_result).mean() + move_weight * (move * t.has_move).mean()


@dataclass
class TeacherSettings:
    """How a teacher trains: Muon for the layers' matrices, Adam for everything else, both
    learning rates rising over `warmup` steps and falling along a cosine to a hundredth."""

    steps: int = 12000
    batch_size: int = 4096
    # A batch's gradient is summed over parts of it, each of positions with about as many pieces.
    parts: int = 4
    lr: float = 0.02
    lr_rest: float = 2e-3
    warmup: int = 200
    result_weight: float = 0.2
    move_weight: float = 0.05
    knowledge: tuple = (0.6, 0.25, 0.15)
    seed: int = 1
    checkpoint_seconds: float = 120.0
    log_every: int = 500


def make_optimizers(teacher: Teacher, settings: TeacherSettings) -> list[torch.optim.Optimizer]:
    matrices = [p for p in teacher.layers.parameters() if p.ndim == 2]
    chosen = {id(p) for p in matrices}
    rest = [p for p in teacher.parameters() if id(p) not in chosen]
    return [
        torch.optim.Muon(matrices, lr=settings.lr, weight_decay=0.01, momentum=0.95, nesterov=True),
        torch.optim.Adam(rest, lr=settings.lr_rest, betas=(0.9, 0.98), eps=1e-10),
    ]


def quiet(records: np.ndarray) -> np.ndarray:
    """The records that train a network: the others hang on the next move or are proven."""
    return records[(records[:, 44] & NOISY) == 0]


def read_records(path: Path) -> np.ndarray:
    """A file's records, one row each; a partial one at the end is left out."""
    data = np.fromfile(path, dtype=np.uint8)
    return data[: len(data) - len(data) % RECORD_SIZE].reshape(-1, RECORD_SIZE)


def load_records(files: list[Path], device: torch.device, most: int, seed: int = 0) -> torch.Tensor:
    """The quiet records of files, on `device`. If the files hold more than `most` records, quiet
    or not, only a random share of them, as large as if `most` were kept."""
    share = most / max(1, sum(path.stat().st_size // RECORD_SIZE for path in files))
    generator = np.random.default_rng(seed)
    parts = []
    for path in files:
        records = quiet(read_records(path))
        if share < 1:
            records = records[generator.random(len(records)) < share]
        parts.append(torch.from_numpy(records))
    return torch.cat(parts).to(device)


def deal(records: torch.Tensor, settings: TeacherSettings, generator: torch.Generator):
    """Batches without end, each as a list of its parts. Every record comes once, in random
    order, before any comes again."""
    together = 4  # batches sorted by pieces at once: the more, the less padding
    size = min(together * settings.batch_size, len(records))
    order, at = None, 0
    while True:
        if order is None or at + size > len(records):
            order, at = torch.randperm(len(records), device=records.device, generator=generator), 0
        dealt = records[order[at : at + size]]
        at += size
        parts = dealt[by_pieces(dealt)].chunk(together * settings.parts)
        for i in range(together):
            yield parts[i::together]


def further_round(settings: TeacherSettings) -> TeacherSettings:
    """How a teacher trains that starts as a copy of another: at half the learning rates, and with
    a target for the result that is as good as the search's score."""
    return replace(settings, lr=settings.lr / 2, lr_rest=settings.lr_rest / 2, result_weight=1.0)


def corrected(target: Targets, first: torch.Tensor) -> Targets:
    """The targets of the second round: the result is the search's score, corrected by what the
    first round's teacher, whose opinions `first` are, thinks such searches get wrong."""
    result = torch.sigmoid(torch.logit(target.value) + first[:, 1] - first[:, 0])
    return target._replace(result=result, has_result=torch.ones_like(target.has_result))


def seen_further(target: Targets, last: torch.Tensor) -> Targets:
    """The targets of a later teacher, from searches by networks that the last one taught, whose
    opinions `last` are."""
    result = SEARCH_SHARE * target.value + (1 - SEARCH_SHARE) * torch.sigmoid(last[:, 1])
    return target._replace(result=result, has_result=torch.ones_like(target.has_result))


def train_teacher(
    teacher: Teacher,
    records: torch.Tensor,
    settings: TeacherSettings,
    checkpoint: Path,
    before: Teacher | None = None,
    retarget: Callable[[Targets, torch.Tensor], Targets] = corrected,
    stop_at: float | None = None,
    log=print,
) -> int:
    """Trains `teacher` on records that are on its device, up to `settings.steps` steps, from
    where `checkpoint` stands if it exists. After the first round, `before` is the teacher that
    this one started from, and `retarget` makes its targets with that one's opinions. Returns the
    step reached; less than `settings.steps` means it was stopped (at `stop_at`, a time.time()
    value, or by Ctrl+C)."""
    device = records.device
    optimizers = make_optimizers(teacher, settings)
    rates = [group["lr"] for optimizer in optimizers for group in optimizer.param_groups]
    step = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        teacher.load_state_dict(state["teacher"])
        for optimizer, saved in zip(optimizers, state["optimizers"]):
            optimizer.load_state_dict(saved)
        step = state["step"]

    def save():
        state = {
            "shape": teacher.shape,
            "teacher": teacher.state_dict(),
            "optimizers": [optimizer.state_dict() for optimizer in optimizers],
            "step": step,
        }
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, checkpoint)

    generator = torch.Generator(device).manual_seed(settings.seed + step * 7919)
    knowledge = torch.tensor(settings.knowledge, device=device)
    batches = deal(records, settings, generator)
    log(f"training a teacher on {len(records):,} positions, steps {step}..{settings.steps}")
    running = torch.zeros((), device=device)
    began, last_save, seen = time.time(), time.time(), 0
    teacher.train()
    try:
        while step < settings.steps and (stop_at is None or time.time() < stop_at):
            falling = 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * step / settings.steps))
            pace = min(1.0, (step + 1) / settings.warmup) * falling
            groups = [group for optimizer in optimizers for group in optimizer.param_groups]
            for group, rate in zip(groups, rates):
                group["lr"] = rate * pace
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            for part in next(batches):
                n = len(part)
                mirror = torch.rand(n, device=device, generator=generator) < 0.5
                position = decode(part, torch.multinomial(knowledge, n, True, generator=generator), mirror)
                target = targets(part, position, mirror)
                if before is not None:
                    with torch.no_grad():
                        target = retarget(target, before(position))
                loss = teacher.loss(position, target, settings.result_weight, settings.move_weight) / settings.parts
                loss.backward()
                running += loss.detach()
            for optimizer in optimizers:
                optimizer.step()
            step, seen = step + 1, seen + 1
            if step % settings.log_every == 0 or step == settings.steps:
                rate = seen * settings.batch_size / max(1e-9, time.time() - began)
                log(f"  step {step}/{settings.steps} loss {float(running) / seen:.4f} {rate:,.0f} pos/s")
                running.zero_()
                began, seen = time.time(), 0
            if time.time() - last_save > settings.checkpoint_seconds:
                save()
                last_save = time.time()
    finally:
        # On Ctrl+C or any error too: a resumed run continues from here.
        save()
    return step


def save_teacher(teacher: Teacher, path: Path):
    """Writes a trained teacher, without what only its training needs."""
    tmp = path.with_suffix(".tmp")
    torch.save({"shape": teacher.shape, "teacher": teacher.state_dict()}, tmp)
    os.replace(tmp, path)


def load_teacher(path: Path, device: torch.device) -> Teacher:
    """A trained teacher, or one still in training."""
    state = torch.load(path, map_location=device, weights_only=False)
    teacher = Teacher(**state["shape"]).to(device)
    teacher.load_state_dict(state["teacher"])
    return teacher.eval()


@torch.no_grad()
def opinions(teacher: Teacher, records: torch.Tensor, batch_size: int = 4096) -> torch.Tensor:
    """The teacher's two opinions of records, as the side to move sees them, in logits: a
    search's value and the game's result."""
    order = by_pieces(records)
    out = torch.empty(len(records), 2, device=records.device)
    for at in order.split(batch_size):
        out[at] = teacher(decode(records[at]))
    return out


def seen_with(records: torch.Tensor, knowledge: torch.Tensor) -> torch.Tensor:
    """The records with their pools changed so that the side to move knows what `knowledge` says
    (0 what it knows, 1 what its opponent does, 2 what a spectator does)."""
    pools = records[:, 28:44].view(-1, 4, 4)
    pools = torch.where((knowledge == 1)[:, None, None], pools[:, [1, 0, 3, 2]], pools)
    pools = torch.where((knowledge == 2)[:, None, None], pools[:, [0, 0, 2, 2]], pools)
    return torch.cat([records[:, :28], pools.flatten(1), records[:, 44:]], 1)


def write_lessons(
    teacher: Teacher, source: Path, out: Path, knowledge: tuple, seed: int, found_share: float = 0.0
) -> int:
    """Writes what the engine's network should learn from a record file: its quiet positions,
    each seen with one side's knowledge, drawn by the shares of `knowledge`, and with the
    teacher's opinion of the result, for exactly that knowledge, as its score. Where a search of
    the record's own saw the position the same way, `found_share` of what it found beyond the
    teacher's guess of it is added. Returns how many."""
    device = next(teacher.parameters()).device
    generator = torch.Generator(device).manual_seed(seed)
    shares = torch.tensor(knowledge, device=device)
    lessons = []
    for part in torch.from_numpy(quiet(read_records(source))).split(1 << 19):
        searched = part.to(device)
        records = seen_with(searched, torch.multinomial(shares, len(part), True, generator=generator))
        guess, score = opinions(teacher, records).T
        if found_share > 0:
            # Byte 51 is the depth of the search; a position made from another (`taida vary`)
            # had none.
            alike = (records[:, 28:44] == searched[:, 28:44]).all(1) & (searched[:, 51] > 0)
            found = torch.sigmoid(signed16(records[:, 48:50]) / SCORE_PER_LOGIT)
            between = torch.logit(torch.lerp(torch.sigmoid(guess), found, found_share), eps=1e-7)
            score = score + torch.where(alike, between - guess, 0)
        score = (score * SCORE_PER_LOGIT).round().clamp(-MOST, MOST).to(torch.int16)
        records[:, 48:50] = score[:, None].view(torch.uint8)
        lessons.append(records.cpu().numpy())
    tmp = out.with_suffix(".tmp")
    np.concatenate(lessons).tofile(tmp)
    os.replace(tmp, out)
    return sum(map(len, lessons))
