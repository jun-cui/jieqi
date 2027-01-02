"""The teacher: a transformer that learns from the run's self-play games much more than the
engine's own network can, which has to be small enough to be evaluated millions of times a
second, and that then writes the lessons (`write_lessons`) which that network is trained on.

Its tokens are the pieces on the board, and one more for the pools and the counters. For every
pair of pieces, attention is told the offset from one to the other and how they bear on each
other: whether they stand on one line and with how many pieces between them, and whether each
attacks the other.

What it teaches is how games end. A result is the one thing that no network's habits can color: a
search repeats what the network behind it believes, a drawn endgame it takes for a win above all.
But a result is one coin toss for a hundred positions, even with the luck of the reveals taken
out. So the teacher learns from a position how its game went on (`write_futures`): what it thinks
itself of the positions that followed, the later the less, down to the result. That is how
TD-Gammon learned backgammon, another game of luck: what a result says of the last moves is
certain, and from there it works its way back, game by game, to the first. And the teacher sees
how alike positions went on in hundreds of thousands of games; its opinion is their average, so
the network's lessons have next to no noise left.

Only where no game went, in the positions from inside searches, does it learn from a small search
of each. Such a search ends in positions like those of games, whose worth the results tell.

It has a second opinion, of what a search would say, and guesses the search's best move. No lesson
uses either: they are there for what they teach the layers that all share.

A run has one teacher, which learns on from generation to generation (`Study`). Its learning rates
fall with the root of its steps, and what writes the lessons is not the weights that learn but their
average over the last tenth or so of all steps: wherever a run is stopped, that is close to the
best that so many steps can give. Records are decoded (positions.py) on the GPU, so that the CPU is
free to play games.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from jieqi_train.files import replacing

from . import records as r
from .positions import (
    BEARINGS,
    COLUMNS,
    OFFSETS,
    OTHERS,
    POINTS,
    SCORE_PER_LOGIT,
    Position,
    Targets,
    by_pieces,
    decode,
    relations,
    seen_with,
    targets,
)

# A lesson's score stays far from those of proven kills.
MOST = 8000
# The counters' embedding: pieces on the board (0 to 32), the two sides' dark pieces (0 to 15
# each), and the count toward the natural move limit in tens (0 to 12).
PIECES_AT, OWN_DARK_AT, OTHER_DARK_AT, LIMIT_AT, COUNTERS = 0, 33, 49, 65, 78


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

    def loss(self, p: Position, t: Targets, move_weight: float) -> torch.Tensor:
        """How far the opinions, and the best move's guess, are from a batch's targets."""
        x = self.tokens(p)
        opinions = self.judge(p, x)
        value = F.binary_cross_entropy_with_logits(opinions[:, 0], t.value)
        # What the lessons are made of: how the game ended, and where none went, the search.
        ending = F.binary_cross_entropy_with_logits(opinions[:, 1], torch.where(t.has_result, t.result, t.value))
        pieces = x[:, 1:]
        mover = self.mover(pieces)[..., 0].masked_fill(~p.present | (p.code >= OTHERS), -1e4)
        destination = self.destination(pieces[torch.arange(len(x), device=x.device), t.mover])
        move = F.cross_entropy(mover, t.mover, reduction="none")
        move = move + F.cross_entropy(destination, t.destination, reduction="none")
        return value + ending + move_weight * (move * t.has_move).mean()


@dataclass
class TeacherSettings:
    """How a teacher trains: Muon for the layers' matrices, Adam for everything else, both
    learning rates rising over `warmup` steps and then falling with the root of the steps, to half
    after three times `settle`."""

    batch_size: int = 4096
    # A batch's gradient is summed over parts of it, each of positions with about as many pieces.
    parts: int = 4
    lr: float = 0.02
    lr_rest: float = 2e-3
    warmup: int = 200
    settle: int = 4000
    # Over what share of its steps so far the weights are averaged.
    average: float = 0.1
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


def load_records(files: dict[Path, Path], device: torch.device, most: int, seed: int = 0) -> torch.Tensor:
    """The quiet records of files, on `device`, each file with how its games went on (`write_futures`),
    if that has been worked out: it takes the place of the result. If the files hold more than
    `most` records, quiet or not, only a random share of them, as large as if `most` were kept."""
    share = most / max(1, sum(map(r.count_records, files)))
    generator = np.random.default_rng(seed)
    parts = []
    for path, futures in files.items():
        records = r.read_records(path)
        # Drawn first: of a long run's games only one position in dozens is.
        drawn = generator.random(len(records)) < share
        records = records[drawn]
        if futures.exists():
            records = r.with_futures(records, np.load(futures)[drawn])
        parts.append(torch.from_numpy(r.quiet(records)))
    return torch.cat(parts).to(device)


def write_futures(teacher: Teacher, source: Path, out: Path, look_ahead: float):
    """Works out how the games of a record file went on from each of their positions, by the
    teacher's opinion of the quiet positions after it, as their movers know them: their average,
    less the luck of the reveals on the way, in which every ply counts less than the one before,
    so that they lie `look_ahead` plies ahead on average, and what is left of the weight goes to
    the result. Written for every record as an expected score of its mover, not a number for
    positions that are not a game's."""
    device, together = next(teacher.parameters()).device, 1 << 19
    records = r.read_records(source)
    judged = np.full(len(records), np.nan, dtype=np.float32)
    at = np.flatnonzero(r.is_quiet(records) & ~r.is_sample(records))
    for some in np.split(at, range(together, len(at), together)):
        opinion = opinions(teacher, torch.from_numpy(records[some]).to(device))[:, 1]
        judged[some] = torch.sigmoid(opinion).cpu().numpy()
    with replacing(out) as new, open(new, "wb") as file:
        np.save(file, r.futures(records, judged, 1 - 1 / look_ahead))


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


class Study:
    """A teacher that learns on as the run goes on: the weights that learn, their average, which is
    the teacher itself, the optimizers, and the steps so far."""

    def __init__(self, learner: Teacher, settings: TeacherSettings | None = None):
        self.settings = settings or TeacherSettings()
        self.learner = learner
        self.teacher = copy.deepcopy(learner).requires_grad_(False)
        self.optimizers = make_optimizers(learner, self.settings)
        self.rates = [group["lr"] for group in self.groups()]
        self.step = 0

    def groups(self) -> list[dict]:
        """The optimizers' groups of weights, each with its learning rate."""
        return [group for optimizer in self.optimizers for group in optimizer.param_groups]

    @classmethod
    def load(cls, path: Path, device: torch.device, settings: TeacherSettings | None = None) -> Study:
        """Goes on from what `save` wrote."""
        state = torch.load(path, map_location=device)
        study = cls(Teacher(**state["shape"]).to(device), settings)
        study.learner.load_state_dict(state["learner"])
        study.teacher.load_state_dict(state["teacher"])
        for optimizer, saved in zip(study.optimizers, state["optimizers"]):
            optimizer.load_state_dict(saved)
        study.step = state["step"]
        return study

    def save(self, path: Path):
        state = {
            "shape": self.teacher.shape,
            "teacher": self.teacher.state_dict(),
            "learner": self.learner.state_dict(),
            "optimizers": [optimizer.state_dict() for optimizer in self.optimizers],
            "step": self.step,
        }
        with replacing(path) as new:
            torch.save(state, new)

    def learn(self, parts: list[torch.Tensor], generator: torch.Generator) -> torch.Tensor:
        """One step on a batch's parts; returns its loss."""
        s, device = self.settings, parts[0].device
        pace = min(1.0, (self.step + 1) / s.warmup) / math.sqrt(1 + self.step / s.settle)
        for group, rate in zip(self.groups(), self.rates):
            group["lr"] = rate * pace
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        knowledge = torch.tensor(s.knowledge, device=device)
        for part in parts:
            n = len(part)
            mirror = torch.rand(n, device=device, generator=generator) < 0.5
            seen = seen_with(part, torch.multinomial(knowledge, n, True, generator=generator))
            position = decode(seen, mirror)
            loss = self.learner.loss(position, targets(part, position, mirror), s.move_weight) / len(parts)
            loss.backward()
            total += loss.detach()
        for optimizer in self.optimizers:
            optimizer.step()
        with torch.no_grad():
            newest = 1 / (1 + s.average * self.step)
            for mean, weight in zip(self.teacher.parameters(), self.learner.parameters()):
                mean.lerp_(weight, newest)
        self.step += 1
        return total

    def train(self, records: torch.Tensor, until: int, path: Path, stop_at: float | None = None, log=print) -> bool:
        """Learns from records that are on its device up to step `until`, saving in `path` now and
        then and at the end. Returns whether it got there, and was not stopped (at `stop_at`, a
        time.time() value, or by Ctrl+C)."""
        s, device = self.settings, records.device
        generator = torch.Generator(device).manual_seed(s.seed + self.step * 7919)
        batches = deal(records, s, generator)
        log(f"training the teacher on {len(records):,} positions, steps {self.step}..{until}")
        running, done = torch.zeros((), device=device), 0
        began = last_save = time.time()
        try:
            while self.step < until and (stop_at is None or time.time() < stop_at):
                running += self.learn(next(batches), generator)
                done += 1
                if self.step % s.log_every == 0 or self.step == until:
                    rate = done * s.batch_size / max(1e-9, time.time() - began)
                    log(f"  step {self.step}/{until} loss {float(running) / done:.4f} {rate:,.0f} pos/s")
                    running.zero_()
                    began, done = time.time(), 0
                if time.time() - last_save > s.checkpoint_seconds:
                    self.save(path)
                    last_save = time.time()
        finally:
            # On Ctrl+C or any error too: a resumed run continues from here.
            self.save(path)
        return self.step >= until


def load_teacher(path: Path, device: torch.device) -> Teacher:
    """The teacher that a study saved, without what only its learning needs."""
    state = torch.load(path, map_location=device)
    teacher = Teacher(**state["shape"]).to(device)
    teacher.load_state_dict(state["teacher"])
    return teacher


@torch.no_grad()
def opinions(teacher: Teacher, records: torch.Tensor, batch_size: int = 4096) -> torch.Tensor:
    """The teacher's two opinions of records, as the side to move sees them, in logits: a
    search's value and the game's result."""
    order = by_pieces(records)
    out = torch.empty(len(records), 2, device=records.device)
    for at in order.split(batch_size):
        out[at] = teacher(decode(records[at]))
    return out


def write_lessons(teacher: Teacher, source: Path, out: Path, knowledge: tuple, seed: int) -> int:
    """Writes what the engine's network should learn from a record file: its quiet positions,
    each seen with one side's knowledge, drawn by the shares of `knowledge`, and with the
    teacher's opinion of the result, for exactly that knowledge, as its score. Returns how many."""
    device = next(teacher.parameters()).device
    generator = torch.Generator(device).manual_seed(seed)
    shares = torch.tensor(knowledge, device=device)
    positions, together = torch.from_numpy(r.quiet(r.read_records(source))), 1 << 19
    with replacing(out) as new, open(new, "wb") as file:
        for first in range(0, len(positions), together):
            some = positions[first : first + together].to(device)
            records = seen_with(some, torch.multinomial(shares, len(some), True, generator=generator))
            score = opinions(teacher, records)[:, 1]
            score = (score * SCORE_PER_LOGIT).round().clamp(-MOST, MOST).to(torch.int16)
            records[:, r.SCORE] = score[:, None].view(torch.uint8)
            records.cpu().numpy().tofile(file)
    return len(positions)
