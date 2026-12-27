"""The settings of Taida's training runs, besides those every run has (jieqi_train/runs.py), and what
speaks for each. A setting that changes as a run grows is a schedule of [from generation, value]
steps, or one value for all generations."""

from __future__ import annotations

import os

DEFAULTS = {
    "selfplay_threads": max(1, (os.cpu_count() or 2) - 1),
    # Nodes per move in self-play, by generation: from generation k on, n. A young run learns
    # most from many cheap games; deeper searches make better games but fewer of them, and from
    # 2,500 to 10,000 nodes ten minutes of games taught a grown network equally much. Depth sets
    # the ceiling, though (each doubling sees about one ply further), so the run moves up a
    # rung once the window holds enough games: Taida's first run stopped gaining about 25
    # generations after it moved to 10,000 nodes at generation 50, and moved to 20,000 at 124
    # and 40,000 at 150. Each doubling halves the games an hour.
    "selfplay_nodes": [[0, 5000], [50, 10000], [100, 20000], [150, 40000]],
    "games_per_generation": 12000,
    "validation_games": 200,
    "max_plies": 600,
    # Generation 0 plays with the zero network, which sees every position as even; random moves
    # throughout the game make its games end decisively often enough to learn from.
    "gen0_explore": {"plies": 400, "prob": 0.35, "margin": 1.0},
    "explore": {"plies": 12, "prob": 0.5, "margin": 0.06},
    # How many positions from inside its search every move of self-play adds, on average, by
    # generation. A game shows only good moves by both sides, but a search asks the network about
    # everything else too. Each such position gets the score of a search of its own, of
    # `sample_nodes` nodes, which costs little beside the move's.
    "samples": [[0, 0], [100, 0.5]],
    "sample_nodes": 1000,
    "records_every": 100,
    # Generations of games to train on: up to `window`, but no more than half the generations so
    # far, and at least `window_min`. The network learns all it can from fewer games: on the
    # games of 48 generations, a new network was 57 Elo stronger than one that had trained on
    # the last 16 of them. At generation 202, networks on 96 generations (95 million positions,
    # 12,000 steps) and on 144 (140 million, 18,000 steps, about two passes each) were 31 and 47
    # Elo stronger than one on 48 at 5,000 nodes a move; on 192 they were 38, the earliest games
    # no help. Weighting each generation's games by how stale its labels are did no better than
    # the plain 144 (+3 ± 8; train/README.md has the theory of the window). The 144 generations'
    # records take about 9 GB of memory while a network trains.
    # `window_share` is the share of the generations so far that a window may span: run
    # `taida` needs 0.75 for 144 generations at generation 202.
    "window": 144,
    "window_share": 0.5,
    "window_min": 4,
    "passes": 3.0,
    "max_steps": 18000,
    "min_steps": 300,
    "batch_size": 16384,
    # Every generation trains from new weights, its learning rate falling along a cosine from lr
    # to lr_final. Continuing from the last generation's weights cannot make use of a larger
    # window: on the same 40 generations of games, the continued network gained 8 Elo and the
    # new one 43. With "fresh": false a generation starts from the last one's weights instead,
    # at lr * lr_decay^(generation - 1) (never below lr_min), falling to a tenth of that.
    "fresh": True,
    "lr": 1e-3,
    "lr_final": 1e-5,
    "lr_decay": 0.92,
    "lr_min": 2e-4,
    # Taught by a teacher, though, a network carries on from the last one's weights if that was
    # taught too, its learning rate falling from carry_on_lr to lr_final, so that the steps of all
    # generations add up. With the plain opinions of one teacher as lessons, a network came from
    # 70.0 to 68.5 of deep searches in 24,000 steps, which also gained in games, and to 67.6 in
    # another 28,000, which did not yet (train/README.md). The further a network has come, the
    # gentler it has to go on: after 174,000 steps, 48,000 more from 5e-4 took one from 66.0 back
    # to 66.3, and from 2e-4 it held its place. False to start every network from new weights.
    "carry_on": True,
    "carry_on_lr": 2e-4,
    # Weight decay of the first layer's rows, against learning rare positions by heart (see
    # trainer.make_optimizer). Measured with a teacher, on 78 million lessons and 6,000 steps:
    # 0.3 brought a network from 19.6 to 18.5 of the teacher on positions it had not seen, and
    # 1.0 to 18.4 (in units of 0.0001, as train/README.md has them).
    "weight_decay": 0.4,
    # The share of the search's score in the training target, by generation: from generation k
    # on it is v. The first network has only game results to go by, as the zero network's
    # searches know nothing. After that the search's score is the far better target: the deal
    # decides many Jieqi games, so results are noisy, and every position of a game shares one.
    # Retraining one generation with 0.9 instead of 0.6 gained 140 Elo; 0.9 also beat lower
    # values at generations 2 and 4.
    "lambda": [[1, 0.0], [2, 0.9]],
    "knowledge": [0.6, 0.25, 0.15, 0.0],
    # From generation `teacher_from` on, a network learns neither from the searches' scores nor
    # from the results but from a teacher (teacher.py): a transformer trained on the window's
    # games for two rounds of `teacher_steps` steps, which judges how a position's game will end
    # far better than the network could learn to from the same games. A teacher serves
    # `teacher_every` generations. Each position is judged, and shown to the network, with the
    # knowledge of its side to move, of the opponent or of a spectator, by the shares of
    # `lesson_knowledge`: a search evaluates positions with its own side's knowledge, whoever is
    # to move, so the first two count about equally.
    "teacher_from": 100,
    "teacher_every": 24,
    "teacher_steps": 12000,
    "lesson_knowledge": [0.5, 0.4, 0.1],
    # A teacher can judge positions that nobody played, too: this many new ones, on average, made
    # from every recorded one by a few random changes (`taida vary`); of ten, about six are
    # quiet enough to learn from, as many as of the recorded ones. None unless asked for: with a
    # few hundred million recorded positions a network lacks steps, not positions.
    "varied": 0,
    "loader_threads": 6,
    # The most positions in memory while a network trains, 64 bytes each. If there are more, their
    # files take turns, each coming once in each of the training's `rounds`.
    "in_memory": 190_000_000,
    "rounds": 3,
    # While the GPU trains, the CPU plays the next generation's first games with the current
    # network (from generation `overlap_from` on, once networks change slowly).
    "overlap": True,
    "overlap_from": 8,
    "device": "auto",
    "match_nodes": 5000,
    "match_threads": max(1, os.cpu_count() or 1),
}

# Settings that change how training runs: a change between sessions is marked on the charts.
# The schedules are tracked as schedules: their own steps are planned, not changes.
TRACKED = (
    "selfplay_nodes", "games_per_generation", "window", "window_share", "passes", "batch_size", "max_steps",
    "fresh", "lr", "lr_final", "weight_decay", "knowledge", "explore", "samples", "lambda", "teacher_every",
    "teacher_steps", "varied", "carry_on", "carry_on_lr",
)
