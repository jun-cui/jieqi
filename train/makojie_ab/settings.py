"""The settings of Makojie AB's training runs, besides those every run has (jieqi_train/runs.py), and
what speaks for each. They are the same from the first generation to the last."""

from __future__ import annotations

import os

DEFAULTS = {
    "selfplay_threads": max(1, (os.cpu_count() or 2) - 1),
    # Nodes per move in self-play. What the network learns is how games end, which many quick games
    # tell better than a few slow ones: an hour of games at 5,000 nodes a move once taught a
    # network as much as an hour at 40,000 even when it learned from the searches' scores.
    "selfplay_nodes": 5000,
    "games_per_generation": 14000,
    # Some games start from late positions of the generation before, their dark pieces dealt anew:
    # that share of them, from positions with at most so many dark pieces. There is more to learn
    # there than in the opening, a result says more of it, and such a game is a third shorter.
    "late_share": 0.4,
    "late_dark": 9,
    "validation_games": 200,
    "max_plies": 600,
    # Generation 0 plays with the zero network, which sees every position as even; random moves
    # throughout the game make its games end decisively often enough to learn from.
    "gen0_explore": {"plies": 400, "prob": 0.35, "margin": 1.0},
    "explore": {"plies": 12, "prob": 0.5, "margin": 0.06},
    # How many positions from inside its search every move of self-play adds, on average. A game
    # shows only good moves by both sides, but a search asks the network about everything else
    # too, and no game says how that ends. So each of these gets a search of `sample_nodes` nodes
    # of its own, which the teacher learns from instead of a result. Generation 0 adds none, as
    # its searches know nothing.
    "samples": 0.5,
    "sample_nodes": 2000,
    # So many more, on average, get no search: only the teacher judges them, for the network's
    # lessons, so they cost the games next to nothing. In its search the network is mostly asked
    # about positions like these, and it takes many of them to learn to judge them well.
    "asked": 2.0,
    "records_every": 100,
    # Generations of games to learn from: up to `window`, but no more than `window_share` of all so
    # far, and at least `window_min`. Results are noisy, so the more games the better; but the
    # first games are played by networks that know next to nothing, and end as such games do.
    "window": 256,
    "window_share": 0.5,
    "window_min": 4,
    # The network does not learn from the results itself but from a teacher (teacher.py), a
    # transformer that learns from the window's results. At generation 10 of an earlier run's
    # games, a network taught this way scored 451 +- 69 Elo against one that had learned from the
    # same results directly. Every generation, the teacher sees `teacher_passes` times as many
    # positions, drawn from the whole window, as the newest generation adds. Any more, and it learns
    # by heart how each game ended, and the network learns that from it: after 1.3 passes over the
    # first generation's games instead of 0.6, the next network was 205 +- 17 Elo weaker, and after
    # 4 passes some 550. With 0.5 to 0.9 it was as good, and with 0.3 it was 108 +- 15 weaker.
    "teacher_passes": 0.6,
    # From a position, the teacher learns how its game went on: what it thinks of the positions that
    # followed, on average so many plies ahead, and of the result for the rest of the weight.
    "look_ahead": 30,
    # So many positions the teacher judges every generation: the newest ones and then, as it knows
    # more by now, those that it judged longest ago.
    "lessons_per_generation": 8_000_000,
    # Each position is judged, and shown to the network, with the knowledge of its side to move, of
    # the opponent or of a spectator, by these shares: a search evaluates positions with its own
    # side's knowledge, whoever is to move, so the first two count about equally.
    "lesson_knowledge": [0.5, 0.4, 0.1],
    # A generation trains for `passes` passes over the window, but at least `min_steps` and at most
    # `max_steps` steps, its learning rate falling along a cosine from `lr` to `lr_final`: from new
    # weights at first, and from generation `carry_on_from` on from the last one's, starting at
    # `carry_on_lr`, so that the steps of all generations add up. The further a network has come,
    # the gentler it has to go on: after 174,000 steps, 48,000 more from 5e-4 took one back, and
    # from 2e-4 it held its place.
    "passes": 3.0,
    "max_steps": 6000,
    "min_steps": 300,
    "batch_size": 16384,
    "lr": 1e-3,
    "lr_final": 1e-5,
    "carry_on_from": 32,
    "carry_on_lr": 2e-4,
    # Weight decay of the first layer's rows, against learning rare positions by heart (see
    # trainer.make_optimizer). Measured with a teacher, on 78 million lessons and 6,000 steps:
    # 0.3 brought a network from 19.6 to 18.5 of the teacher on positions it had not seen, and
    # 1.0 to 18.4 (mean squared difference of expected scores, in units of 0.0001).
    "weight_decay": 0.4,
    "loader_threads": 6,
    # The most positions in memory while a network trains, 64 bytes each. If there are more, their
    # files take turns, each coming once in each of the training's `rounds`.
    "in_memory": 190_000_000,
    "rounds": 3,
    # While the GPU trains, the CPU plays the next generation's first games with the current
    # network (from generation `overlap_from` on, once networks change slowly).
    "overlap": True,
    "overlap_from": 4,
    "device": "auto",
    "match_nodes": 5000,
    "match_threads": max(1, os.cpu_count() or 1),
}

# Settings that change how training runs: a change between sessions is marked on the charts.
TRACKED = (
    "selfplay_nodes", "games_per_generation", "late_share", "late_dark", "samples", "sample_nodes", "asked",
    "explore", "window", "window_share", "teacher_passes", "look_ahead", "lessons_per_generation", "passes",
    "max_steps", "batch_size", "lr", "lr_final", "carry_on_from", "carry_on_lr", "weight_decay",
)
