"""Jieqifish's training run: self-play with the engine's own program, training its network in
PyTorch, exporting it in the engine's integer format, and matches between generations. The loop
around these, the ratings and the chart are jieqi_train's.

Besides the shared folders, a Jieqifish run keeps:

    data/gen-N.jqd     self-play records of the games generation N played
    data/gen-N-val.jqd a few more games of generation N, never trained on
    games/gen-N.jgrl   some of those games as arbiter records, to look at in the GUI
    checkpoints/       the trainer's state after each generation, and during one
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from jieqi_train.runs import EXE, REPO, Run, Stop, scheduled, short

from .loader import Loader, arch
from .model import Nnue, quantize
from .trainer import TrainSettings, make_optimizer, pick_device, seed_everything, train, validate
from .verify import compare, stack_offsets

PROGRAM = REPO / "target" / "release" / f"jieqifish{EXE}"
# The training records of engine/jieqifish/src/data.rs: 64 bytes each; byte 44 holds the flags
# (bit 0: Black to move), bytes 46-47 the ply, byte 50 the result for the side to move (0 loss,
# 1 draw, 2 win, 255 not known).
RECORD_SIZE = 64
SEED_MASK = 0x7FFF_FFFF_FFFF_FFFF

DEFAULTS = {
    "selfplay_threads": max(1, (os.cpu_count() or 2) - 1),
    # Nodes per move in self-play, by generation: from generation k on, n. A young run learns
    # most from many cheap games; deeper searches make better games but fewer of them, and from
    # 2,500 to 10,000 nodes ten minutes of games taught a grown network equally much. Depth sets
    # the ceiling, though (each doubling sees about one ply further), so the run moves up a
    # rung once the window holds enough games: Jieqifish's first run stopped gaining about 25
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
    "records_every": 100,
    # Generations of games to train on: up to `window`, but no more than half the generations so
    # far, and at least `window_min`. The network learns all it can from fewer games: on the
    # games of 48 generations, a new network was 57 Elo stronger than one that had trained on
    # the last 16 of them.
    "window": 48,
    "window_min": 4,
    "passes": 3.0,
    "max_steps": 12000,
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
    # The share of the search's score in the training target, by generation: from generation k
    # on it is v. The first network has only game results to go by, as the zero network's
    # searches know nothing. After that the search's score is the far better target: the deal
    # decides many Jieqi games, so results are noisy, and every position of a game shares one.
    # Retraining one generation with 0.9 instead of 0.6 gained 140 Elo; 0.9 also beat lower
    # values at generations 2 and 4.
    "lambda": [[1, 0.0], [2, 0.9]],
    "knowledge": [0.6, 0.25, 0.15, 0.0],
    "loader_threads": 6,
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
    "selfplay_nodes", "games_per_generation", "window", "passes", "batch_size", "max_steps",
    "fresh", "lr", "lr_final", "knowledge", "explore", "lambda",
)


def lam_at(schedule, g: int) -> float:
    """The share of the search's score in generation g's target: none before the schedule's first step."""
    return scheduled(schedule, g, before=0.0)


def nodes_at(schedule, g: int) -> int:
    """Self-play nodes per move for generation g, from a number or a schedule."""
    return int(scheduled(schedule, g))


def net_format(path: Path) -> int | None:
    """The format version a network file states, or None if it cannot be read."""
    try:
        with open(path, "rb") as f:
            head = f.read(8)
    except OSError:
        return None
    return int.from_bytes(head[4:8], "little") if len(head) == 8 and head[:4] == b"JQNN" else None


def first_records(path: Path) -> np.ndarray:
    """The first record of every game in a record file (the records of ply 0), one row of
    RECORD_SIZE bytes each; a partial record at the end is left out."""
    data = np.fromfile(path, dtype=np.uint8)
    records = data[: len(data) - len(data) % RECORD_SIZE].reshape(-1, RECORD_SIZE)
    return records[(records[:, 46] == 0) & (records[:, 47] == 0)]


def count_games(path: Path) -> int:
    """Games in a record file."""
    return len(first_records(path)) if path.exists() else 0


def game_results(path: Path) -> dict:
    """Red wins, draws and Black wins in a record file, from each game's first record, which
    holds the result for the side to move."""
    first = first_records(path)
    result = first[:, 50].astype(np.int64)
    known = result != 255
    red = np.where((first[:, 44] & 1) != 0, 2 - result, result)
    return {
        "red_wins": int(np.count_nonzero(known & (red == 2))),
        "draws": int(np.count_nonzero(known & (result == 1))),
        "black_wins": int(np.count_nonzero(known & (red == 0))),
    }


class JieqifishRun(Run):
    ENGINE = "jieqifish"
    TITLE = "Jieqifish"
    DEFAULTS = DEFAULTS
    TRACKED = TRACKED
    FOLDERS = Run.FOLDERS + ("data", "games", "checkpoints")
    PROGRAM = PROGRAM
    BUILD = ("jieqifish", "jieqifish-loader")
    NETWORK = "jieqifish.jnn"
    MATCH_OPTIONS = "threads=1,hash_mb=16"

    def __init__(self, name: str, root: Path | None = None):
        super().__init__(name, root)
        # Results once came from the last self-play session alone, which missed the games played
        # before a restart; take them from the records wherever they do not add up.
        for key, info in self.state["generations"].items():
            results, data = info.get("results"), self.data(int(key))
            if info.get("games") and data.exists() and sum((results or {}).values()) != info["games"]:
                info["results"] = game_results(data)

    @classmethod
    def selftest(cls) -> int:
        from .selftest import main

        return main()

    # --- paths and schedules ----------------------------------------------------------------

    def data(self, g: int) -> Path:
        return self.dir / "data" / f"gen-{g:04d}.jqd"

    def validation_data(self, g: int) -> Path:
        return self.dir / "data" / f"gen-{g:04d}-val.jqd"

    def checkpoint(self, g: int) -> Path:
        return self.dir / "checkpoints" / f"gen-{g:04d}.pt"

    def window(self, g: int) -> int:
        """How many generations of games, up to generation g, the next network trains on:
        `window`, but no more than half the generations so far (and at least `window_min`), as
        the games of a young run go stale quickly."""
        c = self.config
        return max(c["window_min"], min(c["window"], (g + 1) // 2))

    def lam(self, g: int) -> float:
        return lam_at(self.config["lambda"], g)

    def nodes(self, g: int) -> int:
        """Nodes per move in generation g's self-play games."""
        return nodes_at(self.config["selfplay_nodes"], g)

    # --- what the shared run asks of the engine ----------------------------------------------

    def check(self):
        """Stops a run whose networks this engine cannot read: one of an earlier network format."""
        made = net_format(self.net(0))
        reads = arch().format_version
        if made is not None and made != reads:
            raise SystemExit(
                f"run {self.name} was trained with networks of format {made}, and Jieqifish reads "
                f"format {reads}: start a new run"
            )

    def signature(self) -> int | None:
        """The nodes of a short fixed search with the zero network: the same for the same search,
        and different after nearly any change to it, while a mere rebuild leaves it alone."""
        zero_net = self.net(0)
        if not (PROGRAM.exists() and zero_net.exists()):
            return None
        try:
            out = subprocess.run(
                [str(PROGRAM), "bench", "3", "--net", str(zero_net)], capture_output=True, text=True, timeout=120
            ).stdout
            return int(out.strip().splitlines()[-1].split()[0])
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return None

    def describe_change(self, key: str, before, now, n: int) -> str | None:
        if key == "lambda":
            return f"λ {short(lam_at(before, n))} → {short(lam_at(now, n))}"
        if key == "selfplay_nodes":
            old, new = nodes_at(before, n), nodes_at(now, n)
            return f"{short(old)} → {short(new)} nodes" if old != new else None
        return super().describe_change(key, before, now, n)

    def play_generations(self, a: int, b: int, games: int, deadline: float | None) -> dict:
        c = self.config
        result = self.run_engine(
            [
                "match", "--net-a", self.net(a), "--net-b", self.net(b),
                "--games", games, "--nodes", c["match_nodes"], "--threads", c["match_threads"],
                "--seed", f"{self.name}-{a}-{b}", "--max-plies", c["max_plies"],
            ],
            deadline,
        )
        return {**result, "nodes": c["match_nodes"]}

    # --- self-play ---------------------------------------------------------------------------

    def selfplay_args(self, g: int, out: Path, games: int, threads: int, seed: int, net: Path | None = None) -> list:
        """The engine's arguments for `games` of generation g's self-play games, appended to
        `out`: played with generation g's network unless `net` names another."""
        c = self.config
        explore = c["gen0_explore"] if g == 0 else c["explore"]
        return [
            "selfplay", "--out", out, "--net", net or self.net(g), "--games", games, "--threads", threads,
            "--nodes", self.nodes(g), "--explore-plies", explore["plies"], "--explore-prob", explore["prob"],
            "--explore-margin", explore["margin"], "--max-plies", c["max_plies"], "--seed", seed & SEED_MASK,
        ]

    def selfplay(self, g: int, deadline: float | None):
        c = self.config
        if not self.net(g).exists():
            if g != 0:
                raise RuntimeError(f"{self.net(g)} is missing")
            self.run_engine(["net", "zero", "--out", self.net(g)])
        for path, target, sample in (
            (self.data(g), c["games_per_generation"], c["records_every"]),
            (self.validation_data(g), c["validation_games"], 0),
        ):
            done = count_games(path)
            left = target - done
            if left <= 0:
                continue
            self.log(f"generation {g}: self-play, {left} games to {path.name} ({done} done)")
            began = time.time()
            seed = int(time.time() * 1000) ^ (g << 32)
            args = self.selfplay_args(g, path, left, c["selfplay_threads"], seed)
            if sample:
                args += ["--records", self.dir / "games" / f"gen-{g:04d}.jgrl", "--records-every", sample]
            try:
                self.run_engine(args, deadline)
            finally:
                if path == self.data(g):
                    # Over every session that played some of this generation's games.
                    info = self.gen_info(g)
                    info["selfplay_seconds"] = info.get("selfplay_seconds", 0.0) + time.time() - began
                    info["selfplay_games"] = info.get("selfplay_games", 0) + count_games(path) - done
        info = self.gen_info(g)
        info["games"] = count_games(self.data(g))
        info["positions"] = os.path.getsize(self.data(g)) // RECORD_SIZE
        info["results"] = game_results(self.data(g))
        if info.get("selfplay_seconds"):
            info["games_per_second"] = info.get("selfplay_games", 0) / info["selfplay_seconds"]

    def start_early_selfplay(self, g: int):
        """While generation g + 1 trains on the GPU, the CPU would mostly wait: instead it plays
        the first of generation g + 1's games with generation g's network, at a low priority that
        leaves the trainer the threads it needs. One generation older than the rest of their
        file, these games are as good as any in a window of dozens of generations; a young run's
        networks change too fast for that, so it waits for `overlap_from`. Returns what
        `stop_early_selfplay` needs, or None."""
        c = self.config
        n = g + 1
        if not c["overlap"] or g < c["overlap_from"] or not self.net(g).exists():
            return None
        path = self.data(n)
        done = count_games(path)
        left = c["games_per_generation"] - done
        if left <= 0:
            return None
        threads = max(1, c["selfplay_threads"] - c["loader_threads"])
        seed = int(time.time() * 1000) ^ (n << 32) ^ 0x5EED
        args = [PROGRAM, *self.selfplay_args(n, path, left, threads, seed, net=self.net(g))]
        if sys.platform == "win32":
            low = {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS}
        else:
            low = {"preexec_fn": lambda: os.nice(10)}
        process = subprocess.Popen(
            [str(a) for a in args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=REPO, **low
        )
        return process, n, done

    def stop_early_selfplay(self, early):
        """Stops the games started by `start_early_selfplay`; the games already written stay, and
        the self-play phase plays the rest with the new network."""
        if early is None:
            return
        process, n, done = early
        if process.poll() is None:
            process.terminate()
        process.wait()
        played = count_games(self.data(n)) - done
        info = self.gen_info(n)
        info["early_games"] = info.get("early_games", 0) + played
        if played > 0:
            self.log(f"generation {n}: {played} of its games played by generation {n - 1} during training")

    # --- training ----------------------------------------------------------------------------

    def train(self, g: int, deadline: float | None):
        """Trains generation g + 1 on the newest generations' data, from new weights (or, with
        `fresh` off, from generation g's), and exports it."""
        c = self.config
        n = g + 1
        first = max(0, g - self.window(g) + 1)
        files = [self.data(k) for k in range(first, g + 1) if self.data(k).exists()]
        positions = sum(os.path.getsize(f) // RECORD_SIZE for f in files)
        steps = int(c["passes"] * positions / c["batch_size"])
        steps = max(c["min_steps"], min(c["max_steps"], steps))
        device = pick_device(c["device"])
        fresh = c["fresh"]
        if fresh:
            lr, lr_final = c["lr"], c["lr_final"]
        else:
            lr = max(c["lr_min"], c["lr"] * c["lr_decay"] ** (n - 1))
            lr_final = lr / 10
        settings = TrainSettings(
            batch_size=c["batch_size"],
            steps=steps,
            lr=lr,
            lr_final=lr_final,
            lam=self.lam(n),
            knowledge=tuple(c["knowledge"]),
            loader_threads=c["loader_threads"],
            seed=n * 1000003,
        )
        seed_everything(n)
        model = Nnue(arch()).to(device)
        optimizer = make_optimizer(model, settings)
        start = 0
        partial = self.checkpoint(n)
        if partial.exists():
            state = torch.load(partial, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            start = state["step"]
            settings.steps = state.get("steps", steps)
            self.log(f"generation {n}: resuming training at step {start}")
        elif not fresh and g >= 1 and self.checkpoint(g).exists():
            state = torch.load(self.checkpoint(g), map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
        if start < settings.steps:
            self.log(
                f"generation {n}: training {'new weights' if fresh else f'from generation {g}'} on "
                f"{device}, {positions:,} positions from generations {first}..{g}, lambda "
                f"{settings.lam}, lr {settings.lr:.0e} to {settings.lr_final:.0e}, {settings.steps} steps"
            )
            early = self.start_early_selfplay(g)
            try:
                reached = train(
                    model, optimizer, files, settings, partial, start, {"generation": n}, deadline, self.log
                )
            finally:
                self.stop_early_selfplay(early)
            if reached < settings.steps:
                self.save()
                raise Stop
        info = self.gen_info(n)
        info["validation"] = validate(model, [self.validation_data(g)], device, settings.lam)
        info["train_steps"] = settings.steps
        info["lambda"] = settings.lam
        info["trained_on"] = [first, g]
        info["fresh"] = fresh
        self.log(f"generation {n}: validation {info['validation']}")
        # Export, twice. Rounding can shift a layer stack's output on average, by as much as a
        # sixth of a logit (which cost one generation 10 to 20 Elo): the first export measures
        # each stack's shift on validation positions and the second takes it off. The comparison
        # with the trainer is made on other positions.
        net = self.net(n)
        tmp = net.with_suffix(".jnn.tmp")
        description = f"{self.name} gen {n}"
        tmp.write_bytes(quantize(model, description))
        with Loader([self.validation_data(g)], threads=0) as loader:
            offsets = stack_offsets(model, tmp, loader, 1000, 3000)
            tmp.write_bytes(quantize(model, description, offsets))
            os.replace(tmp, net)
            info["verify"] = compare(model, net, loader, 1000)
        info["verify"]["offsets_removed"] = [round(o, 4) for o in offsets]
        self.log(f"generation {n}: exported {net.name}, engine vs trainer {info['verify']}")
