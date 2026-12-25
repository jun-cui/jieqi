"""Taida's training run: self-play with the engine's own program, training its network in
PyTorch, exporting it in the engine's integer format, and matches between generations. The loop
around these, the ratings and the chart are jieqi_train's.

Besides the shared folders, a Taida run keeps:

    data/gen-N.jqd     self-play records of the games generation N played
    data/gen-N-val.jqd a few more games of generation N, never trained on
    games/gen-N.jgrl   some of those games as arbiter records, to look at in the GUI
    checkpoints/       the trainer's state during a generation and after the newest, and the
                       weights of those before it
    positions/*.jqd    other records to learn from, put there by hand: quick games by one of the
                       run's networks, say. Only a teacher makes use of them
    varied/            new positions made from those of all these files, for a teacher to judge
    teachers/gen-N.pt  the teacher that generation N and those after it learn from
    lessons/gen-N/     what the newest teacher says about each file of records
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from jieqi_train.runs import EXE, REPO, Run, Stop, scheduled, short

from .loader import RECORD_SIZE, Loader, arch
from .model import Nnue, quantize
from .teacher import (
    Teacher,
    TeacherSettings,
    corrected,
    further_round,
    load_records,
    load_teacher,
    save_teacher,
    seen_further,
    train_teacher,
    write_lessons,
)
from .trainer import (
    TrainSettings,
    make_optimizer,
    pick_device,
    save_atomic,
    seed_everything,
    train,
    validate,
)
from .verify import compare, stack_offsets

PROGRAM = REPO / "target" / "release" / f"taida{EXE}"
SEED_MASK = 0x7FFF_FFFF_FFFF_FFFF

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


# Of a record's bytes (engine/taida/src/data.rs), 44 holds the flags (bit 0: Black to move),
# 46-47 the ply, and 50 the result for the side to move (0 loss, 1 draw, 2 win, 255 not known).


def first_records(path: Path) -> np.ndarray:
    """The first record of every game in a record file (the records of ply 0), one row of
    RECORD_SIZE bytes each; a partial record at the end is left out."""
    data = np.fromfile(path, dtype=np.uint8)
    records = data[: len(data) - len(data) % RECORD_SIZE].reshape(-1, RECORD_SIZE)
    return records[(records[:, 46] == 0) & (records[:, 47] == 0)]


def count_records(files: list[Path]) -> int:
    """Positions in some record files."""
    return sum(os.path.getsize(file) // RECORD_SIZE for file in files)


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


class TaidaRun(Run):
    ENGINE = "taida"
    TITLE = "Taida"
    DEFAULTS = DEFAULTS
    TRACKED = TRACKED
    FOLDERS = Run.FOLDERS + ("data", "games", "checkpoints", "positions", "varied", "teachers", "lessons")
    PROGRAM = PROGRAM
    BUILD = ("taida-loader",)
    NETWORK = "taida.jnn"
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
    def build(cls):
        """Builds the data loader, and the engine with a profile of its own search, which makes it
        about 5% faster (engine/profile-build), or without one where Rust's LLVM tools are missing."""
        super().build()
        if subprocess.run(["cargo", "profile-build"], cwd=REPO).returncode != 0:
            print("building Taida without a profile", flush=True)
            subprocess.run(["cargo", "build", "--release", "-p", "taida"], cwd=REPO, check=True)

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

    def teacher(self, n: int) -> Path | None:
        """The teacher of generation n, which may still have to be trained; none before
        `teacher_from`."""
        c = self.config
        if n < c["teacher_from"]:
            return None
        serving = [k for k in self.trained_teachers() if 0 <= n - k < c["teacher_every"]]
        return self.dir / "teachers" / f"gen-{max(serving, default=n):04d}.pt"

    def trained_teachers(self) -> list[int]:
        """The first generations of the teachers trained so far."""
        return sorted(int(path.stem[4:]) for path in (self.dir / "teachers").glob("gen-????.pt"))

    def window(self, g: int) -> int:
        """How many generations of games, up to generation g, the next network trains on:
        `window`, but no more than `window_share` of the generations so far (and at least
        `window_min`), as the games of a young run go stale quickly."""
        c = self.config
        return max(c["window_min"], min(c["window"], int((g + 1) * c["window_share"])))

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
                f"run {self.name} was trained with networks of format {made}, and Taida reads "
                f"format {reads}: start a new run"
            )

    def signature(self) -> int | None:
        """The nodes of a short fixed search with the zero network, and the search's parameters:
        the same for the same search, and different after nearly any change to it, while a mere
        rebuild leaves it alone. (A depth-limited search is never stopped in the middle of an
        iteration, so changes to how stopped searches end show in the parameters alone.)"""
        zero_net = self.net(0)
        if not (PROGRAM.exists() and zero_net.exists()):
            return None
        try:
            out = subprocess.run(
                [str(PROGRAM), "bench", "3", "--net", str(zero_net)], capture_output=True, text=True, timeout=120
            ).stdout
            nodes = int(out.strip().splitlines()[-1].split()[0])
            params = subprocess.run([str(PROGRAM), "params"], capture_output=True, text=True, timeout=60).stdout
            # Engines from before the parameters list them not; their signature stays the nodes.
            if not params.strip() or "unknown command" in params:
                return nodes
            # The design of the networks counts too.
            params += f"\nformat={arch().format_version}"
            return nodes ^ (int.from_bytes(hashlib.sha256(params.encode()).digest()[:6], "little") << 16)
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return None

    def describe_change(self, key: str, before, now, n: int) -> str | None:
        if key == "lambda":
            return f"λ {short(lam_at(before, n))} → {short(lam_at(now, n))}"
        if key == "selfplay_nodes":
            old, new = nodes_at(before, n), nodes_at(now, n)
            return f"{short(old)} → {short(new)} nodes" if old != new else None
        if key == "samples":
            old, new = scheduled(before, n), scheduled(now, n)
            return f"{short(old)} → {short(new)} samples a move" if old != new else None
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
            "--samples", scheduled(c["samples"], g), "--sample-nodes", c["sample_nodes"],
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
        info["positions"] = count_records([self.data(g)])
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

    # --- the teacher -------------------------------------------------------------------------

    def train_teacher(self, n: int, files: list[Path], device: torch.device, deadline: float | None):
        """Trains a teacher for generation n and those after it (see teacher.py): the run's first in
        two rounds on the positions of `files`, a later one in a further round for the last, on
        those of them that networks taught by that one have played. Raises Stop if the deadline
        comes first."""
        path = self.teacher(n)
        first, partial = path.with_suffix(".first"), path.with_suffix(".partial")
        settings = TeacherSettings(steps=self.config["teacher_steps"])
        last = max((k for k in self.trained_teachers() if k < n), default=None)
        if last is not None:
            files = [self.data(k) for k in range(last, n) if self.data(k) in files]
        # Twice as many as it sees: some of them are not quiet.
        records = load_records(files, device, most=2 * settings.steps * settings.batch_size)

        def study(teacher: Teacher, settings: TeacherSettings, out: Path, before: Teacher | None = None, retarget=corrected):
            reached = train_teacher(teacher, records, settings, partial, before, retarget, deadline, self.log)
            if reached < settings.steps:
                raise Stop
            save_teacher(teacher, out)
            partial.unlink()

        self.log(f"generation {n}: training a teacher for {self.config['teacher_every']} generations")
        if last is not None:
            before = self.dir / "teachers" / f"gen-{last:04d}.pt"
            study(load_teacher(before, device), further_round(settings), path, load_teacher(before, device), seen_further)
        else:
            if not first.exists():
                study(Teacher().to(device), settings, first)
            self.log(f"generation {n}: the teacher's second round")
            study(load_teacher(first, device), further_round(settings), path, load_teacher(first, device))
            first.unlink()

    def varied(self, files: list[Path], deadline: float | None) -> list[Path]:
        """A file of new positions for each of `files`, made from its own, writing those that are
        missing and removing those of files that no longer count."""
        folder, times = self.dir / "varied", self.config["varied"]
        made = [folder / f"varied-{file.name}" for file in files] if times > 0 else []
        for old in set(folder.iterdir()) - set(made):
            old.unlink()
        missing = [file for file, out in zip(files, made) if not out.exists()]
        if missing:
            self.log(f"making new positions from those of {len(missing)} file(s)")
        for i in range(0, len(missing), 100):
            self.run_engine(
                [
                    "vary", "--from", ",".join(map(str, missing[i : i + 100])), "--out", folder,
                    "--times", times, "--threads", self.config["selfplay_threads"],
                ],
                deadline,
            )
        return made

    def lessons(self, path: Path, files: list[Path], device: torch.device, deadline: float | None) -> list[Path]:
        """The lessons of the teacher at `path` on the positions of `files`, writing those that
        are missing and removing those that no longer count: an earlier teacher's, and those of
        games that have left the window."""
        folder = self.dir / "lessons" / path.stem
        folder.mkdir(exist_ok=True)
        lessons = [folder / file.name for file in files]
        for old in (self.dir / "lessons").iterdir():
            if old != folder:
                shutil.rmtree(old)
        for old in folder.iterdir():
            if old not in lessons:
                old.unlink()
        missing = [(file, out) for file, out in zip(files, lessons) if not out.exists()]
        if missing:
            self.log(f"{path.stem}'s teacher writes its lessons on {len(missing)} file(s)")
            teacher = load_teacher(path, device)
            # What the recorded searches found helps only the lessons of the run's first teacher.
            first = f"gen-{min(self.trained_teachers()):04d}"
            found_share = 0.5 if path.stem == first else 0.0
        for file, out in missing:
            if deadline is not None and time.time() >= deadline:
                raise Stop
            seed = zlib.crc32(file.name.encode())
            write_lessons(teacher, file, out, self.config["lesson_knowledge"], seed, found_share)
        return lessons

    # --- training ----------------------------------------------------------------------------

    def mark_changes(self, n: int):
        """Marks on the charts what is new about how generation n learned, besides the settings."""
        before, now = self.gen_info(n - 1), self.gen_info(n)
        changes = []
        if now.get("teacher") != before.get("teacher"):
            changes.append("new teacher")
        if now["fresh"] != before.get("fresh", now["fresh"]):
            changes.append("from new weights" if now["fresh"] else "each network from the last")
        if changes:
            self.state.setdefault("events", []).append({"generation": n, "label": ", ".join(changes)})

    def train(self, g: int, deadline: float | None):
        """Trains generation g + 1 on the newest generations' data, or on its teacher's lessons
        about them, and exports it. It starts from new weights, or from generation g's if that had
        a teacher as well (`carry_on`) or with `fresh` off."""
        c = self.config
        n = g + 1
        first = max(0, g - self.window(g) + 1)
        files = [self.data(k) for k in range(first, g + 1) if self.data(k).exists()]
        sources = f"generations {first}..{g}"
        teacher, varied = self.teacher(n), []
        if teacher is not None:
            if more := sorted((self.dir / "positions").glob("*.jqd")):
                files += more
                sources += f", {len(more)} file(s) of positions/"
            if varied := self.varied(files, deadline):
                sources += " and positions made from them"
        positions = count_records(files + varied)
        steps = int(c["passes"] * positions / c["batch_size"])
        steps = max(c["min_steps"], min(c["max_steps"], steps))
        device = pick_device(c["device"])
        carry_on = c["carry_on"] and teacher is not None and "teacher" in self.gen_info(g)
        fresh = c["fresh"] and not carry_on
        if carry_on:
            lr, lr_final = c["carry_on_lr"], c["lr_final"]
        elif fresh:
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
            weight_decay=c["weight_decay"],
            loader_threads=c["loader_threads"],
            in_memory=c["in_memory"],
            rounds=c["rounds"],
            seed=n * 1000003,
        )
        seed_everything(n)
        model = Nnue(arch()).to(device)
        optimizer = make_optimizer(model, settings)
        start = 0
        partial = self.checkpoint(n)

        def saved(path: Path):
            """A checkpoint's state, if it is of this model's architecture: one saved by an engine
            whose networks were built differently is left alone."""
            if not path.exists():
                return None
            state = torch.load(path, map_location=device, weights_only=False)
            mine = model.state_dict()
            if any(k not in mine or mine[k].shape != v.shape for k, v in state["model"].items()):
                self.log(f"generation {n}: {path.name} is of another architecture; not using it")
                return None
            return state

        def resume(state: dict):
            """Goes on from a checkpoint: from its weights, and from its optimizer's averages
            if it has them and they are of the same groups of parameters. The weight decay is the
            config's, which may have changed since."""
            model.load_state_dict(state["model"])
            averages = state.get("optimizer")
            if averages and len(averages["param_groups"]) == len(optimizer.param_groups):
                decays = [group["weight_decay"] for group in optimizer.param_groups]
                optimizer.load_state_dict(averages)
                for group, decay in zip(optimizer.param_groups, decays):
                    group["weight_decay"] = decay

        state = saved(partial)
        taught_by = teacher.stem if teacher is not None else None
        if state is not None and state.get("teacher") != taught_by:
            self.log(f"generation {n}: {partial.name} did not learn from {taught_by or 'the games'}; starting over")
            state = None
        if state is not None:
            resume(state)
            start = state["step"]
            settings.steps = state.get("steps", steps)
            self.log(f"generation {n}: resuming training at step {start}")
        elif not fresh and g >= 1 and (state := saved(self.checkpoint(g))) is not None:
            resume(state)
        if teacher is not None:
            # A lesson's score is all its target, for the knowledge that its pools show.
            settings.lam, settings.knowledge = 1.0, (1.0, 0.0, 0.0, 0.0)
        if start < settings.steps:
            early = self.start_early_selfplay(g)
            try:
                if teacher is not None:
                    if not teacher.exists():
                        self.train_teacher(n, files, device, deadline)
                    files = self.lessons(teacher, files + varied, device, deadline)
                    positions = count_records(files)
                self.log(
                    f"generation {n}: training {'new weights' if fresh else f'from generation {g}'} on "
                    f"{device}, {positions:,} positions from {sources}, "
                    f"{f'lambda {settings.lam}' if teacher is None else f'taught by {taught_by}'}, "
                    f"lr {settings.lr:.0e} to {settings.lr_final:.0e}, {settings.steps} steps"
                )
                extra = {"generation": n, "teacher": taught_by}
                reached = train(model, optimizer, files, settings, partial, start, extra, deadline, self.log)
            finally:
                self.stop_early_selfplay(early)
            if reached < settings.steps:
                self.save()
                raise Stop
        info = self.gen_info(n)
        info["validation"] = validate(model, [self.validation_data(g)], device, settings.lam)
        info["train_steps"] = settings.steps
        info["lambda"] = settings.lam
        if teacher is not None:
            info["teacher"] = taught_by
        info["trained_on"] = [first, g]
        info["fresh"] = fresh
        self.mark_changes(n)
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
        self.keep_weights(g)

    def keep_weights(self, g: int):
        """Leaves only the weights in generation g's checkpoint, a third of its size: nothing goes
        on from its optimizer's averages once the next generation has been trained."""
        path = self.checkpoint(g)
        if path.exists():
            state = torch.load(path, map_location="cpu", weights_only=False)
            if state.pop("optimizer", None):
                save_atomic(state, path)
