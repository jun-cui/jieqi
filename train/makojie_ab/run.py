"""Makojie AB's training run: self-play with the engine's own program, training its network in
PyTorch, exporting it in the engine's integer format, and matches between generations. The loop
around these, the ratings and the chart are jieqi_train's.

Besides the shared folders, a Makojie AB run keeps:

    data/gen-N.jqd        self-play records of the games generation N played
    data/gen-N-asked.jqd  positions that these games' searches asked the network about, without a
                          score or a result, for the teacher to judge
    data/gen-N-val.jqd    a few more games of generation N, never trained on
    games/gen-N.jgrl      some of its games as arbiter records, to look at in the GUI
    checkpoints/          the trainer's state during a generation and after the newest, and the
                          weights of those before it
    teacher.pt            the teacher that the networks learn from, which itself learns on
    futures/gen-N.npy     how generation N's games went on from each of their positions, which is
                          what the teacher learns
    lessons/              what it said of each file of records: gen-N-by-M.jqd holds its lessons on
                          generation N's positions, written when it taught generation M
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import time
import zlib
from contextlib import contextmanager
from pathlib import Path

import torch

from jieqi_train.files import replacing
from jieqi_train.runs import EXE, REPO, Run, Stop

from .loader import Loader, arch
from .model import Nnue, net_format, quantize
from .records import count_games, count_records, game_results, quiet, read_records
from .settings import DEFAULTS, TRACKED
from .teacher import Study, Teacher, load_records, write_futures, write_lessons
from .trainer import TrainSettings, make_optimizer, pick_device, resume, train, validate
from .verify import compare, stack_offsets

PROGRAM = REPO / "target" / "release" / f"makojie-ab{EXE}"


class MakojieAbRun(Run):
    ENGINE = "makojie-ab"
    TITLE = "Makojie AB"
    DEFAULTS = DEFAULTS
    TRACKED = TRACKED
    FOLDERS = Run.FOLDERS + ("data", "games", "checkpoints", "futures", "lessons")
    PROGRAM = PROGRAM
    BUILD = ("makojie-ab-loader",)
    NETWORK = "makojie-ab.jnn"
    MATCH_OPTIONS = "threads=1,hash_mb=16"

    @classmethod
    def build(cls):
        """Builds the data loader, and the engine with a profile of its own search, which makes it
        about 2% faster (engine/profile-build), or without one where Rust's LLVM tools are missing."""
        super().build()
        if subprocess.run(["cargo", "profile-build"], cwd=REPO).returncode != 0:
            print("building Makojie AB without a profile", flush=True)
            subprocess.run(["cargo", "build", "--release", "-p", "makojie-ab"], cwd=REPO, check=True)

    @classmethod
    def selftest(cls) -> int:
        from .selftest import main

        return main()

    # --- paths ------------------------------------------------------------------------------

    def data(self, g: int) -> Path:
        return self.dir / "data" / f"gen-{g:04d}.jqd"

    def asked(self, g: int) -> Path:
        return self.dir / "data" / f"gen-{g:04d}-asked.jqd"

    def futures(self, g: int) -> Path:
        return self.dir / "futures" / f"gen-{g:04d}.npy"

    def validation_data(self, g: int) -> Path:
        return self.dir / "data" / f"gen-{g:04d}-val.jqd"

    def checkpoint(self, g: int) -> Path:
        return self.dir / "checkpoints" / f"gen-{g:04d}.pt"

    def window(self, g: int) -> range:
        """The generations of games that the network after generation g trains on: the last
        `window`, but no more than `window_share` of all so far (and at least `window_min`), as
        the games of a young run go stale quickly."""
        c = self.config
        most = max(c["window_min"], min(c["window"], int((g + 1) * c["window_share"])))
        return range(max(0, g + 1 - most), g + 1)

    # --- what the shared run asks of the engine ----------------------------------------------

    def prepare(self):
        """Makes a new run's first network, which knows nothing, and refuses a run whose networks
        this engine cannot read: one of an earlier network format."""
        first = self.net(0)
        if not first.exists():
            self.run_engine(["net", "zero", "--out", first])
        made, reads = net_format(first), arch().format_version
        if made != reads:
            raise SystemExit(
                f"run {self.name} was trained with networks of format {made}, and Makojie AB reads "
                f"format {reads}: start a new run"
            )

    def signature(self) -> int | None:
        """The nodes of a short fixed search with the zero network, and the search's parameters:
        the same for the same search, and different after nearly any change to it, while a mere
        rebuild leaves it alone. (A depth-limited search is never stopped in the middle of an
        iteration, so changes to how stopped searches end show in the parameters alone.) The
        design of the networks counts too."""

        def answer(*args) -> str:
            command = [str(PROGRAM), *map(str, args)]
            return subprocess.run(command, capture_output=True, text=True, timeout=120, check=True).stdout

        try:
            nodes = int(answer("bench", 3, "--net", self.net(0)).splitlines()[-1].split()[0])
            design = f"{answer('params')}\nformat={arch().format_version}"
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            return None
        return nodes ^ (int.from_bytes(hashlib.sha256(design.encode()).digest()[:6], "little") << 16)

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

    def selfplay_args(self, g: int, out: Path, games: int, threads: int, net: Path) -> list:
        """The engine's arguments for `games` of generation g's self-play games, played with `net`
        and appended to `out`."""
        c = self.config
        explore = c["gen0_explore"] if g == 0 else c["explore"]
        # Other games every time: those of a session that was stopped are there already.
        seed = int(time.time() * 1000) ^ (g << 32)
        more = []
        if g and out == self.data(g):
            more += ["--asked", c["asked"], "--asked-out", self.asked(g)]
            more += ["--from", self.data(g - 1), "--from-dark", c["late_dark"], "--from-share", c["late_share"]]
        return [
            "selfplay", "--out", out, "--net", net, "--games", games, "--threads", threads, "--seed", seed,
            "--nodes", c["selfplay_nodes"], "--explore-plies", explore["plies"],
            "--explore-prob", explore["prob"], "--explore-margin", explore["margin"], "--max-plies", c["max_plies"],
            "--samples", c["samples"] if g else 0, "--sample-nodes", c["sample_nodes"], *more,
        ]

    def play_games(self, g: int, path: Path, target: int, deadline: float | None, more: list):
        """Plays as many of generation g's games as `path` lacks of `target`; `more` is added to
        the engine's arguments."""
        done = count_games(path)
        if done < target:
            self.log(f"generation {g}: self-play, {target - done} games to {path.name} ({done} done)")
            args = self.selfplay_args(g, path, target - done, self.config["selfplay_threads"], self.net(g))
            self.run_engine(args + more, deadline)

    def selfplay(self, g: int, deadline: float | None):
        c, info, path = self.config, self.gen_info(g), self.data(g)
        kept = ["--records", self.dir / "games" / f"gen-{g:04d}.jgrl", "--records-every", c["records_every"]]
        began, done = time.time(), count_games(path)
        try:
            self.play_games(g, path, c["games_per_generation"], deadline, kept if c["records_every"] else [])
        finally:
            if played := count_games(path) - done:
                # Over every session that played some of this generation's games.
                info["selfplay_seconds"] = info.get("selfplay_seconds", 0.0) + time.time() - began
                info["selfplay_games"] = info.get("selfplay_games", 0) + played
        self.play_games(g, self.validation_data(g), c["validation_games"], deadline, [])
        info["games"] = count_games(path)
        info["positions"] = count_records(path)
        info["results"] = game_results(path)
        if "selfplay_seconds" in info:
            info["games_per_second"] = info["selfplay_games"] / info["selfplay_seconds"]

    @contextmanager
    def early_selfplay(self, g: int, threads: int):
        """While generation g + 1 trains on the GPU, the CPU would mostly wait: instead it plays
        the first of generation g + 1's games with generation g's network, on the `threads` that
        the training leaves it and at a low priority. One generation older than the rest of their
        file, these games are as good as any in a window of dozens of generations; a young run's
        networks change too fast for that, so it waits for `overlap_from`. The games written by
        the end of the training stay, and the self-play phase plays the rest with the new network."""
        c, n = self.config, g + 1
        path = self.data(n)
        done = count_games(path)
        left = c["games_per_generation"] - done
        if not c["overlap"] or g < c["overlap_from"] or left <= 0:
            yield
            return
        command = [str(arg) for arg in (PROGRAM, *self.selfplay_args(n, path, left, threads, self.net(g)))]
        if sys.platform == "win32":
            low = {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS}
        else:
            low = {"preexec_fn": lambda: os.nice(10)}
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=REPO, **low)
        try:
            yield
        finally:
            process.terminate()
            process.wait()
            played = count_games(path) - done
            info = self.gen_info(n)
            info["early_games"] = info.get("early_games", 0) + played
            if played > 0:
                self.log(f"generation {n}: {played} of its games played by generation {g} during training")

    # --- the teacher -------------------------------------------------------------------------

    def teach(self, n: int, window: range, device: torch.device, deadline: float | None) -> list[Path]:
        """The teacher's part of generation n: it learns for some more steps from how the games of
        `window` ended, and writes lessons on these and on what their searches asked about. Returns
        the lessons that generation n learns from. Raises Stop if the deadline comes first."""
        played = {self.data(g): self.futures(g) for g in window if self.data(g).exists()}
        info, path = self.gen_info(n), self.dir / "teacher.pt"
        study = Study.load(path, device) if path.exists() else Study(Teacher().to(device))
        if "teacher" not in info:
            # The more games there are, the harder they are to learn by heart.
            passes = self.config["teacher_passes"] * len(played) ** 0.25
            added = len(quiet(read_records(self.data(window[-1]))))
            info["teacher"] = study.step + round(passes * added / study.settings.batch_size)
            # At once, or a session that is killed while the teacher learns makes it learn more.
            self.save()
        until = info["teacher"]
        if study.step < until:
            # The games that it has not seen yet, as it judges them now; those of generation 0,
            # when it knows nothing, by their results.
            for data, futures in played.items() if n > 1 else ():
                if not futures.exists():
                    write_futures(study.teacher, data, futures, self.config["look_ahead"])
            # Twice as many as it sees: some of them are not quiet.
            most = 2 * (until - study.step) * study.settings.batch_size
            records = load_records(played, device, most, seed=n)
            if not study.train(records, until, path, deadline, self.log):
                raise Stop
        # No later generation learns from games that have left the window.
        for old in set((self.dir / "futures").iterdir()) - set(played.values()):
            old.unlink()
        asked = [self.asked(g) for g in window if self.asked(g).exists()]
        return self.lessons(n, study.teacher, [*played, *asked], deadline)

    def lessons(self, n: int, teacher: Teacher, files: list[Path], deadline: float | None) -> list[Path]:
        """The lessons that generation n learns from, one file for each of `files`. The teacher
        writes those that are missing, and as it knows more by now than when it wrote the others,
        some of these again, the oldest first: `lessons_per_generation` positions in all. Those of
        games that have left the window go."""
        folder, wanted = self.dir / "lessons", {file.stem: file for file in files}
        written: dict[str, int] = {}
        for path in sorted(folder.glob("gen-*-by-*.jqd")):
            name, by = path.stem.split("-by-")
            if name in wanted:
                written[name] = max(int(by), written.get(name, 0))
        budget = self.config["lessons_per_generation"]
        budget -= sum(count_records(wanted[name]) for name, by in written.items() if by == n)
        for name in sorted(wanted, key=lambda name: (written.get(name, -1), name)):
            if written.get(name) == n or (name in written and budget <= 0):
                continue
            if deadline is not None and time.time() >= deadline:
                raise Stop
            out = folder / f"{name}-by-{n:04d}.jqd"
            write_lessons(teacher, wanted[name], out, self.config["lesson_knowledge"], zlib.crc32(out.name.encode()))
            written[name] = n
            budget -= count_records(wanted[name])
        lessons = [folder / f"{file.stem}-by-{written[file.stem]:04d}.jqd" for file in files]
        for old in set(folder.iterdir()) - set(lessons):
            old.unlink()
        self.log(
            f"generation {n}: lessons on {len(files)} file(s), {list(written.values()).count(n)} of them new, "
            f"the oldest from generation {min(written.values())}"
        )
        return lessons

    # --- training ----------------------------------------------------------------------------

    def train_settings(self, n: int, positions: int) -> tuple[bool, TrainSettings]:
        """Whether generation n starts from new weights, and how it trains on so many positions: from
        new weights until the run has grown (`carry_on_from`), and after that from the last one's, so
        that the steps add up."""
        c = self.config
        fresh = n < c["carry_on_from"]
        return fresh, TrainSettings(
            batch_size=c["batch_size"],
            steps=max(c["min_steps"], min(c["max_steps"], int(c["passes"] * positions / c["batch_size"]))),
            lr=c["lr"] if fresh else c["carry_on_lr"],
            lr_final=c["lr_final"],
            weight_decay=c["weight_decay"],
            loader_threads=c["loader_threads"],
            in_memory=c["in_memory"],
            rounds=c["rounds"],
            seed=n * 1000003,
        )

    def train(self, g: int, deadline: float | None):
        """Trains generation g + 1 on the teacher's lessons about the window's games, and exports
        it."""
        c, n = self.config, g + 1
        window, device = self.window(g), pick_device(c["device"])
        with self.early_selfplay(g, c["selfplay_threads"]):
            files = self.teach(n, window, device, deadline)
        fresh, settings = self.train_settings(n, sum(map(count_records, files)))

        torch.manual_seed(n)
        model = Nnue(arch()).to(device)
        optimizer = make_optimizer(model, settings)
        start = 0
        if self.checkpoint(n).exists():
            # That of a session which was stopped.
            state = torch.load(self.checkpoint(n), map_location=device)
            resume(state, model, optimizer)
            start, settings.steps = state["step"], state["steps"]
            self.log(f"generation {n}: resuming training at step {start}")
        elif not fresh:
            resume(torch.load(self.checkpoint(g), map_location=device), model, optimizer)

        if start < settings.steps:
            self.log(
                f"generation {n}: training {'new weights' if fresh else f'from generation {g}'} on "
                f"{device}, {sum(map(count_records, files)):,} lessons on generations {window[0]}..{g}, "
                f"lr {settings.lr:.0e} to {settings.lr_final:.0e}, {settings.steps} steps"
            )
            with self.early_selfplay(g, max(1, c["selfplay_threads"] - c["loader_threads"])):
                reached = train(model, optimizer, files, settings, self.checkpoint(n), start, deadline, self.log)
            if reached < settings.steps:
                raise Stop

        info = self.gen_info(n)
        info["validation"] = validate(model, self.validation_data(g), device)
        info["train_steps"] = settings.steps
        info["trained_on"] = [window[0], g]
        info["fresh"] = fresh
        self.log(f"generation {n}: validation {info['validation']}")
        info["verify"] = self.export(n, model)
        self.log(f"generation {n}: exported {self.net(n).name}, engine vs trainer {info['verify']}")
        self.keep_weights(g)

    def export(self, n: int, model: Nnue) -> dict:
        """Writes generation n's network, and returns how far the engine's output with it is from
        the trainer's.

        Rounding can shift a layer stack's output on average, by as much as a sixth of a logit
        (which cost one generation 10 to 20 Elo). So the network is written twice: the first
        measures each stack's shift on validation positions, and the second takes it off. The
        comparison is made on other positions."""
        description = f"{self.name} gen {n}"
        with Loader([self.validation_data(n - 1)]) as loader, replacing(self.net(n)) as new:
            new.write_bytes(quantize(model, description))
            offsets = stack_offsets(model, new, loader, 1000, 3000)
            new.write_bytes(quantize(model, description, offsets))
            return {**compare(model, new, loader, 1000), "offsets_removed": [round(o, 4) for o in offsets]}

    def keep_weights(self, g: int):
        """Leaves only the weights in generation g's checkpoint, a third of its size: nothing goes
        on from its optimizer's averages once the next generation has been trained."""
        path = self.checkpoint(g)
        if path.exists():
            state = torch.load(path, map_location="cpu")
            if state.pop("optimizer", None):
                with replacing(path) as new:
                    torch.save(state, new)
