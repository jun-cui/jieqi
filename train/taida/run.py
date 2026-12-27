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
from contextlib import contextmanager
from pathlib import Path

import torch

from jieqi_train.files import replacing
from jieqi_train.runs import EXE, REPO, Run, Stop, scheduled, short

from .loader import Loader, arch
from .model import Nnue, net_format, quantize
from .records import count_games, count_records, game_results
from .settings import DEFAULTS, TRACKED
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
from .trainer import TrainSettings, make_optimizer, pick_device, resume, train, validate
from .verify import compare, stack_offsets

PROGRAM = REPO / "target" / "release" / f"taida{EXE}"
# How the charts name a schedule's value.
SCHEDULES = {"lambda": "λ {}", "selfplay_nodes": "{} nodes", "samples": "{} samples a move"}


def lam_at(schedule, g: int) -> float:
    """The share of the search's score in generation g's target: none before the schedule's first step."""
    return scheduled(schedule, g, before=0.0)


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

    @classmethod
    def build(cls):
        """Builds the data loader, and the engine with a profile of its own search, which makes it
        about 2% faster (engine/profile-build), or without one where Rust's LLVM tools are missing."""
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

    def teacher(self, n: int) -> Path:
        """The teacher trained for generation n and those after it."""
        return self.dir / "teachers" / f"gen-{n:04d}.pt"

    def trained_teachers(self) -> list[int]:
        """The first generations of the teachers trained so far."""
        return sorted(int(path.stem[4:]) for path in (self.dir / "teachers").glob("gen-????.pt"))

    def teacher_of(self, n: int) -> Path | None:
        """The teacher that generation n learns from, which may still have to be trained; none
        before `teacher_from`."""
        c = self.config
        if n < c["teacher_from"]:
            return None
        serving = [k for k in self.trained_teachers() if 0 <= n - k < c["teacher_every"]]
        return self.teacher(max(serving, default=n))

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
                f"run {self.name} was trained with networks of format {made}, and Taida reads "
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

    def describe_change(self, key: str, before, now, n: int) -> str | None:
        if key not in SCHEDULES:
            return super().describe_change(key, before, now, n)
        at = lam_at if key == "lambda" else scheduled
        old, new = short(at(before, n)), short(at(now, n))
        return SCHEDULES[key].format(f"{old} → {new}") if old != new else None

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
        return [
            "selfplay", "--out", out, "--net", net, "--games", games, "--threads", threads, "--seed", seed,
            "--nodes", scheduled(c["selfplay_nodes"], g), "--explore-plies", explore["plies"],
            "--explore-prob", explore["prob"], "--explore-margin", explore["margin"], "--max-plies", c["max_plies"],
            "--samples", scheduled(c["samples"], g), "--sample-nodes", c["sample_nodes"],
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
    def early_selfplay(self, g: int):
        """While generation g + 1 trains on the GPU, the CPU would mostly wait: instead it plays
        the first of generation g + 1's games with generation g's network, at a low priority that
        leaves the trainer the threads it needs. One generation older than the rest of their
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
        threads = max(1, c["selfplay_threads"] - c["loader_threads"])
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

        def study(settings: TeacherSettings, out: Path, before: Path | None = None, retarget=corrected):
            """One round, from new weights or from those of the teacher `before`."""
            teacher = load_teacher(before, device) if before else Teacher().to(device)
            guide = load_teacher(before, device) if before else None
            reached = train_teacher(teacher, records, settings, partial, guide, retarget, deadline, self.log)
            if reached < settings.steps:
                raise Stop
            save_teacher(teacher, out)
            partial.unlink()

        self.log(f"generation {n}: training a teacher for {self.config['teacher_every']} generations")
        if last is not None:
            study(further_round(settings), path, self.teacher(last), seen_further)
        else:
            if not first.exists():
                study(settings, first)
            self.log(f"generation {n}: the teacher's second round")
            study(further_round(settings), path, first)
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

    def lessons(self, teacher: Path, files: list[Path], device: torch.device, deadline: float | None) -> list[Path]:
        """The lessons of a teacher on the positions of `files`, writing those that are missing and
        removing those that no longer count: an earlier teacher's, and those of games that have
        left the window."""
        folder = self.dir / "lessons" / teacher.stem
        folder.mkdir(exist_ok=True)
        lessons = [folder / file.name for file in files]
        for old in set(folder.parent.iterdir()) - {folder}:
            shutil.rmtree(old)
        for old in set(folder.iterdir()) - set(lessons):
            old.unlink()
        missing = [(file, out) for file, out in zip(files, lessons) if not out.exists()]
        if missing:
            self.log(f"{teacher.stem}'s teacher writes its lessons on {len(missing)} file(s)")
            model = load_teacher(teacher, device)
            # What the recorded searches found helps only the lessons of the run's first teacher.
            found_share = 0.5 if teacher == self.teacher(min(self.trained_teachers())) else 0.0
        for file, out in missing:
            if deadline is not None and time.time() >= deadline:
                raise Stop
            seed = zlib.crc32(file.name.encode())
            write_lessons(model, file, out, self.config["lesson_knowledge"], seed, found_share)
        return lessons

    # --- training ----------------------------------------------------------------------------

    def material(self, n: int, taught: bool, deadline: float | None) -> tuple[list[Path], list[Path], str]:
        """What generation n learns from: files of recorded positions, files of new positions made
        from those, which only a teacher can judge, and what all of them are, in words."""
        window = self.window(n - 1)
        files = [self.data(k) for k in window if self.data(k).exists()]
        words = f"generations {window[0]}..{window[-1]}"
        if not taught:
            return files, [], words
        if more := sorted((self.dir / "positions").glob("*.jqd")):
            files += more
            words += f", {len(more)} file(s) of positions/"
        if varied := self.varied(files, deadline):
            words += " and positions made from them"
        return files, varied, words

    def train_settings(self, n: int, taught: bool, positions: int) -> tuple[bool, TrainSettings]:
        """Whether generation n starts from new weights, and how it trains on so many positions. It
        goes on from the last one's weights if both have a teacher (`carry_on`), or with `fresh`
        off."""
        c = self.config
        carry_on = c["carry_on"] and taught and "teacher" in self.gen_info(n - 1)
        fresh = c["fresh"] and not carry_on
        if carry_on:
            lr, lr_final = c["carry_on_lr"], c["lr_final"]
        elif fresh:
            lr, lr_final = c["lr"], c["lr_final"]
        else:
            lr = max(c["lr_min"], c["lr"] * c["lr_decay"] ** (n - 1))
            lr_final = lr / 10
        return fresh, TrainSettings(
            batch_size=c["batch_size"],
            steps=max(c["min_steps"], min(c["max_steps"], int(c["passes"] * positions / c["batch_size"]))),
            lr=lr,
            lr_final=lr_final,
            # A lesson's score is all its target, for the knowledge that its pools show.
            lam=1.0 if taught else lam_at(c["lambda"], n),
            knowledge=(1.0, 0.0, 0.0, 0.0) if taught else tuple(c["knowledge"]),
            weight_decay=c["weight_decay"],
            loader_threads=c["loader_threads"],
            in_memory=c["in_memory"],
            rounds=c["rounds"],
            seed=n * 1000003,
        )

    def restore(self, n: int, model: Nnue, optimizer: torch.optim.Optimizer, taught_by: str | None) -> dict | None:
        """Goes on from generation n's own checkpoint, that of a session which was stopped, and
        returns it, or None if there is none that learned from the same teacher (or from none)."""
        path = self.checkpoint(n)
        if not path.exists():
            return None
        state = torch.load(path, map_location=model.bias.device)
        if state["teacher"] != taught_by:
            self.log(f"generation {n}: {path.name} did not learn from {taught_by or 'the games'}; starting over")
            return None
        resume(state, model, optimizer)
        self.log(f"generation {n}: resuming training at step {state['step']}")
        return state

    def train(self, g: int, deadline: float | None):
        """Trains generation g + 1 on the newest generations' data, or on its teacher's lessons
        about them, and exports it."""
        n, teacher = g + 1, self.teacher_of(g + 1)
        taught_by = teacher.stem if teacher else None
        files, varied, sources = self.material(n, bool(teacher), deadline)
        fresh, settings = self.train_settings(n, bool(teacher), sum(map(count_records, files + varied)))

        device = pick_device(self.config["device"])
        torch.manual_seed(n)
        model = Nnue(arch()).to(device)
        optimizer = make_optimizer(model, settings)
        start = 0
        if state := self.restore(n, model, optimizer, taught_by):
            start, settings.steps = state["step"], state["steps"]
        elif not fresh and self.checkpoint(g).exists():
            resume(torch.load(self.checkpoint(g), map_location=device), model, optimizer)

        if start < settings.steps:
            with self.early_selfplay(g):
                if teacher:
                    if not teacher.exists():
                        self.train_teacher(n, files, device, deadline)
                    files = self.lessons(teacher, files + varied, device, deadline)
                self.log(
                    f"generation {n}: training {'new weights' if fresh else f'from generation {g}'} on "
                    f"{device}, {sum(map(count_records, files)):,} positions from {sources}, "
                    f"{f'taught by {taught_by}' if teacher else f'lambda {settings.lam}'}, "
                    f"lr {settings.lr:.0e} to {settings.lr_final:.0e}, {settings.steps} steps"
                )
                extra = {"teacher": taught_by}
                reached = train(model, optimizer, files, settings, self.checkpoint(n), start, extra, deadline, self.log)
            if reached < settings.steps:
                raise Stop

        info = self.gen_info(n)
        info["validation"] = validate(model, self.validation_data(g), device, settings.lam)
        info["train_steps"] = settings.steps
        info["lambda"] = settings.lam
        if teacher:
            info["teacher"] = taught_by
        info["trained_on"] = [self.window(g)[0], g]
        info["fresh"] = fresh
        self.mark_new(n)
        self.log(f"generation {n}: validation {info['validation']}")
        info["verify"] = self.export(n, model)
        self.log(f"generation {n}: exported {self.net(n).name}, engine vs trainer {info['verify']}")
        self.keep_weights(g)

    def mark_new(self, n: int):
        """Marks on the charts what is new about how generation n learned, besides the settings."""
        before, now = self.gen_info(n - 1), self.gen_info(n)
        changes = []
        if now.get("teacher") != before.get("teacher"):
            changes.append("new teacher")
        if now["fresh"] != before.get("fresh", now["fresh"]):
            changes.append("from new weights" if now["fresh"] else "each network from the last")
        if changes:
            self.mark(n, ", ".join(changes))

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
