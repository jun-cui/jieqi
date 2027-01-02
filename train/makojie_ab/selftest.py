"""A quick end-to-end check of the pipeline on the CPU: a few self-play games, a small teacher
that learns from them, a little training on its lessons, an exported network that the engine
reads and agrees with, and a short match."""

from __future__ import annotations

import subprocess
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import torch

from jieqi_train.rating import fit, match_elo
from jieqi_train.runs import summary

from .loader import Loader, arch
from .model import Nnue, quantize
from .records import count_games, count_records
from .run import PROGRAM
from .teacher import Study, Teacher, TeacherSettings, load_records, load_teacher, write_futures, write_lessons
from .trainer import TrainSettings, make_optimizer, train, turns
from .verify import compare, stack_offsets

CPU = torch.device("cpu")
# Whose knowledge the lessons are for: the side to move's, its opponent's, a spectator's.
KNOWLEDGE = (0.5, 0.4, 0.1)


def engine(*args) -> str:
    """What the engine's program prints."""
    return subprocess.run([str(PROGRAM), *map(str, args)], check=True, capture_output=True, encoding="utf-8").stdout


def check_selfplay(folder: Path) -> list[Path]:
    """Plays a few games; returns the records of their positions and some from inside their searches,
    and those of more positions that no search judged."""
    games, asked = folder / "games.jqd", folder / "asked.jqd"
    played = summary(engine("selfplay", "--out", games, "--games", 40, "--threads", 4, "--nodes", 400,
                            "--explore-plies", 400, "--explore-prob", 0.35, "--explore-margin", 1.0,
                            "--samples", 0.5, "--sample-nodes", 50, "--asked", 1, "--asked-out", asked, "--seed", 7))
    assert played["games"] == 40 == count_games(games), played
    assert count_records(asked) > count_records(games) / 3, (count_records(asked), played)
    print(f"self-play: {played['games']} games, {played['positions']} positions, {count_records(asked)} from searches")
    return [games, asked]


def check_teacher(folder: Path, played: list[Path]) -> list[Path]:
    """Trains a small teacher on the games; returns its lessons on every file of positions."""
    futures = folder / "futures.npy"
    records = load_records({played[0]: futures}, CPU, most=10**6)
    settings = TeacherSettings(batch_size=256, parts=2, warmup=5, log_every=10)
    path = folder / "teacher.pt"
    study = Study(Teacher(width=32, layers=1, heads=2).to(CPU), settings)
    # Stopped at once, resumed from what it saved, and going on after that.
    assert not study.train(records, 20, path, stop_at=time.time())
    for until in (20, 30):
        study = Study.load(path, CPU, settings)
        assert study.train(records, until, path) and study.step == until
        # From here on it learns how the games went on, by its own opinion.
        write_futures(study.teacher, played[0], futures, look_ahead=20)
        records = load_records({played[0]: futures}, CPU, most=10**6)
    lessons = [folder / f"{file.stem}-lessons.jqd" for file in played]
    written = [write_lessons(load_teacher(path, CPU), *files, KNOWLEDGE, seed=1) for files in zip(played, lessons)]
    assert written[0] == len(records) and written == [*map(count_records, lessons)], written
    print(f"teacher: {sum(written)} lessons")
    return lessons


def check_training(folder: Path, lessons: list[Path], games: Path) -> Path:
    """Trains a network on the lessons, with files taking turns in memory, and checks that the engine
    computes what the trainer does; returns it."""
    settings = TrainSettings(batch_size=512, steps=60, lr=2e-3, lr_final=2e-4, loader_threads=1, log_every=20,
                             in_memory=max(map(count_records, lessons)), rounds=2)
    dealt = turns(lessons, settings)
    assert len(dealt) > 2 and all(sum(file in turn for turn in dealt) == 2 for file in lessons), dealt
    assert all(turns(lessons, replace(settings, in_memory=1))), "a turn without files"
    model = Nnue(arch())
    assert train(model, make_optimizer(model, settings), lessons, settings, folder / "network.pt") == settings.steps

    net = folder / "net.jnn"
    net.write_bytes(quantize(model, "selftest"))
    assert "selftest" in engine("net", "info", net)
    with Loader([games]) as loader:
        agreement = compare(model, net, loader, 500)
        # Measured and removed on the same positions, the offsets leave none there.
        offsets = stack_offsets(model, net, loader, 0, 500, least=1)
        net.write_bytes(quantize(model, "selftest", offsets))
        corrected = compare(model, net, loader, 500)
    print(f"engine vs trainer: {agreement}; with offsets {[round(o, 4) for o in offsets]} removed: {corrected}")
    assert agreement["mean_logit_error"] < 0.25, agreement
    assert abs(corrected["mean_offset"]) < 0.01, corrected
    return net


def check_match(net: Path):
    """Plays the network against the one that knows nothing. Forty games of training data are not
    meant to make it stronger: this checks that matches run and are rated."""
    result = summary(engine("match", "--net-a", net, "--net-b", "zero", "--games", 20, "--nodes", 400,
                            "--threads", 4, "--seed", "selftest"))
    wins, draws, losses = result["wins"], result["draws"], result["losses"]
    ratings = fit([{"a": "new", "b": "zero", "wins": wins, "draws": draws, "losses": losses}], "zero")
    elo, half = match_elo(wins, draws, losses)
    assert ratings["zero"] == (0.0, 0.0) and abs(ratings["new"][0] - elo) < 1, (ratings, elo)
    print(f"match against the zero network: +{wins} ={draws} -{losses} ({elo:+.0f} ± {half:.0f} Elo)")


def main() -> int:
    if not PROGRAM.exists():
        raise SystemExit(f"{PROGRAM} is missing: cargo build --release -p makojie-ab -p makojie-ab-loader")
    torch.manual_seed(1)
    with tempfile.TemporaryDirectory() as folder:
        played = check_selfplay(Path(folder))
        lessons = check_teacher(Path(folder), played)
        net = check_training(Path(folder), lessons, played[0])
        check_match(net)
    print("selftest passed")
    return 0
