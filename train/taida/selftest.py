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
from .teacher import (
    Teacher,
    TeacherSettings,
    further_round,
    load_records,
    load_teacher,
    save_teacher,
    seen_further,
    train_teacher,
    write_lessons,
)
from .trainer import TrainSettings, make_optimizer, train, turns
from .verify import compare, stack_offsets

CPU = torch.device("cpu")
# Whose knowledge the lessons are for: the side to move's, its opponent's, a spectator's.
KNOWLEDGE = (0.5, 0.4, 0.1)


def engine(*args) -> str:
    """What the engine's program prints."""
    return subprocess.run([str(PROGRAM), *map(str, args)], check=True, capture_output=True, encoding="utf-8").stdout


def check_selfplay(folder: Path) -> Path:
    """Plays a few games; returns their records."""
    games = folder / "games.jqd"
    played = summary(engine("selfplay", "--out", games, "--games", 40, "--threads", 4, "--nodes", 400,
                            "--explore-plies", 400, "--explore-prob", 0.35, "--explore-margin", 1.0, "--seed", 7))
    assert played["games"] == 40 == count_games(games), played
    print(f"self-play: {played['games']} games, {played['positions']} positions")
    return games


def check_teacher(folder: Path, games: Path) -> list[Path]:
    """Trains a small teacher on the games, in every way the loop does; returns its lessons, on the
    games' positions and on new ones made from them."""
    records = load_records([games], CPU, most=10**6)
    study = TeacherSettings(steps=30, batch_size=256, parts=2, warmup=5, log_every=10)
    partial, first, last = folder / "teacher.partial", folder / "first.pt", folder / "teacher.pt"
    teacher = Teacher(width=32, layers=1, heads=2).to(CPU)
    # Stopped at once, and then resumed from its checkpoint.
    assert train_teacher(teacher, records, study, partial, stop_at=time.time()) == 0
    assert train_teacher(teacher, records, study, partial) == study.steps
    save_teacher(teacher, first)
    for how in ({}, {"retarget": seen_further}):
        partial.unlink()
        before = load_teacher(first, CPU)
        assert train_teacher(teacher, records, further_round(study), partial, before, **how) == study.steps
    save_teacher(teacher, last)

    lessons, new_lessons = folder / "lessons.jqd", folder / "new-lessons.jqd"
    written = write_lessons(load_teacher(last, CPU), games, lessons, KNOWLEDGE, seed=1, found_share=0.5)
    assert written == len(records) == count_records(lessons), written
    made = summary(engine("vary", "--from", games, "--out", folder, "--threads", 2))["positions"]
    judged = write_lessons(load_teacher(last, CPU), folder / f"varied-{games.name}", new_lessons, KNOWLEDGE, seed=1)
    assert judged == made > 100, (judged, made)
    print(f"teacher: {written} lessons, and {made} on new positions")
    return [lessons, new_lessons]


def check_training(folder: Path, lessons: list[Path], games: Path) -> Path:
    """Trains a network on the lessons, with their files taking turns in memory, and checks that the
    engine computes what the trainer does; returns the network."""
    model = Nnue(arch())
    settings = TrainSettings(batch_size=512, steps=60, lr=2e-3, lr_final=2e-4, lam=1.0, knowledge=(1.0, 0.0, 0.0, 0.0),
                             loader_threads=1, log_every=20, in_memory=max(map(count_records, lessons)), rounds=2)
    dealt = turns(lessons, settings)
    assert len(dealt) > 2 and all(sum(file in turn for turn in dealt) == 2 for file in lessons), dealt
    assert all(turns(lessons, replace(settings, in_memory=1))), "a turn without files"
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
        raise SystemExit(f"{PROGRAM} is missing: cargo build --release -p taida -p taida-loader")
    torch.manual_seed(1)
    with tempfile.TemporaryDirectory() as folder:
        games = check_selfplay(Path(folder))
        lessons = check_teacher(Path(folder), games)
        net = check_training(Path(folder), lessons, games)
        check_match(net)
    print("selftest passed")
    return 0
