"""A quick end-to-end check of the pipeline on the CPU: a few self-play games, a small teacher
that learns from them, a little training on its lessons, an exported network that the engine
reads and agrees with, and a short match."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import torch

from jieqi_train.rating import fit, match_elo

from .loader import Loader, arch
from .model import Nnue, quantize
from .run import PROGRAM, count_games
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


def engine(*args) -> dict:
    out = subprocess.run([str(PROGRAM), *map(str, args)], check=True, capture_output=True, text=True).stdout
    lines = [line for line in out.splitlines() if line.startswith("{")]
    return json.loads(lines[-1]) if lines else {}


def main() -> int:
    if not PROGRAM.exists():
        raise SystemExit(f"{PROGRAM} is missing: cargo build --release -p taida -p taida-loader")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        data = tmp / "games.jqd"
        summary = engine("selfplay", "--out", data, "--games", 40, "--threads", 4, "--nodes", 400,
                         "--explore-plies", 400, "--explore-prob", 0.35, "--explore-margin", 1.0, "--seed", 7)
        assert summary["games"] == 40 and count_games(data) == 40, summary
        print(f"self-play: {summary['games']} games, {summary['positions']} positions")

        torch.manual_seed(1)
        cpu = torch.device("cpu")
        records = load_records([data], cpu, most=10**6)
        teacher, partial = Teacher(width=32, layers=1, heads=2).to(cpu), tmp / "teacher.partial"
        study = TeacherSettings(steps=30, batch_size=256, parts=2, warmup=5, log_every=10)
        # Stopped at once, and then resumed from its checkpoint.
        assert train_teacher(teacher, records, study, partial, stop_at=time.time(), log=print) == 0
        assert train_teacher(teacher, records, study, partial, log=print) == study.steps
        save_teacher(teacher, tmp / "first.pt")
        partial.unlink()
        first = load_teacher(tmp / "first.pt", cpu)
        assert train_teacher(teacher, records, further_round(study), partial, first, log=print) == study.steps
        partial.unlink()
        assert train_teacher(teacher, records, further_round(study), partial, first, seen_further, log=print) == study.steps
        save_teacher(teacher, tmp / "teacher.pt")
        lessons = tmp / "lessons.jqd"
        written = write_lessons(load_teacher(tmp / "teacher.pt", cpu), data, lessons, (0.5, 0.4, 0.1), 1, 0.5)
        assert written == len(records) == lessons.stat().st_size // 64, written
        print(f"teacher: {written} lessons")
        made = engine("vary", "--from", data, "--out", tmp, "--threads", 2)["positions"]
        varied = tmp / "lessons-varied.jqd"
        written = write_lessons(load_teacher(tmp / "teacher.pt", cpu), tmp / "varied-games.jqd", varied, (0.5, 0.4, 0.1), seed=1)
        assert written == made > 100, (written, made)
        print(f"new positions made from them: {made} lessons")

        model = Nnue(arch())
        settings = TrainSettings(batch_size=512, steps=60, lr=2e-3, lr_final=2e-4, lam=1.0,
                                 knowledge=(1.0, 0.0, 0.0, 0.0), loader_threads=1, log_every=20,
                                 checkpoint_seconds=1e9, in_memory=made, rounds=2)
        dealt = turns([lessons, varied], settings)
        assert len(dealt) > 2 and all(sum(file in turn for turn in dealt) == 2 for file in (lessons, varied)), dealt
        assert all(turns([lessons, varied], replace(settings, in_memory=1))), "a turn without files"
        optimizer = make_optimizer(model, settings)
        assert train(model, optimizer, [lessons, varied], settings, tmp / "ckpt.pt", log=print) == settings.steps

        net = tmp / "net.jnn"
        net.write_bytes(quantize(model, "selftest"))
        info = subprocess.run([str(PROGRAM), "net", "info", str(net)], check=True, capture_output=True, text=True)
        assert "selftest" in info.stdout
        with Loader([data], threads=0) as loader:
            agreement = compare(model, net, loader, 500)
            # Measured and removed on the same positions, the offsets leave none there.
            offsets = stack_offsets(model, net, loader, 0, 500, least=1)
            net.write_bytes(quantize(model, "selftest", offsets))
            corrected = compare(model, net, loader, 500)
        print(f"engine vs trainer: {agreement}; with offsets {[round(o, 4) for o in offsets]} removed: {corrected}")
        assert agreement["mean_logit_error"] < 0.25, agreement
        assert abs(corrected["mean_offset"]) < 0.01, corrected

        result = engine("match", "--net-a", net, "--net-b", "zero", "--games", 20, "--nodes", 400,
                        "--threads", 4, "--seed", "selftest")
        # Forty games of training data are not meant to make it stronger: this checks the plumbing.
        print(f"match against the zero network: +{result['wins']} ={result['draws']} -{result['losses']}"
              " (a check that matches run, not of strength)")
        ratings = fit([{"a": "new", "b": "zero", "wins": result["wins"], "draws": result["draws"],
                        "losses": result["losses"]}], "zero")
        assert "new" in ratings
        match_elo(result["wins"], result["draws"], result["losses"])
    print("selftest passed")
    return 0
