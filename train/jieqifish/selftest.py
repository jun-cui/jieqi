"""A quick end-to-end check of the pipeline on the CPU: a few self-play games, a little
training, an exported network that the engine reads and agrees with, and a short match."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import torch

from jieqi_train.rating import fit, match_elo

from .loader import Loader, arch
from .model import Nnue, quantize
from .run import PROGRAM, count_games
from .trainer import TrainSettings, make_optimizer, train
from .verify import compare, stack_offsets


def engine(*args) -> dict:
    out = subprocess.run([str(PROGRAM), *map(str, args)], check=True, capture_output=True, text=True).stdout
    lines = [line for line in out.splitlines() if line.startswith("{")]
    return json.loads(lines[-1]) if lines else {}


def main() -> int:
    if not PROGRAM.exists():
        raise SystemExit(f"{PROGRAM} is missing: cargo build --release -p jieqifish -p jieqifish-loader")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        data = tmp / "games.jqd"
        summary = engine("selfplay", "--out", data, "--games", 40, "--threads", 4, "--nodes", 400,
                         "--explore-plies", 400, "--explore-prob", 0.35, "--explore-margin", 1.0, "--seed", 7)
        assert summary["games"] == 40 and count_games(data) == 40, summary
        print(f"self-play: {summary['games']} games, {summary['positions']} positions")

        torch.manual_seed(1)
        model = Nnue(arch())
        settings = TrainSettings(batch_size=512, steps=60, lr=2e-3, lr_final=2e-4, lam=0.0,
                                 loader_threads=1, log_every=20, checkpoint_seconds=1e9)
        optimizer = make_optimizer(model, settings)
        losses = []
        train(model, optimizer, [data], settings, tmp / "ckpt.pt", log=lambda line: losses.append(line) or print(line))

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
