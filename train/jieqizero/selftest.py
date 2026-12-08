"""A quick end-to-end check of JieqiZero's pipeline on the CPU: one generation of a tiny run, through
the same loop as a real one: self-play, training, export, the engine's agreement with the trainer,
a match between the generations, the ratings and the report."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from .run import PROGRAM, JieqiZeroRun, count_games


def main() -> int:
    if not PROGRAM.exists():
        raise SystemExit(f"{PROGRAM} is missing: cargo build --release -p jieqizero -p jieqizero-native")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        folder = root / "selftest"
        folder.mkdir()
        config = {
            "engine": "jieqizero",
            "model": {"layers": 2, "width": 64, "heads": 4, "history": 2, "smolgen": True,
                      "opponent_policy": True},
            "games_per_generation": 12,
            "validation_every": 4,
            "concurrent": 12,
            "selfplay_threads": 4,
            "full_visits": 16,
            "fast_visits": 8,
            "harvest_visits": 2,
            "max_moves": 160,
            "batch_size": 64,
            "warmup": 10,
            "reuse": 1.0,
            "window_min": 100,
            "match_games": 4,
            "match_visits": 8,
            "anchor_every": 1000,
            "outside": [],
            "install": False,
            "device": "cpu",
        }
        (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
        run = JieqiZeroRun("selftest", root=root)
        run.run(generations=1)
        state = run.state
        assert state["generation"] == 1, state
        assert count_games(run.data(0)) >= 12, "self-play did not play its games"
        assert count_games(run.validation_data(0)) >= 1, "no validation games"
        assert run.net(1).exists(), "no network was exported"
        info = state["generations"]["1"]
        assert info["verify"]["ok"], info["verify"]
        print(f"self-play: {count_games(run.data(0))} games; engine vs trainer: {info['verify']}")
        train = info.get("train", {})
        assert "opponent" in train, f"the opponent's policy is trained: {train}"
        match = info.get("match")
        assert match and match["wins"] + match["draws"] + match["losses"] == 4, match
        print(f"match against generation 0: +{match['wins']} ={match['draws']} -{match['losses']}"
              " (a check that matches run, not of strength)")
        assert (folder / "progress.html").exists()
        run.log_file.close()
    print("selftest passed")
    return 0
