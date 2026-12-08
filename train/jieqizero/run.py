"""JieqiZero's training run: self-play with the Rust search and the network in PyTorch, training that
continues from one generation to the next on a growing window of recent games, export to the
engine's network files, verification, and matches between generations. The loop around these,
the ratings and the chart are jieqi_train's.

Besides the shared folders, a JieqiZero run keeps:

    data/gen-N.jzg       the games generation N played (records with every search's findings)
    data/gen-N-val.jzg   a few more games of generation N, never trained on
    nets/gen-N.pt        generation N's weights, for self-play and matches in PyTorch
    checkpoints/         the trainer: network, moving average, optimizer, steps
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

import torch

from jieqi_train.runs import EXE, REPO, Run, Stop, scheduled, short

from . import export, native, selfplay, verify
from .model import Config, Net, describe, parameter_count
from .trainer import Settings, Trainer, steps_for, window_positions

PROGRAM = REPO / "target" / "release" / f"jieqizero{EXE}"
CORES = os.cpu_count() or 4

DEFAULTS = {
    # The network: blocks, width, heads, the earlier positions it sees, and the opponent's policy as
    # an auxiliary target. Smolgen ("smolgen": true) is left out: it cost a sixth of the speed of
    # self-play and gained nothing measurable (engine/jieqizero/DESIGN.md, section 13).
    "model": {"layers": 8, "width": 256, "heads": 8, "history": 3, "opponent_policy": True},
    # Games per generation, by generation: small while the network changes fast.
    "games_per_generation": [[0, 3000], [10, 4000], [40, 8000]],
    # Every this many finished games, one goes to the validation file instead, never trained on.
    "validation_every": 32,
    # Games played at once (they go on from one generation to the next), and the threads that
    # advance them.
    "concurrent": 2048,
    "selfplay_threads": max(1, CORES - 1),
    # Gumbel search at the root: a quarter of the moves get a full search, whose improved policy
    # is a training target; the rest a fast one (KataGo's playout cap randomization).
    "full_visits": 128,
    "fast_visits": 24,
    "full_share": 0.25,
    "considered": 16,
    "noise_moves": 30,
    # A full search's outcomes of the move played that did not happen, visited at least this many
    # times, are kept as positions to learn from (0 for none). The move played gets about 30 of a
    # full search's 128 simulations, its likeliest outcome a third of those.
    "harvest_visits": 8,
    "resign_below": 0.03,
    "resign_moves": 3,
    "resign_off_share": 0.1,
    "max_moves": 600,
    "search": {"kill_depth": 2, "kill_budget": 300, "c_visit": 50.0, "c_scale": 0.1},
    # Training.
    "batch_size": 1024,
    # The learning rate, by generation: lower once the run has settled.
    "lr": [[0, 3e-4], [150, 1.5e-4], [300, 7.5e-5]],
    "warmup": 500,
    "weight_decay": 0.01,
    "ema": 0.999,
    # Each new position is trained on about this many times while it is in the window.
    "reuse": 3.0,
    "window_min": 250_000,
    "window_max": 20_000_000,
    # The share of the searches' value in the value target, by generation. Early games are few
    # and their results noisy; the searches' values keep the value head from learning them by
    # heart.
    "lambda": [[0, 0.5], [3, 0.8]],
    "knowledge": [0.55, 0.25, 0.15, 0.05],
    "mirror": 0.5,
    # Positions are drawn half alike, half by how much their search changed the network's policy
    # (KataGo's policy surprise weighting); a harvested outcome weighs half a game's position.
    "surprise_weight": 0.5,
    "harvest_weight": 0.5,
    # Rating: matches between generations, in PyTorch, on paired layouts, all games at once.
    "match_games": 200,
    "match_visits": 128,
    "match_max_moves": 400,
    # Simulations of a match game that wait for the network at once: a match has a few hundred
    # games where self-play has thousands, and this keeps its batches as large.
    "match_leaves": 8,
    "anchor_every": 5,
    "anchor_games": 400,
    "device": "auto",
    "outside": [
        {
            "name": "jieqi-baseline depth 2",
            "command": "node standard/reference/engine/baseline.js",
            "limits": "depth=2",
            "nodes": 400,
            "games": 100,
            "every": 4,
            "until": 60,
            "threads": 4,
        },
        {
            # The yardstick that matters: Jieqifish with its installed network, at the nodes a
            # move its own self-play plays with, against JieqiZero at 800 simulations.
            "name": "Jieqifish 5,000 nodes",
            "command": "engines/jieqifish/jieqifish.exe",
            "limits": "nodes=5000",
            "options": "threads=1,hash_mb=64",
            "nodes": 800,
            "games": 100,
            "every": 5,
            "from": 10,
            "threads": 4,
        },
    ],
}

TRACKED = ("model", "games_per_generation", "full_visits", "fast_visits", "full_share", "considered",
           "noise_moves", "search", "batch_size", "lr", "reuse", "window_min", "window_max", "lambda",
           "knowledge", "match_visits", "match_leaves", "surprise_weight", "harvest_weight", "harvest_visits")


def next_resign_threshold(current: float, checks: int, wrong: int, ceiling: float) -> float:
    """The resignation threshold for the next generation, by AlphaGo Zero's rule: a quarter lower
    while more than 5% of the sides that would have resigned in the games played out did not
    lose, and a tenth higher again, up to the configured threshold, while fewer than 2.5% did.
    Fewer than 30 such games say too little to change it."""
    if checks < 30:
        return current
    rate = wrong / checks
    if rate > 0.05:
        return max(0.002, current * 0.75)
    if rate < 0.025:
        return min(ceiling, current * 1.1)
    return current


def lam_at(schedule, g: int) -> float:
    return float(scheduled(schedule, g))


class JieqiZeroRun(Run):
    ENGINE = "jieqizero"
    TITLE = "JieqiZero"
    DEFAULTS = DEFAULTS
    TRACKED = TRACKED
    FOLDERS = ("nets", "matches", "data", "games", "checkpoints")
    PROGRAM = PROGRAM
    BUILD = ("jieqizero", "jieqizero-native")
    NETWORK = "jieqizero.jzn"
    NET_SUFFIX = ".jzn"
    MATCH_OPTIONS = "threads=1,batch=64"

    def __init__(self, name: str, root: Path | None = None):
        super().__init__(name, root)
        # Self-play, whose games go on from one generation to the next within a session.
        self.games_under_way: selfplay.SelfPlay | None = None

    # --- what a generation is made of ---------------------------------------------------------

    def model_config(self) -> Config:
        return Config(**self.config["model"])

    def device(self) -> torch.device:
        return selfplay.pick_device(self.config.get("device", "auto"))

    def weights(self, g: int) -> Path:
        return self.dir / "nets" / f"gen-{g:04d}.pt"

    def data(self, g: int) -> Path:
        return self.dir / "data" / f"gen-{g:04d}.jzg"

    def validation_data(self, g: int) -> Path:
        return self.dir / "data" / f"gen-{g:04d}-val.jzg"

    def checkpoint(self) -> Path:
        return self.dir / "checkpoints" / "trainer.pt"

    def network(self, g: int) -> Net:
        """Generation g's network; generation 0 is a new one, all of whose outputs start even."""
        net = Net(self.model_config())
        path = self.weights(g)
        if g == 0 and not path.exists():
            torch.manual_seed(1)
            net = Net(self.model_config())
            torch.save(net.state_dict(), path)
            export.write(net, self.net(0), f"jieqizero gen 0 {net.config.name()}", {"generation": 0})
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return net

    def check(self):
        if self.config.get("engine") != self.ENGINE:
            raise SystemExit(f"run {self.name} is not a JieqiZero run")

    def signature(self) -> int | None:
        try:
            out = subprocess.run([str(PROGRAM), "bench", "200"], capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.TimeoutExpired):
            return None
        found = re.search(r"signature (\d+)", out.stdout)
        return int(found.group(1)) if found else None

    def describe_change(self, key: str, before, now, n: int) -> str | None:
        if key in ("games_per_generation", "lambda", "lr"):
            a, b = scheduled(before, n), scheduled(now, n)
            return None if a == b else f"{key} {short(a)} → {short(b)}"
        return super().describe_change(key, before, now, n)

    def games(self, g: int) -> int:
        return int(scheduled(self.config["games_per_generation"], g))

    def driver_config(self, games: int, seed: int) -> dict:
        c = self.config
        return {
            "games": games, "concurrent": c["concurrent"], "threads": c["selfplay_threads"],
            "full_visits": c["full_visits"], "fast_visits": c["fast_visits"], "full_share": c["full_share"],
            "considered": c["considered"], "noise_moves": c["noise_moves"], "resign_below": c["resign_below"],
            "resign_moves": c["resign_moves"], "resign_off_share": c["resign_off_share"],
            "max_moves": c["max_moves"], "seed": seed, "device": c.get("device", "auto"),
            "harvest_visits": c["harvest_visits"],
            **c["search"],
        }

    def selfplay(self, g: int, deadline: float | None):
        net = self.network(g)
        wanted = self.games(g)
        done = count_games(self.data(g))
        if done >= wanted:
            return
        if g > 0 and self.state.get("resign_adjusted", -1) < g - 1:
            self.adjust_resignation(g - 1)
        nid = int(export.net_id(self.net(g).read_bytes()), 16) if self.net(g).exists() else 0
        if self.games_under_way is None or self.games_under_way.history != net.config.history:
            seed = int(time.time()) % 1_000_000
            self.games_under_way = selfplay.SelfPlay(
                dict(self.driver_config(0, seed), nets=[nid, nid]), net.config.history)
        self.log(f"generation {g}: self-play, {wanted - done} games of {wanted} ({describe(net.config)})")
        stats = self.games_under_way.play(net, wanted - done, self.data(g), self.validation_data(g),
                                          self.config["validation_every"], deadline, self.log,
                                          resign_below=self.resign_threshold(), net_id=nid)
        info = self.gen_info(g)
        keys = ("games", "positions", "results", "resigned", "resign_checks", "seconds", "validation",
                "values", "valued")
        info.setdefault("selfplay", []).append({k: stats[k] for k in keys})
        self.totals(g)
        rate = stats["games"] / max(1e-9, stats["seconds"])
        length = stats["positions"] / max(1, stats["games"])
        self.log(f"generation {g}: {stats['games']} games ({stats['validation']} for validation), "
                 f"{stats['positions']:,} positions, {length:.0f} moves a game, results {stats['results']} "
                 f"(Red, draw, Black), {stats['resigned']} resigned, resign checks {stats['resign_checks']}, "
                 f"{rate:.2f} games/s")
        if stats["valued"]:
            # The searches' values are the value targets' main share: a gap here is a bias the
            # network learns, and passes on to the next searches.
            expected, scored = (v / stats["valued"] for v in stats["values"])
            self.log(f"generation {g}: the side to move expected {expected:.3f} by its searches "
                     f"and scored {scored:.3f}")
        self.save()
        if count_games(self.data(g)) < wanted:
            raise Stop

    def resign_threshold(self) -> float:
        """The expected score below which a side resigns: the configured one, or lower if the
        games played out have shown it too eager."""
        configured = float(self.config["resign_below"])
        return min(float(self.state.get("resign_below", configured)), configured)

    def adjust_resignation(self, g: int):
        """Sets the next generation's resignation threshold from generation g's games played out,
        once for each generation."""
        self.state["resign_adjusted"] = g
        sessions = self.gen_info(g).get("selfplay", [])
        checks = sum(s["resign_checks"][0] for s in sessions)
        wrong = sum(s["resign_checks"][1] for s in sessions)
        current = self.resign_threshold()
        new = next_resign_threshold(current, checks, wrong, float(self.config["resign_below"]))
        if new != current:
            self.log(f"generation {g}: {wrong} of {checks} sides that would have resigned did not lose "
                     f"({100 * wrong / checks:.1f}%): resignation below {new:.3f} from now on, not {current:.3f}")
            self.state["resign_below"] = new
        self.save()

    def totals(self, g: int):
        """Generation g's games, positions and self-play speed, as the report shows them."""
        info = self.gen_info(g)
        info["games"] = count_games(self.data(g))
        info["positions"] = count_positions(self.data(g))
        sessions = info.get("selfplay", [])
        seconds = sum(s["seconds"] for s in sessions)
        if seconds > 0:
            info["games_per_second"] = sum(s["games"] for s in sessions) / seconds

    def report(self):
        # Generations played before the totals were kept have them filled in from their files.
        for g in list(self.state["generations"]):
            if "games" not in self.state["generations"][g] and self.data(int(g)).exists():
                self.totals(int(g))
        super().report()

    def train(self, g: int, deadline: float | None):
        c = self.config
        # Every generation's self-play file, newest first, with its positions.
        files = [(path, count_positions(path)) for path in map(self.data, range(g, -1, -1)) if path.exists()]
        new = files[0][1] if files and files[0][0] == self.data(g) else 0
        window = window_positions(sum(positions for _, positions in files), c["window_min"], c["window_max"])
        kept, size = [], 0
        for path, positions in files:
            if size >= window:
                break
            kept.append(path)
            size += positions
        settings = Settings(
            batch_size=c["batch_size"], lr=float(scheduled(c["lr"], g)), warmup=c["warmup"],
            weight_decay=c["weight_decay"],
            ema=c["ema"], lam=lam_at(c["lambda"], g), knowledge=tuple(c["knowledge"]), mirror=c["mirror"],
            loader_threads=max(2, min(16, CORES - 2)), seed=1000 + g,
            surprise_weight=c["surprise_weight"], harvest_weight=c["harvest_weight"],
        )
        device = self.device()
        trainer = Trainer(self.model_config(), settings, device, self.checkpoint())
        if trainer.step == 0 and g == 0:
            # Generation 1 starts from generation 0's weights, as every later one starts from
            # the last.
            trainer.net.load_state_dict(self.network(0).state_dict())
            trainer.ema.load_state_dict(trainer.net.state_dict())
        # The step this generation trains to is kept, so that a session stopped during training
        # continues it from its last checkpoint instead of starting it again.
        info = self.gen_info(g)
        if "train_until" not in info:
            info["train_until"] = trainer.step + steps_for(new, c["reuse"], c["batch_size"])
            self.save()
        steps = max(0, info["train_until"] - trainer.step)
        self.log(f"generation {g}: training generation {g + 1} on {size:,} positions from {len(kept)} "
                 f"generation(s), lambda {settings.lam}, {steps} steps to step {info['train_until']} "
                 f"({parameter_count(trainer.net):,} parameters, {describe(trainer.config)})")
        losses = trainer.train(kept, steps, lambda text: self.log(text), deadline) if steps else {}
        validation = [self.validation_data(k) for k in range(g, max(-1, g - 4), -1) if self.validation_data(k).exists()]
        checked = trainer.validate(validation) if validation else {}
        n = g + 1
        torch.save({k: v.cpu() for k, v in trainer.ema.state_dict().items()}, self.weights(n))
        ema = Net(trainer.config)
        ema.load_state_dict({k: v.cpu() for k, v in trainer.ema.state_dict().items()})
        nid = export.write(ema, self.net(n), f"jieqizero gen {n} {ema.config.name()}", {"generation": n})
        report = self.verify(ema, self.net(n), validation or kept)
        info = self.gen_info(n)
        info.update({"train": losses, "validation": checked, "verify": report, "steps": trainer.step, "net": nid})
        self.log(f"generation {n}: validation {checked}")
        self.log(f"generation {n}: exported {self.net(n).name} ({nid}), engine vs trainer {report}")
        if not report.get("ok"):
            raise RuntimeError(f"generation {n}: the engine's outputs do not match the trainer's: {report}")
        del trainer
        torch.cuda.empty_cache()

    def verify(self, net: Net, path: Path, files) -> dict:
        """The engine's outputs with the network file at `path` against PyTorch's, on positions
        of `files`."""
        loader = native.Loader(files, {"knowledge": [0.55, 0.25, 0.15, 0.05], "mirror": 0.5,
                                       "history": net.config.history, "threads": 4, "seed": 99}, 512)
        loader.sample(512)
        report = verify.compare(net, PROGRAM, path, loader.inputs, 512, "cpu")
        loader.close()
        return report

    def play_generations(self, a: int, b: int, games: int, deadline: float | None) -> dict:
        c = self.config
        visits = c["match_visits"]
        # A match has few games: each searches several leaves at once, so that the batches stay large.
        config = dict(self.driver_config(games, 424242 + 1000 * a + b), full_visits=visits, fast_visits=visits,
                      full_share=1.0, noise_moves=0, matched=True, nets=[a, b], resign_off_share=0.0,
                      max_moves=c["match_max_moves"], leaves=c["match_leaves"],
                      resign_below=self.resign_threshold(), harvest_visits=0)
        # Every game at once: a match is only over when its last game is.
        config["concurrent"] = games + games % 2
        stats = selfplay.play([self.network(a), self.network(b)], config, None, deadline, self.log)
        if deadline is not None and time.time() >= deadline:
            # A match cut off is no result: the next session plays it again.
            raise Stop
        wins, draws, losses = stats["wdl"]
        torch.cuda.empty_cache()
        return {"wins": wins, "draws": draws, "losses": losses, "pentanomial": stats["pentanomial"],
                "nodes": visits}

    @classmethod
    def selftest(cls) -> int:
        from .selftest import main

        return main()


def count_games(path: Path) -> int:
    """The games of a self-play file."""
    if not path.exists():
        return 0
    return sum(1 for _ in frames(path.read_bytes()))


def frames(data: bytes):
    """The games of a self-play file (their payloads), as the engine frames them."""
    at = 0
    n = len(data)
    while at + 12 <= n:
        if data[at:at + 4] != b"JZG1":
            at += 1
            continue
        length = int.from_bytes(data[at + 4:at + 8], "little")
        end = at + 8 + length + 4
        if end > n:
            break
        yield data[at + 8:at + 8 + length]
        at = end


_positions_cache: dict = {}


def count_positions(path: Path) -> int:
    """The positions of a self-play file (cached by size and time)."""
    if not path.exists():
        return 0
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime)
    if key not in _positions_cache:
        total = 0
        for payload in frames(path.read_bytes()):
            r = payload[3]
            at = 4 + r
            start = int.from_bytes(payload[at:at + 2], "little")
            at += 2 + start
            at += 1 + payload[at] + 16
            total += int.from_bytes(payload[at:at + 4], "little")
        _positions_cache[key] = total
    return _positions_cache[key]

