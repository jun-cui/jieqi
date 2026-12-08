"""Self-play and matches between networks, with the games advanced by the training library and the
networks run in PyTorch on the GPU.

Two groups of games take turns: while the GPU evaluates one group's batch, the CPU finishes the
other group's searches and gathers its next batch, so neither waits for the other for long.

Self-play keeps its games going from one generation to the next, as KataGo's does: when a
generation has its games, the games under way wait, and the next generation's network finishes
them. A generation therefore never ends with a few long games running alone on an idle GPU. A
match plays all its games at once and to the end."""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import native
from .model import Net, inference_copy

STAT_KEYS = ("games", "positions", "adjudicated", "resigned", "evaluated", "valued")
# Counts that are lists: Red's wins, draws and Black's; the resignation checks; and the sums of
# the side to move's searched expected score and of its actual score, over "valued" positions.
LIST_KEYS = {"results": 3, "resign_checks": 2, "values": 2}


def pick_device(preference: str = "auto") -> torch.device:
    """The GPU with the most memory (on this machine the RX 7900 XTX, not the processor's
    graphics), or the CPU."""
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        best = max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.get_device_properties(i).total_memory)
        return torch.device(f"cuda:{best}")
    return torch.device("cpu")


OUTPUTS = ("policy", "values", "wdl", "moves_left")


class Evaluator:
    """A network in PyTorch, evaluating a driver's batches.

    On the GPU, a thread of its own runs the network and brings its outputs back, so that the GPU
    works on one group's batch while the main thread advances the other group's games: waiting
    for a batch's outputs in the main thread would leave the GPU idle meanwhile. Every copy
    waits until it is done: on ROCm under Windows, a copy to pinned memory that does not wait was
    found to finish after the synchronization that should have waited for it."""

    def __init__(self, net: Net, device: torch.device):
        self.device = device
        gpu = device.type == "cuda"
        dtype = torch.float16 if gpu else torch.float32
        self.net = inference_copy(net.to(device), dtype)
        self.history = net.config.history
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="evaluator") if gpu else None

    def _run(self, batch: dict) -> dict:
        with torch.inference_mode():
            tensors = {k: torch.from_numpy(np.ascontiguousarray(v)).to(self.device) for k, v in batch.items()}
            out = self.net(**tensors)
            return {k: out[k].cpu().numpy() for k in OUTPUTS}

    def launch(self, inputs: dict, n: int):
        """Starts evaluating the first n rows, which must not change until `write`; returns what
        `write` needs."""
        batch = native.trimmed(inputs, n, self.history)
        moves = batch["mfrom"].shape[1]
        if self.worker is None:
            return n, moves, self._run(batch)
        return n, moves, self.worker.submit(self._run, batch)

    @staticmethod
    def write(pending, outputs: dict):
        n, m, out = pending
        if isinstance(out, Future):
            out = out.result()
        outputs["policy"][:n, :m] = out["policy"]
        outputs["values"][:n, :m] = out["values"]
        outputs["wdl"][:n] = out["wdl"]
        outputs["moves_left"][:n] = out["moves_left"]

    def close(self):
        if self.worker is not None:
            self.worker.shutdown(wait=True)
            self.worker = None


def frames(data: bytes):
    """The framed games of a self-play record stream, each with its frame."""
    at, n = 0, len(data)
    while at + 12 <= n:
        if data[at:at + 4] != b"JZG1":
            at += 1
            continue
        end = at + 8 + int.from_bytes(data[at + 4:at + 8], "little") + 4
        if end > n:
            break
        yield data[at:end]
        at = end


class Groups:
    """Drivers taking turns on one GPU."""

    def __init__(self, config: dict, groups: int, histories: list[int]):
        self.drivers = []
        total = int(config["games"])
        for i in range(groups):
            games = 0 if total == 0 else total // groups + (1 if i < total % groups else 0)
            if total and config.get("matched"):
                games += games % 2
            if total and games == 0:
                continue
            c = dict(config, games=games, seed=int(config.get("seed", 1)) * 1000 + i,
                     concurrent=max(1, int(config["concurrent"]) // groups), histories=histories)
            self.drivers.append(native.Driver(c))
        self.pending = [None] * len(self.drivers)

    def step(self, evaluators) -> bool:
        """One turn of every group: finish its last batch, gather and start the next. False once
        every driver is done."""
        busy = False
        for i, driver in enumerate(self.drivers):
            self.finish(i)
            if driver.done():
                continue
            busy = True
            counts = driver.collect()
            self.pending[i] = [evaluators[net].launch(driver.inputs[net], counts[net]) if counts[net] else None
                               for net in range(2)]
        return busy

    def finish(self, i: int):
        if self.pending[i] is not None:
            for net, job in enumerate(self.pending[i]):
                if job is not None:
                    Evaluator.write(job, self.drivers[i].outputs[net])
            self.drivers[i].apply()
            self.pending[i] = None

    def set_resign_below(self, below: float):
        for driver in self.drivers:
            driver.set_resign_below(below)

    def new_networks(self, first: int, second: int):
        for driver in self.drivers:
            driver.new_networks(first, second)

    def settle(self):
        """Finishes every batch under way, so that the games can wait."""
        for i in range(len(self.drivers)):
            self.finish(i)

    def records(self) -> bytes:
        return b"".join(driver.records() for driver in self.drivers)

    def stats(self) -> dict:
        total = {key: 0 for key in STAT_KEYS}
        total.update({key: [0] * n for key, n in LIST_KEYS.items()})
        total.update({"wdl": [0, 0, 0], "pentanomial": [0] * 5})
        for driver in self.drivers:
            s = driver.stats()
            for key in STAT_KEYS:
                total[key] += s.get(key, 0)
            for key, n in LIST_KEYS.items():
                total[key] = [a + b for a, b in zip(total[key], s.get(key, [0] * n))]
            total["wdl"] = [a + b for a, b in zip(total["wdl"], s["match"]["wdl"])]
            total["pentanomial"] = [a + b for a, b in zip(total["pentanomial"], s["match"]["pentanomial"])]
        return total

    def close(self):
        for driver in self.drivers:
            driver.close()


def difference(after: dict, before: dict) -> dict:
    out = {}
    for key, value in after.items():
        if isinstance(value, list):
            out[key] = [a - b for a, b in zip(value, before.get(key, [0] * len(value)))]
        else:
            out[key] = value - before.get(key, 0)
    return out


class SelfPlay:
    """Self-play whose games go on from one generation to the next."""

    def __init__(self, config: dict, history: int, groups: int = 2):
        self.config = dict(config, games=0)
        self.history = history
        self.groups = Groups(self.config, groups, [history, history])
        self.device = pick_device(config.get("device", "auto"))
        # The id of the network the games are played with now.
        self.net_id = int(config.get("nets", [0])[0])

    def play(self, net: Net, games: int, out: Path, validation: Path | None = None, every: int = 0,
             deadline: float | None = None, log=print, resign_below: float | None = None,
             net_id: int | None = None) -> dict:
        """Plays until `games` more games are finished with `net`, writing them to `out`, and every
        `every`-th one to `validation` instead; returns the counts of this call. `resign_below`, if
        given, is the expected score below which a side resigns from now on. A `net_id` other than
        the last one's is a new network: the games under way go on with it, and what the caches
        held of the old one is forgotten."""
        if net.config.history != self.history:
            raise ValueError("the network reads another history than the games were started for")
        if net_id is not None and net_id != self.net_id:
            self.groups.new_networks(net_id, net_id)
            self.net_id = net_id
        if resign_below is not None:
            self.groups.set_resign_below(resign_below)
        evaluator = Evaluator(net, self.device)
        before = self.groups.stats()
        counts = {"written": 0, "validation": 0}
        start = last_log = time.time()
        with open(out, "ab") as sink, open(validation or out, "ab") as side:

            def route(records: bytes):
                for frame in frames(records):
                    finished = counts["written"] + counts["validation"]
                    if validation and every and finished % every == every - 1:
                        side.write(frame)
                        counts["validation"] += 1
                    else:
                        sink.write(frame)
                        counts["written"] += 1

            while counts["written"] < games:
                self.groups.step([evaluator, evaluator])
                route(self.groups.records())
                if deadline is not None and time.time() >= deadline:
                    break
                if time.time() - last_log > 60:
                    last_log = time.time()
                    s = difference(self.groups.stats(), before)
                    seconds = max(1e-9, time.time() - start)
                    log(f"  {counts['written']} of {games} games, {s['positions']:,} positions, "
                        f"{s['games'] / seconds:.2f} games/s, {s['evaluated'] / seconds:,.0f} positions evaluated/s")
            self.groups.settle()
            route(self.groups.records())
        evaluator.close()
        stats = difference(self.groups.stats(), before)
        stats.update({"seconds": time.time() - start, **counts})
        del evaluator
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return stats

    def close(self):
        self.groups.close()


def play(nets: list[Net], config: dict, out: Path | None = None, deadline: float | None = None,
         log=print, groups: int = 2) -> dict:
    """Plays config["games"] games to the end (a match if two networks are given, else
    self-play), writing the records to `out` if given; returns the counts. Stops early, with what
    it has, when the deadline passes."""
    device = pick_device(config.get("device", "auto"))
    evaluators = [Evaluator(net, device) for net in nets]
    if len(evaluators) == 1:
        evaluators.append(evaluators[0])
    total = int(config["games"])
    games = Groups(config, groups, [e.history for e in evaluators])
    sink = open(out, "ab") if out else None
    start = last_log = time.time()
    try:
        while games.step(evaluators):
            if sink:
                sink.write(games.records())
            if deadline is not None and time.time() >= deadline:
                break
            if time.time() - last_log > 60:
                last_log = time.time()
                s = games.stats()
                log(f"  {s['games']} of {total} games, {s['evaluated'] / max(1e-9, time.time() - start):,.0f} positions evaluated/s")
        if sink:
            sink.write(games.records())
    finally:
        if sink:
            sink.close()
    stats = games.stats()
    stats["seconds"] = time.time() - start
    games.close()
    for evaluator in evaluators:
        evaluator.close()
    del evaluators
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return stats
