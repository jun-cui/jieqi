"""Training JieqiZero's network: losses, the optimizer, the moving average of the weights, and
checkpoints that make stopping and continuing change nothing.

The network keeps training from one generation to the next on a window of recent self-play
positions; what is exported is an exponential moving average of its weights."""

from __future__ import annotations

import copy
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import native
from .model import Config, Net


@dataclass
class Settings:
    """How training runs."""

    batch_size: int = 1024
    lr: float = 3e-4
    warmup: int = 500
    weight_decay: float = 0.01
    ema: float = 0.999
    clip: float = 1.0
    lam: float = 0.8
    knowledge: tuple = (0.55, 0.25, 0.15, 0.05)
    mirror: float = 0.5
    # The share of a full search's sampling weight that follows its surprise (KataGo's policy
    # surprise weighting), and a harvested outcome's weight against a game's position.
    surprise_weight: float = 0.5
    harvest_weight: float = 0.5
    loader_threads: int = 8
    seed: int = 1
    log_every: int = 200
    checkpoint_seconds: float = 300.0
    weights: dict = field(default_factory=lambda: {
        "policy": 1.0, "value": 1.5, "values": 1.0, "moves_left": 0.05, "short": 0.25,
        "opponent": 0.15,
    })


def save_atomic(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def batch_tensors(loader: native.Loader, n: int, history: int, device) -> tuple[dict, dict]:
    """The loader's batch as tensors on `device`: inputs trimmed as the network reads them, and
    targets cut to the same moves; the opponent's next moves to the widest row of them."""
    inputs = native.trimmed(loader.inputs, n, history)
    m = inputs["mfrom"].shape[1]
    t = loader.targets
    counts = (t["opp_from"][:n] != 90).sum(1)
    widest = int(counts.max()) if n else 0
    om = min(t["opp_from"].shape[1], max(16, -(-widest // 16) * 16))
    targets = {
        "policy": t["policy"][:n, :m],
        "policy_weight": t["policy_weight"][:n],
        "wdl": t["wdl"][:n],
        "values": t["values"][:n, :m],
        "values_weight": t["values_weight"][:n, :m],
        "moves_left": t["moves_left"][:n],
        "moves_left_weight": t["moves_left_weight"][:n],
        "short": t["short"][:n],
        "short_weight": t["short_weight"][:n],
        "opp_from": t["opp_from"][:n, :om],
        "opp_to": t["opp_to"][:n, :om],
        "opp_policy": t["opp_policy"][:n, :om],
        "opp_weight": t["opp_weight"][:n],
    }

    def tensor(a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)

    return {k: tensor(v) for k, v in inputs.items()}, {k: tensor(v) for k, v in targets.items()}


def losses(out: dict, inputs: dict, targets: dict) -> dict:
    """The losses of a batch, each averaged over the samples that have its target."""
    legal = inputs["mfrom"] != 90
    logits = out["policy"].float().masked_fill(~legal, -1e9)
    policy = -(targets["policy"] * F.log_softmax(logits, -1)).sum(-1)
    pw = targets["policy_weight"]
    value = -(targets["wdl"] * F.log_softmax(out["wdl_logits"].float(), -1)).sum(-1)
    vw = targets["values_weight"]
    values = ((out["values"].float() - targets["values"]) ** 2 * vw).sum() / vw.sum().clamp(min=1.0)
    lw = targets["moves_left_weight"]
    left = F.smooth_l1_loss(out["moves_left"] / 20.0, targets["moves_left"] / 20.0, reduction="none")
    left = (left * lw).sum() / lw.sum().clamp(min=1.0)
    sw = targets["short_weight"]
    short = ((out["short"] - targets["short"]) ** 2 * sw).sum() / sw.sum().clamp(min=1.0)
    parts = {
        "policy": (policy * pw).sum() / pw.sum().clamp(min=1.0),
        "value": value.mean(),
        "values": values,
        "moves_left": left,
        "short": short,
    }
    if "opp_policy" in out:
        known = targets["opp_from"] != 90
        logits = out["opp_policy"].masked_fill(~known, -1e9)
        opponent = -(targets["opp_policy"] * F.log_softmax(logits, -1)).sum(-1)
        ow = targets["opp_weight"]
        parts["opponent"] = (opponent * ow).sum() / ow.sum().clamp(min=1.0)
    return parts


def forward(net, inputs: dict, targets: dict) -> dict:
    """The network's outputs for a batch, with the opponent's next policy if it predicts one."""
    if net.config.opponent_policy:
        return net(**inputs, opp_from=targets["opp_from"], opp_to=targets["opp_to"])
    return net(**inputs)


class Trainer:
    """A network, its optimizer and its moving average, kept in a checkpoint."""

    def __init__(self, config: Config, settings: Settings, device: torch.device, path: Path):
        self.config, self.settings, self.device, self.path = config, settings, device, path
        torch.manual_seed(settings.seed)
        self.net = Net(config).to(device)
        self.ema = copy.deepcopy(self.net).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        decay, no_decay = [], []
        for name, p in self.net.named_parameters():
            (decay if p.ndim == 2 and "weight" in name and "norm" not in name else no_decay).append(p)
        self.optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": settings.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=settings.lr, betas=(0.9, 0.98), eps=1e-8, fused=device.type == "cuda")
        self.step = 0
        self.samples = 0
        if path.exists():
            self.load()

    def load(self):
        state = torch.load(self.path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(state["net"])
        self.ema.load_state_dict(state["ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step = state["step"]
        self.samples = state["samples"]

    def save(self):
        save_atomic({
            "net": self.net.state_dict(), "ema": self.ema.state_dict(),
            "optimizer": self.optimizer.state_dict(), "step": self.step, "samples": self.samples,
            "config": self.config.to_dict(),
        }, self.path)

    def lr(self) -> float:
        s = self.settings
        return s.lr * min(1.0, (self.step + 1) / max(1, s.warmup))

    @torch.no_grad()
    def update_ema(self):
        # The average starts close to the network and settles to `ema` as steps accumulate.
        decay = min(self.settings.ema, (1 + self.step) / (10 + self.step))
        for e, p in zip(self.ema.parameters(), self.net.parameters()):
            e.mul_(decay).add_(p.detach(), alpha=1 - decay)

    def train(self, files: list[Path], steps: int, log=print, deadline: float | None = None) -> dict:
        """Trains `steps` steps on samples from `files`."""
        s = self.settings
        loader = native.Loader(files, {
            "knowledge": list(s.knowledge), "mirror": s.mirror, "lambda": s.lam,
            "history": self.config.history, "threads": s.loader_threads, "seed": s.seed + self.step,
            "surprise_weight": s.surprise_weight, "harvest_weight": s.harvest_weight,
        }, s.batch_size)
        positions, games, harvested = loader.size()
        log(f"training {steps} steps on {positions:,} positions of {games:,} games"
            + (f" and {harvested:,} harvested outcomes" if harvested else ""))
        cuda = self.device.type == "cuda"
        totals: dict[str, float] = {}
        count = 0
        start = last = time.time()
        self.net.train()
        for i in range(steps):
            loader.sample(s.batch_size)
            inputs, targets = batch_tensors(loader, s.batch_size, self.config.history, self.device)
            for group in self.optimizer.param_groups:
                group["lr"] = self.lr()
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cuda):
                out = forward(self.net, inputs, targets)
            parts = losses(out, inputs, targets)
            loss = sum(s.weights[k] * v for k, v in parts.items())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"the loss is {loss.item()} at step {self.step}")
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), s.clip)
            self.optimizer.step()
            self.update_ema()
            self.step += 1
            self.samples += s.batch_size
            for k, v in parts.items():
                totals[k] = totals.get(k, 0.0) + float(v.detach())
            count += 1
            if (i + 1) % s.log_every == 0 or i + 1 == steps:
                rate = count * s.batch_size / max(1e-9, time.time() - start)
                log(f"  step {self.step}: " + ", ".join(f"{k} {v / count:.4f}" for k, v in totals.items())
                    + f", {rate:,.0f} samples/s")
            if time.time() - last > s.checkpoint_seconds:
                self.save()
                last = time.time()
            if deadline is not None and time.time() >= deadline:
                self.save()
                loader.close()
                from jieqi_train.runs import Stop

                raise Stop
        self.save()
        failures = loader.failures()
        if failures:
            log(f"  {failures} samples could not be written and were drawn again")
        loader.close()
        return {k: v / max(1, count) for k, v in totals.items()}

    @torch.no_grad()
    def validate(self, files: list[Path], batches: int = 4) -> dict:
        """The moving average's losses on samples of `files`: positions of the games, all alike,
        seen with the mover's knowledge."""
        s = self.settings
        loader = native.Loader(files, {
            "knowledge": [1, 0, 0, 0], "mirror": 0.0, "lambda": s.lam, "history": self.config.history,
            "threads": s.loader_threads, "seed": 12345, "surprise_weight": 0.0, "harvest_weight": 0.0,
        }, s.batch_size)
        totals: dict[str, float] = {}
        for _ in range(batches):
            loader.sample(s.batch_size)
            inputs, targets = batch_tensors(loader, s.batch_size, self.config.history, self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                out = forward(self.ema, inputs, targets)
            for k, v in losses(out, inputs, targets).items():
                totals[k] = totals.get(k, 0.0) + float(v) / batches
        loader.close()
        totals["positions"] = batches * s.batch_size
        return totals


def window_positions(total: int, minimum: int, maximum: int, exponent: float = 0.75) -> int:
    """How many of the most recent positions to train on, as KataGo chooses: the window grows as a
    power of the positions played so far, from `minimum` (when that many have been played) up to
    `maximum`."""
    if total <= minimum:
        return total
    return min(total, maximum, int(minimum * (total / minimum) ** exponent))


def steps_for(new_positions: int, reuse: float, batch_size: int) -> int:
    """Steps that use each new position about `reuse` times."""
    return max(1, math.ceil(new_positions * reuse / batch_size))
