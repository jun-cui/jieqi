"""Training one generation of the network, stoppable and resumable at any step."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from jieqi_train.files import replacing

from .loader import MOVER, Batch, Loader
from .model import Nnue, logits
from .records import count_records


def pick_device(preference: str = "auto") -> torch.device:
    """The GPU with the most memory, or the CPU. On a machine with an integrated and a discrete
    AMD GPU under ROCm, both are CUDA devices and the discrete one has more memory."""
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        best = max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.get_device_properties(i).total_memory)
        return torch.device(f"cuda:{best}")
    return torch.device("cpu")


@dataclass
class TrainSettings:
    batch_size: int = 16384
    steps: int = 1000
    lr: float = 1e-3
    lr_final: float = 1e-4
    lam: float = 0.5
    knowledge: tuple = (0.6, 0.25, 0.15, 0.0)
    weight_decay: float = 0.4
    loader_threads: int = 4
    # The most positions held in memory at once, 64 bytes each. The files of more take turns:
    # dealt into groups that small, they all come once in each of so many rounds.
    in_memory: int = 190_000_000
    rounds: int = 3
    seed: int = 1
    checkpoint_seconds: float = 300.0
    log_every: int = 100


def to_device(batch: Batch, device: torch.device):
    """The batch on `device`: the network's inputs, and target, score and result."""
    # The next batch comes in the same tensors, so the copy has to be finished before then: a
    # plain (blocking) copy.
    return tuple(tuple(t.to(device) for t in part) for part in (batch.inputs(), batch.answers()))


def turns(files: list[Path], settings: TrainSettings) -> list[list[Path]]:
    """The groups of files that are in memory one after another, for equally many steps each: a
    single one if all fit, else every file once a round, in groups dealt anew for each round."""
    sizes = [count_records(file) for file in files]
    groups = min(len(files), math.ceil(sum(sizes) / settings.in_memory))
    if groups <= 1:
        return [list(files)]
    dealt = []
    for nth in range(settings.rounds):
        together, held = [[] for _ in range(groups)], [0] * groups
        for i in np.random.default_rng((settings.seed, nth)).permutation(len(files)):
            smallest = held.index(min(held))
            together[smallest].append(files[i])
            held[smallest] += sizes[i]
        dealt += together
    return dealt


@torch.no_grad()
def validate(model: Nnue, file: Path, device: torch.device, lam: float, positions: int = 20000) -> dict:
    """Loss on the first positions of a file the model did not train on, against the blended
    target and against the game results alone."""
    batch = Batch(positions)
    with Loader([file]) as loader:
        loader.fill(0, MOVER, lam, batch)
    inputs, (target, score, result) = to_device(batch, device)
    z = logits(model(*inputs))
    p = torch.sigmoid(z)
    return {
        "positions": batch.size,
        "loss": float(F.binary_cross_entropy_with_logits(z, target)),
        "result_loss": float(F.binary_cross_entropy_with_logits(z, result)),
        "result_mse": float(((p - result) ** 2).mean()),
        "score_mse": float(((p - score) ** 2).mean()),
    }


def train(
    model: Nnue,
    optimizer: torch.optim.Optimizer,
    files: list[Path],
    settings: TrainSettings,
    checkpoint: Path,
    start_step: int = 0,
    extra_state: dict | None = None,
    stop_at: float | None = None,
    log=print,
) -> int:
    """Trains `model` for `settings.steps` steps from `start_step`, saving a checkpoint now and
    then and on interruption, with `extra_state` in it. Returns the step reached; less than
    `settings.steps` means it was stopped (at `stop_at`, a time.time() value, or by Ctrl+C)."""
    device = next(model.parameters()).device

    def lr_at(step: int) -> float:
        # Cosine from lr to lr_final over the generation.
        t = min(1.0, step / max(1, settings.steps))
        return settings.lr_final + 0.5 * (settings.lr - settings.lr_final) * (1 + math.cos(math.pi * t))

    def save(step: int):
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "steps": settings.steps,
            **(extra_state or {}),
        }
        with replacing(checkpoint) as new:
            torch.save(state, new)

    def learn(batch: Batch, step: int) -> float:
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step)
        inputs, (target, _, _) = to_device(batch, device)
        loss = F.binary_cross_entropy_with_logits(logits(model(*inputs)), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        model.clip()
        return float(loss.detach())

    step = start_step
    last_save = time.time()
    dealt = turns(files, settings)
    try:
        for turn, together in enumerate(dealt, 1):
            end = settings.steps * turn // len(dealt)
            if step >= end:
                continue
            with Loader(
                together,
                batch_size=settings.batch_size,
                threads=settings.loader_threads,
                seed=settings.seed + step * 7919,
                lam=settings.lam,
                knowledge=settings.knowledge,
                pinned=device.type == "cuda",
            ) as loader:
                those = f"turn {turn} of {len(dealt)}: " if len(dealt) > 1 else ""
                log(f"{those}training on {len(loader):,} positions from {len(together)} file(s), steps {step}..{end}")
                running, seen, began = 0.0, 0, time.time()
                while step < end:
                    if stop_at is not None and time.time() >= stop_at:
                        return step
                    running += learn(loader.next(), step)
                    step += 1
                    seen += 1
                    if step % settings.log_every == 0 or step == settings.steps:
                        rate = seen * settings.batch_size / max(1e-9, time.time() - began)
                        log(f"  step {step}/{settings.steps} loss {running / seen:.5f} lr {lr_at(step):.2e} {rate:,.0f} pos/s")
                        running, seen, began = 0.0, 0, time.time()
                    if time.time() - last_save > settings.checkpoint_seconds:
                        save(step)
                        last_save = time.time()
    finally:
        # On Ctrl+C or any error too: a resumed run continues from here.
        save(step)
    return step


def make_optimizer(model: Nnue, settings: TrainSettings) -> torch.optim.Optimizer:
    """Adam, with weight decay for the first layer's own rows. Nearly all the weights are in them,
    most for inputs that few positions have, and left alone they learn those positions by heart.
    The rows that General buckets or alike attacks share do not decay, so a feature falls back to
    what it has in common with others."""
    own = [model.pieces, model.threats]
    others = [p for p in model.parameters() if all(p is not table for table in own)]
    groups = [{"params": own, "weight_decay": settings.weight_decay}, {"params": others, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=settings.lr, betas=(0.9, 0.999), eps=1e-8, fused=True)


def resume(state: dict, model: Nnue, optimizer: torch.optim.Optimizer):
    """Goes on from a checkpoint's weights and, if it still has them, its optimizer's averages. The
    weight decay stays the optimizer's own, as the settings may have changed since."""
    model.load_state_dict(state["model"])
    if "optimizer" in state:
        decays = [group["weight_decay"] for group in optimizer.param_groups]
        optimizer.load_state_dict(state["optimizer"])
        for group, decay in zip(optimizer.param_groups, decays):
            group["weight_decay"] = decay
