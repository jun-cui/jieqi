"""Training one generation of the network, stoppable and resumable at any step."""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .loader import MOVER, Batch, Loader
from .model import Nnue, logits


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
    loader_threads: int = 4
    seed: int = 1
    checkpoint_seconds: float = 120.0
    log_every: int = 100


def save_atomic(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def to_device(batch: Batch, device: torch.device):
    """The batch's arrays as tensors on `device`: stm, nstm, bucket, target, score, result."""
    # The arrays are refilled by the next batch, so the copy has to be finished before then:
    # a plain (blocking) copy.
    return tuple(torch.from_numpy(array).to(device) for array in batch.views())


def validate(model: Nnue, files, device, lam: float, positions: int = 20000) -> dict:
    """Loss on positions the model did not train on, against the blended target and against
    the game results alone."""
    if not files:
        return {}
    with Loader(files, batch_size=1024, threads=0) as loader:
        batch = Batch(positions, loader.arch.max_active)
        loader.fill(0, MOVER, lam, batch)
        if batch.size == 0:
            return {}
        stm, nstm, bucket, target, score, result = to_device(batch, device)
        model.eval()
        with torch.no_grad():
            z = logits(model(stm, nstm, bucket)).float()
            p = torch.sigmoid(z)
            report = {
                "positions": int(batch.size),
                "loss": float(F.binary_cross_entropy_with_logits(z, target)),
                "result_loss": float(F.binary_cross_entropy_with_logits(z, result)),
                "result_mse": float(((p - result) ** 2).mean()),
                "score_mse": float(((p - score) ** 2).mean()),
            }
        model.train()
    return report


def train(
    model: Nnue,
    optimizer: torch.optim.Optimizer,
    files,
    settings: TrainSettings,
    checkpoint: Path,
    start_step: int = 0,
    extra_state: dict | None = None,
    stop_at: float | None = None,
    log=print,
) -> int:
    """Trains `model` for `settings.steps` steps from `start_step`, saving a checkpoint now and
    then and on interruption. Returns the step reached; less than `settings.steps` means it was
    stopped (at `stop_at`, a time.time() value, or by Ctrl+C)."""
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
        }
        if extra_state:
            state.update(extra_state)
        save_atomic(state, checkpoint)

    step = start_step
    last_save = time.time()
    running = 0.0
    seen = 0
    began = time.time()
    model.train()
    with Loader(
        files,
        batch_size=settings.batch_size,
        threads=settings.loader_threads,
        seed=settings.seed + start_step * 7919,
        lam=settings.lam,
        knowledge=settings.knowledge,
        pinned=device.type == "cuda",
    ) as loader:
        log(f"training on {len(loader):,} positions from {len(files)} file(s), steps {start_step}..{settings.steps}")
        try:
            while step < settings.steps:
                if stop_at is not None and time.time() >= stop_at:
                    break
                for group in optimizer.param_groups:
                    group["lr"] = lr_at(step)
                stm, nstm, bucket, target, _, _ = to_device(loader.next(), device)
                z = logits(model(stm, nstm, bucket)).float()
                loss = F.binary_cross_entropy_with_logits(z, target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                model.clip()
                step += 1
                running += float(loss.detach())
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
    return torch.optim.Adam(model.parameters(), lr=settings.lr, betas=(0.9, 0.999), eps=1e-8)


def seed_everything(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
