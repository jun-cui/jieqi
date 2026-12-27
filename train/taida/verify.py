"""Checks that the engine computes what the trainer's model computes."""

from __future__ import annotations

import numpy as np
import torch

from .loader import MOVER, OPPONENT, PUBLIC, Batch, Loader
from .model import LOGIT_PER_OUTPUT, OUT_SCALE, Nnue


@torch.no_grad()
def differences(model: Nnue, net_path, loader: Loader, first: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """The engine's integer network minus the float model, in units of the logit of the expected
    score, on `count` records from record `first`, each seen with each kind of knowledge; and
    the layer stack each was evaluated with."""
    device = next(model.parameters()).device
    batch = Batch(count)
    diffs, stacks = [np.zeros(0)], [np.zeros(0, dtype=np.int64)]
    for knowledge in (MOVER, OPPONENT, PUBLIC):
        loader.fill(first, knowledge, 0.0, batch)
        if batch.size == 0:
            break
        inputs = batch.inputs()
        out = model(*(t.to(device) for t in inputs)).cpu().numpy()
        engine = loader.engine_eval(net_path, first, knowledge, batch.size) / OUT_SCALE
        diffs.append((engine - out) * LOGIT_PER_OUTPUT)
        stacks.append(inputs[-1].numpy().copy())
    return np.concatenate(diffs), np.concatenate(stacks)


def compare(model: Nnue, net_path, loader: Loader, count: int = 2000) -> dict:
    """Evaluates the first records with the float model and with the engine's integer network
    and reports how far apart they are, in units of the logit of the expected score."""
    d, _ = differences(model, net_path, loader, 0, count)
    if len(d) == 0:
        return {}
    e = np.abs(d)
    return {
        "positions": int(len(e)),
        "mean_logit_error": float(e.mean()),
        "max_logit_error": float(e.max()),
        "mean_offset": float(d.mean()),
    }


def stack_offsets(model: Nnue, net_path, loader: Loader, first: int, count: int, least: int = 100) -> list[float]:
    """What rounding adds to each layer stack's output on average, in logits, on `count` records
    from record `first` (0 for a stack that fewer than `least` of them use).

    Rounding errors are as often up as down, but a clipped unit passes them on only where it is
    above zero, so they can add up to an offset: a sixth of a logit in one stack of generation
    117, which cost it 10 to 20 Elo. `quantize` takes these off the output biases."""
    d, s = differences(model, net_path, loader, first, count)
    offsets = []
    for stack in range(model.arch.stacks):
        here = d[s == stack]
        offsets.append(float(here.mean()) if len(here) >= least else 0.0)
    return offsets
