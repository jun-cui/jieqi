"""Checks a network file against the trainer: the engine evaluates positions with it, with its
own ONNX Runtime, and its outputs must agree with PyTorch's on the same inputs.

A silent numerical error in the export would spoil every game played with the network, so a
network that fails here is never installed."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from . import native
from .model import Net

TOLERANCE = {"policy": 0.15, "values": 0.03, "wdl": 0.03, "moves_left": 2.0}


def dump(inputs: dict, n: int) -> bytes:
    """A batch of inputs in the layout the engine's eval command reads."""
    parts = [np.array([n], np.uint32).tobytes()]
    for name in ("cur", "hist", "feat", "glob", "mix", "edges", "mfrom", "mto", "counts"):
        parts.append(np.ascontiguousarray(inputs[name][:n]).tobytes())
    return b"".join(parts)


def engine_outputs(program: Path, net: Path, inputs: dict, n: int, backend: str = "cpu") -> dict:
    """The engine's outputs for the first n rows of a batch."""
    c = native.sizes()
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
        src.write_bytes(dump(inputs, n))
        run = subprocess.run([str(program), "eval", "--net", str(net), "--in", str(src), "--out", str(dst),
                              "--backend", backend], capture_output=True, text=True, timeout=600)
        if run.returncode != 0:
            raise RuntimeError(f"{program} eval failed: {run.stderr.strip()}")
        raw = np.frombuffer(dst.read_bytes(), dtype=np.float32)
        info = json.loads(run.stdout.strip().splitlines()[-1])
    moves, values = c["MAX_MOVES"], c["VALUES"]
    at = 0
    out = {}
    for name, shape in (("policy", (n, moves)), ("values", (n, moves, values)), ("wdl", (n, 3)), ("moves_left", (n,))):
        size = int(np.prod(shape))
        out[name] = raw[at:at + size].reshape(shape)
        at += size
    out["ms"] = info.get("ms")
    return out


def torch_outputs(net: Net, inputs: dict, n: int) -> dict:
    """PyTorch's outputs, in 32 bits on the CPU, padded as the engine pads them."""
    c = native.sizes()
    batch = native.trimmed(inputs, n, net.config.history)
    cpu = Net(net.config)
    cpu.load_state_dict({k: v.float().cpu() for k, v in net.state_dict().items()})
    cpu.eval()
    with torch.no_grad():
        out = cpu(**{k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in batch.items()})
    m = batch["mfrom"].shape[1]
    policy = np.zeros((n, c["MAX_MOVES"]), np.float32)
    values = np.zeros((n, c["MAX_MOVES"], c["VALUES"]), np.float32)
    policy[:, :m] = out["policy"].numpy()
    values[:, :m] = out["values"].numpy()
    return {"policy": policy, "values": values, "wdl": out["wdl"].numpy(), "moves_left": out["moves_left"].numpy()}


def compare(net: Net, program: Path, path: Path, inputs: dict, n: int, backend: str = "cpu") -> dict:
    """How far the engine's outputs are from PyTorch's, over the legal moves of n positions, and
    whether that is within the tolerances."""
    ours = torch_outputs(net, inputs, n)
    theirs = engine_outputs(program, path, inputs, n, backend)
    counts = inputs["counts"][:n, 1].astype(int)
    report = {"positions": n, "backend": backend, "ms": theirs["ms"]}
    agree = 0
    worst = {}
    for name in ("policy", "values"):
        errors = []
        for i in range(n):
            k = counts[i]
            if k:
                errors.append(np.abs(ours[name][i, :k] - theirs[name][i, :k]).max())
        worst[name] = float(max(errors, default=0.0))
        report[f"{name}_mean_error"] = float(np.mean(errors)) if errors else 0.0
    for i in range(n):
        k = counts[i]
        if k and np.argmax(ours["policy"][i, :k]) == np.argmax(theirs["policy"][i, :k]):
            agree += 1
    for name in ("wdl", "moves_left"):
        worst[name] = float(np.abs(ours[name] - theirs[name]).max())
    report.update({f"{k}_max_error": v for k, v in worst.items()})
    report["same_best_move"] = agree / max(1, int((counts > 0).sum()))
    report["ok"] = all(worst[k] <= TOLERANCE[k] for k in TOLERANCE) and report["same_best_move"] >= 0.97
    return report
