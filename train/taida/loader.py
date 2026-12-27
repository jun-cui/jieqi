"""Training batches from self-play records, through the Rust loader library.

The library (`taida_loader.dll`, `libtaida_loader.so` or `libtaida_loader.dylib`,
built by `cargo build --release -p taida-loader` from loader/) computes features with the
engine's own code, so the trainer sees exactly what the engine sees.
"""

from __future__ import annotations

import ctypes
import os
import sys
from ctypes import POINTER, byref, c_char_p, c_float, c_int32, c_int64, c_size_t, c_uint32, c_uint64, c_void_p
from functools import cache
from pathlib import Path

import numpy as np
import torch

from jieqi_train.runs import REPO

# How Cargo names the library on this system.
LIBRARY = {"win32": "taida_loader.dll", "darwin": "libtaida_loader.dylib"}.get(sys.platform, "libtaida_loader.so")
# Whose knowledge a position is seen with, as the loader numbers them.
MOVER, OPPONENT, PUBLIC = 0, 1, 2


class Arch(ctypes.Structure):
    """The sizes the engine's network has, which the model has to match."""

    _fields_ = [
        ("piece_features", c_uint32),
        ("features_per_bucket", c_uint32),
        ("max_pieces", c_uint32),
        ("threat_features", c_uint32),
        ("threat_groups", c_uint32),
        ("max_threats", c_uint32),
        ("l1", c_uint32),
        ("l2", c_uint32),
        ("l3", c_uint32),
        ("stacks", c_uint32),
        ("format_version", c_uint32),
    ]


class LoaderConfig(ctypes.Structure):
    _fields_ = [
        ("batch_size", c_uint32),
        ("threads", c_uint32),
        ("seed", c_uint64),
        ("lam", c_float),
        ("knowledge", c_float * 4),
    ]


class CBatch(ctypes.Structure):
    # The library's numbers of features and starts are below 2^31, and PyTorch wants them signed.
    _fields_ = [
        ("capacity", c_uint32),
        ("n_pieces", c_uint32),
        ("n_threats", c_uint32),
        ("pieces", POINTER(c_int32)),
        ("piece_starts", POINTER(c_int32)),
        ("threats", POINTER(c_int32)),
        ("threat_starts", POINTER(c_int32)),
        ("stack", POINTER(c_int64)),
        ("target", POINTER(c_float)),
        ("score", POINTER(c_float)),
        ("result", POINTER(c_float)),
    ]


# The library's functions: what each takes and returns.
FUNCTIONS = {
    "jl_info": ([POINTER(Arch)], None),
    "jl_threat_groups": ([POINTER(c_int32)], None),
    "jl_open": ([POINTER(c_char_p), c_uint32, POINTER(LoaderConfig)], c_void_p),
    "jl_records": ([c_void_p], c_uint64),
    "jl_next": ([c_void_p, POINTER(CBatch)], c_uint32),
    "jl_fill": ([c_void_p, c_uint64, c_uint32, c_float, POINTER(CBatch)], c_uint32),
    "jl_engine_eval": ([c_void_p, c_char_p, c_uint64, c_uint32, c_uint32, POINTER(c_int32)], c_int32),
    "jl_close": ([c_void_p], None),
    "jl_fnv1a": ([c_char_p, c_size_t], c_uint64),
}


@cache
def lib() -> ctypes.CDLL:
    """The library that `TAIDA_LOADER` names, or the one Cargo builds in the repository."""
    path = Path(os.environ.get("TAIDA_LOADER") or REPO / "target" / "release" / LIBRARY)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: build it with `cargo build --release -p taida-loader`")
    library = ctypes.CDLL(str(path))
    for name, (takes, returns) in FUNCTIONS.items():
        function = getattr(library, name)
        function.argtypes, function.restype = takes, returns
    return library


@cache
def arch() -> Arch:
    sizes = Arch()
    lib().jl_info(byref(sizes))
    return sizes


def threat_groups() -> np.ndarray:
    """The group of every threat feature: that of all like it, wherever the attacker stands."""
    out = np.empty(arch().threat_features, dtype=np.int32)
    lib().jl_threat_groups(out.ctypes.data_as(POINTER(c_int32)))
    return out


def fnv1a(data: bytes) -> int:
    """The checksum the engine puts at the end of a network file."""
    return lib().jl_fnv1a(data, len(data))


class Batch:
    """Tensors for one batch, reused from call to call. `pieces` holds the active piece features of
    one view after another, the side to move's view of every position and then the other side's,
    and `piece_starts` where each view's begin; `threats` and `threat_starts` the same of the
    threat features."""

    def __init__(self, capacity: int, pinned: bool = False):
        """Room for `capacity` positions; `pinned` for a GPU, which copies page-locked memory
        several times faster than ordinary memory."""

        def empty(size: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.empty(size, dtype=dtype, pin_memory=pinned)

        self.size = 0
        self.pieces = empty(2 * capacity * arch().max_pieces, torch.int32)
        self.piece_starts = empty(2 * capacity, torch.int32)
        self.threats = empty(2 * capacity * arch().max_threats, torch.int32)
        self.threat_starts = empty(2 * capacity, torch.int32)
        self.stack = empty(capacity, torch.int64)
        self.target = empty(capacity, torch.float32)
        self.score = empty(capacity, torch.float32)
        self.result = empty(capacity, torch.float32)
        arrays = (getattr(self, name) for name, _ in CBatch._fields_[3:])
        pointers = (ctypes.cast(a.data_ptr(), kind) for a, (_, kind) in zip(arrays, CBatch._fields_[3:]))
        self.c = CBatch(capacity, 0, 0, *pointers)

    def inputs(self) -> tuple[torch.Tensor, ...]:
        """What the network needs of the positions the batch holds now: pieces, piece_starts,
        threats, threat_starts, stack."""
        n = self.size
        return (self.pieces[: self.c.n_pieces], self.piece_starts[: 2 * n],
                self.threats[: self.c.n_threats], self.threat_starts[: 2 * n], self.stack[:n])

    def answers(self) -> tuple[torch.Tensor, ...]:
        """What it should say about them: target, score, result."""
        n = self.size
        return self.target[:n], self.score[:n], self.result[:n]


class Loader:
    """The records of a set of files: random batches of them, made by `threads` threads, or all in
    order. A position's target is its search's score, by the share `lam`, and its game's result;
    `knowledge` says how often it is seen as the mover, the opponent, a spectator and the arbiter
    know it."""

    def __init__(self, paths, batch_size: int = 16384, threads: int = 0, seed: int = 1, lam: float = 0.5,
                 knowledge=(0.6, 0.25, 0.15, 0.0), pinned: bool = False):
        paths = [str(path) for path in paths]
        names = (c_char_p * len(paths))(*(path.encode() for path in paths))
        config = LoaderConfig(batch_size, threads, seed, lam, (c_float * 4)(*knowledge))
        self.handle = lib().jl_open(names, len(paths), byref(config))
        if not self.handle:
            raise RuntimeError(f"no records could be read from {paths}")
        self.batch = Batch(batch_size, pinned) if threads else None

    def __len__(self) -> int:
        return lib().jl_records(self.handle)

    def next(self) -> Batch:
        """The next random batch, in the place of the last one."""
        self.batch.size = lib().jl_next(self.handle, byref(self.batch.c))
        if self.batch.size == 0:
            raise RuntimeError("the loader found no positions to learn from")
        return self.batch

    def fill(self, first: int, knowledge: int, lam: float, batch: Batch):
        """Fills `batch` with the records from number `first` on, seen with `knowledge`."""
        batch.size = lib().jl_fill(self.handle, first, knowledge, lam, byref(batch.c))

    def engine_eval(self, net_path, first: int, knowledge: int, count: int) -> np.ndarray:
        """The engine's own output, with the network at `net_path`, for the positions `fill` gives
        for the same `first` and `knowledge`: as many as there are, up to `count`."""
        out = np.empty(count, dtype=np.int32)
        n = lib().jl_engine_eval(self.handle, str(net_path).encode(), first, knowledge, count,
                                 out.ctypes.data_as(POINTER(c_int32)))
        if n < 0:
            raise RuntimeError(f"the engine could not read {net_path}")
        return out[:n]

    def close(self):
        if self.handle:
            lib().jl_close(self.handle)
            self.handle = None

    def __enter__(self) -> Loader:
        return self

    def __exit__(self, *_):
        self.close()
