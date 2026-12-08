"""Training batches from self-play records, through the Rust loader library.

The library (`jieqifish_loader.dll`, `libjieqifish_loader.so` or `libjieqifish_loader.dylib`,
built by `cargo build --release -p jieqifish-loader` from loader/) computes features with the
engine's own code, so the trainer sees exactly what the engine sees.
"""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jieqi_train.runs import REPO

# Whose knowledge a position is seen with, as the loader numbers them.
MOVER, OPPONENT, PUBLIC, ARBITER = 0, 1, 2, 3


class ArchInfo(ctypes.Structure):
    _fields_ = [
        ("features", ctypes.c_uint32),
        ("piece_features", ctypes.c_uint32),
        ("threat_features", ctypes.c_uint32),
        ("features_per_bucket", ctypes.c_uint32),
        ("buckets", ctypes.c_uint32),
        ("max_active", ctypes.c_uint32),
        ("l1", ctypes.c_uint32),
        ("l2", ctypes.c_uint32),
        ("l3", ctypes.c_uint32),
        ("stacks", ctypes.c_uint32),
        ("format_version", ctypes.c_uint32),
        ("record_version", ctypes.c_uint32),
    ]


class LoaderConfig(ctypes.Structure):
    _fields_ = [
        ("batch_size", ctypes.c_uint32),
        ("threads", ctypes.c_uint32),
        ("seed", ctypes.c_uint64),
        ("lam", ctypes.c_float),
        ("knowledge", ctypes.c_float * 4),
        ("skip_jiang", ctypes.c_uint8),
        ("skip_capture", ctypes.c_uint8),
        ("skip_proven", ctypes.c_uint8),
        ("mirror", ctypes.c_uint8),
        ("min_ply", ctypes.c_uint32),
    ]


class CBatch(ctypes.Structure):
    _fields_ = [
        ("capacity", ctypes.c_uint32),
        ("stm", ctypes.POINTER(ctypes.c_int32)),
        ("nstm", ctypes.POINTER(ctypes.c_int32)),
        ("bucket", ctypes.POINTER(ctypes.c_int64)),
        ("target", ctypes.POINTER(ctypes.c_float)),
        ("score", ctypes.POINTER(ctypes.c_float)),
        ("result", ctypes.POINTER(ctypes.c_float)),
    ]


def library_path() -> Path:
    """The library that `JIEQIFISH_LOADER` names, or the one Cargo builds in the repository."""
    override = os.environ.get("JIEQIFISH_LOADER")
    if override:
        return Path(override)
    if sys.platform == "win32":
        name = "jieqifish_loader.dll"
    elif sys.platform == "darwin":
        name = "libjieqifish_loader.dylib"
    else:
        name = "libjieqifish_loader.so"
    return REPO / "target" / "release" / name


_lib = None


def lib() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        path = library_path()
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing: build it with `cargo build --release -p jieqifish-loader`"
            )
        _lib = ctypes.CDLL(str(path))
        _lib.jl_info.argtypes = [ctypes.POINTER(ArchInfo)]
        _lib.jl_open.argtypes = [
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_uint32,
            ctypes.POINTER(LoaderConfig),
        ]
        _lib.jl_open.restype = ctypes.c_void_p
        _lib.jl_records.argtypes = [ctypes.c_void_p]
        _lib.jl_records.restype = ctypes.c_uint64
        _lib.jl_next.argtypes = [ctypes.c_void_p, ctypes.POINTER(CBatch)]
        _lib.jl_next.restype = ctypes.c_uint32
        _lib.jl_fill.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.POINTER(CBatch),
        ]
        _lib.jl_fill.restype = ctypes.c_uint32
        _lib.jl_engine_eval.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32),
        ]
        _lib.jl_engine_eval.restype = ctypes.c_int32
        _lib.jl_close.argtypes = [ctypes.c_void_p]
        _lib.jl_fnv1a.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        _lib.jl_fnv1a.restype = ctypes.c_uint64
    return _lib


def fnv1a(data: bytes) -> int:
    """The checksum the engine puts at the end of a network file."""
    return int(lib().jl_fnv1a(data, len(data)))


@dataclass(frozen=True)
class Arch:
    features: int  # piece and threat features; the padding index is this number
    piece_features: int  # the piece features come first
    threat_features: int  # then the threat features
    features_per_bucket: int
    buckets: int
    max_active: int
    l1: int
    l2: int
    l3: int
    stacks: int
    format_version: int
    record_version: int


def arch() -> Arch:
    info = ArchInfo()
    lib().jl_info(ctypes.byref(info))
    return Arch(*(getattr(info, name) for name, _ in ArchInfo._fields_))


class Batch:
    """Arrays for one batch, reused from call to call."""

    def __init__(self, capacity: int, max_active: int, pinned: bool = False):
        self.capacity = capacity
        self._pinned = []

        def array(shape, dtype):
            # Page-locked memory, when a GPU will read it, copies to the GPU several times
            # faster than ordinary memory.
            if pinned:
                import torch

                t = torch.empty(shape, dtype=getattr(torch, np.dtype(dtype).name), pin_memory=True)
                self._pinned.append(t)
                return t.numpy()
            return np.empty(shape, dtype=dtype)

        self.stm = array((capacity, max_active), np.int32)
        self.nstm = array((capacity, max_active), np.int32)
        self.bucket = array((capacity,), np.int64)
        self.target = array((capacity,), np.float32)
        self.score = array((capacity,), np.float32)
        self.result = array((capacity,), np.float32)
        self.size = 0

        def ptr(a, t):
            return a.ctypes.data_as(ctypes.POINTER(t))

        self.c = CBatch(
            capacity,
            ptr(self.stm, ctypes.c_int32),
            ptr(self.nstm, ctypes.c_int32),
            ptr(self.bucket, ctypes.c_int64),
            ptr(self.target, ctypes.c_float),
            ptr(self.score, ctypes.c_float),
            ptr(self.result, ctypes.c_float),
        )

    def views(self):
        n = self.size
        return self.stm[:n], self.nstm[:n], self.bucket[:n], self.target[:n], self.score[:n], self.result[:n]


class Loader:
    """Random batches from a set of record files."""

    def __init__(
        self,
        paths,
        batch_size: int = 16384,
        threads: int = 4,
        seed: int = 1,
        lam: float = 0.5,
        knowledge=(0.6, 0.25, 0.15, 0.0),
        skip_jiang: bool = True,
        skip_capture: bool = True,
        skip_proven: bool = True,
        mirror: bool = True,
        min_ply: int = 0,
        pinned: bool = False,
    ):
        self.arch = arch()
        paths = [str(p) for p in paths]
        array = (ctypes.c_char_p * len(paths))(*[p.encode() for p in paths])
        config = LoaderConfig(
            batch_size,
            threads,
            seed & 0xFFFFFFFFFFFFFFFF,
            lam,
            (ctypes.c_float * 4)(*knowledge),
            int(skip_jiang),
            int(skip_capture),
            int(skip_proven),
            int(mirror),
            min_ply,
        )
        self.handle = lib().jl_open(array, len(paths), ctypes.byref(config))
        if not self.handle:
            raise RuntimeError(f"no records could be read from {paths}")
        self.batch = Batch(batch_size, self.arch.max_active, pinned)

    def __len__(self) -> int:
        return int(lib().jl_records(self.handle))

    def next(self) -> Batch:
        self.batch.size = lib().jl_next(self.handle, ctypes.byref(self.batch.c))
        if self.batch.size == 0:
            raise RuntimeError("the loader produced no positions (are all records filtered out?)")
        return self.batch

    def fill(self, first: int, knowledge: int, lam: float, batch: Batch) -> Batch:
        batch.size = lib().jl_fill(self.handle, first, knowledge, lam, ctypes.byref(batch.c))
        return batch

    def engine_eval(self, net_path, first: int, knowledge: int, count: int) -> np.ndarray:
        out = np.empty(count, dtype=np.int32)
        n = lib().jl_engine_eval(
            self.handle,
            str(net_path).encode(),
            first,
            knowledge,
            count,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        if n < 0:
            raise RuntimeError(f"the engine could not read {net_path}")
        return out[:n]

    def close(self):
        if self.handle:
            lib().jl_close(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
