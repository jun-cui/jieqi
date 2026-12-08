"""The training library (train/jieqizero/native, built with cargo) through ctypes: the self-play
driver, whose batches the caller evaluates in PyTorch, and the loader of training samples.

Both keep their batches in the library. Their fields are NumPy arrays over that memory, so filling
a batch copies nothing into Python."""

from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
NAME = {"win32": "jieqizero_native.dll", "darwin": "libjieqizero_native.dylib"}.get(
    sys.platform, "libjieqizero_native.so")

c_void_p = ctypes.c_void_p


class InputPointers(ctypes.Structure):
    _fields_ = [(name, c_void_p) for name in
                ("cur", "hist", "feat", "glob", "mix", "edges", "mfrom", "mto", "counts")] + [
        ("capacity", ctypes.c_uint64)]


class OutputPointers(ctypes.Structure):
    _fields_ = [(name, c_void_p) for name in ("policy", "values", "wdl", "moves_left")]


class TargetPointers(ctypes.Structure):
    _fields_ = [(name, c_void_p) for name in (
        "policy", "policy_weight", "wdl", "values", "values_weight", "moves_left", "short",
        "short_weight", "knowledge", "moves_left_weight", "opp_from", "opp_to", "opp_policy",
        "opp_weight")]


_lib = None


def lib():
    """The library, loaded once."""
    global _lib
    if _lib is not None:
        return _lib
    # JIEQIZERO_NATIVE names another build, to test one while a run holds this one.
    path = Path(os.environ.get("JIEQIZERO_NATIVE") or REPO / "target" / "release" / NAME)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: cargo build --release -p jieqizero-native")
    lib = ctypes.CDLL(str(path))
    p = ctypes.POINTER
    lib.jz_last_error.argtypes = [c_void_p, ctypes.c_size_t]
    lib.jz_last_error.restype = ctypes.c_size_t
    lib.jz_constants.argtypes = [p(ctypes.c_uint64)]
    lib.jz_driver_new.argtypes = [ctypes.c_char_p]
    lib.jz_driver_new.restype = c_void_p
    lib.jz_driver_buffers.argtypes = [c_void_p, ctypes.c_uint32, p(InputPointers), p(OutputPointers)]
    lib.jz_driver_collect.argtypes = [c_void_p, p(ctypes.c_uint32)]
    lib.jz_driver_apply.argtypes = [c_void_p]
    lib.jz_driver_done.argtypes = [c_void_p]
    lib.jz_driver_set_resign_below.argtypes = [c_void_p, ctypes.c_float]
    lib.jz_driver_set_resign_below.restype = None
    lib.jz_driver_new_networks.argtypes = [c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.jz_driver_new_networks.restype = None
    lib.jz_driver_records.argtypes = [c_void_p, c_void_p, ctypes.c_uint64]
    lib.jz_driver_records.restype = ctypes.c_uint64
    lib.jz_driver_stats.argtypes = [c_void_p, c_void_p, ctypes.c_size_t]
    lib.jz_driver_stats.restype = ctypes.c_size_t
    lib.jz_driver_free.argtypes = [c_void_p]
    lib.jz_loader_new.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
    lib.jz_loader_new.restype = c_void_p
    lib.jz_loader_size.argtypes = [c_void_p, p(ctypes.c_uint64)]
    lib.jz_loader_buffers.argtypes = [c_void_p, p(InputPointers), p(TargetPointers)]
    lib.jz_loader_sample.argtypes = [c_void_p, ctypes.c_uint32]
    lib.jz_loader_free.argtypes = [c_void_p]
    _lib = lib
    return lib


def last_error() -> str:
    buffer = ctypes.create_string_buffer(4096)
    lib().jz_last_error(buffer, 4096)
    return buffer.value.decode("utf-8", "replace")


def check(code: int):
    if code != 0:
        raise RuntimeError(last_error())


def constants() -> dict:
    out = (ctypes.c_uint64 * 9)()
    lib().jz_constants(out)
    names = ("POINTS", "TOKENS", "HISTORY", "GLOBALS", "EDGE_TYPES", "MAX_EDGES", "MAX_MOVES", "VALUES",
             "ENCODING")
    return dict(zip(names, (int(v) for v in out)))


C = None


def sizes() -> dict:
    global C
    if C is None:
        C = constants()
    return C


def _array(address, dtype, shape):
    count = int(np.prod(shape))
    buffer = (ctypes.c_byte * (count * np.dtype(dtype).itemsize)).from_address(address)
    return np.frombuffer(buffer, dtype=dtype, count=count).reshape(shape)


def input_arrays(pointers: InputPointers) -> dict:
    c = sizes()
    n = int(pointers.capacity)
    return {
        "cur": _array(pointers.cur, np.uint8, (n, c["POINTS"])),
        "hist": _array(pointers.hist, np.uint8, (n, c["POINTS"], c["HISTORY"])),
        "feat": _array(pointers.feat, np.uint8, (n, c["POINTS"], 2)),
        "glob": _array(pointers.glob, np.float32, (n, c["GLOBALS"])),
        "mix": _array(pointers.mix, np.float32, (n, 12)),
        "edges": _array(pointers.edges, np.int32, (n, c["MAX_EDGES"])),
        "mfrom": _array(pointers.mfrom, np.uint8, (n, c["MAX_MOVES"])),
        "mto": _array(pointers.mto, np.uint8, (n, c["MAX_MOVES"])),
        "counts": _array(pointers.counts, np.uint16, (n, 2)),
    }


def output_arrays(pointers: OutputPointers, capacity: int) -> dict:
    c = sizes()
    return {
        "policy": _array(pointers.policy, np.float32, (capacity, c["MAX_MOVES"])),
        "values": _array(pointers.values, np.float32, (capacity, c["MAX_MOVES"], c["VALUES"])),
        "wdl": _array(pointers.wdl, np.float32, (capacity, 3)),
        "moves_left": _array(pointers.moves_left, np.float32, (capacity,)),
    }


def trimmed(inputs: dict, n: int, history: int) -> dict:
    """The first n rows of a batch, cut to the widest row's edges and moves, as the network reads
    them: edges rounded up to 64, moves to 16."""
    counts = inputs["counts"][:n]
    edges = max(64, int(-(-int(counts[:, 0].max(initial=1)) // 64) * 64)) if n else 64
    moves = max(16, int(-(-int(counts[:, 1].max(initial=1)) // 16) * 16)) if n else 16
    edges = min(edges, sizes()["MAX_EDGES"])
    moves = min(moves, sizes()["MAX_MOVES"])
    return {
        "cur": inputs["cur"][:n],
        "hist": inputs["hist"][:n, :, :history],
        "feat": inputs["feat"][:n],
        "glob": inputs["glob"][:n],
        "mix": inputs["mix"][:n],
        "edges": inputs["edges"][:n, :edges],
        "mfrom": inputs["mfrom"][:n, :moves],
        "mto": inputs["mto"][:n, :moves],
    }


class Driver:
    """Self-play or a match, its games advanced by the library, its networks run by the caller."""

    def __init__(self, config: dict):
        self.handle = lib().jz_driver_new(json.dumps(config).encode())
        if not self.handle:
            raise RuntimeError(last_error())
        self.inputs, self.outputs = [], []
        for net in range(2):
            ip, op = InputPointers(), OutputPointers()
            check(lib().jz_driver_buffers(self.handle, net, ctypes.byref(ip), ctypes.byref(op)))
            # Every leaf of every game: the games times the leaves each may have waiting.
            self.capacity = int(ip.capacity)
            self.inputs.append(input_arrays(ip))
            self.outputs.append(output_arrays(op, self.capacity))

    def collect(self) -> tuple[int, int]:
        counts = (ctypes.c_uint32 * 2)()
        check(lib().jz_driver_collect(self.handle, counts))
        return int(counts[0]), int(counts[1])

    def apply(self):
        check(lib().jz_driver_apply(self.handle))

    def done(self) -> bool:
        return bool(lib().jz_driver_done(self.handle))

    def set_resign_below(self, below: float):
        """The expected score below which a side resigns, from the next move on."""
        lib().jz_driver_set_resign_below(self.handle, float(below))

    def new_networks(self, first: int, second: int):
        """Plays on with new networks of these ids: the games under way go on, and the old
        networks' evaluations are forgotten."""
        lib().jz_driver_new_networks(self.handle, first, second)

    def records(self) -> bytes:
        n = int(lib().jz_driver_records(self.handle, None, 0))
        if n == 0:
            return b""
        buffer = ctypes.create_string_buffer(n)
        lib().jz_driver_records(self.handle, buffer, n)
        return buffer.raw[:n]

    def stats(self) -> dict:
        n = int(lib().jz_driver_stats(self.handle, None, 0))
        buffer = ctypes.create_string_buffer(n + 1)
        lib().jz_driver_stats(self.handle, buffer, n + 1)
        return json.loads(buffer.value.decode())

    def close(self):
        if getattr(self, "handle", None) and _lib is not None:
            _lib.jz_driver_free(self.handle)
            self.handle = None

    def __del__(self):
        self.close()


class Loader:
    """Training samples from a window of self-play files."""

    def __init__(self, files, config: dict, capacity: int):
        names = "\n".join(str(f) for f in files).encode()
        self.handle = lib().jz_loader_new(names, json.dumps(config).encode(), capacity)
        if not self.handle:
            raise RuntimeError(last_error())
        self.capacity = capacity
        ip, tp = InputPointers(), TargetPointers()
        check(lib().jz_loader_buffers(self.handle, ctypes.byref(ip), ctypes.byref(tp)))
        self.inputs = input_arrays(ip)
        c = sizes()
        moves, values = c["MAX_MOVES"], c["VALUES"]
        self.targets = {
            "policy": _array(tp.policy, np.float32, (capacity, moves)),
            "policy_weight": _array(tp.policy_weight, np.float32, (capacity,)),
            "wdl": _array(tp.wdl, np.float32, (capacity, 3)),
            "values": _array(tp.values, np.float32, (capacity, moves, values)),
            "values_weight": _array(tp.values_weight, np.float32, (capacity, moves, values)),
            "moves_left": _array(tp.moves_left, np.float32, (capacity,)),
            "short": _array(tp.short, np.float32, (capacity, 2)),
            "short_weight": _array(tp.short_weight, np.float32, (capacity, 2)),
            "knowledge": _array(tp.knowledge, np.uint8, (capacity,)),
            "moves_left_weight": _array(tp.moves_left_weight, np.float32, (capacity,)),
            "opp_from": _array(tp.opp_from, np.uint8, (capacity, moves)),
            "opp_to": _array(tp.opp_to, np.uint8, (capacity, moves)),
            "opp_policy": _array(tp.opp_policy, np.float32, (capacity, moves)),
            "opp_weight": _array(tp.opp_weight, np.float32, (capacity,)),
        }

    def size(self) -> tuple[int, int, int]:
        """The positions of games in the window, the games, and the harvested outcomes."""
        out = (ctypes.c_uint64 * 4)()
        check(lib().jz_loader_size(self.handle, out))
        return int(out[0]), int(out[1]), int(out[2])

    def failures(self) -> int:
        """Samples that could not be written (a damaged game, say) and were drawn again."""
        out = (ctypes.c_uint64 * 4)()
        check(lib().jz_loader_size(self.handle, out))
        return int(out[3])

    def sample(self, n: int):
        """Writes n samples; the batch is then in self.inputs and self.targets."""
        check(lib().jz_loader_sample(self.handle, n))

    def close(self):
        if getattr(self, "handle", None) and _lib is not None:
            _lib.jz_loader_free(self.handle)
            self.handle = None

    def __del__(self):
        self.close()
