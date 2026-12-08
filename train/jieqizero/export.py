"""Writes a network for the engine: the same computation as model.Net.forward as an ONNX graph,
built operation by operation, with 16-bit weights, wrapped in a network file (.jzn).

The graph is written here rather than traced by an exporter, so that it is the same with every
version of PyTorch, uses only operations ONNX Runtime runs on DirectML, and keeps the norms and
softmaxes in 32 bits. verify.py checks the engine's outputs against PyTorch's before a network is
used."""

from __future__ import annotations

import json
import os
import struct

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .model import CUR_KINDS, EDGE_TYPES, EPS, HIST_KINDS, PAD, POINTS, TOKENS, VALUES, Net

F16 = TensorProto.FLOAT16
F32 = TensorProto.FLOAT
I64 = TensorProto.INT64
ENCODING = 1
FORMAT = 1
OPSET = 17


class Graph:
    def __init__(self):
        self.nodes, self.inits, self.n = [], [], 0

    def name(self, hint: str) -> str:
        self.n += 1
        return f"{hint}_{self.n}"

    def const(self, array, hint="c") -> str:
        name = self.name(hint)
        self.inits.append(numpy_helper.from_array(np.asarray(array), name))
        return name

    def op(self, op_type: str, inputs, hint=None, **attrs) -> str:
        out = self.name(hint or op_type.lower())
        self.nodes.append(helper.make_node(op_type, list(inputs), [out], **attrs))
        return out

    def ops(self, op_type: str, inputs, outputs: int, hint=None, **attrs) -> list[str]:
        outs = [self.name(hint or op_type.lower()) for _ in range(outputs)]
        self.nodes.append(helper.make_node(op_type, list(inputs), outs, **attrs))
        return outs

    def i64(self, values) -> str:
        return self.const(np.asarray(values, dtype=np.int64), "shape")

    def half(self, tensor) -> str:
        return self.const(tensor.detach().float().cpu().numpy().astype(np.float16), "w")

    def single(self, tensor) -> str:
        return self.const(tensor.detach().float().cpu().numpy().astype(np.float32), "w")

    def linear(self, x: str, layer, bias=True) -> str:
        y = self.op("MatMul", [x, self.half(layer.weight.t())])
        if bias and layer.bias is not None:
            y = self.op("Add", [y, self.half(layer.bias)])
        return y

    def silu(self, x: str) -> str:
        return self.op("Mul", [x, self.op("Sigmoid", [x])])

    def rmsnorm(self, x: str, norm) -> str:
        x32 = self.op("Cast", [x], to=F32)
        mean = self.op("ReduceMean", [self.op("Mul", [x32, x32])], axes=[-1], keepdims=1)
        root = self.op("Sqrt", [self.op("Add", [mean, self.const(np.array(EPS, np.float32))])])
        y = self.op("Mul", [self.op("Div", [x32, root]), self.single(norm.weight)])
        return self.op("Cast", [y], to=F16)

    def layernorm(self, x: str, norm) -> str:
        """nn.LayerNorm over the last axis, in 32 bits."""
        x32 = self.op("Cast", [x], to=F32)
        centered = self.op("Sub", [x32, self.op("ReduceMean", [x32], axes=[-1], keepdims=1)])
        variance = self.op("ReduceMean", [self.op("Mul", [centered, centered])], axes=[-1], keepdims=1)
        root = self.op("Sqrt", [self.op("Add", [variance, self.const(np.array(norm.eps, np.float32))])])
        y = self.op("Mul", [self.op("Div", [centered, root]), self.single(norm.weight)])
        return self.op("Cast", [self.op("Add", [y, self.single(norm.bias)])], to=F16)

    def softmax32(self, x: str) -> str:
        return self.op("Cast", [self.op("Softmax", [self.op("Cast", [x], to=F32)], axis=-1)], to=F16)

    def gather_tokens(self, x: str, index: str) -> str:
        """x[b, index[b, m]]: GatherND with one batch dimension."""
        return self.op("GatherND", [x, index], batch_dims=1)


def build(net: Net) -> onnx.ModelProto:
    """The network's graph."""
    c = net.config
    d, h = c.width, c.heads
    g = Graph()
    cur8, hist8, feat8 = "cur", "hist", "feat"
    cur = g.op("Cast", [cur8], to=I64)
    # Points: now, before, attackers and flags, all rows of one table (the network reads them as
    # a product with one-hot inputs; a lookup of the rows is the same).
    table = net.embed.weight.t()
    at = CUR_KINDS
    x = g.op("Gather", [g.half(table[:at]), cur])
    x = g.op("Add", [x, g.half(net.point)])
    if c.history:
        hist = g.op("Slice", [hist8, g.i64([0]), g.i64([c.history]), g.i64([2])])
        hist = g.op("Add", [g.op("Cast", [hist], to=I64), g.i64(np.arange(c.history) * HIST_KINDS)])
        earlier = g.op("Gather", [g.half(table[at:at + HIST_KINDS * c.history]), hist])
        x = g.op("Add", [x, g.op("ReduceSum", [earlier, g.i64([2])], keepdims=0)])
        at += HIST_KINDS * c.history
    feat = g.op("Cast", [feat8], to=I64)
    attackers, flags = g.ops("Split", [feat, g.i64([1, 1])], 2, axis=2)
    attackers = g.op("Squeeze", [attackers, g.i64([2])])
    flags = g.op("Squeeze", [flags, g.i64([2])])
    x = g.op("Add", [x, g.op("Gather", [g.half(table[at:at + 16]), attackers])])
    x = g.op("Add", [x, g.op("Gather", [g.half(table[at + 16:at + 80]), flags])])
    # Dark pieces: their pool's odds.
    mix = g.op("Reshape", [g.op("Cast", ["mix"], to=F16), g.i64([0, 2, 6])])
    mixed = g.op("MatMul", [g.op("Transpose", [mix], perm=[1, 0, 2]), g.half(net.mix)])
    mixed = g.op("Transpose", [mixed], perm=[1, 0, 2])
    own_mix, opposing_mix = g.ops("Split", [mixed, g.i64([1, 1])], 2, axis=1)
    for kind, part in ((15, own_mix), (16, opposing_mix)):
        mask = g.op("Cast", [g.op("Equal", [cur, g.i64(kind)])], to=F16)
        mask = g.op("Unsqueeze", [mask, g.i64([2])])
        x = g.op("Add", [x, g.op("Mul", [mask, part])])
    # The position as a whole: added to every point, and a token of its own.
    glob = g.op("Cast", ["glob"], to=F16)
    x = g.op("Add", [x, g.op("Unsqueeze", [g.linear(glob, net.glob_points), g.i64([1])])])
    token = g.linear(g.silu(g.linear(glob, net.glob_in)), net.glob_hidden)
    x = g.op("Concat", [x, g.op("Unsqueeze", [token, g.i64([1])])], axis=1)

    # Edges: indicators per kind and pair of points, and the same turned around.
    edges = g.op("Cast", ["edges"], to=I64)
    batch = g.op("Slice", [g.op("Shape", [edges]), g.i64([0]), g.i64([1])])
    slots = (EDGE_TYPES + 1) * TOKENS * TOKENS
    zeros = g.op("ConstantOfShape", [g.op("Concat", [batch, g.i64([slots])], axis=0)],
                 value=helper.make_tensor("zero", F16, [1], [0.0]))
    ones = g.op("ConstantOfShape", [g.op("Shape", [edges])], value=helper.make_tensor("one", F16, [1], [1.0]))
    flat = g.op("ScatterElements", [zeros, edges, ones], axis=1)
    rel = g.op("Slice", [flat, g.i64([0]), g.i64([EDGE_TYPES * TOKENS * TOKENS]), g.i64([1])])
    rel = g.op("Reshape", [rel, g.i64([0, EDGE_TYPES, TOKENS, TOKENS])])
    rel = g.op("Concat", [rel, g.op("Transpose", [rel], perm=[0, 1, 3, 2])], axis=1)
    rel = g.op("Reshape", [rel, g.i64([0, 2 * EDGE_TYPES, TOKENS * TOKENS])])
    rel_t = g.op("Transpose", [rel], perm=[0, 2, 1])

    dh = d // h
    project = g.half(net.smolgen_project.weight.t()) if c.smolgen else None
    for block in net.blocks:
        bias = g.op("MatMul", [rel_t, g.half(block.edge)])
        bias = g.op("Reshape", [g.op("Transpose", [bias], perm=[0, 2, 1]), g.i64([0, h, TOKENS, TOKENS])])
        bias = g.op("Add", [bias, g.half(block.pair)])
        normed = g.rmsnorm(x, block.norm1)
        if block.smolgen is not None:
            # Smolgen: the tokens compressed, a hidden layer for the board, a vector per head, and
            # the shared projection of each to a bias for every pair of tokens.
            sm = block.smolgen
            z = g.op("MatMul", [normed, g.half(sm.compress.weight.t())])
            z = g.op("Reshape", [z, g.i64([0, TOKENS * c.smolgen_compress])])
            z = g.layernorm(g.silu(g.linear(z, sm.hidden)), sm.norm1)
            z = g.op("Reshape", [g.linear(z, sm.gen), g.i64([0, h, c.smolgen_gen])])
            z = g.op("MatMul", [g.layernorm(g.silu(z), sm.norm2), project])
            bias = g.op("Add", [bias, g.op("Reshape", [z, g.i64([0, h, TOKENS, TOKENS])])])
        qkv = g.op("MatMul", [normed, g.half(block.qkv.weight.t())])
        qkv = g.op("Transpose", [g.op("Reshape", [qkv, g.i64([0, TOKENS, 3, h, dh])])], perm=[2, 0, 3, 1, 4])
        q, k, v = [g.op("Squeeze", [part, g.i64([0])]) for part in g.ops("Split", [qkv, g.i64([1, 1, 1])], 3, axis=0)]
        scores = g.op("MatMul", [q, g.op("Transpose", [k], perm=[0, 1, 3, 2])])
        scores = g.op("Add", [g.op("Mul", [scores, g.const(np.array(dh ** -0.5, np.float16))]), bias])
        attended = g.op("MatMul", [g.softmax32(scores), v])
        attended = g.op("Reshape", [g.op("Transpose", [attended], perm=[0, 2, 1, 3]), g.i64([0, TOKENS, d])])
        x = g.op("Add", [x, g.op("MatMul", [attended, g.half(block.out.weight.t())])])
        up = g.op("MatMul", [g.rmsnorm(x, block.norm2), g.half(block.up.weight.t())])
        up, gate = g.ops("Split", [up, g.i64([c.ffn, c.ffn])], 2, axis=-1)
        x = g.op("Add", [x, g.op("MatMul", [g.op("Mul", [g.silu(up), gate]), g.half(block.down.weight.t())])])
    x = g.rmsnorm(x, net.norm)

    # The moves.
    mfrom = g.op("Cast", ["mfrom"], to=I64)
    mto = g.op("Cast", ["mto"], to=I64)
    from_index = g.op("Unsqueeze", [mfrom, g.i64([2])])
    to_index = g.op("Unsqueeze", [mto, g.i64([2])])
    pf = g.gather_tokens(g.op("MatMul", [x, g.half(net.policy_from.weight.t())]), from_index)
    pt = g.gather_tokens(g.op("MatMul", [x, g.half(net.policy_to.weight.t())]), to_index)
    logits = g.op("ReduceSum", [g.op("Mul", [pf, pt]), g.i64([-1])], keepdims=0)
    logits = g.op("Mul", [logits, g.const(np.array(c.policy_dim ** -0.5, np.float16))])
    pair = g.op("Add", [g.op("Mul", [mfrom, g.i64(TOKENS)]), mto])
    logits = g.op("Add", [logits, g.op("Gather", [g.half(net.policy_pair), pair])])
    g.nodes.append(helper.make_node("Cast", [logits], ["policy"], to=F32))

    rh = c.readout_heads
    rd = c.head_dim // rh
    token = g.op("Gather", [x, g.i64(PAD)], axis=1)
    q0 = g.op("Add", [g.gather_tokens(g.linear(x, net.read_from, bias=False), from_index),
                      g.gather_tokens(g.linear(x, net.read_to, bias=False), to_index)])
    q0 = g.silu(g.op("Add", [q0, g.op("Unsqueeze", [g.linear(token, net.read_global), g.i64([1])])]))
    q = g.op("Transpose", [g.op("Reshape", [g.linear(q0, net.read_query, bias=False), g.i64([0, 0, rh, rd])])], perm=[0, 2, 1, 3])
    k = g.op("Transpose", [g.op("Reshape", [g.linear(x, net.read_key, bias=False), g.i64([0, TOKENS, rh, rd])])], perm=[0, 2, 1, 3])
    v = g.op("Transpose", [g.op("Reshape", [g.linear(x, net.read_value, bias=False), g.i64([0, TOKENS, rh, rd])])], perm=[0, 2, 1, 3])
    att = g.op("Mul", [g.op("MatMul", [q, g.op("Transpose", [k], perm=[0, 1, 3, 2])]), g.const(np.array(rd ** -0.5, np.float16))])
    read = g.op("MatMul", [g.softmax32(att), v])
    read = g.op("Reshape", [g.op("Transpose", [read], perm=[0, 2, 1, 3]), g.i64([0, 0, c.head_dim])])
    hidden = g.silu(g.op("Add", [q0, g.linear(read, net.read_out, bias=False)]))
    values = g.op("Cast", [g.linear(hidden, net.read_final)], to=F32)
    g.nodes.append(helper.make_node("Sigmoid", [values], ["values"]))

    points = g.op("Slice", [x, g.i64([0]), g.i64([POINTS]), g.i64([1])])
    features = g.op("Concat", [token, g.op("ReduceMean", [points], axes=[1], keepdims=0)], axis=1)
    wdl = g.op("Cast", [g.linear(g.silu(g.linear(features, net.wdl_hidden)), net.wdl_out)], to=F32)
    g.nodes.append(helper.make_node("Softmax", [wdl], ["wdl"], axis=-1))
    left = g.op("Cast", [g.linear(g.silu(g.linear(features, net.left_hidden)), net.left_out)], to=F32)
    left = g.op("Mul", [g.op("Softplus", [left]), g.const(np.array(20.0, np.float32))])
    g.nodes.append(helper.make_node("Squeeze", [left, g.i64([1])], ["moves_left"]))

    inputs = [
        helper.make_tensor_value_info("cur", TensorProto.UINT8, ["B", POINTS]),
        helper.make_tensor_value_info("hist", TensorProto.UINT8, ["B", POINTS, 7]),
        helper.make_tensor_value_info("feat", TensorProto.UINT8, ["B", POINTS, 2]),
        helper.make_tensor_value_info("glob", F32, ["B", 48]),
        helper.make_tensor_value_info("mix", F32, ["B", 12]),
        helper.make_tensor_value_info("edges", TensorProto.INT32, ["B", "E"]),
        helper.make_tensor_value_info("mfrom", TensorProto.UINT8, ["B", "M"]),
        helper.make_tensor_value_info("mto", TensorProto.UINT8, ["B", "M"]),
    ]
    outputs = [
        helper.make_tensor_value_info("policy", F32, ["B", "M"]),
        helper.make_tensor_value_info("values", F32, ["B", "M", VALUES]),
        helper.make_tensor_value_info("wdl", F32, ["B", 3]),
        helper.make_tensor_value_info("moves_left", F32, ["B"]),
    ]
    graph = helper.make_graph(g.nodes, c.name(), inputs, outputs, g.inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], producer_name="jieqizero")
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def network_file(net: Net, description: str, extra: dict | None = None) -> bytes:
    """The bytes of a .jzn file for `net`."""
    model = build(net).SerializeToString()
    config = {"encoding": ENCODING, "history": net.config.history, **net.config.to_dict(), **(extra or {})}
    text = description.encode()
    conf = json.dumps(config, separators=(",", ":")).encode()
    body = b"JZNN" + struct.pack("<I", FORMAT) + struct.pack("<I", len(text)) + text
    body += struct.pack("<I", len(conf)) + conf + struct.pack("<Q", len(model)) + model
    return body + struct.pack("<Q", checksum(body))


def checksum(data: bytes) -> int:
    """FNV-1a, 64 bits, as the engine computes it (by the training library, for speed)."""
    import ctypes

    from . import native

    lib = native.lib()
    lib.jz_fnv1a.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.jz_fnv1a.restype = ctypes.c_uint64
    return int(lib.jz_fnv1a(data, len(data)))


def net_id(data: bytes) -> str:
    """The id the engine reports for a network file."""
    tail = struct.unpack("<Q", data[-8:])[0]
    return f"{((tail >> 32) ^ (tail & 0xFFFFFFFF)) & 0xFFFFFFFF:08x}"


def write(net: Net, path, description: str, extra: dict | None = None) -> str:
    """Writes `net` to `path`; returns its id."""
    data = network_file(net, description, extra)
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return net_id(data)
