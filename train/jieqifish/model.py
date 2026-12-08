"""The network in floating point, as the engine computes it in integers.

`engine/src/nnue/mod.rs` and `engine/src/nnue/layers.rs` are the reference: every layer here
matches one there, with the integer scales noted. The output is the logit of the expected score
of the side to move, divided by four; the engine turns it into its score scale (400 per logit).
"""

from __future__ import annotations

import struct

import numpy as np
import torch
import torch.nn as nn

from . import loader
from .loader import Arch

# The engine's integer scales.
FT_SCALE = 255  # feature transformer: weights, bias and sums (1.0 = 255)
ACT_SCALE = 127  # the pairwise products and the hidden layers' outputs (1.0 = 127)
L2_SCALE = 128  # first hidden layer's weights
WEIGHT_SCALE = 64  # the other hidden layers' weights
OUT_SCALE = 127 * 64  # the output and the linear term
LOGIT_PER_OUTPUT = 4.0  # the output is the logit divided by this
# (a * b + 256) >> 9 on sums scaled by 255 is the product scaled by 127, times this.
PAIR_FACTOR = 255 * 255 / 512 / 127
L2_LIMIT = 127 / L2_SCALE  # int8 weights saturate here
WEIGHT_LIMIT = 127 / WEIGHT_SCALE
THREAT_LIMIT = 127 / FT_SCALE  # threat weights are bytes on the feature transformer's scale
MAGIC = b"JQNN"


class Nnue(nn.Module):
    def __init__(self, arch: Arch):
        super().__init__()
        self.arch = arch
        F, FPB, L1, S = arch.features, arch.features_per_bucket, arch.l1, arch.stacks
        # One row per feature, piece features first and threat features after them: L1
        # accumulator values and S linear (material) terms. The second table is shared by all
        # General buckets of the piece features and folded into them on export, so that what
        # one bucket learns helps the others. Threat features have no buckets.
        self.ft = nn.EmbeddingBag(F + 1, L1 + S, mode="sum", padding_idx=F)
        self.ft_shared = nn.EmbeddingBag(FPB + 1, L1 + S, mode="sum", padding_idx=FPB)
        self.ft_bias = nn.Parameter(torch.zeros(L1))
        self.l2 = nn.Linear(L1, arch.l2 * S)
        self.l3 = nn.Linear(arch.l2, arch.l3 * S)
        self.l4 = nn.Linear(arch.l3, S)
        with torch.no_grad():
            self.ft.weight.normal_(0.0, 0.02)
            self.ft.weight[:, L1:] = 0.0
            self.ft.weight[F] = 0.0
            self.ft_shared.weight.zero_()
            self.ft_bias.fill_(0.25)
            for layer in (self.l2, self.l3, self.l4):
                nn.init.uniform_(layer.weight, -0.5 / layer.in_features**0.5, 0.5 / layer.in_features**0.5)
                nn.init.zeros_(layer.bias)
            self.l2.bias.fill_(0.05)
            self.l3.bias.fill_(0.05)

    def transform(self, idx: torch.Tensor) -> torch.Tensor:
        """The feature transformer's sums for rows of active features, padded with `features`."""
        if idx.device.type == "cuda":
            return self.transform_dense(idx)
        P, FPB = self.arch.piece_features, self.arch.features_per_bucket
        shared = torch.where(idx >= P, torch.full_like(idx, FPB), torch.remainder(idx, FPB))
        return self.ft(idx) + self.ft_shared(shared)

    def transform_dense(self, idx: torch.Tensor) -> torch.Tensor:
        """The same as one matrix product, for GPUs: a row of feature counts times the weights,
        with the shared rows already added to every bucket's. On a GPU this is several times
        faster than gathering rows, whose backward pass scatters with atomic additions."""
        F, P, FPB, B = self.arch.features, self.arch.piece_features, self.arch.features_per_bucket, self.arch.buckets
        counts = torch.zeros(idx.shape[0], F + 1, device=idx.device, dtype=torch.bfloat16)
        counts.scatter_add_(1, idx.long(), torch.ones(idx.shape, device=idx.device, dtype=torch.bfloat16))
        pieces = self.ft.weight[:P] + self.ft_shared.weight[:FPB].repeat(B, 1)
        # The padding column multiplies a zero row.
        weights = torch.cat([pieces, self.ft.weight[P:F], torch.zeros_like(pieces[:1])])
        return (counts @ weights.to(torch.bfloat16)).float()

    def forward(self, stm: torch.Tensor, nstm: torch.Tensor, bucket: torch.Tensor) -> torch.Tensor:
        L1, S = self.arch.l1, self.arch.stacks
        half = L1 // 2
        # Both sides' views in one pass.
        both = self.transform(torch.cat([stm, nstm]))
        us, them = both[: stm.shape[0]], both[stm.shape[0] :]
        rows = torch.arange(stm.shape[0], device=stm.device)
        psqt = (us[:, L1:] - them[:, L1:])[rows, bucket] / 2

        def activate(acc):
            x = (acc[:, :L1] + self.ft_bias).clamp(0.0, 1.0)
            return x[:, :half] * x[:, half:] * PAIR_FACTOR

        x = torch.cat([activate(us), activate(them)], dim=1)
        h2 = self.l2(x).view(-1, S, self.arch.l2)[rows, bucket].clamp(0.0, 1.0)
        h3 = self.l3(h2).view(-1, S, self.arch.l3)[rows, bucket].clamp(0.0, 1.0)
        out = self.l4(h3)[rows, bucket]
        return out + psqt

    def clip(self):
        """Keeps the hidden layers' weights, and the threat features' first-layer weights, inside
        what 8 bits can hold."""
        P, F, L1 = self.arch.piece_features, self.arch.features, self.arch.l1
        with torch.no_grad():
            self.l2.weight.clamp_(-L2_LIMIT, L2_LIMIT)
            for layer in (self.l3, self.l4):
                layer.weight.clamp_(-WEIGHT_LIMIT, WEIGHT_LIMIT)
            self.ft.weight[P:F, :L1].clamp_(-THREAT_LIMIT, THREAT_LIMIT)

    def merged_ft(self) -> torch.Tensor:
        """The feature transformer with the shared rows folded into every bucket's: the piece
        features' rows, then the threat features'."""
        F, P, FPB, B = self.arch.features, self.arch.piece_features, self.arch.features_per_bucket, self.arch.buckets
        w = self.ft.weight[:F].detach().float().cpu().clone()
        shared = self.ft_shared.weight[:FPB].detach().float().cpu()
        w[:P] += shared.repeat(B, 1)
        return w


def logits(output: torch.Tensor) -> torch.Tensor:
    return output * LOGIT_PER_OUTPUT


def quantize(model: Nnue, description: str, output_offsets: list[float] | None = None) -> bytes:
    """The bytes of a network file for the engine (`Network::from_bytes`). `output_offsets`, in
    logits for each layer stack, are taken off the output biases: what rounding adds to each
    stack's output on average (`verify.stack_offsets`)."""
    a = model.arch
    P, T, L1, L2, L3, S = a.piece_features, a.threat_features, a.l1, a.l2, a.l3, a.stacks
    ft = model.merged_ft()
    ft_weights = torch.round(ft[:, :L1] * FT_SCALE).clamp(-32767, 32767).to(torch.int16).numpy()
    ft_psqt = torch.round(ft[:, L1:] * OUT_SCALE).clamp(-(2**31) + 1, 2**31 - 1).to(torch.int64).numpy().astype(np.int32)
    ft_bias = torch.round(model.ft_bias.detach().float().cpu() * FT_SCALE).clamp(-32767, 32767).to(torch.int16).numpy()

    def w8(t, scale=WEIGHT_SCALE):
        return torch.round(t.detach().float().cpu() * scale).clamp(-127, 127).to(torch.int8).numpy()

    def b32(t, scale=OUT_SCALE, round_shift=0):
        # The hidden layers shift right after adding the bias; half of the divisor in the bias
        # makes that shift round to nearest instead of down.
        q = torch.round(t.detach().float().cpu() * scale).to(torch.int64) + round_shift
        return q.numpy().astype(np.int32)

    parts = [MAGIC, struct.pack("<7I", a.format_version, P, T, L1, L2, L3, S)]
    desc = description.encode("utf-8")
    parts.append(struct.pack("<I", len(desc)))
    parts.append(desc)
    parts.append(ft_bias.astype("<i2").tobytes())
    parts.append(ft_weights[:P].astype("<i2").tobytes())
    parts.append(ft_psqt[:P].astype("<i4").tobytes())
    threat_weights = torch.round(ft[P : P + T, :L1] * FT_SCALE).clamp(-127, 127).to(torch.int8).numpy()
    parts.append(threat_weights.tobytes())
    parts.append(ft_psqt[P : P + T].astype("<i4").tobytes())
    for s in range(S):
        l2_bias = b32(model.l2.bias[s * L2 : (s + 1) * L2], ACT_SCALE * L2_SCALE, L2_SCALE // 2)
        parts.append(l2_bias.astype("<i4").tobytes())
        parts.append(w8(model.l2.weight[s * L2 : (s + 1) * L2, :], L2_SCALE).tobytes())
        l3_bias = b32(model.l3.bias[s * L3 : (s + 1) * L3], OUT_SCALE, WEIGHT_SCALE // 2)
        parts.append(l3_bias.astype("<i4").tobytes())
        parts.append(w8(model.l3.weight[s * L3 : (s + 1) * L3, :]).tobytes())
        l4_bias = model.l4.bias[s : s + 1].detach().float().cpu()
        if output_offsets is not None:
            l4_bias = l4_bias - output_offsets[s] / LOGIT_PER_OUTPUT
        parts.append(b32(l4_bias).astype("<i4").tobytes())
        parts.append(w8(model.l4.weight[s, :]).tobytes())
    body = b"".join(parts)
    return body + struct.pack("<Q", checksum(body))


def checksum(body: bytes) -> int:
    """FNV-1a 64 of the file body, computed by the loader library exactly as the engine does."""
    return loader.fnv1a(body)
