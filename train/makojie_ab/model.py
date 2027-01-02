"""The network in floating point, as the engine computes it in integers.

`engine/makojie-ab/src/nnue/mod.rs` and `layers.rs` beside it are the reference: every layer here
matches one there, with the integer scales noted. The output is the logit of the expected score
of the side to move, divided by four; the engine turns it into its score scale (400 per logit).
"""

from __future__ import annotations

import struct
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import loader
from .loader import Arch

# The engine's integer scales.
FT_SCALE = 255  # feature transformer: weights, bias and sums (1.0 = 255)
ACT_SCALE = 127  # the pairwise products and the hidden layers' outputs (1.0 = 127)
L2_SCALE = 128  # first hidden layer's weights
WEIGHT_SCALE = 64  # the other hidden layers' weights
OUT_SCALE = 127 * 64  # the output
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
        L1, S, half = arch.l1, arch.stacks, arch.l1 // 2
        # One row for each piece feature. The second table is shared by all General buckets and
        # folded into them on export, so that what one bucket learns helps the others.
        self.pieces = nn.Parameter(torch.zeros(arch.piece_features, L1).normal_(0.0, 0.02))
        self.pieces_shared = nn.Parameter(torch.zeros(arch.features_per_bucket, L1))
        # One row for each threat feature, which add to the first half of the sums only. Here the
        # second table is shared by the features of a group, alike but for where the attacker is.
        self.threats = nn.Parameter(torch.zeros(arch.threat_features, half))
        self.threats_shared = nn.Parameter(torch.zeros(arch.threat_groups, half))
        self.register_buffer("group", torch.from_numpy(loader.threat_groups()), persistent=False)
        self.bias = nn.Parameter(torch.full((L1,), 0.25))
        self.l2 = nn.Linear(L1, arch.l2 * S)
        self.l3 = nn.Linear(arch.l2, arch.l3 * S)
        self.l4 = nn.Linear(arch.l3, S)
        with torch.no_grad():
            for layer in (self.l2, self.l3, self.l4):
                nn.init.uniform_(layer.weight, -0.5 / layer.in_features**0.5, 0.5 / layer.in_features**0.5)
                nn.init.zeros_(layer.bias)
            self.l2.bias.fill_(0.05)
            self.l3.bias.fill_(0.05)

    def forward(self, pieces, piece_starts, threats, threat_starts, stack) -> torch.Tensor:
        """The outputs for a batch as the loader makes it (`loader.Batch.inputs`)."""
        a, n = self.arch, len(stack)
        half, rows = a.l1 // 2, torch.arange(n, device=stack.device)

        def total(features, weights, starts):
            return F.embedding_bag(features, weights, starts, mode="sum")

        # Both sides' views in one pass.
        sums = total(pieces, self.piece_rows(), piece_starts)
        attacks = total(threats, self.threats, threat_starts)
        attacks = attacks + total(self.group[threats], self.threats_shared, threat_starts)
        first = sums[:, :half] + attacks + self.bias[:half]
        second = sums[:, half:] + self.bias[half:]
        x = first.clamp(0.0, 1.0) * second.clamp(0.0, 1.0) * PAIR_FACTOR
        h2 = self.l2(torch.cat([x[:n], x[n:]], dim=1)).view(-1, a.stacks, a.l2)[rows, stack].clamp(0.0, 1.0)
        h3 = self.l3(h2).view(-1, a.stacks, a.l3)[rows, stack].clamp(0.0, 1.0)
        return self.l4(h3)[rows, stack]

    @torch.no_grad()
    def clip(self):
        """Keeps the hidden layers' weights, and those of the threat features, inside what 8 bits
        can hold."""
        self.l2.weight.clamp_(-L2_LIMIT, L2_LIMIT)
        for layer in (self.l3, self.l4):
            layer.weight.clamp_(-WEIGHT_LIMIT, WEIGHT_LIMIT)
        for table in (self.threats, self.threats_shared):
            table.clamp_(-THREAT_LIMIT, THREAT_LIMIT)

    def piece_rows(self) -> torch.Tensor:
        """The piece features' rows with the shared ones folded into every bucket's."""
        return self.pieces + self.pieces_shared.repeat(self.arch.piece_features // self.arch.features_per_bucket, 1)

    def threat_rows(self) -> torch.Tensor:
        """The threat features' rows with the shared ones folded in."""
        return self.threats + self.threats_shared[self.group]


def logits(output: torch.Tensor) -> torch.Tensor:
    return output * LOGIT_PER_OUTPUT


def quantize(model: Nnue, description: str, output_offsets: list[float] | None = None) -> bytes:
    """The bytes of a network file for the engine (`Network::from_bytes`). `output_offsets`, in
    logits for each layer stack, are taken off the output biases: what rounding adds to each
    stack's output on average (`verify.stack_offsets`)."""
    a = model.arch
    L1, L2, L3, S = a.l1, a.l2, a.l3, a.stacks

    def integers(t, scale, most, dtype, shift=0):
        t = torch.round(t.detach().float().cpu() * scale).to(torch.int64) + shift
        return t.clamp(-most, most).numpy().astype(dtype).tobytes()

    def i8(t, scale):
        return integers(t, scale, 127, "i1")

    def i16(t, scale):
        return integers(t, scale, 2**15 - 1, "<i2")

    def i32(t, scale, shift=0):
        # The hidden layers shift right after adding the bias; half of the divisor in the bias
        # makes that shift round to nearest instead of down.
        return integers(t, scale, 2**31 - 1, "<i4", shift)

    text = description.encode("utf-8")
    parts = [
        MAGIC,
        struct.pack("<7I", a.format_version, a.piece_features, a.threat_features, L1, L2, L3, S),
        struct.pack("<I", len(text)),
        text,
        i16(model.bias, FT_SCALE),
        i16(model.piece_rows(), FT_SCALE),
        i8(model.threat_rows(), FT_SCALE),
    ]
    for s in range(S):
        l2, l3 = slice(s * L2, (s + 1) * L2), slice(s * L3, (s + 1) * L3)
        offset = output_offsets[s] / LOGIT_PER_OUTPUT if output_offsets else 0.0
        parts += [
            i32(model.l2.bias[l2], ACT_SCALE * L2_SCALE, L2_SCALE // 2),
            i8(model.l2.weight[l2], L2_SCALE),
            i32(model.l3.bias[l3], OUT_SCALE, WEIGHT_SCALE // 2),
            i8(model.l3.weight[l3], WEIGHT_SCALE),
            i32(model.l4.bias[s : s + 1] - offset, OUT_SCALE),
            i8(model.l4.weight[s], WEIGHT_SCALE),
        ]
    body = b"".join(parts)
    return body + struct.pack("<Q", loader.fnv1a(body))


def net_format(path: Path) -> int | None:
    """The format version a network file states, or None if it cannot be read."""
    try:
        with open(path, "rb") as file:
            head = file.read(8)
    except OSError:
        return None
    return int.from_bytes(head[4:], "little") if len(head) == 8 and head.startswith(MAGIC) else None
