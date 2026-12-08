"""JieqiZero's network in PyTorch: a transformer over the 90 points and one token for the position
as a whole, as engine/jieqizero/DESIGN.md (section 5) describes it.

Inputs are the batches of the encoder (engine/jieqizero/src/encode.rs): what stands on each point
now and before, attackers and flags, the inputs about the position, the odds of a dark piece, the
edges (who attacks, screens and blocks whom) and the legal moves. Outputs, for the legal moves in
the order given: a policy logit, and 7 action values (a revealed piece's move, then one for each
identity Advisor to Soldier a dark piece may turn out to have); for the position: win, draw and
loss, and the moves left. Training also reads the win-draw-loss logits, two short-term values,
and, given the opponent's next moves, its policy over them (KataGo's auxiliary target).

export.py writes the same computation as an ONNX graph for the engine, operation for operation."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

POINTS = 90
TOKENS = 91
GLOBALS = 48
EDGE_TYPES = 6
VALUES = 7
CUR_KINDS = 29
HIST_KINDS = 18
PAD = 90
EPS = 1e-5


@dataclass
class Config:
    """The shape of a network."""

    layers: int = 8
    width: int = 256
    heads: int = 8
    ffn: int = 0
    history: int = 3
    policy_dim: int = 64
    head_dim: int = 128
    readout_heads: int = 4
    # Smolgen (Leela Chess Zero): an attention bias each layer generates from the position itself:
    # the tokens compressed to `smolgen_compress` numbers each, a hidden layer of
    # `smolgen_hidden` for the whole board, `smolgen_gen` per head, and a projection shared by all
    # layers to a bias for every pair of tokens.
    smolgen: bool = False
    smolgen_compress: int = 16
    smolgen_hidden: int = 128
    smolgen_gen: int = 64
    # A head that predicts the opponent's next policy, in training only (KataGo).
    opponent_policy: bool = False

    def __post_init__(self):
        if not self.ffn:
            self.ffn = (8 * self.width // 3 + 63) // 64 * 64

    def name(self) -> str:
        return f"T{self.layers}-{self.width}"

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    """RMSNorm, computed in 32 bits whatever the precision around it."""

    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + EPS)
        return (y * self.weight.float()).to(x.dtype)


class Smolgen(nn.Module):
    """A layer's smolgen: the vector per head from which the shared projection makes its bias."""

    def __init__(self, c: Config):
        super().__init__()
        self.heads = c.heads
        self.compress = nn.Linear(c.width, c.smolgen_compress, bias=False)
        self.hidden = nn.Linear(TOKENS * c.smolgen_compress, c.smolgen_hidden)
        self.norm1 = nn.LayerNorm(c.smolgen_hidden)
        self.gen = nn.Linear(c.smolgen_hidden, c.heads * c.smolgen_gen)
        self.norm2 = nn.LayerNorm(c.smolgen_gen)

    def forward(self, x, project):
        b = x.shape[0]
        z = self.norm1(F.silu(self.hidden(self.compress(x).reshape(b, -1))))
        z = self.norm2(F.silu(self.gen(z).view(b, self.heads, -1)))
        return project(z).view(b, self.heads, TOKENS, TOKENS)


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        d = c.width
        self.heads = c.heads
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.up = nn.Linear(d, 2 * c.ffn, bias=False)
        self.down = nn.Linear(c.ffn, d, bias=False)
        self.edge = nn.Parameter(torch.zeros(2 * EDGE_TYPES, c.heads))
        self.pair = nn.Parameter(torch.zeros(c.heads, TOKENS, TOKENS))
        self.smolgen = Smolgen(c) if c.smolgen else None

    def forward(self, x, edges, project=None):
        b, t, d = x.shape
        h = self.heads
        bias = edge_bias(edges, self.edge.to(x.dtype), b, h) + self.pair.to(x.dtype)
        normed = self.norm1(x)
        if self.smolgen is not None:
            bias = bias + self.smolgen(normed, project).to(bias.dtype)
        q, k, v = self.qkv(normed).view(b, t, 3, h, d // h).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-1, -2)) * (d // h) ** -0.5 + bias
        # PyTorch's softmax accumulates in 32 bits whatever its input's precision.
        attended = torch.softmax(scores, -1) @ v
        x = x + self.out(attended.transpose(1, 2).reshape(b, t, d))
        up, gate = self.up(self.norm2(x)).chunk(2, -1)
        return x + self.down(F.silu(up) * gate)


class Edges:
    """The edges of a batch, ready to add each layer's weights for them: for every edge, its kind
    and its place in the matrix of pairs of tokens, both ways round. The edge that stands for none
    has a kind of its own, which weighs nothing."""

    def __init__(self, edges):
        index = edges.long()
        pairs = TOKENS * TOKENS
        self.kind = torch.div(index, pairs, rounding_mode="floor")
        place = index - self.kind * pairs
        row = torch.div(place, TOKENS, rounding_mode="floor")
        column = place - row * TOKENS
        self.forward = place
        self.backward = column * TOKENS + row
        self._onehot = {}

    def onehot(self, dtype):
        """The kind of every edge, one-hot: [B, E, kinds + 1]."""
        if dtype not in self._onehot:
            b, e = self.kind.shape
            onehot = torch.zeros(b, e, EDGE_TYPES + 1, device=self.kind.device, dtype=dtype)
            self._onehot[dtype] = onehot.scatter_(2, self.kind.unsqueeze(-1), 1.0)
        return self._onehot[dtype]


def edge_bias(edges: Edges, weights, b: int, h: int):
    """Σ over the edges of each layer's weight for its kind, at its pair of tokens, and the weight
    of the same kind turned around at the pair turned around: [B, H, 91, 91]. The same function as
    the dense form of the ONNX graph (an indicator per kind and pair, times the weights), without
    making the indicators."""
    zero = torch.zeros(1, h, dtype=weights.dtype, device=weights.device)
    kinds = edges.onehot(weights.dtype)
    forward = kinds @ torch.cat([weights[:EDGE_TYPES], zero])
    backward = kinds @ torch.cat([weights[EDGE_TYPES:], zero])
    bias = torch.zeros(b, h, TOKENS * TOKENS, dtype=forward.dtype, device=weights.device)
    e = edges.forward.shape[1]
    bias.scatter_add_(2, edges.forward.unsqueeze(1).expand(b, h, e), forward.transpose(1, 2))
    bias.scatter_add_(2, edges.backward.unsqueeze(1).expand(b, h, e), backward.transpose(1, 2))
    return bias.view(b, h, TOKENS, TOKENS)


def gather_tokens(x, index):
    """x[b, index[b, m]] for every b and m: [B, M, D] from [B, T, D] and [B, M]."""
    return torch.gather(x, 1, index.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


class Net(nn.Module):
    """The network."""

    def __init__(self, c: Config):
        super().__init__()
        self.config = c
        d = c.width
        self.point = nn.Parameter(torch.zeros(POINTS, d))
        # What stands on a point now and before, its attackers and its flags: one row each of one
        # table, read as a product with one-hot inputs, whose gradient is fast where a lookup's is
        # not (on ROCm). The engine's graph reads the same rows with lookups.
        self.kinds = CUR_KINDS + HIST_KINDS * c.history + 16 + 64
        self.embed = nn.Linear(self.kinds, d, bias=False)
        self.mix = nn.Parameter(torch.zeros(2, 6, d))
        self.glob_points = nn.Linear(GLOBALS, d)
        self.glob_in = nn.Linear(GLOBALS, d)
        self.glob_hidden = nn.Linear(d, d)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        # Smolgen's projection from a head's vector to a bias for every pair of tokens, shared by
        # all layers.
        self.smolgen_project = (
            nn.Linear(c.smolgen_gen, TOKENS * TOKENS, bias=False) if c.smolgen else None)
        self.norm = RMSNorm(d)
        # Policy: from and to projections, and a bias for each pair of points.
        self.policy_from = nn.Linear(d, c.policy_dim, bias=False)
        self.policy_to = nn.Linear(d, c.policy_dim, bias=False)
        self.policy_pair = nn.Parameter(torch.zeros(TOKENS * TOKENS))
        # Action values: each move a query that reads every token.
        r = c.head_dim
        self.read_from = nn.Linear(d, r, bias=False)
        self.read_to = nn.Linear(d, r, bias=False)
        self.read_global = nn.Linear(d, r)
        self.read_query = nn.Linear(r, r, bias=False)
        self.read_key = nn.Linear(d, r, bias=False)
        self.read_value = nn.Linear(d, r, bias=False)
        self.read_out = nn.Linear(r, r, bias=False)
        self.read_final = nn.Linear(r, VALUES)
        # The position: win-draw-loss, moves left, short-term values.
        self.wdl_hidden = nn.Linear(2 * d, r)
        self.wdl_out = nn.Linear(r, 3)
        self.left_hidden = nn.Linear(2 * d, r)
        self.left_out = nn.Linear(r, 1)
        self.short_hidden = nn.Linear(2 * d, r)
        self.short_out = nn.Linear(r, 2)
        # The opponent's next policy, as the policy's: from and to projections, and pair biases.
        if c.opponent_policy:
            self.opp_from = nn.Linear(d, c.policy_dim, bias=False)
            self.opp_to = nn.Linear(d, c.policy_dim, bias=False)
            self.opp_pair = nn.Parameter(torch.zeros(TOKENS * TOKENS))
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.embed.weight, std=0.02)
        for block in self.blocks:
            nn.init.zeros_(block.out.weight)
            nn.init.zeros_(block.down.weight)
        for m in (self.read_final, self.wdl_out, self.left_out, self.short_out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        # Smolgen's biases start at nothing, and grow as they prove useful.
        if self.smolgen_project is not None:
            nn.init.zeros_(self.smolgen_project.weight)
        nn.init.normal_(self.point, std=0.02)

    def forward(self, cur, hist, feat, glob, mix, edges, mfrom, mto, opp_from=None, opp_to=None):
        c = self.config
        b = cur.shape[0]
        # The residual stream is kept in the parameters' precision: 32 bits in training, under
        # autocast; 16 in self-play.
        dtype = self.point.dtype
        cur, feat, mfrom, mto = cur.long(), feat.long(), mfrom.long(), mto.long()
        hist = hist[:, :, : c.history].long()
        glob = glob.to(dtype)

        offsets = CUR_KINDS + torch.arange(c.history, device=cur.device) * HIST_KINDS
        index = torch.cat([
            cur.unsqueeze(-1),
            hist + offsets,
            feat[..., :1] + CUR_KINDS + HIST_KINDS * c.history,
            feat[..., 1:] + CUR_KINDS + HIST_KINDS * c.history + 16,
        ], -1)
        onehot = torch.zeros(b, POINTS, self.kinds, device=cur.device, dtype=self.embed.weight.dtype)
        onehot.scatter_(2, index, 1.0)
        x = self.point.unsqueeze(0) + self.embed(onehot)
        mixed = torch.einsum("bsk,skd->bsd", mix.to(dtype).view(b, 2, 6), self.mix)
        own = (cur == 15).unsqueeze(-1).to(dtype)
        opposing = (cur == 16).unsqueeze(-1).to(dtype)
        x = x + own * mixed[:, 0:1] + opposing * mixed[:, 1:2]
        x = x + self.glob_points(glob).unsqueeze(1)
        g = self.glob_hidden(F.silu(self.glob_in(glob)))
        x = torch.cat([x, g.unsqueeze(1)], 1).to(dtype)

        # Who attacks, screens and blocks whom, for each layer to weigh per head.
        relations = Edges(edges)
        for block in self.blocks:
            x = block(x, relations, self.smolgen_project)
        x = self.norm(x)

        # Policy.
        pf = gather_tokens(self.policy_from(x), mfrom)
        pt = gather_tokens(self.policy_to(x), mto)
        pair = self.policy_pair.unsqueeze(0).expand(b, -1).gather(1, mfrom * TOKENS + mto)
        policy = (pf * pt).sum(-1) * (c.policy_dim ** -0.5) + pair

        # Action values.
        rh = c.readout_heads
        q0 = F.silu(gather_tokens(self.read_from(x), mfrom) + gather_tokens(self.read_to(x), mto)
                    + self.read_global(x[:, PAD]).unsqueeze(1))
        m = q0.shape[1]
        rd = c.head_dim // rh
        q = self.read_query(q0).view(b, m, rh, rd).transpose(1, 2)
        k = self.read_key(x).view(b, TOKENS, rh, rd).transpose(1, 2)
        v = self.read_value(x).view(b, TOKENS, rh, rd).transpose(1, 2)
        att = torch.softmax((q @ k.transpose(-1, -2)) * rd ** -0.5, -1)
        read = (att @ v).transpose(1, 2).reshape(b, m, c.head_dim)
        values = torch.sigmoid(self.read_final(F.silu(q0 + self.read_out(read))).float())

        # The position.
        features = torch.cat([x[:, PAD], x[:, :POINTS].mean(1)], -1)
        wdl_logits = self.wdl_out(F.silu(self.wdl_hidden(features))).float()
        # A softmax over three by hand: ROCm's kernel for so short a row is very slow.
        wdl = torch.exp(wdl_logits - wdl_logits.amax(-1, keepdim=True))
        wdl = wdl / wdl.sum(-1, keepdim=True)
        moves_left = 20.0 * F.softplus(self.left_out(F.silu(self.left_hidden(features))).float()).squeeze(-1)
        short = torch.sigmoid(self.short_out(F.silu(self.short_hidden(features))).float())
        out = {
            "policy": policy.float(),
            "values": values,
            "wdl_logits": wdl_logits,
            "wdl": wdl,
            "moves_left": moves_left,
            "short": short,
        }
        # The opponent's next policy, over its moves as the side to move sees the board.
        if c.opponent_policy and opp_from is not None:
            opp_from, opp_to = opp_from.long(), opp_to.long()
            of = gather_tokens(self.opp_from(x), opp_from)
            ot = gather_tokens(self.opp_to(x), opp_to)
            pair = self.opp_pair.unsqueeze(0).expand(b, -1).gather(1, opp_from * TOKENS + opp_to)
            out["opp_policy"] = ((of * ot).sum(-1) * (c.policy_dim ** -0.5) + pair).float()
        return out


def parameter_count(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


def inference_copy(net: Net, dtype=torch.float16) -> Net:
    """A copy of the network for evaluation in self-play: same weights, in `dtype`, the norms'
    weights kept in 32 bits."""
    copy = Net(net.config).to(next(net.parameters()).device)
    copy.load_state_dict(net.state_dict())
    copy = copy.to(dtype).eval()
    for module in copy.modules():
        if isinstance(module, RMSNorm):
            module.weight.data = module.weight.data.float()
    return copy


def inputs_to(device, batch: dict, dtype=None) -> dict:
    """A trimmed batch (native.trimmed) as tensors on `device`."""
    out = {}
    for name, array in batch.items():
        tensor = torch.from_numpy(array)
        out[name] = tensor.to(device, non_blocking=True)
    return out


def flops(c: Config) -> float:
    """Rough multiply-adds ×2 per position, for throughput estimates."""
    d = c.width
    per_token = c.layers * (2 * (3 * d * d + d * d) + 2 * 3 * d * c.ffn)
    attention = c.layers * 2 * 2 * TOKENS * TOKENS * d
    smolgen = 0
    if c.smolgen:
        smolgen = c.layers * 2 * (TOKENS * d * c.smolgen_compress
                                  + TOKENS * c.smolgen_compress * c.smolgen_hidden
                                  + c.smolgen_hidden * c.heads * c.smolgen_gen
                                  + c.heads * c.smolgen_gen * TOKENS * TOKENS)
    return (TOKENS * per_token + attention + smolgen
            + 2 * TOKENS * TOKENS * 2 * EDGE_TYPES * c.heads * c.layers)


def describe(c: Config) -> str:
    return f"{c.name()} ({c.layers} blocks × {c.width}, {c.heads} heads, history {c.history})"

