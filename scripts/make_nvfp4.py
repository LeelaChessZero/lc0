#!/usr/bin/env python3
#
# This file is part of Leela Chess Zero.
# Copyright (C) 2027 The LCZero Authors
#
# Leela Chess is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# Leela Chess is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.
"""Rounds the weights of a BT6 network to 4 bits, for the option nvfp4_file of the
cuda backend (src/neural/backends/cuda/INT8.md).

    python scripts/make_nvfp4.py <network.pb.gz> <output.nvfp4> <training data ...>

Training data: files of lc0 in format V6, as https://storage.lczero.org/files/training_data
has them, .tar or single .gz. Only the positions are used. Needs PyTorch with CUDA and numpy
(tried: 2.16 and 2.6), 24 GB of card memory and about five minutes.

1. The network evaluates some thousand positions. For each of the large products
   y = W x of its blocks this gives the covariance C of x, and G, that of the gradients
   of the outputs (policy and value) at y.
2. The error dW of the rounded weights costs about tr(G dW C dW^T). So they are rounded
   one after the other, and those to come make up for the error so far (GPTQ, arXiv
   2210.17323, here with feedback between the outputs, too).
3. Rounding makes values smaller on average. A factor for each output makes up for that."""
import argparse
import gzip
import math
import os
import random
import re
import struct
import tarfile
import time

import numpy as np
import torch
import torch.nn.functional as F

D = 1024  # Channels.
H = 32  # Heads.
# The large products of a block in the order of the file, each with its number of
# matrices of 1024 outputs: Q, K, V and gate; the attention's output; the values and
# gates of the feed-forward network; its output.
PRODUCTS = {"heads": 4, "attention_out": 1, "gated": 2, "gated_out": 1}
POLICY_BLEND = {"grill": 0.4315, "optimistic_st": 0.5685}  # As the backend does it.
POLICY_TEMPERATURE = 1.359  # About that of the search.
VALUE_WEIGHT = 2.0  # Of the value's gradients against the policy's.


def read_schema(path):
    """Messages of a .proto file: {name: {number: (field, type, is repeated)}}."""
    messages, scope = {}, []
    for line in open(path, encoding="utf-8"):
        line = line.split("//")[0].strip()
        if m := re.match(r"(message|enum|oneof)\s+(\w+)\s*\{", line):
            scope.append(m[2] if m[1] == "message" else "")
            messages.setdefault(".".join(scope), {})
        elif line.startswith("}"):
            scope.pop()
        elif m := re.match(r"(optional|repeated|required)\s+([\w.]+)\s+(\w+)\s*=\s*(\d+)", line):
            messages[".".join(scope)][int(m[4])] = (m[3], m[2], m[1] == "repeated")
    return messages


class NetworkFile:
    """The numbers and the tensors of a network by the names of their fields, for example
    weights.encoder.3.mha.q_w."""

    def __init__(self, path):
        proto = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "proto")
        self.schema = read_schema(os.path.join(proto, "net.proto"))
        with open(path, "rb") as file:
            packed = file.read(2) == b"\x1f\x8b"
        with (gzip.open if packed else open)(path, "rb") as file:
            self.raw = file.read()
        self.numbers = {}
        self.read("Net", 0, len(self.raw), "")

    def varint(self, at):
        value = shift = 0
        while True:
            byte = self.raw[at]
            at += 1
            value |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                return value, at

    def fields(self, at, end):
        while at < end:
            key, at = self.varint(at)
            kind, size = key & 7, 0
            if kind == 0:
                value, at = self.varint(at)
            elif kind == 2:
                size, at = self.varint(at)
                value = (at, at + size)
            else:
                size = 4 if kind == 5 else 8
                value = struct.unpack_from("<f" if kind == 5 else "<d", self.raw, at)[0]
            at += size
            yield key >> 3, value

    def read(self, message, at, end, path):
        count = {}
        for number, value in self.fields(at, end):
            if number not in self.schema[message]:
                continue  # A field that only the training needs.
            name, kind, repeated = self.schema[message][number]
            name = path + name
            if repeated:
                name += f".{count.get(number, 0)}"
                count[number] = count.get(number, 0) + 1
            scope = message.split(".")
            inner = next((t for i in range(len(scope), -1, -1)
                          if (t := ".".join(scope[:i] + [kind])) in self.schema), None)
            if not isinstance(value, tuple):
                self.numbers[name] = value
            elif inner:
                self.read(inner, *value, name + ".")
            else:
                self.numbers[name] = self.raw[slice(*value)]

    def tensor(self, name, *shape):
        name = "weights." + name
        if self.numbers[name + ".encoding"] != 4:
            raise ValueError(f"{name} is not stored as FLOAT32.")
        data = np.frombuffer(self.numbers[name + ".params"], "<f4")
        if REVERSED.search(name):
            dims = [self.numbers[f"{name}.dims.{i}"] for i in range(4)
                    if f"{name}.dims.{i}" in self.numbers]
            data = data.reshape(dims[::-1]).transpose()
        return torch.from_numpy(data.copy()).reshape(shape or (-1,)).cuda()


# These tensors are stored with their axes in the other order.
REVERSED = re.compile(r"\.(attack_w|attack_gate_[qk]|pair_att_w|edge_[emg]_w|p_in|t_off|o_e|"
                      r"tri_v|tri_eg|tri_o|ffn_in|ffn_rev|ffn_out)$")


def read_games(paths):
    for path in paths:
        with open(path, "rb") as file:
            if not path.endswith(".tar"):
                yield gzip.decompress(file.read())
                continue
            tar = tarfile.open(fileobj=file)
            for member in tar:
                if member.name.endswith(".gz"):
                    yield gzip.decompress(tar.extractfile(member).read())


def read_positions(paths, count, input_format):
    """Planes as bits [count, 112, 64], the halfmove clock [count], and which of the 1858
    moves are legal [count, 1858]. Two positions of a game at most."""
    record = np.dtype([("version", "<u4"), ("input_format", "<u4"), ("policy", "<f4", 1858),
                       ("planes", "u1", (104, 8)), ("castling", "u1", 4), ("black", "u1"),
                       ("rule50", "u1"), ("rest", "V78")])
    assert record.itemsize == 8356
    rng, found = random.Random(1), []
    for data in read_games(paths):
        game = np.frombuffer(data[:len(data) // 8356 * 8356], record)
        if len(game) < 2 or game["version"][0] != 6 or game["input_format"][0] != input_format:
            continue
        found.extend(game[i] for i in rng.sample(range(len(game)), 2))
        if len(found) >= count:
            break
    if len(found) < count:
        raise ValueError(f"Only {len(found)} positions in format V6 with the network's input.")
    rows = np.array(found[:count], record)
    bits = np.zeros((count, 112, 64), bool)
    # The bits of each byte are stored in the other order, which suits unpackbits().
    bits[:, :104] = np.unpackbits(rows["planes"], axis=2).reshape(count, 104, 64)
    bits[:, 104:108] = rows["castling"][:, :, None] != 0
    bits[:, 108] = rows["black"][:, None] != 0
    bits[:, 111] = True
    return (torch.from_numpy(bits).cuda(), torch.from_numpy(rows["rule50"].astype("f4")).cuda(),
            torch.from_numpy(rows["policy"] >= 0).cuda())


def rms_norm(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class AttackGraph:
    """The 34 relations between two squares (see proto/net.proto): who attacks what now and
    in the position before, x-rays, pins and the kings' surroundings."""

    def __init__(self):
        steps = [(1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)]
        self.opposite = [3, 2, 1, 0, 5, 4, 7, 6]
        self.is_slider = torch.tensor([0, 0, 1, 1, 1, 0]).bool()[:, None].cuda()
        ray = torch.full((64, 8, 7), 64)  # Square 64 is off the board.
        place = torch.full((64, 64), 56)  # Where a square is on the rays of another.
        s = torch.arange(64)
        dy, dx = s // 8 - s[:, None] // 8, s % 8 - s[:, None] % 8
        for s in range(64):
            for d, (y, x) in enumerate(steps):
                for k in range(1, 8):
                    rank, file = s // 8 + k * y, s % 8 + k * x
                    if 0 <= rank < 8 and 0 <= file < 8:
                        ray[s, d, k - 1] = rank * 8 + file
                        place[s, rank * 8 + file] = d * 7 + k - 1
        far, side = torch.maximum(dy.abs(), dx.abs()), dx.abs() == 1
        for name, squares in dict(
                ray=ray, place=place, is_square=ray < 64, diagonal=place < 28,
                straight=(place >= 28) & (place < 56), knight=dy.abs() * dx.abs() == 2,
                king=far == 1, ring=far == 2, up=side & (dy == 1), down=side & (dy == -1)).items():
            setattr(self, name, squares.cuda())

    def on_rays(self, squares):  # [N, 64] -> [N, 64, 8, 7]
        return F.pad(squares, (0, 1))[:, self.ray]

    def pairs(self, rays):  # [N, 64, 8, 7] -> [N, 64, 64]
        return F.pad(rays.flatten(2), (0, 1)).gather(2, self.place.expand(len(rays), 64, 64))

    def look(self, occupied):
        """What a slider sees, what is behind the first piece, and that piece."""
        here = self.on_rays(occupied)
        before = here.int().cumsum(3) - here.int()
        return ((before == 0) & self.is_square, (before == 1) & self.is_square,
                here & (before == 0))

    def attacks(self, pieces, pawn, seen):  # pieces [N, 6, 64]
        p, n, b, r, q, k = pieces.unsqueeze(3).unbind(1)
        return ((p & pawn) | (n & self.knight) | (k & self.king)
                | ((b | q) & self.diagonal & seen) | ((r | q) & self.straight & seen))

    def __call__(self, bits):
        us, them, old_us, old_them = bits[:, :6], bits[:, 6:12], bits[:, 13:19], bits[:, 19:25]
        ours, theirs = us.any(1), them.any(1)
        occupied = ours | theirs
        seen, behind, first = self.look(occupied)
        seen, behind = self.pairs(seen), self.pairs(behind)
        a, b = self.attacks(us, self.up, seen), self.attacks(them, self.down, seen)
        out = [a, b, a & ours[:, None], b & theirs[:, None]]
        for side in (us, them):
            out.append(self.attacks(side & self.is_slider, self.up, behind))
        for side in (us, them):  # Pieces between a slider and what it would attack.
            slider = torch.cat([self.on_rays(side[:, 2] | side[:, 4])[:, :, :4],
                                self.on_rays(side[:, 3] | side[:, 4])[:, :, 4:]], 2)
            pinned = (first & slider).any(3)[:, :, self.opposite]
            out.append(self.pairs(first & pinned[..., None] & occupied[:, :, None, None]))
        for ring in (self.king, self.ring):  # Who attacks squares around a king.
            for king, attack in ((them[:, 5], a), (us[:, 5], b)):
                near = (king[:, :, None] & ring).any(1)
                out.append((attack & near[:, None]).any(2)[:, :, None] & king[:, None])
        out.append(occupied[:, :, None] & self.king & (us[:, 5] | them[:, 5])[:, None])
        seen = self.pairs(self.look(old_us.any(1) | old_them.any(1))[0])
        c, d = self.attacks(old_us, self.up, seen), self.attacks(old_them, self.down, seen)
        out += [a & ~c, b & ~d, c & ~a, d & ~b]
        graph = torch.stack(out, 3)
        return torch.cat([graph, graph.transpose(1, 2)], 3).float()  # [N, 64, 64, 34]


def policy_index():
    """Where the 1858 moves are in 64 x 64 logits and 8 x 8 x 3 for the promotions."""
    moves = []
    for i in range(64):
        for j in range(64):
            dy, dx = abs(j // 8 - i // 8), abs(j % 8 - i % 8)
            if i != j and (dy * dx in (0, 2) or dy == dx) and (dy * dx != 2 or dy + dx == 3):
                moves.append(i * 64 + j)
    moves += [4096 + i * 24 + j for i in range(8) for j in range(24) if abs(j // 3 - i) < 2]
    assert len(moves) == 1858
    return torch.tensor(moves).cuda()


class Product:
    """y = x @ weight^T + bias. Remembers x and y, and so the gradient at y."""

    def __init__(self, weight, bias):
        self.weight, self.bias = weight, bias

    def __call__(self, x):
        self.x = x.detach()
        self.y = F.linear(x, self.weight, self.bias).requires_grad_()
        self.y.retain_grad()
        return self.y


class Network:
    def __init__(self, path):
        self.file = file = NetworkFile(path)
        get, body = file.tensor, "format.network_format.attention_body."
        number = {k[len(body):]: v for k, v in file.numbers.items() if k.startswith(body)}
        if number.get("d_model") != D or number.get("heads") != H:
            raise ValueError("This is not a BT6 network with 1024 channels and 32 heads.")
        if number.get("residual_alpha", 1.0) != 1.0:
            raise ValueError("The residual stream has a factor.")
        self.input_format = file.numbers["format.network_format.input"]
        self.eps, self.alpha = number["norm_epsilon"], number["embedding_ffn_alpha"]
        self.edge_gate, self.output_gate = number["edge_gate_scale"], number["output_gate_scale"]
        after = [v for k, v in number.items() if k.startswith("edge_update_after")]
        self.blocks = []
        for i in range(number["num_blocks"]):
            m, f = f"encoder.{i}.mha.", f"encoder.{i}.ffn."

            def behind_norm(norm, weights, bias):  # Takes the norm's factors and offsets, too.
                norm = f"encoder.{i}.{norm}_"
                w = torch.cat([get(n, D, D) for n in weights])
                return Product(w * get(norm + "gammas"), bias + w @ get(norm + "betas"))

            inputs = [m + n for n in ("q_", "k_", "v_", "output_gate_")]
            b = {
                "heads": behind_norm("ln1", [n + "w" for n in inputs],
                                     torch.cat([get(n + "b") for n in inputs])),
                "attention_out": Product(get(m + "dense_w", D, D), get(m + "dense_b")),
                "gated": behind_norm("ln2", [f + "dense1_w", f + "dense_gate_w"],
                                     F.pad(get(f + "dense1_b"), (0, D))),
                "gated_out": Product(get(f + "dense2_w", D, D), get(f + "dense2_b")),
                "attack": get(m + "attack_w", H, 34), "gate_q": get(m + "attack_gate_q", H, 34, 32),
                "gate_k": get(m + "attack_gate_k", H, 34, 32), "pair": get(m + "pair_att_w", H, 16),
                "update": after.index(i) if i in after else None,
            }
            b.update({n: get(m + n, H, 16) for n in ("edge_e_w", "edge_m_w", "edge_g_w")})
            b.update({n: get(m + n) for n in ("edge_g_b", "edge_t_edge", "edge_t_node")})
            self.blocks.append(b)
        shapes = dict(o_e=(H, 16), tri_v=(16, 32), tri_o=(32, 16), tri_eg=(16, 16), tri_eg_b=(),
                      ffn_in=(16, 64), ffn_in_b=(), ffn_rev=(16, 64), ffn_out=(64, 16))
        self.updates = [{n: get(f"edge_stream.update.{i}.{n}", *shape)
                         for n, shape in shapes.items()} for i in range(len(after))]
        self.graph, self.policy_index = AttackGraph(), policy_index()
        rank, file_ = torch.arange(64).cuda() // 8, torch.arange(64).cuda() % 8
        self.offset = (rank[:, None] - rank + 7) * 15 + file_[:, None] - file_ + 7

    def norm(self, x, name, eps):
        get = self.file.tensor
        return F.layer_norm(x, (D,), get(name + "gammas"), get(name + "betas"), eps)

    def embed(self, bits, rule50):
        get = self.file.tensor
        planes = bits.transpose(1, 2).float()
        planes[:, :, 109] = rule50[:, None]
        board = F.linear(planes[:, :, :12].flatten(1), get("ip_emb_preproc_w", 32768, 768),
                         get("ip_emb_preproc_b")).view(-1, 64, 512)
        planes = torch.cat([planes, board], 2)
        x = F.mish(F.linear(planes, get("ip_emb_w", D, 624), get("ip_emb_b")))
        x = self.norm(x, "ip_emb_ln_", 1e-3)
        x = x * get("ip_mult_gate", D, 64).t().clamp_min(0) + get("ip_add_gate", D, 64).t()
        y = F.linear(x, get("ip_emb_ffn.dense1_w", 2048, D), get("ip_emb_ffn.dense1_b"))
        y = y * torch.sigmoid(F.linear(x, get("ip_emb_ffn.dense_gate_w", 2048, D)))
        self.embedding_inputs = x.mean((0, 1)), y.mean((0, 1))
        y = F.linear(y, get("ip_emb_ffn.dense2_w", D, 2048), get("ip_emb_ffn.dense2_b"))
        return self.norm(x + self.alpha * y, "ip_emb_ffn_ln_", 1e-3)

    def pairs(self, graph, name):
        return rms_norm(graph @ self.file.tensor(name + "p_in", 34, 16)
                        + self.file.tensor(name + "t_off", 225, 16)[self.offset])

    def update_edges(self, e, u):
        n = rms_norm(e)
        v_in, v_out = (n @ u["tri_v"]).unflatten(3, (2, 4, 4)).unbind(3)
        in_, in_gate, out, out_gate = (n @ u["tri_eg"] + u["tri_eg_b"]).chunk(4, 3)
        in_ = torch.softmax(in_, 2) * torch.sigmoid(in_gate)
        out = torch.softmax(out, 1) * torch.sigmoid(out_gate)
        x = torch.einsum("nikh,nkjhc->nijhc", in_, v_in)
        y = torch.einsum("nkih,njkhc->nijhc", out, v_out)
        e = e + torch.cat([x, y], 3).flatten(3) @ u["tri_o"]
        n = rms_norm(e)
        hidden = n @ u["ffn_in"] + u["ffn_in_b"] + n.transpose(1, 2) @ u["ffn_rev"]
        return rms_norm(e + F.relu(hidden) @ u["ffn_out"])

    def attention(self, b, q, k, v, graph, pair, e):
        q, k, v = (t.unflatten(2, (H, 32)).transpose(1, 2) for t in (q, k, v))
        logits = (q @ k.transpose(2, 3)).permute(0, 2, 3, 1) / math.sqrt(32) + pair @ b["pair"].t()
        by_q = b["attack"].t() + torch.einsum("nhid,hcd->nich", q, b["gate_q"])
        by_k = torch.einsum("nhjd,hcd->njch", k, b["gate_k"])
        logits = logits + graph @ by_q + (graph.transpose(1, 2) @ by_k).transpose(1, 2)
        logits = b["edge_t_node"] * logits + b["edge_t_edge"] * (e @ b["edge_e_w"].t())
        logits = logits * (1 + e @ b["edge_m_w"].t())
        gate = self.edge_gate * torch.sigmoid(e @ b["edge_g_w"].t() + b["edge_g_b"])
        weights = torch.softmax(logits, 2) * gate
        return (weights.permute(0, 3, 1, 2) @ v).transpose(1, 2).flatten(2), logits

    def __call__(self, bits, rule50):
        """Logits of the policy and of win, draw and loss."""
        graph = self.graph(bits)
        r = self.embed(bits, rule50)
        pair, e = self.pairs(graph, "pair_stream."), self.pairs(graph, "edge_stream.")
        self.rows = []  # Mean and standard deviation of r before the blocks' norms.

        def norm(r):
            s = (r.detach().var(-1, unbiased=False) + self.eps).sqrt()
            self.rows.append((r.detach().mean(-1), s))
            return F.layer_norm(r, (D,), eps=self.eps)

        for b in self.blocks:
            q, k, v, gate = b["heads"](norm(r)).chunk(4, 2)
            y, logits = self.attention(b, q, k, v, graph, pair, e)
            r = r + b["attention_out"](y * self.output_gate * torch.sigmoid(gate))
            if b["update"] is not None:
                u = self.updates[b["update"]]
                e = self.update_edges(e + logits @ u["o_e"], u)
            x, gate = b["gated"](norm(r)).chunk(2, 2)
            r = r + b["gated_out"](x * torch.sigmoid(gate))
        r = self.norm(r, "encoder_final_norm.", self.eps)
        return self.policy(r, pair), self.value(r)

    def policy(self, r, pair):
        get, numbers = self.file.tensor, self.file.numbers
        x = F.mish(F.linear(r, get("policy_heads.ip_pol_w", 512, D), get("policy_heads.ip_pol_b")))
        maps = {v.decode(): k[len("weights."):-3] + "value." for k, v in numbers.items()
                if k.startswith("weights.policy_heads.policy_head_map.") and k.endswith(".key")}
        total = 0
        for head, weight in POLICY_BLEND.items():
            p = maps.get(head, f"policy_heads.{head}.")
            q = F.linear(x, get(p + "ip2_pol_w").view(-1, 512), get(p + "ip2_pol_b"))
            k = F.linear(x, get(p + "ip3_pol_w").view(-1, 512), get(p + "ip3_pol_b"))
            d = q.shape[2]
            y = (q @ k.transpose(1, 2) + pair @ get(p + "pair_u")) / math.sqrt(d)
            more = F.linear(k[:, 56:], get(p + "ip4_pol_w", 4, d))
            promotions = y[:, 48:56, 56:, None] + (more[:, :, :3] + more[:, :, 3:])[:, None]
            total = total + weight * torch.cat([y.flatten(1), promotions.flatten(1)], 1)
        return total[:, self.policy_index]

    def value(self, r):
        get, p = self.file.tensor, "value_heads.winner."
        x = F.mish(F.linear(r, get(p + "ip_val_w", 128, D), get(p + "ip_val_b"))).flatten(1)
        x = F.mish(F.linear(x, get(p + "ip1_val_w", 128, 8192), get(p + "ip1_val_b")))
        return F.linear(x, get(p + "ip2_val_w", 3, 128), get(p + "ip2_val_b"))


class Statistics:
    """For every product (block, name): mean of its input, covariance C of the input, and
    G for each 1024 outputs; some inputs; what the backend has to know of the norms."""

    def __init__(self, net, positions, batch=32, kept=512):
        rng = np.random.default_rng(1)
        keys = [(i, n) for i in range(len(net.blocks)) for n in PRODUCTS]
        zeros = lambda *shape: torch.zeros(*shape, device="cuda")
        self.mean, self.C = {k: zeros(D) for k in keys}, {k: zeros(D, D) for k in keys}
        self.G = {k: zeros(PRODUCTS[k[1]], D, D) for k in keys}
        self.some = {k: [] for k in keys}
        self.embedding = [zeros(D), zeros(2048)]
        self.norms = zeros(2 * len(net.blocks), 3)
        batches = list(zip(*(t.split(batch) for t in positions)))
        weight = 0.0
        for bits, rule50, legal in batches:
            policy, value = net(bits, rule50)
            policy = (policy / POLICY_TEMPERATURE).masked_fill(~legal, -math.inf).log_softmax(1)
            value = value.log_softmax(1)
            # The outputs' own distributions say which answers are drawn: so G is the Fisher
            # matrix, and half of e^T G e the KL divergence for a small error e of y.
            # numpy draws the same in every version, PyTorch does not.
            chosen = 0
            for p, factor in ((policy, 1.0), (value, math.sqrt(VALUE_WEIGHT))):
                sums = p.detach().double().exp().cumsum(1)
                u = torch.from_numpy(rng.random((len(p), 1))).cuda() * sums[:, -1:]
                chosen = chosen + factor * p.gather(1, (sums <= u).sum(1, keepdim=True)).sum()
            chosen.backward()
            # A few positions with very large gradients would decide everything otherwise.
            size = sum(b[n].y.grad.pow(2).sum((1, 2)) for b in net.blocks
                       for n in ("attention_out", "gated_out"))
            f = (4 * size.median() / size).clamp_max(1)
            weight += f.sum().item() * 64
            pick = rng.integers(len(bits) * 64, size=math.ceil(kept / len(batches)))
            pick = torch.from_numpy(pick).cuda()
            for i, n in keys:
                p = net.blocks[i][n]
                x = p.x.flatten(0, 1)
                self.mean[i, n] += x.mean(0) / len(batches)
                self.C[i, n] += x.t() @ x / len(x) / len(batches)
                self.some[i, n].append(x[pick])
                g = (p.y.grad * f.sqrt()[:, None, None]).flatten(0, 1).unflatten(1, (-1, D))
                self.G[i, n] += torch.einsum("rpa,rpb->pab", g, g)
                del p.x, p.y
            for mean, x in zip(self.embedding, net.embedding_inputs):
                mean += x / len(batches)
            m, s = (torch.stack(t) for t in zip(*net.rows))
            m0, s0 = (torch.cat([t[:1], t[:-1]]) for t in (m, s))  # At the norm before.
            norms = torch.stack([s / s0, (m - m0) / s0, s.log2()], 1)
            self.norms += norms.mean((2, 3)) / len(batches)
        for k in keys:
            self.C[k] -= torch.outer(self.mean[k], self.mean[k])
            self.G[k] /= weight
            self.some[k] = torch.cat(self.some[k])[:kept] - self.mean[k]


def round_codes(x):
    """To the nearest of 0, 1/2, 1, 3/2, 2, 3, 4, 6 and their negatives."""
    size = x.abs().clamp_max(6)
    step = torch.where(size < 2, 0.5, torch.where(size < 4, 1.0, 2.0))
    return torch.copysign(torch.round(size / step) * step, x)


def round_scale(x, up=0):
    """To a number with three bits of mantissa, or some steps above it."""
    m, e = torch.frexp(x)
    m = torch.floor(m * 16) + up if up else torch.round(m * 16)
    return torch.ldexp(torch.where(m > 16, 2 * m - 16, m) / 16, e)


def round_activations(x):
    """As the kernels do it: of a block of 16 the largest value becomes 6."""
    x = x.unflatten(-1, (64, 16))
    scale = round_scale((x.abs().amax(-1, keepdim=True) / 6).clamp_min(2.0**-6))
    return (round_codes(x / scale) * scale).flatten(-2)


def best_scale(x):
    """For blocks x [..., 16] the scale with the smallest error."""
    first = x.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 6.7
    scales = torch.stack([round_scale(first, k) for k in range(1, 9)])
    error = (round_codes(x / scales) * scales - x).pow(2).sum(-1, keepdim=True)
    return scales.gather(0, error.argmin(0, keepdim=True))[0]


def feedback(matrices, orders, damp=0.03):
    """Of each matrix, its rows and columns in this order, the upper Cholesky factor of the
    inverse with its rows divided by the diagonal: how much of an error the later ones
    have to take."""
    out = []
    for a, order in zip(matrices, orders):
        a = a[order][:, order].double()
        a += damp * a.diagonal().mean() * torch.eye(D).to(a)
        u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(a)), upper=True)
        out.append((u / u.diagonal()[:, None]).float())
    return torch.stack(out)


def round_weights(w, C, G):
    """Codes [m, D, D] and scales [m, D, 64] for m matrices w. The outputs and the blocks of
    16 inputs that count most come first, and what is still to come takes the change that
    makes up best for the errors so far."""
    m = len(w)
    at = torch.arange(m, device="cuda")[:, None, None]
    rows = G.diagonal(dim1=1, dim2=2).argsort(1, descending=True)
    size = C.diagonal(dim1=1, dim2=2).unflatten(1, (64, 16)).sum(2)
    blocks = size.argsort(1, descending=True)
    cols = (blocks[:, :, None] * 16 + torch.arange(16, device="cuda")).flatten(1)
    x = w[at, rows[:, :, None], cols[:, None]]
    u_in, u_out = feedback(C, cols), feedback(G, rows)
    scales = torch.empty(m, D, 64, device="cuda")
    for c in range(0, D, 16):
        part = x[:, :, c:c + 16].clone()
        scale = best_scale(part)[:, :, 0]
        errors = torch.empty_like(part)
        for k in range(16):
            wanted = part[:, :, k]
            column = wanted.clone()
            for j in range(D):
                error = column[:, j] - round_codes(column[:, j] / scale[:, j]) * scale[:, j]
                column[:, j] -= error
                column[:, j + 1:].addcmul_(u_out[:, j, j + 1:], error[:, None], value=-1)
            x[:, :, c + k] = column / scale
            errors[:, :, k] = wanted - column
            part[:, :, k + 1:].baddbmm_(errors[:, :, k:k + 1],
                                        u_in[:, c + k:c + k + 1, c + k + 1:c + 16], alpha=-1)
        x[:, :, c + 16:].baddbmm_(errors, u_in[:, c:c + 16, c + 16:], alpha=-1)
        scales[at[:, :, 0], rows, blocks[:, c // 16, None]] = scale
    codes = torch.empty_like(x)
    codes[at, rows[:, :, None], cols[:, None]] = x
    return codes, scales


def factors(w, rounded, C, G, some):
    """What brings the outputs back to their size: with the rounded weights <y, y'> becomes
    <y, y>, and the same for the rounded inputs."""
    exact = w @ C
    size = (exact * w).sum(2) / (exact * rounded).sum(2)
    sensitivity = ((G @ w) * w).sum((0, 1))  # Of the loss to each input.
    lost = (some * some) @ sensitivity
    return (size * lost.sum() / ((some * round_activations(some)) @ sensitivity).sum()).flatten()


def write(path, net, st, rounded):
    """See src/neural/backends/cuda/fp4_file.h."""
    with open(path, "wb") as file:
        def put(x, kind="<f4"):
            file.write(np.asarray(x.cpu() if torch.is_tensor(x) else x).astype(kind).tobytes())
        file.write(b"LC0NVFP4")
        put([1, len(net.blocks), 1], "<u4")
        for i, b in enumerate(net.blocks):
            put([15], "<u4")
            for n in ("heads", "gated"):
                put(np.arange(D), "<u2")
                put(np.ones(D))
                put(-st.mean[i, n])
            for n in PRODUCTS:
                codes, scales, factor = rounded[i, n]
                unit = 2.0 ** math.ceil(math.log2(scales.max().item() / 448))
                m, e = torch.frexp(scales.flatten(0, 1) / unit)
                values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
                codes = codes.flatten(0, 1)
                codes = torch.bucketize(codes.abs(), values) + 8 * (codes < 0)
                put(st.mean[i, n])
                put(factor * unit)
                put(b[n].bias + b[n].weight @ st.mean[i, n])
                put((e + 6) * 8 + m * 16 - 8, "u1")
                put(codes[:, ::2] + 16 * codes[:, 1::2], "u1")
        file.write(b"NORMROWS")
        put(torch.cat([st.norms[:, :2], 2.0 ** -st.norms[:, 2:].round()], 1))
        file.write(b"EMBMEANS")
        for mean in st.embedding:
            put(mean)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("network")
    parser.add_argument("output")
    parser.add_argument("data", nargs="+")
    parser.add_argument("--positions", type=int, default=4096)
    args = parser.parse_args()
    start = time.time()
    say = lambda text: print(f"{time.time() - start:5.0f} s  {text}", flush=True)
    net = Network(args.network)
    say(f"{args.network}: {len(net.blocks)} blocks")
    positions = read_positions(args.data, args.positions, net.input_format)
    say(f"{args.positions} positions")
    st = Statistics(net, positions)
    say("statistics")
    torch.set_grad_enabled(False)
    keys = [(i, n) for i in range(len(net.blocks)) for n in PRODUCTS]
    weights = {(i, n): net.blocks[i][n].weight.unflatten(0, (-1, D)) for i, n in keys}
    codes, scales = round_weights(torch.cat(list(weights.values())),
                                  torch.stack([st.C[k] for k in keys for _ in weights[k]]),
                                  torch.cat([st.G[k] for k in keys]))
    say("rounded")
    rounded, sizes = {}, [len(weights[k]) for k in keys]
    for k, c, s in zip(keys, codes.split(sizes), scales.split(sizes)):
        values = c * s.repeat_interleave(16, 2)
        rounded[k] = c, s, factors(weights[k], values, st.C[k], st.G[k], st.some[k])
    write(args.output, net, st, rounded)
    say(f"{args.output}: {os.path.getsize(args.output)} bytes")


if __name__ == "__main__":
    main()
