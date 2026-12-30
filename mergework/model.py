"""One causal Transformer block with explicit gradients and portable checkpoints."""
import math
import struct

import numpy as np

from . import cache
from .encode import decode, encode
from .files import bounded, canonical, digest, fields, parse, require
from .vocab import BASE, BOS, EOS

DIM = 24
HEADS = 3
WIDTH = 384
SHAPES = {"position": (WIDTH, DIM), "q": (DIM, DIM), "k": (DIM, DIM),
          "v": (DIM, DIM), "out": (DIM, DIM), "up": (DIM, 2*DIM),
          "down": (2*DIM, DIM)}
PREFIX = struct.Struct("<4sII")


def init(vocab, seed):
    bounded(seed, 0, 2**32-1)
    rng = np.random.default_rng(seed)
    shapes = dict(SHAPES, embedding=(len(vocab.pieces), DIM))
    return {name: rng.normal(0, 0.12, shape) for name, shape in shapes.items()}


def softmax(logits):
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def norm(x):
    centered = x - x.mean(axis=1, keepdims=True)
    scale = 1 / np.sqrt(np.mean(centered**2, axis=1, keepdims=True) + 1e-5)
    value = centered * scale

    def backward(g):
        return scale * (g - g.mean(axis=1, keepdims=True)
                        - value * (value*g).mean(axis=1, keepdims=True))
    return value, backward


def heads(x):
    return x.reshape(len(x), HEADS, DIM//HEADS).transpose(1, 0, 2)


def combine(x):
    return x.transpose(1, 0, 2).reshape(x.shape[1], DIM)


def forward(w, ids):
    length = bounded(len(ids), 1, WIDTH)
    x = w["embedding"][ids] + w["position"][:length]
    a, da = norm(x)
    q, k, v = [heads(a @ w[name]) for name in ("q", "k", "v")]
    scale = math.sqrt(DIM//HEADS)
    scores = q @ k.swapaxes(1, 2) / scale
    upper = np.triu_indices(length, 1)
    scores[:, upper[0], upper[1]] = -np.inf
    attention = softmax(scores)
    context = combine(attention @ v)
    h = x + context @ w["out"]
    b, db = norm(h)
    hidden = np.tanh(b @ w["up"])
    z, dz = norm(h + hidden @ w["down"])
    logits = z @ w["embedding"].T
    logits[:, [256, 257, 259]] = -np.inf

    def backward(g):
        grad = {"embedding": g.T @ z}
        residual = dz(g @ w["embedding"])
        grad["down"] = hidden.T @ residual
        activation = (residual @ w["down"].T) * (1 - hidden**2)
        grad["up"] = b.T @ activation
        residual += db(activation @ w["up"].T)
        grad["out"] = context.T @ residual
        dc = heads(residual @ w["out"].T)
        dp = dc @ v.swapaxes(1, 2)
        ds = attention * (dp - (attention*dp).sum(axis=2, keepdims=True)) / scale
        dq = ds @ k
        dk = ds.swapaxes(1, 2) @ q
        dv = attention.swapaxes(1, 2) @ dc
        d_input = np.zeros_like(a)
        for name, delta in zip(("q", "k", "v"), (dq, dk, dv)):
            merged = combine(delta)
            grad[name] = a.T @ merged
            d_input += merged @ w[name].T
        residual += da(d_input)
        grad["position"] = np.zeros_like(w["position"])
        grad["position"][:length] = residual
        np.add.at(grad["embedding"], ids, residual)
        return grad
    return logits, backward


def objective(weights, ids, *, train=False):
    x, y = [BOS, *ids], [*ids, EOS]
    logits, backward = forward(weights, x)
    prob = softmax(logits)
    targets = np.arange(len(x)), y
    loss = -np.log(prob[targets]).sum()
    require(np.isfinite(loss), "non-finite loss", "numerical")
    if train:
        prob[targets] -= 1
        grads = backward(prob / len(x))
        for name, grad in grads.items():
            weights[name] -= 0.025 * grad
    return float(loss)


def fit(weights, rows, steps, *, start=0):
    bounded(start, 0, 1000000)
    bounded(steps, 1, 4096)
    require(rows and all(len(r["ids"]) < WIDTH for r in rows), "model context exceeded")
    losses = []
    for step in range(steps):
        ids = rows[(start + step) % len(rows)]["ids"]
        losses.append(objective(weights, ids, train=True))
    return losses


def evaluate(weights, rows):
    require(rows, "empty evaluation")
    losses = [objective(weights, row["ids"]) for row in rows]
    size = sum(len(row["bytes"])//2 for row in rows)
    require(size, "empty evaluation bytes")
    tokens = sum(len(row["ids"]) for row in rows)
    return dict(records=len(rows), bytes=size, tokens=tokens, losses=losses,
                bits_per_byte=sum(losses) / (size * math.log(2)))


def generate(vocab, weights, prompt, limit):
    bounded(limit, 1, 64)
    ids = encode(vocab, prompt)
    bounded(len(ids) + limit, 1, WIDTH)
    output = []
    for _ in range(limit):
        logits, _ = forward(weights, [BOS, *ids, *output])
        next_id = int(logits[-1].argmax())
        if next_id == EOS:
            break
        output.append(next_id)
    return dict(prompt=prompt.hex(), ids=output, bytes=decode(vocab, output).hex(),
                eos=len(output) < limit)


def shapes(vocab):
    return dict(SHAPES, embedding=(len(vocab.pieces), DIM))


def pack(vocab, weights, steps):
    bounded(steps, 0, 1000000)
    require(weights.keys() == shapes(vocab).keys(), "bad model weights")
    body = bytearray()
    for name, shape in shapes(vocab).items():
        value = weights[name]
        require(value.shape == shape and np.isfinite(value).all(), "bad model tensor")
        body.extend(value.astype("<f8").tobytes())
    meta = canonical(dict(vocab=vocab.fingerprint, steps=steps, architecture="causal-24x3-384-v1"))
    wire = PREFIX.pack(b"MWT1", len(meta), len(body)) + meta + body
    return wire + bytes.fromhex(digest(wire))


def unpack(vocab, wire):
    require(len(wire) >= PREFIX.size + 32, "truncated model")
    magic, n, m = PREFIX.unpack_from(wire)
    require(magic == b"MWT1" and len(wire) == PREFIX.size + n + m + 32 and
            digest(wire[:-32]) == wire[-32:].hex(), "model integrity failure")
    offset = PREFIX.size + n
    meta = fields(parse(wire[PREFIX.size:offset]), "architecture vocab steps")
    require(meta["vocab"] == vocab.fingerprint and meta["architecture"] == "causal-24x3-384-v1",
            "wrong model vocabulary or architecture")
    weights = {}
    for name, shape in shapes(vocab).items():
        count = math.prod(shape)
        require(offset + 8 * count <= len(wire)-32, "truncated tensor")
        value = np.frombuffer(wire, "<f8", count, offset).reshape(shape)
        require(np.isfinite(value).all(), "non-finite tensor")
        weights[name] = value.copy()
        offset += 8 * count
    require(offset == len(wire)-32, "extra tensor bytes")
    return weights, bounded(meta["steps"], 0, 1000000)


def expand(old, new, wire):
    require(cache.continuity(old, new), "embedding expansion requires append-only BPE")
    weights, steps = unpack(old, wire)
    rows = list(weights["embedding"])
    for a, b in new.merges[len(old.merges):]:
        rows.append((rows[a] + rows[b]) / 2)
    weights["embedding"] = np.stack(rows)
    return pack(new, weights, steps)
