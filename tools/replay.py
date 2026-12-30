"""Independent forward pass over the saved tensors and recorded ID paths."""
import math
import numpy as np

from mergework import model
from mergework.audit import replay
from mergework.files import require
from . import plan


def predict(weights, path):
    def normalized(x):
        return (x - x.mean(1)[:, None]) / np.sqrt(x.var(1)[:, None] + 1e-5)

    x = weights["embedding"][path] + weights["position"][:len(path)]
    features = normalized(x)
    q, k, v = [features @ weights[key] for key in ("q", "k", "v")]
    heads = []
    for i in range(0, 24, 8):
        channels = slice(i, i+8)
        score = q[:, channels] @ k[:, channels].T / math.sqrt(8)
        score[np.triu_indices(len(path), 1)] = -np.inf
        weights2 = np.exp(score - score.max(axis=1)[:, None])
        heads.append((weights2 / weights2.sum(1)[:, None]) @ v[:, channels])
    x = x + np.hstack(heads) @ weights["out"]
    x += np.tanh(normalized(x) @ weights["up"]) @ weights["down"]
    logits = normalized(x) @ weights["embedding"].T
    logits[:, [256, 257, 259]] = -np.inf
    return logits


def check_model(vocab, wire, result, rows, steps):
    weights, count = model.unpack(vocab, wire)
    require(count == steps, "checkpoint step count")
    losses = []
    for row in rows:
        path = row["ids"]
        logits = predict(weights, [257, *path])
        terms = np.logaddexp.reduce(logits, axis=1) - logits[np.arange(len(logits)), [*path, 258]]
        losses.append(float(terms.sum()))
    size = sum(len(r["bytes"])//2 for r in rows)
    record = result["evaluation"]
    require(record["bytes"] == size and record["records"] == len(rows) and
            record["tokens"] == sum(len(r["ids"]) for r in rows), "evaluation budget")
    require(len(record["losses"]) == len(rows) and
            np.allclose(losses, record["losses"], atol=1e-9, rtol=1e-10), "evaluation loss")
    require(math.isclose(sum(losses)/(size * math.log(2)), record["bits_per_byte"],
                         rel_tol=1e-10), "bits per byte")
    require(len(result["generated"]) == len(plan.PROMPTS), "prompt count")
    for text, recorded in zip(plan.PROMPTS, result["generated"]):
        prompt = text.encode()
        prefix = [257, *replay(vocab, prompt)]
        ids = []
        for _ in range(16):
            token = int(predict(weights, prefix + ids)[-1].argmax())
            if token == 258:
                break
            ids.append(token)
        data = b"".join(vocab.pieces[i] for i in ids)
        require(recorded == dict(prompt=prompt.hex(), ids=ids, bytes=data.hex(), eos=len(ids)<16),
                "generation mismatch")
