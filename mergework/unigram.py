"""Unigram likelihood over all byte paths. Fit by posterior counts and prune."""
from collections import Counter
from math import exp, log, log1p, inf

from .encode import lattice
from .files import bounded, canonical, digest, fields, parse, read, require, unhex, write
from .vocab import BASE, BYTE_PIECES, Vocab


def logadd(a, b):
    hi, lo = max(a, b), min(a, b)
    return hi if lo == -inf else hi + log1p(exp(lo - hi))


def posterior(vocab, raw):
    graph = list(lattice(vocab, raw))
    fwd = [0.] + [-inf] * len(raw)
    for start, edges in enumerate(graph):
        for end, _, cost in edges:
            fwd[end] = logadd(fwd[end], fwd[start] - cost)
    back = [-inf] * len(raw) + [0.]
    counts = Counter()
    for start in reversed(range(len(raw))):
        for end, token, cost in graph[start]:
            tail = back[end] - cost
            back[start] = logadd(back[start], tail)
            counts[token] += exp(fwd[start] + tail - fwd[-1])
    return fwd[-1], counts


def exhaustive(vocab, raw):
    """Independent small-input oracle using products over complete paths."""
    bounded(len(raw), 0, 16)
    total = sum(vocab.weights)
    counts = Counter()
    mass = 0.
    best = None

    def visit(offset, path, prob):
        nonlocal mass, best
        if offset == len(raw):
            mass += prob
            for i in path:
                counts[i] += prob
            if best is None or best[0] < prob:
                best = prob, path
            return
        for i, piece in enumerate(vocab.pieces):
            if piece and raw.startswith(piece, offset):
                visit(offset + len(piece), path + [i], prob * vocab.weights[i] / total)

    visit(0, [], 1.)
    return log(mass), {i: n / mass for i, n in counts.items()}, best[1]


def seed(corpus, limit, policy="identity"):
    frequencies = Counter()
    for raw, n in corpus.counts.items():
        for i in range(len(raw)):
            for end in range(i+2, min(len(raw), i+8)+1):
                frequencies[raw[i:end]] += n
    ranked = sorted(frequencies, key=lambda p: (-frequencies[p] * (len(p)-1), p))
    pieces = BYTE_PIECES + tuple(ranked[:limit])
    weights = tuple(0 if not p else frequencies[p] + 1 for p in pieces)
    return Vocab("unigram", pieces, weights=weights, policy=policy)


def step(vocab, corpus, keep, oracle=posterior):
    expected = Counter()
    likelihood = 0.
    for raw, n in sorted(corpus.counts.items()):
        ll, counts = oracle(vocab, raw)[:2]
        likelihood += ll * n
        for i, count in counts.items():
            expected[i] += n * count
    weights = [max(1, round(expected[i] * 1000)) if p else 0
               for i, p in enumerate(vocab.pieces)]
    extra = sorted(range(BASE, len(weights)), key=lambda i: (-weights[i], vocab.pieces[i]))
    chosen = list(range(BASE)) + extra[:keep]
    return Vocab("unigram", tuple(vocab.pieces[i] for i in chosen),
                 weights=tuple(weights[i] for i in chosen), policy=vocab.policy), likelihood


def unigram(corpus, size, *, history=None, oracle=posterior, state=None, restart=False, stop=None, policy="identity"):
    bounded(size, BASE, 1024)
    bounded(corpus.size, 1, 131072)
    end = bounded(stop, 1, 6) if stop is not None else 6
    require(not (restart or stop is not None) or state, "unigram resume needs a checkpoint")
    if state and not restart:
        from pathlib import Path
        require(not Path(state).exists(), "state already exists, use --resume", "resume")
    obj = None
    if restart:
        envelope = fields(parse(read(state)), "payload sha")
        obj = fields(envelope["payload"], "version algorithm corpus size iteration vocab history")
        require(envelope["sha"] == digest(canonical(obj)) and obj["version"] == 1 and
                obj["algorithm"] == "unigram" and obj["corpus"] == corpus.fingerprint and
                obj["size"] == size, "unigram checkpoint identity mismatch", "resume")
        start = bounded(obj["iteration"], 1, end)
    else:
        start = 0
    prefix = []
    vocab = seed(corpus, 2 * (size-BASE), policy)
    for iteration in range(1, end + 1):
        keep = (size - BASE) * (2 if iteration <= 2 else 1)
        vocab, ll = step(vocab, corpus, keep, oracle)
        prefix.append(ll)
        if iteration == start:
            require(vocab.pack() == unhex(obj["vocab"]) and canonical(prefix) == canonical(obj["history"]),
                    "unigram checkpoint disagrees with replay", "resume")
        if state and iteration > start:
            record = dict(version=1, algorithm="unigram", corpus=corpus.fingerprint,
                          size=size, iteration=iteration, vocab=vocab.pack().hex(), history=prefix)
            write(state, canonical(dict(payload=record, sha=digest(canonical(record)))), replace=True)
    if history is not None:
        history.extend(prefix)
    return vocab
