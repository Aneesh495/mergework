"""Deterministic pair training and resumable rank checkpoints."""
from collections import Counter
from itertools import pairwise

from .encode import encode, reference
from .pairs import PairIndex
from .files import bounded, canonical, digest, fields, parse, read, require, unhex, write
from .vocab import BASE, MAX_PIECE, MAX_SIZE, Vocab


def replace(ids, pair, rank):
    a, b = pair
    result = []
    i = 0
    while i < len(ids):
        if ids[i] == a and i + 1 < len(ids) and ids[i+1] == b:
            result.append(rank)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return result


def checkpoint(path, config, vocab):
    data = dict(config=config, vocab=vocab.pack().hex())
    write(path, canonical(dict(payload=data, sha=digest(canonical(data)))), replace=True)


def resume(path, config, base):
    obj = fields(parse(read(path)), "payload sha")
    data = fields(obj["payload"], "config vocab")
    require(obj["sha"] == digest(canonical(data)) and data["config"] == config,
            "checkpoint identity mismatch", "resume")
    vocab = Vocab.unpack(unhex(data["vocab"]))
    require(vocab.algorithm == "bpe" and vocab.policy == base.policy and
            vocab.merges[:len(base.merges)] == base.merges and
            len(base.pieces) <= len(vocab.pieces) <= config["size"], "bad checkpoint lineage")
    return vocab


def check_resume(corpus, base, restored):
    """Checksums detect damage. Replaying the prefix also detects stale training state."""
    if len(restored.pieces) > len(base.pieces):
        original = bpe(corpus, len(restored.pieces), base=base)
        require(restored == original, "checkpoint ranks disagree with training corpus", "resume")


def bpe(corpus, size, *, base=None, state=None, restart=False, stop=None, history=None):
    base = base or Vocab("bpe")
    require(base.algorithm == "bpe", "expected BPE base")
    bounded(size, len(base.pieces), MAX_SIZE)
    bounded((size - len(base.pieces)) * corpus.size, 0, 32000000)
    config = dict(version=1, corpus=corpus.fingerprint, size=size, base=base.fingerprint)
    require(not restart or state, "resume needs a checkpoint")
    if state and not restart:
        from pathlib import Path
        require(not Path(state).exists(), "state already exists, use --resume", "resume")
    vocab = resume(state, config, base) if restart else base
    if restart:
        check_resume(corpus, base, vocab)
    if stop is not None:
        bounded(stop, len(vocab.pieces), size)
        require(state, "stop needs a checkpoint")
    rows = [(encode(vocab, raw), n) for raw, n in corpus.counts.items()]
    index = PairIndex(vocab, rows)
    while len(vocab.pieces) < (stop or size):
        pair = index.best()
        if not pair:
            break
        rank = len(vocab.pieces)
        vocab = vocab.append(*pair)
        occurrences = index.counts[pair]
        removed = index.merge(pair, rank)
        if history is not None:
            history.append(dict(rank=rank, left=pair[0], right=pair[1],
                                count=occurrences, replacements=removed))
        if state:
            checkpoint(state, config, vocab)
    return vocab


def slow_bpe(corpus, size):
    """Re-encode the entire corpus for each rank, including overlaps."""
    vocab = Vocab("bpe")
    while len(vocab.pieces) < size:
        counts = Counter()
        for raw, weight in corpus.counts.items():
            ids = reference(vocab, raw)
            for a, b in pairwise(ids):
                piece = vocab.pieces[a] + vocab.pieces[b]
                if len(piece) <= MAX_PIECE and piece not in vocab.pieces:
                    counts[a, b] += weight
        if not counts:
            break
        vocab = vocab.append(*min(counts, key=lambda p: (-counts[p], p)))
    return vocab
