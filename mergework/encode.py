"""Byte encoders. Only the ordered rank pipeline accepts arbitrary chunking."""
from heapq import heapify, heappop, heappush
from collections import defaultdict
from math import exp, log
from random import Random

from .files import MAX_INPUT, bounded, require
from .vocab import BASE, SPECIAL


def reference(vocab, raw):
    ids = list(raw)
    for rank, pair in enumerate(vocab.merges, BASE):
        if pair[0] not in ids:
            continue
        result = []
        i = 0
        while i < len(ids):
            if tuple(ids[i:i+2]) == pair:
                result.append(rank)
                i += 2
            else:
                result.append(ids[i])
                i += 1
        ids = result
    return ids


def heap_encode(vocab, raw, trace=None):
    """Stale heap entries fail the adjacency check after a neighboring merge."""
    ids = list(raw)
    left = list(range(-1, len(ids)-1))
    right = list(range(1, len(ids)+1))
    queue = []

    def enqueue(i):
        if 0 <= i < len(ids) and right[i] < len(ids):
            rank = vocab.ranks.get((ids[i], ids[right[i]]))
            if rank is not None:
                heappush(queue, (rank, i, right[i]))

    for i in range(len(ids)-1):
        enqueue(i)
    while queue:
        rank, i, j = heappop(queue)
        if right[i] != j or vocab.ranks.get((ids[i], ids[j])) != rank:
            continue
        if trace is not None:
            trace.append([rank, i, j + len(vocab.pieces[ids[j]])])
        ids[i] = rank
        ids[j] = -1
        right[i] = right[j]
        if right[i] < len(ids):
            left[right[i]] = i
        enqueue(left[i])
        enqueue(i)
    return [i for i in ids if i >= 0]


class Stream:
    """A rank holds at most one possible left operand until the next chunk."""
    def __init__(self, vocab):
        require(vocab.algorithm == "bpe", "unigram requires a complete segment")
        self.vocab = vocab
        self.pending = {}
        self.starts = defaultdict(list)
        for i, (left, _) in enumerate(vocab.merges):
            self.starts[left].append(i)
        self.finished = False
        self.count = 0

    def feed(self, raw, *, final=False):
        require(not self.finished, "stream closed")
        require(type(raw) is bytes, "expected bytes")
        bounded(self.count + len(raw), 0, MAX_INPUT)
        self.count += len(raw)
        ids = list(raw)
        active = set(self.pending)
        for token in set(ids):
            active.update(self.starts.get(token, ()))
        stages = list(active)
        heapify(stages)
        while stages:
            index = heappop(stages)
            a, b = self.vocab.merges[index]
            held = self.pending.pop(index, None)
            if held is None and a not in ids:
                continue
            out = []
            for token in ids:
                if held is not None:
                    held = None
                    if token == b:
                        out.append(BASE + index)
                        continue
                    out.append(a)
                if token == a:
                    held = a
                else:
                    out.append(token)
            if final and held is not None:
                out.append(held)
                held = None
            if held is not None:
                self.pending[index] = held
            # A held left token can be released even if the chunk was empty.
            for token in (a, BASE + index):
                for stage in self.starts.get(token, ()):
                    if stage > index and stage not in active:
                        active.add(stage)
                        heappush(stages, stage)
            ids = out
        self.finished = final
        return ids


def lattice(vocab, raw):
    """Build edges by walking the byte trie, including every fallback byte."""
    root = {}
    for i, piece in enumerate(vocab.pieces):
        if piece:
            node = root
            for byte in piece:
                node = node.setdefault(byte, {})
            node[None] = i
    total = sum(vocab.weights)
    costs = [log(total / w) if w else 0 for w in vocab.weights]
    for start in range(len(raw)):
        node = root
        edges = []
        for pos in range(start, min(start + 64, len(raw))):
            node = node.get(raw[pos])
            if node is None:
                break
            if None in node:
                token = node[None]
                edges.append((pos+1, token, costs[token]))
        yield edges


def viterbi(vocab, raw, trace=None):
    scores = [0.0] + [float("inf")] * len(raw)
    parents = [None] * (len(raw)+1)
    for start, edges in enumerate(lattice(vocab, raw)):
        for end, token, cost in edges:
            score = scores[start] + cost
            if score < scores[end]:
                scores[end] = score
                parents[end] = (start, token)
    ids = []
    end = len(raw)
    while end:
        start, token = parents[end]
        if trace is not None:
            trace.append([token, start, end, scores[end]])
        ids.append(token)
        end = start
    return ids[::-1]


def encode(vocab, raw, *, trace=None):
    require(type(raw) is bytes, "expected bytes")
    bounded(len(raw), 0, MAX_INPUT)
    if vocab.algorithm == "bpe":
        return heap_encode(vocab, raw, trace)
    return viterbi(vocab, raw, trace)


def decode(vocab, ids, *, specials=False):
    out = bytearray()
    for count, i in enumerate(ids, 1):
        bounded(count, 1, MAX_INPUT)
        bounded(i, 0, len(vocab.pieces)-1)
        piece = vocab.pieces[i]
        if not piece:
            require(specials, "special requires explicit routing", "special")
            piece = SPECIAL[i-256].encode()
        bounded(len(out) + len(piece), 0, MAX_INPUT)
        out.extend(piece)
    return bytes(out)


def sample_unigram(vocab, raw, rng):
    """Draw a path conditional on the entire observed byte string."""
    from .unigram import logadd
    graph = list(lattice(vocab, raw))
    suffix = [float("-inf")] * len(raw) + [0.]
    for start in reversed(range(len(raw))):
        for end, _, cost in graph[start]:
            suffix[start] = logadd(suffix[start], suffix[end] - cost)
    ids = []
    start = 0
    while start < len(raw):
        draw = rng.random()
        for end, token, cost in graph[start]:
            draw -= exp(suffix[end] - cost - suffix[start])
            if draw <= 0:
                break
        ids.append(token)
        start = end
    return ids


def sample(vocab, raw, seed):
    """Seeded unigram posterior sampling or one BPE dropout decision per rank."""
    require(type(raw) is bytes, "expected bytes")
    bounded(seed, 0, 2**64-1)
    bounded(len(raw), 0, MAX_INPUT)
    rng = Random(seed)
    if vocab.algorithm == "unigram":
        return sample_unigram(vocab, raw, rng)
    ids = list(raw)
    for rank, pair in enumerate(vocab.merges, BASE):
        if rng.randrange(8) == 0:
            continue
        out = []
        i = 0
        while i < len(ids):
            if tuple(ids[i:i+2]) == pair:
                out.append(rank)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out
    return ids
