"""A weighted adjacency index for BPE fitting.

An occurrence is an edge between two positions in a single record. Edges
can overlap, so a pair's score may exceed the number of replacements.
"""
from collections import Counter, defaultdict
from heapq import heappop, heappush
from itertools import pairwise

from .files import require
from .vocab import MAX_PIECE


class PairIndex:
    def __init__(self, vocab, rows):
        self.rows = list(rows)
        self.sites = defaultdict(set)
        self.counts = Counter()
        self.heap = []
        self.known = set(vocab.pieces)
        self.pieces = list(vocab.pieces)
        for slot, (ids, weight) in enumerate(self.rows):
            for pair, n in Counter(pairwise(ids)).items():
                self.sites[pair].add(slot)
                self.counts[pair] += n * weight
        for pair in self.counts:
            self.push(pair)

    def push(self, pair):
        a, b = pair
        piece = self.pieces[a] + self.pieces[b]
        if self.counts[pair] and len(piece) <= MAX_PIECE and piece not in self.known:
            heappush(self.heap, (-self.counts[pair], pair))

    def best(self):
        while self.heap:
            neg, pair = self.heap[0]
            if -neg == self.counts[pair]:
                a, b = pair
                if self.pieces[a] + self.pieces[b] not in self.known:
                    return pair
            heappop(self.heap)
        return None

    def merge(self, pair, rank):
        from .train import replace
        require(rank == len(self.pieces) and pair == self.best(), "invalid pair selection")
        a, b = pair
        piece = self.pieces[a] + self.pieces[b]
        self.pieces.append(piece)
        self.known.add(piece)
        touched = set()
        saved = 0
        for slot in sorted(self.sites[pair]):
            ids, weight = self.rows[slot]
            updated = replace(ids, pair, rank)
            self.rows[slot] = updated, weight
            saved += (len(ids) - len(updated)) * weight
            before = Counter(pairwise(ids))
            after = Counter(pairwise(updated))
            for edge in before.keys() | after.keys():
                delta = after[edge] - before[edge]
                if not delta:
                    continue
                self.counts[edge] += delta * weight
                if not after[edge]:
                    self.sites[edge].remove(slot)
                elif not before[edge]:
                    self.sites[edge].add(slot)
                if not self.counts[edge]:
                    del self.counts[edge], self.sites[edge]
                touched.add(edge)
        for edge in touched:
            if edge in self.counts:
                self.push(edge)
        if len(self.heap) > max(128, 3 * len(self.counts)):
            self.heap.clear()
            for edge in self.counts:
                self.push(edge)
        return saved
