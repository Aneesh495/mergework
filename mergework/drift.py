"""Compare both token paths on a record stream without joining adjacent records."""
from collections import Counter
from dataclasses import dataclass, field
from math import log2, fsum

from .corpus import MAX_BYTES, MAX_RECORDS
from .diff import compare, continuity
from .files import bounded, require


@dataclass
class Counts:
    tokens: Counter = field(default_factory=Counter)
    positions: int = 0
    fallback: int = 0
    max_length: int = 0

    def add(self, path):
        self.tokens.update(path)
        self.positions += len(path)
        self.fallback += sum(token < 256 for token in path)
        self.max_length = max(self.max_length, len(path))

    def result(self, size):
        rare = sum(n == 1 for n in self.tokens.values())
        return dict(tokens=self.positions, unique=len(self.tokens), rare=rare,
                    rare_rate=rare/self.positions if self.positions else 0.,
                    fallback=self.fallback, longest=self.max_length,
                    bytes_per_token=size/self.positions if self.positions else None)


def divergence(a, b):
    """Jensen-Shannon divergence of empirical piece frequencies in bits."""
    left, right = a.total(), b.total()
    if not left and not right:
        return 0.
    require(left and right, "one path has no tokens")
    terms = []
    for piece in sorted(a.keys() | b.keys()):
        p, q = a[piece] / left, b[piece] / right
        if p:
            terms.append(p * log2(2*p/(p+q)))
        if q:
            terms.append(q * log2(2*q/(p+q)))
    return fsum(terms) / 2


def measure(old, new, records):
    source, target = Counts(), Counts()
    count = size = repair = changed = added = removed = 0
    examples = []
    for raw in records:
        count += 1
        size += len(raw)
        bounded(size, 0, MAX_BYTES)
        bounded(count, 1, MAX_RECORDS)
        diff = compare(old, new, raw)
        source.add(diff["old"])
        target.add(diff["new"])
        repair += not diff["reusable"]
        changed += bool(diff["paths"])
        added += len(diff["added"])
        removed += len(diff["removed"])
        if diff["paths"] and len(examples) < 4:
            examples.append(dict(row=count-1, paths=diff["paths"][:8]))
    a = Counter({old.pieces[i]: n for i, n in source.tokens.items()})
    b = Counter({new.pieces[i]: n for i, n in target.tokens.items()})
    return dict(version=1, old=old.fingerprint, new=new.fingerprint, append_only=continuity(old, new),
                records=count, bytes=size, source=source.result(size), target=target.result(size),
                delta=target.positions-source.positions, repairs=repair, changed=changed,
                added=added, removed=removed, piece_divergence=divergence(a, b), examples=examples)
