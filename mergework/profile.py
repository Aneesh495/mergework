"""Streaming token metrics and cache impact by language on frozen shards."""
from dataclasses import dataclass, field
import hashlib
from collections import Counter

from . import shards
from .diff import boundaries, continuity
from .drift import Counts, divergence
from .encode import decode, encode
from .files import canonical, digest, require


@dataclass
class Group:
    source: Counts = field(default_factory=Counts)
    target: Counts = field(default_factory=Counts)
    records: int = 0
    size: int = 0
    before: int = 0
    after: int = 0
    repairs: int = 0
    changed: int = 0
    removed: int = 0
    added: int = 0
    runs: int = 0
    previous: bool = False
    first: int | None = None

    def add(self, ordinal, raw, weight, a, b, removed, added, repair):
        self.records += 1
        self.size += len(raw)
        self.source.add(a)
        self.target.add(b)
        self.before += weight * len(a)
        self.after += weight * len(b)
        self.changed += a != b
        self.removed += removed
        self.added += added
        if repair:
            self.repairs += 1
            self.runs += not self.previous
            if self.first is None:
                self.first = ordinal
        self.previous = repair

    def result(self, old, new):
        a = {old.pieces[i]: count for i, count in self.source.tokens.items()}
        b = {new.pieces[i]: count for i, count in self.target.tokens.items()}
        return dict(records=self.records, bytes=self.size, source=self.source.result(self.size),
                    target=self.target.result(self.size), weighted_source=self.before,
                    weighted_target=self.after, delta=self.target.positions-self.source.positions,
                    weighted_delta=self.after-self.before, changed=self.changed, repairs=self.repairs,
                    removed=self.removed, added=self.added, first_repair=self.first, repair_runs=self.runs,
                    divergence=divergence(Counter(a), Counter(b)))


def profile(path, old, new):
    """Consume each segment once. Adjacent records never share a token boundary."""
    expected, _ = shards.load(path)
    require(old.policy == new.policy == expected["policy"], "profile normalization differs", "incompatible")
    compatible = continuity(old, new)
    overall = Group()
    groups = {}
    paths = hashlib.sha256()

    def record(ordinal, shard, raw):
        a = encode(old, raw)
        b = encode(new, raw)
        require(decode(old, a) == raw == decode(new, b), "lossy profile")
        left, right = set(boundaries(old, a)), set(boundaries(new, b))
        repair = not compatible or a != b
        paths.update(canonical([ordinal, a, b]))
        args = (ordinal, raw, shard.weight, a, b, len(left-right), len(right-left), repair)
        overall.add(*args)
        if shard.language not in groups:
            groups[shard.language] = Group()
        groups[shard.language].add(*args)

    manifest = shards.verify(path, record)
    require(canonical(manifest) == canonical(expected), "manifest changed while reading", "source")
    return dict(version=1, corpus=manifest["corpus"], manifest=digest(canonical(manifest)),
                old=old.fingerprint, new=new.fingerprint, append_only=compatible,
                paths=paths.hexdigest(), overall=overall.result(old, new),
                languages={k: group.result(old, new) for k, group in groups.items()})
