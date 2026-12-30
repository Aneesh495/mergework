"""Ordered, weighted record shards. A record is an independent segment."""
from collections import Counter
from dataclasses import dataclass
import hashlib
from pathlib import Path

from .files import Error, MAX_INPUT, bounded, require

MAX_RECORDS = 8192
MAX_BYTES = 524288


@dataclass
class Corpus:
    counts: Counter
    fingerprint: str
    records: int
    size: int


def collect(shards):
    counts = Counter()
    total = size = 0
    h = hashlib.sha256()
    for weight, records in shards:
        bounded(weight, 1, 100)
        for raw in records:
            require(type(raw) is bytes, "expected byte record")
            bounded(len(raw), 0, MAX_INPUT)
            size += len(raw)
            total += 1
            bounded(size, 0, MAX_BYTES)
            bounded(total, 1, MAX_RECORDS)
            h.update(len(raw).to_bytes(4, "little"))
            h.update(bytes([weight]))
            h.update(raw)
            counts[raw] += weight
    require(size, "empty training corpus")
    return Corpus(counts, h.hexdigest(), total, size)


def normalized(records, policy):
    from .text import normalize
    for raw in records:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise Error("unicode", "text corpus contains invalid UTF-8") from exc
        yield normalize(text, policy)[0].encode()


def lines(path):
    with Path(path).open("rb") as src:
        while line := src.readline(MAX_INPUT + 2):
            raw = line.removesuffix(b"\n")
            bounded(len(raw), 0, MAX_INPUT)
            yield raw
