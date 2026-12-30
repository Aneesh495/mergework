"""Sequential scratch storage for ordered BPE segments.

Only one generation is read at a time. The next generation is installed after
its weighted token count and number of records have been checked.
"""
from array import array
from contextlib import contextmanager
from pathlib import Path
import struct
import sys
import tempfile

from . import shards
from .encode import encode
from .files import MAX_INPUT, bounded, require
from .train import replace

HEADER = struct.Struct("<IB")
MAX_BLOCK = 32_768
BLOCK_ROWS = 1024


def packed(ids):
    raw = array("H", ids)
    if sys.byteorder != "little":
        raw.byteswap()
    return raw.tobytes()


def unpacked(data):
    values = array("H")
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    return values


def write_row(file, weight, ids):
    file.write(HEADER.pack(len(ids), weight))
    file.write(packed(ids))


class Segments:
    def __init__(self, root):
        self.path = Path(root) / "segments"
        self.rows = 0
        self.tokens = 0
        self.weighted = 0
        self.peak = 0

    def load(self, manifest, base):
        with self.path.open("xb") as sink:
            def ingest(index, shard, raw):
                require(index == self.rows, "unordered shard records")
                ids = encode(base, raw)
                write_row(sink, shard.weight, ids)
                self.tokens += len(ids)
                self.weighted += len(ids) * shard.weight
                self.rows += 1

            record = shards.verify(manifest, ingest)
        self.peak = self.path.stat().st_size
        require(self.rows == record["records"], "dropped segment")
        return record

    def records(self):
        total = weighted = 0
        with self.path.open("rb") as file:
            for _ in range(self.rows):
                head = file.read(HEADER.size)
                require(len(head) == HEADER.size, "truncated row header", "scratch")
                count, weight = HEADER.unpack(head)
                bounded(count, 0, MAX_INPUT)
                bounded(weight, 1, 100)
                data = file.read(count * 2)
                require(len(data) == count * 2, "truncated row body", "scratch")
                total += count
                weighted += count * weight
                yield weight, unpacked(data)
            require(not file.read(1) and total == self.tokens and weighted == self.weighted,
                    "inconsistent scratch generation", "scratch")

    def blocks(self):
        rows = []
        count = 0
        for weight, ids in self.records():
            if rows and (count + len(ids) > MAX_BLOCK or len(rows) >= BLOCK_ROWS):
                yield rows
                rows, count = [], 0
            rows.append((weight, ids))
            count += len(ids)
        if rows:
            yield rows

    def apply(self, pair, rank):
        destination = self.path.with_suffix(".next")
        tokens = weighted = changed = 0
        with destination.open("xb") as file:
            for weight, ids in self.records():
                updated = replace(ids, pair, rank)
                tokens += len(updated)
                weighted += len(updated) * weight
                changed += len(updated) != len(ids)
                write_row(file, weight, updated)
        removed = self.weighted - weighted
        require(removed > 0, "rank produced no replacements")
        self.peak = max(self.peak, self.path.stat().st_size + destination.stat().st_size)
        destination.replace(self.path)
        self.tokens, self.weighted = tokens, weighted
        return removed, changed


@contextmanager
def staged(manifest, base, parent):
    with tempfile.TemporaryDirectory(prefix=".mw-spool-", dir=parent) as tmp:
        segments = Segments(tmp)
        metadata = segments.load(manifest, base)
        yield segments, metadata
