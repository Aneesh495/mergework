"""Versioned byte vocabulary. Rank is the ID of a BPE merge."""
from dataclasses import dataclass
from functools import cached_property
import struct
import unicodedata

from .files import bounded, canonical, digest, fields, parse, require, unhex

PAD, BOS, EOS, MASK = range(256, 260)
SPECIAL = ("<pad>", "<bos>", "<eos>", "<mask>")
BASE = 260
MAX_SIZE = 4096
MAX_PIECE = 64
HEADER = struct.Struct("<4sHI")
BYTE_PIECES = tuple(bytes([i]) for i in range(256)) + (b"",) * 4


@dataclass(frozen=True)
class Vocab:
    algorithm: str
    pieces: tuple[bytes, ...] = BYTE_PIECES
    merges: tuple[tuple[int, int], ...] = ()
    weights: tuple[int, ...] = ()
    policy: str = "identity"

    def __post_init__(self):
        require(self.algorithm in ("bpe", "unigram"), "unknown algorithm")
        require(self.policy in ("identity", "nfc"), "unknown normalization")
        require(type(self.pieces) is tuple and self.pieces[:BASE] == BYTE_PIECES, "invalid ABI prefix")
        bounded(len(self.pieces), BASE, MAX_SIZE)
        require(all(type(p) is bytes and 1 <= len(p) <= MAX_PIECE for p in self.pieces[BASE:]),
                "invalid piece")
        require(len(set(self.pieces)) == len(self.pieces) - 3, "duplicate piece")
        require(type(self.merges) is tuple and type(self.weights) is tuple, "mutable vocabulary")
        if self.algorithm == "bpe":
            require(len(self.merges) == len(self.pieces) - BASE and not self.weights, "bad BPE table")
            for rank, pair in enumerate(self.merges, BASE):
                require(type(pair) is tuple and len(pair) == 2, "invalid merge")
                a, b = (bounded(i, 0, rank - 1) for i in pair)
                require(self.pieces[a] and self.pieces[b] and
                        self.pieces[a] + self.pieces[b] == self.pieces[rank], "invalid merge derivation")
        else:
            require(not self.merges and len(self.weights) == len(self.pieces), "bad unigram table")
            for i, weight in enumerate(self.weights):
                bounded(weight, 0 if 256 <= i < BASE else 1, 0 if 256 <= i < BASE else 10**12)

    @cached_property
    def ranks(self):
        return {pair: rank for rank, pair in enumerate(self.merges, BASE)}

    def append(self, a, b):
        require(self.algorithm == "bpe", "only BPE supports append")
        bounded(a, 0, len(self.pieces) - 1)
        bounded(b, 0, len(self.pieces) - 1)
        return Vocab("bpe", self.pieces + (self.pieces[a] + self.pieces[b],),
                     self.merges + ((a, b),), policy=self.policy)

    def pack(self):
        body = canonical(dict(algorithm=self.algorithm, policy=self.policy, specials=SPECIAL,
                              unicode=unicodedata.unidata_version,
                              pieces=[p.hex() for p in self.pieces[BASE:]],
                              merges=self.merges, weights=self.weights))
        wire = HEADER.pack(b"MWAB", 1, len(body)) + body
        return wire + bytes.fromhex(digest(wire))

    @cached_property
    def fingerprint(self):
        return digest(self.pack())

    @classmethod
    def unpack(cls, wire):
        require(len(wire) >= HEADER.size + 32, "short vocabulary")
        magic, version, length = HEADER.unpack_from(wire)
        require((magic, version, length) == (b"MWAB", 1, len(wire) - HEADER.size - 32),
                "bad vocabulary header")
        require(digest(wire[:-32]) == wire[-32:].hex(), "vocabulary checksum mismatch")
        obj = fields(parse(wire[HEADER.size:-32]), "algorithm policy specials unicode pieces merges weights")
        require(obj["specials"] == list(SPECIAL) and obj["unicode"] == unicodedata.unidata_version,
                "unsupported special or Unicode ABI")
        require(all(type(obj[k]) is list for k in ("pieces", "merges", "weights")) and
                all(type(p) is list for p in obj["merges"]), "bad vocabulary arrays")
        return cls(obj["algorithm"], BYTE_PIECES + tuple(map(unhex, obj["pieces"])),
                   tuple(map(tuple, obj["merges"])), tuple(obj["weights"]), obj["policy"])
