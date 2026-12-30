"""Text cache rows carry raw provenance and a normalization witness."""
from .corpus import MAX_BYTES, MAX_RECORDS
from .files import Error, bounded, canonical, fields, parse, require, unhex
from .text import inspect


def row(vocab, raw):
    try:
        text = raw.decode()
    except UnicodeDecodeError as exc:
        raise Error("unicode", "text cache requires UTF-8") from exc
    view = inspect(vocab, text)
    return dict(bytes=raw.hex(), normalized=view["normalized"].encode().hex(),
                ids=view["ids"], clusters=view["clusters"],
                offsets=[t["norm"] for t in view["tokens"]])


def pack(vocab, records):
    rows = []
    size = 0
    for raw in records:
        bounded(len(rows), 0, MAX_RECORDS - 1)
        size += len(raw)
        bounded(size, 0, MAX_BYTES)
        rows.append(row(vocab, raw))
    return canonical(dict(version=1, profile="text", vocab=vocab.fingerprint, rows=rows))


def unpack(vocab, data):
    obj = fields(parse(data), "version profile vocab rows")
    require(type(obj["version"]) is int and obj["version"] == 1 and obj["profile"] == "text",
            "unknown text profile")
    require(obj["vocab"] == vocab.fingerprint, "text vocabulary mismatch", "incompatible")
    require(type(obj["rows"]) is list, "expected text rows")
    bounded(len(obj["rows"]), 0, MAX_RECORDS)
    size = 0
    for item in obj["rows"]:
        fields(item, "bytes normalized ids clusters offsets")
        raw = unhex(item["bytes"])
        size += len(raw)
        bounded(size, 0, MAX_BYTES)
        require(canonical(row(vocab, raw)) == canonical(item), "invalid text witness", "incompatible")
    return obj["rows"]
