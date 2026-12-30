"""Text cache rows carry raw provenance and a normalization witness."""
from .corpus import MAX_BYTES, MAX_RECORDS
from .files import Error, bounded, canonical, digest, fields, parse, require, unhex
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


def migrate_text(old, new, data, mode):
    from .cache import note_action
    from .diff import compare, continuity
    compatible = continuity(old, new)
    require(compatible or mode == "reencode", "explicit reencode required", "incompatible")
    rows = unpack(old, data)
    diffs, ranges, target_rows = [], [], []
    for i, before in enumerate(rows):
        raw = unhex(before["bytes"])
        after = row(new, raw)
        target_rows.append(after)
        same = before["normalized"] == after["normalized"]
        if same:
            diff = compare(old, new, unhex(before["normalized"]))
        else:
            # Offsets live in different coordinate systems after normalization.
            diff = dict(old=before["ids"], new=after["ids"], byte_equal=False, reusable=False,
                        removed=None, added=None, paths=None)
        diff["raw_equal"] = True
        diff["normalization_changed"] = not same
        require(mode != "reuse" or diff["reusable"], "stale text segment", "incompatible")
        action = "reuse" if mode != "reencode" and diff["reusable"] else "reencode"
        note_action(ranges, i, action)
        diffs.append(diff)
    target = canonical(dict(version=1, profile="text", vocab=new.fingerprint, rows=target_rows))
    proof = dict(version=2, profile="text", old=old.fingerprint, new=new.fingerprint,
                 source=digest(data), target=digest(target), mode=mode,
                 append_only=compatible, ranges=ranges, diffs=diffs)
    return target, proof
