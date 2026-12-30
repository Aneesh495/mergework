"""Persist record boundaries and validate cached paths against their source."""
from .diff import compare, continuity
from .encode import encode, decode
from .files import bounded, canonical, digest, fields, parse, require, unhex


def pack(vocab, records):
    rows = []
    total = 0
    for raw in records:
        bounded(len(rows), 0, 8191)
        total += len(raw)
        bounded(total, 0, 524288)
        rows.append(dict(bytes=raw.hex(), ids=encode(vocab, raw)))
    return canonical(dict(version=1, profile="bytes", vocab=vocab.fingerprint, rows=rows))


def unpack(vocab, data):
    obj = fields(parse(data), "version profile vocab rows")
    require(type(obj["version"]) is int and obj["version"] == 1 and obj["profile"] == "bytes",
            "unknown cache profile")
    require(obj["vocab"] == vocab.fingerprint, "cache vocabulary mismatch", "incompatible")
    require(type(obj["rows"]) is list, "bad rows")
    total = 0
    bounded(len(obj["rows"]), 0, 8192)
    for row in obj["rows"]:
        fields(row, "bytes ids")
        raw = unhex(row["bytes"])
        total += len(raw)
        bounded(total, 0, 524288)
        ids = row["ids"]
        require(type(ids) is list and len(ids) <= len(raw), "bad cache path")
        require(decode(vocab, ids) == raw and encode(vocab, raw) == ids,
                "cache path fails source replay", "incompatible")
    return obj["rows"]


def note_action(ranges, index, action):
    if ranges and ranges[-1]["action"] == action:
        ranges[-1]["end"] += 1
    else:
        ranges.append(dict(start=index, end=index+1, action=action))


def migrate(old, new, data, *, mode="repair"):
    require(mode in ("reuse", "repair", "reencode"), "unknown migration mode")
    obj = parse(data)
    if type(obj) is dict and obj.get("profile") == "text":
        from .textcache import migrate_text
        return migrate_text(old, new, data, mode)
    compatible = continuity(old, new)
    require(compatible or mode == "reencode", "explicit reencode required", "incompatible")
    rows = unpack(old, data)
    diffs = []
    ranges = []
    for index, row in enumerate(rows):
        raw = unhex(row["bytes"])
        diff = compare(old, new, raw)
        require(mode != "reuse" or diff["reusable"], "stale segment", "incompatible")
        action = "reuse" if mode != "reencode" and diff["reusable"] else "reencode"
        note_action(ranges, index, action)
        diffs.append(diff)
        row["ids"] = diff["new"]
    target = canonical(dict(version=1, profile="bytes", vocab=new.fingerprint, rows=rows))
    receipt = dict(version=1, old=old.fingerprint, new=new.fingerprint, source=digest(data),
                   target=digest(target), mode=mode, append_only=compatible, ranges=ranges, diffs=diffs)
    return target, receipt
