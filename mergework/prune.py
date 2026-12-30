"""Prune a persistent segmentation cache while keeping every source record.

Rows stay ordered. Repeated bytes share the retained path. Eviction drops
only derived IDs; rebuilding the full cache is always a controlled replay.
"""
from collections import Counter
from fractions import Fraction

from .cache import unpack
from .files import MAX_FILE, bounded, canonical, digest, fields, parse, require, unhex
from .corpus import MAX_BYTES, MAX_RECORDS
from .encode import encode


def prune(vocab, data, budget):
    bounded(budget, 0, MAX_FILE)
    rows = unpack(vocab, data)
    counts = Counter(row["bytes"] for row in rows)
    paths = {row["bytes"]: row["ids"] for row in rows}
    cost = {key: len(canonical(value)) for key, value in paths.items()}
    priorities = sorted(paths, key=lambda k: (-Fraction(len(k)*counts[k], cost[k]), k))
    retained = {}
    used = 0
    for raw in priorities:
        if used + cost[raw] <= budget:
            retained[raw] = paths[raw]
            used += cost[raw]
    return canonical(dict(version=1, vocab=vocab.fingerprint, source=digest(data),
                          budget=budget, used=used, rows=[r["bytes"] for r in rows],
                          retained=retained))


def materialize(vocab, data):
    obj = fields(parse(data), "version vocab source budget used rows retained")
    require(type(obj["version"]) is int and obj["version"] == 1 and
            obj["vocab"] == vocab.fingerprint, "incompatible pruned cache", "incompatible")
    require(type(obj["rows"]) is list and type(obj["retained"]) is dict, "bad prune index")
    bounded(len(obj["rows"]), 0, MAX_RECORDS)
    bounded(obj["budget"], 0, MAX_FILE)
    bounded(obj["used"], 0, obj["budget"])
    paths = {}
    size = 0
    rows = []
    for key in obj["rows"]:
        raw = unhex(key)
        size += len(raw)
        bounded(size, 0, MAX_BYTES)
        if key not in paths:
            path = encode(vocab, raw)
            if key in obj["retained"]:
                require(canonical(path) == canonical(obj["retained"][key]), "stale retained path")
            paths[key] = path
        rows.append(dict(bytes=key, ids=paths[key]))
    require(obj["retained"].keys() <= paths.keys(), "orphaned retained path")
    require(obj["used"] == sum(len(canonical(path)) for path in obj["retained"].values()),
            "wrong cache size")
    restored = canonical(dict(version=1, profile="bytes", vocab=vocab.fingerprint, rows=rows))
    require(digest(restored) == obj["source"], "cache identity mismatch")
    return restored
