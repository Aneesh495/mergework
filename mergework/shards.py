"""Versioned, relocatable corpus manifests with byte and record identities."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import stat

from .files import Error, MAX_INPUT, bounded, canonical, digest, fields, parse, read, require, write
from .text import normalize

MAX_SHARDS = 256
MAX_RECORDS = 200_000
MAX_BYTES = 16 * 1024 * 1024
MAX_MANIFEST = 256 * 1024


@dataclass(frozen=True)
class Shard:
    path: str
    language: str
    weight: int

    def __post_init__(self):
        require(type(self.path) is str and 0 < len(self.path) <= 512, "bad shard path")
        parts = self.path.split("/")
        require(all(p not in ("", ".", "..") and "\0" not in p for p in parts), "unsafe shard path")
        require(type(self.language) is str and re.fullmatch(r"[a-zA-Z0-9_-]{1,32}", self.language),
                "bad language label")
        bounded(self.weight, 1, 100)


def spec(value):
    lang, delim, rest = value.partition(":")
    weight, sep, path = rest.partition(":")
    require(delim and sep and weight.isascii() and weight.isdigit(), "expected LANGUAGE:WEIGHT:PATH")
    return Shard(path, lang, int(weight))


def open_shard(root, name):
    """Resolve each component below the manifest directory without following links."""
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        parts = name.split("/")
        for component in parts[:-1]:
            child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
        leaf = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    finally:
        os.close(fd)
    stream = os.fdopen(leaf, "rb")
    if not stat.S_ISREG(os.fstat(leaf).st_mode):
        stream.close()
        raise Error("input", "expected regular file")
    return stream


def normalized_line(raw, policy):
    if policy == "identity":
        return raw
    try:
        value = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise Error("unicode", "invalid UTF-8 in text shard") from exc
    return normalize(value, policy)[0].encode()


def scan(root, shards, policy, consume=None):
    """The corpus digest is independent of shard layout, but sensitive to record order."""
    bounded(len(shards), 1, MAX_SHARDS)
    require(policy in ("identity", "nfc"), "invalid policy")
    identities = set()
    stream = hashlib.sha256()
    domains = defaultdict(lambda: dict(records=0, bytes=0, weighted_bytes=0))
    total = size = disk = 0
    entries = []
    for shard in shards:
        file_hash = hashlib.sha256()
        records = data_bytes = file_bytes = 0
        with open_shard(root, shard.path) as src:
            st = os.fstat(src.fileno())
            identity = st.st_dev, st.st_ino
            require(identity not in identities, "duplicate shard file")
            identities.add(identity)
            bounded(disk + st.st_size, 0, MAX_BYTES + MAX_RECORDS)
            while line := src.readline(MAX_INPUT + 2):
                disk += len(line)
                file_bytes += len(line)
                bounded(disk, 0, MAX_BYTES + MAX_RECORDS)
                file_hash.update(line)
                raw = line.removesuffix(b"\n")
                bounded(len(raw), 0, MAX_INPUT)
                row = normalized_line(raw, policy)
                total += 1
                records += 1
                data_bytes += len(row)
                size += len(row)
                bounded(total, 1, MAX_RECORDS)
                bounded(size, 0, MAX_BYTES)
                stream.update(len(row).to_bytes(4, "little"))
                stream.update(bytes([shard.weight]))
                stream.update(row)
                if consume:
                    consume(total - 1, shard, row)
        require(records, "empty shard")
        group = domains[shard.language]
        group["records"] += records
        group["bytes"] += data_bytes
        group["weighted_bytes"] += data_bytes * shard.weight
        entries.append(dict(path=shard.path, language=shard.language, weight=shard.weight,
                            sha256=file_hash.hexdigest(), file_bytes=file_bytes,
                            records=records, bytes=data_bytes))
    require(size, "empty corpus")
    return dict(version=1, policy=policy, corpus=stream.hexdigest(), shards=entries,
                domains=dict(domains), records=total, bytes=size)


def freeze(path, shards, policy="identity"):
    path = Path(path)
    manifest = scan(path.parent, shards, policy)
    data = canonical(manifest)
    bounded(len(data), 1, MAX_MANIFEST)
    write(path, data)
    return dict(manifest=digest(data), **manifest)


def load(path):
    raw = read(path, MAX_MANIFEST)
    obj = fields(parse(raw), "version policy corpus shards domains records bytes")
    require(type(obj["version"]) is int and obj["version"] == 1, "unsupported manifest")
    require(type(obj["shards"]) is list, "expected ordered shards")
    bounded(len(obj["shards"]), 1, MAX_SHARDS)
    shards = []
    for entry in obj["shards"]:
        fields(entry, "path language weight sha256 file_bytes records bytes")
        shards.append(Shard(entry["path"], entry["language"], entry["weight"]))
    return obj, shards


def verify(path, consume=None):
    obj, shards = load(path)
    actual = scan(Path(path).parent, shards, obj["policy"], consume)
    require(canonical(obj) == canonical(actual), "manifest differs from current inputs", "source")
    return actual
