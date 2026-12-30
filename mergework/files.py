"""Bounded, canonical artifacts. A completed rename is the commit point."""
from __future__ import annotations

import hashlib
import fcntl
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile

MAX_FILE = 16 * 1024 * 1024
MAX_INPUT = 262144


class Error(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def require(ok, message, code="invalid"):
    if not ok:
        raise Error(code, message)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("ascii")


def parse(data: bytes):
    require(len(data) <= MAX_FILE, "artifact exceeds limit", "budget")
    try:
        value = json.loads(data)
        require(canonical(value) == data, "expected canonical JSON")
        return value
    except (ValueError, TypeError, RecursionError, OverflowError) as exc:
        raise Error("format", "invalid canonical JSON") from exc


def fields(value, names):
    require(type(value) is dict and value.keys() == set(names.split()), "unexpected fields")
    return value


def bounded(value, lo, hi):
    require(type(value) is int and lo <= value <= hi, "integer outside supported range", "budget")
    return value


def unhex(value):
    require(type(value) is str, "expected hex string")
    try:
        data = bytes.fromhex(value)
    except ValueError as exc:
        raise Error("format", "invalid hex") from exc
    require(data.hex() == value, "expected lowercase hex")
    return data


def read(path, cap=MAX_FILE):
    with open(path, "rb") as stream:
        data = stream.read(cap + 1)
    require(len(data) <= cap, "file exceeds limit", "budget")
    return data


@contextmanager
def single_writer(path):
    """Lock the containing directory, which survives checkpoint replacement."""
    fd = os.open(Path(path).parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Error("busy", "another checkpoint writer owns this directory") from exc
        yield
    finally:
        os.close(fd)


def write(path, data, *, replace=False):
    require(len(data) <= MAX_FILE, "output exceeds limit", "budget")
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".mw-") as scratch:
        tmp = Path(scratch) / "pending"
        with tmp.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
