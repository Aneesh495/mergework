"""Resumable BPE over an immutable source. Checkpoints cover output and input."""
from pathlib import Path

from .encode import Stream, decode
from .files import MAX_INPUT, bounded, canonical, digest, fields, parse, read, require, write


def snapshot(stream, raw, ids):
    cursor = stream.count
    return dict(version=1, vocab=stream.vocab.fingerprint, input=digest(raw), cursor=cursor,
                emitted=ids, pending=sorted(stream.pending.items()))


def restore(vocab, raw, state):
    doc = fields(parse(read(state)), "snapshot checksum")
    value = fields(doc["snapshot"], "version vocab input cursor emitted pending")
    require(digest(canonical(value)) == doc["checksum"], "stream checksum", "resume")
    cursor = bounded(value["cursor"], 0, len(raw))
    stream = Stream(vocab)
    ids = stream.feed(raw[:cursor])
    require(canonical(snapshot(stream, raw, ids)) == canonical(value), "changed stream prefix", "resume")
    return stream, ids


def encode_file(vocab, path, output, *, chunk=4096, state=None, restart=False, pause=None):
    bounded(chunk, 1, MAX_INPUT)
    raw = read(path, MAX_INPUT)
    if pause is not None:
        bounded(pause, 1, len(raw))
    require(state or not (restart or pause), "stream resume requires --state")
    require(not Path(output).exists(), "output already exists")
    if state:
        require(Path(state).resolve() not in (Path(path).resolve(), Path(output).resolve()),
                "stream checkpoint aliases input or output")
        require(restart or not Path(state).exists(), "stream state already exists", "resume")
    stream, ids = restore(vocab, raw, state) if restart else (Stream(vocab), [])
    end = pause or len(raw)
    saved = stream.count
    require(end >= stream.count, "pause precedes checkpoint")
    for pos in range(stream.count, end, chunk):
        ids.extend(stream.feed(raw[pos:min(end, pos+chunk)]))
        if state and (stream.count - saved >= 4096 or stream.count == end):
            saved = stream.count
            value = snapshot(stream, raw, ids)
            write(state, canonical(dict(snapshot=value, checksum=digest(canonical(value)))), replace=True)
    if pause and pause < len(raw):
        return dict(status="paused", emitted=len(ids), cursor=stream.count)
    ids.extend(stream.feed(b"", final=True))
    require(decode(vocab, ids) == raw, "stream output lost bytes")
    record = dict(version=1, vocab=vocab.fingerprint, bytes=raw.hex(), ids=ids)
    write(output, canonical(record))
    return dict(tokens=len(ids), bytes=len(raw), digest=digest(canonical(record)))
