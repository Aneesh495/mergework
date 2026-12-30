"""Bounded BPE training over verified shards.

The disk spool is ephemeral. A checkpoint is a rank journal that can be
reconstructed solely from the manifest, the starting vocabulary and its
recorded decisions. A resume validates those decisions before publishing.
"""
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import pairwise
from multiprocessing import get_context
from pathlib import Path
import time

from . import shards, spool
from .files import bounded, canonical, digest, fields, parse, read, require, single_writer, write
from .limits import Guard
from .vocab import MAX_PIECE, MAX_SIZE, Vocab

MAX_CANDIDATES = 262_144
MAX_WORK = 256 * 1024 * 1024
MAX_WORKERS = 4
MAX_SECONDS = 600
MAX_JOURNAL = 2 * 1024 * 1024


@dataclass(frozen=True)
class Options:
    size: int
    workers: int = 1
    seconds: int = 180
    work: int = MAX_WORK

    def check(self, base, manifest):
        bounded(self.size, len(base.pieces), MAX_SIZE)
        bounded(self.workers, 1, MAX_WORKERS)
        bounded(self.seconds, 1, MAX_SECONDS)
        bounded(self.work, 1, MAX_WORK)
        bounded(manifest["bytes"], 1, shards.MAX_BYTES)
        bounded(manifest["records"], 1, shards.MAX_RECORDS)
        # Include the record headers, even when most rows are empty.
        cost = (manifest["bytes"] + manifest["records"]) * (self.size - len(base.pieces))
        require(cost <= self.work, "training work exceeds budget", "budget")


def count_block(rows):
    counts = Counter()
    for weight, ids in rows:
        for edge in pairwise(ids):
            counts[edge] += weight
    return counts


def reduce_blocks(blocks, pool, workers, check):
    """Throttle queue depth and reduce in record order, independent of completion order."""
    total = Counter()
    pending = deque()

    def fold(partial):
        check()
        total.update(partial)
        bounded(len(total), 0, MAX_CANDIDATES)

    for rows in blocks:
        check()
        if pool is None:
            fold(count_block(rows))
        else:
            if len(pending) >= workers:
                fold(pending.popleft().result())
            pending.append(pool.submit(count_block, rows))
    while pending:
        fold(pending.popleft().result())
    return total


def winner(vocab, counts):
    known = set(vocab.pieces)
    best = None
    for pair, count in counts.items():
        a, b = pair
        piece = vocab.pieces[a] + vocab.pieces[b]
        if piece in known or len(piece) > MAX_PIECE:
            continue
        candidate = (-count, pair)
        if best is None or candidate < best:
            best = candidate
    return best[1] if best else None


def job_config(manifest, base, size):
    return dict(version=1, algorithm="disk-bpe", manifest=digest(canonical(manifest)),
                corpus=manifest["corpus"], base=base.fingerprint, size=size)


def save_state(path, config, history, vocab):
    payload = dict(config=config, history=history, vocab=vocab.fingerprint)
    data = canonical(dict(payload=payload, checksum=digest(canonical(payload))))
    bounded(len(data), 1, MAX_JOURNAL)
    write(path, data, replace=True)


def load_state(path, config, initial):
    envelope = fields(parse(read(path, MAX_JOURNAL)), "payload checksum")
    body = fields(envelope["payload"], "config history vocab")
    require(envelope["checksum"] == digest(canonical(body)) and
            canonical(body["config"]) == canonical(config), "checkpoint identity mismatch", "resume")
    require(type(body["history"]) is list, "invalid rank journal", "resume")
    bounded(len(body["history"]), 0, config["size"] - initial)
    return body


def learn(segments, base, config, options, state, restored, stop, check):
    vocab = base
    history = []
    prefix = restored["history"] if restored else []
    limit = stop if stop is not None else options.size
    bounded(limit, len(base.pieces) + len(prefix), options.size)
    if restored and not prefix:
        require(restored["vocab"] == base.fingerprint, "incorrect base fingerprint", "resume")
    if options.workers > 1:
        executor = ProcessPoolExecutor(options.workers, mp_context=get_context("spawn"))
    else:
        executor = nullcontext()
    with executor as pool:
        while len(vocab.pieces) < limit:
            counts = reduce_blocks(segments.blocks(), pool, options.workers, check)
            pair = winner(vocab, counts)
            if pair is None:
                break
            rank = len(vocab.pieces)
            count = counts[pair]
            del counts
            next_vocab = vocab.append(*pair)
            removed, changed = segments.apply(pair, rank)
            check()
            entry = dict(rank=rank, left=pair[0], right=pair[1], count=count,
                         replacements=removed, records=changed, tokens=segments.tokens,
                         weighted_tokens=segments.weighted)
            if len(history) < len(prefix):
                require(canonical(prefix[len(history)]) == canonical(entry),
                        "replayed rank differs from journal", "resume")
                if len(history) + 1 == len(prefix):
                    require(restored["vocab"] == next_vocab.fingerprint,
                            "replayed vocabulary differs", "resume")
            history.append(entry)
            vocab = next_vocab
            if state and len(history) > len(prefix):
                save_state(state, config, history, vocab)
    require(len(history) >= len(prefix), "journal extends past available ranks", "resume")
    return vocab, history


def train(manifest, output, options, *, base=None, state=None, resume=False, stop=None):
    manifest, output = Path(manifest), Path(output)
    require(not (resume or stop is not None) or state, "checkpoint path required")
    require(not output.exists(), "output already exists")
    if state:
        state = Path(state)
        require(state.resolve() not in (output.resolve(), manifest.resolve()), "state aliases output or input")
        require(resume or not state.exists(), "state already exists, use --resume", "resume")
    expected, entries = shards.load(manifest)
    base = base or Vocab("bpe", policy=expected["policy"])
    require(base.algorithm == "bpe" and base.policy == expected["policy"], "incompatible base")
    options.check(base, expected)
    config = job_config(expected, base, options.size)
    if stop is not None:
        bounded(stop, len(base.pieces)+1, options.size)
    if state:
        for shard in entries:
            require(state.resolve() != (manifest.parent/shard.path).resolve(), "state aliases shard")
    start = time.monotonic()

    def check():
        require(time.monotonic()-start < options.seconds, "trainer time budget exhausted", "budget")

    guard = Guard(output.parent)
    # Two generations plus the atomic journal and vocabulary publication.
    reserve = 4 * expected["bytes"] + 10 * expected["records"] + 2 * MAX_JOURNAL
    guard.check(reserve)
    with single_writer(state or output):
        require(not output.exists(), "output already exists")
        if state:
            require(not state.is_symlink() and (resume or not state.exists()), "invalid state path")
        restored = load_state(state, config, len(base.pieces)) if resume else None
        with spool.staged(manifest, base, output.parent) as (rows, actual):
            require(canonical(actual) == canonical(expected), "manifest changed while reading", "source")
            check()
            initial = rows.tokens
            vocab, history = learn(rows, base, config, options, state, restored, stop, check)
            paused = stop is not None and stop == len(vocab.pieces) and stop < options.size
            result = dict(version=1, status="paused" if paused else "complete", config=config,
                          records=rows.rows, bytes=actual["bytes"], size=len(vocab.pieces),
                          initial_tokens=initial, tokens=rows.tokens, weighted_tokens=rows.weighted,
                          scratch_peak=rows.peak, workers=options.workers, history=history,
                          vocab=vocab.fingerprint)
            guard.check()
            if not paused:
                write(output, vocab.pack())
            return result
