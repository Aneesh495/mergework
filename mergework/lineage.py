"""A vocabulary receipt binds the rank table to the original weighted shards."""
from . import receipt
from .files import bounded, canonical, digest, fields, require
from .train import bpe
from .unigram import unigram
from .vocab import BASE, Vocab


def describe(vocab, corpus, requested, parent):
    require(parent is None or vocab.algorithm == "bpe", "unigram cannot inherit ranks")
    bounded(requested, len(vocab.pieces), 4096)
    return dict(version=1, kind="training", algorithm=vocab.algorithm, policy=vocab.policy,
                size=requested, actual=len(vocab.pieces), corpus=corpus.fingerprint,
                records=corpus.records, bytes=corpus.size, artifact=digest(vocab.pack()),
                parent=parent.fingerprint if parent else None, prefix=len(parent.pieces) if parent else BASE)


def attest(vocab, corpus, requested, key, parent=None):
    return receipt.sign(describe(vocab, corpus, requested, parent), key)


def audit(vocab, corpus, signed, public, parent=None):
    claimed = receipt.verify(signed, public)
    fields(claimed, "version kind algorithm policy size actual corpus records bytes artifact parent prefix")
    expected = describe(vocab, corpus, claimed["size"], parent)
    require(canonical(claimed) == canonical(expected), "training identity mismatch")
    if vocab.algorithm == "bpe":
        initial = parent or Vocab("bpe", policy=vocab.policy)
        fitted = bpe(corpus, claimed["size"], base=initial)
    else:
        fitted = unigram(corpus, claimed["size"], policy=vocab.policy)
    require(fitted.pack() == vocab.pack(), "training replay mismatch")
    return expected
