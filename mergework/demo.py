from pathlib import Path

from . import cache, model
from .corpus import collect
from .diff import compare
from .files import canonical, write
from .train import bpe


def demo(directory):
    out = Path(directory)
    out.mkdir()
    data = [b"rain in Spain", b"train in rain", b"rain", b"zz"]
    old = bpe(collect([(1, data)]), 263)
    new = bpe(collect([(5, [b"rain", b"train"]), (1, data)]), 269, base=old)
    source = cache.pack(old, data)
    weights = model.init(old, 7)
    model.fit(weights, cache.unpack(old, source), 24)
    saved = model.pack(old, weights, 24)
    target, proof = cache.migrate(old, new, source)
    grown = model.expand(old, new, saved)
    for name, blob in (("old.mw", old.pack()), ("new.mw", new.pack()),
                       ("old.cache", source), ("new.cache", target),
                       ("old.model", saved), ("new.model", grown), ("proof.json", canonical(proof))):
        write(out / name, blob)
    return dict(example=compare(old, new, data[0]), ranges=proof["ranges"])
