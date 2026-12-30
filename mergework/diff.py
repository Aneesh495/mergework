"""The cache contract is per segment. A shared ID only proves piece identity."""
from .encode import encode, decode
from .files import require
from .vocab import BASE


def continuity(old, new):
    return (old.algorithm == new.algorithm == "bpe" and old.policy == new.policy
            and old.merges == new.merges[:len(old.merges)] and len(old.merges) <= len(new.merges))


def boundaries(vocab, ids):
    offsets = [0]
    for i in ids:
        offsets.append(offsets[-1] + len(vocab.pieces[i]))
    return offsets


def compare(old, new, raw):
    a, b = encode(old, raw), encode(new, raw)
    require(decode(old, a) == decode(new, b) == raw, "lossy encoding")
    x, y = boundaries(old, a), boundaries(new, b)
    common = sorted(set(x) & set(y))
    old_index = {v: i for i, v in enumerate(x)}
    new_index = {v: i for i, v in enumerate(y)}
    paths = []
    for start, end in zip(common, common[1:]):
        before = a[old_index[start]:old_index[end]]
        after = b[new_index[start]:new_index[end]]
        if before != after:
            paths.append(dict(span=[start, end], before=before, after=after))
    return dict(old=a, new=b, removed=sorted(set(x) - set(y)), added=sorted(set(y) - set(x)),
                paths=paths, byte_equal=True, reusable=continuity(old, new) and a == b)
