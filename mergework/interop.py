"""Hugging Face BPE subset using one Latin-1 scalar per byte."""
from .files import bounded, fields, require
from .vocab import BASE, SPECIAL, Vocab


def export_bpe(vocab):
    require(vocab.algorithm == "bpe" and vocab.policy == "identity", "expected identity BPE")
    names = [p.decode("latin1") if p else SPECIAL[i-256] for i, p in enumerate(vocab.pieces)]
    return dict(vocab={name: i for i, name in enumerate(names)},
                merges=[[names[a], names[b]] for a, b in vocab.merges])


def import_bpe(obj):
    fields(obj, "vocab merges")
    names = obj["vocab"]
    require(type(names) is dict and type(obj["merges"]) is list, "bad BPE model")
    bounded(len(names), BASE, 4096)
    require(all(type(v) is int for v in names.values()) and
            set(names.values()) == set(range(len(names))), "non-contiguous IDs")
    vocab = Vocab("bpe")
    for pair in obj["merges"]:
        require(type(pair) is list and len(pair) == 2 and
                all(type(p) is str and p in names for p in pair), "bad merge")
        vocab = vocab.append(*[names[p] for p in pair])
    require(export_bpe(vocab) == obj, "unsupported byte mapping")
    return vocab


def runtime(profile):
    from tokenizers import Tokenizer, decoders, models
    import_bpe(profile)
    tokenizer = Tokenizer(models.BPE(vocab=profile["vocab"],
                                merges=list(map(tuple, profile["merges"]))))
    tokenizer.decoder = decoders.Fuse()
    return tokenizer
