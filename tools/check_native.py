"""Check the independent Rust implementation against real Python vocabulary wires."""
from pathlib import Path
import json
import subprocess
import tempfile
from random import Random

from mergework import audit, encode
from mergework.files import require
from mergework.vocab import Vocab
from mergework.corpus import collect
from mergework.train import bpe
from mergework.unigram import unigram
from . import plan

BIN = plan.ROOT / "native/target/release/mw-native"


def invoke(operation, path, data=b"", reject=False):
    result = subprocess.run([BIN, operation, path], input=data, capture_output=True, timeout=20)
    if reject:
        require(result.returncode == 2 and not result.stdout, "unsafe native result")
        return result.stderr
    require(result.returncode == 0, result.stderr.decode())
    return result.stdout


def verify():
    train, held = plan.shards()
    corpus = collect([(weight, train[lang]) for lang, weight in zip(plan.LANG, plan.NEW)])
    vocabs = [bpe(corpus, 320), unigram(corpus, 320), Vocab("bpe").append(97, 97).append(260, 260)]
    rand = Random(plan.SEED)
    cases = [b"", b"aaaaaaa", bytes(range(256)), b"\xed\xa0\x80", b"\x00\xff"]
    cases += [rand.randbytes(rand.randint(1, 512)) for _ in range(96)]
    cases += plan.flatten(held)
    total = 0
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/"vocab"
        for vocab in vocabs:
            wire = vocab.pack()
            file.write_bytes(wire)
            info = json.loads(invoke("info", file))
            require(info == dict(algorithm=vocab.algorithm, policy=vocab.policy,
                                 size=len(vocab.pieces), vocab=vocab.fingerprint), "native ABI")
            for raw in cases:
                result = invoke("encode", file, raw)
                path = json.loads(result)
                require(path == audit.replay(vocab, raw) == encode.encode(vocab, raw), "native path")
                require(invoke("decode", file, result) == raw, "native roundtrip")
                total += 1
            invoke("decode", file, b"[257]", reject=True)
            invoke("decode", file, b"[65535]", reject=True)
            invoke("encode", file, b"x"*262145, reject=True)
            for invalid in (wire[:-1], wire+b"x", b"invalid", wire[:9]+b"x"+wire[10:]):
                file.write_bytes(invalid)
                invoke("info", file, reject=True)
    print(json.dumps(dict(native_roundtrips=total, vocabularies=len(vocabs))))


if __name__ == "__main__":
    verify()
