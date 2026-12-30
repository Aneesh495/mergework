"""Check the independent Rust implementation against real Python vocabulary wires."""
from pathlib import Path
import json
import math
import subprocess
import tempfile
from random import Random

from mergework import audit, encode, interop, text, diff, transduce
from mergework.files import require
from mergework.vocab import Vocab
from mergework.corpus import collect
from mergework.train import bpe
from mergework.unigram import unigram
from . import plan

BIN = plan.ROOT / "native/target/release/mw-native"


def invoke(operation, path, data=b"", reject=False, extra=()):
    result = subprocess.run([BIN, operation, path, *extra], input=data, capture_output=True, timeout=20)
    if reject:
        require(result.returncode == 2 and not result.stdout, "unsafe native result")
        return result.stderr
    require(result.returncode == 0, result.stderr.decode())
    return result.stdout


def inspect_path(file, vocab, raw):
    value = json.loads(invoke("inspect", file, raw))
    path = encode.encode(vocab, raw)
    require(value["ids"] == path and value["offsets"] == audit.offsets(vocab, path), "trace offsets")
    trace = []
    encode.encode(vocab, raw, trace=trace)
    require(len(value["steps"]) == len(trace), "trace length")
    for step, expected in zip(value["steps"], trace):
        token, start, end = expected[:3]
        if vocab.algorithm == "bpe":
            require(step == dict(kind="merge", rank=token, start=start, end=end,
                                 parents=list(vocab.merges[token - 260])), "rank trace")
        else:
            require(step["kind"] == "path" and step["token"] == token and
                    step["start"] == start and step["end"] == end and
                    math.isclose(step["cost"], expected[3], rel_tol=1e-12), "Viterbi trace")
    return value


def check_text(file, vocab):
    samples = ["", "A<eos>B<mask>", "e\u0301𐐀", "नमस्ते", "👩🏾‍💻", "🇫🇷", "가", "a\r\nb",
               "क्‍ष", "क्", "a\u0327\u0301", "e\u0301 <pad> こ", "<bos><mask><eos>"]
    checked = 0
    for value in samples:
        for route in (False, True):
            extra = ("--specials",) if route else ()
            actual = json.loads(invoke("text", file, value.encode(), extra=extra))
            expected = text.inspect(vocab, value, route=route)
            expected.pop("trace")
            for token in expected["tokens"]:
                token.pop("hex")
            require(actual == json.loads(json.dumps(expected)), "text projection mismatch")
            checked += 1
    for invalid in (b"\x80", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\xe2\x82"):
        invoke("text", file, invalid, reject=True)
    if vocab.policy == "nfc":
        invoke("text", file, ("\u0344" * 100000).encode(), reject=True)
    return checked


def check_migration(root, a, b, cases):
    src, dest = root/"source", root/"target"
    src.write_bytes(a.pack())
    dest.write_bytes(b.pack())
    compatible = diff.continuity(a, b)
    profile = json.loads(invoke("compat", src, extra=(dest,)))
    prefix = next((i for i, pair in enumerate(zip(a.pieces, b.pieces))
                   if pair[0] != pair[1]), min(len(a.pieces), len(b.pieces)))
    require(profile == dict(old_size=len(a.pieces), new_size=len(b.pieces), preserved_prefix=prefix,
                            same_algorithm=a.algorithm == b.algorithm, same_policy=a.policy == b.policy,
                            append_only=compatible, identical=a == b), "native compatibility")
    for raw in cases:
        result = json.loads(invoke("compare", src, raw, extra=(dest,)))
        expected = diff.compare(a, b, raw)
        require(result["diff"] == expected, "native boundaries")
        audit.check_diff(a, b, raw, result["diff"], compatible)
        path = json.dumps(expected["old"]).encode()
        flags = (dest,) if compatible else (dest, "--reencode")
        translated = json.loads(invoke("transduce", src, path, extra=flags))
        require(translated == result, "native transduction")
        reference = transduce.transduce(a, b, expected["old"], reencode=True)
        require(all(result[name] == reference[name] for name in
                    ("diff", "source_offsets", "target_offsets", "needs_repair")), "path semantics")
        if not compatible:
            invoke("transduce", src, path, extra=(dest,), reject=True)
    invoke("transduce", src, b"[257]", extra=(dest, "--reencode"), reject=True)
    return len(cases)


def verify():
    train, held = plan.shards()
    corpus = collect([(weight, train[lang]) for lang, weight in zip(plan.LANG, plan.NEW)])
    vocabs = [bpe(corpus, 320), unigram(corpus, 320), Vocab("bpe").append(97, 97).append(260, 260)]
    rand = Random(plan.SEED)
    cases = [b"", b"aaaaaaa", bytes(range(256)), b"\xed\xa0\x80", b"\x00\xff"]
    cases += [rand.randbytes(rand.randint(1, 512)) for _ in range(96)]
    cases += plan.flatten(held)
    total = text_cases = hf_cases = 0
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/"vocab"
        for vocab in vocabs:
            wire = vocab.pack()
            file.write_bytes(wire)
            info = json.loads(invoke("info", file))
            require(info == dict(algorithm=vocab.algorithm, policy=vocab.policy,
                                 size=len(vocab.pieces), vocab=vocab.fingerprint), "native ABI")
            text_cases += check_text(file, vocab)
            for raw in cases[:8] + cases[-8:]:
                inspect_path(file, vocab, raw)
            hf = interop.runtime(interop.export_bpe(vocab)) if vocab.algorithm == "bpe" else None
            all_paths = []
            for raw in cases:
                result = invoke("encode", file, raw)
                path = json.loads(result)
                all_paths.append(path)
                require(path == audit.replay(vocab, raw) == encode.encode(vocab, raw), "native path")
                require(invoke("decode", file, result) == raw, "native roundtrip")
                if hf:
                    require(hf.encode(raw.decode("latin1")).ids == path, "HF path")
                    hf_cases += 1
                total += 1
            batch = json.dumps([raw.hex() for raw in cases]).encode()
            require(json.loads(invoke("batch", file, batch)) == all_paths, "native batch mismatch")
            for bad in (b'["A0"]', b'["0"]', b'[null]', b'["00",false]', b'{"a":"00"}'):
                invoke("batch", file, bad, reject=True)
            if vocab.algorithm == "bpe":
                for raw in (b"", b"aaaaaaa", b"\xff\xff", bytes(range(256)), cases[-1], b"a"*262144):
                    for chunk in (1, 17, 4096):
                        path = json.loads(invoke("stream", file, raw, extra=(str(chunk),)))
                        require(path == encode.encode(vocab, raw), "native stream mismatch")
                invoke("stream", file, b"ab", extra=("0",), reject=True)
                invoke("stream", file, b"x"*262145, reject=True)
            else:
                invoke("stream", file, b"ab", reject=True)
            invoke("decode", file, b"[257]", reject=True)
            invoke("decode", file, b"[65535]", reject=True)
            invoke("encode", file, b"x"*262145, reject=True)
            for invalid in (wire[:-1], wire+b"x", b"invalid", wire[:9]+b"x"+wire[10:]):
                file.write_bytes(invalid)
                invoke("info", file, reject=True)
    nfc = Vocab("bpe", vocabs[0].pieces, vocabs[0].merges, policy="nfc")
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/"nfc"
        file.write_bytes(nfc.pack())
        text_cases += check_text(file, nfc)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = Vocab("bpe")
        migration_cases = 0
        for a, b in ((source, vocabs[0]), (vocabs[0], source), (vocabs[0], vocabs[1]),
                     (vocabs[0], nfc), (vocabs[2], vocabs[0]), (vocabs[0], vocabs[0])):
            migration_cases += check_migration(root, a, b, cases[:20] + cases[-32:])
        (root/"source").write_bytes(vocabs[2].pack())
        invoke("transduce", root/"source", b"[97,97]", extra=(root/"target", "--reencode"), reject=True)
    print(json.dumps(dict(native_roundtrips=total, vocabularies=len(vocabs),
                          migration_cases=migration_cases,
                          text_cases=text_cases, hf_cases=hf_cases)))


if __name__ == "__main__":
    verify()
