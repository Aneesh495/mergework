"""Reproducible fuzz cases, adversarial limits and contrastive timing."""
from collections import Counter
from random import Random
import resource
import sys
from time import perf_counter_ns

from mergework import audit, interop, reference as optimizer
from mergework.encode import Stream, decode, encode, reference
from mergework.files import Error, canonical, digest, require
from mergework.text import TextDecoder, inspect
from mergework.vocab import Vocab
from .plan import ADVERSARIAL, SEED


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def optimizer_oracles():
    from itertools import product
    from mergework.corpus import collect
    from mergework.train import bpe
    from mergework.unigram import unigram
    seen = []
    for width in range(1, 6):
        for values in product(b"ab", repeat=width):
            raw = bytes(values)
            corpus = collect([(2, [raw]), (1, [raw[::-1], b"ba"])])
            ranks = optimizer.rank_fit(corpus, 265)
            mass = optimizer.unigram_fit(corpus, 265)
            require(bpe(corpus, 265) == ranks and unigram(corpus, 265) == mass, "optimizer mismatch")
            seen.append([raw.hex(), ranks.fingerprint, mass.fingerprint])
    return dict(cases=len(seen), digest=digest(canonical(seen)))


def unicode_cases(rng):
    alphabets = ["a", "é", "e\u0301", "👩🏽‍💻", "🇯🇵", "👨‍👧", "नमस्ते", "가", "が", "كِ", "\r\n",
                 "\u0000", "\u202e", "\u200d", "　", "e\u0327\u0301"]
    for _ in range(512):
        parts = [rng.choice(alphabets) for _ in range(rng.randint(1, 32))]
        yield "".join(parts).encode()
    for code in [0x7f, 0x80, 0x7ff, 0x800, 0xd7ff, 0xe000, 0xffff, 0x10000, 0x10ffff]:
        yield chr(code).encode()


def fuzz(old, new, unigram):
    rng = Random(SEED)
    hf = interop.runtime(interop.export_bpe(new))
    cases = [bytes(range(256)), b"", b"\xff\xc0\x80", b"\xed\xa0\x80", b"\xf0\x9f"]
    cases += [rng.randbytes(rng.randrange(512)) for _ in range(2048)]
    cases += [("aéनमस्ते👩🏾‍💻e\u0301𐐀" * n).encode() for n in range(1, 64)]
    cases.extend(unicode_cases(rng))
    cases.extend([b"\x80", b"\xc1\x81", b"\xe0\x9f\xbf", b"\xf4\x90\x80\x80", b"\xf5\x80\x80\x80"])
    totals = Counter()
    nfc = Vocab("bpe", new.pieces, new.merges, policy="nfc")
    for raw in cases:
        for vocab in (old, new, unigram):
            ids = encode(vocab, raw)
            require(decode(vocab, ids) == raw, "roundtrip")
            if vocab.algorithm == "bpe":
                require(reference(vocab, raw) == ids, "rank oracle")
                stream = Stream(vocab)
                got = []
                for start in range(0, len(raw), 7):
                    got.extend(stream.feed(raw[start:start+7]))
                require(got + stream.feed(b"", final=True) == ids, "chunk mismatch")
            totals["roundtrips"] += 1
        path = hf.encode(raw.decode("latin1"))
        require(path.ids == encode(new, raw) and hf.decode(path.ids).encode("latin1") == raw, "HF path")
        totals["interop"] += 1
        try:
            text = raw.decode()
        except UnicodeDecodeError:
            try:
                TextDecoder(new).feed(encode(new, raw), final=True)
            except Error as exc:
                require(exc.code == "unicode", "wrong error")
                totals["invalid_utf8"] += 1
                continue
            raise ValueError("invalid UTF-8 accepted")
        decoder = TextDecoder(new)
        got = "".join(decoder.feed([i]) for i in encode(new, raw)) + decoder.feed([], final=True)
        result = inspect(new, text)
        require(got == text and result["ids"] == path.ids, "text path")
        totals["valid_utf8"] += 1
        normalized = inspect(nfc, text)
        replayed = audit.text_replay(nfc, raw)
        require(normalized["ids"] == replayed["ids"] and
                normalized["normalized"].encode().hex() == replayed["normalized"] and
                canonical(normalized["clusters"]) == canonical(replayed["clusters"]) and
                [t["norm"] for t in normalized["tokens"]] == replayed["offsets"], "NFC disagreement")
        totals["normalized"] += 1
    return dict(totals)


def rejected(fn):
    try:
        fn()
    except Error as exc:
        return exc.code
    raise ValueError("invalid artifact accepted")


def limits(vocab, out):
    wire = vocab.pack()
    errors = {"short": rejected(lambda: Vocab.unpack(wire[:9])),
              "trailing": rejected(lambda: Vocab.unpack(wire+b"x")),
              "checksum": rejected(lambda: Vocab.unpack(wire[:-1]+bytes([wire[-1]^1]))),
              "oversized": rejected(lambda: encode(vocab, b"x"*262145)),
              "surrogate": rejected(lambda: inspect(vocab, "\ud800")),
              "special": rejected(lambda: decode(vocab, [256]))}
    results = {}
    for name, raw in ADVERSARIAL.items():
        start = perf_counter_ns()
        ids = encode(vocab, raw)
        elapsed = perf_counter_ns() - start
        require(decode(vocab, ids) == raw, "stress roundtrip")
        from array import array
        values = array("H", ids)
        if sys.byteorder != "little":
            values.byteswap()
        (out/(name+".ids")).write_bytes(values.tobytes())
        results[name] = dict(bytes=len(raw), tokens=len(ids), ids=digest(canonical(ids)),
                             elapsed_ns=elapsed, rss=peak())
    from mergework.text import normalize
    exact = "a" + "\u0301" * 131071 + "b"
    start = perf_counter_ns()
    text, spans = normalize(exact, "nfc")
    elapsed = perf_counter_ns()-start
    errors["text_overflow"] = rejected(lambda: normalize(exact+"x", "nfc"))
    errors["expansion"] = rejected(lambda: normalize("\u0344"*100000, "nfc"))
    return dict(errors=errors, results=results, text=dict(raw=len(exact.encode()),
                normalized=len(text.encode()), clusters=len(spans), digest=digest(text.encode()), elapsed_ns=elapsed))


def metrics(vocab, rows):
    results, elapsed = [], []
    for raw in rows:
        start = perf_counter_ns()
        ids = encode(vocab, raw)
        elapsed.append(perf_counter_ns() - start)
        require(decode(vocab, ids) == raw, "metric roundtrip")
        results.append(ids)
    counts = Counter(i for ids in results for i in ids)
    size, total = sum(map(len, rows)), sum(counts.values())
    rare = sum(n for n in counts.values() if n == 1)
    return dict(records=len(rows), bytes=size, tokens=total, rare=rare, rare_rate=rare/total,
                bytes_per_token=size/total, times_ns=elapsed, paths=results, rss=peak())
