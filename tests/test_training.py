from pathlib import Path
from random import Random
import tempfile
import unittest

from mergework.corpus import collect
from mergework.encode import Stream, decode, encode, reference, sample
from mergework.files import Error, canonical, parse, digest, single_writer
from mergework.train import bpe, slow_bpe
from mergework.unigram import exhaustive, posterior, unigram
from mergework.vocab import Vocab


class Training(unittest.TestCase):
    def test_independent_optimizers(self):
        from mergework.reference import rank_fit, unigram_fit
        for inputs in ([b"banana", b"band"], [b"xy", b"yx"], [b"ab", b"aa", b"a"], [b"abc", b"abc"]):
            corpus = collect([(3, inputs)])
            self.assertEqual(rank_fit(corpus, 266), bpe(corpus, 266))
            self.assertEqual(unigram_fit(corpus, 266), unigram(corpus, 266))

    def test_rank_history(self):
        history = []
        bpe(collect([(3, [b"aaaaa"])]), 261, history=history)
        self.assertEqual(history, [dict(rank=260, left=97, right=97, count=12, replacements=6)])

    def test_rank_order(self):
        data = collect([(1, [b"ba", b"ab", b"aab", b"bba"])])
        self.assertEqual(bpe(data, 261).merges, ((97, 98),))
        rng = Random(29)
        for _ in range(40):
            records = [rng.randbytes(10).translate(bytes(i % 4 for i in range(256)))
                       for _ in range(12)]
            corpus = collect([(3, records), (1, [b"aa"])])
            vocab = bpe(corpus, 280)
            self.assertEqual(vocab, slow_bpe(corpus, 280))
            for raw in records:
                expected = reference(vocab, raw)
                self.assertEqual(encode(vocab, raw), expected)
                stream = Stream(vocab)
                ids = []
                for byte in raw:
                    ids.extend(stream.feed(bytes([byte])))
                self.assertEqual(ids + stream.feed(b"", final=True), expected)
                self.assertEqual(decode(vocab, sample(vocab, raw, 3)), raw)

    def test_single_writer(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "state"
            with single_writer(path):
                with self.assertRaisesRegex(Error, "writer"):
                    with single_writer(path):
                        self.fail("concurrent writer")
            with single_writer(path):
                self.assertFalse(path.exists())

    def test_restart(self):
        corpus = collect([(2, [b"abababab", b"zebra"])])
        with tempfile.TemporaryDirectory() as root:
            state = Path(root) / "checkpoint"
            bpe(corpus, 267, state=state, stop=263)
            self.assertEqual(bpe(corpus, 267, state=state, restart=True), bpe(corpus, 267))
            with self.assertRaises(Error):
                bpe(corpus, 266, state=state, restart=True)

    def test_changed_checkpoint_with_valid_checksum(self):
        corpus = collect([(1, [b"abababab"])])
        with tempfile.TemporaryDirectory() as root:
            state = Path(root) / "checkpoint"
            bpe(corpus, 264, state=state, stop=261)
            payload = parse(state.read_bytes())["payload"]
            payload["vocab"] = Vocab("bpe").append(98, 97).pack().hex()
            state.write_bytes(canonical(dict(payload=payload, sha=digest(canonical(payload)))))
            with self.assertRaisesRegex(Error, "disagree"):
                bpe(corpus, 264, state=state, restart=True)

    def test_unigram_sampling(self):
        vocab = unigram(collect([(1, [b"ababab", b"ba", b"ab"])]), 265)
        raw = b"abababab"
        paths = [sample(vocab, raw, seed) for seed in range(32)]
        self.assertEqual(paths, [sample(vocab, raw, seed) for seed in range(32)])
        self.assertTrue(all(decode(vocab, ids) == raw for ids in paths))
        self.assertGreater(len(set(map(tuple, paths))), 1)

    def test_unigram_resume(self):
        corpus = collect([(1, [b"banana", b"bandana"])])
        with tempfile.TemporaryDirectory() as root:
            state = Path(root) / "state"
            history = []
            unigram(corpus, 270, state=state, stop=3)
            resumed = unigram(corpus, 270, state=state, restart=True, history=history)
            self.assertEqual(resumed, unigram(corpus, 270))
            self.assertEqual(len(history), 6)
            with self.assertRaises(Error):
                unigram(corpus, 269, state=state, restart=True)

    def test_unigram(self):
        corpus = collect([(2, [b"abab", b"aba", b"aba", b"babab"])])
        vocab = unigram(corpus, 266)
        self.assertEqual(vocab, unigram(corpus, 266, oracle=exhaustive))
        for raw in corpus.counts:
            ll, counts = posterior(vocab, raw)
            exact, expected, ids = exhaustive(vocab, raw)
            self.assertAlmostEqual(ll, exact)
            for i, weight in counts.items():
                self.assertAlmostEqual(weight, expected[i])
            self.assertEqual(encode(vocab, raw), ids)
        self.assertEqual(Vocab.unpack(vocab.pack()), vocab)
