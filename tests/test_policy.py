from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mergework.cli import parser, run
from mergework.files import Error, canonical, parse
from mergework import textcache, cache
from mergework.vocab import Vocab


class Policy(unittest.TestCase):
    def test_cache_witness(self):
        v = Vocab("bpe", policy="nfc")
        raw = "e\u0301".encode()
        data = textcache.pack(v, [raw, b"", raw])
        rows = textcache.unpack(v, data)
        self.assertEqual(rows[0]["normalized"], "é".encode().hex())
        self.assertEqual(rows[0]["clusters"], [[0, 3, 0, 2]])
        obj = parse(data)
        obj["rows"][0]["offsets"][0][1] = 2
        with self.assertRaises(Error):
            textcache.unpack(v, canonical(obj))

    def test_cross_policy(self):
        old, new = Vocab("bpe"), Vocab("bpe", policy="nfc")
        source = textcache.pack(old, ["e\u0301".encode(), b"stop"])
        with self.assertRaises(Error):
            cache.migrate(old, new, source)
        target, proof = cache.migrate(old, new, source, mode="reencode")
        self.assertEqual(textcache.unpack(new, target)[0]["normalized"], "é".encode().hex())
        self.assertTrue(proof["diffs"][0]["normalization_changed"])
        self.assertIsNone(proof["diffs"][0]["paths"])
        self.assertFalse(proof["diffs"][1]["normalization_changed"])

    def test_training(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "data"
            path.write_bytes("e\u0301\né\n".encode())
            for algorithm in ("bpe", "unigram"):
                out = Path(root) / algorithm
                command = ["train", str(out), f"1:{path}", "--size", "261",
                           "--policy", "nfc", "--algorithm", algorithm]
                result = run(parser().parse_args(command))
                self.assertEqual(result["bytes"], 4)
                vocab = Vocab.unpack(out.read_bytes())
                self.assertEqual(vocab.policy, "nfc")
                self.assertEqual(vocab.pieces[260], "é".encode())
            path.write_bytes(b"\xff")
            with self.assertRaisesRegex(Error, "UTF-8"):
                run(parser().parse_args(command))
