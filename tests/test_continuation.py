import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from mergework.cli import parser, run
import numpy as np
from mergework import cache, model
from mergework.vocab import Vocab


class Continuation(unittest.TestCase):
    def test_interrupted_fit_keeps_record_cursor(self):
        vocab = Vocab("bpe")
        rows = cache.unpack(vocab, cache.pack(vocab, [b"one", b"two", b"three"]))
        full = model.init(vocab, 41)
        expected = model.fit(full, rows, 5)
        partial = model.init(vocab, 41)
        losses = model.fit(partial, rows, 2)
        saved, n = model.unpack(vocab, model.pack(vocab, partial, 2))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "vocab").write_bytes(vocab.pack())
            (folder / "cache").write_bytes(cache.pack(vocab, [b"one", b"two", b"three"]))
            (folder / "state").write_bytes(model.pack(vocab, saved, n))
            args = ["fit", "vocab", "cache", "result", "--steps", "3", "--checkpoint", "state"]
            for i in [1, 2, 3, 7]:
                args[i] = str(folder / args[i])
            losses.extend(run(parser().parse_args(args))["losses"])
            saved, n = model.unpack(vocab, (folder / "result").read_bytes())
            self.assertEqual(n, 5)
        self.assertEqual(losses, expected)
        for name in full:
            np.testing.assert_array_equal(saved[name], full[name])
