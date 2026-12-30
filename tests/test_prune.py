import unittest
from mergework import cache, prune
from mergework.files import Error, parse, canonical
from mergework.vocab import Vocab


class Pruning(unittest.TestCase):
    def test_retention(self):
        vocab = Vocab("bpe").append(97, 98)
        raw = cache.pack(vocab, [b"ab", b"ab", b"", b"z"])
        for budget in [0, 5, 1000]:
            reduced = prune.prune(vocab, raw, budget)
            self.assertEqual(prune.materialize(vocab, reduced), raw)
            self.assertLessEqual(parse(reduced)["used"], budget)
        reduced = parse(prune.prune(vocab, raw, 5))
        self.assertEqual(reduced["retained"], {"6162": [260]})
        reduced["retained"]["6162"] = [261]
        with self.assertRaises(Error):
            prune.materialize(vocab, canonical(reduced))
