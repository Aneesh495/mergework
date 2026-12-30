import unittest
from mergework.drift import measure
from mergework.vocab import Vocab


class Drift(unittest.TestCase):
    def test_cross_boundary(self):
        old = Vocab("bpe")
        new = old.append(97, 98)
        result = measure(old, new, [b"a", b"b", b"ab", b"ab", b""])
        self.assertEqual(result["delta"], -2)
        self.assertEqual(result["repairs"], 2)
        self.assertEqual(result["removed"], 2)
        self.assertEqual(result["target"]["rare"], 2)
        self.assertGreater(result["piece_divergence"], 0.)
        self.assertEqual(measure(old, old, [b""])["piece_divergence"], 0.)

    def test_pieces_not_ids(self):
        old = Vocab("bpe").append(97, 98)
        new = Vocab("bpe").append(99, 100)
        result = measure(old, new, [b"ab", b"cd"])
        self.assertEqual(result["delta"], 0)
        self.assertEqual(result["piece_divergence"], 1.)
