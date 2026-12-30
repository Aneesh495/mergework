import unittest
from mergework.budget import Budget, schedule
from mergework.corpus import collect
from mergework.encode import encode
from mergework.files import Error
from mergework.vocab import Vocab


class Planner(unittest.TestCase):
    def test_limits(self):
        base = Vocab("bpe")
        train = collect([(1, [b"abababab"])])
        cal = collect([(1, [b"abab", b"ab", b"zz"])])
        vocab, report = schedule(base, train, cal, Budget(265, 4, 2, 384))
        self.assertEqual(len(vocab.pieces), 262)
        self.assertEqual(report["chosen"]["tokens"], sum(len(encode(vocab, raw)) for raw in cal.counts))
        self.assertEqual(report["chosen"]["repairs"], 2)
        with self.assertRaises(Error):
            schedule(base, train, cal, Budget(265, 4, 1, 384))
        with self.assertRaises(Error):
            schedule(base, train, cal, Budget(265, 4, 2, 192))
        with self.assertRaises(Error):
            schedule(base, train, train, Budget(265, 4, 2, 384))
