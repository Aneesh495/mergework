import unittest
from itertools import product
from mergework.encode import Stream, reference
from mergework.vocab import Vocab


class Streaming(unittest.TestCase):
    def test_overlap_and_pending(self):
        vocab = Vocab("bpe").append(97, 98).append(97, 260).append(260, 98).append(261, 262)
        for seq in product(b"ab", repeat=8):
            raw = bytes(seq)
            for k in range(len(raw)+1):
                stream = Stream(vocab)
                ids = stream.feed(raw[:k]) + stream.feed(b"") + stream.feed(raw[k:], final=True)
                self.assertEqual(ids, reference(vocab, raw))
