import unittest
from mergework.diff import compare
from mergework.encode import Stream, decode, encode, reference
from mergework.vocab import Vocab


class Slice(unittest.TestCase):
    def test_append(self):
        old = Vocab("bpe")
        new = old.append(97, 98).append(260, 260)
        self.assertEqual(new, Vocab.unpack(new.pack()))
        raw = b"abab\xff"
        self.assertEqual(reference(new, raw), encode(new, raw))
        stream = Stream(new)
        ids = stream.feed(raw[:1]) + stream.feed(raw[1:], final=True)
        self.assertEqual(ids, [261, 255])
        self.assertEqual(decode(new, ids), raw)
        diff = compare(old, new, raw)
        self.assertFalse(diff["reusable"])
        self.assertEqual(diff["removed"], [1, 2, 3])
