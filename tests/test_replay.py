import unittest
from mergework import audit
from mergework.encode import encode
from mergework.vocab import Vocab, BYTE_PIECES


class Replay(unittest.TestCase):
    def test_long_unigram_path(self):
        vocab = Vocab("unigram", BYTE_PIECES + (b"aa",), weights=(1,) * 256 + (0,) * 4 + (100,))
        raw = b"a" * 65536 + b"\x00"
        self.assertEqual(audit.replay(vocab, raw), encode(vocab, raw))
        self.assertEqual(audit.replay(vocab, b""), [])
