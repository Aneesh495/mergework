import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from mergework.stream import encode_file
from mergework.text import TextDecoder
from mergework.files import MAX_INPUT
from mergework.files import Error, parse
from itertools import product
from mergework.encode import Stream, reference
from mergework.vocab import Vocab


class Streaming(unittest.TestCase):
    def test_decoder_total_limit(self):
        v = Vocab("bpe")
        decoder = TextDecoder(v)
        decoder.feed([97]*MAX_INPUT)
        with self.assertRaises(Error):
            decoder.feed([97])
        self.assertEqual(decoder.feed([], final=True), "")

    def test_checkpoint_at_partial_token(self):
        vocab = Vocab("bpe").append(97, 98).append(260, 260)
        with TemporaryDirectory() as root:
            data, state, out = (Path(root)/name for name in ("data", "state", "output"))
            data.write_bytes(b"abab")
            encode_file(vocab, data, out, state=state, pause=3, chunk=1)
            self.assertFalse(out.exists())
            data.write_bytes(b"abac")
            with self.assertRaises(Error):
                encode_file(vocab, data, out, state=state, restart=True)
            data.write_bytes(b"abab")
            encode_file(vocab, data, out, state=state, restart=True)
            self.assertEqual(parse(out.read_bytes())["ids"], [261])

    def test_overlap_and_pending(self):
        vocab = Vocab("bpe").append(97, 98).append(97, 260).append(260, 98).append(261, 262)
        for seq in product(b"ab", repeat=8):
            raw = bytes(seq)
            for k in range(len(raw)+1):
                stream = Stream(vocab)
                ids = stream.feed(raw[:k]) + stream.feed(b"") + stream.feed(raw[k:], final=True)
                self.assertEqual(ids, reference(vocab, raw))
