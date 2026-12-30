from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mergework.cli import parser, run
from mergework.files import Error
from mergework.vocab import Vocab


class Policy(unittest.TestCase):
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
