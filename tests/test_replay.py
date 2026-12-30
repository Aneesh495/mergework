import unittest
from mergework import audit, cache, receipt
from mergework.files import Error, parse
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from mergework.encode import encode
from mergework.vocab import Vocab, BYTE_PIECES


class Replay(unittest.TestCase):
    def test_signed_but_invalid_schema(self):
        old = Vocab("bpe")
        new = old.append(97, 98)
        src = cache.pack(old, [b"ab"])
        target, proof = cache.migrate(old, new, src)
        key = Ed25519PrivateKey.generate()
        proof["ranges"][0]["start"] = False
        signed = parse(receipt.sign(proof, key.private_bytes_raw()))
        bundle = dict(version=1, cache=parse(target), signed=signed, receipt=proof)
        with self.assertRaises(Error):
            audit.check_bundle(old, new, src, bundle, key.public_key().public_bytes_raw())

    def test_long_unigram_path(self):
        vocab = Vocab("unigram", BYTE_PIECES + (b"aa",), weights=(1,) * 256 + (0,) * 4 + (100,))
        raw = b"a" * 65536 + b"\x00"
        self.assertEqual(audit.replay(vocab, raw), encode(vocab, raw))
        self.assertEqual(audit.replay(vocab, b""), [])
