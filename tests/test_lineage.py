import unittest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from mergework import lineage
from mergework.corpus import collect
from mergework.files import Error
from mergework.train import bpe
from mergework.vocab import Vocab


class Lineage(unittest.TestCase):
    def test_parent_identity(self):
        key = Ed25519PrivateKey.generate()
        data = collect([(2, [b"abc", b"aba"])])
        parent = Vocab("bpe").append(97, 98)
        trained = bpe(data, 264, base=parent)
        signed = lineage.attest(trained, data, 264, key.private_bytes_raw(), parent)
        public = key.public_key().public_bytes_raw()
        self.assertEqual(lineage.audit(trained, data, signed, public, parent)["records"], 2)
        with self.assertRaises(Error):
            lineage.audit(trained, data, signed, public)
        other = collect([(1, [b"abc", b"aba"])])
        with self.assertRaises(Error):
            lineage.audit(trained, other, signed, public, parent)
