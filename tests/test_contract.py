import unittest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from mergework import cache, receipt, interop
from mergework.transduce import transduce
from mergework.encode import encode
from mergework.files import Error, canonical, parse
from mergework.text import batch, inspect, TextDecoder
from mergework.vocab import Vocab


class Contract(unittest.TestCase):
    def setUp(self):
        self.old = Vocab("bpe")
        self.new = self.old.append(97, 98)

    def test_normalization(self):
        vocab = Vocab("bpe", policy="nfc")
        result = inspect(vocab, "e\u0301👩🏾‍💻")
        self.assertEqual(result["normalized"], "é👩🏾‍💻")
        self.assertEqual(result["tokens"][0]["raw"], [0, 3])
        self.assertEqual(result["tokens"][2]["graphemes"], [1, 2])
        self.assertEqual(inspect(vocab, "<eos>", route=True)["ids"], [258])
        self.assertEqual(inspect(vocab, "<eos>")["ids"], list(b"<eos>"))
        self.assertEqual(batch(vocab, ["éa"], 3, truncate=True)[0]["ids"], [257, 258, 256])
        with self.assertRaises(Error):
            inspect(vocab, "\ud800")
        decoder = TextDecoder(vocab)
        self.assertEqual(decoder.feed([195]), "")
        self.assertEqual(decoder.feed([169], final=True), "é")
        with self.assertRaises(Error):
            TextDecoder(vocab).feed([195], final=True)

    def test_transduce(self):
        result = transduce(self.old, self.new, [97, 98])
        self.assertEqual(result["target_offsets"], [0, 2])
        self.assertEqual(result["diff"]["new"], [260])
        with self.assertRaises(Error):
            transduce(self.new, self.old, [260])
        with self.assertRaises(Error):
            transduce(self.new, self.old, [97, 98], reencode=True)
        self.assertEqual(transduce(self.new, self.old, [260], reencode=True)["raw"], "6162")

    def test_cache(self):
        data = cache.pack(self.old, [b"a", b"b", b"ab", b"aa", b""])
        target, proof = cache.migrate(self.old, self.new, data)
        self.assertEqual([r["action"] for r in proof["ranges"]], ["reuse", "reencode", "reuse"])
        self.assertEqual(cache.unpack(self.new, target)[2]["ids"], [260])
        with self.assertRaises(Error):
            cache.migrate(self.old, self.new, data, mode="reuse")
        with self.assertRaises(Error):
            cache.migrate(self.new, self.old, target)
        self.assertEqual(cache.migrate(self.new, self.old, target, mode="reencode")[0], data)
        corrupt = parse(target)
        corrupt["rows"][2]["ids"] = [97, 98]
        with self.assertRaises(Error):
            cache.unpack(self.new, canonical(corrupt))

    def test_signature(self):
        key = Ed25519PrivateKey.generate()
        proof = {"test": 1}
        signed = receipt.sign(proof, key.private_bytes_raw())
        self.assertEqual(receipt.verify(signed, key.public_key().public_bytes_raw()), proof)
        with self.assertRaises(Error):
            receipt.verify(signed.replace(b":1", b":2"), key.public_key().public_bytes_raw())

    def test_interchange(self):
        vocab = self.new.append(0, 255).append(260, 261)
        profile = interop.export_bpe(vocab)
        self.assertEqual(interop.import_bpe(profile), vocab)
        hf = interop.runtime(profile)
        for raw in [bytes(range(256)), b"ab\x00\xff", b"\x00", b"ababa", b" <mask> "]:
            path = hf.encode(raw.decode("latin1"))
            self.assertEqual(path.ids, encode(vocab, raw))
            self.assertEqual(hf.decode(path.ids).encode("latin1"), raw)
