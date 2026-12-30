from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mergework import shards
from mergework.corpus import collect
from mergework.files import Error


class Manifest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root/"manifest"
        (self.root/"en").write_bytes(b"one\n\nthree\r\n")
        (self.root/"ja").write_bytes("カタカナ\n".encode())

    def test_profile(self):
        from mergework.profile import profile
        from mergework.vocab import Vocab
        (self.root/"en").write_bytes(b"ab\na\nb\nab\n")
        (self.root/"ja").write_bytes(b"ab\n\n")
        old = Vocab("bpe")
        new = old.append(97, 98)
        shards.freeze(self.manifest, [shards.spec("en:2:en"), shards.spec("ja:4:ja")])
        result = profile(self.manifest, old, new)
        self.assertEqual(result["overall"]["weighted_delta"], -8)
        self.assertEqual(result["overall"]["delta"], -3)
        self.assertEqual(result["overall"]["repair_runs"], 2)
        self.assertEqual(result["languages"]["en"]["repairs"], 2)
        self.assertEqual(result["languages"]["ja"]["first_repair"], 4)
        self.assertEqual(result["languages"]["en"]["removed"], 2)
        self.assertEqual(profile(self.manifest, new, new)["overall"]["repairs"], 0)
        with self.assertRaises(Error):
            profile(self.manifest, old, Vocab("bpe", policy="nfc"))

    def test_records_and_layout(self):
        sources = [shards.spec("en:2:en"), shards.spec("ja:3:ja")]
        expected = collect([(2, [b"one", b"", b"three\r"]), (3, ["カタカナ".encode()])])
        result = shards.freeze(self.manifest, sources)
        self.assertEqual(result["corpus"], expected.fingerprint)
        self.assertEqual(result["domains"]["en"]["records"], 3)
        self.assertEqual(result["domains"]["en"]["weighted_bytes"], 18)
        self.assertEqual(shards.verify(self.manifest)["bytes"], expected.size)
        (self.root/"en").write_bytes(b"one\n\nthree\r")
        with self.assertRaisesRegex(Error, "manifest"):
            shards.verify(self.manifest)

    def test_links_and_duplicate_inputs(self):
        (self.root/"link").symlink_to("en")
        with self.assertRaises(OSError):
            shards.freeze(self.manifest, [shards.spec("en:1:link")])
        (self.root/"dir").symlink_to(self.root)
        with self.assertRaises(OSError):
            shards.freeze(self.manifest, [shards.spec("en:1:dir/en")])
        with self.assertRaises(Error):
            shards.freeze(self.manifest, [shards.spec("en:1:../en")])
        with self.assertRaises(Error):
            shards.freeze(self.manifest, [shards.spec("en:1:en")]*2)
        self.assertFalse(self.manifest.exists())

    def test_nfc_and_invalid_utf8(self):
        (self.root/"en").write_bytes("e\u0301\n".encode())
        result = shards.freeze(self.manifest, [shards.spec("en:1:en")], policy="nfc")
        self.assertEqual(result["bytes"], 2)
        (self.root/"en").write_bytes(b"\xff")
        with self.assertRaisesRegex(Error, "UTF-8"):
            shards.verify(self.manifest)
