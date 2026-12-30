from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from mergework import registry
from mergework.files import Error, canonical, parse
from mergework.vocab import Vocab


class Registry(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.file = Path(temp.name)/"registry"
        key = Ed25519PrivateKey.generate()
        self.private = key.private_bytes_raw()
        self.public = key.public_key().public_bytes_raw()
        self.base = Vocab("bpe")
        self.child = self.base.append(97, 98)
        self.root = self.commit("init", self.base)

    def commit(self, operation, *args, **kwargs):
        return registry.commit(self.file, self.private, self.public, operation, *args, **kwargs)

    def add(self, child, mode="append"):
        return self.commit("register", child, parent=self.base.fingerprint, mode=mode,
                           expected=self.root["head"])

    def test_activate_and_rollback(self):
        first = self.add(self.child)
        self.assertEqual(first["active"], self.base.fingerprint)
        second = self.commit("activate", self.child.fingerprint, mode="append", expected=first["head"])
        self.assertEqual(second["active"], self.child.fingerprint)
        restored = self.commit("rollback", expected=second["head"])
        self.assertEqual(restored["active"], self.base.fingerprint)
        self.assertNotEqual(self.root["head"], restored["head"])
        self.assertEqual(registry.verify(self.file.read_bytes(), self.public).events, 4)
        with self.assertRaises(Error):
            self.commit("rollback", expected=restored["head"])

    def test_reencoding_requires_explicit_authority(self):
        target = Vocab("bpe", policy="nfc")
        with self.assertRaisesRegex(Error, "stable prefix"):
            self.add(target)
        registered = self.add(target, "reencode")
        with self.assertRaises(Error):
            self.commit("activate", target.fingerprint, expected=registered["head"], mode="append")
        result = self.commit("activate", target.fingerprint, expected=registered["head"], mode="reencode")
        self.assertEqual(result["active"], target.fingerprint)

    def test_stale_and_wrong_key(self):
        rollback = self.file.read_bytes()
        state = self.add(self.child)
        with self.assertRaisesRegex(Error, "advanced"):
            registry.verify(rollback, self.public, state["head"])
        with self.assertRaises(Error):
            self.add(self.base.append(97, 99))
        with self.assertRaises(Error):
            registry.verify(self.file.read_bytes(), Ed25519PrivateKey.generate().public_key().public_bytes_raw())
        obj = parse(self.file.read_bytes())
        obj["events"][1]["receipt"]["mode"] = "reencode"
        with self.assertRaisesRegex(Error, "signature"):
            registry.verify(canonical(obj), self.public)

    def test_failed_publication_is_atomic(self):
        before = self.file.read_bytes()
        with patch("mergework.registry.write", side_effect=OSError("failed to commit")):
            with self.assertRaises(OSError):
                self.add(self.child)
        self.assertEqual(self.file.read_bytes(), before)
        self.assertEqual(registry.verify(before, self.public).head, self.root["head"])
