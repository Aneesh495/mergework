from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mergework import disktrain, shards, spool
from mergework.corpus import collect
from mergework.files import Error, canonical, digest, parse
from mergework.train import bpe
from mergework.vocab import Vocab


class DiskBpe(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root/"manifest"
        self.state = self.root/"state"
        self.output = self.root/"vocab"
        self.en = [b"aaaaa", b"banana", b"", b"abba"] * 350
        self.ja = ["カナ".encode(), b"\x00\xff", b"banana"]
        for name, rows in (("en", self.en), ("ja", self.ja)):
            (self.root/name).write_bytes(b"\n".join(rows)+b"\n")
        shards.freeze(self.manifest, [shards.spec("en:3:en"), shards.spec("ja:2:ja")])
        self.options = disktrain.Options(270)

    def test_agrees_with_reference_and_parallel(self):
        base = Vocab("bpe").append(98, 97)
        data = collect([(3, self.en), (2, self.ja)])
        reference = bpe(data, 270, base=base)
        single = disktrain.train(self.manifest, self.output, self.options, base=base)
        self.assertEqual(self.output.read_bytes(), reference.pack())
        parallel = disktrain.train(self.manifest, self.root/"parallel",
                                  disktrain.Options(270, workers=2), base=base)
        self.assertEqual(single["history"], parallel["history"])
        self.assertEqual(single["vocab"], parallel["vocab"])
        self.assertEqual(single["records"], len(self.en)+len(self.ja))
        self.assertLessEqual(single["scratch_peak"], 2*(5*data.records + 2*data.size))
        self.assertEqual(list(self.root.glob(".mw-spool-*")), [])

    def test_checkpoint_and_rehashed_rank(self):
        pause = disktrain.train(self.manifest, self.output, self.options, state=self.state, stop=262)
        self.assertEqual(pause["status"], "paused")
        self.assertFalse(self.output.exists())
        saved = self.state.read_bytes()
        obj = parse(saved)
        obj["payload"]["history"][0]["count"] += 1
        obj["checksum"] = digest(canonical(obj["payload"]))
        self.state.write_bytes(canonical(obj))
        with self.assertRaisesRegex(Error, "replayed rank"):
            disktrain.train(self.manifest, self.output, self.options, state=self.state, resume=True)
        self.assertFalse(self.output.exists())
        self.state.write_bytes(saved)
        result = disktrain.train(self.manifest, self.output, self.options, state=self.state, resume=True)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["history"][:2], pause["history"])

    def test_failure_preserves_committed_prefix(self):
        with patch.object(spool.Segments, "apply", side_effect=OSError("write failed")):
            with self.assertRaisesRegex(OSError, "write failed"):
                disktrain.train(self.manifest, self.output, self.options, state=self.state)
        self.assertFalse(self.state.exists())
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob(".mw-spool-*")), [])

    def test_interruption_after_a_rank(self):
        original = spool.Segments.apply

        def interrupted(rows, pair, rank):
            if rank == 261:
                raise KeyboardInterrupt
            return original(rows, pair, rank)

        with patch.object(spool.Segments, "apply", interrupted):
            with self.assertRaises(KeyboardInterrupt):
                disktrain.train(self.manifest, self.output, self.options, state=self.state)
        self.assertEqual(len(parse(self.state.read_bytes())["payload"]["history"]), 1)
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob(".mw-spool-*")))
        result = disktrain.train(self.manifest, self.output, self.options, state=self.state, resume=True)
        self.assertEqual(result["status"], "complete")
        data = collect([(3, self.en), (2, self.ja)])
        self.assertEqual(self.output.read_bytes(), bpe(data, 270).pack())

    def test_reject_budgets_and_moved_inputs(self):
        for options in [disktrain.Options(270, workers=5), disktrain.Options(270, work=1)]:
            with self.assertRaises(Error):
                disktrain.train(self.manifest, self.output, options, state=self.state)
        (self.root/"ja").write_bytes(b"changed")
        with self.assertRaisesRegex(Error, "manifest"):
            disktrain.train(self.manifest, self.output, self.options, state=self.state)
        self.assertFalse(self.state.exists())
        self.assertFalse(self.output.exists())
