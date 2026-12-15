import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from script.resume_memory import Prefix, sha, write


class PrefixTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        d = Path(temp.name)
        self.old = d / "old/shards/s0"
        self.new = d / "shards/s0"
        self.old.mkdir(parents=True)
        self.new.mkdir(parents=True)
        for u in "abc":
            write(self.old / (u + ".json"), {"C0": {"raw": [1], "seconds": 1}})
        for u in "ab":
            write(self.new / (u + ".json"), {"C0": {"raw": [1], "seconds": 2}})
        write(
            d / "resume.json",
            {
                "source": str(d / "old"),
                "outputs": {u: sha(self.old / (u + ".json")) for u in "abc"},
                "probes": ["a", "b"],
                "prior_seconds": 4,
            },
        )
        self.prefix = Prefix(d)

    def test_restore(self):
        self.assertFalse(self.prefix.restore("a"))
        self.assertFalse(self.prefix.restore("b"))
        self.assertTrue(self.prefix.restore("c"))
        self.assertEqual(sha(self.old / "c.json"), sha(self.new / "c.json"))
        self.assertFalse(self.prefix.restore("d"))

    def test_probe_reject(self):
        write(self.new / "b.json", {"C0": {"raw": [2]}})
        with self.assertRaises(ValueError):
            self.prefix.restore("c")
        self.assertFalse((self.new / "c.json").exists())

    def test_source_reject(self):
        write(self.old / "c.json", {})
        with self.assertRaises(ValueError):
            self.prefix.restore("c")
        self.assertFalse((self.new / "c.json").exists())
