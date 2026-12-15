import os
import shutil
import tempfile
import unittest
from pathlib import Path

from script.recover_capacity_job import ROOT, read, reader, recover, write


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = d = Path(tmp.name) / "run"
        w = Path("runtime/script/run_capacity_scale.py")
        (d / w.parent).mkdir(parents=True)
        shutil.copyfile(ROOT / "script/run_capacity_scale.py", d / w)
        (d / "banks").mkdir()
        ts = list(range(16))
        write(d / "reference.json", {})
        write(
            d / "queries.json",
            {"key": {x: {"views": {"matched": ts}} for x in ["u", "v"]}},
        )
        write(d / "protocol.json", {"questions": 2})
        write(d / "design.json", {})
        write(
            d / "frozen_hashes.json",
            {str(p.relative_to(d)): reader.sha(p) for p in d.rglob("*") if p.is_file()},
        )
        write(d / "control/queue_status.json", {"state": "running"})
        self.z = {
            "matched": {
                "original": [3, 2, 1, 0],
                "roundtrip": [3, 2, 1, 0],
                "raw": [0, -1, -2, -3],
                "projected": [3, 2, 1, 0],
                "presentation": ts,
                "image_tokens": 1344,
            }
        }

    def test_seal(self):
        d = self.d
        write(d / "shards/s0/u.json", self.z)
        recover(d)
        reader.clean.verify(d)
        self.assertEqual(read(d / "resume.json")["completed"], 1)
        self.assertEqual(read(d / "recovered/u.json"), self.z)
        self.assertTrue(
            (d.with_name("run.interrupted") / "control/queue_status.json").exists()
        )
        write(d / "recovered/u.json", {})
        with self.assertRaises(ValueError):
            reader.clean.verify(d)

    def test_active(self):
        write(
            self.d / "control/queue_status.json",
            {"state": "running", "worker_pid": os.getpid()},
        )
        with self.assertRaises(ValueError):
            recover(self.d)

    def test_gap(self):
        write(self.d / "shards/s0/v.json", self.z)
        with self.assertRaises(AssertionError):
            recover(self.d)

    def test_queued(self):
        write(self.d / "control/queue_status.json", {"state": "waiting_for_gpu"})
        recover(self.d)
        self.assertEqual(read(self.d / "resume.json")["completed"], 0)
