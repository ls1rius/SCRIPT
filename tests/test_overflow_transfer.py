import unittest

import numpy as np

from script.report_overflow_transfer import aggregate, verify_row
from script.run_overflow_transfer import stream_replay
from script_core.early_memory import demand
from script_core.twin_pool import SHAPE


class OverflowTransferTest(unittest.TestCase):
    def test_sparse_decoding(self):
        img = np.zeros(SHAPE, dtype=np.uint8)
        img[:100, :, 1] = 13

        def stream():
            for i in range(67):
                yield i / 3, img if i in demand(i + 1) else None

        r = stream_replay(stream())
        verify_row(r)
        self.assertEqual([p["n"] for p in r["probes"]], [16, 32, 64, 67])
        self.assertEqual(r["ref_sha"], r["probes"][-1]["sha"])
        self.assertEqual(aggregate([r, r])["all_exact"], 2)
        with self.assertRaises(AssertionError):
            verify_row(dict(r, peak=1580681))
        with self.assertRaises(AssertionError):
            verify_row(dict(r, ref_sha="corrupted"))
        with self.assertRaises(AssertionError):
            verify_row(dict(r, probes=r["probes"][1:]))

    def test_fallback(self):
        noise = np.random.default_rng(112).integers(0, 256, size=SHAPE, dtype=np.uint8)
        z = stream_replay((i, noise) for i in range(17))
        verify_row(z)
        self.assertGreater(z["yuv"], 0)
        self.assertEqual(aggregate([z])["all_exact"], 0)
        self.assertGreater(z["changed"], 0)
        self.assertNotEqual(z["ref_sha"], z["probes"][-1]["sha"])
