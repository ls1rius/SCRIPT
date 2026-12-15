import unittest

import numpy as np

from script.audit_exchange_readers import difference


class TestExchangeReaders(unittest.TestCase):
    def test_paired_video_cluster(self):
        x = np.zeros((3, 25, 2, 4), np.uint8)
        y = x.copy()
        x[0, :, :, 0] = 1
        y[1, :, :, 2] = 1
        y[2, 0, :, 1] = 1
        y[2, -1, :, 2] = 1
        out = difference(np.array(["a", "a", "b"]), x, y)
        self.assertEqual(out["bf16"]["net"], -0.5)
        self.assertEqual(out["projected"]["net"], 0.5)
        self.assertAlmostEqual(out["mean_rule"]["net"], -0.5 / 24)
        self.assertEqual(out["bf16"]["negative_videos"], 1)
        self.assertEqual(out["bf16"]["positive_videos"], 0)
        self.assertEqual(out["bf16"]["p"], 1)

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            difference(["a", "b"], np.ones(1), np.ones(2))
