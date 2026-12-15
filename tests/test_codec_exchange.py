import unittest

import numpy as np

from script.report_codec_exchange import contrasts, estimate


class TestCodecExchange(unittest.TestCase):
    def test_factorial_contrasts(self):
        x = np.zeros((2, 25, 2, 4), np.uint8)
        x[0, :, 0, 0] = 1
        x[1, :, 1, 3] = 1
        end = np.tile([1, 1, 0, 0], (2, 25, 1))
        out = contrasts(end, x, np.array([True, False]))
        for field, nums in [
            ("specific", [1, -1]),
            ("total", [4, -4]),
            ("interaction", [2, 2]),
            ("target", [3, -3]),
            ("rest", [1, -1]),
            ("placebo", [2, -2]),
        ]:
            np.testing.assert_array_equal(
                out[field], np.repeat(np.array(nums)[:, None], 25, 1)
            )

    def test_scaling_and_priority(self):
        x = np.ones((3, 25), int)
        x[:, -1] = -1
        res = estimate(np.array(["a", "a", "b"]), x)
        self.assertEqual(res["bf16"]["net"], 0.75)
        self.assertEqual(res["bf16"]["pp"], 25)
        self.assertEqual(res["bf16"]["p"], 0.5)
        self.assertEqual(res["bf16"]["ci"], [25, 25])
        self.assertEqual(res["fp_ties"]["pp"], -25)
        self.assertEqual(res["range"], [0.75, 0.75])

    def test_background_invariance(self):
        rng = np.random.default_rng(13)
        x = rng.integers(2, size=(20, 25, 2, 4))
        base = rng.integers(2, size=(20, 25, 4))
        gain = rng.integers(2, size=20).astype(bool)
        r = contrasts(base, x, gain)
        flipped = contrasts(base, x, ~gain)
        np.testing.assert_array_equal(r["specific"], flipped["specific"])
        np.testing.assert_array_equal(r["total"], -flipped["total"])
        np.testing.assert_array_equal(2 * r["specific"], r["high"] + r["low"])
