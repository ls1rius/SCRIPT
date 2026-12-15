import unittest

import numpy as np

from script.report_codec_cross import describe, effects
from script.run_codec_cross import selections


class CodecCrossTests(unittest.TestCase):
    def test_contributions(self):
        e = effects(np.array([[1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 0]]))
        self.assertEqual(e["selection"].tolist(), [2, 0, 1])
        self.assertEqual(e["display"].tolist(), [0, 2, 1])
        self.assertEqual(e["interaction"].tolist(), [0, 0, 2])

    def test_ties_and_half(self):
        x = np.zeros((10, 25, 2, 4), dtype=int)
        x[:, :, 0, 0] = 1
        x[:, 0, 0, 1] = 1
        result = describe(list(range(10)), x)
        self.assertTrue(result["passed"])
        self.assertFalse(result["consistent"])
        self.assertEqual(result["own"]["tests"]["selection"]["fp_ties"]["net"], 5)

    def test_donor(self):
        h, l = {}, {}
        for u, v in [("a", 0), ("b", 1)]:
            seq = list(range(16 * v, 16 * v + 16))
            rot = list(range(16 - 16 * v, 32 - 16 * v))
            h[u] = {"prompt": u, "views": {"matched": seq, "rotated": rot}}
            l[u] = {"prompt": u, "views": {"compact": rot, "donor_compact": seq}}
        r = selections("k", h, l)
        self.assertEqual(r["H"]["a"]["views"]["own"], r["L"]["a"]["views"]["donor"])
        l["a"]["views"]["donor_compact"] = l["a"]["views"]["compact"]
        with self.assertRaises(AssertionError):
            selections("k", h, l)


class ProjectionBoundaryTest(unittest.TestCase):
    def test_one_step(self):
        from script.report_codec_cross import projection_boundary

        v = {
            "original": [24.5, 23.125, 23.375, 24.375],
            "roundtrip": [24.625, 23.125, 23.375, 24.375],
            "projected": [
                24.562503814697266,
                23.062828063964844,
                23.406940460205078,
                24.43511390686035,
            ],
        }
        self.assertEqual(projection_boundary(v)["fp32_steps"], 2)
        for k, z in [
            ("original", [24.375, 23.125, 23.375, 24.375]),
            ("projected", [24.60, *v["projected"][1:]]),
            ("roundtrip", [24.75, *v["roundtrip"][1:]]),
            ("original", [24.25, *v["original"][1:]]),
        ]:
            with self.assertRaises(AssertionError):
                projection_boundary(dict(v, **{k: z}))
