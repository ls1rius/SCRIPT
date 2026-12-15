import unittest

import numpy as np

from script.report_prefix_factor import effects, table
from script.run_prefix_factor import EIGHT, LIMIT, cell_inputs, encode_both
from script_core.prefix_bits import SHAPE, packet, pixels


class TestFactor(unittest.TestCase):
    def test_caps(self):
        x = np.random.default_rng(69).integers(0, 256, SHAPE, dtype=np.uint8)
        for im in [x, x // 16, np.zeros_like(x)]:
            wide, tight = encode_both(im)
            self.assertLessEqual(wide[0], tight[0])
            for cap, (s, y) in zip([EIGHT, LIMIT], [wide, tight], strict=True):
                self.assertLessEqual(len(packet(im, s)), cap)
                self.assertTrue(all(len(packet(im, i)) > cap for i in range(s)))
                blob = packet(im)
                for i in range(s):
                    blob = packet(pixels(i, blob), i + 1)
                np.testing.assert_array_equal(y, pixels(s, blob))

    def test_cells(self):
        c = {
            "times": list(range(9)),
            "question": "?",
            "options": ["a", "b"],
            "arms": {"EN": list(range(8)), "AN": list(range(1, 9))},
        }
        x = np.stack([np.full(SHAPE, i, np.uint8) for i in range(9)])
        cells = cell_inputs(c, x)
        for k in ("F", "G", "W", "U"):
            start = int(k in ("G", "U"))
            self.assertEqual(cells[k][0]["times"], list(range(start, 8 + start)))
            np.testing.assert_array_equal(cells[k][1], x[start : start + 8])

    def test_algebra(self):
        rng = np.random.default_rng(33)
        f, g, w, u = rng.integers(-1, 2, (4, 10, 720))
        r = effects(f, g, w, u)
        np.testing.assert_array_equal(r["time"] + r["tighten"], f - g)
        np.testing.assert_array_equal(r["interaction"], f - u - w + g)
        np.testing.assert_array_equal(
            r["interaction"], r["exact_tighten"] - r["greedy_tighten"]
        )

    def test_inference(self):
        x = np.zeros((4, 4, 720), int)
        x[:, 0, 0] = 1
        y = table(["a", "b", "c", "d"], x, np.zeros((4, 4)))
        self.assertAlmostEqual(y["tight_time"]["common_rule"]["mean"], 1 / 720)
        self.assertAlmostEqual(y["time"]["common_rule"]["mean"], 1 / 1440)
        self.assertEqual(y["time"]["range"], [0, 2])
        self.assertEqual(y["tight_time"]["common_rule"]["sign_p"], 0.125)
