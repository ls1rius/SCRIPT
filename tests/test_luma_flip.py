import unittest, itertools
import numpy as np
from script.report_lv_luma_gate import flip, exact_flip


class TestFlip(unittest.TestCase):
    def test_exhaustive(self):
        for x in itertools.product([-3, -1, 0, 1, 3], repeat=4):
            self.assertEqual(
                flip(x),
                sum(
                    abs(sum(i * j for i, j in zip(x, t))) >= abs(sum(x))
                    for t in itertools.product([-1, 1], repeat=4)
                )
                / 16,
            )

    def test_full(self):
        for n in (7, 8, 9, 16, 83):
            x = np.random.default_rng(n).integers(-60, 61, size=n).tolist()
            self.assertEqual(flip(x), exact_flip(x))
            self.assertEqual(flip([i * 20 for i in x]), exact_flip(x))
