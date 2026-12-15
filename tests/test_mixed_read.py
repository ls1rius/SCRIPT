import unittest

import numpy as np

from script_core.mixed_read import mixed


class TestMixedRead(unittest.TestCase):
    def test_uniform_scores(self):
        self.assertEqual(
            mixed(list(range(192)), [0] * 192),
            list(range(8)) + list(range(161, 192, 4)),
        )

    def test_exhausted_bins(self):
        self.assertEqual(
            mixed(list(range(192)), list(range(192))),
            [161, 165, 169, 173, 177, 181, 182, 183, *range(184, 192)],
        )

    def test_coverage(self):
        rng = np.random.default_rng(2033)
        times = [i + 0.125 for i in range(192)]
        for _ in range(100):
            scores = rng.integers(10, size=192)
            out = mixed(times, scores)
            self.assertEqual(len(out), 16)
            self.assertEqual(out, sorted(set(out)))
            self.assertTrue(
                {times[i] for i in np.argsort(-scores, kind="stable")[:8]} <= set(out)
            )
            for i in range(160, 192, 4):
                self.assertTrue(set(out).intersection(times[i : i + 4]))
        with self.assertRaises(ValueError):
            mixed(times[:170] + [500 + i for i in range(22)], scores)
