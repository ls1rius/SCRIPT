import unittest

import numpy as np

from script_core.age_route import features, probability, route


class TestAgeRoute(unittest.TestCase):
    def test_uniform_scores_favor_earlier_positions(self):
        self.assertEqual(features([1.0] * 192), [0.0, 0.0, 0.0])
        params = {"weight": [0, 0, 0], "bias": 0}
        self.assertEqual(route([1.0] * 192, params), "uniform")

    def test_positive_affine_and_within_region_invariance(self):
        x = np.arange(192, dtype=float)
        y = np.concatenate((x[:160][::-1], x[160:][::-1]))
        np.testing.assert_allclose(features(x), features(y * 1.25 + 2.5))
        self.assertEqual(features(x)[-1], 1)

    def test_only_current_bank(self):
        params = {"weight": [0, 0, 4], "bias": -2}
        x = list(range(192))
        self.assertEqual(route(x, params), "uniform")
        self.assertEqual(route(x[::-1], params), "W32")
        self.assertAlmostEqual(probability(x, params) + probability(x[::-1], params), 1)
        for bad in [x[:-1], x + [1], x[:-1] + [np.nan]]:
            with self.assertRaises(ValueError):
                route(bad, params)
