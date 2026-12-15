import unittest
from itertools import combinations

import numpy as np

from script_core.interval_read import gains, hit_mass, posterior, solve


class TestIntervals(unittest.TestCase):
    def test_brute_force(self):
        rng = np.random.default_rng(4021)
        for n in range(1, 10):
            w = np.triu(rng.uniform(size=(n, n)))
            for k in range(1, n + 1):
                ids, v = solve(w, k)
                self.assertEqual(sorted(set(ids)), ids)
                self.assertEqual(len(ids), k)
                alt = max(
                    sum(
                        w[a, b]
                        for a in range(n)
                        for b in range(a, n)
                        if any(a <= i <= b for i in pick)
                    )
                    for pick in combinations(range(n), k)
                )
                self.assertAlmostEqual(v, alt)
                self.assertAlmostEqual(hit_mass(w, ids), alt)

    def test_point_prior(self):
        x = np.random.default_rng(64).normal(size=192)
        ids, v = solve(posterior(x, {1: 10}), 16)
        self.assertEqual(ids, sorted(np.argsort(-x)[:16]))
        self.assertTrue(0 < v < 1)

    def test_uniform_scores(self):
        w = posterior(np.ones(4), {1: 2, 3: 1})
        self.assertAlmostEqual(w.sum(), 1)
        self.assertAlmostEqual(w[0, 2], 1 / 6)
        self.assertAlmostEqual(w[3, 3], 1 / 6)
        self.assertAlmostEqual(gains(w)[0, 1], 0.5)
        self.assertAlmostEqual(gains(w)[1, 1], 1 / 3)
        self.assertEqual(solve(np.ones((1, 1)), 1), ([0], 1.0))

    def test_reject_invalid(self):
        for hist in [{}, {0: 1}, {4: 1}, {1: -1}]:
            with self.assertRaises(ValueError):
                posterior([1, 2, 3], hist)
        with self.assertRaises(ValueError):
            solve(np.ones((2, 2)), 2)
        with self.assertRaises(ValueError):
            solve(np.eye(3), 4)
