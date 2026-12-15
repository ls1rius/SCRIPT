import itertools
import unittest

import numpy as np

from script.report_twin_factor import effects, metrics
from script.run_twin_factor import orders


class FactorTest(unittest.TestCase):
    def test_factorization(self):
        seq = list(range(8))
        arms = orders(seq)
        self.assertEqual(arms["F2"], [0, 2, 1, 4, 3, 6, 5, 7])
        self.assertEqual(arms["R3"], [0, 4, 5, 6, 1, 2, 3, 7])
        for a, v in arms.items():
            self.assertEqual(orders(v)[a], seq)
            self.assertEqual([v[0], v[-1]], [0, 7])
        for w in ("2", "3"):
            f, r = "F" + w, "R" + w
            self.assertEqual(orders(arms[f])[r], arms["B"])
            self.assertEqual(orders(arms[r])[f], arms["B"])
        for bad in (seq[1:], [0] * 8):
            with self.assertRaises(ValueError):
                orders(bad)

    def test_effects(self):
        n, f, r, b = np.array(list(itertools.product([0, 1], repeat=4))).T
        s = effects(n, f, r, b)
        np.testing.assert_array_equal(s["block"] - s["local"], f - r)
        np.testing.assert_array_equal(s["block"] + s["local"], n - b)
        np.testing.assert_array_equal(s["interaction"], n - f - r + b)

    def test_shared_ties(self):
        for k in (2, 4, 6):
            a = [1] * k
            b = [1, 1] + [0] * (k - 2)
            y, z = k - 1, 0
            expected = sum(
                order[0] == y and order.index(0) < order.index(1)
                for order in itertools.permutations(range(k))
            )
            row, decisions = metrics(a, b, y, z)
            self.assertAlmostEqual(
                row["common_rule"],
                expected / len(list(itertools.permutations(range(k)))),
            )
            self.assertEqual(len(decisions), 720)
            self.assertEqual(row["first"], 0)
