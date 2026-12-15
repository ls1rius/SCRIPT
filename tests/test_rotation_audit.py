import unittest
from collections import Counter
from itertools import product

import numpy as np

from script.audit_rotation import change, distribution, shifts


class RotationAuditTest(unittest.TestCase):
    def test_convolution(self):
        groups = [[1, 1, -3], [2, -2, 2, 7], [-3, 0]]
        r = distribution(groups)
        values = sorted(sum(a) for a in product(*groups))
        self.assertEqual(r["observed"], 0)
        self.assertEqual(r["hist"], Counter(values))
        self.assertEqual(r["central95"], [values[0], values[-1]])
        self.assertEqual(r["assignments"], len(values))

    def test_boundaries(self):
        t = np.arange(3 * 3 * 16).reshape(3, 3, 16)
        bounds = [(0, 16), None, (45, 98)]
        hits = shifts(t, bounds)
        for s in range(3):
            for i, b in enumerate(bounds):
                expected = [
                    any(b[0] <= x < b[1] for x in row) if b else False
                    for row in t[(i + s) % 3]
                ]
                np.testing.assert_array_equal(hits[s, i], expected)
        self.assertEqual(change(1, 0, None), "missing")
        self.assertEqual(change(0, 1, True), "gain")
        self.assertEqual(change(1, 0, True), "loss")

    def test_quantile(self):
        s = distribution([[1] + [2] * 38 + [3]])
        self.assertEqual(s["central95"], [1, 2])
        self.assertEqual(distribution([[7, 7]])["central95"], [7, 7])
        with self.assertRaises(ValueError):
            distribution([[]])
