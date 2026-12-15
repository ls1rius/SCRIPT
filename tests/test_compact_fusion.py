import unittest

import numpy as np

from script.audit_compact_fusion import ranking, row


class FusionTest(unittest.TestCase):
    def test_symmetry(self):
        a, b = np.random.default_rng(42).normal(size=(2, 192))
        for method in ["z", "rank"]:
            r = ranking(a, b)[method]
            self.assertEqual(len(set(r)), 192)
            np.testing.assert_array_equal(r, ranking(b * 100 + 1, a / 2)[method])
        with self.assertRaises(ValueError):
            ranking(a * 0, b)

    def test_same(self):
        a = np.arange(192)
        r = ranking(a, a)
        for x in r.values():
            np.testing.assert_array_equal(x, a[::-1])
        p = row("a", "b", r, r, a, [174, 176])
        self.assertEqual(p["ranks"]["0"]["z"], 17)
        self.assertEqual(p["ranks"]["90"]["z"], 1)
        self.assertEqual(p["overlap"], 16)
