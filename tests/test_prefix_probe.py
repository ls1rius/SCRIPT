import unittest

import numpy as np

from script_core.prefix_probe import options, rank


class TestProbe(unittest.TestCase):
    def test_prompt(self):
        self.assertEqual(
            options("Stem?", "Stem? \n(A) foo\n(B) bar\n(C) baz\n(D) foo"),
            ["bar", "baz", "foo", "foo"],
        )
        with self.assertRaises(ValueError):
            options("Stem", "Stem\n(A) yes\n(B) no\n(C) c\n(A) d")

    def test_permutation(self):
        rng = np.random.default_rng(32)
        x = rng.normal(size=(9, 192))
        times = list(range(192))
        base = rank(times, x)
        self.assertEqual(base, rank(times, x[[0, 3, 2, 1, 4, 5, 6, 7, 8]]))
        for selected in base.values():
            self.assertEqual(selected, sorted(set(selected)))
            self.assertEqual(len(selected), 16)
        self.assertEqual(base["solo"], sorted(np.argsort(-x[0])[:16]))

    def test_constant(self):
        times = list(range(192))
        for seq in rank(times, np.zeros((9, 192))).values():
            self.assertEqual(seq, times[:16])
        with self.assertRaises(ValueError):
            rank(times, np.full((9, 192), np.nan))
        with self.assertRaises(ValueError):
            rank(times[::-1], np.zeros((9, 192)))


class TestNull(unittest.TestCase):
    def test_exhaustive(self):
        from itertools import combinations

        from script.competition_null import interleave, uniform

        for n in range(2, 9):
            for m in range(1, n + 1):
                patterns = list(combinations(range(n), m))
                for k in range(1, n + 1):
                    for r in range(1, m + 1):
                        expected = sum(p[r - 1] < k for p in patterns) / len(patterns)
                        self.assertAlmostEqual(expected, interleave(n, m, r, k))
                    self.assertAlmostEqual(uniform(n, m, k), interleave(n, m, 1, k))
                    self.assertEqual(uniform(n, 0, k), 0)
        with self.assertRaises(ValueError):
            interleave(7, 4, 0, 3)
        with self.assertRaises(ValueError):
            uniform(7, 8, 3)


class TestOffset(unittest.TestCase):
    def test_control(self):
        from script.read_prefix_options import select

        times = list(range(192))
        x = np.random.default_rng(19).normal(size=(9, 192))
        x[0] = 0
        a = select(times, x)
        self.assertEqual(a["solo"], times[:16])
        self.assertEqual(a["offset"], sorted((i + 96) % 192 for i in a["spread"]))
        self.assertEqual(a, select(times, x[[0, 3, 1, 4, 2, 5, 6, 7, 8]]))
