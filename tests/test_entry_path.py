import itertools
import unittest

import numpy as np

from script_core.entry_path import curve


def brute(fixed, good, k):
    extra = np.flatnonzero(~fixed)
    counts = []
    for order in itertools.permutations(extra):
        a = fixed.copy()
        path = []
        for j in (None, *order):
            if j is not None:
                a[j] = True
            path.append(int(good[np.flatnonzero(a)[:k]].any()))
        counts.append(path)
    arr = np.array(counts)
    return arr.mean(0), (np.diff(arr) == 1).mean(0), (np.diff(arr) == -1).mean(0)


class EntryTest(unittest.TestCase):
    def test_exhaustive(self):
        for n in (4, 5):
            for idx in itertools.combinations(range(n), 2):
                fixed = np.zeros(n, dtype=bool)
                fixed[list(idx)] = True
                for bits in itertools.product([False, True], repeat=n):
                    good = np.array(bits)
                    for k in [1, 2]:
                        for v, t in zip(
                            curve(fixed, good, k), brute(fixed, good, k), strict=True
                        ):
                            np.testing.assert_allclose(v, t, atol=1e-12)

    def test_large(self):
        rng = np.random.default_rng(181)
        for n in [0, 1, 4, 23, 176, 192]:
            fixed = rng.permutation(192) < 64
            good = rng.permutation(192) < n
            hit, gain, loss = curve(fixed, good)
            self.assertAlmostEqual(hit[0], int(good[fixed][:16].any()))
            self.assertAlmostEqual(hit[-1], int(good[:16].any()))
            self.assertAlmostEqual(hit[0] + gain.sum() - loss.sum(), hit[-1])

    def test_hidden_flips(self):
        h, g, l = curve([False, False, True], [False, True, False], 1)
        np.testing.assert_allclose(h, [0, 0.5, 0])
        np.testing.assert_allclose(g, [0.5, 0])
        np.testing.assert_allclose(l, [0, 0.5])
        with self.assertRaises(ValueError):
            curve([True], [True], 2)
