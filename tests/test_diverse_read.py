import unittest

import numpy as np

from script_core.diverse_read import kernels, regularize, select


class DiversityTests(unittest.TestCase):
    def test_matches_full_logdet(self):
        rng = np.random.default_rng(1213)
        s = rng.normal(size=(3, 11))
        v, t = kernels(rng.normal(size=(11, 8)), np.arange(11))
        K = regularize((v + t) / 2)
        weights = [0.125, 0.5, 1, 4]
        got = select(s, K, weights, 8)
        for i, row in enumerate(s):
            z = (row - row.mean()) / row.std()
            for j, w in enumerate(weights):
                chosen = []
                for pos in range(8):
                    scores = []
                    for k in range(len(row)):
                        group = chosen + [k]
                        scores.append(
                            z[k] + w * np.linalg.slogdet(K[np.ix_(group, group)])[1]
                            if k not in chosen
                            else -np.inf
                        )
                    chosen.append(int(np.argmax(scores)))
                    self.assertEqual(got[i, j, pos], chosen[-1])

    def test_duplicated_keys(self):
        v, _ = kernels([[1, 0], [1, 0], [0, 1]], [1, 2, 8])
        x = select([[1, 1, 1], [3, 2, 1]], regularize(v), [0, 1], 3)
        self.assertEqual(x[0, 0].tolist(), [0, 1, 2])
        self.assertEqual(x[0, 1].tolist(), [0, 2, 1])
        self.assertEqual(x[1, 0].tolist(), [0, 1, 2])
        self.assertEqual(x[1, 1].tolist(), [0, 2, 1])

    def test_irregular(self):
        k = np.eye(4)
        a = kernels(k, [0, 1, 2, 10])[1]
        b = kernels(k, [10, 12, 14, 30])[1]
        np.testing.assert_allclose(a, b)
        self.assertLess(a[2, 3], a[0, 1])
        with self.assertRaises(ValueError):
            kernels(k, [0, 1, 1, 2])
        with self.assertRaises(ValueError):
            select([[1, 2]], k, [1])
