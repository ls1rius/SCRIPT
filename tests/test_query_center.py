"""Fixed text calibration on one stream at a time."""

import unittest

import numpy as np

from script_core.query_center import center_scores, rankings, shared_fraction


class QueryCenterTest(unittest.TestCase):
    def test_linear(self):
        x = np.array([[1, 0], [1, 1], [0, 2]])
        a = x / np.linalg.norm(x, axis=1)[:, None]
        t = np.eye(2)
        z = center_scores(x, t @ a.T, t.mean(0))
        np.testing.assert_allclose(z, (t - t.mean(0)) @ a.T, atol=1e-12)
        np.testing.assert_allclose(z[1], center_scores(x, t[1] @ a.T, t.mean(0)))

    def test_ranking(self):
        x = np.ones((192, 2))
        x[10] = [0, 1]
        s = np.zeros((2, 192))
        s[1] = np.arange(192)
        mu = np.array([1, 0])
        r = rankings("bank", x, s, mu, mu)
        self.assertEqual(r["center"][0, :3].tolist(), [10, 0, 1])
        self.assertEqual(r["raw"][0, :3].tolist(), [0, 1, 2])
        for k, v in rankings("bank", x, s[0], mu, mu).items():
            np.testing.assert_array_equal(v, r[k][0])

    def test_overlap(self):
        sel = [[0, 1, 3], [1, 2, 3], [3, 4, 0], [0, 1, 3]]
        ans = shared_fraction(sel, 5)
        for i, z in enumerate(sel):
            self.assertAlmostEqual(
                ans[i],
                sum(len(set(z) & set(y)) for j, y in enumerate(sel) if j != i) / 9,
            )
        self.assertIsNone(shared_fraction(sel[:1], 5))

    def test_errors(self):
        for bad in ([[1, 1]], [[0, 5]], [[1.1, 2]]):
            with self.assertRaises(ValueError):
                shared_fraction(bad, 5)
        for keys, scores, bg in [
            ([[0, 0]], [0], [1, 0]),
            ([[1, 1]], [0, 1], [1, 1]),
            ([[1, 1]], [np.nan], [0, 0]),
            ([[1, 1]], [1], [1]),
        ]:
            with self.assertRaises(ValueError):
                center_scores(keys, scores, bg)
