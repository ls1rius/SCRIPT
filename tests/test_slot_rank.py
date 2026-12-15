import unittest

import numpy as np

from script_core.slot_rank import features, fit, loss_grad, order


class TestSlotRank(unittest.TestCase):
    def test_query_isolation(self):
        rng = np.random.default_rng(144)
        x = rng.normal(size=(192, 32))
        s = rng.normal(size=(5, 192))
        f = features(x, s)
        self.assertEqual(f.shape, (5, 192, 10))
        np.testing.assert_allclose(f[[2]], features(x, s[[2]]), atol=1e-12)
        np.testing.assert_allclose(f, features(x * 7, 3 * s + 0.7), atol=1e-12)
        np.testing.assert_allclose(f[:, 0, 2], f[:, 1, 0])
        np.testing.assert_allclose(f[:, 191, 2], f[:, 190, 0])
        np.testing.assert_array_equal(order(f[:, :, 0]), order(s))

    def test_constant_and_invalid(self):
        z = features(np.ones((192, 2)), np.ones((1, 192)))
        self.assertLess(float(np.max(np.abs(z))), 1e-4)
        with self.assertRaises(ValueError):
            features(np.zeros((192, 5)), np.zeros((1, 192)))

    def test_gradient(self):
        rng = np.random.default_rng(4024)
        z = rng.normal(size=(9, 20, 5))
        y = (rng.random(size=(9, 20)) > 0.5).astype(float)
        y /= y.sum(axis=1, keepdims=True)
        c = rng.normal(size=5)
        _, g = loss_grad(c, z, y)
        for j, d in enumerate(np.eye(5) * 1e-6):
            h = (loss_grad(c + d, z, y)[0] - loss_grad(c - d, z, y)[0]) / 2e-6
            self.assertAlmostEqual(h, g[j], places=6)

    def test_empty_exclusion(self):
        x = np.zeros((2, 20, 1))
        x[0, 3] = 1
        y = np.zeros((2, 20))
        y[0, 3] = 1
        m = fit(x, y)
        self.assertEqual(m, fit(x[:1], y[:1]))
        self.assertGreater(m["coef"][0], 0)
        with self.assertRaises(ValueError):
            fit(x, y * 0)
