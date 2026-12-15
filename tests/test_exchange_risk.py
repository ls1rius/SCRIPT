import unittest

import numpy as np

from script_core.exchange_risk import FEATURES, decide, fit, path


class ExchangeTest(unittest.TestCase):
    def test_exchange_and_ties(self):
        h = [18, 19, *range(14)]
        steps, x = path(np.ones(192), h)
        self.assertEqual(steps.tolist(), [list(range(16)), [*range(15), 18], sorted(h)])
        self.assertEqual(x.shape, (2, len(FEATURES)))
        self.assertAlmostEqual(x[0, 2], 1.0)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x[1, 3], 0.5)
        with self.assertRaises(ValueError):
            path(np.ones(192), [0] * 16)

    def test_empty(self):
        steps, x = path(np.arange(192), list(range(176, 192)))
        self.assertEqual(len(steps), 1)
        with self.assertRaises(ValueError):
            fit([(x, [0])])
        model = fit([(np.zeros((2, len(FEATURES))), [0, 1, 1])])
        self.assertEqual(decide(model, x), (0, []))

    def test_intercept_equal_question_weight(self):
        x = np.zeros((4, len(FEATURES)))
        model = fit([(x, [1, 0, 0, 0, 0]), (x[:1], [0, 1])])
        self.assertAlmostEqual(model["bias"], 0.375)
        self.assertEqual(decide(model, x)[0], 4)

    def test_earliest_best(self):
        x = np.zeros((4, len(FEATURES)))
        x[:, 0] = [1, -1, 1, -1]
        model = fit([(x, [0, 1, 0, 1, 0])])
        self.assertEqual(decide(model, x)[0], 1)
