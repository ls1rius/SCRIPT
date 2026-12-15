import itertools
import unittest

import numpy as np

from script_core.interval_read import posterior
from script_core.interval_time import reweight, scale_prior, timing_prior


class TestTimePrior(unittest.TestCase):
    def test_exact_uniform_start(self):
        # Integrate by partitioning the start axis at every change of support.
        times = np.array([0.0, 0.25, 3.67, 5.0, 6.3, 8.6, 9.91])
        durations = [0.001, 0.5, 1, 1, 4.8, 8.13, 9.999]
        truth = np.zeros((len(times), len(times)))
        for d in durations:
            cuts = sorted(
                {0.0, 10 - d, *[x for x in [*times, *(times - d)] if 0 < x < 10 - d]}
            )
            for a, b in itertools.pairwise(cuts):
                t = (a + b) / 2
                take = np.flatnonzero((times >= t) & (times < t + d))
                if len(take):
                    truth[take[0], take[-1]] += (b - a) / (10 - d) / len(durations)
        w, p = timing_prior(times, 10, durations)
        np.testing.assert_allclose(w * p, truth, atol=1e-11)
        self.assertAlmostEqual(p, truth.sum(), places=11)
        self.assertAlmostEqual(w[0].sum(), 0, places=11)

    def test_length_marginal(self):
        w, _ = timing_prior([0, 2, 4, 8], 10, [1, 5, 6])
        s = [1.0, 2.0, 4.0, 8.0]
        hist = {
            i + 1: np.trace(w, offset=i)
            for i in range(len(w))
            if np.trace(w, offset=i) > 0
        }
        np.testing.assert_allclose(
            reweight(s, scale_prior(w)), posterior(s, hist), atol=1e-12
        )
        np.testing.assert_allclose(reweight([1] * 4, w), w)

    def test_invalid(self):
        for times, total, d in [([0, 1], 5, [0]), ([2, 2], 5, [1]), ([1, 2], 5, [5])]:
            with self.assertRaises(ValueError):
                timing_prior(times, total, d)
