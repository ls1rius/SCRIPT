import itertools
import math
import unittest

import numpy as np

from script_core.bin_quota import adaptive, random_hit, strata, sweep


class BinQuota(unittest.TestCase):
    def test_optimal(self):
        rng = np.random.default_rng(47)
        for z in [
            np.arange(192),
            np.zeros(192),
            rng.integers(-2, 3, size=192),
            rng.standard_normal(192),
        ]:
            curves = sweep(z)
            for q in range(17):
                groups = strata(q)
                ids = adaptive(z, q)
                self.assertEqual(ids, curves["adaptive"][q])
                self.assertEqual(len(set(ids)), 16)
                self.assertTrue(all(set(g) & set(ids) for g in groups))
                # Independently maximize via DP over per-bin pick counts.
                dp = {0: 0.0}
                for g in [range(160) if q else range(192), *groups]:
                    best = [
                        0.0,
                        *np.cumsum(sorted([float(z[i]) for i in g], reverse=True)[:16]),
                    ]
                    nxt = {}
                    for used, val in dp.items():
                        for n in range(int(g.start >= 160), min(17 - used, len(best))):
                            nxt[used + n] = max(
                                nxt.get(used + n, -math.inf), val + best[n]
                            )
                    dp = nxt
                self.assertAlmostEqual(dp[16], sum(float(z[i]) for i in ids))
                for m in ("top", "stratified", "center", "endpoints"):
                    self.assertEqual(sum(i >= 160 for i in curves[m][q]), q)
                    self.assertEqual(len(set(curves[m][q])), 16)
        self.assertEqual(adaptive([1] * 192), list(range(12)) + [160, 168, 176, 184])

    def test_uniform(self):
        for q in range(5):
            for inside in [set(), {160, 183, 184}, set(range(186, 192))]:
                draws = list(itertools.product(*strata(q)))
                self.assertAlmostEqual(
                    random_hit(q, inside, False),
                    sum(bool(inside.intersection(x)) for x in draws) / len(draws),
                )
                self.assertEqual(random_hit(q, inside, True), 1)

    def test_bad_inputs(self):
        for q in (True, -1, 0.4, 17):
            with self.assertRaises(ValueError):
                strata(q)
        for z in [[1] * 191, [1] * 193, [math.inf] * 192]:
            with self.assertRaises(ValueError):
                adaptive(z)
