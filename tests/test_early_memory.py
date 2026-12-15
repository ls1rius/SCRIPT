import unittest

from script_core.early_memory import advance, demand, peak
from script_core.online_retention import spread


class EarlyMemory(unittest.TestCase):
    def test_dilation(self):
        for c in [1, 2, 3, 7, 16, 21]:
            for u in range(c + 1, 2 * c + 1):
                for s in [2, 4, 8, 16]:
                    for n in range((u - 1) * s + 1, u * s + 1):
                        self.assertEqual(spread(n, c), [j * s for j in spread(u, c)])

    def test_exact_horizon(self):
        for c, r in [(1, 1), (3, 2), (8, 4), (16, 8), (16, 16)]:
            for n in [1, c, 2 * c, 2 * c + 1, 3 * c + 5]:
                # Once the grid half-step >= n, all positive indices are unseen.
                end = c * (1 << (n - 1).bit_length()) + 1
                brute = {0: 1.0}
                for t in range(n, end + 1):
                    for i in spread(t, c)[1:r]:
                        if i < n:
                            brute[i] = brute.get(i, 0.0) + n / t / (t + 1)
                d = demand(n, c, r)
                self.assertEqual(set(brute), set(d))
                for k, w in brute.items():
                    self.assertAlmostEqual(w, d[k])

    def test_unknown_end(self):
        self.assertEqual(peak()[0], 14)
        prev = set()
        small = []
        for n in range(1, 700):
            d = set(demand(n))
            self.assertTrue(set(spread(n, 16)[:8]) <= d <= prev | {n - 1})
            self.assertLessEqual(len(d), 14)
            newer = advance(small, n)
            self.assertTrue(set(newer) <= set(small) | {n - 1})
            self.assertEqual(len(newer), min(n, 8))
            small, prev = newer, d

    def test_counterexample(self):
        self.assertFalse(set(spread(18, 16)[:8]) <= set(spread(17, 16)[:8]) | {17})
