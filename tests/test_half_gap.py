import itertools
import unittest
from fractions import Fraction

import numpy as np

from script.audit_half_lv import verify_times
from script.audit_half_phase import (
    distribution,
    matched,
    phase_grid,
    probability,
    sweep,
)
from script.report_half_gap import effects
from script_core.half_bank import BUDGET, HalfBank
from script_core.half_gap import (
    SETTINGS,
    advance,
    ages,
    check_cycle,
    gap,
    guaranteed,
    last,
    marks,
    point,
)
from script_core.online_retention import spread
from script_core.prefix_bits import SHAPE


class TestHalfGap(unittest.TestCase):
    def test_roots(self):
        for r, m in SETTINGS:
            self.assertTrue(check_cycle(r, m))
            for k in (*range(1, 100), 155, 599, 1000):
                y = point(k, m)
                self.assertLessEqual(y**m, 1 << k)
                self.assertGreater((y + 1) ** m, 1 << k)
                self.assertLess(last(y, m), k)
                self.assertGreaterEqual(last(y + 1, m), k)
        with self.assertRaises(ValueError):
            ages(42, 8, 4)

    def test_causal(self):
        for r, m in SETTINGS:
            old = ()
            for n in range(1, 4097):
                live = advance(old, n, r, m)
                self.assertTrue(set(live) <= set(old) | {n - 1})
                self.assertLessEqual(len(live), r + m)
                h = (n + 1) // 2
                view = [i for i in live if i < h]
                self.assertEqual(len(view), min(h, r))
                self.assertEqual(len(set(live)), len(live))
                self.assertEqual(view[0], 0)
                self.assertTrue(guaranteed(n, view, m))
                old = live
            with self.assertRaises(ValueError):
                advance((), 1000, r, m)

    def test_late_transitions(self):
        for r, m in SETTINGS:
            for k in (70, 123, 175, 430):
                p = point(k, m)
                for n in [p + 1, 2 * p + 1]:
                    old = tuple(sorted(itertools.chain(*marks(n - 1, r, m))))
                    live = advance(old, n, r, m)
                    self.assertEqual(
                        live, tuple(sorted(itertools.chain(*marks(n, r, m))))
                    )
                    self.assertTrue(guaranteed(n, live, m))
                # At h equal to the next geometric point, the suffix alone
                # approaches the global lower bound up to integer rounding.
                u = gap(2 * p, marks(2 * p, r, m)[0])
                self.assertLessEqual(
                    abs(float(Fraction(u, p)) - (1 - 2 ** (-1 / m))), 2 / p + 1e-15
                )

    def test_gap_bruteforce(self):
        for h in range(1, 9):
            for n in (2 * h, 2 * h - 1):
                for v in itertools.chain.from_iterable(
                    itertools.combinations(range(h), k) for k in range(h + 1)
                ):
                    brute = max(
                        b - a
                        for a in range(h + 1)
                        for b in range(a, h + 1)
                        if not any(a <= i < b for i in v)
                    )
                    self.assertEqual(gap(n, (*v, h + 1)), brute)

    def test_bank(self):
        banks = [HalfBank(m) for m in (1, 2, 3)]
        rng = np.random.default_rng(11)
        for i in range(53):
            x = rng.integers(0, 256, SHAPE, np.uint8)
            scratch = {}
            for b in banks:
                live = b.push(i / 4, x, scratch)
                self.assertEqual(len(b.data), BUDGET)
                self.assertEqual(tuple(sorted(b.entries())), live)
        for b in banks:
            clone = HalfBank(b.tag)
            clone.data[:] = b.data
            output = clone.output()
            self.assertEqual(len(output), 8)
            for i, t, s, x in output:
                self.assertEqual(t, i / 4)
                self.assertLess(i, 27)
                self.assertEqual(x.shape, SHAPE)
                self.assertTrue(0 <= s <= 5)

    def test_verified_bins(self):
        stored = [i * 1000 + 33 for i in spread(1900, 192)]
        verify_times(1900, stored, [837, 921])
        with self.assertRaises(ValueError):
            verify_times(1900, stored, [1899])
        stored[8] += 1000
        with self.assertRaises(ValueError):
            verify_times(1900, stored, [8])

    def test_phase(self):
        for r, m in ((8, 3), (16, 6)):
            h = 1331
            # A wide event can cover several positions. Count only one hit.
            self.assertEqual(probability(h, r, m, 5, h - 5), 1)
            self.assertEqual(probability(h, r, m, 0, 1), 1)
            self.assertEqual(probability(h, r, m, h, 2 * h), 0)
            bounds = [(0, 1), (430, 475), (h - 10, h + 20), (2, h - 5), (233, 234)]
            sweep(h, r, m, bounds)
            hits = np.mean(
                [
                    [
                        any(a <= i < b for i in phase_grid(h, r, m, (j + 0.5) / 1024))
                        for a, b in bounds
                    ]
                    for j in range(2048)
                ],
                axis=0,
            )
            np.testing.assert_allclose(
                hits, [probability(h, r, m, *pair) for pair in bounds], atol=0.001
            )

    def test_shared_phase(self):
        d = distribution([[(0, 1, 2), (1, 2, 1)], [(0, 1, 1), (1, 2, 2)]])
        self.assertEqual(d["shared"]["range"], [3, 3])
        self.assertEqual(d["independent"]["pmf"], [0, 0, 0.25, 0.5, 0.25])
        for a, b in ((0, 1), (2, 7), (1, 9), (9, 11)):
            frames = [0, 2, 4, 6, 8]
            expected = np.mean(
                [
                    any(a <= i < b for i in (0, *p))
                    for p in itertools.combinations(frames[1:], 2)
                ]
            )
            self.assertAlmostEqual(matched(9, frames, 3, a, b), expected)

    def test_qa(self):
        out = effects({"H11": 1, "Q11": 0, "G": 1, "F": 0})
        self.assertEqual(out, {"H11": 1, "H11-Q11": 1, "H11-G": 0, "H11-F": 1})


if __name__ == "__main__":
    unittest.main()
