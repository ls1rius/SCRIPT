"""Independent finite-horizon feasibility checks and continuous-prefix invariants."""

import unittest
from itertools import combinations

import numpy as np

from script.report_minimax import passes
from script_core.early_memory import spread
from script_core.minimax_bank import BUDGET, CAPS, Bank
from script_core.minimax_prefix import (
    CUTS,
    bound,
    certificate,
    readout,
    schedule,
    sites,
    target,
    verify,
)
from script_core.prefix_bits import SHAPE


def feasible_until(stop, cap, h):
    # An offline search over *one path* satisfying every possible stopping test.
    # Drop expired indices. Keeping any extra useful index at a spare slot
    # cannot hurt future feasibility, since arbitrary eviction is allowed.
    needs = [set(spread(n, 16)[:8]) for n in range(1, stop + 1)]
    sets = {frozenset()}
    for i, goal in enumerate(needs):
        union = set().union(*needs[i:])
        candidates = {(s | {i}) & union for s in sets}
        sets = {
            frozenset(z)
            for live in candidates
            for z in combinations(live, min(cap, len(live)))
            if len(goal.intersection(z)) >= min(i + 1, h)
        }
        if not sets:
            return False
    return True


class MinimaxTest(unittest.TestCase):
    def test_independent_horizon(self):
        for k, h, n in [
            (8, 6, 53),
            (9, 7, 31),
            (10, 7, 49),
            (11, 8, 27),
            (12, 8, 31),
            (13, 8, 35),
        ]:
            with self.subTest(k=k):
                self.assertTrue(feasible_until(n - 1, k, h))
                self.assertFalse(feasible_until(n, k, h))

    def test_upper(self):
        self.assertEqual(
            [sum(certificate(t, c).values()) for t, c in CUTS], [7, 10, 18]
        )
        self.assertEqual([bound(k) for k in range(8, 15)], [5, 6, 6, 7, 7, 7, 8])
        for k in range(8, 15):
            self.assertEqual(verify(schedule(k), k), bound(k))
        table = list(schedule(8))
        table[9] = tuple(range(1, 9))
        with self.assertRaises(ValueError):
            verify(table, 8)
        with self.assertRaises(ValueError):
            verify(schedule(8)[:-1], 8)
        with self.assertRaises(ValueError):
            schedule(7)

    def test_seams(self):
        for a in [0, 1, 3, 14, 24, 52]:
            scale = 2**a
            for u in range(17, 33):
                for n in {(u - 1) * scale + 1, u * scale}:
                    self.assertEqual(target(n), tuple(scale * i for i in target(u)))
                    for k in range(8, 15):
                        s = sites(n, k)
                        self.assertTrue(set(s) <= set(sites(n - 1, k)) | {n - 1})
                        self.assertGreaterEqual(
                            len(set(s).intersection(target(n))), bound(k)
                        )
        self.assertEqual(readout((0, 1, 2, 3, 4, 5, 6, 7, 8), 9), tuple(range(8)))

    def test_banks(self):
        rng = np.random.default_rng(20)
        banks = {m: Bank(m) for m in CAPS}
        for n in range(1, 45):
            cache = {}
            x = rng.integers(0, 256, SHAPE, dtype=np.uint8)
            for tag, b in banks.items():
                live = b.push(n / 4, x, cache)
                self.assertEqual(tuple(sorted(b.entries())), live)
                self.assertEqual(len(b.data), BUDGET)
                self.assertEqual(b.n, n)
        for tag, b in banks.items():
            clone = Bank(tag)
            clone.data[:] = b.data
            output = clone.output()
            self.assertEqual(len(output), 8)
            for i, t, s, x in output:
                self.assertEqual(t, (i + 1) / 4)
                self.assertIn(s, range(6))
                self.assertEqual(x.shape, SHAPE)

    def test_thresholds(self):
        r = {
            "Q8-G": {"common_rule": {"ci975": [0.01, 0.1], "sign_p": 0.025}},
            "Q11-Q8": {"common_rule": {"ci975": [0, 0.1], "sign_p": 0.001}},
        }
        self.assertFalse(any(passes(r).values()))
        r["Q8-G"]["common_rule"]["sign_p"] = 0.024
        self.assertTrue(passes(r)["Q8-G"])
