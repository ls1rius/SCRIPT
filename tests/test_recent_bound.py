"""Enumerate physically feasible skip decisions on short artificial horizons."""

import unittest
from itertools import combinations

import numpy as np

from script.bound_recent_defer import BASE, UNIT, certificate, instances, verify


class TestBound(unittest.TestCase):
    def test_dual(self):
        rng = np.random.default_rng(222)
        for _ in range(80):
            n = 9
            c = int(rng.integers(2, 5))
            cap = int(rng.integers(1, c + 1))
            drops = [None] * c + list(range(n - c))
            sizes = [
                (int(rng.integers(6, 21)), int(rng.integers(5, 11))) for _ in range(n)
            ]
            limit = BASE + 10 * c
            stops = {n, int(rng.integers(1, n))}
            segs = list(instances(sizes, drops, stops, limit))
            dual = 0
            for rooms, items in segs:
                prices = certificate(rooms, items, cap)
                dual += verify(rooms, items, cap, prices)
            pools = [set(range(max(0, t - c), t)) for t in range(1, n + 1)]
            possible = set(range(n)) - set.union(*(pools[t - 1] for t in stops))
            brute = 0
            for k in range(1, len(possible) + 1):
                for subset in combinations(possible, k):
                    if all(
                        len(pool.intersection(subset)) <= cap
                        and BASE + sum(sizes[i][0 if i in subset else 1] for i in pool)
                        <= limit
                        for pool in pools
                    ):
                        brute = k
                        break
            self.assertLessEqual(brute, dual)
            self.assertLessEqual(dual, len(possible))

    def test_known_optimum_and_invalid_certificate(self):
        items = [(0, 2, 8), (1, 3, 8), (2, 4, 8)]
        for prices in (
            [(1, -2, 3)],
            [(7, 0, 1)],
            [(2, 1, 1), (2, 1, 1)],
            [(2, 1.5, 1)],
        ):
            with self.assertRaises(ValueError):
                verify([8] * 4, items, 1, prices)
        self.assertEqual(verify([8] * 4, items, 1, [(1, 0, UNIT)]), 2)
        self.assertEqual(verify([8] * 4, items, 1, certificate([8] * 4, items, 1)), 2)
        self.assertEqual(verify([8] * 4, items, 1, []), 3)
