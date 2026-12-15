"""Crossed assignments, maximum matching and probability over contiguous slots."""

import unittest
from itertools import combinations, product

import numpy as np

from script.audit_reciprocal import strict
from script.report_reciprocal import effects
from script_core.reciprocal_read import coverage, crossed, match


class ReciprocalTests(unittest.TestCase):
    def test_blocks(self):
        for n in range(1, 9):
            for k in range(1, n + 1):
                for seq in combinations(range(n), k):
                    for m in range(n + 1):
                        expected = sum(
                            any(j <= x < j + m for x in seq) for j in range(n - m + 1)
                        ) / (n - m + 1)
                        self.assertAlmostEqual(coverage(list(seq), n, m), expected)
        with self.assertRaises(ValueError):
            coverage([0, 0, 1], 3, 2)

    def test_swap(self):
        a = [0, 1, *range(10, 24)]
        b = [2, 3, *range(12, 26)]
        count, left, right = crossed(a, b, (0, 2), (2, 4))
        self.assertEqual(count, 2)
        self.assertEqual(left["PO"], [2, 3, *range(10, 24)])
        self.assertEqual(left["PO"], right["OP"])
        self.assertEqual(left["OO"], right["PP"])
        self.assertIsNone(crossed(a, b, (0, 1), (2, 4)))
        self.assertIsNone(crossed(a, b, (0, 3), (2, 4)))
        self.assertIsNone(crossed(a, b, (0, 1), (1, 3)))
        self.assertIsNone(crossed(a, b, (6, 7), (7, 9)))

    def test_matching(self):
        spans = {str(i): (i, i + 1) for i in range(4)}
        # Three edges on a path. Taking the middle edge would strand both ends.
        lists = {
            str(i): sorted([i, *[j for j in range(4) if abs(i - j) > 1]])
            for i in range(4)
        }
        for v in lists.values():
            v.extend(range(10, 26 - len(v)))
        a = match("bank", lists, spans)
        self.assertEqual([r[:2] for r in a], [("0", "1"), ("2", "3")])
        self.assertEqual(a, match("bank", dict(reversed(list(lists.items()))), spans))

    def test_strict(self):
        for a, b, c, d in product([0, 1], repeat=4):
            self.assertEqual(
                strict(a, b, c, d),
                a * b * (1 - c) * (1 - d) - (1 - a) * (1 - b) * c * d,
            )

    def test_contrasts(self):
        x = np.zeros((4, 4, 25), int)
        x[:, :, :] = np.eye(4, dtype=int)[:, :, None]
        res = effects(x)
        self.assertEqual(res["target"][0][:, 0].tolist(), [1, -1, 1, -1])
        self.assertEqual(res["context"][0][:, 0].tolist(), [1, 1, -1, -1])
        self.assertEqual(res["interaction"][0][:, 0].tolist(), [1, -1, -1, 1])
        for col in ["target", "context"]:
            self.assertEqual(res[col][1], 2)
        with self.assertRaises(ValueError):
            effects(x[0])
