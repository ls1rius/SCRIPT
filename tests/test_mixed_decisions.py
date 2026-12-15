import itertools
import unittest

import numpy as np

from script.audit_mixed_decisions import group_stats


class TestSchedules(unittest.TestCase):
    def test_compare_enumeration(self):
        s = np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1], [1, 0, 1]])
        g = np.array([[1, 0, -1], [-1, 0, 1], [-1, 0, 1], [1, -1, 1]])
        observed, expected = group_stats(s, g)
        values = [
            int(np.sum(s[list(idx)] * g))
            for idx in itertools.permutations(range(len(s)))
        ]
        self.assertEqual(observed, values[0])
        self.assertAlmostEqual(expected, np.mean(values))

    def test_singleton_and_unmatched(self):
        self.assertEqual(group_stats([[1, 0]], [[1, -1]]), (1, 1.0))
        with self.assertRaises(ValueError):
            group_stats([[1]], [[0, 1]])
