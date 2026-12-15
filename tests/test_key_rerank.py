import unittest

import numpy as np

from script_core.key_rerank import controls, expected, shortlist


class ShortlistTest(unittest.TestCase):
    def test_limited_lookups(self):
        calls = []

        def lookup(indices):
            calls.extend(indices)
            return [1 if i < 176 else 0 for i in indices]

        candidates, pick = shortlist(np.arange(192) / 192, lookup)
        self.assertEqual(calls, list(range(191, 159, -1)))
        self.assertEqual(candidates, list(range(160, 192)))
        self.assertEqual(pick, list(range(160, 176)))

    def test_ties(self):
        keys = np.arange(192, dtype=float)
        z = controls(keys, -keys)
        self.assertEqual(z["refined"], list(range(160, 176)))
        self.assertEqual(z["blend"], list(range(16)))
        self.assertEqual(z["alternate"], list(range(8)) + list(range(184, 192)))
        self.assertEqual(expected(0), 0)
        self.assertEqual(expected(1), 0.5)
        self.assertEqual(expected(17), 1)

    def test_bad_lookup(self):
        with self.assertRaises(ValueError):
            shortlist(np.ones(192), lambda idx: np.ones(192))
        with self.assertRaises(ValueError):
            shortlist(np.ones(192), lambda idx: [np.nan] * 32)
