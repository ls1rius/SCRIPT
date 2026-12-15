import itertools
import unittest

import numpy as np

from script.report_mid_ties import choices, exact_flip


class TieTest(unittest.TestCase):
    def test_aggregate(self):
        for d in [[-1, 0, 1, 2], [2, 3, -1, 3], [0], [1, -3, 0, 1]]:
            brute = np.mean(
                [
                    abs(np.dot(z, d)) >= abs(sum(d))
                    for z in itertools.product([-1, 1], repeat=len(d))
                ]
            )
            self.assertEqual(brute, exact_flip(d))

    def test_projection(self):
        out = choices([1, 2, 2, 0], [3, 2.01, 2.02, 2.03], 2)
        self.assertEqual(out[-1], 1)
        self.assertEqual(out[:24].sum(), 12)
        self.assertEqual(out[0], 0)
        with self.assertRaises(ValueError):
            choices([1, 2, 2, 0], None, 2)
