import unittest

import numpy as np

from script.audit_direction_decode import binary, decide


class OrderTest(unittest.TestCase):
    def test_invariance(self):
        a = decide([1, 2], [2, 5], 6)
        b = decide([11, 12], [-1, 2], 6)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])
        self.assertTrue(np.all(a["contrast"] == 0))
        self.assertTrue(np.all(a["pool"] == 1))
        self.assertAlmostEqual(
            decide([0, 1], [0, 2.0000005], 6)["contrast"].mean(), 0.5
        )

    def test_binary(self):
        a = decide([0, 1], [2, 1], 6)
        b = decide([0, 1], [0, 3], 6)
        r = binary(
            [
                {
                    "n": 2,
                    "both": {k: (a[k] == 1) & (b[k] == 0) for k in a},
                    "single": {k: ((a[k] == 1) * 0.5 + (b[k] == 0) * 0.5) for k in b},
                }
            ]
        )
        self.assertEqual(r["contrast"]["both"], 1)
        self.assertEqual(r["natural"]["identical"], 1)
        with self.assertRaises(ValueError):
            decide([0, 1], [2], 6)
