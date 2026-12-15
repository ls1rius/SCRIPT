import unittest

import numpy as np

from script.audit_prefix_bits import direct
from script.report_bits_swap import pair_scores
from script.run_bits_swap import edits


class TestBitSwap(unittest.TestCase):
    def test_shared_only(self):
        x = np.full((2, 8, 4, 2, 3), 19, np.uint8)
        x[1, 2] += 15
        s = np.zeros((2, 8), int)
        s[0, 2:4] = 2
        s[1, 5] = 3
        p = np.array(
            [
                [direct(img, int(k)) for img, k in zip(row, level, strict=True)]
                for row, level in zip(x, s, strict=True)
            ]
        )
        touched, variants = edits(x, p, s)
        self.assertEqual(touched, [3, 5])
        for arr in variants.values():
            np.testing.assert_array_equal(arr[:, 2], p[:, 2])
        np.testing.assert_array_equal(variants["S"][:, touched], p[::-1, touched])
        np.testing.assert_array_equal(
            variants["C"][0, touched], variants["C"][1, touched]
        )
        np.testing.assert_array_equal(variants["C"][:, 3], p[[0, 0], 3])
        np.testing.assert_array_equal(variants["C"][:, 5], p[[1, 1], 5])

    def test_assignment_reverse(self):
        a = [2, 1, 0, 0, 0, 0]
        b = [0, 1, 0, 0, 0, 0]
        p = [a, b]
        z = pair_scores(p, {"P": p, "S": p[::-1], "C": [a, a]}, 0, 1, True)
        self.assertEqual(z["C"]["common_rule"], 0)
        self.assertEqual(z["S"]["argmax_changes"], 2)
        self.assertEqual(z["P"]["signed"], -z["S"]["signed"])
        with self.assertRaises(AssertionError):
            pair_scores(p, {"S": p}, 0, 1, True)
