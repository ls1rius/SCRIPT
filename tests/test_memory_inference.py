import unittest

import numpy as np

from script.audit_exchange_ties import analyze
from script.audit_twin_scale import paired, study


class TestMemoryInference(unittest.TestCase):
    def test_pairing(self):
        keys = ["a", "b", "b"]
        s = paired(keys, [1 / 3, 1 / 6, 1 / 6])
        self.assertEqual(s["positive"], 2)
        self.assertEqual(s["sign_p"], 0.5)
        self.assertAlmostEqual(s["mean"], 2 / 9)
        self.assertEqual(s["leave_stem_out"], [1 / 6, 1 / 3])
        with self.assertRaises(ValueError):
            paired(["x", "x"], [0, 1])

    def test_scale(self):
        x = np.array([[1, 1], [0, 0], [1, 1], [1, 1]], float)
        m = study(["a", "b"], {"7b": np.zeros_like(x), "32b": x})
        self.assertEqual(m["32b_minus_7b"]["mean_order"]["mean"], 0.5)
        self.assertEqual(m["32b_minus_7b"]["interaction"]["mean"], 1.0)
        self.assertEqual(m["7b"]["mean_order"]["sign_p"], 1.0)
        self.assertEqual(m["32b"]["natural_change"]["mean"], 0.0)

    def test_priority(self):
        x = np.zeros((3, 25, 2, 4), int)
        x[:, :12, 0, 0] = 1
        x[:, 24, 0, 3] = 1
        z = analyze(["a", "b", "c"], x)
        self.assertEqual(z["priorities"]["ABCD"]["pp"], 25)
        self.assertEqual(z["mean_rule"]["pp"], 12.5)
        self.assertEqual(z["projected"]["pp"], -25)
        self.assertEqual(z["p_range"], [0.25, 1.0])
