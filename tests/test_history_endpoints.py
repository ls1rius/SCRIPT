import unittest

import numpy as np

from script.history_endpoints import orders, summarize


class EndpointTest(unittest.TestCase):
    def test_exact_slots(self):
        a = list(range(2, 18, 2))
        x = orders(a)
        self.assertEqual(x["middle_rev"], [2, 14, 12, 10, 8, 6, 4, 16])
        self.assertEqual(x["edge_swap"], [16, 4, 6, 8, 10, 12, 14, 2])
        self.assertEqual(x["first8_rev"], a[::-1])
        with self.assertRaises(ValueError):
            orders([1] * 8)

    def test_edge_only(self):
        f = summarize({"x": np.array([1, 1, 0, 0]), "y": np.array([0] * 4)})["effects"]
        self.assertEqual(f["middle_fixed_edges"]["pp"], 0)
        self.assertEqual(f["edges_mean"]["pp"], 50)
        self.assertEqual(f["interaction"]["pp"], 0)
        self.assertEqual(f["middle_minus_edges"]["losses"], 1)
