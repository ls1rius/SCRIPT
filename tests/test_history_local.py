import unittest

from script.prepare_local_order import local
from script.run_history_reader import order_arms


class LocalOrder(unittest.TestCase):
    def test_clock_and_inputs(self):
        idx = list(range(0, 64, 4))
        case = {"arms": {"spread16": idx, "spread32": list(range(0, 64, 2))}}
        order_arms(case, "pair", False)
        prior = {k: {"raw": [1.0, 2.0]} for k in case["arms"]}
        local(case, prior)
        self.assertEqual(set(case["archived"]), {"spread16", "reverse", "first8"})
        a, b = idx[:8], idx[8:]
        self.assertEqual(case["arms"]["first8_rev"], a[::-1])
        self.assertEqual(case["arms"]["early_rev"], a[::-1] + b)
        self.assertEqual(case["arms"]["late_rev"], a + b[::-1])
        self.assertEqual(case["arms"]["swap_halves"], b + a)
        self.assertEqual(case["arms"]["within"], a[::-1] + b[::-1])
        for k, sites in case["arms"].items():
            self.assertEqual(case["clock"][k], idx[: len(sites)])
            self.assertEqual(sorted(sites), case["clock"][k])
