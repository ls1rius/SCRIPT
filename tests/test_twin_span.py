import unittest

import numpy as np

from script.report_twin_span import effects, summarize
from script.run_twin_span import ARMS, HIGH, LOW, geometry, orientation, span_orders


class SpanTest(unittest.TestCase):
    def test_geometry(self):
        self.assertEqual(LOW, [(2, 6, 1, 5, 3, 4), (3, 4, 2, 6, 1, 5)])
        self.assertEqual(HIGH, [(3, 4, 5, 1, 6, 2), (5, 1, 6, 2, 3, 4)])
        for seq in (LOW, HIGH):
            self.assertEqual(seq[1], tuple(7 - x for x in seq[0][::-1]))
        seen = set()
        for i in range(30):
            seq = span_orders(str(i), list(range(8)))
            seen.add(orientation(str(i)))
            for key, check in zip(
                ARMS[1:],
                [(7, 15, 2, 6), (7, 19, 2, 6), (8, 16, 3, 6), (8, 20, 3, 6)],
                strict=True,
            ):
                self.assertEqual(geometry(seq[key][1:-1]), check)
                self.assertEqual((seq[key][0], seq[key][-1]), (0, 7))
        self.assertEqual(seen, {0, 1})

    def test_inversion_cancel(self):
        self.assertEqual(effects(3, 3, 1, 1)["span"], 0)
        self.assertEqual(effects(3, 3, 1, 1)["count"], 2)
        self.assertEqual(effects(3, 2, 2, 1)["span"], 1)

    def test_shared_priorities(self):
        def row(k):
            bits = [0, 1, 0, k, 0]
            d = {"stem": "one", "orientation": 0, "rules": {}}
            for a, v in zip(ARMS, bits, strict=True):
                d[a] = {"first": v, "common_rule": v, "signed": v, "tie": 0}
                d["rules"][a] = np.full(720, bool(v))
            return d

        self.assertTrue(summarize([row(1)])["passed"])
        self.assertFalse(summarize([row(0)])["passed"])
        self.assertEqual(summarize([row(1), row(0)])["span"]["range"], [1.5, 1.5])
