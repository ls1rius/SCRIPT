import unittest

from script.report_twin_capacity_order import ARMS, effects, metrics, summarize
from script.run_twin_capacity_order import arms, policy, positions
from script_core.online_retention import spread


class TwinCapacityOrderTest(unittest.TestCase):
    def test_no_recovery(self):
        prev = ((), ())
        peak = 0
        for n in range(1, 513):
            live = policy(n)
            peak = max(peak, len(live[0]))
            for before, after in zip(prev, live, strict=True):
                self.assertTrue(set(after) <= set(before) | {n - 1})
            self.assertEqual(len(live[1]), min(n, 8))
            self.assertTrue(set(spread(n, 16)[:8]) <= set(live[0]))
            prev = live
        self.assertEqual(peak, 14)
        with self.assertRaises(ValueError):
            positions(15)

    def test_reversal(self):
        for n in [16, 17, 31, 32, 33, 62, 1000]:
            indices = positions(n)
            union, views = arms(indices)
            self.assertEqual(list(views), ARMS)
            for tag, seq in indices.items():
                self.assertEqual([union[j] for j in views[tag + "N"]], seq)
                self.assertEqual(
                    [union[j] for j in views[tag + "B"]],
                    seq[:1] + seq[6:0:-1] + seq[-1:],
                )

    def test_difference(self):
        x = effects(5, 1, 3, 2)
        self.assertEqual(x["interaction"], 3)
        self.assertEqual(x["interaction"], x["reverse_change"] - x["natural_change"])

    def test_shared_ties(self):
        r = {"stem": "test", "rules": {}}
        for key in ARMS:
            a, b = ([1, 1], [1, 1]) if key.endswith("B") else ([1, 0], [0, 1])
            r[key], r["rules"][key] = metrics(a, b, 0, 1)
        z = summarize([r, r])
        self.assertEqual(z["stems"], 1)
        self.assertTrue(z["trigger"])
        self.assertEqual(z["tests"]["approx"]["range"], [2, 2])
        self.assertEqual(z["tests"]["interaction"]["range"], [0, 0])
