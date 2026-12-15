import itertools
import unittest

from script_core.capacity_exchange import effects, exchange


class ExchangeTest(unittest.TestCase):
    def test_both_orientations(self):
        a = list(range(0, 32, 2))
        b = list(range(1, 32, 2))
        for target in [0, 11, 31]:
            x = exchange(a, b, [target, target + 1])
            y = exchange(b, a, [target, target + 1])
            self.assertEqual(x["views"], y["views"])
            self.assertNotEqual(x["gain"], y["gain"])
            for k, v in x["views"].items():
                self.assertEqual(target in v, k.endswith("t"))
                self.assertEqual(len(set(v)), 16)
        self.assertIsNone(exchange(a, b, [1, 7]))
        self.assertIsNone(exchange(a, b, None))

    def test_multiple(self):
        a = list(range(16))
        b = list(range(10)) + list(range(16, 22))
        x = exchange(a, b, [16, 18])
        self.assertEqual(x["t"], [16, 17])
        self.assertEqual(x["c"], [14, 15])
        self.assertEqual(x["p"], [18, 19])
        self.assertEqual(x["shift"], 0)
        with self.assertRaises(ValueError):
            exchange(a, b, [16, 20])

    def test_decomposition(self):
        for h, m, t, p, u, v in itertools.product([0, 1], repeat=6):
            s = effects(h, m, t, p, u, v)
            self.assertEqual(s["specific"], (t - p + u - v) / 2)
            self.assertEqual(s["total"], s["target"] + s["rest"])


class PartitionTest(unittest.TestCase):
    def test_status(self):
        from script.audit_mid_origins import identify

        self.assertEqual(identify([0, 1], [0, 1]), "new_hit")
        self.assertEqual(identify([1, 1], [0, 1]), "found")
        self.assertEqual(identify([1, 1], [1, 0]), "lost")
        with self.assertRaises(ValueError):
            identify([1, 0], [0, 0])

    def test_half_transition(self):
        from script.report_capacity_exchange import test as summarize_delta

        r = summarize_delta([{"key": "a"}, {"key": "b"}], [0.5, 1])
        self.assertEqual(r["net"], 1.5)
        self.assertEqual(r["p"], 0.5)
        self.assertEqual(r["mean"], 75)
