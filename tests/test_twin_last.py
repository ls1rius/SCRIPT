import unittest

from script.audit_twin_rgb import replay
from script.report_twin_capacity_order import metrics
from script.report_twin_last import effects, summarize
from script.run_twin_last import ALL, bridge
from script_core.early_memory import advance, spread


class LastFrameTest(unittest.TestCase):
    def test_clock(self):
        for end in [16, 17, 32, 74, 265]:
            e, a = replay(
                ((i * 0.25, bytes([i % 256])) for i in range(end)), end * 0.25, 1
            )
            expected = []
            for n in range(1, end + 1):
                expected = advance(expected, n)
            self.assertEqual([i for i, _, _ in a.entries()], expected)
            self.assertTrue(set(spread(end, 16)[:8]) <= {i for i, _, _ in e.entries()})
            for bank, cap in ((a, 8), (e, 14)):
                self.assertEqual(len(bank.data), cap * 17)
                for i, t, pixels in bank.entries():
                    self.assertEqual(t, i * 0.25)
                    self.assertEqual(bytes(pixels), bytes([i % 256]))

    def test_past_query(self):
        with self.assertRaises(ValueError):
            replay([(0, b"0"), (1, b"1")], 1, 1)
        with self.assertRaises(ValueError):
            replay([(0, b"0"), (0, b"1")], 1, 1)

    def test_middle(self):
        e = list(range(8))
        a = [0, 1, 3, 4, 6, 8, 10, 13]
        self.assertEqual(
            bridge(e, a),
            {"MN": [0, 1, 2, 3, 4, 5, 6, 13], "MB": [0, 6, 5, 4, 3, 2, 1, 13]},
        )
        for bad in (e, e[1:], a[::-1], a[1:] + [99]):
            with self.assertRaises(ValueError):
                bridge(e, bad)

    def test_decomposition(self):
        z = effects({"EN": 1, "EB": 0, "MN": 0, "MB": 1, "AN": 1, "AB": 1})
        self.assertEqual((z["last"], z["middle"], z["total"]), (2, -1, 1))
        self.assertEqual(z["lastN"], 1)
        self.assertEqual(z["lastB"], -1)

    def test_aggregation(self):
        row = {"rules": {}, "stem": "test"}
        for arm in ALL:
            x = ([1, 0], [0, 1]) if arm == "EN" else ([0, 0], [0, 0])
            row[arm], row["rules"][arm] = metrics(*x, 0, 1)
        s = summarize([row])
        self.assertTrue(s["trigger"])
        self.assertEqual(s["tests"]["last"]["range"], [1, 1])
        self.assertEqual(s["tests"]["middle"]["range"], [0, 0])
