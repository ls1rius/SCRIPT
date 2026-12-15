import unittest

from script.run_lv_order import orders


class LvOrderTest(unittest.TestCase):
    def test_sequence(self):
        ts = [i + 0.01 for i in range(192)]
        r = orders(ts, [i % 13 for i in range(192)])
        for x in r.values():
            self.assertEqual(sorted(x), r["natural"])
        self.assertEqual(r["ranked"][0], ts[12])
        self.assertEqual(r["ranked"][-1], ts[24])
        a = r["natural"]
        self.assertEqual(r["middle_rev"][1:-1], a[1:-1][::-1])
        self.assertEqual(r["middle_rev"][::15], a[::15])
        self.assertEqual(r["reverse"], a[::-1])

    def test_ties(self):
        self.assertEqual(orders(list(range(192)), [1] * 192)["ranked"], list(range(16)))
        with self.assertRaises(ValueError):
            orders(list(range(192)), [float("nan")] * 192)
