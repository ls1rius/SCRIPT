import unittest

from script.audit_rank_dilution import ranks, transition
from script_core.read_resolution import allocation


class TestReadResolution(unittest.TestCase):
    def test_cost_and_order(self):
        times = list(range(192))
        sites, sizes = allocation("k", "1", times, times)
        self.assertEqual(sites["high16"], times[-16:])
        self.assertEqual(sites["mixed32"], sites["random32"])
        self.assertEqual(sites["low48"], times[-48:])
        self.assertEqual(sizes["mixed32"], 24 * [28] + 8 * [84])
        self.assertEqual(sizes["random32"].count(84), 8)
        for arm in sizes:
            self.assertEqual(sum(sizes[arm]), 1344)
            self.assertEqual(sites[arm], sorted(set(sites[arm])))
        self.assertEqual(allocation("k", "1", times, times), (sites, sizes))

    def test_ties(self):
        t = list(range(192))
        s, z = allocation("a", "b", t, [1.0] * 192)
        self.assertEqual(s["low48"], t[:48])
        self.assertEqual(z["mixed32"][:8], [84] * 8)
        self.assertEqual(ranks(192, t, [1.0] * 192, [1, 2])[192], 2)
        with self.assertRaises(ValueError):
            allocation("a", "b", t, [float("nan")] * 192)

    def test_hit_accounting(self):
        for small, large, expected in [
            (1, 17, "displaced"),
            (17, 1, "rescued"),
            (None, 16, "new_read"),
            (None, 17, "new_unread"),
            (4, 10, "maintained"),
            (None, None, "absent"),
            (18, 19, "both_unread"),
        ]:
            self.assertEqual(transition(small, large, 16), expected)
        with self.assertRaises(ValueError):
            transition(1, None, 16)
