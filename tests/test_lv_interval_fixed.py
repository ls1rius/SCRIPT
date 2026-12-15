import unittest
from script.audit_lv_interval_position import position
from script.run_lv_interval_fixed import choose
from script.run_lv_interval_swap import exchange


class PositionTest(unittest.TestCase):
    def test_keep_valid_original(self):
        shared = list(range(15))
        v, _ = exchange(shared + [20], shared + [25], (20, 21))
        self.assertTrue(position(dict(views=v, n=1))["stable"])
        out = choose(v, (20, 21), shared + [19, 20, 21, 25])
        self.assertEqual(out["views"], v)
        self.assertFalse(out["changed"])

    def test_both_gaps_and_tie(self):
        h = list(range(13)) + [17, 20, 30]
        m = list(range(13)) + [16, 24, 40]
        v, _ = exchange(h, m, (20, 21))
        self.assertFalse(position(dict(views=v, n=1))["stable"])
        out = choose(v, (20, 21), sorted(set(h + m + [19, 21])))
        self.assertEqual(out["control"], 19)
        self.assertTrue(out["changed"])
        self.assertTrue(position(dict(views=out["views"], n=1))["stable"])

    def test_no_valid_alternative(self):
        h = list(range(13)) + [17, 20, 21]
        m = list(range(13)) + [15, 29, 31]
        v, _ = exchange(h, m, (18, 21))
        self.assertIsNone(choose(v, (18, 21), sorted(set(h + m + [18, 19]))))
