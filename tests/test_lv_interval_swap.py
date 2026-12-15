import unittest

from script.audit_lv_interval_credit import contrasts
from script.run_lv_interval_swap import exchange, effect


class IntervalSwapTest(unittest.TestCase):
    def test_equal_distance_and_half_open_end(self):
        common = list(range(14))
        h = common + [20, 30]
        m = common + [19, 21]
        v, n = exchange(h, m, (20, 21))
        self.assertEqual(n, 1)
        self.assertEqual(v["R"], common + [20, 21])
        self.assertEqual(v["D"], common + [19, 30])

    def test_every_change_is_a_target(self):
        h = list(range(16))
        m = list(range(14)) + [22, 23]
        v, n = exchange(h, m, (14, 17))
        self.assertEqual(n, 2)
        self.assertEqual(v["R"], h)
        self.assertEqual(v["D"], m)

    def test_higher_counts_and_equal_counts(self):
        self.assertIn("density", list(contrasts([2, 3, 4], [3, 4, 6], (2, 6), 9)))
        self.assertIn("span", list(contrasts([1, 2, 4], [1, 3, 4], (2, 6), 9)))
        self.assertIn("first", list(contrasts([2, 3, 4], [0, 1, 6], (2, 6), 9)))

    def test_factorial_signs(self):
        for component, labels in [("target", "HR"), ("context", "HD")]:
            rows = [
                dict(key=k, scores={a: 24 * int(a in labels) for a in "HMDR"})
                for k in range(5)
            ]
            stats = effect(rows)
            self.assertEqual(stats[component]["pp"], 100)
            self.assertEqual(stats["interaction"]["pp"], 0)
            self.assertEqual(
                stats["observed"]["net"],
                stats["target"]["net"] + stats["context"]["net"],
            )
