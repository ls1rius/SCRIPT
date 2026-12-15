import unittest
from script.run_twin_focus import plan
from script.check_twin_boundary import covers


class TestFocus(unittest.TestCase):
    def test_rank_and_reverse(self):
        h = [(i, i / 4, j, i) for i, j in enumerate([2, 8, 7, 3, 2, 8, 8, 1])]
        order = [6, 5, 4, 3, 2, 1, 0, 7]
        v = [h[i] for i in order]
        for arm, expected in [
            ("P", [1, 5]),
            ("B", [5, 1]),
            ("D", [1, 5]),
            ("U", [1, 5]),
        ]:
            self.assertEqual([order[i] for i in plan("q", v, arm)], expected)
        self.assertEqual([order[i] for i in plan("q", v, "R")], list(plan("q", h, "R")))
        with self.assertRaises(ValueError):
            plan("q", h[:6], "P")

    def test_timing(self):
        self.assertEqual(covers([0.25, 0.5], [(0, 0.25), (0.5, 0.75)]), 1)
        self.assertEqual(covers([0.25, 0.5], [(0, 0.25), (0.5, 0.75)], 0.25), 0)
        self.assertEqual(covers([0.25, 0.5], [(0, 0.25), (0.5, 0.75)], -0.25), 0)
