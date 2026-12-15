import unittest

from script.audit_direction_sign import signed


class SignTest(unittest.TestCase):
    def test_symmetry(self):
        x = [[[1, 2, 4, 4]], [[3, 3, 3, 3]]]
        a = signed(x, [2], 4)
        b = signed(x[::-1], [2], 4)
        self.assertEqual(a["max"], 0.5)
        self.assertEqual(a["max"], b["min"])
        self.assertEqual(a["extreme"], b["extreme"])
        self.assertEqual(a["centered"], -b["centered"])
        self.assertEqual(a["signed"], -b["signed"])

    def test_ties(self):
        x = signed([[[0, 0], [1, 1]], [[2, 2], [5, 5]]], [0, 1], 6)
        self.assertEqual(x["max"], 0.5)
        self.assertEqual(x["max_both"], 0)
        self.assertEqual(x["extreme"], 0)
