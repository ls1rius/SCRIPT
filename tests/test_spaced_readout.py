import unittest

from script_core.spaced_readout import permutation, suppress


class SpacedTest(unittest.TestCase):
    def test_equal(self):
        self.assertEqual(suppress([1] * 192, list(range(192))), list(range(0, 48, 3)))
        for k in ["a", "b", "c"]:
            p = permutation(k)
            x = suppress([0.2] * 192, p)
            self.assertEqual(x[0], 0)
            self.assertEqual(len(x), 16)
            self.assertTrue(all(abs(p[i] - p[j]) > 2 for i in x for j in x if i != j))

    def test_overlap(self):
        vals = [0.0] * 192
        vals[6] = 2
        y = suppress(vals, range(192))
        self.assertIn(6, y)
        self.assertFalse({4, 5, 7, 8} & set(y))
        with self.assertRaises(ValueError):
            suppress(vals, [0] * 192)
