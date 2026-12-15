import unittest
from script_core.twin_context import Context, SIZE


class ContextChecks(unittest.TestCase):
    def test_partial_and_boundary(self):
        for mode in "CI":
            x = Context(mode)
            for j in range(98):
                x.push(bytes([255 * (j % 2)]) * 96, 0 if not j else (j - 1) % 16)
                x = Context.restore(x.data)
                y = Context.restore(x.data)
                y.close()
                self.assertEqual(len(y.data), SIZE)
                for i, v, a, b in y.sites():
                    self.assertLess(i, j)
                    self.assertEqual(v, i % 16)
                    if mode == "I":
                        self.assertEqual(a, 768 * b)
                    elif i >= 3 and i + 4 <= j:
                        self.assertEqual(a, 0)

    def test_constant(self):
        x = Context("C")
        for i in range(80):
            x.push(bytes(96), 1)
        x.close()
        self.assertEqual([t[0] for t in x.sites()], [0, 16, 64])
        with self.assertRaises(ValueError):
            x.push(bytes(96), 0)
