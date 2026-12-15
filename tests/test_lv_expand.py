import unittest
from script_core.lv_expand import COUNT, change, spread


class ExpandTest(unittest.TestCase):
    def test_grid(self):
        live = set()
        for n in range(8396):
            v = change(n, COUNT)
            if v is not None:
                if n >= COUNT:
                    live.remove(v)
                live.add(n)
            self.assertEqual(live, set(spread(n + 1, COUNT)))
            self.assertTrue(set(spread(n + 1, 152)) <= live)
