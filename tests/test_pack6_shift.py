import unittest

from script.read_pack6_shift import plan
from script.run_pack6_shift import SETS, groups


class TestBatching(unittest.TestCase):
    def test_partition(self):
        for cut, pad in SETS.values():
            for n in [1, 3, 4, 7, 13, 191, 192]:
                keep = []
                for batch, count in groups(n, cut, pad):
                    self.assertEqual(len(batch), 4 if pad else count)
                    self.assertTrue(1 <= count <= 4)
                    self.assertEqual(len({i // cut for i in batch}), 1)
                    self.assertEqual(
                        batch[count:], [batch[count - 1]] * (len(batch) - count)
                    )
                    keep += batch[:count]
                self.assertEqual(keep, list(range(n)))
        self.assertRaises(ValueError, list, groups(1, 0, False))

    def test_match_lists(self):
        old = list(range(16))
        x = list(range(1, 17))
        y = list(range(2, 18))
        for a in [old, x, y]:
            for b in [old, x, y]:
                fresh, source = plan(old, a, b)
                sources = dict(fresh, key8=old)
                self.assertEqual(sources[source["A"]], a)
                self.assertEqual(sources[source["B"]], b)
                self.assertEqual(len(fresh), len(set(map(tuple, [old, a, b]))) - 1)
        self.assertRaises(ValueError, plan, old, x[::-1], y)
