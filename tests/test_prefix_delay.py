import unittest

from script.read_prefix_delay import partitions
from script.run_prefix_delay import eligible, positions, schedule, spread


class TestDelay(unittest.TestCase):
    def test_roster(self):
        self.assertFalse(eligible(None, 2000))
        self.assertTrue(eligible([132, 192], 794))
        self.assertFalse(eligible([131, 192], 794))
        self.assertFalse(eligible([182, 191], 794))
        self.assertFalse(eligible([191, 192], 793))
        self.assertFalse(eligible([192, 192.5], 1000))
        self.assertTrue(eligible([191, 192], 794))

    def test_shared_checkpoint(self):
        a = schedule({"early": {"u": 300, "v": 870}})
        self.assertEqual(a[870], [("u", "S600"), ("u", "L600"), ("v", "E30")])
        self.assertEqual(set(a), {300, 870, 1440})
        self.assertEqual(a[300], [("u", "E30")])

    def test_survivors(self):
        for early in (222, 384, 768, 1300, 4600):
            old = set(spread(early, 192))
            late = spread(early + 570, 192)
            ids = positions(late, early, "S600")
            self.assertEqual({late[i] for i in ids}, old.intersection(late))
            self.assertEqual(positions(late, early, "L600"), list(range(192)))
        self.assertRaises(ValueError, positions, list(range(192)), 600, "S600")
        self.assertRaises(ValueError, positions, list(range(192)), 300, "typo")

    def test_split(self):
        qs = {str(i): {"early": list(range(i + 1))} for i in range(19)}
        p = partitions(qs)
        self.assertEqual(len(p), 3)
        self.assertEqual(sorted(k for shard in p for k in shard), sorted(qs))
