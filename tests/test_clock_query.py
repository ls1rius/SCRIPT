import unittest

from script_core.clock_query import choose, display_clock, grids, nearest, target
from script_core.online_retention import spread


class ClockQueries(unittest.TestCase):
    def test_address(self):
        self.assertEqual(target("When 60:10-60:36?"), 3623)
        self.assertEqual(target("Between 03:05 and 03:09."), 187)
        self.assertEqual(target("At 00:00"), 0)
        self.assertIsNone(target("Where at 1:2?"))
        with self.assertRaises(ValueError):
            target("What? (A) 12:39")

    def test_every_start(self):
        pool = grids(192, list(range(192)))
        for start in range(177):
            t = start + 8
            choices = choose(pool, f"At {t // 60:02d}:{t % 60:02d}?")
            self.assertEqual(choices["clock192"], list(range(start, start + 16)))
            self.assertEqual(abs(choices["displaced"][0] - start), 88)
            self.assertTrue(set(choices["displaced"]).isdisjoint(choices["clock192"]))
            row = {"selections": choices}
            self.assertEqual(
                display_clock(row, "clock192"), display_clock(row, "displaced")
            )

    def test_subset_only(self):
        n = 4323
        times = spread(n, 192)
        pool = grids(n, times)
        self.assertEqual(pool["k64"], spread(n, 64))
        q = choose(pool, "from 10:00 to 10:40")
        self.assertEqual(q["clock64"], nearest(spread(n, 64), 620))
        self.assertEqual(q["k16"], spread(n, 16))
        self.assertTrue(all(len(set(vals)) == 16 for vals in q.values()))
        with self.assertRaises(ValueError):
            choose(pool, "At the beginning?")
