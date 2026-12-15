import unittest

from script_core.surround import adjusted, clock, surround


class SurroundTest(unittest.TestCase):
    def test_edges(self):
        times = list(range(0, 1920, 10))
        for l in [0, 5, 400, 955, 1850, 1901]:
            for width in [1, 2, 15, 60]:
                x, h = surround(times, [l, l + width])
                core = {t for t in times if l <= t < l + width}
                self.assertEqual(h, len(core))
                near = set(x["near"])
                self.assertEqual(near - set(x["context"]), core)
                self.assertEqual(set(x["matched"]) - near, set(x["context"]) - near)
                self.assertEqual(len(near - set(x["matched"])), h)
                self.assertTrue(core <= set(x["matched"]))
                self.assertFalse(set(x["far"]) & set(x["context"]))
                self.assertEqual(clock({"selections": x}, "far"), x["context"])
                self.assertEqual(clock({"selections": x}, "far_true"), x["far"])
                self.assertTrue(all(len(vals) == 16 for vals in x.values()))

    def test_bad(self):
        with self.assertRaises(ValueError):
            surround(list(range(192)), [2, 19])

    def test_resample(self):
        rows = [{"key": k, "ok": {"a": True, "b": False}} for k in range(10)]
        self.assertEqual(adjusted(rows, "a", "b"), [100.0, 100.0])


class GapTest(unittest.TestCase):
    def test_nearest_outside(self):
        from script.run_surround_replica import extra

        grid = list(range(0, 1920, 10))
        for lo in [0, 941, 1820]:
            hi = lo + 30
            x = extra(grid, (lo, hi))
            self.assertEqual(len(set(x)), 16)
            self.assertEqual(sorted(x), x)
            self.assertTrue(all(s < lo - 120 or s >= hi + 120 for s in x))
            eligible = [s for s in grid if s < lo - 120 or s >= hi + 120]
            self.assertEqual(
                set(x), set(sorted(eligible, key=lambda t: abs(t - (lo + hi) / 2))[:16])
            )
