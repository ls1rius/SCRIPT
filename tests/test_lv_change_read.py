import unittest

from script.report_lv_change_read import select


class TestPairedRead(unittest.TestCase):
    def test_duplicate_and_missing_sides(self):
        order = list(range(20))
        times = {i: i for i in order}
        pairs = [({0}, {19}), ({1}, {18, 19}), ({2}, {3}), ({16}, {17})]
        out, used = select(order, {17, 18, 19}, times, pairs)
        self.assertEqual(used, 1)
        self.assertEqual(out["P"], set(range(15)) | {19})
        self.assertEqual(out["C"], set(range(15)) | {17})
        self.assertEqual(out["N"], out["C"])
        self.assertEqual(out["T"], set(range(16)))

    def test_reverse_and_cap(self):
        order = list(range(24))
        times = {i: i for i in order}
        pairs = [({23-i}, {i}) for i in reversed(range(6))]
        out, used = select(order, set(), times, pairs)
        self.assertEqual(used, 4)
        self.assertEqual(out["P"], set(range(12)) | set(range(20, 24)))
        empty, used = select(order, {15, 17}, times, [])
        self.assertEqual(used, 0)
        self.assertTrue(all(v == set(range(16)) for v in empty.values()))

    def test_anchor_identity(self):
        order = list(range(20))
        times = {i: i for i in order}
        times[18] = 0.2
        times[19] = 9.9
        args = (order, {18, 19}, times, [({10}, {19})])
        direct, _ = select(*args)
        blind, _ = select(*args, blind=True)
        self.assertEqual(direct["N"] - blind["N"], {19})
        self.assertEqual(blind["N"] - direct["N"], {18})
        for arm in "PCT":
            self.assertEqual(blind[arm], direct[arm])
