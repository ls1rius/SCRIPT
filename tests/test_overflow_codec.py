import unittest

import numpy as np

from script_core.lossless_prefix import green
from script_core.overflow_codec import RescueBank, reduce_live, restore
from script_core.twin_pool import BUDGET, SHAPE, YUV, encode


class OverflowCodecTest(unittest.TestCase):
    def test_lossless_when_possible(self):
        rng = np.random.default_rng(1)
        x = rng.integers(0, 256, size=SHAPE, dtype=np.uint8)
        x[::2] = 0
        blob = encode(green(x))
        y = restore(len(blob), blob)
        self.assertTrue(np.array_equal(x, y))
        b = RescueBank()
        for n in range(1, 19):
            used, events, length = b.arrive(n, x)
            self.assertLessEqual(used, BUDGET)
            if n == 1:
                self.assertFalse(events)
                self.assertEqual(length, len(blob))
        c = RescueBank()
        c.data[:] = b.data
        for index, t, code, img in c.readout():
            self.assertEqual(index, t - 1)
            if code > 0:
                self.assertTrue(np.array_equal(x, img))
            else:
                self.assertEqual(code, -YUV)

    def test_high_entropy(self):
        x = np.random.default_rng(2).integers(0, 256, size=SHAPE, dtype=np.uint8)
        blob = encode(green(x))
        saved = [(i, i / 4, len(blob), blob) for i in range(14)]
        live, size, events = reduce_live(saved)
        self.assertTrue(any(e[-1] < 0 for e in events))
        self.assertEqual(events[0][0], 0)
        self.assertLessEqual(size, BUDGET)
        self.assertEqual(size, 8 + sum(20 + len(b) for _, _, _, b in live))
        for i, t, code, b in live:
            pixels = restore(code, b)
            if code > 0:
                self.assertTrue(np.array_equal(x, pixels))
        again, s, events = reduce_live(live)
        self.assertEqual((live, size, []), (again, s, events))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            restore(4, b"bad!")
        with self.assertRaises(ValueError):
            restore(5, b"bad!")
        with self.assertRaises(ValueError):
            reduce_live([], False)
