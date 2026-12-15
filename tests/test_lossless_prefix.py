import unittest

import numpy as np

from script_core.early_memory import demand, spread
from script_core.lossless_prefix import bounds, green, lengths
from script_core.twin_pool import SHAPE, PacketBank, encode


class LosslessTest(unittest.TestCase):
    def test_green(self):
        x = np.random.default_rng(8).integers(0, 256, size=SHAPE, dtype=np.uint8)
        x[0, 0] = [0, 255, 0]
        y = green(x)
        self.assertEqual(y[0, 0].tolist(), [1, 255, 1])
        self.assertTrue(np.array_equal(green(y, True), x))
        self.assertEqual(lengths(x), (len(encode(x)), len(encode(y))))
        with self.assertRaises(ValueError):
            green(x.astype(float))

    def test_independent_compare(self):
        history = [tuple(demand(n)) for n in range(1, 35)]
        sizes = {}
        large = encode(
            np.random.default_rng(50).integers(0, 256, size=SHAPE, dtype=np.uint8)
        )
        small = encode(np.zeros(SHAPE, np.uint8))
        for i, indices in enumerate(history):
            if i in indices:
                n = len(small if i % 5 == 0 else large)
                sizes[i] = (n, n // 2)
        need, fb = bounds(history, sizes, spread(34, 16)[:8])
        self.assertLessEqual(need["either"]["pooled"], need["residual"]["pooled"])
        self.assertGreater(need["plain"]["pooled"], need["plain"]["final"])
        for k in ["fixed", "pooled"]:
            b = PacketBank(k == "pooled")
            count = peak = 0
            for i, ids in enumerate(history):
                size, changes = b.push(i, small if i % 5 == 0 else large)
                count += len(changes)
                peak = max(peak, size)
            self.assertEqual(peak, fb[k]["peak"])
            self.assertEqual(count, fb[k]["downgraded"])
            self.assertEqual([v[2] for v in b.readout()], fb[k]["codes"])

    def test_reread(self):
        with self.assertRaises(ValueError):
            bounds([(0,), (1,), (0, 1)], {0: (20, 30), 1: (20, 30)}, [0])
