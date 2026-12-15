import unittest

import numpy as np

from script_core.early_memory import demand, spread
from script_core.twin_pool import (
    BUDGET,
    COUNT,
    HEADER,
    LIMIT,
    SHAPE,
    YUV,
    PacketBank,
    encode,
    pack,
    rgb,
)


class PoolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.noise = np.random.default_rng(3).integers(256, size=SHAPE, dtype=np.uint8)
        cls.large = encode(cls.noise)
        cls.blank = encode(np.zeros(SHAPE, np.uint8))

    def test_cap(self):
        self.assertEqual(BUDGET, 1580680)
        self.assertEqual(HEADER.size, 20)
        self.assertEqual(LIMIT, 112885)
        self.assertGreater(LIMIT, YUV)
        self.assertGreater(len(self.large), LIMIT)
        entries = [(j, j / 4, len(self.large), self.large) for j in range(14)]
        new, size, changed = pack(entries, True)
        self.assertEqual(changed, list(range(len(changed))))
        self.assertLessEqual(size, BUDGET)
        self.assertGreater(size + len(self.large) - YUV, BUDGET)
        self.assertEqual(sum(r[2] < 0 for r in new), len(changed))
        z, s, changed = pack(entries, False)
        self.assertEqual(len(changed), 14)
        self.assertEqual(s, COUNT.size + 14 * (HEADER.size + YUV))
        self.assertEqual(z[0][2], -YUV)

    def test_roundtrip(self):
        x = PacketBank(True)
        y = PacketBank(False)
        self.assertEqual(x.push(0.25, self.large)[1], [])
        self.assertEqual(y.push(0.25, self.large)[1], [0])
        self.assertTrue(np.array_equal(x.readout()[0][-1], self.noise))
        self.assertFalse(np.array_equal(y.readout()[0][-1], self.noise))
        for n in range(2, 67):
            x.push(n * 0.25, self.blank if n - 1 in demand(n) else None)
            copy = PacketBank(True)
            copy.data[:] = x.data
            self.assertEqual(len(copy.data), BUDGET)
            self.assertEqual(copy.n, n)
            self.assertEqual([i for i, _, _, _ in copy.entries()], sorted(demand(n)))
            if n in (16, 17, 31, 32, 33, 65):
                got = copy.readout()
                self.assertEqual([i for i, _, _, _ in got], spread(n, 16)[:8])
                self.assertTrue(np.array_equal(got[0][-1], self.noise))
                self.assertTrue(all(not im.any() for _, _, _, im in got[1:]))

    def test_no_upgrade(self):
        b = PacketBank(True)
        prior = set()
        for i in range(18):
            b.push(i, self.large)
            for j, _, code, _ in b.entries():
                if j in prior:
                    self.assertEqual(code, -YUV)
                if code < 0:
                    prior.add(j)
        self.assertTrue(prior)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            PacketBank(True).push(0.5, None)
        with self.assertRaises(ValueError):
            rgb(-100, b"x" * 100)
        with self.assertRaises(ValueError):
            encode(self.noise[:2])
