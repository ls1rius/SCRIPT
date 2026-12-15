import unittest

import numpy as np

from script.audit_prefix_bits import direct, replay
from script.report_prefix_bits import compare
from script_core.prefix_bits import (
    BUDGET,
    COUNT,
    HEADER,
    LIMIT,
    RAW,
    SHAPE,
    BitBank,
    packet,
    pixels,
)


class TestPrefixBits(unittest.TestCase):
    def test_nested_all_values(self):
        x = np.arange(np.prod(SHAPE), dtype=np.uint8).reshape(SHAPE)
        v = x
        for s in range(6):
            b = packet(v, s)
            self.assertEqual(b, packet(x, s))
            v = pixels(s, b)
            np.testing.assert_array_equal(v, direct(x, s))
            self.assertEqual(int(abs(x.astype(np.int16) - v).max()), (1 << s) // 2)
        self.assertEqual(len(b), RAW)
        self.assertLessEqual(RAW, LIMIT)
        self.assertLessEqual(COUNT.size + 14 * (HEADER.size + RAW), BUDGET)
        with self.assertRaises(ValueError):
            pixels(5, b[:-1])

    def test_restart_tail_and_noise(self):
        rng = np.random.default_rng(53)
        x = rng.integers(0, 256, SHAPE, dtype=np.uint8)
        rows = replay((i, x) for i in range(33))
        for m in ("fixed", "pool"):
            self.assertEqual(rows[m]["worst_shift"], 5)
            self.assertEqual(rows[m]["max_live_error"], 16)
        self.assertGreater(rows["pool"]["old"], 0)
        self.assertEqual(rows["fixed"]["old"], 0)

    def test_resume_after_copy(self):
        a, b = BitBank(), BitBank()
        rng = np.random.default_rng(24)
        for i in range(18):
            p = packet(rng.integers(0, 256 if i % 3 == 0 else 4, SHAPE, dtype=np.uint8))
            if i == 13:
                b.data[:] = a.data
            z = a.push(i, p)
            if i >= 13:
                self.assertEqual(z, b.push(i, p))
                self.assertEqual(a.data, b.data)
        HEADER.pack_into(a.data, COUNT.size, 0, 0.0, 6 * BUDGET + 1)
        with self.assertRaises(ValueError):
            a.entries()
        with self.assertRaises(ValueError):
            BitBank().push(0, None)

    def test_cross_branch(self):
        a = [
            {"i": 0, "t": 0, "raw": "a", "sha": "a"},
            {"i": 1, "t": 1, "raw": "a", "sha": "x"},
        ]
        b = [
            {"i": 0, "t": 0, "raw": "a", "sha": "b"},
            {"i": 1, "t": 1, "raw": "b", "sha": "x"},
        ]
        self.assertEqual(compare(a, b), {"same": 1, "introduced": 1, "erased": 1})
