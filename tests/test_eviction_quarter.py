import unittest
import numpy as np
from script_core.eviction_quarter import PENDING, COUNT, POLICIES, update, contrasts


class TestQuarter(unittest.TestCase):
    def test_decisions_and_roundtrip(self):
        for policy, index in zip(POLICIES, [0, 1, 2, 3, 2, 0], strict=True):
            buf = bytearray(PENDING.size + COUNT.size)
            for j in range(11):
                i = j % 4
                update(
                    buf,
                    policy,
                    bytes([j]) * 100,
                    [1, 1, 2, 2][i],
                    [0.6, 0.1, 0.6, 0.3][i],
                )
                self.assertEqual(PENDING.unpack_from(buf)[0], (j + 1) % 4)
                self.assertEqual(len(buf), 109 + 100 * ((j + 1) // 4))
                buf = bytearray(bytes(buf))
            self.assertEqual(buf[109:], bytes([index]) * 100 + bytes([index + 4]) * 100)

    def test_nearest_neighbors(self):
        vocab = np.eye(33, 768, dtype=np.float32)
        x = vocab[[0, 1, 2]] * 127
        self.assertEqual(contrasts(x, vocab), (2, 1.0, 1))
        x[2] = x[1]
        self.assertEqual(contrasts(x, vocab), (1, 0.0, 1))

    def test_damage(self):
        with self.assertRaises(ValueError):
            update(bytearray(108), "F", bytes(100), 0, 0)
