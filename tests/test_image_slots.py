import unittest
from itertools import product

import numpy as np

from script.audit_order_readers import sign_flip
from script_core.image_slots import Slots


class SlotTest(unittest.TestCase):
    def test_overwrite(self):
        b = Slots(3, 2)
        data = bytearray(b"ab")
        b.push(0.25, data, {0})
        data[:] = b"cd"
        b.push(0.5, data, {0, 1})
        b.push(1, b"ef", {0, 1, 2})
        b.push(2, b"gh", {1, 2, 3})
        self.assertEqual(
            [(i, t, bytes(rgb)) for i, t, rgb in b.entries()],
            [(1, 0.5, b"cd"), (2, 1, b"ef"), (3, 2, b"gh")],
        )
        self.assertEqual(len(b.data), 54)
        b.push(3, b"ij", {3})
        self.assertEqual([i for i, _, _ in b.entries()], [3])
        with self.assertRaises(ValueError):
            b.push(4, b"kl", {1, 3})
        with self.assertRaises(ValueError):
            b.push(4, b"xx", {3, 4, 5, 6})
        with self.assertRaises(ValueError):
            b.push(4, b"x", {3})

    def test_exact_flip(self):
        d = np.array([1, -2, 0, 2, 2, 1])
        brute = [
            abs(np.dot(d, signs)) >= abs(sum(d))
            for signs in product([-1, 1], repeat=len(d))
        ]
        self.assertEqual(sign_flip(d), np.mean(brute))
        self.assertEqual(sign_flip(np.zeros(8)), 1.0)
