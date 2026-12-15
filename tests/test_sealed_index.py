import io
import struct
import unittest

import numpy as np
from PIL import Image

from script_core.long_memory import COUNT, SLOT, encode
from script_core.sealed_index import BATCH, DIM, Index, seal


def state():
    packet = encode(Image.new("RGB", (336, 196), "red"), 0)
    return io.BytesIO(
        struct.pack("<I", 511)
        + b"".join(struct.pack("<I", i * 2000) + packet[4:] for i in range(COUNT))
    )


def fake(images):
    return np.ones((len(images), DIM), np.float16)


class TestIndex(unittest.TestCase):
    def test_round_trip(self):
        f = state()
        self.assertTrue(seal(f, fake))
        x = Index(f)
        self.assertEqual(x.arrivals, 511)
        np.testing.assert_array_equal(x.keys(), np.ones((COUNT, DIM)))
        self.assertEqual(x.decodes, 0)
        scores = np.zeros(COUNT)
        scores[-1] = 1
        self.assertEqual(
            [a for a, _ in x.get(scores)], [2 * i for i in range(15)] + [382]
        )
        self.assertEqual(x.decodes, 16)
        with self.assertRaises(ValueError):
            x.get([0, 1])
        with self.assertRaises(IndexError):
            x.record(-1)

    def test_overflow_does_not_rewrite(self):
        data = struct.pack("<I", 400) + b"".join(
            struct.pack("<II", i, SLOT - 8) + bytes(SLOT - 8) for i in range(COUNT)
        )
        f = io.BytesIO(data)
        self.assertFalse(seal(f, lambda images: self.fail()))
        self.assertEqual(f.getvalue(), data)

    def test_reject(self):
        with self.assertRaises(ValueError):
            seal(state(), lambda images: np.zeros((BATCH, DIM)))
        f = state()
        seal(f, fake)
        f.truncate(len(f.getvalue()) - 1)
        with self.assertRaises(ValueError):
            Index(f)
