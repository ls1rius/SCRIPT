import io
import unittest

import numpy as np
from PIL import Image

from script_core.double_grid import HEADER, ROOM, SIZE, DoubleGrid
from script_core.online_retention import spread


def encode(img):
    return np.arange(768, dtype=np.float32) + img.getpixel((0, 0))[0]


def packet(i, body):
    return HEADER.pack(i * 1000, len(body)) + body


class TestDouble(unittest.TestCase):
    def test_grid(self):
        f = io.BytesIO()
        Image.new("RGB", (336, 196), "red").save(f, "JPEG")
        body = f.getvalue()
        x = DoubleGrid()
        self.assertLessEqual(len(x.storage), 2**20)
        for i in range(850):
            admitted = x.push(packet(i, body), encode)
            want = spread(i + 1, 384)
            self.assertEqual(i in want, admitted)
            self.assertEqual(x.times(), want)
            if i in (124, 490, 771):
                x = DoubleGrid.restore(x.storage)
        y = DoubleGrid.endpoint(850, [packet(j, body) for j in want], encode)
        self.assertEqual(x.storage, y.storage)
        self.assertEqual(x.matrix().shape, (384, 768))
        self.assertEqual(x.image(0).size, (336, 196))
        for offset in (4 + ROOM - 1, 4 + SIZE - 1):
            bad = x.storage.copy()
            bad[offset] = 128
            with self.assertRaises(ValueError):
                DoubleGrid.restore(bad)

    def test_texture(self):
        f = io.BytesIO()
        Image.fromarray(
            np.random.default_rng(3).integers(0, 256, (196, 336, 3), dtype=np.uint8)
        ).save(f, "JPEG", quality=16)
        self.assertGreater(f.tell(), ROOM)
        x = DoubleGrid()
        x.push(packet(7, f.getvalue()), encode)
        self.assertEqual(x.image(0).size, (336, 196))
        self.assertEqual(x.times(), [7.0])
        self.assertLessEqual(8 + HEADER.unpack_from(x.storage, 4)[1], ROOM)
        with self.assertRaises(ValueError):
            x.restore(x.storage[:-1])
